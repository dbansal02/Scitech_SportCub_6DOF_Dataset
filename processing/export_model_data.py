#!/usr/bin/env python3
"""Rosbag (.mcap) -> 240 Hz reconstruction -> 60 Hz model records.

Library used by build_manual_dataset.py (numpy, scipy, mcap-ros2-support). For each flight:

1. read odometry / joystick / serial-status messages;
2. recover the 240 Hz camera frame clock and place every pose on it;
3. resolve the quaternion sign on the raw sequence, convert ENU/FLU -> NED/FRD;
4. fit position and orientation with one local cubic (25 frames) and take body
   velocity and body rates as its analytic derivatives;
5. sample every fourth frame (60 Hz); commands are the mean of the zero-order-held
   stick over each model interval; a one-sided (causal) state estimate is stored
   for forecast initialisation.

No low-pass filter is applied at any stage.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reconstruction import (  # noqa: E402
    LocalFitConfig, euler_from_quaternion, local_cubic_reconstruction,
    polynomial_smoother_response, raw_pose_to_ned, recover_frame_clock,
)

TOPICS = ("/cub1/odom", "/cub1/joy", "/cub1/joy_serial_status")
MODEL_RATE_HZ = 60.0
STATE_NAMES = ("x_n", "y_e", "z_d", "u", "v", "w", "q_w", "q_x", "q_y", "q_z", "p", "q", "r")
INPUT_NAMES = ("throttle", "elevator", "aileron", "rudder")
EULER_NAMES = ("phi", "theta", "psi")
JOY_TO_PWM = {0: (1, +500.0), 1: (2, -500.0), 2: (0, -500.0), 3: (3, +500.0), 4: (4, +500.0)}
MODE_STABILIZED_PWM = 1500.0

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bag(path: Path, cache_dir: Path) -> tuple[dict, str]:
    checksum = sha256(path)
    cache = cache_dir / f"{checksum}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            return dict(archive), checksum
    from mcap_ros2.reader import read_ros2_messages
    odom_t, pos, quat, joy_t, axes, ser_t, ser = [], [], [], [], [], [], []
    for message in read_ros2_messages(str(path), topics=TOPICS):
        topic = message.channel.topic
        if topic == TOPICS[0]:
            pose = message.ros_msg.pose.pose
            odom_t.append(message.log_time_ns)
            pos.append([pose.position.x, pose.position.y, pose.position.z])
            q = pose.orientation
            quat.append([q.w, q.x, q.y, q.z])
        elif topic == TOPICS[1]:
            joy_t.append(message.log_time_ns)
            axes.append(list(message.ros_msg.axes))
        else:
            ser_t.append(message.log_time_ns)
            ser.append(list(message.ros_msg.data))
    arrays = dict(odom_log=np.asarray(odom_t, dtype=np.int64), position=np.asarray(pos), quaternion=np.asarray(quat),
                  joy_log=np.asarray(joy_t, dtype=np.int64), axes=np.asarray(axes, dtype=float),
                  ser_log=np.asarray(ser_t, dtype=np.int64), ser=np.asarray(ser, dtype=float))
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return arrays, checksum


def estimate_camera_rate(t: np.ndarray, split_gap_s: float = 0.02, min_samples: int = 200) -> float:
    """Upper quartile of linear-clock slopes over long gap-free runs (median is biased low by drops)."""
    cuts = np.flatnonzero(np.diff(t) > split_gap_s)
    rates = []
    for s, e in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
        if e - s >= min_samples:
            rates.append(1.0 / np.polyfit(np.arange(e - s), t[s:e], 1)[0])
    return float(np.quantile(rates, 0.75)) if rates else 1.0 / np.median(np.diff(t))


def zero_order_hold(event_frame: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    index = np.searchsorted(event_frame, grid, side="right") - 1
    if np.any(index < 0):
        raise ValueError("grid starts before the first command event")
    return values[index]


def power_above(x: np.ndarray, valid: np.ndarray, fs: float, edges: tuple[float, ...], min_run_s: float = 4.0) -> dict:
    e = np.diff(np.r_[False, valid, False].astype(np.int8))
    runs = [(a, b) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if b - a >= min_run_s * fs]
    if not runs:
        return {"runs": 0}
    spectra = []
    for a, b in runs:
        f, p = welch(x[a:b] - x[a:b].mean(0), fs=fs, nperseg=512, axis=0)
        spectra.append(p.sum(1))
    p = np.median(spectra, axis=0)
    total = np.trapezoid(p, f)
    return {"runs": len(runs), **{f"fraction_above_{edge:g}_hz": float(np.trapezoid(p[f > edge], f[f > edge]) / total) for edge in edges}}


def process_flight(bag: dict, name: str, config: LocalFitConfig, causal_config: LocalFitConfig) -> tuple[dict, dict]:
    t_odom = bag["odom_log"] / 1e9
    nominal = float(np.round(estimate_camera_rate(t_odom)))
    pos_ned, quat_ned = raw_pose_to_ned(bag["position"], bag["quaternion"])
    clock = recover_frame_clock(t_odom, nominal, position=pos_ned)
    if abs(clock.rate_hz / nominal - 1.0) > 2e-3:
        raise ValueError(f"{name}: recovered clock {clock.rate_hz:.3f} Hz disagrees with nominal {nominal:g} Hz")
    step = int(round(nominal / MODEL_RATE_HZ))
    if abs(nominal / MODEL_RATE_HZ - step) > 1e-9:
        raise ValueError(f"{MODEL_RATE_HZ} Hz does not divide the camera rate {nominal:g} Hz")

    centred = local_cubic_reconstruction(clock.frame, pos_ned, quat_ned, 1.0 / nominal, config)
    causal = local_cubic_reconstruction(clock.frame, pos_ned, quat_ned, 1.0 / nominal, causal_config)

    joy_frame = clock.frame_time_s(bag["joy_log"] / 1e9)
    ser_frame = clock.frame_time_s(bag["ser_log"] / 1e9)
    first = int(max(centred.frame[0], np.ceil(joy_frame[0]), np.ceil(ser_frame[0])))
    last = int(min(centred.frame[-1], np.floor(joy_frame[-1])))
    native_grid = np.arange(first, last + 1)

    axes = zero_order_hold(joy_frame, bag["axes"], native_grid)
    pwm_joy = np.empty((len(native_grid), 5))
    for channel, (axis, gain) in JOY_TO_PWM.items():
        pwm_joy[:, channel] = 1500.0 + gain * axes[:, axis]
    pwm_serial = zero_order_hold(ser_frame, bag["ser"], native_grid)
    mode_native = (pwm_serial[:, 4] > MODE_STABILIZED_PWM).astype(np.int8)
    throttle = np.clip((pwm_joy[:, 0] - 1000.0) / 1000.0, 0.0, 1.0)
    u_native = np.column_stack([throttle, (pwm_joy[:, 1:4] - 1500.0) / 500.0])

    grid_index = np.arange(0, len(native_grid) - step, step)
    grid_frame = native_grid[grid_index]
    sel = grid_frame - centred.frame[0]

    def states(rec):
        x = np.column_stack([rec.position[sel], rec.velocity_body[sel], rec.quaternion[sel], rec.rates_body[sel]])
        valid = rec.valid[sel]
        euler = np.full((len(sel), 3), np.nan)
        euler[valid] = euler_from_quaternion(rec.quaternion[sel][valid])
        return x, euler, valid

    x, euler, valid = states(centred)
    x_causal, euler_causal, causal_valid = states(causal)
    record = dict(
        time_s=(grid_frame - grid_frame[0]) / nominal, frame=grid_frame, x=x, euler=euler,
        u_cmd=np.stack([u_native[i:i + step].mean(axis=0) for i in grid_index]),
        u_cmd_hold=u_native[grid_index],
        flight_mode=mode_native[grid_index],
        mode_changes_in_interval=np.array([np.any(mode_native[i:i + step] != mode_native[i]) for i in grid_index]).astype(np.int8),
        mocap_tracked=valid.astype(np.int8),
        x_causal=x_causal, euler_causal=euler_causal, causal_tracked=causal_valid.astype(np.int8),
    )
    native_valid = centred.valid & (centred.frame >= first) & (centred.frame <= last)
    native_x = np.column_stack([centred.velocity_body, centred.rates_body])
    fit_valid = centred.valid[sel]
    diagnostics = dict(
        name=name, camera_rate_hz=nominal, model_rate_hz=MODEL_RATE_HZ, decimation=step, samples=int(len(grid_index)),
        clock=dict(origin_log_time_s=clock.origin_s, log_seconds_per_frame=clock.period_s, rate_from_log_clock_hz=clock.rate_hz,
                   jitter_std_ms=clock.jitter_std_s * 1e3, dropped_frames=clock.dropped_frames, raw_messages=int(len(t_odom)),
                   segments=clock.segments),
        validity=dict(valid_fraction=float(valid.mean()), causal_valid_fraction=float(causal_valid.mean()),
                      safe_fraction=float(np.mean(record["flight_mode"] == 1))),
        fit_residual=dict(position_rms_mm=(np.nanmedian(centred.position_residual[sel][fit_valid], axis=0) * 1e3).tolist(),
                          rotation_rms_deg=float(np.rad2deg(np.nanmedian(centred.rotation_residual[sel][fit_valid])))),
        native_power_above_model_nyquist=dict(
            body_rates=power_above(native_x[:, 3:6], native_valid, nominal, (MODEL_RATE_HZ / 2, 20.0)),
            body_velocity=power_above(native_x[:, :3], native_valid, nominal, (MODEL_RATE_HZ / 2, 20.0))),
        smoother=dict(window_frames=config.window_frames, window_s=config.window_frames / nominal,
                      causal_window_frames=causal_config.window_frames,
                      amplitude_retained={f"{f:g}_hz": float(v) for f, v in zip((2, 5, 10, 15, 20, 30),
                          polynomial_smoother_response(config, nominal, np.array([2, 5, 10, 15, 20, 30]))["smoothing"])}),
    )
    return record, diagnostics
