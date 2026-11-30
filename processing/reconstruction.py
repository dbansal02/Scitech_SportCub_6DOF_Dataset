"""Revised pose reconstruction from raw motion-capture and joystick streams.

Replaces the legacy chain (component interpolation -> boxcar averages ->
finite differences) with:

1. Frame-clock recovery.  Log timestamps are receive times with several
   milliseconds of jitter; the camera runs on a hardware clock.  Each pose
   message is assigned an integer frame index by dynamic programming with a
   per-drop penalty, and one linear clock ``t = a + b*k`` is fitted.  Poses
   then sit exactly on the frame grid; missing frames are gaps, not
   interpolated values.
2. Sign-consistent quaternions.  Frame conversion is applied per raw sample;
   the q/-q ambiguity is resolved on the raw sequence before any averaging.
3. One local cubic fit per grid frame, on actual frame times, for position
   and for orientation in the tangent space of the nearest observed rotation.
4. Body velocity and body rates are the analytic derivatives of those fits:
   ``v_b = R^T dp/dt`` and ``omega_b = J_r(r) dr/dt``.

No further low-pass filter is applied here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

ENU_TO_NED = Rotation.from_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FLU_TO_FRD = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))


# --------------------------------------------------------------------------- #
# 1. Frame-clock recovery
# --------------------------------------------------------------------------- #


@dataclass
class FrameClock:
    frame: np.ndarray            # integer frame index per raw message
    origin_s: float              # a: log time of frame 0
    period_s: float              # b: log seconds per frame
    jitter_std_s: float          # robust std of log-time residual
    residual_s: np.ndarray       # t_log - (a + b*frame)
    dropped_frames: int          # frames absent inside the recording span
    segments: int                # runs split at large gaps
    nominal_rate_hz: float
    notes: dict = field(default_factory=dict)

    @property
    def rate_hz(self) -> float:
        return 1.0 / self.period_s

    def frame_time_s(self, log_time_s: np.ndarray) -> np.ndarray:
        """Continuous frame coordinate of arbitrary log times."""
        return (np.asarray(log_time_s) - self.origin_s) / self.period_s


def _huber(e: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(e)
    return np.where(a <= delta, 0.5 * e**2, delta * (a - 0.5 * delta))


def _assign_drops(residual_units: np.ndarray, max_drops: int, penalty: float, delta: float) -> np.ndarray:
    """Dynamic program: non-decreasing drop count minimizing Huber cost + penalty per jump.

    ``residual_units[i]`` is ``(t_i - c - b*i) / (b)`` i.e. residual in frames, and a
    drop count ``d`` predicts residual ``d``; the cost uses ``(residual - d) / sigma``.
    """
    n = len(residual_units)
    states = np.arange(-max_drops, max_drops + 1)       # symmetric about the anchor
    n_states = len(states)
    cost = np.zeros(n_states)                            # free initial offset
    back = np.zeros((n, n_states), dtype=np.int16)
    for i in range(n):
        cummin = np.minimum.accumulate(cost)
        jump = cummin + penalty                          # best of any lower-or-equal state, plus one penalty
        positions = np.arange(n_states)
        jump_src = np.maximum.accumulate(np.where(cost == cummin, positions, 0))
        stay_better = cost <= jump
        new_cost = np.where(stay_better, cost, jump)
        back[i] = np.where(stay_better, positions, jump_src)
        e = (residual_units[i] - states) / delta
        cost = new_cost + _huber(e, 3.0)
    path = np.empty(n, dtype=np.int64)
    path[-1] = int(np.argmin(cost))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return states[path]


def refine_frames_with_pose(frame: np.ndarray, position: np.ndarray, reach: int = 3, support: int = 10) -> np.ndarray:
    """Move each detected drop to the sample placement whose local cubic position fit is tightest.

    Timing alone cannot decide whether a late-arriving message before a dropped
    frame is the delayed sample or the one after the drop; the position track can.
    """
    frame = np.array(frame, dtype=np.int64)
    position = np.asarray(position, dtype=float)
    n = len(frame)
    jumps = np.flatnonzero(np.diff(frame) > 1) + 1          # first sample after each drop
    for j in jumps:
        lo, hi = max(0, j - support), min(n, j + support)
        block = position[lo:hi]
        if not np.isfinite(block).all():
            continue
        best_cost, best_frames = np.inf, frame[lo:hi].copy()
        for m in range(max(lo + 1, j - reach), min(hi, j + reach + 1)):
            candidate = frame[lo:hi].copy()
            if m < j:
                candidate[m - lo:j - lo] += 1
            elif m > j:
                candidate[j - lo:m - lo] -= 1
            if np.any(np.diff(candidate) <= 0):
                continue
            tau = (candidate - frame[j]).astype(float)
            design = _design(tau, 3)
            coef, *_ = np.linalg.lstsq(design, block, rcond=None)
            cost = float(np.sum((block - design @ coef) ** 2))
            if np.isfinite(cost) and cost < best_cost * (1 - 1e-9):
                best_cost, best_frames = cost, candidate
        frame[lo:hi] = best_frames
    return frame


def recover_frame_clock(
    log_time_s: np.ndarray,
    nominal_rate_hz: float,
    position: np.ndarray | None = None,
    split_gap_s: float = 0.015,
    drop_penalty: float = 12.0,
    iterations: int = 3,
) -> FrameClock:
    t = np.asarray(log_time_s, dtype=float)
    n = len(t)
    b = 1.0 / nominal_rate_hz
    dt = np.diff(t)
    cuts = np.flatnonzero(dt > split_gap_s)
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts + 1, n]

    frame = np.arange(n, dtype=np.int64)
    sigma = 0.5 * b
    a = t[0]
    for _ in range(iterations):
        # (i) drop assignment inside each segment, using the current period
        local_index = np.empty(n, dtype=np.int64)
        for s, e in zip(starts, ends):
            m = e - s
            idx = np.arange(m)
            if m < 4:
                local_index[s:e] = idx
                continue
            span_frames = (t[e - 1] - t[s]) / b
            max_drops = int(np.ceil(span_frames - (m - 1))) + 6
            max_drops = max(2, min(max_drops, 400))
            c = np.median(t[s:e] - b * idx)
            d = np.zeros(m, dtype=np.int64)
            for _inner in range(2):
                units = (t[s:e] - c - b * idx) / b
                d = _assign_drops(units, max_drops, drop_penalty, sigma / b)
                c = np.median(t[s:e] - b * (idx + d))
            local_index[s:e] = idx + d - d[0]
        # (ii) absolute anchoring of each segment: median offsets relative to the first segment
        offsets = np.zeros(n, dtype=np.int64)
        anchor = None
        for s, e in zip(starts, ends):
            c = np.median(t[s:e] - b * local_index[s:e])
            if anchor is None:
                anchor = c
            offsets[s:e] = int(np.round((c - anchor) / b))
        frame = local_index + offsets
        for s in starts[1:]:                       # rounding must never fold a segment onto the previous one
            if frame[s] <= frame[s - 1]:
                frame[s:] += frame[s - 1] + 1 - frame[s]
        frame -= frame[0]
        if position is not None:
            frame = refine_frames_with_pose(frame, position)
        # (iii) global linear clock refit on all messages
        design = np.column_stack([np.ones(n), frame])
        a, b = np.linalg.lstsq(design, t, rcond=None)[0]
        residual = t - (a + b * frame)
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    residual = t - (a + b * frame)
    span = int(frame[-1] - frame[0] + 1)
    return FrameClock(
        frame=frame,
        origin_s=float(a),
        period_s=float(b),
        jitter_std_s=float(sigma),
        residual_s=residual,
        dropped_frames=int(span - n),
        segments=int(len(starts)),
        nominal_rate_hz=float(nominal_rate_hz),
        notes={
            "split_gap_s": split_gap_s,
            "drop_penalty": drop_penalty,
            "residual_p01_p50_p99_ms": (np.quantile(residual, [0.01, 0.5, 0.99]) * 1e3).tolist(),
            "residual_over_half_period": int(np.sum(np.abs(residual) > 0.5 * b)),
        },
    )


# --------------------------------------------------------------------------- #
# 2. Frame conversion with sign continuity on the raw sequence
# --------------------------------------------------------------------------- #


def align_quaternion_signs(q: np.ndarray) -> np.ndarray:
    """Flip signs so consecutive scalar-first quaternions have non-negative dot product."""
    q = np.array(q, dtype=float)
    dots = np.sum(q[1:] * q[:-1], axis=1)
    signs = np.r_[1.0, np.cumprod(np.where(dots < 0.0, -1.0, 1.0))]
    return q * signs[:, None]


def raw_pose_to_ned(pos_enu: np.ndarray, quat_flu_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample ENU/FLU -> NED/FRD; returns positions and sign-aligned scalar-first quaternions."""
    r_flu = Rotation.from_quat(np.asarray(quat_flu_wxyz)[:, [1, 2, 3, 0]])
    r_ned = ENU_TO_NED * r_flu * FLU_TO_FRD
    q_ned = r_ned.as_quat()[:, [3, 0, 1, 2]]
    pos_ned = np.asarray(pos_enu) @ ENU_TO_NED.as_matrix().T
    return pos_ned, align_quaternion_signs(q_ned)


# --------------------------------------------------------------------------- #
# 3./4. Local cubic fit and analytic derivatives
# --------------------------------------------------------------------------- #


def right_jacobian_so3(r: np.ndarray) -> np.ndarray:
    """J_r(r) such that d/dt Exp(r(t)) = Exp(r) [J_r(r) rdot]_x, batched over rows."""
    r = np.asarray(r, dtype=float)
    theta = np.linalg.norm(r, axis=-1)
    eye = np.broadcast_to(np.eye(3), r.shape + (3,))
    rx = np.zeros(r.shape + (3,))
    rx[..., 0, 1] = -r[..., 2]; rx[..., 0, 2] = r[..., 1]
    rx[..., 1, 0] = r[..., 2];  rx[..., 1, 2] = -r[..., 0]
    rx[..., 2, 0] = -r[..., 1]; rx[..., 2, 1] = r[..., 0]
    small = theta < 1e-6
    th = np.where(small, 1.0, theta)
    c1 = np.where(small, 0.5, (1.0 - np.cos(th)) / th**2)
    c2 = np.where(small, 1.0 / 6.0, (th - np.sin(th)) / th**3)
    return eye - c1[..., None, None] * rx + c2[..., None, None] * (rx @ rx)


@dataclass
class LocalFitConfig:
    half_window_frames: int = 12      # window = 2h+1 frames (0.104 s at 240 Hz, -3 dB at 10.3 Hz)
    degree: int = 3
    min_samples: int = 16             # of 2h+1
    min_side_samples: int = 4         # on each side of the grid frame
    max_nearest_frames: int = 6       # nearest observation must be this close
    causal: bool = False              # window ends at the grid frame (forecast initialisation)

    @property
    def window_frames(self) -> int:
        return 2 * self.half_window_frames + 1

    @property
    def offsets(self) -> np.ndarray:
        if self.causal:
            return np.arange(-(self.window_frames - 1), 1)
        return np.arange(-self.half_window_frames, self.half_window_frames + 1)


@dataclass
class Reconstruction:
    frame: np.ndarray                # grid frame index
    position: np.ndarray             # (N,3) NED
    velocity_body: np.ndarray        # (N,3)
    quaternion: np.ndarray           # (N,4) scalar-first, sign-continuous
    rates_body: np.ndarray           # (N,3)
    valid: np.ndarray                # (N,) bool
    samples_in_window: np.ndarray    # (N,)
    position_residual: np.ndarray    # (N,3) rms of raw minus fit over the window, NaN if invalid
    rotation_residual: np.ndarray    # (N,) rms angle (rad)


def _design(tau: np.ndarray, degree: int) -> np.ndarray:
    return np.vander(tau, degree + 1, increasing=True)


def local_cubic_reconstruction(
    frame: np.ndarray,
    pos_ned: np.ndarray,
    quat_ned: np.ndarray,
    period_s: float,
    config: LocalFitConfig = LocalFitConfig(),
) -> Reconstruction:
    """Fit position and tangent-space orientation with a local polynomial at every grid frame."""
    frame = np.asarray(frame, dtype=np.int64)
    if np.any(np.diff(frame) <= 0):
        raise ValueError("frame indices must be strictly increasing")
    offsets = config.offsets
    pad_left, pad_right = int(-offsets[0]), int(offsets[-1])
    grid = np.arange(frame[0], frame[-1] + 1)
    n_grid = len(grid)

    # Dense per-frame arrays with NaN for missing frames.
    dense_pos = np.full((n_grid, 3), np.nan)
    dense_q = np.full((n_grid, 4), np.nan)
    slot = frame - frame[0]
    dense_pos[slot] = pos_ned
    dense_q[slot] = quat_ned
    present = np.zeros(n_grid, dtype=bool)
    present[slot] = True

    # Nearest observed frame for each grid frame (reference rotation).
    nearest = np.searchsorted(frame, grid)
    nearest = np.clip(nearest, 1, len(frame) - 1)
    left, right = frame[nearest - 1], frame[nearest]
    choose_left = np.abs(grid - left) <= np.abs(right - grid)
    ref_index = np.where(choose_left, nearest - 1, nearest)
    ref_index[grid <= frame[0]] = 0
    nearest_dist = np.abs(frame[ref_index] - grid)
    ref_rotation = Rotation.from_quat(quat_ned[ref_index][:, [1, 2, 3, 0]])

    tau_full = offsets * period_s
    pinv_full = np.linalg.pinv(_design(tau_full, config.degree))    # (deg+1, W)

    # Counts and validity.
    pad = np.r_[np.zeros(pad_left, bool), present, np.zeros(pad_right, bool)]
    windows = np.lib.stride_tricks.sliding_window_view(pad, config.window_frames)   # (n_grid, W)
    counts = windows.sum(axis=1)
    left_counts = windows[:, :pad_left].sum(axis=1)
    right_counts = windows[:, pad_left + 1:].sum(axis=1)
    valid = (counts >= config.min_samples) & (nearest_dist <= config.max_nearest_frames)
    if pad_left:
        valid &= left_counts >= config.min_side_samples
    if pad_right:
        valid &= right_counts >= config.min_side_samples
    complete = counts == config.window_frames

    position = np.full((n_grid, 3), np.nan)
    velocity = np.full((n_grid, 3), np.nan)
    rotvec = np.full((n_grid, 3), np.nan)
    rotvec_dot = np.full((n_grid, 3), np.nan)
    pos_resid = np.full((n_grid, 3), np.nan)
    rot_resid = np.full(n_grid, np.nan)

    # Fast path: complete windows -> fixed pseudo-inverse applied to shifted arrays.
    pad_pos = np.r_[np.full((pad_left, 3), np.nan), dense_pos, np.full((pad_right, 3), np.nan)]
    pos_windows = np.lib.stride_tricks.sliding_window_view(pad_pos, config.window_frames, axis=0)  # (n_grid,3,W)
    ref_inv = ref_rotation.inv()
    pad_q = np.r_[np.full((pad_left, 4), np.nan), dense_q, np.full((pad_right, 4), np.nan)]
    q_windows = np.lib.stride_tricks.sliding_window_view(pad_q, config.window_frames, axis=0)      # (n_grid,4,W)

    idx_fast = np.flatnonzero(complete & valid)
    if len(idx_fast):
        pw = pos_windows[idx_fast]                                        # (m,3,W)
        coef = np.einsum("cw,mdw->mdc", pinv_full, pw)                    # (m,3,deg+1)
        position[idx_fast] = coef[:, :, 0]
        velocity[idx_fast] = coef[:, :, 1]
        fit = np.einsum("mdc,wc->mdw", coef, _design(tau_full, config.degree))
        pos_resid[idx_fast] = np.sqrt(np.mean((pw - fit) ** 2, axis=2))
        # tangent-space rotation windows relative to the reference rotation
        rel = np.empty((len(idx_fast), config.window_frames, 3))
        for j in range(config.window_frames):
            qj = q_windows[idx_fast][:, :, j]
            rj = Rotation.from_quat(qj[:, [1, 2, 3, 0]])
            rel[:, j] = (ref_inv[idx_fast] * rj).as_rotvec()
        coef_r = np.einsum("cw,mwd->mdc", pinv_full, rel)                 # (m,3,deg+1)
        rotvec[idx_fast] = coef_r[:, :, 0]
        rotvec_dot[idx_fast] = coef_r[:, :, 1]
        fit_r = np.einsum("mdc,wc->mwd", coef_r, _design(tau_full, config.degree))
        rot_resid[idx_fast] = np.sqrt(np.mean(np.sum((rel - fit_r) ** 2, axis=2), axis=1))

    # Slow path: incomplete but valid windows near gaps.
    idx_slow = np.flatnonzero(valid & ~complete)
    for g in idx_slow:
        mask = windows[g]
        tau = tau_full[mask]
        design = _design(tau, config.degree)
        pw = pos_windows[g][:, mask].T                                    # (k,3)
        coef, *_ = np.linalg.lstsq(design, pw, rcond=None)
        position[g] = coef[0]
        velocity[g] = coef[1]
        pos_resid[g] = np.sqrt(np.mean((pw - design @ coef) ** 2, axis=0))
        qw = q_windows[g][:, mask].T                                      # (k,4)
        rel = (ref_inv[g] * Rotation.from_quat(qw[:, [1, 2, 3, 0]])).as_rotvec()
        coef_r, *_ = np.linalg.lstsq(design, rel, rcond=None)
        rotvec[g] = coef_r[0]
        rotvec_dot[g] = coef_r[1]
        rot_resid[g] = np.sqrt(np.mean(np.sum((rel - design @ coef_r) ** 2, axis=1)))

    # Compose orientation, body velocity, body rates.
    quaternion = np.full((n_grid, 4), np.nan)
    rates = np.full((n_grid, 3), np.nan)
    vb = np.full((n_grid, 3), np.nan)
    ok = np.flatnonzero(valid)
    if len(ok):
        rot = ref_rotation[ok] * Rotation.from_rotvec(rotvec[ok])
        q = rot.as_quat()[:, [3, 0, 1, 2]]
        # sign continuity along the grid, anchored on the raw sequence convention
        q *= np.sign(np.sum(q * quat_ned[ref_index[ok]], axis=1))[:, None]
        quaternion[ok] = q
        jac = right_jacobian_so3(rotvec[ok])
        rates[ok] = np.einsum("nij,nj->ni", jac, rotvec_dot[ok])
        vb[ok] = np.einsum("nji,nj->ni", rot.as_matrix(), velocity[ok])   # R^T v
    return Reconstruction(
        frame=grid, position=position, velocity_body=vb, quaternion=quaternion,
        rates_body=rates, valid=valid, samples_in_window=counts,
        position_residual=pos_resid, rotation_residual=rot_resid,
    )


def euler_from_quaternion(q: np.ndarray) -> np.ndarray:
    q0, q1, q2, q3 = np.asarray(q).T
    roll = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1**2 + q2**2))
    pitch = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    yaw = np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2**2 + q3**2))
    return np.column_stack([roll, pitch, yaw])


def polynomial_smoother_response(config: LocalFitConfig, rate_hz: float, freq_hz: np.ndarray) -> dict[str, np.ndarray]:
    """Amplitude response of the complete-window smoother and derivative operator."""
    tau = config.offsets / rate_hz
    pinv = np.linalg.pinv(_design(tau, config.degree))
    w0, w1 = pinv[0], pinv[1]
    omega = 2 * np.pi * np.asarray(freq_hz)
    kernel = np.exp(-1j * np.outer(omega, tau))
    smooth = np.abs(kernel @ w0)
    deriv = np.abs(kernel @ w1)
    # evaluation point is tau = 0 for both centred and causal windows, so no phase reference shift is needed
    ideal = np.where(omega > 0, omega, np.nan)
    return {"freq_hz": np.asarray(freq_hz), "smoothing": smooth, "derivative": deriv,
            "derivative_relative_to_ideal": deriv / ideal,
            "smoothing_noise_gain": float(np.sqrt(np.sum(w0**2))),
            "derivative_noise_gain_per_s": float(np.sqrt(np.sum(w1**2)))}
