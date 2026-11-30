#!/usr/bin/env python3
"""Manual-mode dataset: raw ROS 2 bags -> outputs/records/*.npz.

Each source rosbag is reconstructed with the pipeline in `reconstruction.py` / `export_model_data.py`
(copied unchanged from the authors' companion package):
  * the 240 Hz camera clock is recovered,
  * a sign-consistent, rotation-aware 25-frame local cubic is fitted,
  * the model grid is 60 Hz, with interval-mean ZOH commands,
  * no low-pass filter is applied.
The full record is written, SAFE samples included, together with the manual-mode gate
and the list of qualifying runs. What the fit uses is therefore an explicit, inspectable
subset, not a silent crop.

Manual gate (per 60 Hz sample):
    flight_mode == 0  &  mocap_tracked  &  1.5 < V < 14 m/s  &  no mode change in the interval
    &  inside the record's usable time window (when one is set)
Contiguous gated runs of at least MIN_RUN_S are kept.

Only 240 Hz sources are used. The April/May/January bags stream at ~100 Hz with irregular
arrivals, the frame clock cannot be recovered from them, and they are excluded.

Run (needs the raw bags from the release, unzipped into rosbags/; writes outputs/records/, compare with processed/records/):
    python processing/build_manual_dataset.py [--raw-root rosbags]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_model_data as acc  # noqa: E402
from reconstruction import LocalFitConfig  # noqa: E402
from accelerations import local_cubic_accelerations  # noqa: E402

RAW_ROOT = ROOT / "rosbags"
OUT_DIR = ROOT / "outputs" / "records"
CACHE_DIR = ROOT / "outputs" / "bag_cache"

V_LO, V_HI = 1.5, 14.0
MIN_RUN_S = 3.0

# record name -> (bag folder under --raw-root, session, airframe, excitation, usable window [s] or None)
# Airframes A, B, C as in the paper.
FLIGHTS = {
    "A1_free": ("A1_free", "2026-06-30", "A", "free maneuvering, all four channels", None),
    "A2_free": ("A2_free", "2026-06-30", "A", "free maneuvering", None),
    "A3_free": ("A3_free", "2026-06-30", "A", "free maneuvering with quiet segments", None),
    "B1_circuit": ("B1_circuit", "2026-08-03", "B", "trimmed circuits", None),
    "B2_circuit": ("B2_circuit", "2026-08-03", "B", "trimmed circuits with throttle changes", None),
    "B3_circuit": ("B3_circuit", "2026-08-03", "B", "single circuit segment", None),
    "C1_elevator": ("C1_elevator", "2026-08-03", "C", "elevator and aileron inputs", None),
    "C2_throttle": ("C2_throttle", "2026-08-03", "C", "throttle inputs", None),
    "C3_rudder": ("C3_rudder", "2026-08-03", "C", "rudder inputs", None),
}
# Analytic-acceleration fits for the EEM: the same 25-frame cubic as the states, and a
# 49-frame (0.204 s) variant with bandwidth close to the legacy 0.21 s Savitzky-Golay.
ACCEL_FITS = {
    "w25": LocalFitConfig(),
    "w49": LocalFitConfig(half_window_frames=24, min_samples=32, min_side_samples=8),
}

# Airframe B: records B1 and B2 precede a light ground contact on an unreleased flight; B3 follows it after a
# re-trim. They are kept as one airframe; per-airframe trim offsets absorb small trim changes.


JITTER_LIMIT_MS = 3.0      # every clean bag recovers at 0.6-1.8 ms; above this the global clock is rejected
PIECE_GAP_S = 0.25         # piecewise clock: independent linear clock between message gaps longer than this
MIN_SPLIT_GAP_S = 0.03     # a failing piece is bisected only at a real gap (> ~7 frames)
RATE_TOLERANCE = 2e-4      # a piece whose own clock is off 240 Hz by more than this is 'clock suspect'


class PiecewiseClock:
    """FrameClock-compatible clock with one linear (a_j, b_j) per gap-free piece.

    Used only when the single global clock fails, e.g. after long tracking blackouts with
    receive-latency steps across them (none of the released records needs it).  Within each piece the global recovery is applied unchanged; pieces are
    joined by the log-time gap rounded to whole frames.  The frame offset across a gap is
    therefore uncertain by about one frame, which only affects samples inside the gap, and
    those are invalid anyway.
    """

    def __init__(self, t: np.ndarray, nominal: float, position: np.ndarray, base_recover):
        # Split at every gap > PIECE_GAP_S, then keep bisecting any piece whose own clock still fails
        # the jitter limit at its largest internal gap (> MIN_SPLIT_GAP_S), until every piece passes.
        cut = np.flatnonzero(np.diff(t) > PIECE_GAP_S)
        todo = list(zip(np.r_[0, cut + 1], np.r_[cut + 1, len(t)]))
        fitted = {}
        while todo:
            s, e = todo.pop()
            if e - s < 50:
                fitted[(s, e)] = None
                continue
            c = base_recover(t[s:e], nominal, position=position[s:e])
            gaps = np.diff(t[s:e])
            k = int(np.argmax(gaps))
            if c.jitter_std_s * 1e3 > JITTER_LIMIT_MS and gaps[k] > MIN_SPLIT_GAP_S:
                todo += [(s, s + k + 1), (s + k + 1, e)]
            else:
                fitted[(s, e)] = c
        bounds = sorted(fitted)
        starts = np.array([b[0] for b in bounds]); ends = np.array([b[1] for b in bounds])
        frame = np.empty(len(t), dtype=np.int64)
        resid = np.empty(len(t))
        self.pieces = []           # (t_start, t_end, a, b, frame_offset)
        self.piece_frames = []     # (first frame, last frame, messages, clock_suspect)
        offset, prev_end_t, prev_last = 0, None, None
        jit, w = [], []
        for s, e in zip(starts, ends):
            c = fitted[(s, e)]
            if c is not None:
                a, b, local = c.origin_s, c.period_s, c.frame
                jit.append(c.jitter_std_s); w.append(e - s)
            else:
                b = 1.0 / nominal
                local = np.round((t[s:e] - t[s]) / b).astype(np.int64)
                a = float(np.median(t[s:e] - b * local))
            if prev_last is not None:
                offset = prev_last + max(1, int(round((t[s] - prev_end_t) * nominal)))
            frame[s:e] = local + offset
            resid[s:e] = t[s:e] - (a + b * local)
            self.pieces.append((float(t[s]), float(t[e - 1]), float(a), float(b), int(offset)))
            self.piece_frames.append((int(frame[s]), int(frame[e - 1]), int(e - s),
                                      bool(c is not None and abs(1.0 / (b * nominal) - 1.0) > RATE_TOLERANCE)))
            prev_end_t, prev_last = t[e - 1], int(frame[e - 1])
        self.frame = frame
        self.residual_s = resid
        self.nominal_rate_hz = float(nominal)
        self.period_s = float(np.average([p[3] for p, n in zip(self.pieces, np.diff(np.r_[starts, len(t)]))],
                                         weights=np.diff(np.r_[starts, len(t)])))
        self.origin_s = float(self.pieces[0][2])
        self.jitter_std_s = float(np.average(jit, weights=w)) if jit else float("nan")
        self.dropped_frames = int(frame[-1] - frame[0] + 1 - len(t))
        self.segments = len(self.pieces)
        self.notes = {"piecewise": True, "piece_gap_s": PIECE_GAP_S, "pieces": len(self.pieces),
                      "residual_p01_p50_p99_ms": (np.quantile(resid, [0.01, 0.5, 0.99]) * 1e3).tolist()}

    @property
    def rate_hz(self) -> float:
        return 1.0 / self.period_s

    def frame_time_s(self, log_time_s: np.ndarray) -> np.ndarray:
        t = np.asarray(log_time_s, dtype=float)
        starts = np.array([p[0] for p in self.pieces])
        j = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.pieces) - 1)
        a = np.array([p[2] for p in self.pieces])[j]
        b = np.array([p[3] for p in self.pieces])[j]
        off = np.array([p[4] for p in self.pieces])[j]
        return (t - a) / b + off


def robust_clock_factory(base_recover, log: dict):
    """Global clock if it is clean, else the piecewise clock (decision recorded in `log`)."""
    def recover(t, nominal, position=None, **kw):
        c = base_recover(t, nominal, position=position, **kw)
        log["global_jitter_ms"] = c.jitter_std_s * 1e3
        log["global_rate_hz"] = c.rate_hz
        if c.jitter_std_s * 1e3 <= JITTER_LIMIT_MS:
            log["clock"] = "global"
            return c
        pc = PiecewiseClock(np.asarray(t, float), nominal, position, base_recover)
        log["clock"] = f"piecewise ({pc.segments} pieces)"
        log["pieces"] = pc.piece_frames
        return pc
    return recover


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runs_of(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    e = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if b - a >= min_len]


def manual_gate(rec: dict, window: tuple[float, float] | None) -> np.ndarray:
    v = rec["x"][:, 3:6]
    speed = np.linalg.norm(v, axis=1)
    gate = ((rec["flight_mode"] == 0) & (rec["mocap_tracked"] == 1) & (rec["mode_changes_in_interval"] == 0)
            & np.isfinite(speed) & (speed > V_LO) & (speed < V_HI))
    if window is not None:
        gate &= (rec["time_s"] >= window[0]) & (rec["time_s"] <= window[1])
    return gate


def main() -> int:
    global RAW_ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT, help="folder holding the bag folders listed in FLIGHTS")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--only", nargs="*", default=None, help="subset of record names")
    args = ap.parse_args()
    RAW_ROOT = args.raw_root
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = LocalFitConfig()  # 25-frame centred cubic
    causal = LocalFitConfig(half_window_frames=18, causal=True, min_samples=int(0.65 * 37), min_side_samples=8)
    fs = acc.MODEL_RATE_HZ
    manifest = dict(
        schema="scitech.manual-grid.v2", rate_hz=fs, state_names=acc.STATE_NAMES, input_names=acc.INPUT_NAMES,
        euler_names=acc.EULER_NAMES,
        preprocessing="processing/ (frame-clock recovery, 25-frame local cubic, 60 Hz grid, no filter)",
        command_semantics="u_cmd = mean of zero-order-held stick over [t_k, t_k+1); throttle in [0,1], "
                          "elevator/aileron/rudder in [-1,1] (stick, upstream of the receiver)",
        gate=dict(flight_mode=0, mocap_tracked=1, mode_change_in_interval=0, speed_mps=[V_LO, V_HI],
                  min_run_s=MIN_RUN_S),
        receiver_note="Manual mode still has the receiver's rate-gyro correction active (visible on the surfaces, "
                      "cannot be disabled); identified parameters are effective manual-mode values.",
        records=[])

    names = args.only or list(FLIGHTS)
    for name in names:
        folder, session, airframe, excitation, window = FLIGHTS[name]
        bags = sorted((RAW_ROOT / folder).glob("*.mcap"))
        if len(bags) != 1:
            raise SystemExit(f"{name}: expected one .mcap in {RAW_ROOT / folder}, found {len(bags)}")
        bag, checksum = acc.read_bag(bags[0], CACHE_DIR)
        clock_log: dict = {}
        base_recover = acc.recover_frame_clock
        acc.recover_frame_clock = robust_clock_factory(base_recover, clock_log)
        captured: list = []
        base_fit = acc.local_cubic_reconstruction

        def capturing_fit(frame, pos, quat, period, cfg):
            captured.append((frame, pos, quat, period, cfg))
            return base_fit(frame, pos, quat, period, cfg)
        acc.local_cubic_reconstruction = capturing_fit
        try:
            rec, diag = acc.process_flight(bag, name, config, causal)
        finally:
            acc.recover_frame_clock = base_recover
            acc.local_cubic_reconstruction = base_fit
        frame_raw, pos_raw, quat_raw, period, _ = next(c for c in captured if not c[4].causal)
        for tag, cfg in ACCEL_FITS.items():
            a = local_cubic_accelerations(frame_raw, pos_raw, quat_raw, period, rec["frame"], cfg)
            rec[f"v_dot_b_{tag}"] = a["v_dot_b"]
            rec[f"omega_dot_b_{tag}"] = a["omega_dot_b"]
            rec[f"accel_valid_{tag}"] = a["valid"].astype(np.int8)
            rec[f"accel_complete_{tag}"] = (a["count"] == cfg.window_frames).astype(np.int8)
            if tag == "w25":   # same fit as the exported states -> must reproduce them
                ok = a["valid"] & (rec["mocap_tracked"] == 1)
                diag["accel_consistency_w25"] = dict(
                    v_b_max_abs_diff=float(np.nanmax(np.abs(a["v_b"][ok] - rec["x"][ok, 3:6]))),
                    omega_b_max_abs_diff=float(np.nanmax(np.abs(a["omega_b"][ok] - rec["x"][ok, 10:13]))))
        diag["clock"]["method"] = clock_log["clock"]
        diag["clock"]["global_fit_jitter_ms"] = clock_log["global_jitter_ms"]
        diag["clock"]["global_fit_rate_hz"] = clock_log["global_rate_hz"]
        if "pieces" in clock_log:
            diag["clock"]["pieces"] = [dict(first_frame=a, last_frame=b, messages=n, clock_suspect=q)
                                       for a, b, n, q in clock_log["pieces"]]
        gate = manual_gate(rec, window)
        suspect = np.zeros_like(gate)
        for f0, f1, _n, bad in clock_log.get("pieces", []):
            if bad:
                suspect |= (rec["frame"] >= f0) & (rec["frame"] <= f1)
        gate &= ~suspect
        rec["clock_suspect"] = suspect.astype(np.int8)
        runs = runs_of(gate, int(round(MIN_RUN_S * fs)))
        run_mask = np.zeros_like(gate)
        for a, b in runs:
            run_mask[a:b] = True
        rec["manual_gate"] = gate.astype(np.int8)
        rec["manual_run_mask"] = run_mask.astype(np.int8)
        rec["manual_runs"] = np.asarray(runs, dtype=np.int64).reshape(-1, 2)
        out = args.out_dir / f"{name}.npz"
        np.savez_compressed(out, **rec)

        diag.update(record=name, source_bag=str(bags[0].relative_to(RAW_ROOT)), source_sha256=checksum,
                    session=session, airframe=airframe, excitation=excitation, usable_window_s=window,
                    manual=dict(gated_s=float(gate.sum() / fs), runs=len(runs),
                                clock_suspect_s=float(suspect.sum() / fs),
                                run_s=float(run_mask.sum() / fs),
                                longest_run_s=float(max((b - a for a, b in runs), default=0) / fs)))
        (args.out_dir / f"{name}.diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
        manifest["records"].append(dict(
            name=name, file=out.name, sha256=sha256(out), source_bag=diag["source_bag"], source_sha256=checksum,
            session=session, airframe=airframe, excitation=excitation, usable_window_s=window,
            samples=int(len(gate)), camera_rate_hz=diag["clock"]["rate_from_log_clock_hz"],
            jitter_std_ms=diag["clock"]["jitter_std_ms"], dropped_frames=diag["clock"]["dropped_frames"],
            clock_method=diag["clock"]["method"],
            tracked_fraction=diag["validity"]["valid_fraction"],
            manual_runs=[[a / fs, b / fs] for a, b in runs], manual_run_s=diag["manual"]["run_s"]))
        m = diag["manual"]
        print(f"{name:30s} {airframe:4s} camera {diag['clock']['rate_from_log_clock_hz']:.3f} Hz "
              f"jitter {diag['clock']['jitter_std_ms']:.2f} ms [{diag['clock']['method']}] | tracked {100*diag['validity']['valid_fraction']:4.1f}% | "
              f"manual runs {m['runs']:2d} = {m['run_s']:6.1f} s (longest {m['longest_run_s']:.1f} s)", flush=True)

    if args.only is None:
        manifest["total_manual_run_s"] = float(sum(r["manual_run_s"] for r in manifest["records"]))
        (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"total manual run time {manifest['total_manual_run_s']:.1f} s -> {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
