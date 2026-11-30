"""Analytic body accelerations from the local cubic pose fit.

The EEM regressions need v_dot_b and omega_dot_b. These are taken from the SAME kind of
local cubic the reconstruction (`reconstruction.py`) fits to the raw 240 Hz poses, using the second-order
coefficient instead of the first:

    position     p(tau) = c0 + c1 tau + c2 tau^2 + c3 tau^3   ->  p_ddot = 2 c2
    orientation  R(tau) = R_ref Exp(r(tau)), r cubic           ->  r_dot = c1, r_ddot = 2 c2
    v_b        = R^T p_dot                 ->  v_dot_b     = R^T p_ddot - omega x v_b
    omega      = J_r(r) r_dot              ->  omega_dot_b = J_r(r) r_ddot + (dJ_r/dt) r_dot

dJ_r/dt is evaluated by a central difference of J_r along r_dot.

A second derivative from an INCOMPLETE window (frames missing near a short marker dropout) is
5-10x noisier than one from a complete window (checked on airframes A and B). The per-sample observed
frame count is therefore returned, and the loader uses for the EEM only the samples whose
window is complete. The validity rules are
those of `LocalFitConfig` (minimum samples, samples on each side, nearest observation).
Nothing is filtered afterwards.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from reconstruction import LocalFitConfig, right_jacobian_so3, _design  # data_processing/reconstruction.py


def local_cubic_accelerations(frame: np.ndarray, pos_ned: np.ndarray, quat_ned: np.ndarray, period_s: float,
                              query_frames: np.ndarray, config: LocalFitConfig) -> dict:
    """Body-frame v, v_dot, omega, omega_dot at `query_frames` (absolute frame indices)."""
    frame = np.asarray(frame, dtype=np.int64)
    offsets = config.offsets
    present = {int(f): i for i, f in enumerate(frame)}
    n = len(query_frames)
    out = {k: np.full((n, 3), np.nan) for k in ("v_b", "v_dot_b", "omega_b", "omega_dot_b")}
    valid = np.zeros(n, bool)
    count = np.zeros(n, np.int16)
    tau_full = offsets * period_s
    D_full = _design(tau_full, config.degree)
    pinv_full = np.linalg.pinv(D_full)
    for k, g in enumerate(np.asarray(query_frames, dtype=np.int64)):
        idx = [present.get(int(g + o), -1) for o in offsets]
        mask = np.array([i >= 0 for i in idx])
        cnt = mask.sum()
        count[k] = cnt
        left = mask[offsets < 0].sum(); right = mask[offsets > 0].sum()
        if cnt < config.min_samples or left < config.min_side_samples or right < config.min_side_samples:
            continue
        obs = np.flatnonzero(mask)
        nearest = obs[np.argmin(np.abs(offsets[obs]))]
        if abs(offsets[nearest]) > config.max_nearest_frames:
            continue
        rows = np.array([idx[j] for j in obs])
        pinv = pinv_full if cnt == len(offsets) else np.linalg.pinv(_design(tau_full[obs], config.degree))
        cp = pinv @ pos_ned[rows]                                   # (4,3)
        ref = Rotation.from_quat(quat_ned[idx[nearest]][[1, 2, 3, 0]])
        rel = (ref.inv() * Rotation.from_quat(quat_ned[rows][:, [1, 2, 3, 0]])).as_rotvec()
        cr = pinv @ rel                                             # (4,3)
        r0, rd, rdd = cr[0], cr[1], 2.0 * cr[2]
        R = (ref * Rotation.from_rotvec(r0)).as_matrix()
        J = right_jacobian_so3(r0[None])[0]
        h = 1e-4
        Jdot = (right_jacobian_so3((r0 + h * rd)[None])[0] - right_jacobian_so3((r0 - h * rd)[None])[0]) / (2 * h)
        omega = J @ rd
        v_b = R.T @ cp[1]
        out["v_b"][k] = v_b
        out["omega_b"][k] = omega
        out["v_dot_b"][k] = R.T @ (2.0 * cp[2]) - np.cross(omega, v_b)
        out["omega_dot_b"][k] = J @ rdd + Jdot @ rd
        valid[k] = True
    out["valid"] = valid
    out["count"] = count          # observed frames in the fit window (complete = config.window_frames)
    return out
