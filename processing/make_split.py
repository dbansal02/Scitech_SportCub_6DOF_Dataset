#!/usr/bin/env python3
"""Regenerate the train / validation / test assignment and check it against the frozen processed/split.json.

The split was written once, before any fitting. Rules:
  Manual runs are cut into blocks of 3-10 s, with a 0.5 s guard dropped between neighbouring blocks so
  that no window or arc straddles two roles. Each block gets an excitation label from its stick content
  (stick-rate RMS: single channel if the top channel is >= 1.8x the next; quiet if below 0.6 1/s;
  otherwise mixed). Within each (airframe x label) stratum, blocks are ordered by record (in the order
  given by `split_order` in processed/records/manifest.json, the order used when the split was drawn) and by time;
  k = round(n/4) blocks (at least 1 when n >= 3) are held out, evenly spaced in time and alternating
  test / validation (test first).

Run:  python processing/make_split.py      (exit code 0 = identical to processed/split.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "processed" / "records"
SPLIT = ROOT / "processed" / "split.json"
FS = 60.0
BLOCK_MAX_S, BLOCK_MIN_S, GUARD_S = 10.0, 3.0, 0.5
HOLD_FRACTION = 0.25
CHANNELS = ("throttle", "elevator", "aileron", "rudder")
DOMINANCE = 1.8        # a block is single-channel if its top channel's activity is >= 1.8x the next
ACTIVE_FLOOR = 0.6     # stick-rate RMS [1/s] below which a channel counts as idle


def load(name):
    return dict(np.load(REC / f"{name}.npz"))


def blocks_of_run(a: int, b: int) -> list[tuple[int, int]]:
    L = (b - a) / FS
    n = max(1, int(np.ceil((L + GUARD_S) / (BLOCK_MAX_S + GUARD_S))))
    g = int(round(GUARD_S * FS))
    seg = (b - a - (n - 1) * g) / n
    if seg / FS < BLOCK_MIN_S:
        n, seg = 1, b - a
    out, s = [], float(a)
    for _ in range(n):
        out.append((int(round(s)), int(round(s + seg))))
        s += seg + g
    return out


def activity(u: np.ndarray) -> np.ndarray:
    """Stick-rate RMS per channel (1/s); a static trim offset scores 0."""
    return np.sqrt(np.mean((np.diff(u, axis=0) * FS) ** 2, axis=0))


def label_of(u: np.ndarray) -> str:
    act = activity(u)
    order = np.argsort(act)[::-1]
    if act[order[0]] < ACTIVE_FLOOR:
        return "quiet"
    if act[order[0]] >= DOMINANCE * act[order[1]]:
        return CHANNELS[order[0]]
    return "mixed"


def main() -> int:
    manifest = json.loads((REC / "manifest.json").read_text())
    recs = {r["name"]: r for r in manifest["records"]}
    blocks = []
    for name, meta in recs.items():
        d = load(name)
        for a, b in d["manual_runs"]:
            for s, e in blocks_of_run(int(a), int(b)):
                u = d["u_cmd"][s:e]
                blocks.append(dict(record=name, airframe=meta["airframe"], start=s, stop=e, label=label_of(u)))
    strata: dict[tuple, list] = {}
    for blk in blocks:
        strata.setdefault((blk["airframe"], blk["label"]), []).append(blk)
    for key, lst in strata.items():
        lst.sort(key=lambda z: (recs[z["record"]]["split_order"], z["start"]))
        n = len(lst)
        k = int(round(HOLD_FRACTION * n))
        if n >= 3:
            k = max(k, 1)
        held = [int((j + 0.5) * n / k) for j in range(k)] if k else []
        for blk in lst:
            blk["role"] = "train"
        for j, i in enumerate(held):
            lst[i]["role"] = "test" if j % 2 == 0 else "validation"

    frozen = json.loads(SPLIT.read_text())
    key = lambda b: (b["record"], b["start"], b["stop"], b["label"], b["role"])
    ref = sorted(key(b) for b in frozen["blocks"] if b["record"] in recs)
    new = sorted(key(b) for b in blocks)
    secs = {r: round(sum((b["stop"] - b["start"]) / FS for b in blocks if b["role"] == r), 1)
            for r in ("train", "validation", "test")}
    print(f"{len(new)} blocks regenerated; roles [s]: {secs}")
    if new != ref:
        print("MISMATCH with processed/split.json:")
        for x in sorted(set(new) ^ set(ref)):
            print("  ", "new" if x in new else "frozen", x)
        return 1
    print("identical to the frozen processed/split.json (all blocks of the released records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
