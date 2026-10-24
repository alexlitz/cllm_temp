#!/usr/bin/env python3
"""V6 — re-test the wave-1 CAM verdicts on BROAD batteries.

Original claims (t2_patching.py cam_patches, ONE 4-row store / 5-query set):
  (a) zeroing ONE match lane kills EVERY read (the exact-match test requires
      score == 8)     [CATASTROPHIC, matches informed prediction]
  (b) temperature 40 -> 1 changes NOTHING (select realized by ARGMAX + exact
      test, not the softmax weights)   [NO-EFFECT]
  (c) zeroing the declared Parameter value_read is a NO-EFFECT (census-
      decorative — never read by forward)

Batteries: 128 sets x 16 stored rows x 16 queries per family (2048 reads):
random_unique, duplicates (latest-write-wins), all_miss, near_collision
(queries one nibble off a stored row).  Lanes k=0..7 each.  Temps
{40, 1, 0.1, 1e6, -40}.  Also record the softmax PATTERN change at temp=1
(the visible-but-inert softmax).
"""
from __future__ import annotations

import os
import sys

import torch

_BAT = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from examples.clever_realtime_cells import MemoryCAMCell
from analysis.interpretability.battery.batteries import SEEDS, cam_sets


def _reads(cam, sets):
    return [cam.read(torch.as_tensor(sa), torch.as_tensor(sv),
                     torch.as_tensor(q)).tolist()
            for sa, sv, q in sets]


def _latest_wins_expected(sa, sv, q):
    """machine-level semantics: latest write wins on duplicate addresses,
    0 on miss."""
    last = {}
    for a, v in zip(sa.tolist(), sv.tolist()):
        last[a] = v
    return [last.get(int(x), 0) for x in q.tolist()]


def run():
    out = {}
    fams = ["random_unique", "duplicates", "all_miss", "near_collision"]
    sets = {f: cam_sets(f, 128, SEEDS["cam"] + i) for i, f in enumerate(fams)}
    base = {f: _reads(MemoryCAMCell(torch.float32), s) for f, s in sets.items()}

    # sanity: base reads correct (latest-wins, ZFOD-0)
    for f in fams:
        exp = [_latest_wins_expected(sa, sv, q) for sa, sv, q in sets[f]]
        ok = sum(1 for g, e in zip(base[f], exp) if g == e)
        out[f"base_latest_wins_correct/{f}"] = f"{ok}/{len(exp)}"

    # (a) one lane zero -> every read 0
    for k in range(8):
        cell = MemoryCAMCell(torch.float32)
        with torch.no_grad():
            cell.match_lanes[k] = 0.0
        for f in fams:
            got = _reads(cell, sets[f])
            all_zero = all(v == 0 for row in got for v in row)
            out[f"lane{k}_zeroed/{f}"] = {
                "all_reads_zero": bool(all_zero),
                "n_reads": sum(len(r) for r in got),
                "n_matched_reads_killed":
                    sum(1 for row_b in base[f] for v in row_b if v != 0)}

    # (b) temperature sweeps: reads identical
    for temp in (40.0, 1.0, 0.1, 1.0e6, -40.0):
        cell = MemoryCAMCell(torch.float32, temp=temp)
        identical = all(_reads(cell, sets[f]) == base[f] for f in fams)
        out[f"temp={temp:g}"] = {"reads_identical_to_temp40": bool(identical)}

    # pattern-level: the softmax DOES soften at temp=1 (visible, inert)
    sa, sv, q = sets["random_unique"][0]
    for temp in (40.0, 1.0):
        cell = MemoryCAMCell(torch.float32, temp=temp)
        K = cell._addr_key(torch.as_tensor(sa))
        Q = cell._addr_key(torch.as_tensor(q))
        w = torch.softmax(cell.match_temp * (Q @ K.T), dim=-1)
        matched_rows = (Q @ K.T).max(-1).values == 8
        if matched_rows.any():
            wmax = float(w[matched_rows].max(-1).values.min())
        else:
            wmax = float("nan")
        out[f"softmax_pattern/temp={temp:g}"] = {
            "min_winner_weight_on_matched_query": wmax}

    # (c) value_read zeroed -> no-op (decorative parameter)
    cell = MemoryCAMCell(torch.float32)
    with torch.no_grad():
        cell.value_read.zero_()
    out["value_read_zeroed"] = {
        "reads_identical": all(_reads(cell, sets[f]) == base[f] for f in fams)}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
