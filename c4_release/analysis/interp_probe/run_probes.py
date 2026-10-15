"""Probe runner — trains linear + MLP probes per (model x depth x variable),
BY-PROGRAM split (primary) + random split (same-program control), writes
results.json + markdown tables.  Analysis-only.

Splits are explicit in every record: n_train/n_test rows AND programs.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from analysis.interp_probe.probes import (
    train_linear, eval_linear, train_mlp, eval_mlp,
    chance_and_majority, _add_bias)

SHM = "/dev/shm/interp_probe"
M32 = 0xFFFFFFFF


def nibble(y32, i):
    return ((y32 >> (4 * i)) & 0xF).astype(np.int64)


def first_avail(depths, accs, thresh):
    for d, a in zip(depths, accs):
        if a is not None and a >= thresh:
            return int(d)
    return None


# --------------------------------------------------------------------------- #
# limb machines (fp64 / fp32): sweep + mixed datasets
# --------------------------------------------------------------------------- #
def probe_limb(machine):
    from analysis.interp_probe.capture_limb import FAM_OPS
    from c4_min import isa
    res = {}
    fams = FAM_OPS

    # ---- sweep: per-depth nibble availability (per-family for DIV/MUL) ----
    d = np.load(os.path.join(SHM, f"{machine}_sweep.npz"))
    # CUMULATIVE live-datapath state: depth d sees every stage <= d
    X = np.cumsum(d["X"], axis=1)
    prog, fam, a, b, ax = d["prog"], d["fam"], d["a"], d["b"], d["ax"]
    D = X.shape[1]
    def byte7(v):
        return ((v >> 24) & 0xFF).astype(np.int64)
    def pow2(v):
        return np.array([max(0, int(vv).bit_length() - 1) if vv else 0 for vv in v])
    vars_ = {
        "ax_nib0": (nibble(ax, 0), 16), "ax_nib1": (nibble(ax, 1), 16),
        "ax_nib7": (nibble(ax, 7), 16), "b_nib0": (nibble(b, 0), 16),
        "ax_byte7": (byte7(ax), 256), "ax_pow2": (pow2(ax), 32),
    }
    for vname, (y, K) in vars_.items():
        recs = []
        for dep in range(D):
            from analysis.interp_probe.probes import run_probe
            r = run_probe(X[:, dep, :], y, prog, K, mlp=(dep in (0, D - 1)))
            recs.append({"depth": dep, **(r or {"skip": True})})
        res[f"sweep/{vname}"] = recs
    # per-family probes: result nib0 (DIV/MUL/ADD) + operand b nib0 (DIV/XOR)
    for fname in ("DIV", "MUL", "ADD"):
        m = fam == fams.index(fname)
        if m.sum() < 50:
            continue
        y = nibble(b[m], 0)
        recs = []
        for dep in range(D):
            from analysis.interp_probe.probes import run_probe
            r = run_probe(X[m][:, dep, :], y, prog[m], 16, mlp=False)
            recs.append({"depth": dep, **(r or {"skip": True})})
        res[f"sweep_{fname.lower()}/b_nib0"] = recs
    for fname in ("DIV", "MUL", "ADD"):
        m = fam == fams.index(fname)
        if m.sum() < 50:
            continue
        y, K = nibble(ax[m], 0), 16
        recs = []
        for dep in range(D):
            from analysis.interp_probe.probes import run_probe
            r = run_probe(X[m][:, dep, :], y, prog[m], K, mlp=False)
            recs.append({"depth": dep, **(r or {"skip": True})})
        res[f"sweep_{fname.lower()}/ax_nib0"] = recs

    # ---- mixed: op-family / next_pc / post-ax ----
    d = np.load(os.path.join(SHM, f"{machine}_mixed.npz"))
    X = np.cumsum(d["X"], axis=1)
    prog, fam, op, ax, next_pc, b = (d["prog"], d["fam"], d["op"],
                                     d["ax"], d["next_pc"], d["b"])
    D = X.shape[1]
    mvars = {"op_fam": (fam, len(fams)), "next_pc": (np.minimum(next_pc, 63), 64),
             "ax_nib0": (nibble(ax, 0), 16), "b_nib0": (nibble(b, 0), 16)}
    for vname, (y, K) in mvars.items():
        recs = []
        keep = fam >= 0 if vname == "op_fam" else np.ones(len(fam), bool)
        for dep in range(D):
            from analysis.interp_probe.probes import run_probe
            r = run_probe(X[keep][:, dep, :], y[keep], prog[keep], K,
                          mlp=(dep in (0, 1, D - 1)))
            recs.append({"depth": dep, **(r or {"skip": True})})
        res[f"mixed/{vname}"] = recs
    return res


# --------------------------------------------------------------------------- #
# fits-0.5B: 140-depth residual stream
# --------------------------------------------------------------------------- #
def probe_fits(mlp_depths=None):
    from analysis.interp_probe.probes import run_probe
    t = np.load(os.path.join(SHM, "fits_targets.npz"))
    X = np.load(os.path.join(SHM, "fits_resid.npy"), mmap_mode="r")
    N, D, H = X.shape
    prog, op, pre_pc, pre_ax, ax, sp, bp, stk, pc = (
        t["prog"], t["op"], t["pre_pc"], t["pre_ax"], t["ax"], t["sp"], t["bp"],
        t["stk"], t["pc"])
    sp_depth = ((0x100 - (sp & 0xFF)) // 4) & 0xF     # stack depth 0..15
    vars_ = {
        "op": (np.minimum(op, 39), 40),
        "pre_pc": (np.minimum(pre_pc, 63), 64),
        "pc_next": (np.minimum(pc, 63), 64),   # post-step PC (the step's commit)
        "ax_nib0": (nibble(ax & 0xFF, 0), 16),
        "ax_nib1": (nibble(ax & 0xFF, 1), 16),
        "pre_ax_nib0": (nibble(pre_ax & 0xFF, 0), 16),
        "sp_depth": (sp_depth, 16),
        "stk_nib0": (nibble(stk & 0xFF, 0), 16),
    }
    if mlp_depths is None:
        mlp_depths = sorted(set(list(range(0, D, 10)) + [D - 1]))
    res = {}
    # cache Gram matrices per depth for the two split kinds
    rng = np.random.default_rng(0)
    for vname, (y, K) in vars_.items():
        recs = []
        for dep in range(D):
            Xd = np.asarray(X[:, dep, :], dtype=np.float32)
            r = run_probe(Xd, y, prog, K, mlp=(dep in mlp_depths))
            recs.append({"depth": dep, **(r or {"skip": True})})
        res[vname] = recs
        print(f"[probe_fits] {vname}: crossp acc first/min-depth@0.95="
              f"{first_avail([r['depth'] for r in recs], [r.get('lin_crossp') for r in recs], 0.95)}")
    return res


def main():
    out = {}
    out["fp64"] = probe_limb("fp64")
    out["fp32"] = probe_limb("fp32")
    with open(os.path.join(SHM, "results_limb.json"), "w") as f:
        json.dump({"fp64": out["fp64"], "fp32": out["fp32"]}, f, indent=1)
    print("[run_probes] limb results written")


if __name__ == "__main__":
    main()
