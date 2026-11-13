#!/usr/bin/env python3
"""probe_d7c_mismatch.py — W-SE postscript probe: characterize the D7c rerun's
mismatching transformer-decode lanes WITHOUT touching the pinned aug8 tree.

Method: the aug8 pipeline module (`_agent_drawpatch_e2e_pipeline.py`, the exact
file proof_e2e.py's D7c subprocess runs) is imported and its REAL `main()` is
executed with `--n-frames 3`; two module attributes are wrapped AT RUNTIME
(never edited on disk): `e2e._dispatch` (capture the verify-pass outputs) and
`precomputed_schedule.build_schedule_tables_only` (capture the want-tables).
The lane detail is then computed with the SAME formula main uses:

    bad_normal = (pc!=want_pc)|(ax!=want_ax)|(sp!=want_sp)|(bp!=want_bp)
    bad = where(is_halt, ax!=want_ax, bad_normal) & ~is_file

NOTE (recorded honestly): an earlier inline replication of main's body in this
probe built a dim-1464 model and found 0 mismatches — NOT the harness's dim-1224
model with 8.  The replication differed from `main()` somewhere subtle (import
order / draft path resolution), which is exactly why this version runs the real
main() and only wraps attributes.  Both outcomes are recorded in the postscript.

Reproduce (idle-ish GPU, host MemAvailable >= 25GB):
  cd <aug8_root> && W_D_GPU=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 \
    python <repo>/analysis/interp_doom_rt/probe_d7c_mismatch.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCRATCH = os.environ.get("W_D_SCRATCH", "/home/alexlitz/.claude/jobs/89327063/tmp/wd")
WT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
AUG8 = os.environ.get("W_D_AUG8", os.path.join(SCRATCH, "aug8_root"))
DOOM = "/home/alexlitz/Documents/misc/c4_doom"

# sys.path mirrors the proof_e2e.py D7c subprocess EXACTLY: [AUG8, DOOM] and
# nothing else — extra entries (WT_ROOT/SCRATCH) let imports that aug8 lacks
# fall through to the CURRENT tree's modules, which builds a dim-1464 model
# (0 mismatches) instead of the pinned dim-1224 one (the harness's 8).  Both
# facts are recorded in the postscript; the probe must reproduce the HARNESS.
sys.path.insert(0, DOOM)
sys.path.insert(0, AUG8)

MASK = 0xFFFFFFFF


def main() -> int:
    import torch

    spec = importlib.util.spec_from_file_location(
        "e2e", os.path.join(AUG8, "c4_min/_agent_drawpatch_e2e_pipeline.py"))
    e2e = importlib.util.module_from_spec(spec)
    sys.modules["e2e"] = e2e
    spec.loader.exec_module(e2e)

    PS = sys.modules["c4_min.precomputed_schedule"]
    captured = {}
    calls = {"dispatch": 0}

    orig_bst = PS.build_schedule_tables_only

    def bst(*a, **k):
        r = orig_bst(*a, **k)
        captured["s_ver"] = r
        return r

    PS.build_schedule_tables_only = bst
    orig_disp = e2e._dispatch

    def disp(sched, sg, dev, n, block0_dk, h0dk=None):
        out = orig_disp(sched, sg, dev, n, block0_dk, h0dk)
        calls["dispatch"] += 1
        if calls["dispatch"] == 2:        # 1st = graph warmup, 2nd = the VERIFY
            captured["verify_out"] = out
        return out

    e2e._dispatch = disp

    class _stop_after_verify(Exception):
        pass

    # skip the timed frame loops: patch statistics off after the verify prints
    rc = 0
    try:
        e2e.main(["--device", "cuda:0", "--n-frames", "3"])
    except SystemExit as e:               # argparse/main may exit (guard etc.)
        rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int):
            captured["main_exception"] = f"SystemExit: {e.code}"
    except Exception as e:                # record verbatim, keep the captures
        captured["main_exception"] = f"{type(e).__name__}: {e}"
        rc = 1

    if "verify_out" not in captured or "s_ver" not in captured:
        print("[probe] verify pass not captured:", captured.get("main_exception"))
        return 1

    s_ver = captured["s_ver"]
    ser_pc, ser_sp, ser_bp, ser_ax = captured["verify_out"]
    ser_ax = ser_ax & MASK
    want_pc, want_ax = s_ver.want_pc, s_ver.want_ax & MASK
    want_sp, want_bp = s_ver.want_sp, s_ver.want_bp
    is_file, is_halt = s_ver.is_file, s_ver.is_halt
    bad_normal = ((ser_pc != want_pc) | (ser_ax != want_ax) |
                  (ser_sp != want_sp) | (ser_bp != want_bp))
    bad = torch.where(is_halt, ser_ax != want_ax, bad_normal) & (~is_file)
    n_bad = int(bad.sum())
    print(f"\n[probe] mismatches: {n_bad} / {bad.numel()}", flush=True)

    lanes = bad.nonzero().flatten().cpu().tolist()
    detail = []
    # the draft frames give each lane's opcode
    try:
        d = getattr(e2e, "_last_draft", None)
    except Exception:
        d = None
    for i in lanes:
        row = dict(lane=int(i), is_file=bool(is_file[i]), is_halt=bool(is_halt[i]),
                   pc=[int(want_pc[i]), int(ser_pc[i])],
                   ax=[int(want_ax[i]), int(ser_ax[i])],
                   sp=[int(want_sp[i]), int(ser_sp[i])],
                   bp=[int(want_bp[i]), int(ser_bp[i])])
        detail.append(row)
    gaps = sorted(set(b - a for a, b in zip(lanes, lanes[1:])))
    if lanes:
        lt = torch.tensor(lanes, dtype=torch.long, device=ser_pc.device)
        channels = dict(
            pc=int((ser_pc[lt] != want_pc[lt]).sum()),
            ax=int((ser_ax[lt] != want_ax[lt]).sum()),
            sp=int((ser_sp[lt] != want_sp[lt]).sum()),
            bp=int((ser_bp[lt] != want_bp[lt]).sum()))
    else:
        channels = dict(pc=0, ax=0, sp=0, bp=0)
    out = dict(n_lanes=n_bad, n_total=int(bad.numel()), lanes=lanes,
               lane_gaps=gaps, channels=channels, lane_detail=detail,
               main_rc=rc)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "d7c_mismatch_probe.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "lane_detail"}, indent=1))
    for r in detail[:16]:
        print(f"  lane {r['lane']:>5} pc={r['pc']} ax={r['ax']} sp={r['sp']} "
              f"bp={r['bp']} file={r['is_file']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
