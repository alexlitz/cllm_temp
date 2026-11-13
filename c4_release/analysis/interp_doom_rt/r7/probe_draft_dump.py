#!/usr/bin/env python3
"""probe_draft_dump.py -- W-R7 step 1 (CPU-only, no GPU): draft the REAL doom
window (the exact `build_doom_draft(4794)` body of the pinned pipeline) under a
PARAMETERIZED import scope and dump the per-step draft frames to npz.

Why: the D7c verify compares the TRANSFORMER dispatch (ser_*) against the DRAFT
targets (want_*).  Both sides of that assert come from the harness import scope.
Diffing the DRAFT ALONE across scopes (aug8 vs HEAD vs single-module overlays)
isolates the DRAFT-side semantics without any GPU -- the cheapest decisive
experiment for R7.

The env preamble replicates `_agent_drawpatch_e2e_pipeline.py`'s module-level
setdefault block verbatim (flags are read at import time), and SP_INIT is
patched onto the three nibble modules exactly as the pipeline does.

Usage:
  python probe_draft_dump.py --scope-dir <dir-with-c4_min> --out <npz> \
      [--label NAME] [--max-steps 4794]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--scope-dir", required=True,
               help="dir whose c4_min/ + run_c4_min.py are imported (import precedence 1st)")
p.add_argument("--doom-dir", default="/home/alexlitz/Documents/misc/c4_doom")
p.add_argument("--out", required=True)
p.add_argument("--label", default=None)
p.add_argument("--max-steps", type=int, default=4794)
p.add_argument("--snapshot", default=None)
args = p.parse_args()

# --- the pipeline's env preamble, verbatim (before any c4_min import) --------
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("C4_PF_CFM", "1")
os.environ.setdefault("C4_DRAFT_CMP32", "1")
os.environ.setdefault("C4_CMP32", "1")
os.environ.setdefault("C4_CMP32_ORDER", "1")
os.environ.setdefault("C4_SHIFT32", "1")
os.environ.setdefault("C4_MEM_ADDR_BITS", "18")
os.environ.setdefault("C4_EXACT_EVICT", "1")
os.environ.setdefault("C4_MEM_EFF", "1")
os.environ.setdefault("C4_IMM_NIBS", "6")
os.environ.setdefault("C4_PC_WIDE", "1")
os.environ.setdefault("C4_CODE_ADDR_BITS", "20")
os.environ.setdefault("C4_DOOM_DRAWPATCH", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --- import scope: [scope_dir, doom] (c4_min from scope_dir; run_c4_min from
#     whichever of the two has it first -- the D7c subprocess resolves
#     run_c4_min from DOOM, c4_min.* from the scope dir) ----------------------
sys.path.insert(0, args.doom_dir)
sys.path.insert(0, args.scope_dir)

import numpy as np                                             # noqa: E402

import c4_min.nibble_pure_forward as _PF                       # noqa: E402
import c4_min.nibble_pure_forward_complete as _PFC             # noqa: E402
import c4_min.nibble_pure_forward_cached as _PFCa              # noqa: E402
_PF.SP_INIT = _PFC.SP_INIT = _PFCa.SP_INIT = 0x10000           # doom compact stack base

from c4_min import isa                                         # noqa: E402
from c4_min import nibble_filesys as FS                        # noqa: E402
from c4_min.pf_speculative import draft_pf_program             # noqa: E402
from run_c4_min import (data_segment, tag_compiler_syscalls,   # noqa: E402
                        install_compiler_abi_file_dispatcher)

MASK = 0xFFFFFFFF
IMM_OP, DIV_OP, MOD_OP, SHR_OP, AND_OP = 1, 28, 29, 24, 16


def _apply_pow2(ops, imms):
    n = len(ops)
    npow = 0
    for i in range(n - 1):
        o0, m0, o1 = int(ops[i]), int(imms[i]), int(ops[i + 1])
        if o0 == IMM_OP and m0 > 0 and (m0 & (m0 - 1)) == 0:
            if o1 == DIV_OP:
                imms[i] = m0.bit_length() - 1
                ops[i + 1] = SHR_OP
                npow += 1
            elif o1 == MOD_OP:
                imms[i] = m0 - 1
                ops[i + 1] = AND_OP
                npow += 1
    return npow


def _load_snapshot():
    path = args.snapshot or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..",
        "_doom_bytecode_snapshot.npz")
    snap = np.load(path)
    return list(snap["ops"]), list(snap["imms"]), snap["data"]


def main() -> int:
    ops, imms, data = _load_snapshot()
    n = len(ops)
    npow = _apply_pow2(ops, imms)
    print(f"[doom] #829 pow2 strength-reduction: {npow} DIV/MOD sites -> SHR/AND")
    install_compiler_abi_file_dispatcher()
    code_isa = tag_compiler_syscalls(
        [isa.Instr(int(ops[i]), int(imms[i]) & MASK) for i in range(n)], isa)
    fio = FS.FileOpState(runner=FS.FileRunner(
        fs=FS.StubFilesystem({}), stdin=FS.InputKVStream(b"q", neural=True)))
    print(f"[doom] drafting REAL doom bytecode ({n:,} instrs), "
          f"max_steps={args.max_steps:,} ...", flush=True)
    import time
    t0 = time.time()
    d = draft_pf_program(code_isa, max_steps=args.max_steps, mask=MASK,
                         data_seg=data_segment([int(b) for b in data]), fio=fio)
    print(f"[doom] drafted {d.step_count:,} steps halted={d.halted} "
          f"in {time.time()-t0:.1f}s", flush=True)

    frames = d.frames
    keys = sorted({k for f in frames for k in f})
    cols = {}
    for k in keys:
        vals = [f.get(k, None) for f in frames]
        try:
            cols[k] = np.array([int(v) for v in vals], dtype=np.int64)
        except (TypeError, ValueError):
            cols[k] = np.array(["" if v is None else str(v) for v in vals],
                               dtype=object)
    # which c4_min / pf_speculative actually resolved (scope provenance)
    import c4_min
    import c4_min.pf_speculative as PS
    prov = {
        "c4_min": os.path.dirname(c4_min.__file__),
        "pf_speculative": PS.__file__,
        "nibble_pure_forward": _PF.__file__,
        "nibble_pure_forward_complete": _PFC.__file__,
    }
    meta = dict(label=args.label or os.path.basename(args.scope_dir),
                step_count=int(d.step_count), halted=bool(d.halted),
                n_frames=len(frames), pow2_rewrites=npow,
                frame_keys=keys, provenance=prov,
                argv=[a for a in sys.argv[1:]],
                env_shift32=os.environ.get("C4_SHIFT32"),
                env_cfm=os.environ.get("C4_PF_CFM"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, meta=json.dumps(meta), **cols)
    print(json.dumps(meta, indent=1))
    print(f"[dump] {args.out}  ({len(frames)} frames, keys={keys})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
