#!/usr/bin/env python3
"""probe_r7_eager.py -- W-R7: run the pinned aug8 model through the EAGER
KV-cached autoregressive driver (``run_pure_forward_cached`` -- the flags-off
path, no composed kernels / no CUDA-graph replay) on the SAME drafted doom
window, and diff the model's OWN per-step decoded AX trace against the draft's.

Purpose: separate WEIGHTS (the model misdecodes at the 8 SHR lanes even when
driven eagerly) from KERNELS (the composed/replay path is what breaks under
today's torch).  The driver is autoregressive -- its registers DRIVE the next
step -- so the first diverging step is the first genuine model misdecode.

Usage:
  CUDA_VISIBLE_DEVICES=0 python probe_r7_eager.py --scope-dir <dir> --out f.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--scope-dir", required=True)
p.add_argument("--doom-dir", default="/home/alexlitz/Documents/misc/c4_doom")
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--max-steps", type=int, default=4794)
p.add_argument("--snapshot",
               default="/home/alexlitz/Documents/misc/c4_release/c4_release/_doom_bytecode_snapshot.npz")
args = p.parse_args()

# the pipeline's env preamble, verbatim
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

sys.path.insert(0, args.doom_dir)
sys.path.insert(0, args.scope_dir)

import numpy as np                                             # noqa: E402
import torch                                                   # noqa: E402

import c4_min.nibble_pure_forward as _PF                       # noqa: E402
import c4_min.nibble_pure_forward_complete as _PFC             # noqa: E402
import c4_min.nibble_pure_forward_cached as _PFCa              # noqa: E402
_PF.SP_INIT = _PFC.SP_INIT = _PFCa.SP_INIT = 0x10000

from c4_min import isa                                         # noqa: E402
from c4_min import nibble_filesys as FS                        # noqa: E402
from c4_min.pf_speculative import draft_pf_program             # noqa: E402
from c4_min.nibble_pure_forward_cached import run_pure_forward_cached  # noqa: E402
from c4_min.lib_neural import build_lib_model_streaming        # noqa: E402
from run_c4_min import (data_segment, tag_compiler_syscalls,   # noqa: E402
                        install_compiler_abi_file_dispatcher)

MASK = 0xFFFFFFFF
IMM_OP, DIV_OP, MOD_OP, SHR_OP, AND_OP = 1, 28, 29, 24, 16


def _apply_pow2(ops, imms):
    n, npow = len(ops), 0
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


def main() -> int:
    snap = np.load(args.snapshot)
    ops, imms, data = list(snap["ops"]), list(snap["imms"]), snap["data"]
    n = len(ops)
    npow = _apply_pow2(ops, imms)
    install_compiler_abi_file_dispatcher()
    code = tag_compiler_syscalls(
        [isa.Instr(int(ops[i]), int(imms[i]) & MASK) for i in range(n)], isa)
    fio = FS.FileOpState(runner=FS.FileRunner(
        fs=FS.StubFilesystem({}), stdin=FS.InputKVStream(b"q", neural=True)))
    dseg = data_segment([int(b) for b in data])

    print(f"[doom] drafting {n:,} instrs to {args.max_steps} steps ...", flush=True)
    d = draft_pf_program(code, max_steps=args.max_steps, mask=MASK,
                         data_seg=dseg, fio=fio)
    draft_ax = [int(f.get("ax", -1)) & MASK for f in d.frames]
    draft_op = [str(f.get("op")) for f in d.frames]
    print(f"[doom] drafted {d.step_count} steps; building model ...", flush=True)

    model, L, _ = build_lib_model_streaming(
        code_size=max(getattr(d, "code_off", 0) + 2, 256),
        recurrent_divmod=True, addr32=True, compute_mode="dense_kernel")
    model = model.to(torch.device(args.device))
    print(f"[built] blocks={len(model.blocks)} dim={model.embed.shape[1]}", flush=True)

    stats: dict = {}
    trace = run_pure_forward_cached(
        model, L, code, max_steps=args.max_steps, mask=MASK,
        evict=True, stats=stats, fio=fio, data_seg=dseg)
    print(f"[eager] steps={len(trace)} stats={stats}", flush=True)

    out = dict(scope_dir=args.scope_dir,
               c4_min=os.path.dirname(__import__("c4_min").__file__),
               dim=int(model.embed.shape[1]), blocks=len(model.blocks),
               eager_steps=len(trace), draft_steps=len(draft_ax),
               code_off=int(getattr(d, "code_off", 0)),
               eager_stats={k: int(v) if isinstance(v, (int, float)) else str(v)
                            for k, v in stats.items()})
    m = min(len(trace), len(draft_ax))
    diffs = []
    for i in range(m):
        if int(trace[i]) != draft_ax[i]:
            diffs.append(dict(lane=i, op=draft_op[i],
                              draft_ax=draft_ax[i], eager_ax=int(trace[i])))
    out["n_ax_diff"] = len(diffs)
    out["first_diffs"] = diffs[:24]
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    print(f"[eager-vs-draft] AX diffs: {len(diffs)} / {m}")
    for r in diffs[:12]:
        print(f"  lane {r['lane']:>5} op={r['op']:6s} draft={r['draft_ax']} "
              f"eager={r['eager_ax']}")
    print(f"[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
