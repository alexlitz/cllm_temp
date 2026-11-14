#!/usr/bin/env python3
"""_fx6_shr_firstbad.py -- FX-6: replay ONE composed step-row through the model's
own blocks (eager, per-block taps), substituting the schedule's precomputed live-CAM
deltas, to find the FIRST block whose output pushes the AX nibble dims out of domain
on a bit-8 SHR row (and to dump the misfiring unit's inputs).

Usage:
  CUDA_VISIBLE_DEVICES=<g> python _fx6_shr_firstbad.py --scope-dir <dir> --out f.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--scope-dir", required=True)
p.add_argument("--doom-dir", default="/home/alexlitz/Documents/misc/c4_doom")
p.add_argument("--aug8", default="/home/alexlitz/.claude/jobs/89327063/tmp/wd/aug8_root")
p.add_argument("--out", default="/tmp/fx6/firstbad.json")
p.add_argument("--device", default="cuda:0")
args = p.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("C4_PF_CFM", "1")
for k, v in (("C4_DRAFT_CMP32", "1"), ("C4_CMP32", "1"), ("C4_CMP32_ORDER", "1"),
             ("C4_SHIFT32", "1"), ("C4_MEM_ADDR_BITS", "18"), ("C4_EXACT_EVICT", "1"),
             ("C4_MEM_EFF", "1"), ("C4_IMM_NIBS", "6"), ("C4_PC_WIDE", "1"),
             ("C4_CODE_ADDR_BITS", "20"), ("C4_DOOM_DRAWPATCH", "1"),
             ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")):
    os.environ.setdefault(k, v)

sys.path.insert(0, args.doom_dir)
sys.path.insert(0, args.scope_dir)

import torch                                                   # noqa: E402

import c4_min.nibble_pure_forward as _PF                       # noqa: E402
import c4_min.nibble_pure_forward_complete as _PFC             # noqa: E402
import c4_min.nibble_pure_forward_cached as _PFCa              # noqa: E402
_PF.SP_INIT = _PFC.SP_INIT = _PFCa.SP_INIT = 0x10000

from c4_min import isa                                         # noqa: E402
from c4_min import nibble_filesys as FS                        # noqa: E402
from c4_min.pf_speculative import draft_pf_program             # noqa: E402
from c4_min.lib_neural import build_lib_model_streaming        # noqa: E402
from run_c4_min import (data_segment, tag_compiler_syscalls,   # noqa: E402
                        install_compiler_abi_file_dispatcher)

MASK = 0xFFFFFFFF


def main() -> int:
    vals = [263, 439, 511, 367, 327, 519, 167, 71, 63, 2055, 32775, 0]
    code, meta = [], []
    for v in vals:
        code += [isa.Instr(isa.IMM, v), isa.Instr(isa.PSH, 0),
                 isa.Instr(isa.IMM, 3), isa.Instr(isa.SHR, 0)]
        meta.append((v, len(code) - 1))
    code.append(isa.Instr(isa.HALT, 0))

    install_compiler_abi_file_dispatcher()
    code_isa = tag_compiler_syscalls(code, isa)
    fio = FS.FileOpState(runner=FS.FileRunner(
        fs=FS.StubFilesystem({}), stdin=FS.InputKVStream(b"q", neural=True)))
    d = draft_pf_program(code_isa, max_steps=len(code) + 8, mask=MASK,
                         data_seg=data_segment([]), fio=fio)
    model, L, _ = build_lib_model_streaming(
        code_size=max(d.code_off, len(code)) + 2,
        recurrent_divmod=True, addr32=True, compute_mode="dense_kernel")
    dev = torch.device(args.device)
    model = model.to(dev)
    print(f"[built] blocks={len(model.blocks)} dim={model.embed.shape[1]}", flush=True)

    spec = importlib.util.spec_from_file_location(
        "e2e", os.path.join(args.aug8, "c4_min/_agent_drawpatch_e2e_pipeline.py"))
    e2e = importlib.util.module_from_spec(spec)
    sys.modules["e2e"] = e2e
    spec.loader.exec_module(e2e)
    from c4_min import precomputed_schedule as PS
    from c4_min.tight_attn_compose import install_composed, uninstall_composed
    n = d.step_count
    e2e._levers_on(n, 512, attn_mega=True, block0_dk=True)
    install_composed(model, verbose=False)
    try:
        sched, sg = PS.build_schedule(model, L, code_isa, d, dev, mask=MASK)
        out4 = e2e._dispatch(sched, sg, dev, n, True, e2e._h0_dk(sched))
        s_ver = PS.build_schedule_tables_only(model, L, code_isa, d, dev, sg,
                                              mask=MASK)
        torch.cuda.synchronize(dev)
        got = e2e._dispatch(s_ver, sg, dev, n, True, e2e._h0_dk(s_ver))
        ser_ax = got[3] & MASK
        want_ax = s_ver.want_ax & MASK
        h0f = sched.h0_folded.clone()          # [K, D] query-row inputs (ingest folded)
        deltas = {b: t.clone() for b, t in sched.cam_delta_tables.items()}
        live = dict(sg.live_blocks)
        out_dims = dict(sg.live_out_dims)
        bad = (ser_ax != want_ax)
    finally:
        uninstall_composed(model)

    fail_steps = [m[1] for m, b in zip(meta, bad[ [m[1] for m in meta] ].tolist()) if b]
    pass_steps = [m[1] for m, b in zip(meta, bad[ [m[1] for m in meta] ].tolist()) if not b]
    print("fail steps:", fail_steps, " pass steps:", pass_steps[:3], flush=True)
    if not fail_steps:
        print("no failing row this run")
        return 0
    rowF, rowP = fail_steps[0], (pass_steps[0] if pass_steps else fail_steps[0])

    names = list(getattr(L, "_block_names", None)
                 or [f"b{i}" for i in range(len(model.blocks))])
    dim_names = {}
    for nm, (base, size) in L._names.items():
        for j in range(size):
            dim_names.setdefault(base + j, nm if size == 1 else f"{nm}+{j}")

    def replay(row):
        with torch.no_grad():
            h = h0f[row:row + 1].to(dev).unsqueeze(0)     # [1,1,D]
            h = sg.ffn0.forward(h)
            recs = [("block0", h[0, 0].clone())]
            for bi, blk in enumerate(model.blocks):
                if bi == 0:
                    continue
                if bi in live and bi in deltas:
                    h = live[bi].forward_static_delta(
                        h, deltas[bi][row:row + 1].to(dev), out_dims.get(bi))
                else:
                    h = blk(h)
                recs.append((names[bi] if bi < len(names) else f"b{bi}",
                             h[0, 0].clone()))
        return recs

    recsF = replay(rowF)
    recsP = replay(rowP)
    ax0 = L.AX

    def axvec(r):
        return [round(float(x), 1) for x in r[ax0:ax0 + 8]]

    print(f"rowF {rowF}: final AX = {axvec(recsF[-1][1])}")
    print(f"rowP {rowP}: final AX = {axvec(recsP[-1][1])}")

    first_bad = None
    for i, (nm, r) in enumerate(recsF):
        if max(abs(v) for v in axvec(r)) > 16.5:
            first_bad = i
            break
    print(f"first block with |AX nib| > 16.5 on rowF: "
          f"{recsF[first_bad][0] if first_bad is not None else None} (idx {first_bad})")
    # walk further: show the AX vector at each block around the transition
    lo = max(0, (first_bad or 0) - 3)
    for i in range(lo, min(len(recsF), (first_bad or 0) + 4)):
        print(f"  after {recsF[i][0]:26s} AX={axvec(recsF[i][1])}")
        print(f"  after {recsP[i][0]:26s} AX={axvec(recsP[i][1])}   (passing row)")
    # the tight SHR pipeline bands around the offender
    watch = {}
    for nm in ("STACK0", "TS_SHR_N", "TS_SHR_C", "TS_SHR_R", "TS_SHR_COARSE",
               "TS_SHR_PROD", "TS_SHR_FINE_LO", "TS_SHR_FINE_CO", "TS_SHR_OUT_NIB",
               "TS_SHR_KEEP", "TS_SHR_RNZ", "TS_SHR_SIGN", "TS_SHR_CEQ", "TS_SHR_FEQ",
               "TS_SHR_POW"):
        if nm in L._names:
            base, size = L._names[nm]
            watch[nm] = (base, min(size, 8))

    def bandvec(r, nm):
        base, size = watch[nm]
        return [round(float(x), 2) for x in r[base:base + size]]

    lo2 = max(1, (first_bad or 0) - 22)
    for i in range(lo2, min(len(recsF), (first_bad or 0) + 2)):
        nmF = recsF[i][0]
        partsF = " ".join(f"{k}={bandvec(recsF[i][1], k)}" for k in watch)
        partsP = " ".join(f"{k}={bandvec(recsP[i][1], k)}" for k in watch)
        print(f"  F after {nmF:24s} {partsF}")
        print(f"  P after {nmF:24s} {partsP}")
    json.dump({"rowF": rowF, "rowP": rowP, "first_bad": first_bad,
               "first_bad_name": recsF[first_bad][0] if first_bad is not None else None,
               "names": [n for n, _ in recsF]}, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
