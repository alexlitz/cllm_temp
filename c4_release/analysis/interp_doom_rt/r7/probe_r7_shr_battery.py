#!/usr/bin/env python3
"""probe_r7_shr_battery.py -- W-R7: a synthetic SHR battery to characterize the
exact (v, k) failure class behind the D7c 8/4794 mismatch lanes.

Program shape (straight-line, self-healing): for each test (v, k),
    IMM v ; PSH ; IMM k ; SHR
The IMM before each test resets AX, so one misdecode never poisons the next
test; every SHR step's decoded AX is an independent verdict for (v, k).
The want value is cross-checked against the DRAFT trace and arithmetic v>>k.

Two execution paths, chosen with --path:
  eager   : run_pure_forward_cached (flags-off autoregressive driver).  NOTE:
            the aug8 cached driver only supports the BAKED code path
            (apply_overlay_window without code_off), so this path builds with
            C4_PF_CFM=0 -- the code-delivery differs, the ALU weights do not.
  composed: the pipeline's own machinery -- install_composed +
            precomputed_schedule.build_schedule/_tables_only + the pipeline's
            _dispatch (imported from the pinned aug8 module at runtime) --
            i.e. EXACTLY the harness's verify, on a synthetic program.  Built
            with C4_PF_CFM=1 like the harness.

Usage:
  CUDA_VISIBLE_DEVICES=0 python probe_r7_shr_battery.py --path composed \
      --scope-dir <dir> --out f.json [--ks 3] [--n-random 128]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--path", default="composed", choices=["eager", "composed"])
p.add_argument("--scope-dir", required=True)
p.add_argument("--doom-dir", default="/home/alexlitz/Documents/misc/c4_doom")
p.add_argument("--aug8", default="/home/alexlitz/.claude/jobs/89327063/tmp/wd/aug8_root")
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--ks", default="3")
p.add_argument("--n-random", type=int, default=128)
p.add_argument("--tiny", action="store_true", help="12-value battery for the slow eager path")
p.add_argument("--composed-flags", default="e2e", choices=["e2e", "continuous"],
                 help="e2e = the pipeline levers (attn-mega + block0-dk ON); continuous = the Aug-8 continuous harness levers (both OFF)")
args = p.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", "4")
if args.path == "eager":
    os.environ.setdefault("C4_PF_CFM", "0")       # the baked path the driver supports
else:
    os.environ.setdefault("C4_PF_CFM", "1")       # the harness's CFM build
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


def sx(v):
    v &= MASK
    return v - (1 << 32) if v & 0x80000000 else v


def build_tests(n_random, tiny=False):
    if tiny:
        return [263, 439, 511, 367, 327, 519, 167, 71, 63, 2055, 32775, 0]
    real_bad_v = [439, 2311, 511, 327, 367, 263]
    real_ok_v = [519, 32775, 167, 1031, 135, 2055, 71, 95, 191, 11, 63, 87, 39, 583]
    tests = list(real_bad_v) + list(real_ok_v) + list(range(0, 129))
    for b in real_bad_v:
        tests += [b - 1, b, b + 1, b + 8, b - 8, b + 16, b - 16]
    tests += [8 * m + 7 for m in range(0, 80)]
    tests += [0xF, 0x7F, 0xFF, 0x1FF, 0x7FF, 0xFFF, 0x1FFF, 0x7FFF, 0xFFFF,
              0x1FFFF, 0x7FFFF, 0xFFFFF, 0x1FFFFF, 0x7FFFFF, 0xFFFFFF,
              0x1000000, 0x7FFFFFF, 0xFFFFFFF, 0x10000000, 0x7FFFFFFF]
    import random
    rng = random.Random(20261113)
    tests += [rng.randrange(1, 1 << 32) for _ in range(n_random)]
    seen, out_t = set(), []
    for v in tests:
        v &= MASK
        if v not in seen:
            seen.add(v)
            out_t.append(v)
    return out_t


def main() -> int:
    ks = [int(k) for k in args.ks.split(",")]
    vals = build_tests(args.n_random, tiny=args.tiny)
    code, meta = [], []
    for k in ks:
        for v in vals:
            code += [isa.Instr(isa.IMM, v), isa.Instr(isa.PSH, 0),
                     isa.Instr(isa.IMM, k), isa.Instr(isa.SHR, 0)]
            meta.append((v, k, len(code) - 1))
    code.append(isa.Instr(isa.HALT, 0))
    print(f"[battery] {len(meta)} SHR tests, {len(code)} instrs, path={args.path}",
          flush=True)

    install_compiler_abi_file_dispatcher()
    code_isa = tag_compiler_syscalls(code, isa)
    fio = FS.FileOpState(runner=FS.FileRunner(
        fs=FS.StubFilesystem({}), stdin=FS.InputKVStream(b"q", neural=True)))
    d = draft_pf_program(code_isa, max_steps=len(code) + 8, mask=MASK,
                         data_seg=data_segment([]), fio=fio)
    draft_ax = [int(f.get("ax", -1)) & MASK for f in d.frames]
    print(f"[battery] drafted {d.step_count} steps code_off={d.code_off}", flush=True)

    model, L, _ = build_lib_model_streaming(
        code_size=max(d.code_off, len(code)) + 2,
        recurrent_divmod=True, addr32=True, compute_mode="dense_kernel")
    dev = torch.device(args.device)
    model = model.to(dev)
    print(f"[built] blocks={len(model.blocks)} dim={model.embed.shape[1]}", flush=True)

    got_ax = None
    if args.path == "eager":
        from c4_min.nibble_pure_forward_cached import run_pure_forward_cached
        stats: dict = {}
        trace = run_pure_forward_cached(model, L, code_isa,
                                        max_steps=len(code) + 8, mask=MASK,
                                        evict=True, stats=stats, fio=fio,
                                        data_seg=data_segment([]))
        print(f"[eager] steps={len(trace)}", flush=True)
        got_ax = [int(t) & MASK for t in trace]
        extra = dict(eager_stats={k: str(v) for k, v in stats.items()})
    else:
        # the pipeline's own levers + dispatch, imported from the pinned module
        spec = importlib.util.spec_from_file_location(
            "e2e", os.path.join(args.aug8, "c4_min/_agent_drawpatch_e2e_pipeline.py"))
        e2e = importlib.util.module_from_spec(spec)
        sys.modules["e2e"] = e2e
        spec.loader.exec_module(e2e)
        from c4_min import precomputed_schedule as PS
        # W-R7 margin dump: wrap the batch AX decode to record the RAW nibble-dim
        # floats behind every decoded AX (weights-vs-numerics discrimination)
        import c4_min.nibble_pure_forward_gpu as _GPU
        _ax_dump = []
        _orig_dec = _GPU._decode_reg_batch
        def _dec(states, reg_base):
            vals = _orig_dec(states, reg_base)
            try:   # graph-safe: hold the GPU view, materialize AFTER dispatch
                _ax_dump.append((int(reg_base), states[:, reg_base:reg_base + 8]))
            except Exception:
                pass
            return vals
        _GPU._decode_reg_batch = _dec
        from c4_min.tight_attn_compose import install_composed, uninstall_composed
        n = d.step_count
        e2e._levers_on(n, 512, attn_mega=(args.composed_flags == 'e2e'),
                       block0_dk=(args.composed_flags == 'e2e'))
        install_composed(model, verbose=False)
        try:
            sched, sg = PS.build_schedule(model, L, code_isa, d, dev, mask=MASK)
            _dk = args.composed_flags == 'e2e'
            out4 = e2e._dispatch(sched, sg, dev, n, _dk, e2e._h0_dk(sched))
            s_ver = PS.build_schedule_tables_only(model, L, code_isa, d, dev, sg,
                                                  mask=MASK)
            torch.cuda.synchronize(dev)
            ver = e2e._dispatch(s_ver, sg, dev, n, _dk, e2e._h0_dk(s_ver))
            ser_pc, ser_sp, ser_bp, ser_ax = ver
            ser_ax = ser_ax & MASK
            want_pc, want_ax = s_ver.want_pc, s_ver.want_ax & MASK
            want_sp, want_bp = s_ver.want_sp, s_ver.want_bp
            is_file, is_halt = s_ver.is_file, s_ver.is_halt
            bad = ((ser_pc != want_pc) | (ser_ax != want_ax) |
                   (ser_sp != want_sp) | (ser_bp != want_bp))
            bad = torch.where(is_halt, ser_ax != want_ax, bad) & (~is_file)
            print(f"[composed] mismatch lanes: {int(bad.sum())} / {bad.numel()}",
                  flush=True)
            got_ax = [int(x) for x in ser_ax.cpu().tolist()]
            want = [int(x) for x in want_ax.cpu().tolist()]
            isf = [bool(x) for x in is_file.cpu().tolist()]
            globals()["_ax_dump"] = _ax_dump
            torch.cuda.synchronize(dev)
            _mat = []
            for r_, t_ in _ax_dump[-40:]:
                try:
                    _mat.append([r_, t_.detach().float().cpu().round(decimals=4).tolist()])
                except Exception as e_:
                    _mat.append([r_, f"err {e_}"])
            extra = dict(composed_mismatch_lanes=int(bad.sum()),
                         ax_nibble_dump=_mat,
                         lanes=bad.nonzero().flatten().cpu().tolist()[:40])
        finally:
            uninstall_composed(model)

    rows, nfail = [], 0
    for (v, k, step) in meta:
        want = (sx(v) >> k) & MASK if k < 32 else (MASK if sx(v) < 0 else 0)
        g = got_ax[step] if got_ax is not None and step < len(got_ax) else None
        dwant = draft_ax[step] if step < len(draft_ax) else None
        ok = (g == want) and (dwant == want)
        if not ok:
            nfail += 1
        rows.append(dict(v=v, k=k, step=step, want=want,
                         draft=None if dwant is None else int(dwant),
                         model=g, ok=ok))
    fails = [r for r in rows if not r["ok"]]
    digest = dict(path=args.path, n_tests=len(rows), n_fail=nfail,
                  model_all_ones_on_fail=all(r["model"] == MASK for r in fails)
                  if fails else None,
                  draft_wrong=sum(1 for r in rows if r["draft"] != r["want"]),
                  fail_values=sorted({r["v"] for r in fails}),
                  n_fail_values=len({r["v"] for r in fails}),
                  fail_ks=sorted({r["k"] for r in fails}))
    out = dict(scope_dir=args.scope_dir, path=args.path, ks=ks,
               c4_min=os.path.dirname(__import__("c4_min").__file__),
               dim=int(model.embed.shape[1]), blocks=len(model.blocks),
               code_off=int(d.code_off), digest=digest, rows=rows)
    out.update(extra or {})
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    print(json.dumps(digest, indent=1)[:1600])
    print(f"[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
