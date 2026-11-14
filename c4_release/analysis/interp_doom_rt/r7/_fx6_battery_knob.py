#!/usr/bin/env python3
"""_fx6_battery_knob.py -- FX-6: run the composed SHR battery under a runtime
KNOB on compact_alloc's empirical value-liveness probe battery, to implicate or
exonerate the dim-coloring in the bit-8 SHR corruption.

  --knob none    : unchanged (control)
  --knob norefine: _default_probe_programs -> []  (weight-interval coloring only)
  --knob shift   : probe battery += shift programs (IMM v; PSH; IMM k; SHR / SHL)

Usage:
  CUDA_VISIBLE_DEVICES=<g> python _fx6_battery_knob.py --scope-dir <dir> \
      --knob shift --out f.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--scope-dir", required=True)
p.add_argument("--knob", default="none",
               choices=["none", "norefine", "shift", "nocompact"])
p.add_argument("--doom-dir", default="/home/alexlitz/Documents/misc/c4_doom")
p.add_argument("--aug8", default="/home/alexlitz/.claude/jobs/89327063/tmp/wd/aug8_root")
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--tiny", action="store_true")
p.add_argument("--n-random", type=int, default=128)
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

import c4_min.compact_alloc as CA                              # noqa: E402

_orig_probes = CA._default_probe_programs


def _probes_shift(L):
    progs = _orig_probes(L)
    try:
        from src.compiler import compile_c
        from c4_min.run_1096_pure_forward import bytecode_to_isa
        from c4_min.nibble_pure_forward_complete import _build_frame, SP_INIT
        from c4_min import blogspec_vocab as V
        for src in ("int main(){ return 263 >> 3; }",
                    "int main(){ return 439 >> 3; }",
                    "int main(){ return 23 << 4; }",
                    "int main(){ return 0x1B7 >> 3; }"):
            try:
                code = bytecode_to_isa(compile_c(src)[0])
            except Exception:
                continue
            for nframes in (0, 2):
                stream = [V.BOS] + _build_frame(0, 0, SP_INIT, SP_INIT, 0)
                for kk in range(nframes):
                    stream += _build_frame((kk + 1) % max(1, len(code)),
                                           (0x107 * (kk + 1)) & 0xFFFFFFFF,
                                           SP_INIT - 4 * (kk + 1), SP_INIT,
                                           3 * (kk + 1))
                progs.append((code, stream))
    except Exception as e:                                     # pragma: no cover
        print(f"[knob] shift probes unavailable: {e!r}", flush=True)
    return progs


if args.knob == "norefine":
    CA._default_probe_programs = lambda L: []
elif args.knob == "shift":
    CA._default_probe_programs = _probes_shift
elif args.knob == "nocompact":
    # IDENTITY colouring: every old dim keeps its own slot (no packing at all).
    _orig_color = CA.color_dims

    def _identity_color(liveness):
        n = len(liveness)
        return list(range(n)), n
    CA.color_dims = _identity_color
    _orig_remap = CA.remap_layout

    def _noop_remap(L, new_slot, new_dim):
        return None
    CA.remap_layout = _noop_remap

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
    ks = [3]
    vals = build_tests(args.n_random, tiny=args.tiny)
    code, meta = [], []
    for k in ks:
        for v in vals:
            code += [isa.Instr(isa.IMM, v), isa.Instr(isa.PSH, 0),
                     isa.Instr(isa.IMM, k), isa.Instr(isa.SHR, 0)]
            meta.append((v, k, len(code) - 1))
    code.append(isa.Instr(isa.HALT, 0))
    print(f"[battery] {len(meta)} SHR tests, {len(code)} instrs, knob={args.knob}",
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
        pc, sp, bp, ax = e2e._dispatch(s_ver, sg, dev, n, True, e2e._h0_dk(s_ver))
        ax = ax & MASK
        want_ax = s_ver.want_ax & MASK
        bad = (pc != s_ver.want_pc) | (ax != want_ax) | \
              (sp != s_ver.want_sp) | (bp != s_ver.want_bp)
        bad = torch.where(s_ver.is_halt, ax != want_ax, bad) & (~s_ver.is_file)
        print(f"[composed] mismatch lanes: {int(bad.sum())} / {bad.numel()}", flush=True)
        got_ax = [int(x) for x in ax.cpu().tolist()]
    finally:
        uninstall_composed(model)

    rows, nfail = [], 0
    for (v, k, step) in meta:
        def sx(x):
            x &= MASK
            return x - (1 << 32) if x & 0x80000000 else x
        w = (sx(v) >> k) & MASK
        g = got_ax[step] if step < len(got_ax) else None
        dwant = draft_ax[step] if step < len(draft_ax) else None
        ok = (g == w) and (dwant == w)
        nfail += 0 if ok else 1
        rows.append(dict(v=v, k=k, step=step, want=w, model=g, ok=ok))
    valid = [r for r in rows if r["v"] < (1 << 24)]
    vfail = [r for r in valid if not r["ok"]]
    digest = dict(knob=args.knob, dim=int(model.embed.shape[1]),
                  n_tests=len(rows), n_fail=nfail,
                  n_valid=len(valid), n_valid_fail=len(vfail),
                  valid_fail_vs=sorted({r["v"] for r in vfail}),
                  all_fail_bit8=all((r["v"] >> 8) & 1 for r in vfail) if vfail else None)
    print(json.dumps({k2: v2 for k2, v2 in digest.items()
                      if k2 != "valid_fail_vs"}, indent=1))
    json.dump(dict(digest=digest, rows=rows), open(args.out, "w"), indent=1,
              default=str)
    print(f"[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
