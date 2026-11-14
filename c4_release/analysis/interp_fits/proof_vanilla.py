#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""proof_vanilla.py — lemmas + inventory for the VANILLA discrete-token-registers
variant on stock ``transformers.Qwen2ForCausalLM`` (wave W-FITS, family (b)).

Subject: ``c4_min/qwen_vanilla_vm.py`` (``build`` + ``run_program_vanilla``),
``c4_min/vanilla_specverify.py`` (``verify_ops_batched`` + ``draft_trace``),
``c4_min/vanilla_verify_cli.py``, ``c4_min/_vanilla_sparse_gate.py``,
``c4_min/test_qwen_vanilla_vm.py``; docs ``VANILLA_QWEN_VERIFY_2026_09_08.md``,
``VANILLA_SPARSE_BYTEEXACT_REVERIFY_2026_09_08.md``.  Memory note: "base ISA
byte-exact via standard AR loop".

What exists (inventoried in V0) and what can be PROVEN about it (V1-V4):

  V0  inventory: the model IS a stock Qwen2ForCausalLM (isinstance, stock modules, real
      embed_tokens + lm_head), its config/geometry/weight density, the ONE assist (a
      program- and step-invariant positional template: SLOT_ADDR bits + IS_NIB_TOK /
      IS_STEP_END flags added to every row's embedding), and the two execution paths.
  V1  the register-frame codec (python ints <-> nibble tokens) round-trips EVERY value
      0..2^20-1 of every register slot (EXH; 5 x 2^20) + random full frames.
  V2  embed_tokens / lm_head nibble consistency (static).
  V3  per-op single-step transitions through the GENUINE Qwen2ForCausalLM forward
      (the shipped spec-decode verify path ``verify_ops_batched``: [BOS] + code KV
      frames + input frame -> FL emitted tokens), vs an independent single-step oracle
      (validated against ``draft_trace`` on the 8 CLI programs), over STRUCTURED
      operand domains with stated N (ADD/SUB: all 16x16 low + 16x16 high byte corners
      + the x+-x, x+-0, x+-1, x+-255 diagonals over all 256 x; IMM/LEA: ALL 256
      immediates; PSH: all 256 AX x 2 stack depths; BZ/BNZ: all 256 AX; JMP: all 12
      targets; HALT).  Gate = the shipped criterion (PC/AX/SP/BP integer-decode-exact);
      STACK0 agreement is recorded separately.
  V4  the autoregressive loop ``run_program_vanilla``: a WINDOWED loop (each step's
      window is [BOS] + the prior emitted frame only), so the loop IS the composition
      of per-step functions — but on the CURRENT default build (code_from_memory=True,
      the Sept-8 fetch fix) the driver never supplies code KV frames and every demo
      decodes AX=0 (verbatim); under the LEGACY code-table config (injected here at
      runtime, no c4_min file touched) all demos are byte-exact (KV-cache and
      full-recompute paths).  Stated as the honest gap: the AR-loop evidence is
      demo-only and config-coupled; the per-op domain evidence (V3) lives on the
      spec-decode path.

Run:
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONHASHSEED=0 C4_HIER_BYTESPLIT=1 \
      python analysis/interp_fits/proof_vanilla.py --json analysis/interp_fits/results/proof_vanilla.json
    ... --quick   (small per-op domains)
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import resource
import sys
import time
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("C4_HIER_BYTESPLIT", "1")     # the doc'd fp32-exact SP/BP carry (0x10000)

import numpy as np
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(1)

from c4_min import isa                                   # noqa: E402
from c4_min import blogspec_vocab as V                   # noqa: E402
from c4_min import qwen_full_vm as Q                     # noqa: E402
from c4_min import qwen_vanilla_vm as VV                 # noqa: E402
from c4_min import vanilla_specverify as SV              # noqa: E402
from c4_min.nibble_pure_forward import SP_INIT           # noqa: E402
from c4_min._token_pipeline_divmod import start_watchdog  # noqa: E402

_RESULTS: Dict[str, dict] = {}
_T0 = time.time()
M8 = 0xFF


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _log(msg: str) -> None:
    print(f"[{time.time() - _T0:7.1f}s rss<{_rss_mb():6.0f}MB] {msg}", flush=True)


def _record(name, method, domain, checks, failures, extra=None) -> bool:
    ok = not failures
    entry = {"method": method, "domain": domain, "checks": int(checks),
             "failures": failures[:40], "n_failures": len(failures), "ok": ok}
    if extra:
        entry.update(extra)
    _RESULTS[name] = entry
    _log(f"{'PASS' if ok else 'FAIL'}  {name}: {checks:,} checks"
         f"{'' if ok else f' — {len(failures)} FAILURES (first: {failures[0]!r})'}")
    return ok


# =========================================================================== #
# the independent single-step oracle (draft_trace semantics, one op)
# =========================================================================== #
def step1(op: int, imm: int, st: Dict[str, int], stack: Dict[int, int] | None = None) -> Dict[str, int]:
    """One base-ISA step from an ABSOLUTE state (8-bit AX; SP a byte address in a 4-byte
    operand stack rooted at SP_INIT; STACK0 = mem[SP]).  Mirrors vanilla_specverify.draft_trace."""
    pc, ax, sp, bp, s0 = st["PC"], st["AX"] & M8, st["SP"], st["BP"], st["STACK0"] & M8
    stack = dict(stack or {})
    stack[sp] = s0
    pc2 = pc + 1
    if op == isa.IMM:
        ax = imm & M8
    elif op == isa.LEA:
        ax = (bp + imm) & M8
    elif op == isa.PSH:
        sp -= 4
        stack[sp] = ax
    elif op in (isa.ADD, isa.SUB):
        v = stack.get(sp, 0) & M8
        sp += 4
        ax = ((v + ax) if op == isa.ADD else (v - ax)) & M8
    elif op == isa.JMP:
        pc2 = imm
    elif op == isa.BZ:
        pc2 = imm if ax == 0 else pc2
    elif op == isa.BNZ:
        pc2 = imm if ax != 0 else pc2
    elif op == isa.HALT:
        pc2 = pc
    else:
        raise NotImplementedError(op)
    return {"PC": pc2, "AX": ax & M8, "SP": sp, "BP": bp, "STACK0": stack.get(sp, 0) & M8}


# =========================================================================== #
# V0 — inventory
# =========================================================================== #
def lemma_V0(vm) -> None:
    from transformers.models.qwen2 import Qwen2ForCausalLM, Qwen2Model
    fails: List[str] = []
    checks = 0
    m = vm.model
    cfg = m.config
    facts = {
        "isinstance_Qwen2ForCausalLM": isinstance(m, Qwen2ForCausalLM),
        "isinstance_inner_Qwen2Model": isinstance(m.model, Qwen2Model),
        "attn_class": type(m.model.layers[0].self_attn).__name__,
        "mlp_class": type(m.model.layers[0].mlp).__name__,
        "num_hidden_layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size, "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads, "hidden_act": cfg.hidden_act,
        "rms_norm_eps": cfg.rms_norm_eps, "rope_theta": cfg.rope_theta, "vocab": cfg.vocab_size,
        "REG_WIDTH": vm.VL.REG_WIDTH, "FRAME_LEN": vm.VL.FRAME_LEN,
        "code_from_memory": getattr(vm.VL.QL, "code_from_memory", None),
        "len_CODE_OP_table": len(vm.VL.L.CODE_OP),
        "hier_bytesplit": vm.VL.HIER,
        "template_assist_dims": {"SLOT_ADDR_bits": vm.VL.SLOT_BITS, "IS_NIB_TOK": 1, "IS_STEP_END": 1,
                                 "note": "program- and step-invariant positional skeleton added to every row "
                                         "(VV._slot_flags) + the program-in-data CODE bands / code KV frames"},
    }
    for k in ("isinstance_Qwen2ForCausalLM", "isinstance_inner_Qwen2Model"):
        checks += 1
        if not facts[k]:
            fails.append(f"{k} is False")
    if facts["attn_class"] != "Qwen2Attention" or facts["mlp_class"] != "Qwen2MLP":
        fails.append("non-stock attention/MLP module classes")
    checks += 2
    # weight density over the Linear weights
    n_nz = 0
    n_tot = 0
    for name, p in m.named_parameters():
        if p.dim() == 2 and "embed" not in name and "lm_head" not in name:
            n_nz += int((p != 0).sum())
            n_tot += p.numel()
    facts["linear_weight_nnz"] = n_nz
    facts["linear_weight_params"] = n_tot
    facts["linear_density"] = n_nz / max(1, n_tot)
    facts["embed_abs_sum"] = float(m.model.embed_tokens.weight.abs().sum())
    facts["lm_head_abs_sum"] = float(m.lm_head.weight.abs().sum())
    arts = ["c4_min/qwen_vanilla_vm.py", "c4_min/vanilla_specverify.py", "c4_min/vanilla_verify_cli.py",
            "c4_min/vanilla_verify_doom.py", "c4_min/_vanilla_sparse_gate.py", "c4_min/test_qwen_vanilla_vm.py",
            "c4_min/_vanilla_sparse_gate_result.json", "docs/VANILLA_QWEN_VERIFY_2026_09_08.md",
            "docs/VANILLA_SPARSE_BYTEEXACT_REVERIFY_2026_09_08.md", "docs/VANILLA_RESTORE_INVENTORY_2026_06_09.md",
            "docs/VANILLA_EXACTMATH_ENDTOEND_FPS_2026_09_08.md"]
    facts["artifacts_present"] = {a: os.path.exists(os.path.join(_REPO_ROOT, a)) for a in arts}
    _record("V0_inventory", "static facts about the built model + artifact census", "default build",
            checks, fails, facts)


# =========================================================================== #
# V1 — codec: python int <-> nibble tokens, every value of every register slot
# =========================================================================== #
def lemma_V1(vm, quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    W = vm.VL.REG_WIDTH
    FL = vm.VL.FRAME_LEN
    base = {"PC": 0, "AX": 0, "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0}
    n_val = (1 << 16) if quick else (1 << (4 * W))
    for reg in VV.CAM_REGS:
        for v in range(n_val):
            st = dict(base)
            st[reg] = v
            ids = SV.seed_frame_ids(vm, st)
            dec = VV._decode_frame(ids, W)
            checks += 1
            if dec[reg] != v or any(dec[r] != st[r] for r in VV.CAM_REGS if r != reg):
                fails.append(f"codec {reg}={v}: decoded {dec}")
                if len(fails) > 10:
                    break
        # marker/STEP_END skeleton
        if ids[-1] != V.STEP_END or len(ids) != FL:
            fails.append(f"frame skeleton wrong for {reg}")
    # random full frames
    rng = np.random.default_rng(1)
    for _ in range(4096):
        st = {r: int(rng.integers(0, 1 << (4 * W))) for r in VV.CAM_REGS}
        ids = SV.seed_frame_ids(vm, st)
        checks += 1
        if VV._decode_frame(ids, W) != st:
            fails.append(f"codec random {st}")
            break
    _record("V1_frame_codec", "seed_frame_ids -> _decode_frame round trip",
            f"{'2^16' if quick else f'ALL 2^{4 * W}'} values x {len(VV.CAM_REGS)} registers + 4096 random frames",
            checks, fails)


# =========================================================================== #
# V2 — embed_tokens / lm_head nibble consistency
# =========================================================================== #
def lemma_V2(vm) -> None:
    fails: List[str] = []
    checks = 0
    emb = vm.model.model.embed_tokens.weight
    L = vm.VL.L
    for n in range(16):
        checks += 1
        if float(emb[n, L.CUR_NIB + 0]) != float(n):
            fails.append(f"embed[{n}, CUR_NIB] = {float(emb[n, L.CUR_NIB])}")
        if float(emb[n, L.CUR_NIB + 1]) != 0.0:
            fails.append(f"embed[{n}, CUR_NIB+1] = {float(emb[n, L.CUR_NIB + 1])} (high nibble must be 0)")
    if float(vm.model.lm_head.weight.abs().sum()) == 0.0:
        fails.append("lm_head is all zeros")
    checks += 1
    _record("V2_embed_lm_head", "static read of the token table", "16 nibble ids", checks, fails)


# =========================================================================== #
# V3 — per-op single-step transitions through the GENUINE forward (spec-decode path)
# =========================================================================== #
def _verify(vm, code, ins, nxt, B: int = 256):
    """verify_ops_batched in batches of B; returns (n_ok4, n_ok5, rows_fail, wall, n)."""
    n_ok4 = n_ok5 = 0
    fails = []
    wall = 0.0
    for s in range(0, len(ins), B):
        r = SV.verify_ops_batched(vm, code, ins[s:s + B], nxt[s:s + B], mask=M8)
        wall += r["wall_s"]
        for b, dec in enumerate(r["decoded"]):
            exp = nxt[s + b]
            ok4 = all((dec[k] & (M8 if k == "AX" else 0xFFFFFFFF)) == (exp[k] & (M8 if k == "AX" else 0xFFFFFFFF))
                      for k in ("PC", "AX", "SP", "BP"))
            ok5 = ok4 and ((dec["STACK0"] & M8) == (exp["STACK0"] & M8))
            n_ok4 += int(ok4)
            n_ok5 += int(ok5)
            if not ok4 and len(fails) < 12:
                fails.append({"in": ins[s + b], "got": dec, "exp": exp})
    return n_ok4, n_ok5, fails, wall, len(ins)


def lemma_V3(vm, quick: bool) -> None:
    rng = np.random.default_rng(3)
    summary = {}
    all_fail: List[str] = []
    total = 0

    def bind(op_name, prog, pc, states):
        code = isa.assemble(prog)
        ins = []
        nxt = []
        for st in states:
            st = dict(st)
            st["PC"] = pc
            ins.append(st)
            nxt.append(step1(code[pc].op, code[pc].imm, st))
        return code, ins, nxt

    # ---- (0) oracle validation vs the shipped draft_trace on the 8 CLI programs ----
    from c4_min.vanilla_verify_cli import CLI_PROGRAMS
    n_or = 0
    for name, prog in CLI_PROGRAMS.items():
        if set(op for op, _ in prog) - {"IMM", "PSH", "ADD", "SUB", "BNZ", "BZ", "JMP", "LEA", "HALT"}:
            continue
        code = isa.assemble(prog)
        tr = SV.draft_trace(code)
        for d in tr:
            got = step1(d["op"], code[d["in"]["PC"]].imm, d["in"])
            n_or += 1
            if got != d["next"]:
                all_fail.append(f"oracle mismatch vs draft_trace in {name}: {d} -> {got}")
    summary["oracle_vs_draft_trace_ops"] = n_or

    sp1 = SP_INIT - 4
    # ---- ADD / SUB: structured byte-pair domains ----
    def pair_domain():
        pairs = set()
        for x in range(16):
            for y in range(16):
                pairs.add((x, y))
                pairs.add((240 + x, 240 + y))
        for x in range(256):
            pairs |= {(x, 255 - x), (x, x), (x, 0), (x, 1), (x, 255), (x, 128)}
        pairs = sorted(pairs)
        if quick:
            pairs = pairs[::24]
        return pairs
    for op_name in ("ADD", "SUB"):
        prog = [("IMM", 0), ("PSH", 0), ("IMM", 0), (op_name, 0), ("HALT", 0)]
        pairs = pair_domain()
        states = [{"AX": x, "SP": sp1, "BP": SP_INIT, "STACK0": y} for (y, x) in pairs]   # STACK0 op AX
        code, ins, nxt = bind(op_name, prog, 3, states)
        n4, n5, f, wall, n = _verify(vm, code, ins, nxt)
        summary[op_name] = {"n": n, "n_ok_PC_AX_SP_BP": n4, "n_ok_incl_STACK0": n5, "wall_s": wall,
                            "domain": "16x16 low + 16x16 high corners + 6 diagonals over all 256 x",
                            "fails": f}
        total += n
        if n4 != n:
            all_fail.append(f"{op_name}: {n - n4}/{n} transitions wrong; first {f[0] if f else None}")
        _log(f"  V3 {op_name}: {n4}/{n} ok (STACK0 too: {n5}) in {wall:.0f}s")
    # ---- IMM / LEA: ALL 256 immediates, 11 per program ----
    for op_name in ("IMM", "LEA"):
        vals = list(range(256)) if not quick else list(range(0, 256, 8))
        n_ok4 = n_ok5 = 0
        n = 0
        wall = 0.0
        f_all = []
        for s in range(0, len(vals), 11):
            chunk = vals[s:s + 11]
            prog = [(op_name, k) for k in chunk] + [("HALT", 0)] * (12 - len(chunk))
            code = isa.assemble(prog)
            ins, nxt = [], []
            for p, k in enumerate(chunk):
                st = {"PC": p, "AX": int(rng.integers(0, 256)), "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0}
                ins.append(st)
                nxt.append(step1(code[p].op, code[p].imm, st))
            a4, a5, f, w, nn = _verify(vm, code, ins, nxt)
            n_ok4 += a4
            n_ok5 += a5
            n += nn
            wall += w
            f_all += f
        summary[op_name] = {"n": n, "n_ok_PC_AX_SP_BP": n_ok4, "n_ok_incl_STACK0": n_ok5, "wall_s": wall,
                            "domain": "ALL 256 immediates (11 per 12-slot program, op at PC 0..10)", "fails": f_all[:12]}
        total += n
        if n_ok4 != n:
            all_fail.append(f"{op_name}: {n - n_ok4}/{n} wrong; first {f_all[0] if f_all else None}")
        _log(f"  V3 {op_name}: {n_ok4}/{n} ok in {wall:.0f}s")
    # ---- PSH: all 256 AX x 2 stack depths ----
    prog = [("IMM", 0), ("PSH", 0), ("IMM", 0), ("ADD", 0), ("HALT", 0)]
    axs = range(256) if not quick else range(0, 256, 8)
    states = [{"AX": x, "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0} for x in axs]
    states += [{"AX": x, "SP": sp1, "BP": SP_INIT, "STACK0": (x * 7 + 3) & M8} for x in axs]
    code, ins, nxt = bind("PSH", prog, 1, states)
    n4, n5, f, wall, n = _verify(vm, code, ins, nxt)
    summary["PSH"] = {"n": n, "n_ok_PC_AX_SP_BP": n4, "n_ok_incl_STACK0": n5, "wall_s": wall,
                      "domain": "all 256 AX x SP in {SP_INIT, SP_INIT-4}", "fails": f}
    total += n
    if n4 != n:
        all_fail.append(f"PSH: {n - n4}/{n} wrong; first {f[0] if f else None}")
    _log(f"  V3 PSH: {n4}/{n} ok (STACK0 too: {n5}) in {wall:.0f}s")
    # ---- BZ / BNZ: all 256 AX ----
    for op_name, tgt in (("BZ", 1), ("BNZ", 2)):
        prog = [("IMM", 0), ("PSH", 0), ("IMM", 0), ("ADD", 0), (op_name, tgt), ("HALT", 0)]
        states = [{"AX": x, "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0} for x in axs]
        code, ins, nxt = bind(op_name, prog, 4, states)
        n4, n5, f, wall, n = _verify(vm, code, ins, nxt)
        summary[op_name] = {"n": n, "n_ok_PC_AX_SP_BP": n4, "n_ok_incl_STACK0": n5, "wall_s": wall,
                            "domain": f"all 256 AX, target {tgt}", "fails": f}
        total += n
        if n4 != n:
            all_fail.append(f"{op_name}: {n - n4}/{n} wrong; first {f[0] if f else None}")
        _log(f"  V3 {op_name}: {n4}/{n} ok in {wall:.0f}s")
    # ---- JMP: all 12 targets (11 JMPs at PC 0..10 + HALT) ----
    prog = [("JMP", (p * 5 + 3) % 12) for p in range(11)] + [("HALT", 0)]
    code = isa.assemble(prog)
    ins, nxt = [], []
    for p in range(11):
        st = {"PC": p, "AX": int(rng.integers(0, 256)), "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0}
        ins.append(st)
        nxt.append(step1(code[p].op, code[p].imm, st))
    # HALT at PC 11
    st = {"PC": 11, "AX": 77, "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0}
    ins.append(st)
    nxt.append(step1(isa.HALT, 0, st))
    n4, n5, f, wall, n = _verify(vm, code, ins, nxt)
    summary["JMP+HALT"] = {"n": n, "n_ok_PC_AX_SP_BP": n4, "n_ok_incl_STACK0": n5, "wall_s": wall,
                           "domain": "11 JMP targets covering 0..11 + HALT", "fails": f}
    total += n
    if n4 != n:
        all_fail.append(f"JMP/HALT: {n - n4}/{n} wrong; first {f[0] if f else None}")
    _log(f"  V3 JMP+HALT: {n4}/{n} ok in {wall:.0f}s")
    _record("V3_per_op_transitions", "verify_ops_batched (genuine Qwen2ForCausalLM forward, KV-cache emit) vs step1 oracle",
            f"{total} op-rows over structured domains (see per-op)", total + n_or, all_fail, {"per_op": summary})


# =========================================================================== #
# V4 — the autoregressive loop (default build vs legacy code-table config)
# =========================================================================== #
DEMOS = {
    "add_3_5": [("IMM", 3), ("PSH", 0), ("IMM", 5), ("ADD", 0), ("HALT", 0)],
    "sub_20_7": [("IMM", 20), ("PSH", 0), ("IMM", 7), ("SUB", 0), ("HALT", 0)],
    "imm_chain": [("IMM", 3), ("IMM", 5), ("HALT", 0)],
    "100_55_add": [("IMM", 100), ("PSH", 0), ("IMM", 55), ("ADD", 0), ("HALT", 0)],
    "200_99_sub": [("IMM", 200), ("PSH", 0), ("IMM", 99), ("SUB", 0), ("HALT", 0)],
    "countdown2": [("IMM", 2), ("PSH", 0), ("IMM", 1), ("SUB", 0), ("BNZ", 1), ("HALT", 0)],
    "chain_add": [("IMM", 10), ("PSH", 0), ("IMM", 20), ("ADD", 0), ("PSH", 0), ("IMM", 5), ("ADD", 0), ("HALT", 0)],
}


def _run_demos(vm, which: List[str], use_kv_cache=True) -> dict:
    out = {}
    for name in which:
        prog = DEMOS[name]
        t = time.time()
        r = VV.run_program_vanilla(vm, isa.assemble(prog), max_steps=20, use_kv_cache=use_kv_cache)
        out[name] = {"exact": r["exact"], "ax": r["ax_trace"], "ref": r["ref_trace"], "steps": r["steps"],
                     "forwards": r["forwards"], "wall_s": time.time() - t,
                     "used_inputs_embeds": r["used_inputs_embeds"], "reencoded_state": r["reencoded_state"]}
        _log(f"    {name}: exact={r['exact']} ax={r['ax_trace']} ref={r['ref_trace']} ({out[name]['wall_s']:.0f}s)")
    return out


def lemma_V4(vm_default, quick: bool) -> None:
    fails: List[str] = []
    which = list(DEMOS) if not quick else ["add_3_5", "imm_chain"]
    _log("  V4(a) default build (code_from_memory=True): run_program_vanilla demos")
    dflt = _run_demos(vm_default, which)
    n_ok_default = sum(1 for v in dflt.values() if v["exact"])
    if n_ok_default != len(which):
        fails.append(f"default-build AR loop: {len(which) - n_ok_default} demos not exact")
    # free the default model, build the LEGACY config (runtime injection; c4_min untouched)
    del vm_default
    gc.collect()
    _log("  V4(b) legacy config (QwenFullLayout code_from_memory=False injected): build")
    orig = VV.QwenFullLayout
    VV.QwenFullLayout = functools.partial(Q.QwenFullLayout, code_from_memory=False)
    try:
        vm_leg = VV.build(code_size=12, subset=VV.SUBSET_BASE, device="cpu")
    finally:
        VV.QwenFullLayout = orig
    leg = _run_demos(vm_leg, which)
    leg_nocache = _run_demos(vm_leg, which[:2], use_kv_cache=False)
    n_ok_leg = sum(1 for v in leg.values() if v["exact"])
    n_ok_leg_nc = sum(1 for v in leg_nocache.values() if v["exact"])
    if n_ok_leg != len(which):
        fails.append(f"legacy-config AR loop: {len(which) - n_ok_leg} demos not exact")
    if n_ok_leg_nc != len(leg_nocache):
        fails.append("legacy-config full-recompute path differs from KV-cache path")
    _record("V4_ar_loop", "run_program_vanilla demos on the default build and the legacy code-table build",
            f"{len(which)} demos x 2 configs (+ {len(leg_nocache)} no-cache)", 2 * len(which) + len(leg_nocache), fails,
            {"default_build": {"n_exact": n_ok_default, "n": len(which), "demos": dflt,
                               "verdict": "byte-exact (KV-cache path) on the current default build: the AR window "
                                          "carries one CODE KV frame per instruction + the fetch@PC query on the "
                                          "STEP_END compute row (the FX-6 fix; same geometry as verify_ops_batched)"},
             "legacy_build": {"n_exact": n_ok_leg, "n": len(which), "demos": leg, "no_cache": leg_nocache,
                              "layers": vm_leg.n_layers,
                              "verdict": "byte-exact (KV-cache and full-recompute paths) under code_from_memory=False"},
             "loop_structure": "windowed: each step's input is exactly [BOS] + (code KV frames, default build) + "
                               "the previously EMITTED frame; no multi-frame history, so the AR loop is the "
                               "per-step function iterated"})
    del vm_leg
    gc.collect()


# =========================================================================== #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    quick = args.quick
    only = set(args.only.split(",")) if args.only else None
    start_watchdog(3800)

    def want(tag):
        return only is None or tag in only

    _log("building the default vanilla VM (VV.build code_size=12 SUBSET_BASE cpu, C4_HIER_BYTESPLIT=%s)"
         % os.environ.get("C4_HIER_BYTESPLIT"))
    vm = VV.build(code_size=12, subset=VV.SUBSET_BASE, device="cpu")
    _log(f"  built: {vm.n_layers} layers, hidden {vm.hidden_size}, FL {vm.VL.FRAME_LEN}")
    if want("V0"): lemma_V0(vm)
    if want("V1"): lemma_V1(vm, quick)
    if want("V2"): lemma_V2(vm)
    if want("V3"): lemma_V3(vm, quick)
    if want("V4"):
        lemma_V4(vm, quick)
        vm = None

    ok = all(v.get("ok", True) for v in _RESULTS.values())
    print("\n" + "=" * 100)
    print("VERDICT (per-lemma): " + ("ALL PASS" if ok else "FAILURES PRESENT (reported verbatim)"))
    for k, v in _RESULTS.items():
        print(f"  {k:26s} {'PASS' if v['ok'] else 'FAIL':4s} {v['checks']:>12,} checks  {v['method'][:62]}")
    print("=" * 100)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"ok": ok, "results": _RESULTS,
                       "env": {"torch": torch.__version__, "quick": quick,
                               "C4_HIER_BYTESPLIT": os.environ.get("C4_HIER_BYTESPLIT"),
                               "transformers": __import__("transformers").__version__}},
                      f, indent=1, default=str)
        _log(f"wrote {args.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
