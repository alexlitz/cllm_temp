#!/usr/bin/env python3
r"""vanilla_specverify.py — SPEC-DECODE VERIFY on the GENUINE vanilla ``Qwen2ForCausalLM``.

This is the VERIFIER for the draft->verify pipeline, replacing the bespoke half-limb
tensor VM (``Fp32LimbFullISAVM`` / ``seg_verify`` in the C drivers) with a REAL
transformer forward.  ``isinstance(model, Qwen2ForCausalLM) == True`` — real
Qwen2Attention (RoPE/GQA), real Qwen2MLP (SwiGLU), real embed_tokens + lm_head,
standard autoregressive emit loop.

WHY SPEC-DECODE (the wiring to the source-ABI draft)
====================================================
The source-ABI draft (``c4_min/selfhost/c4_source_absabi.py``) emits ORACLE-ABSOLUTE
c4-VM-state checkpoints (pc/sp/bp/ax + memory seed) at statement leaders where the
elided-operand depth is 0.  These are the per-op ABSOLUTE input states.  The vanilla
verify does NOT autoregress its own multi-step register state (which would require the
read-CAM to perfectly recency-select across many frames); instead, for EACH op the
draft supplies the absolute input register frame, and the verifier runs ONE genuine
Qwen2 forward to emit the NEXT register frame, decoding it and confirming it equals the
oracle transition.  This is exactly speculative decoding: the fast draft proposes the
per-op input states; the heavy genuine transformer VERIFIES each transition.  Because
each op is independent given its draft-provided input, all of a frame's ops verify in
PARALLEL (whole-frame batched) — one batched forward over B seeded windows.

BYTE-EXACT GATE
===============
For each verified op:  decode(vanilla_forward(seed(input_state))) == oracle_step(input_state),
L-inf = 0 / integer-decode-exact on (PC, AX, SP, BP).  A single mismatch = FAIL.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from . import isa
from . import blogspec_vocab as V
from .nibble_pure_forward import SP_INIT
from . import qwen_vanilla_vm as VV


# ---------------------------------------------------------------------------
# Seed an INPUT register frame for a single op from an ABSOLUTE state dict.
# ---------------------------------------------------------------------------
def seed_frame_ids(vm: VV.VanillaVM, state: Dict[str, int]) -> List[int]:
    """Build the FL-token input register frame token ids for the absolute ``state``
    (keys PC/AX/SP/BP/STACK0).  Identical layout to run_program_vanilla's seed."""
    W = vm.VL.REG_WIDTH
    ids: List[int] = []
    for ri, reg in enumerate(VV.CAM_REGS):
        ids.append(VV.FRAME_MARKERS[ri])
        v = int(state.get(reg, 0))
        for j in range(W):
            ids.append(VV._nibble_token((v >> (4 * j)) & 0xF))
    ids.append(V.STEP_END)
    assert len(ids) == vm.VL.FRAME_LEN
    return ids


def _slot_overlay_rows(vm: VV.VanillaVM):
    """Per-slot overlay row dict for each of the FL register-frame slots (structural
    flags only — the program lives in the separate CODE-FRAME KV tokens, fetched@PC)."""
    VL = vm.VL
    FL = VL.FRAME_LEN
    rows = []
    for s in range(FL):
        rows.append(dict(VV._slot_flags(VL, s)))
    return rows


@torch.no_grad()
def verify_ops_batched(vm: VV.VanillaVM, code: List[isa.Instr],
                       input_states: List[Dict[str, int]],
                       oracle_next: List[Dict[str, int]],
                       mask: int = 0xFF) -> Dict[str, object]:
    """WHOLE-FRAME BATCHED spec-decode verify: given a batch of per-op ABSOLUTE input
    states (from the draft) and the oracle NEXT states, run the GENUINE vanilla Qwen2
    forward on ALL of them in parallel and confirm each emitted next-frame decodes to
    the oracle transition.  Returns pass/fail + per-op decoded states + timing.

    The forward is the standard incremental decode: prefill ``[BOS] + [code KV frames]
    + input_frame`` (the program lives in the CODE-FRAME KV tokens, fetched@PC by the
    baked code-CAM — the genuine 'Universal = bytecode fetched by PC' mechanism), then
    emit the FL next-frame tokens one at a time, extending the KV cache — all B windows
    batched into one tensor per step.

    The op's PC (from the draft's absolute checkpoint) drives the fetch query on the
    STEP_END compute row, so each op fetches its OWN instruction from KV."""
    from transformers import DynamicCache
    from . import qwen_full_vm as Q
    model = vm.model
    VL = vm.VL
    L = VL.L
    FL = VL.FRAME_LEN
    B = len(input_states)
    slot_ov = _slot_overlay_rows(vm)              # FL structural dicts

    n_code = len(code)
    # window: [BOS] + [n_code code KV frames] + [FL register frame]
    ctx_len = 1 + n_code + FL
    reg0 = 1 + n_code                             # first register-frame position

    prefill_ids = torch.zeros(B, ctx_len, dtype=torch.long, device=vm.device)
    for b in range(B):
        prefill_ids[b, 0] = V.BOS
        for c in range(n_code):
            prefill_ids[b, 1 + c] = V.MEM          # code frames ride the MEM token id
        fr = seed_frame_ids(vm, input_states[b])
        for p, tid in enumerate(fr):
            prefill_ids[b, reg0 + p] = tid
    STEP_END_POS = reg0 + FL - 1                    # the compute row (fetch query goes here)

    ov = torch.zeros(B, ctx_len, vm.hidden_size, device=vm.device)
    # (1) CODE-FRAME KV tokens: IS_CODE + CODE_KEY_BIN=bits(i) + CODE_OPV/CODE_IMMV.
    for c, ins in enumerate(code):
        p = 1 + c
        ov[:, p, L.IS_CODE] = 1.0
        for bkey, bit in enumerate(Q._address_bits(c, Q.CODE_ADDR_BITS)):
            if bit:
                ov[:, p, L.CODE_KEY_BIN + bkey] = 1.0
        ov[:, p, L.CODE_OPV] = float(ins.op)
        ov[:, p, L.CODE_IMMV] = float(Q._signed_imm(ins.imm))
    # (2) register-frame structural slot flags.
    for p in range(FL):
        for d, val in VV._slot_flags(VL, p).items():
            ov[:, reg0 + p, d] = val
    # (3) the fetch@PC query on the STEP_END compute row — PER-OP PC (from the draft).
    for b in range(B):
        pc = int(input_states[b].get("PC", 0))
        ov[b, STEP_END_POS, L.IS_FETCH] = 1.0
        for bq, bit in enumerate(Q._address_bits(pc & ((1 << Q.CODE_ADDR_BITS) - 1),
                                                 Q.CODE_ADDR_BITS)):
            if bit:
                ov[b, STEP_END_POS, L.CODE_QRY_BIN + bq] = 1.0

    torch.cuda.synchronize() if vm.device.startswith("cuda") else None
    t0 = time.time()

    cache = DynamicCache()
    prefill_emb = model.model.embed_tokens(prefill_ids) + ov
    pos = torch.arange(ctx_len, device=vm.device).unsqueeze(0).expand(B, -1)
    out = model(inputs_embeds=prefill_emb, past_key_values=cache,
                position_ids=pos, use_cache=True)
    n_forwards = 1
    nxt = out.logits[:, -1].argmax(dim=-1)        # [B] frame slot 0
    emitted = [nxt]
    for k in range(1, FL):
        row = model.model.embed_tokens(emitted[-1].unsqueeze(1))   # [B,1,H]
        for d, val in slot_ov[k - 1].items():
            row[:, 0, d] += val
        cur_pos = torch.full((B, 1), ctx_len + k - 1, device=vm.device, dtype=torch.long)
        out = model(inputs_embeds=row, past_key_values=cache,
                    position_ids=cur_pos, use_cache=True)
        n_forwards += 1
        emitted.append(out.logits[:, -1].argmax(dim=-1))
    frames = torch.stack(emitted, dim=1)          # [B, FL]

    torch.cuda.synchronize() if vm.device.startswith("cuda") else None
    wall = time.time() - t0

    # --- decode + compare (part of the honest end-to-end wall) -----------------------
    t1 = time.time()
    W = VL.REG_WIDTH
    n_ok = 0
    decoded = []
    fails = []
    frames_cpu = frames.cpu().tolist()
    for b in range(B):
        reg = VV._decode_frame(frames_cpu[b], W)
        decoded.append(reg)
        exp = oracle_next[b]
        ok = all((reg.get(k, 0) & (mask if k == "AX" else 0xFFFFFFFF)) ==
                 (exp.get(k, 0) & (mask if k == "AX" else 0xFFFFFFFF))
                 for k in ("PC", "AX", "SP", "BP"))
        if ok:
            n_ok += 1
        else:
            if len(fails) < 8:
                fails.append({"b": b, "in": input_states[b], "got": reg, "exp": exp})
    decode_wall = time.time() - t1

    return {"B": B, "n_ok": n_ok, "all_ok": (n_ok == B),
            "forwards": n_forwards, "fwd_wall_s": wall, "decode_wall_s": decode_wall,
            "wall_s": wall + decode_wall, "fails": fails, "decoded": decoded}


# ---------------------------------------------------------------------------
# THE ORACLE / DRAFT: absolute per-op c4-VM-state checkpoints.
# ---------------------------------------------------------------------------
# This is the CPU c4 single-stepper that models what the fast source-ABI draft
# (c4_source_absabi.py) checkpoints at each statement leader: the ABSOLUTE
# (PC, AX, SP, BP, STACK0) input state of each op AND the resulting next state.
# The vanilla verify seeds the INPUT and checks the emitted NEXT == this oracle's next.
# It matches the vanilla VM's register conventions: SP is a byte address in a 4-byte-cell
# operand stack rooted at SP_INIT (0x10000), STACK0 = mem[SP] (top of operand stack),
# HALT does NOT advance PC (it terminates).  8-bit AX (base/cmp/bitwise).
_MASK8 = 0xFF


def draft_trace(code: List[isa.Instr], max_steps: int = 256) -> List[Dict[str, object]]:
    """Return the per-op ABSOLUTE-checkpoint trace the draft would emit:
    ``[{'in': {PC,AX,SP,BP,STACK0}, 'op': op, 'next': {...}}, ...]`` for the base/
    cmp/bitwise 8-bit subset (the CLI programs the vanilla verify checks)."""
    from .nibble_pure_forward import SP_INIT
    ax = 0; pc = 0; sp = SP_INIT; bp = SP_INIT
    stack: Dict[int, int] = {}

    def top() -> int:
        return stack.get(sp, 0) & _MASK8

    out: List[Dict[str, object]] = []
    steps = 0
    code = list(code)
    while 0 <= pc < len(code) and steps < max_steps:
        steps += 1
        ins = code[pc]; op, imm = ins.op, ins.imm
        inp = {"PC": pc, "AX": ax & _MASK8, "SP": sp, "BP": bp, "STACK0": top()}
        pc2 = pc + 1
        halted = False
        if op == isa.IMM:
            ax = imm & _MASK8
        elif op == isa.LEA:
            ax = (bp + imm) & _MASK8
        elif op == isa.PSH:
            sp -= 4; stack[sp] = ax & _MASK8
        elif op in (isa.ADD, isa.SUB, isa.AND, isa.OR, isa.XOR,
                    isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            v = stack.get(sp, 0) & _MASK8; sp += 4
            if op == isa.ADD:   ax = (v + ax) & _MASK8
            elif op == isa.SUB: ax = (v - ax) & _MASK8
            elif op == isa.AND: ax = v & ax
            elif op == isa.OR:  ax = v | ax
            elif op == isa.XOR: ax = v ^ ax
            elif op == isa.EQ:  ax = 1 if v == ax else 0
            elif op == isa.NE:  ax = 1 if v != ax else 0
            elif op == isa.LT:  ax = 1 if v < ax else 0
            elif op == isa.GT:  ax = 1 if v > ax else 0
            elif op == isa.LE:  ax = 1 if v <= ax else 0
            elif op == isa.GE:  ax = 1 if v >= ax else 0
        elif op == isa.JMP:
            pc2 = imm
        elif op == isa.BZ:
            pc2 = imm if (ax & _MASK8) == 0 else pc2
        elif op == isa.BNZ:
            pc2 = imm if (ax & _MASK8) != 0 else pc2
        elif op == isa.HALT:
            halted = True; pc2 = pc          # HALT terminates; PC does not advance
        else:
            raise NotImplementedError(f"draft_trace: op {op} not in CLI subset")
        pc = pc2
        nxt = {"PC": pc, "AX": ax & _MASK8, "SP": sp, "BP": bp, "STACK0": top()}
        out.append({"in": inp, "op": op, "next": nxt})
        if halted:
            break
    return out
