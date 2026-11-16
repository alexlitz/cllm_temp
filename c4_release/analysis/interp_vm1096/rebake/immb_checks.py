"""IMM-B rebake (C4_REBAKE_IMMB_OB1_CARRY) authoring-time checks on the
flag-ON scratch build:

  1. compare_symbolic_to_lowered_ffn on the 32 OB1 relay rules (fresh lowering
     AND the BAKED post-op module, lower=False);
  2. compare_symbolic_to_lowered_attn on the L13 head-9 OB1 carry head spec;
     bake closure (every baked head-9 cell == a declared cell, none extra);
  3. FX8-e item 5 — the AX_CARRY band-pass kill margins re-probed at the
     widened value domain: at every AX byte-1 predictor row of a battery
     carrying byte-1 values 0x00..0xFF (+ ALU / JMP / control-flow tapes),
     the AX_CARRY_OVERFLOW precursor inputs (AX_CARRY_HI+2, sum AX_CARRY,
     ADDR_B1_HI+8), the relay pre-activation margin (up/S), the head-9 select
     probability on the prev byte-1 token row, and whether the relay fired;
     fresh rows must stay dark, carried rows must fire with the right value.

  REBAKE_ROOT=<scratch> C4_REBAKE_IMMB_OB1_CARRY=1 python immb_checks.py OUT.json
"""

import contextlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_immb")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
assert os.environ.get("C4_REBAKE_IMMB_OB1_CARRY") == "1"

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import proof_tranche1 as t1  # noqa: E402
import proof_phase2 as p2  # noqa: E402

OUT = sys.argv[1]
rep = {}

from neural_vm.unified_compiler.full_vm_compiler_dynamic import (  # noqa: E402
    compile_full_vm_dynamic,
)
from neural_vm.unified_compiler.ir import (  # noqa: E402
    CompilerIR, compare_symbolic_to_lowered_ffn, compare_symbolic_to_lowered_attn,
)
from neural_vm.unified_compiler.ops import l11_ops as L  # noqa: E402
from neural_vm.vm_step import Token  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    model, layout = compile_full_vm_dynamic(disk_cache=False)
model.eval()
dp = layout.dim_positions
S = 100.0

# ---------------------------------------------------------------- 1. FFN
rules = L._ax_byte1_ob1_relay_rules()
ir = CompilerIR()
ir.layer(0).ffn.rules.extend(rules)
r_fresh = compare_symbolic_to_lowered_ffn(ir, dp, S=S, dim=int(model.d_model))
# locate the baked relay module: the post-op PureFFN whose W_gate reads OB1
ob1 = list(range(dp["OB1_LO_PREV_STEP"], dp["OB1_LO_PREV_STEP"] + 16)) + \
    list(range(dp["OB1_HI_PREV_STEP"], dp["OB1_HI_PREV_STEP"] + 16))
relay_blk = None
for i, b in enumerate(model.blocks):
    f = getattr(b, "ffn", None)
    if f is None or not hasattr(f, "W_gate"):
        continue
    Wg = f.W_gate.data
    if Wg.is_sparse:
        Wg = Wg.to_dense()
    if Wg.shape[0] == len(rules) and Wg[:, ob1].abs().sum() > 0:
        relay_blk = i
r_baked = None
if relay_blk is not None:
    r_baked = compare_symbolic_to_lowered_ffn(
        ir, dp, S=S, ffn=model.blocks[relay_blk].ffn, lower=False)
# no other module reads OB1 / the retired b1 rules are gone
other_readers = []
b1_left = []
for i, b in enumerate(model.blocks):
    f = getattr(b, "ffn", None)
    if f is None or not hasattr(f, "W_up") or i == relay_blk:
        continue
    for nm in ("W_up", "W_gate"):
        W = getattr(f, nm).data
        if W.is_sparse:
            W = W.to_dense()
        if W[:, ob1].abs().sum() > 0:
            other_readers.append((i, nm))
rep["ffn_compare"] = {
    "n_rules": len(rules),
    "fresh_ok": bool(getattr(r_fresh, "ok", False)),
    "fresh_report": str(r_fresh)[:800],
    "relay_block": relay_blk,
    "baked_ok": bool(getattr(r_baked, "ok", False)) if r_baked is not None else None,
    "baked_report": str(r_baked)[:800] if r_baked is not None else None,
    "other_ob1_ffn_readers": other_readers,
}
print("[ffn]", json.dumps(rep["ffn_compare"])[:600], flush=True)

# ---------------------------------------------------------------- 2. attn
head_idx = L._OB1_HEAD_IDX
spec = L._AX_BYTE1_OB1_CARRY_BUNDLE.carry_head_spec_builder(dp, head_idx)
attn = model.blocks[20].attn
HD = attn.W_q.shape[0] // attn.num_heads
r_attn = compare_symbolic_to_lowered_attn(
    spec, HD, num_heads=attn.num_heads, dim=int(model.d_model))
# bake closure: baked head-9 nonzero cells == declared cells
decl = {}
for kind, writes in (("q", spec.q), ("k", spec.k), ("v", spec.v)):
    for w in writes:
        decl[(kind, head_idx * HD + w.slot, w.dim)] = float(w.weight)
for w in spec.o:
    decl[("o", w.out_dim if hasattr(w, "out_dim") else w.dim,
          head_idx * HD + w.slot)] = float(w.weight)
baked = {}
for kind, M in (("q", attn.W_q), ("k", attn.W_k), ("v", attn.W_v)):
    blk = M.data[head_idx * HD:(head_idx + 1) * HD]
    for (r, c) in (blk != 0).nonzero().tolist():
        baked[(kind, head_idx * HD + r, c)] = float(blk[r, c])
Wo = attn.W_o.data[:, head_idx * HD:(head_idx + 1) * HD]
for (r, c) in (Wo != 0).nonzero().tolist():
    baked[("o", r, head_idx * HD + c)] = float(Wo[r, c])
missing = [k for k in decl if k not in baked]
extra = [k for k in baked if k not in decl]
mism = [k for k in decl if k in baked and abs(decl[k] - baked[k]) > 1e-6]
rep["attn_compare"] = {
    "ok": bool(getattr(r_attn, "ok", False)),
    "report": str(r_attn)[:800],
    "head": head_idx, "HD": HD, "num_heads": attn.num_heads,
    "alibi_slope": float(attn.alibi_slopes[head_idx])
    if getattr(attn, "alibi_slopes", None) is not None else None,
    "declared_cells": len(decl), "baked_cells": len(baked),
    "missing": [str(k) for k in missing[:10]], "extra": [str(k) for k in extra[:10]],
    "mismatch": [str(k) for k in mism[:10]],
}
print("[attn]", json.dumps(rep["attn_compare"])[:600], flush=True)

# ---------------------------------------------------------------- 3. margins
P = t1.packed
STEP = Token.STEP_TOKENS
progs = []
for b1 in list(range(0, 256, 17)) + [0x10, 0x20, 0x27, 0x7F, 0x80, 0xF0, 0xFF]:
    v = (b1 << 8) | 0x5A
    progs.append((f"imm_b1_{b1:02x}", [P("IMM", v), P("NOP"), P("NOP"), P("EXIT")]))
progs += [
    ("add_ff_1", [P("IMM", 0xFF), P("PSH"), P("IMM", 1), P("ADD"), P("NOP"), P("EXIT")]),
    ("add_1234_1", [P("IMM", 0x1234), P("PSH"), P("IMM", 1), P("ADD"), P("NOP"), P("EXIT")]),
    ("sub_0_1", [P("IMM", 0), P("PSH"), P("IMM", 1), P("SUB"), P("NOP"), P("EXIT")]),
    ("shl_ff_4", [P("IMM", 0xFF), P("PSH"), P("IMM", 4), P("SHL"), P("NOP"), P("EXIT")]),
    ("div_ffff_3", [P("IMM", 0xFFFF), P("PSH"), P("IMM", 3), P("DIV"), P("NOP"), P("EXIT")]),
    ("jmp_fwd", [P("IMM", 0x1234), P("JMP", 3), P("IMM", 99), P("NOP"), P("EXIT")]),
    ("bz_nt", [P("IMM", 0x2345), P("BZ", 3), P("NOP"), P("EXIT")]),
    ("psh_chain", [P("IMM", 0x1111), P("PSH"), P("PSH"), P("NOP"), P("EXIT")]),
]
relay = model.blocks[relay_blk].ffn
rows_out = []
for name, bc in progs:
    tape, vm, plen = t1._tape(bc)
    ids = torch.tensor([list(tape)], dtype=torch.long)
    with torch.no_grad():
        x = model.embed(ids)
        xin = {}
        for i, b in enumerate(model.blocks):
            if i in (20, relay_blk):
                xin[i] = x[0].clone()
            x = b(x, kv_cache=None, x_is_new_only=False)
        logits = model.head(x[0])
    n_steps = (len(tape) - plen) // STEP
    qrows = [plen + s * STEP + 6 for s in range(n_steps)]  # byte-1 predictor
    act = p2._head_rows_activity(attn, xin[20], head_idx, qrows)
    for s, row in enumerate(qrows):
        xr = xin[relay_blk][row]
        up = F.linear(xr, relay.W_up.data) + relay.b_up.data
        gate = F.linear(xr, relay.W_gate.data) + relay.b_gate.data
        hidden = F.silu(up) * gate
        prev_tok_row = row - STEP + 1  # prev step's AX byte-1 token row
        probs, _w = act[row]
        exp = tape[row + 1]
        prev_b1 = tape[prev_tok_row] if s > 0 else None
        carried = s > 0 and exp == prev_b1
        xs = xin[relay_blk][row]
        axc = xs[dp["AX_CARRY_LO"]:dp["AX_CARRY_LO"] + 16].sum() + \
            xs[dp["AX_CARRY_HI"]:dp["AX_CARRY_HI"] + 16].sum()
        rows_out.append({
            "prog": name, "step": s, "exp_b1": exp, "prev_b1": prev_b1,
            "carried_value": bool(carried),
            "emitted": int(logits[row].argmax()),
            "relay_up_over_S_max": round(float(up.max()) / S, 3),
            "relay_fired": bool(float(hidden.abs().max()) > 1.0),
            "relay_hidden_absmax": round(float(hidden.abs().max()), 2),
            "head9_p_prev_b1_row": round(float(probs[prev_tok_row]), 4)
            if s > 0 else None,
            "ob1_lo_argmax": int(xs[dp["OB1_LO_PREV_STEP"]:dp["OB1_LO_PREV_STEP"] + 16].argmax()),
            "ob1_hi_argmax": int(xs[dp["OB1_HI_PREV_STEP"]:dp["OB1_HI_PREV_STEP"] + 16].argmax()),
            "ob1_max": round(float(torch.cat([
                xs[dp["OB1_LO_PREV_STEP"]:dp["OB1_LO_PREV_STEP"] + 16],
                xs[dp["OB1_HI_PREV_STEP"]:dp["OB1_HI_PREV_STEP"] + 16]]).max()), 3),
            "AX_CARRY_HI_2": round(float(xs[dp["AX_CARRY_HI"] + 2]), 3),
            "sum_AX_CARRY": round(float(axc), 3),
            "ADDR_B1_HI_8": round(float(xs[dp["ADDR_B1_HI"] + 8]), 3),
            "AX_CARRY_OVERFLOW": round(float(xs[dp["AX_CARRY_OVERFLOW"]]), 3),
        })
rep["margins"] = rows_out
fired_carried = [r for r in rows_out if r["relay_fired"] and r["step"] > 0]
rep["margin_summary"] = {
    "n_rows": len(rows_out),
    "n_relay_fired": sum(r["relay_fired"] for r in rows_out),
    "fired_on_step0": sum(r["relay_fired"] for r in rows_out if r["step"] == 0),
    "fired_rows_value_correct": sum(
        1 for r in fired_carried if r["emitted"] == r["exp_b1"]),
    "fired_rows": len(fired_carried),
    "fired_rows_ob1_matches_prev_token": sum(
        1 for r in fired_carried
        if r["prev_b1"] is not None
        and r["ob1_lo_argmax"] == (r["prev_b1"] & 0xF)
        and r["ob1_hi_argmax"] == (r["prev_b1"] >> 4)),
    "min_head9_p_on_fired": min(
        [r["head9_p_prev_b1_row"] for r in fired_carried] or [None],
        key=lambda v: 9 if v is None else v),
    "max_AX_CARRY_HI_2_on_fired": max(
        [r["AX_CARRY_HI_2"] for r in fired_carried] or [0]),
    "max_sum_AX_CARRY_on_fired": max(
        [r["sum_AX_CARRY"] for r in fired_carried] or [0]),
    "kill_threshold": 3.0,
    "emitted_eq_expected_all_rows": sum(
        1 for r in rows_out if r["emitted"] == r["exp_b1"]),
}
print("[margins]", json.dumps(rep["margin_summary"]), flush=True)
with open(OUT, "w") as f:
    json.dump(rep, f, indent=1, default=str)
print("wrote", OUT)
