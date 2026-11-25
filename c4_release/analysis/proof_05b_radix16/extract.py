"""Extract the DIV/MOD units and structural facts from the REAL built 0.5B model.

Builds c4_min.autonomous_qwen05b_divmod_endpark (the canonical builder) on CPU,
records the FFN unit index range that _wire_divmod added per layer, and dumps
those units (fp32 weights, exact) plus channel layout and writer census.
Output: analysis/proof_05b_radix16/units.json
"""
import json, os, sys, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from c4_min import autonomous_qwen05b_divmod_endpark as EP
from c4_min import divide_radix16_feasibility as R
from c4_min import divide_radix16_divmod as D

DM = EP._DIVMOD
rec = {}
orig_wire = DM._wire_divmod
def wrapped(vm, **kw):
    rec["before"] = {i: vm.ffn_units.get(i, 0) for i in range(24)}
    orig_wire(vm, **kw)
    rec["after"] = dict(vm.ffn_units)
DM._wire_divmod = wrapped
_DIV = os.environ.get("RADIX16_DIVIDE")          # v4: RADIX16_DIVIDE=v4 RADIX16_UNITS=.../units_v4.json
vm = EP.build(device=None, **({"divide": _DIV} if _DIV else {}))
model, B = vm.model, vm.B
layers = model.model.layers

def nz(row):
    idx = torch.nonzero(row).flatten().tolist()
    return {int(i): float(row[i]) for i in idx}

out = {"layout": vm.div_layout, "flags": vm.div_flags,
       "one": B.ONE[0], "comp": B.COMP[0], "anchors": list(vm.norm_anchor_channels),
       "anchor_values": list(vm.norm_anchor_values), "norm_gain": vm.norm_anchor_gain,
       "od": B.OPB[0] + DM.isa.DIV, "om": B.OPB[0] + DM.isa.MOD,
       "mid_ax": B.MID[0] + DM.MID_NAMES.index("AX"),
       "AZB": B.AZB[0], "CMP_STK": B.CMP_STK[0], "ARITH_BITS": B.ARITH_BITS[0],
       "ARITH_ROWS": B.ARITH_ROWS[0], "ARITH_BYTE": B.ARITH_BYTE[0], "VBIT": B.VBIT[0],
       "MSEL": B.MSEL[0], "IMMB": B.IMMB[0], "IMM_ENT": B.IMM_ENT[0], "IMM2": B.IMM2[0],
       "D": B.D, "range": {}, "units": {}, "final_units": dict(vm.ffn_units)}
for L in range(24):
    s, e = rec["before"][L], rec["after"].get(L, rec["before"][L])
    out["range"][L] = [s, e]
    mlp = layers[L].mlp
    out["units"][L] = [[nz(mlp.gate_proj.weight[u]), nz(mlp.up_proj.weight[u]),
                        nz(mlp.down_proj.weight[:, u])] for u in range(s, e)]

# ---- structural census: who else writes the exact-critical channels ----------
lay = vm.div_layout
crit = sorted(set(range(lay["BL"], lay["BL"] + 12)) | set(range(lay["BORROW"], lay["BORROW"] + 32))
              | set(range(lay["NEXT_HIGH"], lay["NEXT_HIGH"] + 31)))
flagch = sorted(vm.div_flags.values())
census = {"crit": crit, "ffn_other_writers": {}, "attn_writers": {}, "anchor_writers": {},
          "flag_other_writers": {}, "qbit_other_writers": {}, "ffn_other_gate_on_op": {}}
qb = list(range(B.ARITH_BITS[0], B.ARITH_BITS[0] + 32))
for L in range(24):
    mlp = layers[L].mlp; s, e = out["range"][L]
    dw = mlp.down_proj.weight
    mask = torch.ones(dw.shape[1], dtype=torch.bool); mask[s:e] = False
    def writers(chs):
        w = (dw[chs][:, mask] != 0).any(0)
        return torch.nonzero(mask)[w].flatten().tolist()
    census["ffn_other_writers"][L] = writers(crit)
    census["flag_other_writers"][L] = writers(flagch)
    census["qbit_other_writers"][L] = len(writers(qb))
    ow = layers[L].self_attn.o_proj.weight
    census["attn_writers"][L] = {int(c): int((ow[c] != 0).sum()) for c in crit + flagch + qb if (ow[c] != 0).any()}
    aw = [int(c) for c in vm.norm_anchor_channels if (ow[c] != 0).any() or (dw[c] != 0).any()]
    census["anchor_writers"][L] = aw
    # for each non-div unit writing a critical channel: its gate weights on od/om
    info = {}
    for u in census["ffn_other_writers"][L]:
        g = mlp.gate_proj.weight[u]
        info[u] = {"gate": nz(g), "up": nz(mlp.up_proj.weight[u]),
                   "down_crit": {int(c): float(dw[c, u]) for c in crit if dw[c, u] != 0}}
    census["ffn_other_gate_on_op"][L] = info
out["census"] = census
# norm weights
out["norm_weights_all_gain"] = all(bool((l.input_layernorm.weight == vm.norm_anchor_gain).all()) and
                                    bool((l.post_attention_layernorm.weight == vm.norm_anchor_gain).all()) for l in layers)
E = model.model.embed_tokens.weight
out["embed_anchor_exact"] = [bool((E[:, c] == v).all()) for c, v in zip(vm.norm_anchor_channels, vm.norm_anchor_values)]
# arith heads L23
att = layers[23].self_attn
out["l23_v33"] = nz(att.v_proj.weight[33]); 
out["l23_o_nextlow"] = nz(att.o_proj.weight[lay["NEXT_LOW"]])
out["feasibility_layout"] = {k: getattr(R.L, k) for k in ("BL","BH","UL","UH","A","BORROW","NEXT_LOW","NEXT_HIGH","VALID","QBIT")}
out["RB"] = D.RB; out["SCALE"] = R.SCALE; out["FLAG_SCALE"] = R.FLAG_SCALE
blob = json.dumps(out, sort_keys=True)
out_path = os.environ.get("RADIX16_UNITS", os.path.join(HERE, "units.json"))
if _DIV:
    out["divide"] = vm.divide
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "hf_release", "llmvm-qwen2.5-0.5b"))
    from llmvm_qwen05b import sparse_io
    out["state_dict_sha256"] = sparse_io.state_dict_sha256(model)
    blob = json.dumps(out, sort_keys=True)
if "--verify" in sys.argv:
    have = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
    got = hashlib.sha256(blob.encode()).hexdigest()
    print("committed", have, "rebuilt", got)
    if have == got:
        print(f"PROOF_RESULT: PROVEN units.json (sha {got[:16]}) is byte-identical to a fresh extraction from the canonical builder autonomous_qwen05b_divmod_endpark.build()")
        sys.exit(0)
    print(f"PROOF_RESULT: REFUTED units.json differs from the rebuilt extraction (committed {have[:16]}, rebuilt {got[:16]})")
    sys.exit(1)
open(out_path, "w").write(blob)
print("div units per layer:", {L: r[1] - r[0] for L, r in out["range"].items() if r[1] > r[0]})
print("sha256", hashlib.sha256(blob.encode()).hexdigest())
print("nonzero params", sum(int((p != 0).sum()) for p in model.parameters()))
for k in ("ffn_other_writers", "attn_writers", "anchor_writers", "flag_other_writers", "qbit_other_writers"):
    print(k, {L: (v if not isinstance(v, list) or len(v) < 12 else f"{len(v)} units") for L, v in census[k].items() if v})
print("layout", out["layout"], out["flags"])
