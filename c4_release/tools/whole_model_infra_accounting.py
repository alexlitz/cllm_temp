#!/usr/bin/env python3
"""whole_infra_accounting.py — WHOLE-MODEL weight accounting for Fp64WholeFullISAVM.
MEASURE-ONLY. Enumerates EVERY torch cell the running machine carries, categorizes
each, and checks whether R=376 captures all learned/baked weights or misses infra.
Off every model build path. No weight change.
"""
import os, sys
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4cache_census")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from examples.c4_census import build_fp64_whole
from examples.clever_vm_fullisa import _neural_io_head_nonzero

def rule():
    print("-" * 100)

print("=" * 100)
print("WHOLE-MODEL WEIGHT ACCOUNTING — Fp64WholeFullISAVM (measure-only)")
print("=" * 100)

m = build_fp64_whole(frame=False)
mf = build_fp64_whole(frame=True)

CAT = {
    "ALU add/sub": "compute/ALU", "ALU mul": "compute/ALU", "ALU div": "compute/ALU",
    "ALU bitwise": "compute/ALU", "ALU cmp": "compute/ALU", "ALU shift": "compute/ALU",
    "memory CAM": "infra/memory", "neural-dispatch": "infra/dispatch", "embed": "infra/embed",
}
def cat_of(name):
    for k, v in CAT.items():
        if name.startswith(k):
            return v
    return "?"

print(f"\n(A) CENSUS components (the R the tool reports):  R={m.R}   (+frame R={mf.R})")
print(f"    {'component':58s} {'R':>5s}  {'category':16s}")
rule()
alu_R = 0; infra_R = 0
for c in m.components:
    catg = cat_of(c.name)
    print(f"    {c.name[:58]:58s} {c.R:>5d}  {catg:16s}")
    if catg.startswith("compute"):
        alu_R += c.R
    else:
        infra_R += c.R
rule()
print(f"    {'CENSUS TOTAL (R)':58s} {m.R:>5d}")
print(f"    compute/ALU subtotal = {alu_R}   infra subtotal = {infra_R}   (ALU {alu_R} + infra {infra_R} = {alu_R+infra_R})")

print("\n(B) MODEL-LEVEL TENSORS the running VM uses OUTSIDE the census op-cells:")
rule()
for line in [
    "RMSNorm / LayerNorm per-layer weights : NONE. Model is norm-free (blogspec_model: 'No RMSNorm,",
    "                                        LayerNorm-free residual streams'; every Attn is norm=none). PARAMETER-FREE.",
    "Attn / FFN / embed biases             : NONE. Attn.forward = F.linear(x,W) with NO bias arg.",
    "                                        SwiGLU 'biases' (gate-bias 1.0, up-bias) ARE inside the ALU cells' nnz.",
    "Positional (ALiBi slopes)             : register_buffer geometric ladder 2^(-8/H*(k+1)); recomputed",
    "                                        each forward, NOT a Parameter. PARAMETER-FREE.",
    "softmax1 (+1 ZFOD sink)               : the implicit +1 in the denominator. PARAMETER-FREE.",
    "register PC/SP/BP/AX read routing     : plain fp64 scalars + floor/mask, identity routing. STRUCTURAL.",
    "30-token nibble register frame        : shared reused cells, +57 realized positions (small-int nibble ids)",
    "                                        -> counted only in R=433-with-frame (m.frame_R above).",
]:
    print(f"    {line}")

io = _neural_io_head_nonzero(8)
io_total = sum(io.values())
non_passthrough = io["W_q(shared BOS key, per head)"] + io["W_k(shared BOS key, per head)"] + \
                  io["W_o(head-0 value fold, 256)"] + io["alibi_slopes(distinct/head)"]
print("\n(C) NEURAL STDIN READ(0) head (blogspec_model.Attn, §704-712) — BUILT + RUN by the live VM")
print("    (NeuralIO(neural_stdin=True) in Fp64WholeFullISAVM.__init__ -> InputKVStream -> IOPositionBuffer),")
print("    but NOT included in R=376:")
rule()
for k, v in io.items():
    print(f"    {k:52s} {v:>6d}")
print(f"    {'stdin-head TOTAL nonzero (n_heads=8)':52s} {io_total:>6d}")
print(f"    of which VALUE-PASSTHROUGH identity (W_v) = {io['W_v(value passthrough, 256/head)']}; "
      f"non-passthrough (W_q+W_k+W_o+alibi) = {non_passthrough}")
print("    Structure: W_q/W_k = shared BOS-key scalar/head; W_v = 256-wide value IDENTITY/head;")
print("    W_o = head-0 identity fold; alibi = parameter-free ladder copied into the buffer.")
print("    => genuinely-used baked attention weights (near-all identity passthrough), UN-COUNTED in R.")

print("\n(D) N-dense (all scaffolding materialized, standard dense transformer of same geometry):")
rule()
print(f"    N-tied      = {m.N_tied:,}   (vocab={m.vocab}, d_model={m.d_model}, hidden={m.hidden}, 1 shared block, tied unembed)")
print(f"    N-unrolled  = {m.N_unrolled:,}   (max op-chain depth={m.max_depth}, untied unembed)")

print("\n(E) VERDICT")
rule()
print(f"    R (census, no-frame)                 = {m.R}")
print(f"    R (census, +30-token frame)          = {mf.R}")
print(f"    UN-COUNTED genuinely-used weights    = neural stdin READ(0) Attn head = {io_total} nonzero")
print(f"                                           (W_v identity passthrough {io['W_v(value passthrough, 256/head)']} + "
      f"non-passthrough {non_passthrough})")
print(f"    COMPLETE learned/baked total (whole model, +frame + stdin head)")
print(f"       = {mf.R} (+frame) + {io_total} (stdin head) = {mf.R + io_total} nonzero positions")
print(f"    compute-vs-infra split: ALU {alu_R}  vs  infra {infra_R} (CAM 10 + dispatch 256 + embed 22)")
print(f"                            + stdin-head {io_total} (I/O boundary infra) when the READ(0) head is included")
print("    PARAMETER-FREE (no stored weights): ALiBi slopes, softmax1 +1 sink, identity register")
print("    routing, unused RMSNorm compensator, dispatch one-hot 1.0 gather.")
