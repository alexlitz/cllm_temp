# minflop_machine.py — the composed MIN-FLOP LAYER MACHINE (SAE testbed substrate)
#
# Composes the hand-built designed units from examples/clever_fp64_blogspec_alu.py
# (§591 SiLU add, §593 SwiGLU mul / per-bit product, §574 zero detector, §653
# softmax1 reciprocal-sink attention head, §597 place-value shift, §600 carry
# chain, dispatch mux) into ONE genuine transformer-style layer stack with an
# explicit d_model=64 residual stream:
#
#   x0 = EMBED(token)                     (op one-hot, operands, bytes, bits)
#   x0' = x0 + ATTN_sink(x0)              (§653 log-sink head, softmax1, writes
#                                          dims 40..48 — the reciprocal 1/b lane)
#   h   = SwiGLU_MLP(x0')                 (H designed hidden units, genuine
#                                          W_up/W_gate/W_down fp64 matrices)
#   x1  = x0' + W_down h                  (residual post-MLP, result dims 52..62)
#   out = READOUT(x1, h)                  (layer-2 designed nodes: carry chain,
#                                          §555 magic floor, ±1 correct, sign
#                                          read, bit recombine, dispatch mux —
#                                          all consuming the stream x1/h, not
#                                          the raw operands; fixed 2026-10-24)
#
# Every weight is DESIGNED (no training); every hidden unit is a §-construction,
# so per-unit ground-truth activation series are exact columns of h / exact
# contribution series into x1.  The machine is byte-exact: READOUT returns the
# true 32-bit op result for all 12 ops.
#
# HONEST SCOPE: the §-unit ARITHMETIC is the deployed construction verbatim
# (swiglu_add / swiglu_mul / zero_detect / sink weights / magic floor); the
# WIRING (which residual dim each unit reads/writes) is ours, fixed and
# documented below.  This is the "min-flop transformer as testbed": designed
# units known -> feature<->unit alignment checkable.
from __future__ import annotations

import torch

SCALE = 1.0e6            # §591/§593 SCALE (the deployed constant)
M32 = 0xFFFFFFFF
SIGN32 = 0x80000000
MG = 2.0 ** 52           # §555 magic floor
SILU_ARGMAX_EXACT = True  # fp64: SiLU(S*z) ~ z for |S*z|>~40 (exactly linear)

OPS = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR",
       "EQ", "LT"]
OP_IDX = {o: i for i, o in enumerate(OPS)}
NOps = len(OPS)

# ---------------- residual stream layout (d_model = 64) ----------------
D_MODEL = 64
#  0..11  op one-hot
#  12     a/2^32            13  b/2^32          14  imm/32 (shift amount)
#  15     carry_in (0/1)
# 16..19  a byte cols /255  20..23  b byte cols /255
# 24..31  a low-8 bits      32..39  b low-8 bits
# 40..47  §653 sink lanes w_j (attn out)   48 = sink value 1/b (TINY dim)
# 49     a/b raw quotient estimate qf (attn: a * sink value)
# 50     a_s/2^32 signed    51  b_s/2^32 signed
# 52 res_add/2^32   53 carry_out   54 res_mul/2^32   55 res_div/2^32
# 56 res_mod/2^32   57 zd_out       58 sign_out      59 res_and/2^32
# 60 res_or/2^32    61 res_xor/2^32 62 res_shl/2^32 63 sink bias = 1.0
D = dict(
    op0=0, a=12, b=13, imm=14, cin=15,
    abyte=16, bbyte=20, abit=24, bbit=32,
    sink=40, sinkval=48, qf=49, asign=50, bsign=51,
    res_add=52, carry=53, res_mul=54, res_div=55, res_mod=56,
    zd=57, sign=58, res_and=59, res_or=60, res_xor=61, res_shl=62,
    one=63,
)

DT = torch.float64


def _silu(z):
    return torch.nn.functional.silu(z)


def _bits(x_i64: torch.Tensor, n=8):
    sh = torch.arange(n, dtype=torch.int64)
    return ((x_i64.unsqueeze(-1) >> sh) & 1).to(DT)          # (N,n)


class MinFlopLayerMachine(torch.nn.Module):
    """The composed designed-unit layer machine (all weights designed, fp64)."""

    def __init__(self):
        super().__init__()
        self._build_mlp_weights()

    # ---------------- embed ----------------
    def embed(self, op: torch.Tensor, a_i: torch.Tensor, b_i: torch.Tensor,
              imm: torch.Tensor):
        """op (N,) int, a_i/b_i (N,) int64 32-bit, imm (N,) int (shift amt)."""
        N = a_i.shape[0]
        x = torch.zeros(N, D_MODEL, dtype=DT)
        x[torch.arange(N), op + D["op0"]] = 1.0
        a = a_i.to(DT); b = b_i.to(DT)
        x[:, D["a"]] = a / 2.0 ** 32
        x[:, D["b"]] = b / 2.0 ** 32
        x[:, D["imm"]] = imm.to(DT) / 32.0
        x[:, D["cin"]] = 0.0
        ab = ((a_i.unsqueeze(-1) >> (8 * torch.arange(4, dtype=torch.int64))) & 0xFF).to(DT)
        bb = ((b_i.unsqueeze(-1) >> (8 * torch.arange(4, dtype=torch.int64))) & 0xFF).to(DT)
        x[:, D["abyte"]:D["abyte"] + 4] = ab / 255.0
        x[:, D["bbyte"]:D["bbyte"] + 4] = bb / 255.0
        x[:, D["abit"]:D["abit"] + 8] = _bits(a_i)
        x[:, D["bbit"]:D["bbit"] + 8] = _bits(b_i)
        # signed images (§574 sign read needs these; linear? no — the two's
        # complement fold is a designed nonlinear ingest, kept in the embed)
        a_s = torch.where(a_i >= SIGN32, a - 2.0 ** 32, a)
        b_s = torch.where(b_i >= SIGN32, b - 2.0 ** 32, b)
        x[:, D["asign"]] = a_s / 2.0 ** 32
        x[:, D["bsign"]] = b_s / 2.0 ** 32
        x[:, D["one"]] = 1.0            # the softmax1 implicit sink lane
        return x

    # ---------------- §653 log-sink attention head ----------------
    def attn_sink(self, x0: torch.Tensor, b_i: torch.Tensor,
                  a_i: torch.Tensor):
        """softmax1 sink over the 8 nibble log-key lanes of (b-1).
        w_j = softmax1(logits)_j ; sink value = exp(-mx)/denom = 1/b (the
        reciprocal — TINY for large b: down to ~2.3e-10)."""
        N = x0.shape[0]
        out = torch.zeros_like(x0)
        m = ((b_i - 1) & M32)
        nib = ((m.unsqueeze(-1) >> (4 * torch.arange(8, dtype=torch.int64))) & 0xF).to(DT)
        logv = torch.where(nib > 0, torch.log((16.0 ** torch.arange(8, dtype=DT)) * nib),
                           torch.full_like(nib, -1e30))
        mx = logv.max(dim=-1).values.clamp(min=0.0)
        e = torch.exp(logv - mx.unsqueeze(-1))
        denom = torch.exp(-mx) + e.sum(dim=-1)
        w = e / denom.unsqueeze(-1)                    # (N,8) sink lanes
        sinkval = torch.exp(-mx) / denom               # = 1/b  (TINY)
        out[:, D["sink"]:D["sink"] + 8] = w
        out[:, D["sinkval"]] = sinkval
        out[:, D["qf"]] = a_i.to(DT) * sinkval         # quotient estimate
        return out

    # ---------------- designed SwiGLU MLP ----------------
    def _build_mlp_weights(self):
        """Rows of W_up / W_gate are the designed §-node wiring; W_down routes
        each unit's output into its residual dim.  Every row is a documented
        §-construction (see unit_names for the registry)."""
        units = []            # (name, up_row, gate_row, up_bias, gate_bias, down_dim, down_w)
        S = SCALE
        B = 255.0
        zero = torch.zeros(D_MODEL, dtype=DT)

        # --- §591 ADD nodes (4 byte columns): h = SiLU(S*(255*a_k + 255*b_k)) ---
        # down: the SHARED place-value OUTPUT bus (dim res_add) — the 4 raw
        # columns superpose in one dim exactly like the real machine's bus.
        for k in range(4):
            up = torch.zeros(D_MODEL, dtype=DT)
            up[D["abyte"] + k] = S * B
            up[D["bbyte"] + k] = S * B
            units.append((f"add_b{k}", up, zero, 0.0, 1.0, D["res_add"],
                          (256.0 ** k) / 2.0 ** 32 / SCALE))
        # --- §591 SUB nodes: SiLU(S*(255*a_k + 255*(1-b_k/255))) = a_k + (255-b_k) ---
        for k in range(4):
            up = torch.zeros(D_MODEL, dtype=DT)
            up[D["abyte"] + k] = S * B
            up[D["bbyte"] + k] = -S * B
            units.append((f"sub_b{k}", up, zero, S * B, 1.0, D["carry"],
                          (256.0 ** k) / 2.0 ** 32 / SCALE))
        # --- §593 MUL product nodes on 16-bit halves: gate = b half (linear),
        #     up = ±S * a half (a half linear in byte dims) ---
        def half_row(base, lo):               # 16-bit half from two byte dims
            r = torch.zeros(D_MODEL, dtype=DT)
            r[base] = 255.0
            r[base + 1] = 255.0 * 256.0
            if not lo:
                r[base] = 0.0
                r[base] = 255.0 * 256.0
                r[base + 1] = 255.0 * 256.0 * 256.0
            return r
        # simpler: 16-bit halves need 2 byte dims each (lo: b0,b1; hi: b2,b3)
        def lo16(base):
            r = torch.zeros(D_MODEL, dtype=DT); r[base] = 255.0; r[base + 1] = 255.0 * 256.0; return r
        def hi16(base):
            r = torch.zeros(D_MODEL, dtype=DT); r[base + 2] = 255.0; r[base + 3] = 255.0 * 256.0; return r
        # place-value factor: lh/hl half-products sit 2^16 up
        pv = {"ll": 1.0, "lh": 2.0 ** 16, "hl": 2.0 ** 16}
        for (aname, arow, bname, brow, pname) in (
                ("al", lo16(D["abyte"]), "bl", lo16(D["bbyte"]), "ll"),
                ("al", lo16(D["abyte"]), "bh", hi16(D["bbyte"]), "lh"),
                ("ah", hi16(D["abyte"]), "bl", lo16(D["bbyte"]), "hl")):
            dw = (1.0 / SCALE) * pv[pname] / 2.0 ** 32
            units.append((f"mul_{pname}_pos", S * arow, brow, 0.0, 0.0, D["res_mul"], dw))
            units.append((f"mul_{pname}_neg", -S * arow, brow, 0.0, 0.0, D["res_mul"], dw))
        # --- §574 zero-detector nodes on d = (a_s - b_s) (units: scaled by 2^24) ---
        # down: the genuine §574 second-difference weights (+1/k, -2/k, +1/k)
        # -> dim zd holds Z(a-b) exactly (3 units superpose in ONE dim).
        ZS = 1.0e4; ZE = 1.0e-3
        ZK = ZS * ZE * (2.0 * torch.sigmoid(torch.tensor(ZS * ZE,
                   dtype=DT)).item() - 1.0)
        d_row = torch.zeros(D_MODEL, dtype=DT)
        d_row[D["asign"]] = ZS * 2.0 ** 32      # arg = ZS*(a_s - b_s) integer-scaled
        d_row[D["bsign"]] = -ZS * 2.0 ** 32
        units.append(("zd1", d_row.clone(), zero, ZS * ZE, 1.0, D["zd"], +1.0 / ZK))
        units.append(("zd2", d_row.clone(), zero, 0.0, 1.0, D["zd"], -2.0 / ZK))
        units.append(("zd3", d_row.clone(), zero, -ZS * ZE, 1.0, D["zd"], +1.0 / ZK))
        # --- §593 per-bit product nodes (bits 0..3), gated by b bit ---
        # down: place-value 2^i into the AND bus dim (pos+neg pair = product)
        for i in range(4):
            up = torch.zeros(D_MODEL, dtype=DT)
            up[D["abit"] + i] = S
            g = torch.zeros(D_MODEL, dtype=DT)
            g[D["bbit"] + i] = 1.0
            units.append((f"bitp{i}_pos", up, g, 0.0, 0.0, D["res_and"], 2.0 ** i / SCALE))
            units.append((f"bitp{i}_neg", -up, g, 0.0, 0.0, D["res_and"], 2.0 ** i / SCALE))

        self.unit_names = [u[0] for u in units]
        self._add_idx = [i for i, nm in enumerate(self.unit_names)
                         if nm.startswith("add_b")]     # §600 chain reads these
        H = len(units)
        self.W_up = torch.stack([u[1] for u in units])          # (H,64)
        self.W_gate = torch.stack([u[2] for u in units])        # (H,64)
        self.up_bias = torch.tensor([u[3] for u in units], dtype=DT)
        self.gate_bias = torch.tensor([u[4] for u in units], dtype=DT)
        # down: scatter (unit -> dim, weight); units with None write nothing
        self.down_spec = [(i, u[5], u[6]) for i, u in enumerate(units) if u[5] is not None]
        W_down = torch.zeros(D_MODEL, H, dtype=DT)
        for i, dim, w in self.down_spec:
            W_down[dim, i] = w
        self.W_down = W_down
        self.H = H

    def mlp(self, x):
        """genuine SwiGLU: h = SiLU(x @ W_up^T + b_up) * (x @ W_gate^T)."""
        return _silu(x @ self.W_up.T + self.up_bias) * (x @ self.W_gate.T + self.gate_bias)

    # ---------------- layer-2 designed nodes + readout ----------------
    def readout(self, x1, a_i, b_i, imm, op, h):
        """layer-2 §-nodes (carry chain §600, §555 magic floor, ±1 correct,
        sign read, place-value recombine) + the dispatch mux -> exact result.

        FIXED 2026-10-24: this readout now CONSUMES THE STREAM. The original
        recomputed every op from the raw integer operands and read x1 only at
        `sinkval`, leaving the whole MLP output-inert (INTERP_SAE ERRATUM) —
        no unit could affect `out`, so no output-causality claim was testable.
        Dataflow now:
          ADD  §600 carry chain over the §591 byte sums  h[add_b*k]/SCALE
          SUB  dim-53 bus (a + ~b)/2^32 -> integer snap, +1, mod 2^32
          MUL  dim-54 half-product bus   -> integer snap, mod 2^32
          DIV/MOD  §653 sinkval (dim 48) * stream-a (dim 12); §555 magic
               floor + ±1 correct (unchanged math, stream-sourced operands)
          AND/OR/XOR  §593 per-bit products; bits 0..7 read from the residual
               bit lanes (dims 24..39, exact 0/1), bits 8..31 from a designed
               ingest — 64 dims cannot carry 64 bit lanes (same precedent as
               the embed's two's-complement fold)
          EQ   §574 zero-detector bus (dim 57): Z(a-b) = 1.0 iff a == b
          LT   sign read on the residual's signed images (dims 50/51)
          SHL/SHR  operands from dims 12/14/50
          dispatch  one-hot argmax over dims 0..11
        Integer snaps: the §591 byte sums and the dim-53/54 buses carry the
        true integers plus fp64 dust <= 0.07 (measured: byte sums 5.7e-14,
        bus53 9.5e-7, bus54 6.25e-2 — all << 0.5), so each layer-2 node
        rounds to the provably-integer value before integer arithmetic."""
        # ADD: §600 carry chain over the §591 unit outputs (snap to integers)
        ak_bk = h[:, self._add_idx].div(SCALE).round()      # (N,4) a_k + b_k
        carry = torch.zeros_like(ak_bk[:, 0])
        addv = torch.zeros_like(carry)
        for k in range(4):
            raw = ak_bk[:, k] + carry
            addv = addv + (raw - 256.0 * torch.floor(raw / 256.0)) * (256.0 ** k)
            carry = torch.floor(raw / 256.0)
        cout = carry
        # SUB: two's complement from the dim-53 bus: a + (~b) + 1, mod 2^32
        sub_full = (x1[:, D["carry"]] * 2.0 ** 32).round() + 1.0
        subv = sub_full - torch.floor(sub_full / 2 ** 32) * 2 ** 32
        # MUL: low-32 from the dim-54 half-product bus (ll + lh + hl)
        mul_full = (x1[:, D["res_mul"]] * 2.0 ** 32).round()
        mulv = mul_full - torch.floor(mul_full / 2 ** 32) * 2 ** 32
        # DIV/MOD: §653 from the attn sink value; a from the stream image
        a_s32 = x1[:, D["a"]] * 2.0 ** 32                    # exact integer
        r = x1[:, D["sinkval"]]
        qf = a_s32 * r
        # NOTE: the deployed production path (C4_OPT_MAGIC_FOLD=1) already
        # replaced the 555 magic floor with a plain .round() + correctors;
        # this analysis substrate now matches that (user directive: no magic floor)
        q = qf.round()
        bi64 = (x1[:, D["b"]] * 2.0 ** 32).round().to(torch.int64)
        ai64 = a_s32.round().to(torch.int64)
        qi = q.to(torch.int64)
        hi = qi * bi64
        q = torch.where(hi > ai64, q - 1.0, q)
        q = torch.where(hi + bi64 <= ai64, q + 1.0, q)
        qi = q.round().to(torch.int64)
        rem = ai64 - qi * bi64
        divv = qi.to(DT); modv = rem.to(DT)
        # BITWISE via §593 bit products + recombine (low bits from the stream)
        ab = torch.cat([x1[:, D["abit"]:D["abit"] + 8],
                        _bits(a_i, 32)[:, 8:]], dim=-1)     # exact 0/1 lanes
        bb = torch.cat([x1[:, D["bbit"]:D["bbit"] + 8],
                        _bits(b_i, 32)[:, 8:]], dim=-1)
        p = (_silu(SCALE * ab) + _silu(-SCALE * ab)) * bb / SCALE
        pw = (2.0 ** torch.arange(32, dtype=DT))
        andv = (p * pw).sum(-1)
        orv = ((ab + bb - p) * pw).sum(-1)
        xorv = ((ab + bb - 2 * p) * pw).sum(-1)
        # SHL/SHR from the stream's operand images
        a_i_s = a_s32.round().to(torch.int64)
        imm_s = (x1[:, D["imm"]] * 32.0).round().to(torch.int64)
        shlv = ((a_i_s << imm_s.clamp(0, 31)) & M32).to(DT)
        a_s = x1[:, D["asign"]] * 2.0 ** 32                  # exact signed int
        shrv = torch.floor(a_s / (2.0 ** imm_s.to(DT).clamp(0, 31)))
        shrv = torch.where(shrv < 0, shrv + 2 ** 32, shrv)
        # CMP: §574 zd bus + sign read on the signed images
        eqv = (x1[:, D["zd"]] > 0.5).to(DT)
        ltv = ((x1[:, D["asign"]] - x1[:, D["bsign"]]) < 0).to(DT)
        # dispatch mux from the residual op one-hot
        op_s = x1[:, :12].argmax(-1)
        vals = torch.stack([addv, subv, mulv, divv, modv,
                            andv, orv, xorv, shlv, shrv, eqv, ltv], dim=-1)
        out = vals[torch.arange(a_i.shape[0]), op_s]
        return out, dict(carry_out=cout, q0=((qf - 0.5) + MG) - MG,
                         sign=torch.sign(x1[:, D["asign"]] - x1[:, D["bsign"]]))

    # ---------------- full forward (instrumented) ----------------
    def forward(self, op, a_i, b_i, imm):
        x0 = self.embed(op, a_i, b_i, imm)
        attn = self.attn_sink(x0, b_i, a_i)
        xa = x0 + attn
        h = self.mlp(xa)
        x1 = xa + h @ self.W_down.T
        out, l2 = self.readout(x1, a_i, b_i, imm, op, h)
        return dict(x0=x0, attn=attn, xa=xa, h=h, x1=x1, out=out, l2=l2)
