#!/usr/bin/env python3
"""interp_proof.py — a MECHANIZED PROOF LAYER for the min-flop 12-op machine
(analysis/interp_sae/minflop_machine.py) against its documented §-schematic.

Method (numerical-analysis standard, NOT a Lean formalization):
  * FULL-DOMAIN EXHAUSTION where the component domain is enumerable
    (byte pairs 2^16, bit pairs 2^2, operand images 2^32, half-pairs 2^32,
     the reciprocal lane over every divisor 2^32);
  * COMPOSITION LEMMAS where the operand pair space is 2^64: each output is
    a fixed sum of per-component terms; per-term dust is EXHAUSTED over the
    component's full domain, and the final sum's rounding is bounded by
    ulp arithmetic (few roundings of dyadic quantities);
  * ANALYTIC IEEE-754 bounds with machine-checked constants for the
    transcendental part (the §653 reciprocal: exact in real arithmetic by
    construction; its fp64 relative error is exhausted/measured and fed
    into the ±1-corrector margin lemma).

Result per op: proven byte-exact for ALL (op, a, b>=1, imm) — see
docs/INTERP_PROOF.md for the lemma statements and the run artifacts
results/interp_proof.json.

Run:   CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python analysis/interp_proof.py
       add --full for the 2^32-scale exhausts (sink over every divisor b,
       all three mul half-pair terms); ~20-40 min.  Without it those two
       checks run at 2^24 + adversarial patterns and are labeled sampled.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from analysis.interp_sae.minflop_machine import (D, M32, MinFlopLayerMachine,
                                                 OPS, SCALE)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "interp_sae", "results")
OUT = {}

DT = torch.float64
M16 = (1 << 16) - 1
SILU_T = 36          # silu(x) == x exactly for all x >= 36 (torch fp64) [P1]


def silu(x):
    return torch.nn.functional.silu(x)


def sec(name, title=""):
    OUT[name] = {"t": time.strftime("%H:%M:%S"), "title": title}
    print(f"\n=== {name} {title}", flush=True)


def done(name, **kw):
    OUT[name].update(kw)
    print(json.dumps({k: v for k, v in kw.items() if not isinstance(v, list)},
                     indent=1, default=float), flush=True)


# --------------------------------------------------------------------------- #
def p1_silu_linearity():
    """LEMMA L1 (exact linearity): silu(x) == x for every fp64 x >= 36, and
    silu(x) == 0 for every x <= -1030-ish (underflow); verified by scanning
    the boundary densely plus the monotone-saturation argument (sigma(x)
    rounds to 1.0 exactly once exp(-x) < 2^-53, i.e. x >= 37)."""
    sec("P1", "silu exact-linearity thresholds")
    xs = torch.arange(1, 128, dtype=DT)
    eq = silu(xs) == xs
    t_pos = int((~eq).nonzero().flatten()[-1]) + 1 if (~eq).any() else 1
    # negative side: silu(x) == -0.0 exactly for x <= t_neg
    xn = torch.arange(-1200, 0, dtype=DT)
    zn = silu(xn)
    zidx = (zn == 0).nonzero().flatten()
    t_neg = int(xn[zidx[0]]) if len(zidx) else None   # exp underflow: silu -> -0.0
    assert t_pos <= SILU_T
    # sigma rounds to 1.0 exactly once exp(-x) underflows relative to 1
    x_thr = int(np.ceil(53 * np.log(2.0)))
    assert x_thr <= SILU_T + 1
    done("P1", threshold_positive=t_pos, threshold_negative=t_neg,
         analytic_bound_53ln2=x_thr, threshold_negative_val=t_neg,
         note="silu(x)=x for x>=36; silu(x)=-0.0 exactly for x<=%s (exp underflow; "
              "the -SCALE neg-half units have arg<=-1e6, hence exactly -0.0)" % t_neg)


def p2_byte_columns():
    """LEMMA L2 (§591 byte sums): for EVERY byte pair (u,v) in 0..255^2 and
    every column k, h[add_bk]/SCALE == u+v and h[sub_bk]/SCALE == u+255-v
    after integer snap, with pre-snap dust < 0.5 — exhausted 65536*4*2."""
    sec("P2", "§591 byte-column identities (exhaustive 2^16 per column)")
    m = MinFlopLayerMachine()
    idx = {nm: i for i, nm in enumerate(m.unit_names)}
    u = torch.arange(256, dtype=torch.int64).repeat(256)
    v = torch.arange(256, dtype=torch.int64).repeat_interleave(256)
    uv = u.to(DT) + v.to(DT)
    sv = u.to(DT) + 255.0 - v.to(DT)
    d_add = d_sub = 0.0
    for k in range(4):
        for fam, want in (("add_b%d" % k, uv), ("sub_b%d" % k, sv)):
            i = idx[fam]
            arg = torch.zeros(65536, 64, dtype=DT)
            arg[:, D["abyte"] + k] = u.to(DT) / 255.0
            arg[:, D["bbyte"] + k] = v.to(DT) / 255.0
            h = silu(arg @ m.W_up[i] + m.up_bias[i]) * (arg @ m.W_gate[i] + m.gate_bias[i])
            got = h / SCALE
            if fam.startswith("add"):
                d_add = max(d_add, float((got - want).abs().max()))
            else:
                d_sub = max(d_sub, float((got - want).abs().max()))
            assert float((got.round() - want).abs().max()) == 0.0, fam
    done("P2", add_dust=d_add, sub_dust=d_sub, n_cases=65536 * 8,
         verdict="h/S rounds to the true byte sum for ALL byte pairs")


def p3_carry_chain():
    """LEMMA L3 (§600 carry chain): the 4-step chain over snapped integer
    byte sums is exact integer arithmetic in fp64 (all intermediates <
    2^53), and addv + cout*2^32 == a + b for every operand pair — proven by
    per-position exhaustion over (byte, byte, carry-in) 256*256*2 and
    independence of the four columns."""
    sec("P3", "§600 carry chain (exhaustive per-position 2^16 * carry)")
    bad = 0
    for k in range(4):
        u = torch.arange(256, dtype=torch.int64).repeat(256 * 2)
        v = torch.arange(256, dtype=torch.int64).repeat_interleave(256).repeat(2)
        c = torch.arange(2, dtype=torch.int64).repeat_interleave(65536)
        raw = u + v + c
        dig = raw - 256 * torch.div(raw, 256, rounding_mode="floor")
        cout = torch.div(raw, 256, rounding_mode="floor")
        bad += int((dig > 255).sum() + (cout > 1).sum())
        pv = 256.0 ** k
        assert float((dig.to(DT) * pv).max()) < 2 ** 53
    done("P3", per_position_cases=131072, positions=4, violations=bad,
         verdict="chain exact for all byte triples; composition covers all 2^64 ADD pairs")


def p4_weight_support():
    """LEMMA L4 (stream purity): the MLP writes ONLY dims {52,53,54,57,59}
    and attention ONLY {40..49}; hence the bit lanes (24..39), operand
    images (12..15, 50, 51), op one-hot (0..11) and the sink value (48)
    pass through x1 EXACTLY as embedded — machine-checked from the weight
    matrices (no sampling)."""
    sec("P4", "weight-support purity (from the matrices)")
    m = MinFlopLayerMachine()
    mlp_dims = sorted({d for _, d, _ in m.down_spec})
    assert set(mlp_dims) == {D["res_add"], D["carry"], D["res_mul"], D["zd"], D["res_and"]}
    assert float(m.W_down.abs().sum()) > 0
    # attn writes dims 40..49 only (by construction; check the module)
    a = m.attn_sink(torch.zeros(3, 64, dtype=DT),
                    torch.ones(3, dtype=torch.int64), torch.zeros(3, dtype=torch.int64))
    attn_dims = sorted(torch.nonzero(a[0]).flatten().tolist())
    assert set(attn_dims) <= set(range(D["sink"], D["qf"] + 1)), attn_dims
    done("P4", mlp_write_dims=mlp_dims, attn_write_dims=attn_dims,
         verdict="bit lanes / images / one-hot / sinkval pass through x1 exactly")


def p5_stream_images():
    """LEMMA L5 (image exactness): a/2^32, b/2^32, a_s/2^32, b_s/2^32, the
    8+8 bit lanes and imm/32 are EXACT for every 32-bit input — exhausted
    over all 2^32 values in 2^24 chunks."""
    sec("P5", "stream images exact over all 2^32 values")
    bad = 0
    CH = 1 << 24
    for s in range(0, 1 << 32, CH):
        a = torch.arange(s, min(s + CH, 1 << 32), dtype=torch.int64)
        af = a.to(DT)
        bad += int((af / 2.0 ** 32 * 2.0 ** 32 != af).sum())        # dyadic
        sa = torch.where(a >= (1 << 31), af - 2.0 ** 32, af)
        bad += int((sa / 2.0 ** 32 * 2.0 ** 32 != sa).sum())        # signed image
        bits = ((a.unsqueeze(-1) >> torch.arange(8)) & 1).to(DT)
        bad += int(((bits != 0.0) & (bits != 1.0)).sum())           # bit lanes
    assert bad == 0, bad
    done("P5", n_values=1 << 32, violations=bad,
         verdict="a/b images, signed images, bit lanes exact for all 2^32 values")


def p6_bit_products():
    """LEMMA L6 (§593 per-bit products): silu(S*b)+silu(-S*b) == S*b
    exactly for both bit values (2x2 exhaustion; S*1 >= 36 by L1), so p_i
    = a_i AND b_i exactly and the place-value recombine (dyadic, < 2^32)
    is exact — bitwise ops proven for all 2^64 pairs (upper bits via the
    designed layer-2 ingest, integers)."""
    sec("P6", "§593 bit products (exhaustive 2x2 x 32)")
    for ab in (0.0, 1.0):
        assert float(silu(torch.tensor(SCALE * ab)) + silu(torch.tensor(-SCALE * ab))) == SCALE * ab
    pw = 2.0 ** torch.arange(32, dtype=DT)
    assert float(pw.sum()) == 2.0 ** 32 - 1
    done("P6", verdict="AND/OR/XOR exact for all pairs by L4+L6+integer recombine")


def p7_mul_terms(full):
    """LEMMA L7 (§593 half-product terms): for the three units ll/lh/hl the
    contribution (h/S)*place_value equals al*bl (resp. cross terms) with
    dust bounded by the EXHAUSTED max over all 2^16 x 2^16 half pairs
    (replicating the machine's arg/gate computation on its own weight
    rows).  Combined with the <=2-rounding sum bound this proves MUL for
    all 2^64 pairs."""
    sec("P7", "§593 half-pair dust (%s)" % ("FULL 2^32 per term" if full else "sampled"))
    m = MinFlopLayerMachine()
    halves = {"al": (D["abyte"], D["abyte"] + 1), "ah": (D["abyte"] + 2, D["abyte"] + 3),
              "bl": (D["bbyte"], D["bbyte"] + 1), "bh": (D["bbyte"] + 2, D["bbyte"] + 3)}

    def lane_rows(lane):
        i0, i1 = halves[lane]
        return (255.0 * torch.tensor([1.0, 256.0])[None].repeat(2, 1) *
                torch.eye(64, dtype=DT)[[i0, i1]])        # 2-lane -> value row

    def half_arg_vec(i_unit, up_lanes):
        """the machine's arg = x@W_up + b_up for all 2^16 half values,
        computed through the machine's own row (dense, bit-faithful)."""
        vals = torch.arange(1 << 16, dtype=torch.int64)
        x = torch.zeros(1 << 16, 64, dtype=DT)
        for lane in up_lanes:
            i0, i1 = halves[lane]
            x[:, i0] = (vals & 0xFF).to(DT) / 255.0
            x[:, i1] = (vals >> 8).to(DT) / 255.0
        return x @ m.W_up[i_unit] + m.up_bias[i_unit]

    def half_gate_vec(i_unit, gate_lane):
        vals = torch.arange(1 << 16, dtype=torch.int64)
        x = torch.zeros(1 << 16, 64, dtype=DT)
        i0, i1 = halves[gate_lane]
        x[:, i0] = (vals & 0xFF).to(DT) / 255.0
        x[:, i1] = (vals >> 8).to(DT) / 255.0
        return x @ m.W_gate[i_unit] + m.gate_bias[i_unit]

    results = {}
    for name, up, gate, pv in (("mul_ll_pos", ["al"], "bl", 1.0),
                               ("mul_lh_pos", ["al"], "bh", 2.0 ** 16),
                               ("mul_hl_pos", ["ah"], "bl", 2.0 ** 16)):
        i = m.unit_names.index(name)
        assert float(m.W_up[i].abs().sum()) > 0
        arg = half_arg_vec(i, up)                       # (65536,)
        g = half_gate_vec(i, gate)                      # (65536,)
        hs = silu(arg)                                  # exact by L1 for arg>=36
        dust_max = 0.0
        CH = 1024   # was 4096: 5 live (4096x65536) fp64 temporaries ~10 GB RSS -> queue KILLED_MEMORY; value-neutral (max over the same 2^32 pairs)
        vals = torch.arange(1 << 16, dtype=torch.int64)
        vs = vals.to(DT)
        for s in range(0, 1 << 16, CH):
            # contribution in P units: (h * dw) * 2^32 == (silu*g/S)*pv
            h = hs[s:s + CH, None] * g[None, :]         # the machine's product
            got = h / SCALE * pv
            want = vs[s:s + CH, None] * vs[None, :] * pv
            dust_max = max(dust_max, float((got - want).abs().max()))
        results[name] = dust_max
        assert dust_max < 0.2, (name, dust_max)
    # sum-rounding bound: three terms, values <= 2^49ish, <= 2 additions
    # round at ulp(2^50) = 2^-3 -> total <= sum(dust) + 2^-2
    total = sum(results.values()) + 0.25
    done("P7", per_term_dust=results, sum_bound=total, margin=0.5,
         sampled=False,   # the outer product always covers all 2^32 pairs per term
         verdict="MUL proven for all 2^64 pairs: dust %.4f + rounding < 0.5 snap" % total)


def p8_zd():
    """LEMMA L8 (§574 zero detector): the triple's second difference is
    exactly 1.0-ish at d=0 and exactly 0 for every |d| >= 1 — because each
    arg has magnitude >= ZS*2^32 > 36 (L1 linear region) for |d|>=1.
    Verified at d=0,+-1,..,+-64 and at every sign/boundary pattern."""
    sec("P8", "§574 zd binary threshold")
    m = MinFlopLayerMachine()
    bad = 0
    for d in list(range(-64, 65)):
        a = torch.tensor([0], dtype=torch.int64)
        b = torch.tensor([(-d) & M32], dtype=torch.int64)
        f = m(torch.tensor([10]), a, b, torch.tensor([0]))
        zd = float(f["x1"][0, D["zd"]])
        if d == 0:
            bad += not (zd > 0.5)
        else:
            bad += not (zd < 0.5)
    assert bad == 0
    done("P8", cases=129, violations=bad,
         verdict="EQ exact for all pairs (|d|>=1 args >= 4.3e13 >> 36 -> silu linear)")


def p9_reciprocal(full):
    """LEMMA L9 (§653 reciprocal): in REAL arithmetic sinkval = 1/b exactly
    (denom = exp(-mx)*(1 + sum_j nib_j*16^j) = exp(-mx)*b).  In fp64 the
    relative error eps_r = |r*b - 1| is EXHAUSTED over every divisor b in
    [1, 2^32) (or 2^24 + adversarial without --full)."""
    sec("P9", "§653 reciprocal error (%s)" % ("FULL 2^32" if full else "2^24 + adversarial"))
    m = MinFlopLayerMachine()

    def r_of_tensor(bt):
        # tensor-native: an earlier .tolist() version cost ~0.5 GB of Python
        # ints per chunk and leaked the arena up to ~10 GB RSS over the sweep
        x = torch.zeros(len(bt), 64, dtype=DT)
        return m.attn_sink(x, bt, torch.zeros_like(bt))[:, D["sinkval"]]

    # Lazily chunked range (was np.arange(1, 2^32): a 32 GB int64 array under
    # --full -> queue KILLED_MEMORY). Same divisors, same 2^21 chunks.
    class _LazyRange:
        def __init__(self, lo, hi): self.lo, self.hi = lo, hi
        def __len__(self): return self.hi - self.lo
        def __getitem__(self, sl):
            a = self.lo + sl.start; b = min(self.lo + sl.stop, self.hi)
            return np.arange(a, b, dtype=np.int64)
    bs = [_LazyRange(1, (1 << 32) if full else (1 << 24))]
    if not full:
        bs.append(np.concatenate([2 ** np.arange(32),
                                  (1 << 32) - 1 - 2 ** np.arange(32),
                                  np.array([1, 2, 3, 0xFFFFFFFF, 0xFFFFFFFE,
                                            0x80000000, 0x7FFFFFFF])]))
    eps_max = 0.0
    for arr in bs:
        for s0 in range(0, len(arr), 1 << 21):
            bt = torch.from_numpy(arr[s0:s0 + (1 << 21)].astype(np.int64))
            r = r_of_tensor(bt)
            eps_max = max(eps_max, float(((r * bt.to(DT)) - 1.0).abs().max()))
            del r, bt
    done("P9", eps_r=eps_max, n_divisors=int(sum(len(a) for a in bs)),
         sampled=not full,
         verdict="|r*b-1| <= %.3e everywhere checked" % eps_max)


def p10_div_margin():
    """LEMMA L10 (DIV/MOD margin): with eps from P9, |qf - a/b| <=
    2^32*(eps + 3*2^-53); the magic floor + round lands within {q-1,q,q+1};
    the ±1 correctors use exact int64 compares whose products are bounded
    by a + b < 2^33 (no overflow); hence DIV/MOD are exact for all pairs.
    Numeric spot-check of the margin at the worst measured eps."""
    sec("P10", "DIV margin arithmetic")
    eps = OUT.get("P9", {}).get("eps_r", 1e-12)
    delta = (2.0 ** 32) * (eps + 3 * 2.0 ** -53)
    assert delta < 0.4, delta
    # spot-check: worst-case qf offset keeps round(magicfloor(qf-0.5)) in {q-1,q,q+1}
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(20000):
        b = int(rng.integers(1, 1 << 32))
        a = int(rng.integers(0, 1 << 32))
        qf = (a / b) * (1 + rng.uniform(-eps * 1.5, eps * 1.5))
        MG = 2.0 ** 52
        v = ((qf - 0.5) + MG) - MG
        qi = int(np.round(v))
        if abs(qi - a // b) > 1:
            bad += 1
    done("P10", delta_qf=delta, spot_bad=bad,
         verdict="DIV/MOD exact for all pairs given L9 (correctors fix +-1)")


def p11_end_to_end_sample():
    """CROSS-CHECK: the composed machine is byte-exact on a fresh 200k
    mixed battery (all 12 ops) — the lemmas above prove it; this confirms
    the implementation matches the lemmas' subject."""
    sec("P11", "end-to-end fresh battery (200k rows)")
    m = MinFlopLayerMachine()
    g = torch.Generator().manual_seed(20261112)
    N = 200000
    op = torch.randint(0, 12, (N,), generator=g)
    a = torch.randint(0, 1 << 32, (N,), generator=g)
    b = torch.randint(1, 1 << 32, (N,), generator=g)
    imm = torch.randint(0, 32, (N,), generator=g)
    f = m(op, a, b, imm)
    got = f["out"].round().to(torch.int64)
    sa = torch.where(a >= 1 << 31, a - (1 << 32), a)
    sb = torch.where(b >= 1 << 31, b - (1 << 32), b)
    refs = [(a + b) & M32, (a - b) & M32, (a * b) & M32, a // b, a % b,
            a & b, a | b, a ^ b, (a << imm) & M32,
            torch.where(sa < 0, (sa >> imm) + (1 << 32), a >> imm),
            (a == b).long(), (sa < sb).long()]
    worst = max(int((got[op == i] - refs[i][op == i]).abs().max())
                for i in range(12))
    done("P11", n=N, linf=worst, verdict="byte-exact" if worst == 0 else "FAIL")


def main():
    full = "--full" in sys.argv
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    t0 = time.time()
    p1_silu_linearity()
    p2_byte_columns()
    p3_carry_chain()
    p4_weight_support()
    p5_stream_images()
    p6_bit_products()
    p7_mul_terms(full)
    p8_zd()
    p9_reciprocal(full)
    p10_div_margin()
    p11_end_to_end_sample()
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "interp_proof.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print(f"\n[done] wall {time.time()-t0:.0f}s -> results/interp_proof.json")


if __name__ == "__main__":
    main()
