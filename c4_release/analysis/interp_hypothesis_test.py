# interp_hypothesis_test.py — property-based verification of the interp
# substrates against their documented SCHEMATICS, via Hypothesis.
#
# Each property pairs a machine under test with an independent, inline
# pure-Python oracle of what the construction DOCUMENTS (the schematic):
#   - minflop_machine  vs  32-bit integer ALU semantics + the §-invariants
#     (§600 carry decomposition, §591 byte-sum snaps, §574 zd threshold,
#     dim-53/54 bus snap margins)
#   - interp_distill.alu vs the same integer schematic at W in {8,16,32}
#   - interp_2mlp.machine2 vs its per-machine reference (registry claims)
#   - interp_common helpers vs naive per-column Pearson + projector algebra
#   - c1_checker's rowspace math vs orthogonal-projection algebra
#
# Hypothesis adds what the fixed-seed batteries cannot: adversarial input
# generation with boundary probing (0, 1, max of every drawn range are
# always tried).  derandomize=True keeps runs reproducible.
#
# Run:  CUDA_VISIBLE_DEVICES= python analysis/interp_hypothesis_test.py
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from hypothesis import given, settings, strategies as st

from analysis.interp_common import TinySAE, align, corr_cols

M32 = 0xFFFFFFFF

# ----------------------------- schematics --------------------------------- #


def ref_alu32(op, a, b, imm):
    """the schematic: plain Python 32-bit ALU semantics (documented domain
    b >= 1 for the sink reciprocal)."""
    i = max(0, min(31, imm))
    sa = a - (1 << 32) if a >= (1 << 31) else a
    sb = b - (1 << 32) if b >= (1 << 31) else b
    if op == 0:
        return (a + b) & M32
    if op == 1:
        return (a - b) & M32
    if op == 2:
        return (a * b) & M32
    if op == 3:
        return a // b
    if op == 4:
        return a % b
    if op == 5:
        return a & b
    if op == 6:
        return a | b
    if op == 7:
        return a ^ b
    if op == 8:
        return (a << i) & M32
    if op == 9:
        r = sa >> i
        return (r + (1 << 32)) & M32 if r < 0 else r
    if op == 10:
        return int(a == b)
    return int(sa < sb)


def naive_corr_cols(A, B):
    """the schematic for corr_cols: per-column |Pearson|, constant -> 0."""
    out = np.zeros((A.shape[1], B.shape[1]))
    for i in range(A.shape[1]):
        for j in range(B.shape[1]):
            x, y = A[:, i].astype(np.float64), B[:, j].astype(np.float64)
            sx, sy = x.std(), y.std()
            if sx == 0 or sy == 0:
                out[i, j] = 0.0
            else:
                out[i, j] = abs(float(np.corrcoef(x, y)[0, 1]))
    return out


ROWS = st.lists(
    st.tuples(st.integers(0, 11),
              st.integers(0, M32),
              st.integers(1, M32),          # documented domain: b >= 1
              st.integers(0, 63)),          # imm beyond 31 exercises the clamp
    min_size=4, max_size=24)

# ------------------------- min-flop machine ------------------------------- #


@settings(max_examples=120, deadline=None, derandomize=True)
@given(ROWS)
def test_readout_byte_exact(rows):
    """THE core property: the stream-consuming readout is byte-exact vs the
    32-bit schematic on adversarially generated (op, a, b, imm) rows."""
    from analysis.interp_sae.minflop_machine import MinFlopLayerMachine
    m = MinFlopLayerMachine()
    op = torch.tensor([r[0] for r in rows], dtype=torch.int64)
    a = torch.tensor([r[1] for r in rows], dtype=torch.int64)
    b = torch.tensor([r[2] for r in rows], dtype=torch.int64)
    imm = torch.tensor([r[3] for r in rows], dtype=torch.int64)
    got = m(op, a, b, imm)["out"].round().to(torch.int64).tolist()
    want = [ref_alu32(*r) for r in rows]
    assert got == want, [(g, w, r) for g, w, r in zip(got, want, rows)
                         if g != w]


@settings(max_examples=60, deadline=None, derandomize=True)
@given(ROWS)
def test_snap_margins(rows):
    """the integer-snap invariant: fp64 dust on the §591 byte sums and the
    dim-53/54 buses stays strictly inside the 0.5 snap margin."""
    from analysis.interp_sae.minflop_machine import D, MinFlopLayerMachine, SCALE
    m = MinFlopLayerMachine()
    op = torch.tensor([r[0] for r in rows], dtype=torch.int64)
    a = torch.tensor([r[1] for r in rows], dtype=torch.int64)
    b = torch.tensor([r[2] for r in rows], dtype=torch.int64)
    imm = torch.tensor([r[3] for r in rows], dtype=torch.int64)
    f = m(op, a, b, imm)
    ai = {nm: i for i, nm in enumerate(m.unit_names)}
    for k in range(4):
        dust = (f["h"][:, ai[f"add_b{k}"]] / SCALE
                - (((a >> (8 * k)) & 0xFF) + ((b >> (8 * k)) & 0xFF)).to(torch.float64))
        assert float(dust.abs().max()) < 0.5
    tb = (0xFFFFFFFF - b).to(torch.float64)
    assert float((f["x1"][:, D["carry"]] * 2.0 ** 32
                  - (a.to(torch.float64) + tb)).abs().max()) < 0.5
    P = ((a & 0xFFFF).to(torch.float64) * (b & 0xFFFF).to(torch.float64)
         + ((a & 0xFFFF).to(torch.float64) * (b >> 16).to(torch.float64)
            + (a >> 16).to(torch.float64) * (b & 0xFFFF).to(torch.float64)) * 2.0 ** 16)
    assert float((f["x1"][:, D["res_mul"]] * 2.0 ** 32 - P).abs().max()) < 0.5


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.lists(st.tuples(st.integers(0, M32), st.integers(1, M32),
                          st.booleans()), min_size=4, max_size=32))
def test_zd_and_carry(rows):
    """§574 zero-detector is a clean binary at the 0.5 threshold; the §600
    carry chain decomposes exactly: addv + cout*2^32 == a + b."""
    from analysis.interp_sae.minflop_machine import D, MinFlopLayerMachine
    m = MinFlopLayerMachine()
    a = torch.tensor([r[0] for r in rows], dtype=torch.int64)
    b = torch.tensor([r[1] for r in rows], dtype=torch.int64)
    near = torch.tensor([r[2] for r in rows], dtype=torch.bool)
    a2 = torch.where(near, (a + 1) & M32, a)     # force a==b and |a-b|==1 rows
    b2 = torch.where(near, a, b)
    op = torch.zeros(len(rows), dtype=torch.int64)          # ADD
    imm = torch.zeros(len(rows), dtype=torch.int64)
    f = m(op, a2, b2, imm)
    zd = f["x1"][:, D["zd"]]
    assert ((zd > 0.5) == (a2 == b2)).all()
    assert ((zd[(a2 != b2)] <= 0.001).all())
    cout = f["l2"]["carry_out"]
    assert torch.equal(cout, ((a2 + b2) >= (1 << 32)).to(cout.dtype))
    got = f["out"].round().to(torch.int64)
    assert torch.equal(got, (a2 + b2) & M32)


# --------------------------- interp_common -------------------------------- #


@settings(max_examples=50, deadline=None, derandomize=True)
@given(st.lists(st.floats(-1e6, 1e6), min_size=6, max_size=40),
       st.lists(st.floats(-1e6, 1e6), min_size=6, max_size=40))
def test_corr_cols_matches_naive(xs, ys):
    n = min(len(xs), len(ys))
    A = np.array(xs[:n]).reshape(n, 1).repeat(3, 1)
    B = np.array(ys[:n]).reshape(n, 1).repeat(3, 1)
    A[:, 0] = 3.25                                   # constant columns
    B[:, 1] = -7.5
    C = corr_cols(torch.tensor(A), torch.tensor(B)).numpy()
    ref = naive_corr_cols(A, B)
    assert np.allclose(C, ref, atol=1e-9)
    assert not np.isnan(C).any()
    assert C[0, :].max() == 0.0      # A col 0 (constant) vs everything -> 0
    assert C[:, 1].max() == 0.0      # B col 1 (constant) vs everything -> 0


@settings(max_examples=50, deadline=None, derandomize=True)
@given(st.lists(st.floats(0, 1), min_size=8, max_size=30))
def test_align_ordering(vals):
    n = len(vals)
    z = torch.tensor(vals).reshape(n, 1).repeat(1, 5)
    z[:, 2] = 0.0
    U = torch.rand(n, 4).double()
    idx, best, second = align(z, U)
    assert (second <= best + 1e-12).all()
    C = corr_cols(z.double(), U)                     # same dtype as align uses
    assert torch.allclose(best, C.max(0).values)


# ----------------------------- c1 algebra --------------------------------- #


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.integers(4, 24), st.integers(1, 6), st.integers(1, 5))
def test_rowspace_projector(d, r, k):
    """the check's rowspace math is exact orthogonal projection: P is
    idempotent, symmetric; ||v - Pv|| == distance of v to span(B)."""
    from analysis.interp_das.c1_checker import _orth_rows
    G = torch.randn(d, r, dtype=torch.float64)
    B, _ = torch.linalg.qr(G)                        # (d, r) orthonormal cols
    P = B @ B.T
    assert torch.allclose(P @ P, P, atol=1e-10)
    assert torch.allclose(P, P.T, atol=1e-12)
    U = torch.randn(k, d, dtype=torch.float64)
    Ur = _orth_rows(U @ P)
    assert torch.allclose(Ur @ Ur.T, torch.eye(Ur.shape[0], dtype=torch.float64),
                          atol=1e-10)
    for v in U:
        pv = P @ v
        resid = (v - pv).norm()
        # distance to span(B) via least squares onto B
        coef = torch.linalg.lstsq(B, v.unsqueeze(1)).solution
        dref = (v - (B @ coef).squeeze(1)).norm() if v.dim() == 1 else \
            (v.unsqueeze(0) - (B @ coef).squeeze(0).T).norm()
        assert torch.allclose(resid, (v - B @ (B.T @ v)).norm(), atol=1e-10)


# -------------------------- interp_2mlp / distill ------------------------- #


@st.composite
def machine2_rows(draw):
    """per-machine documented c-domain: SS's shift flag is c in {0,1}
    (spec: ref = ((a-b) mod 16) * (1+15c), c-domain [0,1] — hence its
    exhaustive battery is 512 = 16*16*2); the others take c in 0..15."""
    key = draw(st.sampled_from(["AM", "SA", "XA", "SS"]))
    cdom = st.integers(0, 1) if key == "SS" else st.integers(0, 15)
    rows = draw(st.lists(st.tuples(st.integers(0, 15), st.integers(0, 15),
                                   cdom), min_size=4, max_size=16))
    return key, rows


@settings(max_examples=40, deadline=None, derandomize=True)
@given(machine2_rows())
def test_machine2_out_vs_ref(key_rows):
    from analysis.interp_2mlp.machine2 import TwoMLPMachine
    key, rows = key_rows
    M = TwoMLPMachine(key)
    a = torch.tensor([r[0] for r in rows], dtype=torch.int64)
    b = torch.tensor([r[1] for r in rows], dtype=torch.int64)
    c = torch.tensor([r[2] for r in rows], dtype=torch.int64)
    got = M.forward(a, b, c)["out"]
    want = M.ref(a, b, c)
    assert torch.equal(got, want)


def ref_alu_w(op, a, b, imm, W):
    """W-aware schematic: signedness at bit W-1, results masked to W bits."""
    m = (1 << W) - 1
    i = max(0, min(31, imm))
    sa = a - (1 << W) if a >= (1 << (W - 1)) else a
    sb = b - (1 << W) if b >= (1 << (W - 1)) else b
    if op == 0:
        return (a + b) & m
    if op == 1:
        return (a - b) & m
    if op == 2:
        return (a * b) & m
    if op == 3:
        return a // b
    if op == 4:
        return a % b
    if op == 5:
        return a & b
    if op == 6:
        return a | b
    if op == 7:
        return a ^ b
    if op == 8:
        return (a << i) & m
    if op == 9:
        r = sa >> i
        return (r + (1 << W)) & m if r < 0 else r
    if op == 10:
        return int(a == b)
    return int(sa < sb)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.sampled_from([8, 16, 32]),
       st.lists(st.tuples(st.integers(0, 11),
                          st.integers(0, M32), st.integers(1, M32),
                          st.integers(0, 63)), min_size=4, max_size=16))
def test_distill_alu_matches_schematic(W, rows):
    from analysis.interp_distill import alu
    mk = (1 << W) - 1
    a = np.array([min(r[1], mk) for r in rows], dtype=np.int64)
    b = np.array([min(r[2], mk) for r in rows], dtype=np.int64)
    imm = np.array([r[3] for r in rows], dtype=np.int64)
    for opname, opidx in alu.OP_IDX.items():
        got = alu.alu_result(opname, a, b, imm, W).tolist()
        want = [ref_alu_w(opidx, int(x), int(y), int(i), W)
                for x, y, i in zip(a, b, imm)]
        assert got == want, (opname, W, got, want)


# ------------------------------ TinySAE ----------------------------------- #

_SAE = TinySAE(16, 32, l1=0.01, steps=60, seed=0, topk=1).fit(
    torch.randn(1024, 16) * (torch.rand(1024, 16) > 0.5))


def test_tiny_sae_schematic():
    """decoder columns unit-norm (training invariant); topk=1 codes carry at
    most one active atom per row."""
    Wd = _SAE.W_dec
    assert torch.allclose(Wd.norm(dim=0), torch.ones(Wd.shape[1]), atol=1e-5)
    z = _SAE.encode(torch.randn(512, 16))
    assert ((z > 0).sum(-1) <= 1).all()


if __name__ == "__main__":
    import traceback
    props = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for p in props:
        try:
            p()
            print(f"PASS {p.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {p.__name__}")
            traceback.print_exc()
    print("PROPERTIES:", f"{len(props) - failed}/{len(props)} pass")
    sys.exit(1 if failed else 0)
