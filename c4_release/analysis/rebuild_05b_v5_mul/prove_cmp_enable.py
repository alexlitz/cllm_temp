"""PROVEN iff the comparison enable NFLG of a build with fix 'cmp' is exact in every fp32 execution:
  python prove_cmp_enable.py NPZ
Read from the sparse export (nothing retyped): the L8 units writing NFLG (lane from the builder's band
table), each unit's gate row = {OPB[op]: P, MID[AX]: P, ONE: -1.5 P} for the six CMP ops (each op once),
up row = {ONE: 1}, down column = {NFLG: 1/(P/2)}, P a power of two >= 64; nothing else writes NFLG in
L0..L8 (attention o_proj or FFN).  Then, exhaustively over the literal values (OPB[op], MID[AX]) in
{0,1}^2 (assumption G': exact one-hot inputs with the identity norm, as for fix 'mul'):
  gate = P x_op + P x_mid - 1.5 P: three terms on the grid 2^(log2 P - 1), |sum| < 2^24 grid units, so
  every summation order (FMA or not) gives it exactly; ON (1,1): P/2 >= 32 -> silu exact (A5), output
  (P/2)*(1/(P/2)) = 1 exactly; otherwise gate <= -P/2 <= -32... and for P >= 256 <= -128 <= -104, so
  silu is in [-2^-140, 0] (A5) and the leak is below half an ulp of any non-zero partial sum (SNAP).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rebuild_05b_v5'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparse_load import load, dense  # noqa
from c4_min import autonomous_qwen05b_divmod_base as BASE, isa  # noqa
npz = sys.argv[1]
info, T, mat = load(npz)
B = BASE.Bands()
NFLG, ONE = B.NFLG[0], B.ONE[0]
MID_AX = B.MID[0] + BASE.MID_NAMES.index("AX")
ops = sorted(BASE.CMP_OPS)
D8 = mat('model.layers.8.mlp.down_proj.weight'); G8 = mat('model.layers.8.mlp.gate_proj.weight'); U8 = mat('model.layers.8.mlp.up_proj.weight')
units = sorted(set(D8['c'][D8['r'] == NFLG].tolist()))
assert len(units) == len(ops), units
seen, P0 = [], None
for u in units:
    g = {int(c): float(v) for c, v in zip(G8['c'][G8['r'] == u], G8['v'][G8['r'] == u])}
    up = {int(c): float(v) for c, v in zip(U8['c'][U8['r'] == u], U8['v'][U8['r'] == u])}
    dn = {int(r): float(v) for r, v in zip(D8['r'][D8['c'] == u], D8['v'][D8['c'] == u])}
    opc = [c for c in g if B.OPB[0] <= c < B.OPB[0] + B.OPB[1]]
    assert len(opc) == 1, (u, g); op = opc[0] - B.OPB[0]
    P = g[opc[0]]
    assert P >= 256 and np.frexp(P)[0] == 0.5, P
    assert g == {opc[0]: P, MID_AX: P, ONE: -1.5 * P}, (u, g)
    assert up == {ONE: 1.0} and dn == {NFLG: 1.0 / (P / 2)}, (u, up, dn)
    assert op in ops and op not in seen; seen.append(op); P0 = P
    for x_op in (0, 1):
        for x_mid in (0, 1):
            terms = [P * x_op, P * x_mid, -1.5 * P]
            assert all(t == np.float32(t) and (t / (P / 2)) == round(t / (P / 2)) for t in terms)
            gate = sum(terms)
            if x_op and x_mid:
                assert gate == P / 2 and gate >= 32 and np.float32(gate) * np.float32(1.0 / (P / 2)) == 1.0
            else:
                assert gate <= -P / 2 <= -104, gate
assert sorted(seen) == ops
# nothing else writes NFLG up to L8 (inclusive), and nothing before L8 reads... (writers only)
for L in range(9):
    for nm in ('self_attn.o_proj', 'mlp.down_proj'):
        m = mat(f'model.layers.{L}.{nm}.weight')
        w = set(m['c'][m['r'] == NFLG].tolist())
        if L == 8 and nm == 'mlp.down_proj':
            assert w == set(units), w
        else:
            assert not w, (L, nm, w)
print(f"PROOF_RESULT: PROVEN NFLG (lane {NFLG}) of {info['state_dict_sha256'][:8]} is exactly 1 on rows with OPB[op] = MID[AX] = 1 "
      f"(op in CMP_OPS) and exactly 0 (up to an A5 leak below SNAP) otherwise, in every fp32 summation order incl. FMA: "
      f"{len(units)} predicate units at gain {P0}, the only NFLG writers in L0..L8 (assumes exact one-hot OPB/MID inputs, identity norm)")
