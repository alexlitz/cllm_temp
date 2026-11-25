"""Exhaustive proof: the prompt-entry relays of llmvm-qwen2.5-0.5b select exactly their target key
at every prompt-row position <= 32,767 (fix for the ~12.1K prompt-reach failure, REBUILD_05B_V3).

Heads (from the builder; structure asserted from the weights):
  L0 g1  h11 min7  : every prompt row <- the token 7 back   (V = MID_MIN  -> G_MIN7)
  L0 g1  h12 gidx5 : every prompt row <- the token 5 back   (V = ISBYTE   -> G_IDX5)
  L0 g1  h13 gidx6 : every prompt row <- the token 6 back   (V = ISBYTE   -> G_IDX6)
  L1 g1  h7/h8 idx0/idx1 (d = 6/5), h9 iop (d = 4), h10..h13 imm0..3 (d = 3,2,1,0):
                     the entry key row (offset 7, G_INSTRE = 1) <- the entry's index/op/imm tokens
These produce every feature a fetch key carries (G_INSTRE, IDXB, OPB, IMM_ENT).

Prompt layout (build_prompt): BOS, then 8-token entries [MIN, idx0, idx1, OP, imm0..imm3].  A query at
entry offset o sees, at relative offset delta, BOS if delta == its position, else the token class at
entry offset (o - delta) mod 8.  So for fixed o the key class is a function of delta alone.

Every K/Q read channel is asserted to be an embedding channel that no L0 component writes (L1 K/Q
also reads G_INSTRE, which the query must carry as 1 on key rows: interval [1-EPS_GI, 1+EPS_GI],
hypothesis H_GI, and 0 +- EPS_GI elsewhere is not needed: L1 heads are only claimed on key rows).
Key vectors are evaluated for EVERY token of the class (all 256 bytes, all 40 ops) and the worst
case is taken.  Scores use the exact float64 relative-phase formula per RoPE pair on the fp32
inverse frequencies plus the measured fp32 cos/sin table error, and (robust tier) gamma_64 * sum|q k|
for any summation order.  Claim per (head, offset): for every query position pq <= 32,767, the target
key's lower bound exceeds every other visible key's upper bound by >= 104.5 nats, so every other
softmax weight is exactly +0.0 in fp32 (kvevict05b-softmax-underflow-cpu) and the head output is
exactly V(target).  For the first rows where the target would lie before BOS (pq < d) the claim is
that the target-class weight (MIN for min7, BYTE for gidx) is < 1e-30.

  python analysis/rebuild_05b_v3/prove_prompt_relays.py --weights DUMP [--expect-sha SHA] [--tier robust|real]
"""
import argparse, hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'proof_05b_memread'))
from memread_lib import W, HALF, NPOS, table_error  # noqa: E402

U = 2.0 ** -24
def gamma(n): return n * U / (1 - n * U)

VBASE = 100_000
T_BYTE0, T_OP0, T_MIN, T_BOS = 0, 256, 265, None   # resolved from the builder below
MARGIN = 104.5
EPS_GI = 1e-3

HEADS = [  # (layer, q head, d, offsets where claimed, name)
    (0, 11, 7, range(8), 'min7'), (0, 12, 5, range(8), 'gidx5'), (0, 13, 6, range(8), 'gidx6'),
    (1, 7, 6, [7], 'idx0'), (1, 8, 5, [7], 'idx1'), (1, 9, 4, [7], 'iop'),
    (1, 10, 3, [7], 'imm0'), (1, 11, 2, [7], 'imm1'), (1, 12, 1, [7], 'imm2'), (1, 13, 0, [7], 'imm3')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--expect-sha', default=None)
    ap.add_argument('--tier', default='robust', choices=['robust', 'real'])
    a = ap.parse_args()
    sha = hashlib.sha256(open(os.path.join(a.weights, 'weights.npz'), 'rb').read()).hexdigest()
    if a.expect_sha and sha != a.expect_sha:
        print('PROOF_RESULT: INCONCLUSIVE dump sha mismatch'); sys.exit(1)
    sys.path.insert(0, os.path.join(HERE, '..', '..'))
    from c4_min import autonomous_qwen05b_divmod_base as BASE
    w = W(a.weights)
    E = w.z['embed_vm_rows'].astype(np.float64)               # tokens VBASE .. VBASE+307
    tok = lambda t: E[t - VBASE]
    classes = {'BOS': [BASE.T_BOS], 'MIN': [BASE.T_MIN],
               'BYTE': [BASE.T_BYTE(v) for v in range(256)], 'OP': [BASE.T_OP(o) for o in range(40)]}
    layout = ['MIN', 'BYTE', 'BYTE', 'OP', 'BYTE', 'BYTE', 'BYTE', 'BYTE']
    tab = table_error(w)
    th = w.inv_freq
    names = w.colnames()
    gi = w.band('G_INSTRE')
    # ---- structure: K/Q read channels are embedding channels not written by L0 (for L1 reads)
    l0_written = set()
    for nm in ('o_proj', 'down_proj'):
        idx, _ = w.sparse(0, nm); l0_written |= set(idx[:, 0].tolist())
    # ---- H_GI discharged: G_INSTRE on an entry key row.  (i) ROLE = 0 exactly at the L0 FFN input on
    # every prompt-prefix row: the only L0 writers of ROLE are attention heads whose ROLE-writing O
    # columns are fed by V lanes that read only register/MEM-marker MID columns, and no prompt-prefix
    # token (BOS, MIN, bytes, ops) has those columns set.  (ii) with G_MIN7 = G_IDX5 = G_IDX6 = 1
    # exactly (the relays above are exactly one-hot onto MIN / byte / byte) the unique G_INSTRE unit
    # evaluates to 1 within EPS_GI.
    role = [w.band('ROLE', i) for i in range(w.bands['ROLE'][1])]
    regmid = [w.mid(n) for n in ('PC', 'AX', 'SP', 'BP', 'STK', 'MST', 'MNP')]
    prefix_tokens = [t for c in ('BOS', 'MIN', 'BYTE', 'OP') for t in classes[c]]
    assert not np.any(np.stack([tok(t) for t in prefix_tokens])[:, regmid]), 'a prompt-prefix token has a register MID'
    oi, ov = w.sparse(0, 'o_proj')
    for r in role:
        for col in oi[oi[:, 0] == r, 1]:
            hh, lane = divmod(int(col), 64); g = hh // 7
            vrow = w.rows(0, 'v_proj', g * 64 + lane, g * 64 + lane + 1)[0]
            assert set(np.nonzero(vrow)[0].tolist()) <= set(regmid), ('ROLE fed by a non-register V input', r, hh, lane)
    for nm in ('down_proj',):
        idx, _ = w.sparse(0, nm)
    assert not np.any(E[:, role]), 'embedding writes ROLE'
    di, dv = w.sparse(0, 'down_proj'); units = di[di[:, 0] == gi, 1]
    assert len(units) == 1, units
    u = int(units[0]); dwt = float(dv[di[:, 0] == gi][0])
    for L_ in range(24):
        for nm in ('o_proj', 'down_proj'):
            idx, _ = w.sparse(L_, nm)
            assert not (idx[:, 0] == gi).any() or (L_, nm) == (0, 'down_proj'), ('another G_INSTRE writer', L_, nm)
    assert not np.any(E[:, gi])
    gi_i, gi_v = w.sparse(0, 'gate_proj'); up_i, up_v = w.sparse(0, 'up_proj')
    gate = {int(c): float(v) for (r, c), v in zip(gi_i, gi_v) if r == u}
    up = {int(c): float(v) for (r, c), v in zip(up_i, up_v) if r == u}
    x = {0: 1.0, w.band('ISBYTE'): 1.0, w.band('G_MIN7'): 1.0, w.band('G_IDX5'): 1.0, w.band('G_IDX6'): 1.0}
    assert set(gate) <= set(x) | set(role) and set(up) <= set(x), (gate, up)
    z = sum(v * x.get(c, 0.0) for c, v in gate.items()); upv = sum(v * x.get(c, 0.0) for c, v in up.items())
    g_instre = dwt * z / (1 + np.exp(-z)) * upv
    assert abs(g_instre - 1) < EPS_GI / 10, g_instre      # (+ fp32 rounding of a few exact terms)
    res = {'g_instre_key_row': float(g_instre)}
    worst = {}
    d_all = np.arange(NPOS, dtype=np.float64)
    for (L, h, d, offs, nm) in HEADS:
        g = h // 7
        Q = w.rows(L, 'q_proj', h * 64, h * 64 + 64)
        K = w.rows(L, 'k_proj', g * 64, g * 64 + 64)
        qcols = set(np.nonzero(np.abs(Q).sum(0))[0].tolist()); kcols = set(np.nonzero(np.abs(K).sum(0))[0].tolist())
        if L == 1:
            assert not (kcols & l0_written), ('L1 K reads an L0-written channel', nm, [names.get(c) for c in kcols & l0_written])
            assert qcols <= {0, gi}, (nm, [names.get(c) for c in qcols])
        else:
            assert qcols <= {0}, (nm, qcols)
        # query vector: ONE = 1 (RMSNorm identity), G_INSTRE in [1-EPS, 1+EPS] for L1
        if L == 1:
            qs = [Q[:, 0] + Q[:, gi] * (1 + s * EPS_GI) for s in (-1, 0, 1)]
        else:
            qs = [Q[:, 0]]
        # key vectors per class (every token of the class)
        kv = {c: np.unique(np.stack([K @ tok(t) for t in ts]), axis=0) for c, ts in classes.items()}

        def score_bounds(kvecs, delta):
            """lb, ub over the given key vectors and query interval at relative offsets delta (array)."""
            lo = np.full(len(delta), np.inf); hi = np.full(len(delta), -np.inf)
            for q in qs:
                for k in kvecs:
                    s = np.zeros(len(delta)); slack = 0.0; ab = 0.0
                    for p in range(HALF):
                        qr, qi, kr, ki = q[p], q[p + HALF], k[p], k[p + HALF]
                        if qr == qi == 0 or kr == ki == 0:
                            continue
                        A_, B_ = qr * kr + qi * ki, qi * kr - qr * ki
                        s += A_ * np.cos(th[p] * delta) - B_ * np.sin(th[p] * delta)
                        qa, ka = np.hypot(qr, qi), np.hypot(kr, ki)
                        slack += qa * ka * (3 * tab[p] + (4 * U if a.tier == 'robust' else 0.0))
                        ab += qa * ka
                    fp = (gamma(64) * ab if a.tier == 'robust' else 0.0) + slack
                    lo = np.minimum(lo, (s - fp) / 8.0); hi = np.maximum(hi, (s + fp) / 8.0)
            return lo, hi

        rec = {}
        for o in offs:
            cls = [layout[(o - dd) % 8] for dd in range(NPOS)]          # class at delta (non-BOS)
            ub = np.full(NPOS, -np.inf)
            for c in ('MIN', 'BYTE', 'OP'):
                mask = np.array([x == c for x in cls])
                _, hi = score_bounds(kv[c], d_all[mask]); ub[mask] = hi
            tgt_cls = cls[d]
            lb_t, _ = score_bounds(kv[tgt_cls], np.array([float(d)]))
            ub_other = ub.copy(); ub_other[d] = -np.inf
            pm = np.maximum.accumulate(ub_other)                         # max over delta' <= delta
            _, ub_bos = score_bounds(kv['BOS'], d_all)                   # BOS at delta = pq
            pqs = np.arange(1 + o, NPOS, 8)                              # every entry row at offset o
            ok = pqs >= d + 1                                            # target is an entry token
            comp = np.maximum(pm[pqs - 1], ub_bos[pqs])
            margin = lb_t[0] - comp
            m_ok = margin[ok]
            entry = dict(target_class=tgt_cls, rows=int(ok.sum()), min_margin_nats=float(m_ok.min()) if ok.any() else None,
                         worst_pq=int(pqs[ok][np.argmin(m_ok)]) if ok.any() else None)
            if (~ok).any():   # rows before the target exists: weight on target-class keys < 1e-30
                bad = []
                for pq in pqs[~ok]:
                    # keys visible: BOS (delta = pq) and entry tokens at delta 1..pq-1 (+ self at 0)
                    lbs = []; hits = []
                    for dd in range(pq + 1):
                        c = 'BOS' if dd == pq else cls[dd]
                        lo_, hi_ = score_bounds(kv[c], np.array([float(dd)]))
                        lbs.append(lo_[0]); hits.append((c == tgt_cls, hi_[0]))
                    best_lb = max(lbs)
                    wt = sum(np.exp(hh - best_lb) for is_t, hh in hits if is_t)
                    bad.append(float(wt))
                entry['pre_target_rows'] = int((~ok).sum()); entry['pre_target_max_target_weight_bound'] = max(bad)
            rec[o] = entry
        res[nm] = rec
        worst[nm] = min(e['min_margin_nats'] for e in rec.values() if e['min_margin_nats'] is not None)
        print(nm, json.dumps(rec), flush=True)
    fail = {k: v for k, v in worst.items() if v < MARGIN}
    pre_fail = {nm: o for nm, rec in res.items() if isinstance(rec, dict) for o, e in rec.items()
                if e.get('pre_target_max_target_weight_bound', 0.0) >= 1e-30}
    summ = dict(tier=a.tier, sha=sha[:12], worst_margin_nats=worst, required=MARGIN, eps_g_instre=EPS_GI, g_instre_key_row=res['g_instre_key_row'])
    if fail or pre_fail:
        print('PROOF_RESULT: REFUTED ' + json.dumps(dict(summ, below_margin=fail, pre_target=pre_fail)))
        sys.exit(1)
    print('PROOF_RESULT: PROVEN ' + json.dumps(summ))


if __name__ == '__main__':
    main()
