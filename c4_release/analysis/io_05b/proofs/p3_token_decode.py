"""P3 (EXH): I/O token decode / emission of the 0.5B I/O build, on the real exported weights.

Claims, per mode (neural, tool):
 (1) Every weight equals the v2 base (sha 8306321d) except: the 517 new token rows, the NOP lane
     on the I/O ops' T_OP rows, the counting head (L0 h5 + its key lane / o entry), the char head
     (neural, L7 h0 / kv group 0), and FFN units that are all-zero in the base.  (Default build
     untouched.)
 (2) Embedding rows: T_THINK_END = T_MNP + e_D, T_THINK_START = BYTE(0) + e_D,
     T_TOOL_CALL = T_END + e_D exactly; T_IB(v)/T_IS(v) = generic + BITB(v) + kind lane;
     T_IE/T_IEOF = generic + BITB(1/2) + INMARK.
 (3) Channel D is read by no weight (q,k,v,gate,up columns all zero) and written only by the
     added L23 units; the kind lanes INB/INS/INMARK are read only at L0..L3; ISBYTE and the
     four PHASE lanes are written by no weight (their final value is the embedding).
 (4) L23 D units: for every 0/1 assignment (+- TAU) of the lanes they read (ONE=1, MSEL[24],
     MSEL[26], MSEL[33], OPB[30..33]) the D write is within EPS of -12, or of +12 exactly on
     the boosted (row, op) pairs of the mode; the input-kind veto writes within EPS of -24 on
     each kind lane, on every row.
 (5) Consequences (tied LM head, final RMSNorm scale c > 0): logit(special) - logit(base token)
     = c * h_D, so a special token is never the argmax on a non-boosted row (h_D <= -11) and is
     the argmax on a boosted row whenever its base token is (h_D >= +11); an input token's logit
     is <= its BYTE token's logit - c * (24 - 1 - 4) (kind lane <= 1-24, ISBYTE >= 0, |PHASE.h| <= 4),
     so an input-section token is never emitted.

  python p3_token_decode.py --full --mode neural
"""
import argparse, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from wload import W  # noqa: E402

TAU, EPS = 0.005, 0.5


def silu(z):
    return 0.0 if z < -700 else z / (1.0 + math.exp(-z))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--full', action='store_true'); ap.add_argument('--mode', default='neural')
    a = ap.parse_args()
    from c4_min import autonomous_qwen05b_io as IO, autonomous_qwen05b_divmod_endpark as EP, isa
    B = EP.Bands()
    w = W(a.mode)
    base = W.__new__(W)
    base.z = np.load(os.environ.get('IO05B_BASE_NPZ', os.path.join(os.path.dirname(ROOT), 'hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz')))
    base.info = json.loads(bytes(base.z['meta']).decode())
    assert base.info['state_dict_sha256'].startswith(os.environ.get('IO05B_BASE_SHA', '8306321d'))
    ONE = B.ONE[0]
    D_, KINDS = IO.CH_D, (IO.CH_INB, IO.CH_INS, IO.CH_INMARK)
    notes = {}
    # ---- (1) diff against the base ---------------------------------------------------------
    changed = {}
    for key, m in w.info['tensors'].items():
        bm = base.info['tensors'][key]
        bi, bv = base.z[f"i{bm['slot']}"], base.z[f"v{bm['slot']}"]
        ii, iv = w.z[f"i{m['slot']}"], w.z[f"v{m['slot']}"]
        bd = dict(zip(bi.tolist(), bv.tolist()))
        nd = dict(zip(ii.tolist(), iv.tolist()))
        lost = [i for i in bd if i not in nd or nd[i] != bd[i]]
        assert not lost, (key, len(lost))                 # every base entry kept unchanged
        new = [i for i in nd if i not in bd]
        if new:
            changed[key] = np.array(new)
    ncol = lambda key: w.info['tensors'][key]['shape'][1]
    for key, idx in changed.items():
        rows, cols = idx // ncol(key), idx % ncol(key)
        if key == 'model.embed_tokens.weight':
            ok_rows = set(IO.NEW_IDS) | {EP.T_OP(o) for o in (IO.io_ops(a.mode))}
            assert set(rows.tolist()) <= ok_rows, sorted(set(rows.tolist()) - ok_rows)[:5]
        elif key.endswith('mlp.gate_proj.weight') or key.endswith('mlp.up_proj.weight'):
            bm = base.info['tensors'][key]
            brows = set((base.z[f"i{bm['slot']}"] // ncol(key)).tolist())
            assert not (set(rows.tolist()) & brows), key   # only base-all-zero units
        elif key.endswith('mlp.down_proj.weight'):
            bm = base.info['tensors'][key]
            bcols = set((base.z[f"i{bm['slot']}"] % ncol(key)).tolist())
            assert not (set(cols.tolist()) & bcols), key
        elif '.self_attn.' in key:
            L = int(key.split('.')[2])
            assert L in (0, 7), key
            if L == 0:
                if key.endswith('q_proj.weight'):
                    assert set((rows // 64).tolist()) == {IO.COUNT_HEAD}
                elif key.endswith('k_proj.weight'):
                    assert set(rows.tolist()) == {IO.COUNT_LANE}
                elif key.endswith('o_proj.weight'):
                    assert set(rows.tolist()) == {IO.CH_IN_RECIP}
                else:
                    raise AssertionError(key)
            else:
                assert a.mode == 'neural'
                if key.endswith('o_proj.weight'):
                    assert set((cols // 64).tolist()) == {0}
                else:
                    assert set((rows // 64).tolist()) == {0}, key
        else:
            raise AssertionError(key)
    notes['changed_tensors'] = len(changed)
    notes['new_entries'] = int(sum(len(x) for x in changed.values()))
    # ---- (2) embeddings --------------------------------------------------------------------
    E = w.dense('model.embed_tokens.weight')
    eD = np.zeros(E.shape[1], np.float32); eD[D_] = 1.0
    for t, b in ((IO.T_THINK_END, EP.T_MNP), (IO.T_THINK_START, EP.T_BYTE(0)), (IO.T_TOOL_CALL, EP.T_END)):
        assert np.array_equal(E[t], E[b] + eD), t
    generic = E[EP.VBASE + 310]
    def pat(v):
        p = np.zeros(E.shape[1], np.float32)
        for j in range(8):
            p[B.BITB[0] + j] = 1.5 if (v >> j) & 1 else -1.5
        return p
    for v in range(256):
        for t, kc in ((IO.T_IB(v), IO.CH_INB), (IO.T_IS(v), IO.CH_INS)):
            e = generic + pat(v); e[kc] = 1.0
            assert np.array_equal(E[t], e), t
    for t, v in ((IO.T_IE, 1), (IO.T_IEOF, 2)):
        e = generic + pat(v); e[IO.CH_INMARK] = 1.0
        assert np.array_equal(E[t], e)
    # ---- (3) readers / writers ---------------------------------------------------------------
    def readers(c):
        out = []
        for L in range(24):
            for nm in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'mlp.gate_proj', 'mlp.up_proj'):
                key = f'model.layers.{L}.{nm}.weight'
                m = w.info['tensors'][key]
                if np.any(w.z[f"i{m['slot']}"] % m['shape'][1] == c):
                    out.append((L, nm))
        return out

    def writers(c):
        out = []
        for L in range(24):
            for nm in ('self_attn.o_proj', 'mlp.down_proj'):
                key = f'model.layers.{L}.{nm}.weight'
                m = w.info['tensors'][key]
                if np.any(w.z[f"i{m['slot']}"] // m['shape'][1] == c):
                    out.append((L, nm))
        return out
    assert readers(D_) == [], readers(D_)
    assert writers(D_) == [(23, 'mlp.down_proj')]
    for c in KINDS:
        assert max(L for L, _ in readers(c)) <= 3, (c, readers(c))
        assert writers(c) == [(23, 'mlp.down_proj')], writers(c)
    for c in [B.ISBYTE[0]] + list(range(B.PHASE[0], B.PHASE[0] + 4)):
        assert writers(c) == [], (c, writers(c))
    # ---- (4) L23 units -----------------------------------------------------------------------
    g, up, d = w.L(23, 'mlp.gate_proj'), w.L(23, 'mlp.up_proj'), w.L(23, 'mlp.down_proj')
    dunits = np.nonzero(d[D_])[0].tolist()
    vunits = sorted(set(np.nonzero(d[list(KINDS)])[1].tolist()))
    lanes = sorted(set(np.nonzero(g[dunits + vunits])[1].tolist()) | set(np.nonzero(up[dunits + vunits])[1].tolist()))
    msel = {B.MSEL[0] + o: o for o in (24, 26, 33)}
    opl = {B.OPB[0] + o: o for o in (30, 31, 32, 33)}
    assert set(lanes) <= {ONE} | set(msel) | set(opl), lanes
    boosts = {(24, 33), (26, 33), (33, 31)} if a.mode == 'neural' else {(33, o) for o in (30, 31, 32, 33)}
    free = [c for c in lanes if c != ONE]
    worst = 0.0
    for combo in range(1 << len(free)):
        val = {ONE: 1.0}
        for k_, c in enumerate(free):
            val[c] = float((combo >> k_) & 1)
        row = [msel[c] for c in free if c in msel and val[c]]
        ops = [opl[c] for c in free if c in opl and val[c]]
        if len(row) > 1 or len(ops) > 1:
            continue                                         # MSEL and the op lanes are one-hots
        n_boost = sum(1 for r in row for o in ops if (r, o) in boosts)
        want = -12.0 + 24.0 * n_boost
        lo = hi = 0.0
        for u in dunits:
            gl = sum(g[u, c] * (val[c] - math.copysign(TAU, g[u, c]) * (c != ONE)) for c in np.nonzero(g[u])[0])
            gh = sum(g[u, c] * (val[c] + math.copysign(TAU, g[u, c]) * (c != ONE)) for c in np.nonzero(g[u])[0])
            uu = sum(up[u, c] * val[c] for c in np.nonzero(up[u])[0])
            outs = [silu(z) * uu * d[D_, u] for z in (gl, gh)]
            lo += min(outs); hi += max(outs)
        err = max(abs(lo - want), abs(hi - want))
        worst = max(worst, err)
        if err > EPS:
            print(f'PROOF_RESULT: REFUTED D write {lo:.3f}..{hi:.3f} want {want} at row {row} ops {ops}'); sys.exit(1)
    for c in KINDS:
        tot = sum(silu(sum(g[u, cc] * (1.0 if cc == ONE else 0.0) for cc in np.nonzero(g[u])[0])) * up[u, ONE] * d[c, u]
                  for u in vunits)
        assert abs(tot + 24.0) < 1e-3, (c, tot)
    summary = (f"mode={a.mode} sha {w.sha[:16]}: base v2 entries all kept; {notes['new_entries']} new entries in "
               f"{notes['changed_tensors']} tensors, all in the documented places; special/input embeddings exact; "
               f"D unread, kind lanes read only at L0-L3, ISBYTE/PHASE never written; L23 D write within "
               f"{worst:.2e} of -12/+12 over every one-hot assignment (+-{TAU}); kind veto -24")
    if a.full:
        print('PROOF_RESULT: PROVEN ' + summary); sys.exit(0)
    print('PROOF_RESULT: INCONCLUSIVE (no --full) ' + summary); sys.exit(2)


if __name__ == '__main__':
    main()
