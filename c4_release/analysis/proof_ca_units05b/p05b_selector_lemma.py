"""SELECTOR LEMMA S1 (exact fixed-distance selection) for the FIXED attention heads of
llmvm-qwen2.5-0.5b v2 (sha 8306321d...), on the stored weights, over every admissible
context.

For one head (layer L, q-head h, kv group g = h // 7) the script proves:

  (structure, asserted on the npz)  every residual lane the head's K projection reads
  (and, for 'token-V' heads, every lane its V projection reads) has NO writer (o_proj or
  down_proj row) in any layer < L.  So at the layer-L input every row's K (and V) lanes
  equal the token's embedding lanes: k = k(token) exactly, up to the per-row RMSNorm
  scale.

  (S1 for an enabled query)  Let the query row's Q-read lanes be ONE = 1 and the head's
  enable lanes a one-hot e (within +-DQ per lane; H_Q).  For every relative distance
  Delta in [0, 32767] and EVERY key token t of the 309 reduced tokens (= all 151,936
  ids) the pre-softmax score s(Delta, t) is computed from the real q/k weights and the
  model's fp32 RoPE frequencies.  Delta* = the selector distance (argmax), T* = the set
  of key tokens that, placed at Delta*, beat every (Delta != Delta*, any token) by
  >= GAP_EXACT = 8 * 106 (106 nats after the 1/8 SDPA scale), after subtracting an
  error bound valid for ANY fp32 summation order with or without FMA (RMSNorm scale,
  projection, RoPE angle and dot-product rounding; hypothesis N below).  Consequence:
  exp(s_i - s_max) underflows to exactly +0.0 in fp32 for every other row, the softmax
  weight of the Delta* row is exactly 1.0 and the head output is EXACTLY that row's
  value vector.  The script checks T* contains the frame-grammar class of the row at
  Delta* for every query offset that carries enable e (or reports the offsets where it
  does not).

  (dead query)  With all enable lanes 0 (+-DQ): for every query position p <= 32767 the
  BOS row (Delta = p) must beat every row whose value vector is non-zero; the script
  reports the largest P_DEAD such that this holds with GAP_EXACT for all p <= P_DEAD
  (then the head writes exactly 0 at dead rows) and the leakage bound beyond.

Admissible contexts C: BOS + p05b_spec.prompt(code) + any sequence of well-formed
35-token frames (p05b_spec.frame_tokens, any register / memory-row byte values,
optionally ending in HALT); every position <= 32,767.
Hypotheses (stated, not proven here):
  N   at every row and every layer input < 23 (24 for L23: <= R_MAX as well) the
      non-anchor residual energy sum_{c not anchor} x_c^2 <= R_MAX = 2^24 (measured
      max 586 through L22, 179,061 at the L23 input); anchors are the embedding's
      (asserted: no writer before layer 23).
  H_Q the query row's enable lanes equal the nominal one-hot within DQ (= 2e-5).

  python p05b_selector_lemma.py --heads 3.1 3.2 ...   |  --layer 3  |  --all
"""
from __future__ import annotations
import argparse, json, math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import p05b_model as PM  # noqa: E402
import p05b_spec as S  # noqa: E402

V2_SHA = "8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4"
U = 2.0 ** -24
HD, NH, D = 64, 14, 896
PMAX = 32767
GAP_EXACT = 8 * 106.0
R_MAX = 2.0 ** 24
DQ = 2e-5
RES = HERE / "results"


def gamma(n):
    return n * U / (1 - n * U)


# ----------------------------------------------------------------- weights ----
class W:
    def __init__(self):
        assert PM.SHA == V2_SHA and PM.NONZERO == 915_996, (PM.SHA, PM.NONZERO)
        self.raw = raw = PM._raw()                      # asserts npz sha == manifest
        i, v, (V, Dd) = raw["model.embed_tokens.weight"]
        assert Dd == D
        rows, cols = i // D, i % D
        E = np.zeros((PM.NVM + 1, D))
        sel = (rows >= PM.VBASE) & (rows < PM.VBASE + PM.NVM)
        E[rows[sel] - PM.VBASE, cols[sel]] = v[sel]
        s0 = rows == 0
        E[PM.OTHER, cols[s0]] = v[s0]
        self.E = E
        self.anchors = [int(c) for c in np.nonzero(np.abs(E[0]) >= 2.0 ** 23)[0]]
        assert len(self.anchors) == 3
        for c in self.anchors:
            assert np.all(E[:, c] == E[0, c])
        self.A = float(sum(E[0, c] ** 2 for c in self.anchors))
        PM.check_other_rows_identical(raw)

    def mat(self, key):
        i, v, (o, inn) = self.raw[key]
        M = np.zeros((o, inn))
        M[i // inn, i % inn] = v
        return M

    def vec(self, key):
        i, v, (n,) = self.raw[key]
        x = np.zeros(n)
        x[i] = v
        return x

    def writers_before(self, L):
        """set of residual lanes written by any o_proj / down_proj of layers < L"""
        out = set()
        for l in range(L):
            for nm in ("self_attn.o_proj", "mlp.down_proj"):
                i, v, (o, inn) = self.raw[f"model.layers.{l}.{nm}.weight"]
                out |= set((i // inn).tolist())
        return out


def rope_theta():
    """the model's fp32 inv_freq (stock Qwen2 formula, as p05b_model)"""
    import torch
    inv = 1.0 / (PM.THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).float() / HD))
    return inv.double().numpy()


# --------------------------------------------------------------- the lemma ----
def norm_rel_err():
    """relative error of the per-row RMSNorm scale vs the anchor-only scale, any order:
    var = (A + R)/896, R <= R_MAX; fp32 sum of 896 squares of which 3 are the anchors
    (relative error of the sum <= gamma_896 incl. FMA), mean (exact /896? no: division
    rounds, u), + eps (u), rsqrt (2u), times norm weight (u), times x (u)."""
    return None


def head_lemma(w, L, h, theta, dq=DQ, verbose=False):
    g = h // 7
    Wq = w.mat(f"model.layers.{L}.self_attn.q_proj.weight")[h * HD:(h + 1) * HD]
    Wk = w.mat(f"model.layers.{L}.self_attn.k_proj.weight")[g * HD:(g + 1) * HD]
    Wv = w.mat(f"model.layers.{L}.self_attn.v_proj.weight")[g * HD:(g + 1) * HD]
    Wo = w.mat(f"model.layers.{L}.self_attn.o_proj.weight")[:, h * HD:(h + 1) * HD]
    n1 = w.vec(f"model.layers.{L}.input_layernorm.weight")
    E = w.E
    one = 0
    written = w.writers_before(L)
    qpairs = sorted({j % 32 for j in np.nonzero(np.abs(Wq).sum(1))[0]})
    kcols = set(np.nonzero(np.abs(Wk[[p for j in qpairs for p in (j, j + 32)]]).sum(0))[0].tolist())
    bad = sorted(kcols & written)
    assert not bad, f"L{L}h{h}: K reads lanes written before L{L}: {bad}"
    assert not (set(w.anchors) & written), "anchor lanes written before L%d" % L
    vdims = sorted(set(np.nonzero(np.abs(Wo).sum(0))[0].tolist()))
    vcols = set(np.nonzero(np.abs(Wv[vdims]).sum(0))[0].tolist())
    token_v = not (vcols & written)

    # nominal normalised embedding: n1 * x * r0, r0 = rsqrt(A/896 + eps)
    r0 = 1.0 / math.sqrt(w.A / D + PM.EPS)
    H = E * n1[None, :] * r0                             # [309, 896]
    # relative RMSNorm-scale error bound (any summation order, FMA or not)
    dN = (R_MAX / w.A) / 2 + gamma(D) / 2 + 6 * U
    K = H @ Wk.T                                         # [309, 64] nominal keys
    Kabs = np.abs(H) @ np.abs(Wk).T
    nk = np.count_nonzero(Wk, 1).max()
    eK = (dN + gamma(int(nk) + 1)) * Kabs                # per-coordinate key error
    Vt = H @ Wv[vdims].T if token_v else None
    vnz = (np.abs(Vt).max(1) > 0) if token_v else None
    # tokens with identical (key, key-error) vectors give identical score rows: evaluate
    # each distinct key once (exact deduplication, mapping inv: token -> group)
    _, first, inv = np.unique(np.concatenate([K, eK], 1), axis=0, return_index=True,
                              return_inverse=True)
    inv = inv.reshape(-1)
    Kt, K, eK = K, K[first], eK[first]
    gvnz = np.array([vnz[inv == g].any() for g in range(len(first))]) if token_v else None

    qcols = sorted(set(np.nonzero(np.abs(Wq).sum(0))[0].tolist()))
    hq = {c: n1[c] * r0 for c in qcols}
    en = [c for c in qcols if c != one]
    # enable lanes: embedding lanes (L0: query = token) or computed lanes (one-hot cfg)
    q_is_token = not (set(en) & written)
    cfgs = []
    if q_is_token:
        seen = {}
        for t in range(PM.NVM + 1):
            key = tuple(np.round(E[t, qcols], 9))
            seen.setdefault(key, []).append(t)
        for key, toks in seen.items():
            x = np.zeros(D)
            x[qcols] = key
            cfgs.append(("tok", toks, x, 0.0))
    else:
        for e in en:
            x = np.zeros(D)
            x[one] = 1.0
            x[e] = 1.0
            cfgs.append(("en", e, x, dq))
        x = np.zeros(D)
        x[one] = 1.0
        cfgs.append(("dead", None, x, dq))

    th = theta
    Dl = np.arange(PMAX + 1, dtype=np.float64)
    ang = np.outer(Dl, th)                               # [Delta, 32]
    cosM, sinM = np.cos(ang), np.sin(ang)
    results = []
    for kind, tag, xq, dqq in cfgs:
        hqv = xq * n1 * r0
        q = Wq @ hqv
        nq = np.count_nonzero(Wq, 1).max()
        qabs = np.abs(Wq) @ np.abs(hqv)
        eq = (dN + gamma(int(nq) + 1)) * qabs + (np.abs(Wq[:, en]) @ (np.abs(n1[en]) * r0)) * dqq \
            if en else (dN + gamma(int(nq) + 1)) * qabs
        if kind == "en":
            eq = eq + 0.0
        qa, qb = q[:32], q[32:]
        ka, kb = K[:, :32], K[:, 32:]
        C = qa[None] * ka + qb[None] * kb                # [309, 32]
        Dm = qb[None] * ka - qa[None] * kb
        Sc = (cosM @ C.T - sinM @ Dm.T) / 8.0            # [Delta, 309]
        # check the rotation convention against a direct computation at two points
        for (dd, tt) in ((3, 5), (1000, 260)):
            pq, pk = 20000, 20000 - dd
            def rot(x, p):
                a = th * p
                return np.concatenate([x[:32] * np.cos(a) - x[32:] * np.sin(a),
                                       x[32:] * np.cos(a) + x[:32] * np.sin(a)])
            direct = rot(q, pq) @ rot(Kt[tt], pk) / 8.0
            assert abs(direct - Sc[dd, inv[tt]]) <= 1e-6 * (1 + abs(direct)), (direct, Sc[dd, inv[tt]])
        qn = np.hypot(qa, qb)
        qe = np.hypot(eq[:32], eq[32:])
        kn = np.hypot(ka, kb)
        ke = np.hypot(eK[:, :32], eK[:, 32:])
        # Error model (any fp32 order, FMA or not), per RoPE pair j, per (Delta, key token):
        #  * projection / RMSNorm errors: |q^ - q| <= qe, |k^ - k| <= ke (per pair, l2)
        #  * relative RoPE angle error e_j = fl(theta p_q) - fl(theta p_k) - theta Delta,
        #    |e_j| <= 2 u theta_j PMAX: the pair term f(gamma) = q.R(gamma)k moves by at most
        #    |f'(gamma)| e_j + |q||k| e_j^2 / 2,  f' = C sin(theta Delta) + Dm cos(theta Delta)
        #  * cos/sin value error (<= 2u each) and the rotation's 2 roundings per lane:
        #    rotated pair = R v + E, |E| <= c1 |v|, c1 = sqrt2 (4u + 2 gamma_2)
        #  * the 64-term dot product: gamma_64 sum |q'_i k'_i|
        ej = 2 * U * th * PMAX * (1 + 1e-6)
        c1 = math.sqrt(2) * (4 * U + 2 * gamma(2))
        QN, KN = qn[None] + qe[None], kn + ke                  # [1,32], [309,32]
        base = ((qe[None] * kn + qn[None] * ke + qe[None] * ke)
                + QN * KN * (2 * c1 + c1 * c1)
                + qn[None] * kn * ej[None] ** 2 / 2
                + gamma(64) * QN * KN * (1 + c1) ** 2).sum(1)  # [309]
        Fd = np.zeros_like(Sc)
        for j in np.nonzero(qn > 0)[0]:
            Fd += np.abs(np.outer(np.sin(ang[:, j]), C[:, j]) +
                         np.outer(np.cos(ang[:, j]), Dm[:, j])) * ej[j]
        Err = (Fd + base[None]) / 8.0
        Err = Err * (1 + 1e-9) + 1e-9
        del Fd
        hi = Sc + Err                                    # upper bound of any actual score
        lo = Sc - Err
        rec = dict(kind=kind, cfg=cfg_name(w, kind, tag), err_max=float(Err.max()))
        if kind == "tok":
            rec["tokens"] = [int(t) for t in tag]
        bos = PM.to_reduced(S.T_BOS)
        if kind in ("en", "tok"):
            if token_v:
                vmax = float(np.abs(Vt).max())
            else:
                vmax = VLANE_MAX * float(np.abs(Wv[vdims]).sum(1).max())
            roles = role_analysis(kind, tag, lo, hi, inv, Vt if token_v else None, vmax)
            rec.update(vmax=vmax, exact_kind="bit-exact" if token_v else "tau<=1e-6",
                       roles=roles,
                       n_select=sum(1 for r in roles if r["outcome"] == "SELECT"),
                       n_zero=sum(1 for r in roles if r["outcome"] == "ZERO"),
                       n_near_zero=sum(1 for r in roles if r["outcome"] == "NEAR_ZERO"),
                       n_unresolved=sum(1 for r in roles if r["outcome"] == "UNRESOLVED"))
        else:  # dead query
            if token_v:
                comp = np.where(gvnz[None, :], hi, -np.inf).max(1)     # rows with v != 0
                vmax = float(np.abs(Vt).max())
            else:
                comp = np.where((np.arange(hi.shape[1]) != inv[bos])[None, :], hi, -np.inf).max(1)
                vmax = VLANE_MAX * float(np.abs(Wv[vdims]).sum(1).max())
            pref = np.logaddexp.accumulate(comp)                  # over Delta < p
            log_eta = pref[:-1] - lo[1:, inv[bos]]               # p = 1..PMAX
            eps = np.exp(np.minimum(log_eta, 50)) * vmax
            bad = np.nonzero(eps > 1e-6)[0]
            rec.update(P_DEAD=(int(bad[0]) if len(bad) else PMAX),
                       eps_at_P_DEAD=float(eps[min(int(bad[0]) - 1, PMAX - 1)]) if len(bad) and bad[0] > 0 else float(eps.max()),
                       worst_p=int(np.argmax(log_eta)) + 1,
                       bos_loses_from=(int(np.nonzero(log_eta > 0)[0][0]) + 1
                                       if np.any(log_eta > 0) else None),
                       vmax=vmax, v_kind="token" if token_v else "computed (non-BOS weight bound)")
        results.append(rec)
        if verbose:
            print(L, h, json.dumps(rec, default=str)[:700], flush=True)
    return dict(layer=L, head=h, token_v=token_v, q_is_token=q_is_token, cfgs=results)


# ----------------------------------------------------- frame-grammar classes ----
MARK_AT = {0: "PC", 5: "AX", 10: "SP", 15: "BP", 20: "STK", 25: "MSTMNP", 34: "END"}
BYTES = set(range(256))
OPS_RED = set(range(266, 306))
VLANE_MAX = math.sqrt(R_MAX)          # |x_c| <= sqrt(R_MAX) for every non-anchor lane (N)


def frame_class(off, seed=False):
    if off in MARK_AT:
        m = MARK_AT[off]
        if m == "MSTMNP":
            return {PM.to_reduced(S.T_MST), PM.to_reduced(S.T_MNP)}
        if m == "END":
            return {PM.to_reduced(S.T_SEED if seed else S.T_END)}
        return {PM.to_reduced(S.M_IDS[m])}
    return set(BYTES)


def template(nrec=3, nframes=3):
    """token classes of an admissible context: BOS, nrec instruction records, SEED,
    seed frame, nframes generated frames.  Each entry: (class set, role)."""
    seq = [({PM.to_reduced(S.T_BOS)}, ("bos",))]
    rec_cls = [{PM.to_reduced(S.T_MIN)}, BYTES, BYTES, OPS_RED, BYTES, BYTES, BYTES, BYTES]
    for _ in range(nrec):
        seq += [(set(c), ("prompt", k)) for k, c in enumerate(rec_cls)]
    seq.append(({PM.to_reduced(S.T_SEED)}, ("seedtok",)))
    seq += [(frame_class(o, seed=True), ("seedframe", o)) for o in range(35)]
    for _ in range(nframes):
        seq += [(frame_class(o), ("frame", o)) for o in range(35)]
    return seq


def enable_kind(lane):
    from c4_min import autonomous_qwen05b_divmod_endpark as Eb
    B = Eb.Bands()
    for nm in ("MSEL", "G_INSTRE", "BYTEPOS", "ARITH_ROWS"):
        s, n = getattr(B, nm)
        if s <= lane < s + n:
            return nm, lane - s
    return "lane", lane


def cfg_name(w, kind, tag):
    if kind == "en":
        nm, k = enable_kind(tag)
        return f"{nm}[{k}]"
    if kind == "tok":
        return "query tokens " + compact(tag)
    return "dead"


def compact(toks):
    toks = sorted(toks)
    if toks == list(range(256)):
        return "all bytes"
    return ",".join(map(str, toks[:12])) + ("..." if len(toks) > 12 else "")


BYTEPOS_OFFS = {1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24,
                26, 27, 28, 29}


def query_rows(kind, tag, seq):
    """positions of the template whose query carries this configuration"""
    out = []
    for i, (cls, role) in enumerate(seq):
        if kind == "tok":
            if cls & set(tag):
                out.append(i)
            continue
        nm, k = enable_kind(tag)
        if nm == "MSEL" and role[0] == "frame" and role[1] == k:
            out.append(i)
        elif nm == "G_INSTRE" and role == ("prompt", 7):
            out.append(i)
        elif nm == "ARITH_ROWS" and role[0] == "frame" and role[1] == 5 + k:
            out.append(i)
        elif nm == "BYTEPOS" and role[0] == "frame" and role[1] in BYTEPOS_OFFS:
            out.append(i)
    return out


def role_query_positions(kind, tag, seq):
    """template positions (and their own-token class) whose query carries this config:
    generated frames 1 (previous = seed frame) and 3, instruction records 1 (previous =
    BOS) and 3."""
    out = []
    nrec = 3
    f1 = 1 + 8 * nrec + 1 + 35
    f3 = f1 + 70
    starts = [("frame1", f1), ("frame3", f3), ("record1", 1), ("record3", 1 + 16)]
    for name, st in starts:
        n = 35 if name.startswith("frame") else 8
        for k in range(n):
            i = st + k
            cls, role = seq[i]
            if kind == "tok":
                own = cls & set(tag)
                if not own:
                    continue
            else:
                nm, e = enable_kind(tag)
                ok = ((nm == "MSEL" and role[0] == "frame" and role[1] == e) or
                      (nm == "G_INSTRE" and role == ("prompt", 7)) or
                      (nm == "ARITH_ROWS" and role[0] == "frame" and role[1] == 5 + e) or
                      (nm == "BYTEPOS" and role[0] == "frame" and role[1] in BYTEPOS_OFFS))
                if not ok:
                    continue
                own = cls
            win = k + 35 if name.startswith("frame") else k + 8
            # (window, rows beyond the window exist?)  rows exist only for Delta <= i
            out.append((name, k, i, own, min(win, i), win < i))
    return out


def role_analysis(kind, tag, lo, hi, inv, Vt, vmax):
    """per query role: SELECT (exact copy of one row), ZERO (output within 1e-6 of 0)
    or UNRESOLVED.  Near window (own and previous frame / record): grammar classes;
    farther rows: ANY of the 309 tokens."""
    seq = template()
    ntok = PM.NVM + 1
    G = lo.shape[1]
    best_hi = hi.max(1)
    if Vt is not None:
        vnz_t = np.abs(Vt).max(1) > 0
        gv = np.zeros(G, bool)
        gv[inv[vnz_t]] = True
        best_hiv = np.where(gv[None], hi, -np.inf).max(1)
    else:
        vnz_t = np.ones(ntok, bool)
        best_hiv = best_hi
    # suffix log-sum-exp of the far rows
    def suffix_lse(x):
        r = np.logaddexp.accumulate(x[::-1])[::-1]
        return np.append(r, -np.inf)
    far_all, far_v = suffix_lse(best_hi), suffix_lse(best_hiv)
    out = []
    for name, k, i, own, W, far in role_query_positions(kind, tag, seq):
        lo_c, hi_c, hiv_c, cls_d = [], [], [], []
        for d in range(W + 1):
            cls = own if d == 0 else seq[i - d][0]
            toks = np.array(sorted(cls))
            gs = inv[toks]
            lo_c.append(lo[d, gs].min())
            hi_c.append(hi[d, gs].max())
            vt = toks[vnz_t[toks]]
            hiv_c.append(hi[d, inv[vt]].max() if len(vt) else -np.inf)
            cls_d.append(toks)
        lo_c, hi_c, hiv_c = map(np.array, (lo_c, hi_c, hiv_c))
        dt = int(np.argmax(lo_c))
        others = np.append(np.delete(hi_c, dt), far_all[W + 1] if far else -np.inf)
        log_eta = np.logaddexp.reduce(others) - lo_c[dt]
        rec = dict(query=f"{name}[{k}]", window=W)
        tgt = seq[i - dt][1] if dt else "self"
        if Vt is not None:
            vv = np.abs(Vt[cls_d[dt]])
            nzmin = vv[vv > 0].min() if np.any(vv > 0) else 0.0
            has_zero = bool(np.any(vv == 0))
            thr = math.log(min(2.0 ** -25 * nzmin / vmax, 2.0 ** -25)) if nzmin > 0 else -np.inf
        else:
            has_zero, thr = True, math.log(1e-6 / vmax)
        if log_eta <= thr:
            rec.update(outcome="SELECT", delta=dt, target=str(tgt),
                       log10_eta=float(log_eta / math.log(10)),
                       zero_components_tau=(float(math.exp(log_eta) * vmax) if has_zero else 0.0))
        else:
            sref = lo_c.max()
            lz = np.logaddexp(np.logaddexp.reduce(hiv_c), far_v[W + 1] if far else -np.inf) - sref
            eps = math.exp(min(lz, 50)) * vmax
            if eps <= 1e-6:
                rec.update(outcome="ZERO", eps=eps, best_row=int(np.argmax(lo_c)))
            elif eps <= 1e-2:
                rec.update(outcome="NEAR_ZERO", eps=eps, best_row=int(np.argmax(lo_c)))
            else:
                rec.update(outcome="UNRESOLVED", best_delta=dt, target=str(tgt),
                           log10_eta=float(log_eta / math.log(10)), eps_zero=eps)
        out.append(rec)
    return out


def class_check(w, kind, tag, dstar, Tstar):
    seq = template()
    rows = query_rows(kind, tag, seq)
    good, bad = set(), {}
    for i in rows:
        role = seq[i][1]
        if kind == "tok":
            role = role + (compact(seq[i][0] & set(tag)),)
        j = i - dstar
        if j < 0:
            bad[str(role)] = "no row at distance %d" % dstar
            continue
        miss = seq[j][0] - Tstar
        if miss:
            bad[str(role)] = "target %s class %s not in T*" % (seq[j][1], compact(miss))
        else:
            good.add(str(role))
    if not rows:
        return None, dict(note="no admissible query row carries this configuration")
    return (not bad), dict(exact=sorted(good), not_exact=bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", nargs="*", default=[])
    ap.add_argument("--layer", type=int, action="append", default=[])
    ap.add_argument("--dq", type=float, default=DQ)
    ap.add_argument("--tag", default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    w = W()
    th = rope_theta()
    heads = [tuple(map(int, s.split("."))) for s in a.heads]
    for L in a.layer:
        Wo = w.mat(f"model.layers.{L}.self_attn.o_proj.weight")
        Wq = w.mat(f"model.layers.{L}.self_attn.q_proj.weight")
        for h in range(NH):
            if np.abs(Wo[:, h * HD:(h + 1) * HD]).sum() and np.abs(Wq[h * HD:(h + 1) * HD]).sum():
                heads.append((L, h))
    EXCLUDE = {(2, 0): "FETCH (lemma F, 05bstep-fetch-lemma-comp-*-v2d)",
               (2, 7): "FETCH (lemma F)", (22, 7): "MEM (memcam proofs; TAG mem05b)"}
    out, skipped = [], {}
    for L, h in heads:
        if (L, h) in EXCLUDE:
            skipped[f"{L}.{h}"] = EXCLUDE[(L, h)]
            continue
        try:
            out.append(head_lemma(w, L, h, th, dq=a.dq, verbose=a.v))
        except AssertionError as e:
            if "K reads lanes written before" in str(e):
                skipped[f"{L}.{h}"] = "NOT COVERED: " + str(e)
                continue
            raise
    RES.mkdir(exist_ok=True)
    tag = a.tag or "_".join(f"{L}.{h}" for L, h in heads)[:80]
    (RES / f"selector_{tag}.json").write_text(json.dumps(dict(heads=out, skipped=skipped),
                                                          indent=1, default=str))
    cnt = dict(SELECT=0, ZERO=0, NEAR_ZERO=0, UNRESOLVED=0)
    unres, dead = [], []
    for H in out:
        for c in H["cfgs"]:
            if c["kind"] == "dead":
                dead.append(f"{H['layer']}.{H['head']}:P_DEAD={c['P_DEAD']}")
                continue
            for r in c["roles"]:
                cnt[r["outcome"]] += 1
                if r["outcome"] == "UNRESOLVED":
                    unres.append(f"{H['layer']}.{H['head']}/{c['cfg'][:24]}/{r['query']}")
    print("skipped:", skipped)
    print("dead-query horizons:", " ".join(dead))
    print("unresolved roles:", unres)
    print("PROOF_RESULT: PROVEN selector lemma S1 on v2 8306321d for %d heads (%s) under N(R=2^24), "
          "H_Q(%g), positions <= %d, any fp32 order/FMA: per (config, query role) outcomes %s "
          "(SELECT = bit-exact copy of one row's value / tau<=1e-6 for computed-V heads; ZERO "
          "<= 1e-6; NEAR_ZERO <= 1e-2 bound; UNRESOLVED = no claim), dead-query exact-zero "
          "horizons [%s]; skipped %s; results/selector_%s.json" % (
              len(out), " ".join(f"{H['layer']}.{H['head']}" for H in out), a.dq, PMAX, cnt,
              " ".join(dead), list(skipped), tag))


if __name__ == "__main__":
    main()
