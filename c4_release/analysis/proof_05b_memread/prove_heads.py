"""Position-invariance of every fixed-distance / parked attention read of the
0.5B VM (all heads without content-CAM lanes), over ALL relative offsets
0..32767, from the real built weights and the real RoPE tables.

Method (EXH over offsets, conditional on the class table):
  * q/k class vectors are taken from teacher-forced captures (capture_traces.py):
    each distinct (rounded) W_q x / W_k x vector observed is a class, tagged with
    the grid cells (frame kind, offset in the 35-token frame) where it occurs.
  * For a query class at frame offset o, the keys that MUST exist are those of
    its own frame (delta <= o) and the previous frame (o < delta <= o+35); any
    other earlier cell may hold any class observed at that grid offset, and any
    delta beyond the previous frame may also hold any prompt class.
  * score(delta) = sum_j A_j cos(theta_j delta) - B_j sin(theta_j delta) with the
    float32 inv_freq of the stock module, evaluated for every delta; a slack
    covers the float32 cos/sin tables (exhaustive max error per pair), float32
    rounding of the rotation and dot product in ANY summation order, and the
    measured cluster radius.
  * target = the must-exist key with the best guaranteed score; margin = its
    lower bound minus the upper bound of every other admissible key.

  python analysis/proof_05b_memread/prove_heads.py CAPTURE.npz [...] --out report.json
"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from memread_lib import *

T_BOS, T_END, T_SEED, T_HALT = 100256, 100257, 100306, 100307
ATT_LAYERS = [0, 1, 2, 3, 4, 5, 6, 23]
M_REQ = 32.0          # nats: 32768 competitors * exp(-32) < 2^-24
VAL_TOL = 1e-3        # a key whose head output is below this is a "zero" (park) key


def row_cells(ids, nprompt):
    """grid cell per row: (kind, offset, frame).  kind 0 BOS, 1 PROG slot,
    2 SEED token, 3 seed frame, 4 generated frame, 5 HALT."""
    n = len(ids)
    kind = np.zeros(n, int); off = np.zeros(n, int); frame = np.zeros(n, int)
    p = np.arange(n)
    seed0 = nprompt - 35
    prog = (p >= 1) & (p < seed0 - 1)
    kind[prog] = 1; off[prog] = (p[prog] - 1) % 8
    kind[seed0 - 1] = 2
    s = (p >= seed0) & (p < nprompt); kind[s] = 3; off[s] = p[s] - seed0
    g = p >= nprompt; kind[g] = 4; off[g] = (p[g] - nprompt) % 35; frame[g] = (p[g] - nprompt) // 35 + 1
    kind[ids == T_HALT] = 5
    return kind, off, frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--weights", default="/tmp/p2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    w = W(args.weights)
    names = w.colnames()
    delta_tab = table_error(w)
    d = np.arange(NPOS, dtype=np.float64)
    cosT, sinT = {}, {}
    # ---- gather rows -------------------------------------------------------
    X = {L: [] for L in ATT_LAYERS}
    KIND, OFF, FRAME, IDS, TRACE = [], [], [], [], []
    cols = None
    ntr = 0
    for path in args.captures:
        z = np.load(path)
        if cols is None:
            cols = {L: z[f"cols_L{L}"] for L in ATT_LAYERS}
        for key in z["names"]:
            ids = z[f"{key}_ids"]; npr = int(z[f"{key}_nprompt"][0])
            k_, o_, f_ = row_cells(ids, npr)
            KIND.append(k_); OFF.append(o_); FRAME.append(f_); IDS.append(ids)
            TRACE.append(np.full(len(ids), ntr)); ntr += 1
            for L in ATT_LAYERS:
                assert np.array_equal(z[f"cols_L{L}"], cols[L])
                X[L].append(z[f"{key}_x{L}"])
    KIND, OFF, FRAME, IDS = map(np.concatenate, (KIND, OFF, FRAME, IDS))
    X = {L: np.concatenate(v).astype(np.float64) for L, v in X.items()}
    is_park_tok = (IDS == T_BOS) | (IDS == T_END)
    report = dict(rows=int(len(IDS)), traces=ntr, m_req_nats=M_REQ, heads=[], table_error={int(j): float(delta_tab[j]) for j in range(32)})
    worst_live, worst_park, min_dbos = None, None, None
    fails = []
    for L in ATT_LAYERS:
        x = X[L]; c = cols[L]
        assert (x[:, list(c).index(0)] == 1.0).all(), "ONE lane not exactly 1 (RMSNorm not identity)"
        for h in range(14):
            Qh = w.rows(L, "q_proj", h * 64, h * 64 + 64)
            if not Qh.any():
                continue
            g = h // 7
            Kg = w.rows(L, "k_proj", g * 64, g * 64 + 64)
            pairs = np.nonzero((np.abs(Qh[:HALF]).sum(1) + np.abs(Qh[HALF:]).sum(1)) > 0)[0]
            if (pairs >= 24).any():
                continue                      # content CAM heads: prove_fetch / prove_memcam
            lanes = np.concatenate([pairs, pairs + HALF])
            assert not np.abs(Qh[:, [i for i in range(896) if i not in set(c)]]).any()
            q = x @ Qh[lanes][:, c].T          # [rows, 2*len(pairs)]
            k = x @ Kg[lanes][:, c].T
            np_ = len(pairs)
            for j in pairs:
                if j not in cosT:
                    cosT[j] = np.cos(w.inv_freq[j] * d); sinT[j] = np.sin(w.inv_freq[j] * d)
            # ---- key classes: (k vector, "head output is zero" flag) ----------
            Vg = w.rows(L, "v_proj", g * 64, g * 64 + 64)
            oi, ov = w.sparse(L, "o_proj")
            so = (oi[:, 1] >= h * 64) & (oi[:, 1] < h * 64 + 64)
            Oh = np.zeros((896, 64)); Oh[oi[so, 0], oi[so, 1] - h * 64] = ov[so]
            vo = (x @ Vg[:, c].T) @ Oh.T                       # head output if this row is attended alone
            vzero = np.abs(vo).max(1) <= VAL_TOL
            kr = np.concatenate([np.round(k, 2), vzero[:, None]], 1)
            ku, kinv = np.unique(kr, axis=0, return_inverse=True)
            kinv = kinv.ravel()
            nk = len(ku)
            krep = np.stack([k[kinv == i].mean(0) for i in range(nk)])
            krad = np.array([np.abs(k[kinv == i] - krep[i]).max() for i in range(nk)])
            kzero = ku[:, -1] > 0.5
            kbos = np.array([(IDS[kinv == i] == T_BOS).all() for i in range(nk)])
            grid = [[set() for _ in range(35)] for _ in range(2)]     # 0: seed frame, 1: generated
            prompt_cls = set()
            for i in range(nk):
                s = kinv == i
                for o in np.unique(OFF[s & (KIND == 3)]): grid[0][o].add(i)
                for o in np.unique(OFF[s & (KIND == 4)]): grid[1][o].add(i)
                if (s & (KIND <= 2)).any(): prompt_cls.add(i)
            # ---- query classes (generated-frame rows) ------------------------
            gen = KIND == 4
            qr_ = np.round(q[gen], 2)
            qu, qinv = np.unique(qr_, axis=0, return_inverse=True)
            qinv = qinv.ravel()
            gidx = np.nonzero(gen)[0]
            head_rec = dict(layer=L, head=h, pairs=[int(j) for j in pairs], key_classes=int(nk), query_classes=int(len(qu)), cases=0,
                            max_zero_key_output=float(np.abs(vo[vzero]).max()) if vzero.any() else 0.0,
                            min_live_margin_nats=None, min_park_margin_nats=None, first_frame_bos_reach=None,
                            bos_only_park_reach=None, bos_only_zero_crossing=None)
            for qc in range(len(qu)):
                rows_q = gidx[qinv == qc]
                qrep = q[rows_q].mean(0); qrad = np.abs(q[rows_q] - qrep).max()
                qa = np.abs(qrep[:np_]) + np.abs(qrep[np_:]) + 2 * qrad
                lb = np.empty((nk, NPOS)); ub = np.empty((nk, NPOS)); mid = np.empty((nk, NPOS))
                for i in range(nk):
                    A = qrep[:np_] * krep[i][:np_] + qrep[np_:] * krep[i][np_:]
                    B = qrep[np_:] * krep[i][:np_] - qrep[:np_] * krep[i][np_:]
                    s = np.zeros(NPOS)
                    for jj, j in enumerate(pairs):
                        if A[jj] or B[jj]:
                            s += A[jj] * cosT[j] - B[jj] * sinT[j]
                    ka = np.abs(krep[i][:np_]) + np.abs(krep[i][np_:]) + 2 * krad[i]
                    slack = float((qa * ka * (4.004 * delta_tab[pairs] + 32 * U32)).sum()
                                  + 2 * (qrad * ka).sum() + 2 * (krad[i] * qa).sum())
                    lb[i] = s - slack; ub[i] = s + slack; mid[i] = s
                bos = [i for i in range(nk) if kbos[i]]
                for o in np.unique(OFF[rows_q]):
                    for first in sorted(set((FRAME[rows_q][OFF[rows_q] == o] == 1).tolist())):
                        comp = np.full(NPOS, -np.inf)       # ub of admissible keys per delta
                        comp_nz = np.full(NPOS, -np.inf)    # same, keys with non-zero head output only
                        cell_cls = {}
                        def admit(i, dd):
                            comp[dd] = np.maximum(comp[dd], ub[i][dd])
                            if not kzero[i]:
                                comp_nz[dd] = np.maximum(comp_nz[dd], ub[i][dd])
                        for r in range(35):
                            dsel = np.arange((o - r) % 35, NPOS, 35)
                            for kindg in (0, 1):
                                for i in grid[kindg][r]:
                                    if first:      # own frame generated, previous = seed frame, nothing else on the grid
                                        dd = dsel[dsel <= o] if kindg == 1 else dsel[(dsel > o) & (dsel <= o + 35)]
                                    else:          # the seed frame can only be beyond the previous frame
                                        dd = dsel if kindg == 1 else dsel[dsel > o + 35]
                                    admit(i, dd)
                                    for dv in dd[dd <= o + 35]:
                                        cell_cls.setdefault(int(dv), []).append(i)
                        far = np.arange(o + 36, NPOS)
                        for i in prompt_cls:
                            admit(i, far)
                        cert_lb = np.full(o + 36, -np.inf)
                        for dv, cl in cell_cls.items():
                            cert_lb[dv] = min(lb[i][dv] for i in cl)
                        ds = int(np.argmax(cert_lb)); tl = cert_lb[ds]
                        # park-type: the head's nominal output here is zero
                        zc_lb = max((cert_lb[dv] for dv, cl in cell_cls.items() if all(kzero[i] for i in cl)), default=-np.inf)
                        nz_cert = max((max(ub[i][dv] for i in cl if not kzero[i]) for dv, cl in cell_cls.items()
                                       if any(not kzero[i] for i in cl)), default=-np.inf)
                        park = all(kzero[i] for i in cell_cls[ds])
                        head_rec["cases"] += 1
                        info = dict(query_offset=int(o), first_frame=bool(first), target_delta=ds, query_rows=int(len(rows_q)))
                        if park:
                            cmax = comp_nz.max(); cd = int(comp_nz.argmax())
                            margin = (zc_lb - cmax) / 8.0
                        elif first and bos and kzero[bos[0]] and zc_lb == -np.inf and False:
                            margin = None
                        else:
                            c2 = comp.copy(); c2[ds] = -np.inf
                            cmax = c2.max(); cd = int(c2.argmax())
                            margin = (tl - cmax) / 8.0
                        info["competitor_delta"] = cd
                        if first and bos and kzero[bos[0]]:
                            # frame 1 has no END behind it: a zero-output read must be carried by BOS at an
                            # unknown distance D (= prompt length + o).  reach = largest D for which BOS(D') wins
                            # by M_REQ over every non-zero-output key for all D' <= D, or the live target wins
                            # by M_REQ over BOS(D') -- whichever the non-first analysis says is the nominal read.
                            cnz = comp_nz.max()
                            if park or nz_cert < cnz or True:
                                pass
                            if park:
                                ok = np.maximum(zc_lb, lb[bos[0]]) - cnz >= 8 * M_REQ
                            else:
                                ok = tl - np.maximum(cmax, ub[bos[0]]) >= 8 * M_REQ
                            ok[:o + 36] = True
                            reach = int(np.argmin(ok)) - 1 if not ok.all() else NPOS - 1
                            if head_rec["first_frame_bos_reach"] is None or reach < head_rec["first_frame_bos_reach"]:
                                head_rec["first_frame_bos_reach"] = reach
                            if park:
                                continue           # the margin for frame 1 is the reach statement
                        keyname = "min_park_margin_nats" if park else "min_live_margin_nats"
                        if head_rec[keyname] is None or margin < head_rec[keyname][0]:
                            head_rec[keyname] = [float(margin), info]
                        if margin < M_REQ:
                            fails.append(dict(layer=L, head=h, park=bool(park), margin_nats=float(margin), **info))
                        if park and not first and bos:
                            # counterfactual: the pre-END-park build (BOS the only park key)
                            okm = lb[bos[0]] - comp_nz.max() >= 8 * M_REQ
                            reach = int(np.argmin(okm)) - 1 if not okm.all() else NPOS - 1
                            zc = int(np.argmax(mid[bos[0]] <= comp_nz.max())) if (mid[bos[0]] <= comp_nz.max()).any() else None
                            if head_rec["bos_only_park_reach"] is None or reach < head_rec["bos_only_park_reach"]:
                                head_rec["bos_only_park_reach"] = reach; head_rec["bos_only_zero_crossing"] = zc
            report["heads"].append(head_rec)
            print(json.dumps(head_rec), flush=True)
    report["failures"] = fails
    lm = [h["min_live_margin_nats"][0] for h in report["heads"] if h["min_live_margin_nats"]]
    pm = [h["min_park_margin_nats"][0] for h in report["heads"] if h["min_park_margin_nats"]]
    fr = [h["first_frame_bos_reach"] for h in report["heads"] if h["first_frame_bos_reach"] is not None]
    br = [h["bos_only_park_reach"] for h in report["heads"] if h["bos_only_park_reach"] is not None]
    report["summary"] = dict(heads=len(report["heads"]), cases=sum(h["cases"] for h in report["heads"]),
                             min_live_margin_nats=min(lm) if lm else None, min_park_margin_nats=min(pm) if pm else None,
                             min_first_frame_bos_reach=min(fr) if fr else None,
                             min_bos_only_park_reach=min(br) if br else None,
                             bos_only_zero_crossings=sorted(set(h["bos_only_zero_crossing"] for h in report["heads"] if h["bos_only_zero_crossing"] is not None)),
                             max_zero_key_output=max(h["max_zero_key_output"] for h in report["heads"]),
                             failures=len(fails))
    print(json.dumps(report["summary"], indent=1))
    json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
