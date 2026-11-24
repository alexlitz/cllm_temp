"""Park-lane lemma for every dead-query park of the 0.5B VM (EXH over positions).

From the real weights (sparse dump) and the real fp32 RoPE tables:
 P1 every (layer, kv group) recorded in meta.end_parks has K[lane 21, END] ==
    K[lane 21, BOS] (the END re-anchor), and lane 21 / 53 of K read nothing
    else but BOS / END (and ONE, reported);
 P2 for every query head of that group with a non-zero pair-21 query, the park
    score of the END key at relative offset delta in [1, 35] (one frame) is at
    least (1 - r) of its delta=0 value, r reported -- evaluated with the fp32
    table values at every absolute query position 0..32767 (both positions
    rotated by the real table, so no relative-angle idealisation);
 P3 the pre-END-park (BOS-only) park score q.k(BOS at position 0) evaluated
    with the fp32 tables at every query position 0..32767: first position
    where it is <= 0 (the documented 13,603 zero crossing).

  python analysis/proof_05b_memread/prove_parks.py --weights DIR
"""
import sys, os, json, argparse, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from memread_lib import W, HALF, NPOS

U = 2.0 ** -24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/c4_runs/proof_05b_memread/weights"))
    args = ap.parse_args()
    w = W(args.weights)
    BOS, END, ONE = w.mid("BOS"), w.mid("END"), 0
    C = w.z["cos"].astype(np.float64); S = w.z["sin"].astype(np.float64)   # [pos, 64] fp32 tables
    j = 21
    out = []
    for L, g, gain in w.meta["end_parks"]:
        K = w.rows(L, "k_proj", g * 64, g * 64 + 64)
        assert K[j, BOS] == K[j, END] == np.float32(gain), (L, g, K[j, BOS], K[j, END])
        extra = {int(c) for c in np.nonzero(K[j])[0]} - {BOS, END}
        k_r, k_i = K[j, BOS], K[j + HALF, BOS]
        assert K[j + HALF, END] == k_i
        nh = 14 if L > -1 else 14
        for h in range(g * 7, g * 7 + 7):
            Qh = w.rows(L, "q_proj", h * 64, h * 64 + 64)
            if not (Qh[j].any() or Qh[j + HALF].any()):
                continue
            qcols = sorted(set(np.nonzero(Qh[j])[0]) | set(np.nonzero(Qh[j + HALF])[0]))
            # the park query is the ONE-driven part (dead query); other query columns gate it off
            q_r, q_i = Qh[j, ONE], Qh[j + HALF, ONE]
            p = np.arange(NPOS)
            def rot(vr, vi, pos):
                return vr * C[pos, j] - vi * S[pos, j], vi * C[pos, j + HALF] + vr * S[pos, j + HALF]
            qr, qi = rot(q_r, q_i, p)
            # P3: BOS-only key at position 0
            br, bi = rot(k_r, k_i, np.zeros(NPOS, int))
            bos_score = qr * br + qi * bi
            full = (q_r * k_r + q_i * k_i)
            slack = 8 * U * (abs(q_r) + abs(q_i)) * (abs(k_r) + abs(k_i))
            nonpos = np.nonzero(bos_score <= slack)[0]
            first_bad = int(nonpos[nonpos > 0][0]) if (nonpos > 0).any() else None
            # P2: END key at every delta in [1,35] for every query position
            worst = np.inf
            for dl in range(1, 36):
                pk = np.clip(p - dl, 0, None)
                er, ei = rot(k_r, k_i, pk)
                sc = (qr * er + qi * ei)[dl:]
                worst = min(worst, float(((sc - slack) / full).min()) if full > 0 else np.nan)
            out.append(dict(layer=L, group=g, head=h, gain_k=float(gain), q_one=[float(q_r), float(q_i)],
                            q_other_cols=[int(c) for c in qcols if c != ONE], k_extra_cols=sorted(extra),
                            full_score=float(full), end_park_min_ratio_delta_1_35=worst,
                            bos_only_first_nonpositive_pos=first_bad))
            print(json.dumps(out[-1]), flush=True)
    ok = all(r["end_park_min_ratio_delta_1_35"] > 0.999 for r in out if r["full_score"] > 0)
    fb = sorted({r["bos_only_first_nonpositive_pos"] for r in out if r["full_score"] > 0})
    neg = [r for r in out if r["full_score"] <= 0]
    msg = dict(heads=len(out), end_park_ratio_min=min(r["end_park_min_ratio_delta_1_35"] for r in out if r["full_score"] > 0),
               bos_only_first_nonpositive=fb, nonpositive_full_heads=[(r["layer"], r["head"]) for r in neg])
    if ok:
        print("PROOF_RESULT: PROVEN " + json.dumps(msg))
    else:
        print("PROOF_RESULT: REFUTED " + json.dumps(msg)); sys.exit(1)


if __name__ == "__main__":
    main()
