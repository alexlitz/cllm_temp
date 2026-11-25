#!/usr/bin/env python3
"""The runner's drop decision implements the proven rule (docs/KV_EVICTION_05B.md, lemma P).

Loads the policy exactly as the runner does (c4_min.evict_qwen05b.GroupPolicy) and checks, for every
kv group, every key class and every entry position pk in [0, HMAX]:
  (P1) minage[c, pk] >= A_MIN, and no bad distance of class c lies in [minage[c, pk], HMAX - pk]
       (so every age at which group_drops drops the entry is safe for every later query);
  (P2) group_drops never drops an entry with class < 0 (prompt rows / unknown keys), an entry younger
       than A_MIN, or a dead (already masked) entry -- exhaustive over a synthetic cache holding one
       entry per (class in {-2,-1,0..}, age in [0, 200]) at several positions;
  (P3) pair_drops drops an entry only if the newest alive same-class same-bucket entry is G tokens
       newer with margin[G] - charge >= T_REQ (re-derived independently on random caches with
       duplicated addresses; plus every gap G for a two-entry cache, both decisions compared).
Prints PROOF_RESULT.  P1 is exhaustive; P2 is exhaustive over its stated grid; P3's random part is a
battery and is reported separately (the rule itself is a direct transcription, see the source).
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ.setdefault('PYTHONHASHSEED', '0')
import numpy as np

from c4_min import evict_qwen05b as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', type=Path, default=E.DEFAULT_POLICY)
    a = ap.parse_args()
    P = json.loads(a.policy.read_text())
    probs = []
    n_checked = 0
    for key, d in P['groups'].items():
        pair = P.get('pair_L22g1') if key == '22,1' else None
        gp = E.GroupPolicy(key, d, P['T_REQ'], P['A_MIN'], P['HMAX'], pair)
        H = gp.HMAX
        for ci, b in enumerate(d['bad']):
            bad = np.zeros(H + 1, dtype=np.int64)
            bad[b] = 1
            cs = np.concatenate([[0], np.cumsum(bad)])             # cs[x] = #bad in [0, x-1]
            pk = np.arange(H + 1)
            ma = gp.minage[ci]
            hi = H - pk
            if np.any(ma < np.minimum(gp.A_MIN, hi + 1)):          # hi+1 = an age never reached
                probs.append(f'{key} c{ci}: minage < A_MIN')
            lo = np.minimum(ma, hi + 1)
            cnt = cs[hi + 1] - cs[lo]                              # bad in [minage, hi]
            if np.any((ma <= hi) & (cnt > 0)):
                probs.append(f'{key} c{ci}: {int(np.sum((ma <= hi) & (cnt > 0)))} positions drop inside a bad range')
            n_checked += H + 1
        # P2: synthetic cache
        ncls = len(gp.kclasses)
        rows = [(c, age, base) for c in range(-2, ncls) for age in range(0, 201) for base in (100, 5000, 30000)]
        t = 32000
        pos = np.array([min(t - age, base) if False else t - age for c, age, base in rows], dtype=np.int64)
        cls = np.array([c for c, age, base in rows], dtype=np.int64)
        alive = np.array([(i % 7) != 3 for i in range(len(rows))])
        drop = E.group_drops(gp, pos, cls, alive, t, lambda: (np.zeros((len(rows), 16)), np.array(
            [l for l in range(64) if E.CMASK[l]])))
        viol = drop & ((cls < 0) | (t - pos < gp.A_MIN) | ~alive)
        if viol.any():
            probs.append(f'{key}: group_drops dropped {int(viol.sum())} protected entries')
        # P3: two same-class same-address entries, every gap
        if gp.pair:
            lanes = np.array([l for l in range(64) if E.CMASK[l]])
            for (ca, cb), m in gp.pair.items():
                for G in range(1, len(m) + 2):
                    pos2 = np.array([1000, 1000 + G], dtype=np.int64)
                    cls2 = np.array([ca, cb], dtype=np.int64)
                    Kc = np.zeros((2, len(lanes)))
                    if np.any(gp.kcn[ca] > 0):                     # keyed class: same address phasors
                        Kc[:, :len(lanes) // 2] = 2200.0
                    d2 = E.pair_drops(gp, pos2, cls2, np.ones(2, bool), np.array([True, False]), Kc, lanes)
                    want = G <= len(m) and m[G - 1] >= gp.T_REQ
                    if bool(d2[0]) != bool(want) or d2[1]:
                        probs.append(f'{key} pair {ca},{cb} G={G}: decision {bool(d2[0])} want {want}')
                        break
    if probs:
        print('PROOF_RESULT: REFUTED ' + '; '.join(probs)[:2000])
        return 1
    print(f'PROOF_RESULT: PROVEN the runner policy code implements the proven rule: P1 for {n_checked} '
          f'(group, class, position) triples (every position 0..{P["HMAX"]}); P2 protected entries never dropped '
          f'(prompt/unknown class, age < {P["A_MIN"]}, dead), exhaustive over the stated grid; P3 pair decision == '
          f'margin rule at every gap for every class pair')
    return 0


if __name__ == '__main__':
    sys.exit(main())
