"""Lower bound on the smallest duplicate gap that prove_memcam can certify, for ANY recency.

Statement (proof-model impossibility, docs/REBUILD_05B_V3.md section 4).  In prove_memcam's
model an exact hit and a one-nibble mismatch are both store-class keys, so their non-content
score is the same function f(delta) of the relative offset, whatever weights the non-content
lanes carry.  Each key's content term is only known to lie in nominal +- pert, with
pert(pq, pk) = G^2 (Esum[pq] + Esum[pk] + sum_n E_n[pq] E_n[pk]) >= 2 G^2 min_p Esum[p] =: P.
A certificate (wrong-row mass W < 1/4, hence each single wrong row below the target by more
than 8 ln 4 logits) at query position 32,767 needs:

  (a) age a vs a mismatch at offset 1:  f(1) - f(a) < Cg - 2P - 8 ln 4,  Cg = (1 - cos pi/8) G^2
  (b) gap g at age a:                   f(a) - f(a+g) > 2P + 8 ln 4

Chaining (b) from a = 1 for k = floor(32766 / g) steps and closing with (a) at age 1 + k g:
  k (2P + 8 ln 4) + 2P + 8 ln 4 < Cg.
Any g violating this cannot be certified together with (a) at every age, for any f.  The
script reads G and E from the real dump (both tiers) and prints the smallest admissible g.

  python analysis/rebuild_05b_v3/dupgap_bound.py --weights DUMP [--expect-sha SHA]
"""
import argparse, hashlib, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'proof_05b_memread'))
import prove_memcam as P  # noqa: E402
from memread_lib import W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--expect-sha', default=None)
a = ap.parse_args()
sha = hashlib.sha256(open(os.path.join(a.weights, 'weights.npz'), 'rb').read()).hexdigest()
if a.expect_sha and sha != a.expect_sha:
    print('PROOF_RESULT: INCONCLUSIVE dump sha mismatch'); sys.exit(1)
w = W(a.weights)
S = P.structure(w)
A = dict(P.ASSUMPTIONS)
E, Ecomp, _ = P.spline_eps(w, S, A)
G2 = S['G'] ** 2
Cg = (1 - math.cos(math.pi / 8)) * G2
H = 32767
out = dict(sha=sha[:12], G=S['G'], content_gap_logits=Cg)
for tier, e in (('robust', E), ('real', Ecomp * (1 + A['E_RAW']) + A['E_RAW'])):
    Pm = 2 * G2 * float(e.sum(1).min())
    step = 2 * Pm + 8 * math.log(4)
    g = 1
    while (H - 1) // g * step + step >= Cg:
        g += 1
    out[tier] = dict(P_logits=Pm, per_step_logits=step, smallest_certifiable_gap=g,
                     gap11_feasible=((H - 1) // 11 * step + step < Cg))
print(json.dumps(out, indent=1))
print('PROOF_RESULT: PROVEN ' + json.dumps(dict(
    sha=sha[:12], real_min_gap=out['real']['smallest_certifiable_gap'],
    robust_min_gap=out['robust']['smallest_certifiable_gap'],
    statement='no recency f(delta) lets prove_memcam certify (a) at every age <= 32767 together with (b) at a gap below these')))
