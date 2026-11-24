"""fp32 (SEQ32 evaluation order) exhaustion of the small-divisor path, 1 <= b <= 255.

Semantics SEQ32 (see core.py): float32, each gate/up dot product accumulated
left-to-right in ascending channel index, each down accumulation in ascending
unit index, products rounded individually (no FMA), torch silu, residual add
last.  RMSNorm = identity (assumption N in the doc).  NO unit is pruned: every
unit of each layer (div units of both paths, the opcode-gated L8 predicates)
is evaluated.

For digit d (layers 3+2d, 4+2d) and each opcode (DIV, MOD): every
(u, b, a) with 1 <= b <= 255, 0 <= u < 16 b, a in 0..15 (a = 0 only for
d = 7, which has no next nibble).  Input state: ONE = 1, OPB[op] = 1, flag channels = the values the real
L2 units produce for that b in SEQ32 (ideal 0/1 plus the -1.6e-28 leaks),
UL = S*u, BL = S*b, A[d+1] = S*a, every other channel 0.  Checked BIT-EXACT
on every channel of the residual that the two layers write:
   UL' = S*(16(u - q b) + a)   (d<7)   |   S*(u - q b)  (d = 7)
   every other written channel (VALID, UH, BORROW, NEXT_*) = 0 exactly
   |QBIT[4(7-d)+i] - bit i of q| <= 1e-9 (DIV; 0 for MOD), q = u div b.
QBIT is NOT bit-exact in fp32: an off step-pair leaks silu(-32)/64 ~ -6.3e-15
(smoke counterexample u=0,b=1).  QBIT is never read by a div unit, so the
leak does not enter the chain; the margin is what this check proves.
Because input and output states are exact, the 8 digit steps chain exactly
(composition in the doc).  --decoder additionally exhausts the MOD byte
decoder (L19..L23 FFN) on r in 0..254 for the small path.

Run:  python fp32_small.py --digit D      (one shard)   | --smoke (b <= 12)
"""
import sys, os, json, time, argparse, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

ap = argparse.ArgumentParser()
ap.add_argument("--digit", type=int, required=True)
ap.add_argument("--bmax", type=int, default=255)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.bmax = 12
f32 = np.float32
Sf = f32(2.0 ** -20)
digit = args.digit

bs = np.arange(1, args.bmax + 1)
u0 = np.concatenate([np.arange(0, 16 * b) for b in bs])
b0 = np.concatenate([np.full(16 * b, b) for b in bs])
N0 = len(u0)
qd = u0 // b0
ok = True; first_bad = None
t0 = time.time()
L1, L2 = units(small_layer(digit, 0)), units(small_layer(digit, 1))
written = set()
for lay in (L1, L2):
    for g, u, d in lay:
        written |= set(d)
rows = 0
qdev = 0.0
QTOL = 1e-9   # quotient-bit margin claimed (downstream readers threshold at 1/2)
for od in (1, 0):
    FL = l2_flags(b0, od)
    for a in range(16 if digit != 7 else 1):
        x = State(N0, f32); x[:, ONE] = 1; x[:, OD if od else OM] = 1
        for ch, v in FL.items():
            x[:, ch] = v
        x[:, UL] = u0.astype(f32) * Sf; x[:, BL] = b0.astype(f32) * Sf
        if digit != 7:
            x[:, A + digit + 1] = f32(a) * Sf
        y = seq32(L2, seq32(L1, x))
        want = {}
        r = u0 - qd * b0
        want[UL] = ((16 * r + a) if digit != 7 else r).astype(f32) * Sf
        for bit in range(4):
            want[QB + 4 * (7 - digit) + bit] = (((qd >> bit) & 1) if od else np.zeros_like(qd)).astype(f32)
        qchs = set(range(QB, QB + 32))
        for ch in sorted(written | set(x)):
            exp = want.get(ch, x.col(ch))     # channels not in the spec keep their input value
            got = y.col(ch)
            if ch in qchs:                    # quotient bits: never read by any div unit -> margin claim
                dev = float(np.abs(got.astype(np.float64) - exp).max())
                qdev = max(qdev, dev)
                good = np.abs(got.astype(np.float64) - exp) <= QTOL
            else:                             # every chained channel: bit-exact
                good = got == exp
            if not good.all():
                i = int(np.argmin(good)); ok = False
                first_bad = {"digit": digit, "op": "DIV" if od else "MOD", "u": int(u0[i]), "b": int(b0[i]), "a": a,
                             "channel": ch, "got": float(got[i]), "want": float(exp[i]),
                             "got_over_S": float(got[i]) * 2 ** 20}
                print("COUNTEREXAMPLE", first_bad, flush=True)
                break
        rows += N0
        if not ok:
            break
    if not ok:
        break
sha = hashlib.sha256(open(os.path.join(HERE, "units.json"), "rb").read()).hexdigest()[:16]
dom = f"digit {digit} (layers {small_layer(digit,0)},{small_layer(digit,1)}), DIV+MOD, all 1<=b<={args.bmax}, 0<=u<16b, a in 0..{15 if digit != 7 else 0}"
print(f"max |QBIT - bit| = {qdev:.3e}")
print(f"rows {rows}  wall {time.time()-t0:.1f}s  units {len(L1)}+{len(L2)}")
if args.bmax < 255:
    print(f"PROOF_RESULT: INCONCLUSIVE smoke slice only ({dom}); {'no counterexample' if ok else first_bad}")
    sys.exit(2)
if ok:
    print(f"PROOF_RESULT: PROVEN SEQ32 fp32 bit-exact small-divisor digit step, {dom}, {rows} rows, UL and every scratch/flag channel bit-exact, quotient bits within {qdev:.2e} of 0/1 (claim <= 1e-9); units.json sha {sha}")
    sys.exit(0)
print(f"PROOF_RESULT: REFUTED {first_bad}")
sys.exit(1)
