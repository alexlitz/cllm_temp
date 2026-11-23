"""SAMPLED (BATTERY, not proof) SEQ32 run of the whole DIV/MOD FFN chain L2..L23.

Only the div units are evaluated (assumption NI: no other unit / attention head
writes these channels on the op row).  Input = the real L2 encoding (AZB, CMP_STK
= +-1.5 bit patterns, OPB, MID[AX]).  Checks, per pair: the limb state after
every big digit (|UL/S - limb|, |UH/S - limb| <= 1e-3; max and #inexact rows reported --
the limbs are NOT bit-exact in fp32: an off step leak grows x16 per digit), the final quotient
bits (|QBIT - bit| <= 1e-9) for DIV, remainder bits for MOD, VBIT for MOD with b >= 256 (only the big
decoder writes VBIT).
Always prints INCONCLUSIVE (it is sampled).
Run: python chain_sample.py [--n N] [--seed S]
"""
import sys, os, argparse, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20000); ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
f32 = np.float32; Sf = f32(2.0 ** -20); M = (1 << 32) - 1
rng = random.Random(args.seed)
pairs = [(M, 256), (M, 257), (M, M), (0, 256), (M, 65535), (M, 65536), (1 << 31, 1 << 31), (M - 1, M),
         (0x12345678, 0x10101), (0xDEADBEEF, 257), (M, 1), (0, 1), (M, 255), (7, 0), (0, 0), (M, 0)]
for b, qq in ((257, 65535), (65535, 255), (256, 1 << 24 - 1)):
    pairs += [((b * qq + d) & M, b) for d in (-1, 0, 1)]
while len(pairs) < args.n:
    k = rng.choice((8, 9, 12, 16, 17, 24, 31, 32))
    pairs.append((rng.getrandbits(32), max(0, rng.getrandbits(k))))
a = np.array([p[0] for p in pairs], np.uint64); b = np.array([p[1] for p in pairs], np.uint64)
N = len(pairs)
fails = {}; stats = {"N": N}
for od in (1, 0):
    x = State(N, f32); x[:, ONE] = 1; x[:, OD if od else OM] = 1; x[:, U["mid_ax"]] = 1
    for j in range(32):
        x[:, U["AZB"] + j] = np.where((b >> np.uint64(j)) & np.uint64(1), f32(1.5), f32(-1.5))
        x[:, U["CMP_STK"] + j] = np.where((a >> np.uint64(j)) & np.uint64(1), f32(1.5), f32(-1.5))
    big = b >= 256
    bb = np.maximum(b, 1)
    for L in range(2, 24):
        x = seq32(units(L), x)
        if 5 <= L <= 20 and (L - 5) % 3 == 0:          # end of big digit
            d = 2 + (L - 5) // 3
            pre = a >> np.uint64(28 - 4 * d)
            r = pre % bb
            want = r if d == 7 else 16 * r + ((a >> np.uint64(24 - 4 * d)) & np.uint64(15))
            dl = np.abs(x.col(UL).astype(np.float64) * 2 ** 20 - (want & np.uint64(65535)).astype(np.float64))
            dh = np.abs(x.col(UH).astype(np.float64) * 2 ** 20 - (want >> np.uint64(16)).astype(np.float64))
            dmax = np.maximum(dl, dh)
            stats["limb_max_dev_S"] = max(stats.get("limb_max_dev_S", 0.0), float(dmax[big].max()) if big.any() else 0.0)
            stats["limb_inexact_rows"] = stats.get("limb_inexact_rows", 0) + int((big & (dmax > 0)).sum())
            bad = big & (dmax > 1e-3)
            if bad.any():
                fails.setdefault(f"{'DIV' if od else 'MOD'} big limbs digit{d}", []).extend(
                    [(int(a[i]), int(b[i])) for i in np.nonzero(bad)[0][:5]])
    q = np.where(b > 0, a // bb, 0); r = np.where(b > 0, a % bb, 0)
    ref = q if od else r
    for i_bit in range(32):
        w = ((ref >> np.uint64(i_bit)) & np.uint64(1)).astype(np.float64)
        dev = np.abs(x.col(QB + i_bit).astype(np.float64) - w)
        bad = dev > 1e-9
        if bad.any():
            fails.setdefault(f"{'DIV' if od else 'MOD'} result bit {i_bit}", []).extend(
                [(int(a[i]), int(b[i]), float(x.col(QB + i_bit)[i])) for i in np.nonzero(bad)[0][:5]])
    if not od:
        for i_bit in range(8):
            w = 8.0 * ((r >> np.uint64(i_bit)) & np.uint64(1))
            # VBIT (byte-0 copy) is produced only by the big-divisor decoder (lowbyte=True)
            dev = np.where(big, np.abs(x.col(VBIT + i_bit).astype(np.float64) - w), 0.0)
            if (dev > 1e-9).any():
                i = int(np.argmax(dev))
                fails.setdefault(f"MOD VBIT {i_bit}", []).append((int(a[i]), int(b[i]), float(x.col(VBIT + i_bit)[i]), float(w[i])))
print("stats", stats)
print("pairs", N, "big", int(big.sum()), "small", int(((b >= 1) & (b < 256)).sum()), "b=0", int((b == 0).sum()))
for k, v in fails.items():
    print("FAIL", k, v[:5])
print(f"PROOF_RESULT: INCONCLUSIVE sampled BATTERY of {N} pairs x DIV/MOD through the SEQ32 div-unit chain L2-L23: "
      + ("no failure" if not fails else f"{len(fails)} failing checks"))
sys.exit(2)
