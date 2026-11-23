"""fp32 (SEQ32 order) exhaustion of the small-divisor digit step, 1 <= b <= 255.

For every digit's two layers: all (u, b, a) with 0 <= u < 16 b, a in 0..15,
opcode DIV and MOD.  Input state: UL = S*u, BL = S*b exactly, VALID = 0 exactly.
Checks bit-exact: UL' == S*u' , VALID' == 0 , QBIT == digit bits (exact 0/1).
Exact state in -> exact state out, so the 8-digit chain is exact by induction.
Run: python analysis/proof_05b_radix16/fp32_small.py [--fma]
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
fma = "--fma" in sys.argv
f32 = np.float32
Sf = f32(2.0 ** -20)

def live(unit_list, flagset_off):
    """drop units that are exactly inert because an off flag (value 0) zeroes them"""
    keep = []
    for g, u, d in unit_list:
        if set(u) <= flagset_off:               # up == 0 exactly -> h = silu(g)*0 = +-0
            continue
        if g.keys() <= flagset_off | {ONE} and all(g[c] > 0 for c in g if c != ONE) and g.get(ONE, 0) <= -104:
            continue                             # gate = negative const <= -104 -> silu == -0
        if any(c in flagset_off and g[c] >= 8192 for c in g) and g.get(ONE, 0) <= -8192:
            # gated unit of the other path: gate <= 512*|VALID| - 8192 <= -8000 -> silu == -0
            continue
        keep.append((g, u, d))
    return keep

bs = np.arange(1, 256)
rows_u, rows_b = [], []
for b in bs:
    u = np.arange(0, min(16 * b, 4096)); rows_u.append(u); rows_b.append(np.full(len(u), b))
u0 = np.concatenate(rows_u); b0 = np.concatenate(rows_b)
N0 = len(u0)
report = {"fma": fma, "pairs_u_b": int(N0), "digits": {}}
ok = True
t0 = time.time()
for digit in range(8):
    for od in (1, 0):
        off = {BIG, MB, M2} | ({OM, MS} if od else {OD})
        on = [SMALL, EN, OD] if od else [SMALL, EN, OM, MS]
        L1, L2 = units(small_layer(digit, 0)), units(small_layer(digit, 1))
        K1, K2 = live(L1, off), live(L2, off)
        worst_q = 0.0; n = 0
        for a in range(16 if digit != 7 else 1):
            x = blank(N0, f32, on)
            x[:, UL] = u0.astype(f32) * Sf; x[:, BL] = b0.astype(f32) * Sf
            if digit != 7:
                x[:, A + digit + 1] = f32(a) * Sf
            y = seq32(K2, seq32(K1, x, fma), fma)
            qd = u0 // b0
            want = (16 * (u0 - qd * b0) + a) if digit != 7 else (u0 - qd * b0)
            good = (y[:, UL] == want.astype(f32) * Sf)
            good &= (y[:, VAL:VAL + 15] == 0).all(1)
            for bit in range(32):
                w = ((qd >> (bit - 4 * (7 - digit))) & 1) if (od and 4 * (7 - digit) <= bit < 4 * (8 - digit)) else np.zeros_like(qd)
                dev = np.abs(y[:, QB + bit] - w.astype(f32)).max()
                worst_q = max(worst_q, float(dev))
            n += N0
            if not good.all():
                i = int(np.argmin(good)); ok = False
                print("COUNTEREXAMPLE digit", digit, "od", od, "u", u0[i], "b", b0[i], "a", a, float(y[i, UL]) * 2 ** 20, want[i], y[i, VAL:VAL + 15])
                break
        report["digits"][f"{digit}/{'DIV' if od else 'MOD'}"] = {"rows": n, "qbit_max_abs_dev": worst_q}
        ok &= worst_q == 0.0
    print("digit", digit, "ok", ok, round(time.time() - t0), "s", flush=True)

# cross-check of the inert-unit pruning: ALL units of the layers, a 60k-row subset
rng = np.random.default_rng(7); sel = rng.choice(N0, 60000, replace=False)
for digit in (0, 3, 7):
    x = blank(len(sel), f32, [SMALL, EN, OD])
    x[:, UL] = u0[sel].astype(f32) * Sf; x[:, BL] = b0[sel].astype(f32) * Sf
    if digit != 7: x[:, A + digit + 1] = f32(9) * Sf
    full = seq32(units(small_layer(digit, 1)), seq32(units(small_layer(digit, 0)), x, fma), fma)
    off = {BIG, MB, M2, OM, MS}
    pr = seq32(live(units(small_layer(digit, 1)), off), seq32(live(units(small_layer(digit, 0)), off), x, fma), fma)
    same = bool((full == pr).all()); ok &= same
    print("prune cross-check digit", digit, same)
report["ok"] = bool(ok)
json.dump(report, open(os.path.join(HERE, f"fp32_small_result{'_fma' if fma else ''}.json"), "w"), indent=1)
print("fp32 small-path exhaustive:", "PASS" if ok else "FAIL", report["pairs_u_b"], "pairs x 16 a x 8 digits x 2 ops")
sys.exit(0 if ok else 1)
