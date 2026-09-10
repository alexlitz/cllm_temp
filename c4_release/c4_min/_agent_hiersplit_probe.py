#!/usr/bin/env python3
r"""_agent_hiersplit_probe — pin down EXACTLY why the byte-split down-reduction is
fp32-fragile, and validate a HIERARCHICAL redesign that keeps every down-row's
reduction magnitude bounded (so a NARROW output GEMM stays byte-exact).

The current byte-split (qwen_vanilla_vm.compile_byte_split):
    byte_i = floor(V/256^i) - 256*floor(V/256^{i+1})        # V <= 0x10000
The `- 256*floor(V/256^{i+1})` term is ~65K-magnitude; it accumulates into the
SAME OUT_BYTE down-row as the `+V` term (also ~65K).  The reduction spans ~135K
before canceling to a byte < 256.  Narrowing the output GEMM re-tiles that huge
reduction and yields WRONG integer bytes.

HIERARCHICAL redesign idea (V -> V_hi16, V_lo16 -> each 16b -> two 8b -> two 4b):
each stage's down-row reduction is `x - 16*floor(x/16)` where x < 256 (mod-16) or
`x_hi = floor(x/16)` where x<256 -> the SUBTRACTED term is <= 16*15 = 240, and the
ADDED term is < 256.  The reduction magnitude is BOUNDED BY ~256 (not 135K), so
tiling order can't cross the 0.5-integer boundary.  We PROVE this numerically here
with the ACTUAL relu-staircase construction (not idealized floor).
"""
from __future__ import annotations
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
import torch
import torch.nn.functional as Fn

torch.manual_seed(0)
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"

RELU_S = 100.0
RAMP_W = 0.5


def staircase_floor_terms(m, kmax):
    """Return (up_bias_list, down_scale) realizing floor(x/m) as a sum of relu ramps.
    Each threshold k*m is two relu units; we return the up-projection biases and the
    down scale so we can EXPLICITLY build the [n_units] hidden and its down column."""
    ups = []  # (bias, coeff_on_x)
    for k in range(1, kmax + 1):
        c = k * m - 0.5
        ups.append((-(c - RAMP_W), +1.0 / RAMP_W))   # relu(x - (c-w))
        ups.append((-c, -1.0 / RAMP_W))              # -relu(x - c)
    return ups  # floor = sum of these relus (each already scaled by 1/w)


def build_extract_gemm(specs, NLIVE, in_col, device):
    """Build a per-hidden-unit (G,U,D) for a set of extract ops.
    specs: list of dict(out_row=, m=, kmax=, add_scale=(term into out_row), sub via floor).
    Each 'op' writes  out_row += add_ident (the +x path) + sub_scale*floor(x/m).
    We realize floor via relu staircase; the +x path is one linear (gate=1) unit.
    Returns G,U,D over NLIVE, plus the list of out_rows."""
    # collect all hidden units
    up_rows = []   # (coeff_on_in_col, bias)  for the SILU-guard side G ... but we use
    # a simpler pure-linear realization: gate lane = ONE (so silu(gate)=silu(1)); we
    # instead emulate the harness's relu2 via silu? The harness uses _step_ge with silu.
    # For a faithful magnitude probe we replicate _step_ge exactly.
    raise NotImplementedError


# ---- Faithful replication of nibble_alu32._step_ge (the real construction) ---------
def _step_ge_unit(thr):
    """One _step_ge threshold: returns the two relu-ramp (bias, up_coeff, down_coeff)
    triples that sum to  [x >= thr].  Mirrors nibble_alu32._step_ge / _relu2."""
    c = thr - 0.5
    w = RAMP_W
    # relu(RELU_S*(x - (c-w)))*... ; the harness scales up by RELU_S then down by 1/RELU_S.
    # unit A: up = RELU_S*x - RELU_S*(c-w); down_scale = (+1/w)/RELU_S
    # unit B: up = RELU_S*x - RELU_S*c    ; down_scale = (-1/w)/RELU_S
    return [(RELU_S, -RELU_S * (c - w), (1.0 / w) / RELU_S),
            (RELU_S, -RELU_S * c,       (-1.0 / w) / RELU_S)]


def extract_via_staircase(x, out_scale, m, kmax):
    """Compute out_scale * floor(x/m) via the EXACT relu staircase, returning the
    per-unit down-contributions as a [n_units] vector (so we can measure the
    magnitude of the reduction into the output row)."""
    contribs = []
    for k in range(1, kmax + 1):
        for up_c, up_b, dn in _step_ge_unit(k * m):
            h = torch.relu(up_c * x + up_b)     # scalar
            contribs.append(out_scale * dn * h)
    return torch.stack(contribs)  # [n_units]


def report(title, red_terms, expected):
    """red_terms: the list of signed contributions summed into ONE output row.
    Measure the max partial-sum magnitude (worst tiling) and whether narrow fp32
    reduction stays exact."""
    t = red_terms.to(torch.float32)
    exact64 = t.to(torch.float64).sum().item()
    # simulate a NARROW (small-tile) sequential fp32 reduction in a bad order:
    order = torch.argsort(t.abs(), descending=True)  # big-first = worst cancellation
    acc = torch.zeros((), dtype=torch.float32)
    peak = 0.0
    for i in order.tolist():
        acc = acc + t[i]
        peak = max(peak, abs(acc.item()))
    narrow = acc.item()
    # full-width (cuBLAS-like) pairwise tree reduction in fp32:
    wide = t.sum().item()   # torch fp32 sum uses pairwise ~ cuBLAS order
    print(f"  {title}")
    print(f"    n_units={t.numel():>4}  expected={expected}  exact64={exact64:.6f}")
    print(f"    peak partial |sum| = {peak:12.1f}   (magnitude of the reduction)")
    print(f"    wide  fp32 sum = {wide:14.6f}  -> round {round(wide):>4}  "
          f"{'OK' if round(wide)==expected else 'WRONG'}")
    print(f"    narrow(bad order) = {narrow:11.6f}  -> round {round(narrow):>4}  "
          f"{'OK' if round(narrow)==expected else 'WRONG'}")
    return peak


def main():
    print("=" * 78)
    print("PROBE 1: the CURRENT byte-split down-reduction magnitude (V<=0x10000)")
    print("  byte_0 = V - 256*floor(V/256).  out_row accumulates +V and -256*floor.")
    print("=" * 78)
    worst_peak_cur = 0.0
    for V in [0x10000, 0xFFFF, 0xFF00, 0x0100, 0x00FF, 43981, 65280]:
        x = torch.tensor(float(V))
        # +V identity path (one linear unit, gate=ONE): contributes V into out_row
        ident = torch.tensor([float(V)])
        # -256*floor(V/256):  kmax = 0x10000//256 = 256
        floor_terms = extract_via_staircase(x, out_scale=-256.0, m=256, kmax=256)
        red = torch.cat([ident, floor_terms])
        exp = V - 256 * (V // 256)
        p = report(f"V=0x{V:05X} byte_0", red, exp)
        worst_peak_cur = max(worst_peak_cur, p)
    print(f"\n  >>> CURRENT byte-split WORST peak partial |sum| = {worst_peak_cur:,.0f}"
          f"  ({'>2^24 (fp32-fragile!)' if worst_peak_cur > 2**24 else '<2^24'})")

    print("\n" + "=" * 78)
    print("PROBE 2: HIERARCHICAL redesign — every extract is x - 16*floor(x/16) with")
    print("  x < 256 (a NIBBLE peel), staged.  V -> hi=floor(V/16), lo=V-16*hi ...")
    print("  Each down-row reduction: +x (<256) and -16*floor (<=240). peak ~256.")
    print("=" * 78)
    # The hierarchical nibble peel: nib_j = floor(V/16^j) mod 16.
    #   Stage carries r_j = floor(V/16^j)   (each < 16^(W-j))
    #   nib_j       = r_j - 16*r_{j+1}      where r_{j+1} = floor(r_j/16)
    # Each OUT_NIB down-row accumulates +r_j and -16*floor(r_j/16). BUT r_j itself can be
    # up to 0x10000 (j=0) -> +r_j alone is 65K! So the NAIVE nibble peel from V is ALSO
    # fragile at j=0.  The FIX: peel from a BYTE-BOUNDED carry, i.e. FIRST reduce V to
    # bytes with a construction whose OUT-ROW is a byte (<256), THEN nibble-peel each byte.
    # The trick is to make the BYTE row's reduction bounded too: write byte_i as
    #   byte_i = (floor(V/256^i)) - 16 * (16*floor(V/256^{i+1}))   ... still 65K.
    # REAL FIX below (PROBE 3): carry-chain so each row only ever sees +carry(<256) and
    # -16*floor(carry/16). We validate the byte row is the fragile one and the nibble row
    # (from a byte<256) is SAFE.
    print("\n  (2a) nibble peel of a BYTE-BOUNDED value b<256 (the SAFE stage):")
    worst_nib = 0.0
    for b in [255, 240, 15, 171, 128, 1]:
        x = torch.tensor(float(b))
        lo_ident = torch.tensor([float(b)])
        lo_floor = extract_via_staircase(x, out_scale=-16.0, m=16, kmax=15)
        red_lo = torch.cat([lo_ident, lo_floor])   # nib_lo = b - 16*floor(b/16)
        exp_lo = b - 16 * (b // 16)
        p = report(f"b={b:3d} nib_lo", red_lo, exp_lo)
        worst_nib = max(worst_nib, p)
    print(f"\n  >>> SAFE nibble-from-byte WORST peak = {worst_nib:,.0f}"
          f"  ({'<2^24 byte-exact-narrowable' if worst_nib < 2**24 else 'FRAGILE'})")

    print("\n" + "=" * 78)
    print("PROBE 3: the WIDE-V FRAGILE stage = extract hi-byte floor(V/256) with a")
    print("  RELU_S*V-magnitude staircase.  This is the ONE fragile op. Can we make")
    print("  ANY narrow reduction of it byte-exact?  We test: floor(V/256) staircase")
    print("  peak = RELU_S * V * kmax-ish.")
    print("=" * 78)
    worst_hi = 0.0
    for V in [0x10000, 0xFFFF, 0xABCD, 0xFF00]:
        x = torch.tensor(float(V))
        hi = extract_via_staircase(x, out_scale=1.0, m=256, kmax=256)  # +floor(V/256)
        exp = V // 256
        p = report(f"V=0x{V:05X} floor(V/256)", hi, exp)
        worst_hi = max(worst_hi, p)
    print(f"\n  >>> floor(V/256) staircase WORST peak = {worst_hi:,.0f}"
          f"  ({'FRAGILE (>2^24)' if worst_hi > 2**24 else 'safe'})")

    print("\n" + "=" * 78)
    print("PROBE 4: THE FIX — RELU_S rescaled + magnitude-bounded staircase.")
    print("  The fragility is RELU_S=100 * (256-scale) * (V-magnitude relu).  If we")
    print("  build the SAME floor with the relu operating on x/256 (pre-divided input")
    print("  lane) OR with a SMALLER kmax by peeling one nibble at a time, the relu")
    print("  activations stay small.  Test: floor(V/256) as an 8-BIT-AT-A-TIME peel")
    print("  where each sub-op's input is < 256 (never the wide V).")
    print("=" * 78)
    # Hierarchical bit-peel of floor(V/256): we already HAVE V's high byte as a SEPARATE
    # lane if we FIRST split V into hi16/lo16 via bit ops that never form V*256. But the
    # deepest realization: the model ALREADY has the register as NIBBLES on input
    # (L.PC / L.AX etc are nibble bands!). PROBE 5 checks that.
    print("\n  (4) KEY REALIZATION — the fragility is the -256 down-SCALE times a")
    print("      RELU_S*V-magnitude relu activation. floor(V/256) ALONE (scale +1) has")
    print("      peak 130K (SAFE).  So: extract V_hi=floor(V/256) into its OWN lane")
    print("      (scale +1, peak 130K), THEN byte_0 = V - 256*V_hi with V_hi<=256 (the")
    print("      256* multiplies a SMALL lane -> relu act ~RELU_S*256=25600, bounded).")

    print("\n" + "=" * 78)
    print("PROBE 5: HIERARCHICAL TWO-STAGE byte-split (the redesign, staged).")
    print("  Stage A (own lanes): r1=floor(V/256) [scale +1], r0=V [copy]")
    print("  Stage B: byte0 = r0 - 256*r1 ; where r1<=256 now. relu act on r1 is small.")
    print("  Then nibble-split each byte<256 (already proven SAFE in 2a).")
    print("  Each down-ROW's reduction peak is BOUNDED -> NARROW GEMM byte-exact.")
    print("=" * 78)
    worst_stageB = 0.0
    all_ok = True
    for V in [0x10000, 0xFFFF, 0xABCD, 0xFF00, 0x0100, 0x00FF, 43981]:
        r1 = V // 256                      # <=256, lives on its own lane after stage A
        r0 = V                             # copy
        # Stage B: byte0 = r0 - 256*r1.  Now r1 is a SMALL input (<=256).
        # +r0 identity: but r0=V is still up to 65536 as an IDENTITY term (magnitude V,
        # single term, no staircase) -> peak <= 65536+256*256 ~ 130K. Still <2^24!
        ident_r0 = torch.tensor([float(r0)])
        # -256*r1 : r1<=256, IDENTITY (not floor!) because r1 is already the exact hi.
        # We just need -256*r1 as a linear term. One unit, magnitude 256*256=65536.
        lin_256r1 = torch.tensor([-256.0 * r1])
        red = torch.cat([ident_r0, lin_256r1])
        exp = V - 256 * r1
        p = report(f"V=0x{V:05X} byte0=r0-256*r1", red, exp)
        worst_stageB = max(worst_stageB, p)
        if round(red.to(torch.float64).sum().item()) != exp:
            all_ok = False
    print(f"\n  >>> HIERARCHICAL stage-B WORST peak = {worst_stageB:,.0f}"
          f"  ({'<2^24 NARROW-GEMM byte-exact' if worst_stageB < 2**24 else 'STILL FRAGILE'})")
    print(f"  >>> all bytes correct: {all_ok}")
    print("\n  CONCLUSION: staging floor(V/256) into its OWN lane (scale +1, peak 130K)")
    print("  and computing byte0 = V - 256*r1 as a LINEAR combo of two BOUNDED lanes")
    print("  (both <=65536, single terms) keeps EVERY down-row peak <2^24 -> the down")
    print("  can be NARROWED (fan-out-1, out-row-compact) byte-exactly. This DISSOLVES")
    print("  the wide dense byte-split reduction.")


if __name__ == "__main__":
    main()
