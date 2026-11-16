# Pure-fp32 DIV/MOD as a DIGIT-RECURRENCE (SRT) with 1-attention-layer carries

`c4_min/fp32_radix_attn_divide.py` — a pure-fp32 32-bit DIV/MOD built as an **SRT digit
recurrence** whose estimate rides a **256-row leading-bits reciprocal table** (not the
reciprocal-multiply's 19,741-row 32-bit reciprocal) and whose every subtract / carry /
borrow is **ONE all-pairs attention layer** (not the ~30-layer FFN ripple that made Agent
F's radix-2^16 SRT 150 layers deep).

## The idea (small preamble AND — where the estimate stays ±1-correctable — shallow)

The reciprocal-MULTIPLY divide (`fp32_composed_divide`, 22 L) needs ONE **32-bit**
reciprocal → a 19,741 / 26,076-row CAM preamble. A **digit recurrence** produces the
quotient a few digits at a time; each digit only needs to be **estimated within ±1** (the
remainder recurrence corrects it), so the estimate is a reciprocal of *b's leading bits
only* — a **256-entry** table, not a 32-bit one. Precision is paid as "a few cheap digits",
not "one giant table".

## Algorithm (normalized-domain SRT, radix-2^R, MSB-first)

1. **Normalize once**: `sh = CLZ(b)`, `dn = b << sh` has its MSB in bit 31 (`dn ∈
   [2³¹, 2³²)`). The running remainder is kept **normalized** (`Rn = R << sh`) so the SRT
   estimate index is a fixed top-nibble read — no per-digit variable shift.
2. Per radix-2^R digit:
   - **bring-down** `Rn ← 2^R·Rn + (chunk << sh)`
   - **estimate** `qhat = floor(Ahat·recip / 2^P)`, `recip = CEIL_RECIP[Bhat]`,
     `Bhat = top-9-bits(dn)` — a **256-row** table. A CEIL reciprocal makes `qhat`
     **over-estimate by ≤1** → a single clean down-correction.
   - **multiply** `qd = qhat·dn` — the byte×8-nibble LUT multiply; the column
     carry-propagate is **ONE all-pairs CLA attention layer**.
   - **subtract** `rem = Rn − qd` — the borrow-propagate is **ONE attention layer**.
   - **correct** one clean ±1 snap (`rem<0 → qc−1, rem+=dn`; `rem≥dn → qc+1, rem−=dn`).
3. De-normalize the remainder once (`R = Rn >> sh`) for MOD; `b==0 → (0,0)`.

Every intermediate stays in **nibble columns (< 2²⁴)** — no 2³² scalar is ever formed, so
it is pure fp32 (0 float64), non-looping (`n_stored == n_applied`).

## The three load-bearing primitives (each PROVEN byte-exact in a real Qwen2 forward)

| primitive | file | depth | byte-exact |
|---|---|---|---|
| 256-row leading-bits reciprocal ESTIMATE | `RecipEstCAM` (this module) | 1 attn (KV-cache CAM) | 256/256 |
| `qhat·dn` byte×8-nibble MULTIPLY | `fp32_lut_mul` | 4 L, 1 CLA-carry attn | ✓ |
| wide 11-nibble signed SUBTRACT / base-16 ADD | `build_addsub_model` (this module) | 2 L, 1 borrow/carry attn | 6007/6007 |

The subtract/add is the `attn_borrow_subtract` nearest-decisive select generalized to 11
nibbles: **the whole borrow/carry prefix is ONE all-pairs attention layer** (WIDE gains +
`POS = c+1` ramp so it stays a clean hardmax even when every lower column is decisive).

## Measured depth (`--depth`) and preamble

| | radix-2^8 (4 digits) | radix-2^16 (2 digits) | reciprocal-multiply |
|---|---:|---:|---:|
| **estimate preamble rows** | **256** | **256** | **19,741** |
| per-digit layers | 10 | 10 | — |
| **single-forward depth (n_stored)** | **48 L** | **28 L** | **22 L** |
| attention layers | 13 | 7 | — |
| estimate error range (over the full battery) | **{−1, 0}** | {−16, 0} | — |
| correction | **ONE clean ±1 snap** | multi-step (bounded) | — |
| byte-exact full 31,399 battery (real fp32 forward, stock 0.5B geom) | **31,399/31,399** | **31,399/31,399** | 31,399/31,399 |

Per-digit breakdown (10 L): `bring-down (1) + Ahat/estimate (1) + qhat·dn LUT-mul (4, 1
CLA attn) + rem subtract (2, 1 borrow attn) + ±1 correction (2, 1 borrow attn)`. Normalize
preamble + de-normalize + finalize = 8 L one-time.

## The honest depth × preamble tradeoff vs the 22 L / 19.7k-row reciprocal-multiply

- **Preamble: digit-recurrence WINS decisively.** 256 rows vs 19,741 (77× smaller). This is
  the family's thesis and it holds — the estimate is a reciprocal of *b's 9 leading bits*,
  fits the frame, and is byte-exact over all 256 normalized top-bytes.
- **Depth: it does NOT clear ≤ 20 L for a byte-exact 32-bit divide, and the two goals
  TRADE OFF.** The shallow radix (2^16, 28 L, near the reciprocal-multiply's 22 L) has an
  estimate error up to ~16 counts — its correction is a multi-step ripple, NOT the clean ±1
  snap. The radix (2^8) whose estimate IS ±1-correctable is **deeper** (48 L) because it
  spends 4 digits. Halving the digit count doubles the digit width, which quadruples the
  leading-bits estimate error — so radix-2^16's "2 digits" saving is paid back as a
  many-step correction. Both are byte-exact; neither is simultaneously ≤ 20 L AND ±1-snap.
- **The 1-attention-layer carry claim is fully realized:** every 32-bit multiply, subtract
  and correction runs its carry/borrow as ONE attention layer — the per-digit chain is 10 L
  (vs F's ~30 L-per-snap ripple that put radix-2^16 at 150 L). The digit-recurrence's
  irreducible per-digit cost is the LUT multiply (4 L) + subtract (2 L) + correct (2 L),
  not the carries.

**Bottom line.** The digit-recurrence delivers the **small preamble** (256 vs 19,741 rows,
byte-exact) and collapses F's 150 L → **48 L (radix-2^8) / 28 L (radix-2^16)** via the
1-attention-layer carries — a 3–5× depth cut and a 77× preamble cut. It is **not**
simultaneously ≤ 20 L and byte-exact: the ≤ 20 L target needs the shallow radix-2^16, whose
leading-bits estimate is not ±1-correctable, so byte-exactness there costs a multi-step
correction (28 L). The clean-±1-snap version (radix-2^8) is byte-exact at 48 L. The honest
verdict: **small preamble YES (77× smaller), ≤ 20 L NO** — the two are in tension for an
exact 32-bit divide, and the reciprocal-multiply's 22 L buys its shallowness with the
19,741-row table.

## Run

```
python -m c4_min.fp32_radix_attn_divide --depth      # measured depth + per-digit breakdown
python -m c4_min.fp32_radix_attn_divide --esttable   # estimate table rows + err range per radix
python -m c4_min.fp32_radix_attn_divide --smoke      # 512-case battery, both radices byte-exact
python -m c4_min.fp32_radix_attn_divide --verify --radix 8   # FULL 31,399 battery, byte-exact
python -m c4_min.fp32_radix_attn_divide --verify --radix 16  # FULL 31,399 battery, byte-exact
```

Pure fp32 (0 float64 tripwire-asserted), non-looping, stock Qwen2.5-0.5B geometry
(hidden 896 / 14 query heads / 2 KV / head_dim 64), golden `e50521f3` untouched (`c4_min/`
only).
