# Radix-16 vs radix-4096 SERIAL scalar-decode, and the shallowest single-pass full-32-bit divmod at 0.5B width

`divmod_radix_decode_depth.py` SETTLES two things the session kept re-measuring
at 21/41/100:

1. **Does a higher-radix SERIAL running-remainder DECODE of a 32-bit scalar build
   SHALLOWER than the radix-16 (nibble) serial decode, byte-exact?** — settles the
   `aaf32d4e` "higher radix does NOT reduce depth" contradiction.
2. **Is single-pass full-32-bit byte-exact divmod ≤24 layers at 0.5B width**
   (hidden ≤896, inter ≤4864)?

MEASURE-ONLY, memory-safe: every gadget is modelled at the INTEGER level (the exact
value the proven byte-exact SwiGLU emitters compute) plus explicit fp32
relu-argument headroom (`RELU_S·max_arg < 2²⁴`, `RELU_S=200`) — the same discipline
`divmod_mul_correct_audit` / `mul_lookahead` / `div_kb_lookahead` use. NO full-model
densify (peak RSS ≈0.5 GB). DEPTH = constructed critical path (DAG longest chain
over real blocks); every materialised intermediate = a block boundary
(`MUL_LOOKAHEAD.md`). Byte-exact = the constructed datapath vs `nibble_muldivmod`
AND `isa.interpret` over full-32-bit. Golden `174ece66` untouched (off build path).

## PART 1 — the DECODE head-to-head (does higher radix help the DECODE?)

The **#921 decode theorem** forbids only the PARALLEL decode of a low chunk: extracting
`floor(v/16^c) mod 16` of a 32-bit scalar as a periodic sawtooth needs `O(2^32/16^c)`
teeth → unbounded width (the OOM trap). The ONLY bounded-width form is the SERIAL
MSB-first running-remainder peel: keep `rem`, peel the TOP chunk `d = floor(rem/R^c)`
(which is in `[0,R)`, so the staircase is `R−1` teeth = BOUNDED), `rem -= d·R^c`.

| decode | R | serial peels (ceil 32/bits) | nibbles/digit | **DEPTH (fused)** | DEPTH (naive) | byte-exact | outer teeth | fp |
|---|---:|---:|---:|---:|---:|---|---:|---|
| radix-16 (nibble) | 16 | **8** | 1 | **8** | 16 | 30071/30071 | 15 | fp32 |
| radix-4096 | 4096 | **3** | 3 | **5** | 8 | 30071/30071 | 4095 | fp32 |

**VERDICT: higher radix DOES help the DECODE.** radix-4096 = **5 blocks** vs radix-16
= **8 blocks** (−3), byte-exact 30071/30071 both. The 3 outer peels replace 8, at the
cost of a 2-block intra-digit nibble split (each 4096-digit → 3 nibbles for the
8-nibble result). `aaf32d4e`'s "higher radix does NOT reduce depth" was about the SRT
**digit-recurrence** (the per-digit qhat estimate+correction that PRODUCES the
quotient from a runtime divisor) — TRUE there — but WRONG if extrapolated to the final
DECODE, which this file shows shrinks 8→5.

**fp32, not fp64:** the bounded-width construction reads a NORMALISED running
remainder, so the outer top-chunk staircase argument is `R−1 = 4095`, not `rem`
itself: `RELU_S·4095 = 819 000 = 4.88 % of 2²⁴` → **fp32-exact**. (The RAW
un-normalised top-chunk staircase reading `rem` up to `2^32` would be
`RELU_S·2^32 = 8.6e11` → fp64; the construction does not use that form.) The DECODE
is fp32 at both radices.

## PART 2 — the assembled single-pass divmod, byte-exact

Pipeline = 16-bit reciprocal estimate + carry-save verify multiply + signed
carry-save compare (Lever A) + k=1 ±1 correction (Lever B) + residual + radix-4096
serial decode of q→DIV_RES and r→MOD_RES.

**byte-exact 22 994 / 22 994** vs `nibble_muldivmod.divmod32` AND `isa.interpret`
(unsigned), over every brief-named probe (max/3, 0xDEADBEEF/0x1234, q>2¹⁶, b=1,
b=2ᵏ, b≈256, max/max, max/1) + edges + powers-of-two + ~22k randoms.

## PART 3/4 — the per-stage DEPTH ledger + the ≤24 verdict

| stage | blocks | note |
|---|---:|---|
| 1. reciprocal / normalised estimate | 4 | 16-bit reciprocal, chunked mul + normalise |
| 2. verify mul + signed carry-save compare | 8 | Lever A (`divmod_mul_correct_audit`) |
| 3. ±1 correction (k=1, 2-lane) | 2 | Lever B; fits every stock inter |
| 4. residual `r=a−q·b` (canonicalise) | 5 | gp+ks(3)+apply over 8 nibbles |
| 5. DECODE q→DIV_RES, r→MOD_RES (overlap) | 5 | **radix-4096** serial peel (3 outer + 2 inner) |
| 6. finalise write-back | 1 | |
| **TOTAL (radix-4096)** | **25** | **> 24 → knife-edge MISS by ONE block** |
| TOTAL (radix-16 decode) | 28 | the decode lever is worth 3 |

**WIDTH: every block ≤ 0.5B (hidden ≤896, inter ≤4864).** The binding block is the
radix-4096 outer peel at **4095 teeth ≤ 4864** (769 units of headroom). Verify bank
≈706 units, correction 2 lanes, everything else ≪4864.

**fp: fp32 for the DECODE and the verify/compare/correct; the ONE fp64 spot** is the
reciprocal `a·recip >> S` MAC (the product reaches ~2⁴⁸ before the shift; a full
32-bit reciprocal at fp32 mantissa loses low bits). So the single-pass divmod is fp32
except the reciprocal-estimate multiply — which is exactly the datatype boundary
0.5B's real fp32 datapath cares about.

### The ≤24 verdict

**NO — single-pass full-32-bit byte-exact divmod = 25 layers at 0.5B width, ONE block
over 24.** This is a knife-edge, reported honestly (not rounded to "fits").

**The stage that blocks it below 24:** the MOD branch = residual canonicalise (5) +
decode peel. The residual is available in carry-save from verify/correct, but a
base-16 carry chain reaches the top chunk, so the `floor()`-peel MUST see a
canonicalised scalar → the ~5-block canonicalise is irreducible and is the +1. The
true minimum single-pass divmod depth at 0.5B width is **25**.

### Reconciliation with 41 and 100

- **`aaf32d4e` 41:** the OLDER single-step build — chunked-11bit verify multiply (~6)
  + iterative refine correction (~7) + radix-16 nibble decode (8), no reciprocal fast
  path. The two width-for-depth levers (signed carry-save verify+compare 12→8, k=1
  reciprocal 2-lane correction 7→2) cut ~3, and radix-4096 decode cuts the decode 8→5
  ⇒ **41 → 25**.
- **phase-2 100:** the WHOLE-ISA fused build (#921), NOT a single divmod — the lean
  radix-16 whole machine with 7 const/b-only divmod blocks fused into earlier shared
  blocks. One divmod is ~25–41 of that 100; the other ~60–75 is the base
  fetch/decode/execute ISA machinery that stacks AROUND divmod. Different unit.

If the whole ISA were built, this 25-layer divmod is the deepest single op and the
base machinery stacks on top → the whole-ISA depth stays the #921-measured
~100–115, well over 0.5B's 24. DIV alone is 25 > 24.

peak RSS ≈0.5 GB. Golden `174ece66` untouched (off build path).
