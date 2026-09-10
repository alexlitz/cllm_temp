# fp64 WHOLE-VALUE CPU RUNTIME — head-to-head vs fp32-limb, census < 1000, 30-token frame (task #963)

Three coupled results, in strict priority order. Everything here is **CPU-measured,
B=1, byte-exact** (no lossy approximation). Golden `174ece66` / `e50521f3` /
`1c04c3fd` untouched — every file is under `examples/` (off the model build path).

Reproduce:
```
PYTHONHASHSEED=0 PYTHONPATH=$(pwd) C4_VM_CACHE_DIR=/media/data/c4_fp64_cpu_cache \
  python examples/coreutils_on_minflop_cpu.py --head-to-head --util echo --batch 1   # P1
  python examples/coreutils_on_minflop_cpu.py --head-to-head --util wc   --batch 1   # P1 (DIV/MOD)
  python examples/clever_fp64_whole_runtime.py                                        # P1 byte-exact
  python examples/clever_fp64_machine_census.py --frame                               # P2 + P3
  python examples/clever_fp64_blogspec_alu.py --verify                                # ALU battery
```

---

## What was built

`examples/clever_fp64_whole_runtime.py` — `Fp64WholeFullISAVM`, the fp64
**WHOLE-VALUE** counterpart to the deployed fp32-limb `Fp32LimbFullISAVM`. It reuses
the **same** coreutil driver (stdin/stdout via PRTF/READ, the compiler-ABI I/O
bridge, the O(log U) address-sorted read, the reference gate) and swaps **only the
arithmetic datapath**:

| piece | fp32-limb (deployed) | fp64 whole-value (this) |
|---|---|---|
| 32-bit value | two 16-bit halves `(hi,lo)` | **one fp64 scalar** (2^53 mantissa holds 32-bit exactly) |
| DIV / MOD | 32-round half-limb **long division** | **§653 LOG-SINK** (batched softmax1 reciprocal + §555 MAGIC floor + ±1 refine) |
| MUL | 8-limb radix-256 schoolbook | **§593 direct** 16-bit half-products (each < 2^32 < 2^53 fp64-exact) |
| CAM read | O(log U) address-sorted (half keys) | O(log U) address-sorted (**whole-value** keys) |
| ADD/SUB/bitwise/shift/cmp | lean §591/§574/§597 | lean §591/§593-bit-explosion/§574/§597 |

No `putchar`/`getchar` (PRTF/READ only). Everything else — fetch, one-hot decode,
40-way dispatch commit, calling convention, the I/O syscall boundary — is inherited
unchanged from `FullISACleverVM`.

---

## PRIORITY 1 — is fp64 whole-value the better CPU datapath? (head-to-head)

Per-op = the **FULL integrated VM step**, warm `perf_counter`, B=1. Byte-exact =
register/memory L-inf=0 vs the pure reference **AND** stdout == `gcc -m32 -std=c90`.
Both runtimes run the **identical** compiled bytecode + driver.

| util | DIV/MOD | steps | fp32-limb us/op | fp64-whole us/op | fp64/limb | limb byte-exact | fp64 byte-exact |
|---|---|---|---|---|---|---|---|
| echo | no  | 549  | 23,871 | 1,413 | **0.06x (16.9x faster)** | yes | yes |
| wc   | yes | 2676 | 25,375 | 1,640 | **0.06x (15.5x faster)** | yes | yes |

**Verdict: fp64 whole-value is clearly the better CPU datapath — ~16x faster per-op,
byte-exact on both echo and wc.**
- echo (no DIV): **16.9x faster per-op** (1,413 vs 23,871 us/op), byte-exact both.
- wc (DIV/MOD-heavy): **15.5x faster per-op** (1,640 vs 25,375 us/op), byte-exact both.
- The win is structural: the fp32-limb step computes **every** op's candidate each
  step (even when the live op isn't it), so it pays the **32-round half-limb long
  division** DIV candidate + the 32-bit bit-serial bitwise every step, plus per-half
  carry/borrow on every register/memory transition. The fp64 whole-value step does
  each op's candidate as **one** fp64 scalar operation (fp64 holds 32 bits exactly),
  DIV/MOD is the shallow §653 log-sink reciprocal instead of 32 serial bit-rounds,
  and the bit-explosion bitwise is vectorized (all 32 bits in one tensor op).
- **DIV/MOD story (log-sink vs long-division): the wc ratio (0.06x) is essentially
  the same as echo's** because the fp32-limb pays its 32-round long-division DIV
  candidate on _every_ step regardless of the live op, so the log-sink advantage is
  already priced into every step — wc's genuine DIV/MOD ops (`v/10`, `v%10` per
  output digit) add little on top. The §653 log-sink is ~11 "blocks" (one reciprocal
  sink + MAGIC floor + ±1 refine) vs 32 serial division rounds; that's the per-op
  DIV win, and it's byte-exact (20,000/20,000 and 50,000/50,000 L-inf=0).

Three real bugs in running the inherited `FullISACleverVM` at 32-bit width were found
and fixed in `Fp64WholeFullISAVM` (wc exposed all three; echo did not):
1. **JSR return address** was masked to a BYTE by the parent — truncated the return
   PC for code > 256 instructions. Fixed to full width.
2. **DIV §555 MAGIC floor** left a ±0.5 fp artifact for small `qf` (e.g. `2//10`):
   the batched form kept it as a float where the scalar reference truncates via
   `int()`; fixed by rounding `q` to nearest integer before the ±1 refine.
3. **Signed CMP** — the parent compares the whole-value (unsigned) representation, so
   `-1 (=0xFFFFFFFF) >= 0` was True; fixed to the genuine c4 **signed** 32-bit order
   (matching the fp32-limb `_ge_s32_halves` and the reference).

Generality (not just echo/wc): the head-to-head on 5 more coreutils is byte-exact on
**both** runtimes with the same ~14–18x fp64 per-op win:

| util | DIV/MOD | steps | fp32-limb us/op | fp64-whole us/op | fp64/limb | both byte-exact |
|---|---|---|---|---|---|---|
| rev  | yes | 853  | 24,023 | 1,569 | 0.07x | yes |
| seq  | yes | 639  | 25,377 | 1,420 | 0.06x | yes |
| tr   | no  | 1259 | 26,046 | 1,536 | 0.06x | yes |
| cut  | yes | 1110 | 25,671 | 1,689 | 0.07x | yes |
| head | no  | 618  | 26,794 | 1,878 | 0.07x | yes |

Byte-exact gates (both runtimes): 39-op syscall program L-inf=0; the §653 log-sink
DIV/MOD battery **50,000/50,000** L-inf=0 (incl. powers-of-two, byte-boundary
`0x01FFFFFF`, small divisors); the 11-family ALU battery **33,082/33,082** L-inf=0;
echo/wc + rev/seq/tr/cut/head stdout == gcc AND register/memory L-inf=0.

Honest caveat: this is a **CPU** verdict. On the A5000 GPU the native fp64 matmul
throughput is ~1/32–1/64 of fp32, so the compute-bound neural forward would favor
fp32-limb there — but for these CPU coreutil programs (elementwise/bandwidth-bound,
per-step dominated by the candidate datapath depth), the fp64 whole-value form's
shallower per-op work wins.

---

## PRIORITY 2 — the fp64 machine under 1000 params (all 4 bases)

`examples/clever_fp64_machine_census.py` (reproducible, `--check` self-gates).

| basis | #959 (before) | corrected (measured depths) | < 1000 |
|---|---|---|---|
| distinct | 21 | 21 | yes |
| looped | 479 | **376** | yes |
| **unrolled** | **1,907** | **663** | **yes** |
| positions | 479 | **376** | yes |

The only basis over 1000 was **unrolled (1,907)**. The `looped`/`positions` were
driven to 376 by a **byte-exact** log-key compression, and `unrolled` to **663** by
that compression **plus the depth-convention fix**:

1. **DIV §653 log-key table: 120 rows → 16-value SEED.** The 8×15=120 log-keys are
   `log(16^j·d)`. Since `log(16^j·d) = j·log(16) + log(d)`, the whole table is
   GENERATED from `{log16}` (1) + `log_d[1..15]` (15) = **16 seeds** plus the
   `j·log16` recombine (the §591 adder + j ladder already present). Verified
   **30,000/30,000** divmod byte-exact vs the stored table. div positions 134 → 31.
2. **UNROLLED depth-convention fix (supersedes the earlier "div=1" note).** The old
   unrolled=598 mis-applied the fp32-limb schoolbook/carry depths (mul=20, add=11) to
   the fp64-WHOLE machine, AND left div/bitwise/cmp/shift at the op-family "one reused
   cell = 1" (a MIXED convention). Counting EVERY op's in-model realization layers
   under ONE convention (§593/§591 gate=1, place-value combine=1, mask/floor=1,
   PARALLEL products=1) gives ADD/SUB=2, MUL=4 (direct half-products, NOT schoolbook),
   DIV/MOD=**7** (the DEEPEST op, recip-sink + magic-floor + ±1), BITWISE=3, CMP=2,
   SHIFT=2. div unrolled = 31×7 = **217** (the deepest component). See
   `docs/UNROLLED_FULLISA_SPEC.md §1`.

No change broke byte-exactness (the ALU `--verify` battery stays L-inf=0 at
33,082 cases). **All 4 bases < 1000** (corrected unrolled 663 < 1000).

---

## PRIORITY 3 — the BLOG_SPEC 30-token nibble register frame (kept < 1000)

`examples/clever_fp64_machine_census.py --frame`. The compact fp64 scalar registers
are replaced/augmented by the BLOG_SPEC 30-token frame (per-step nibble-token
emission, 16×4b values; `5·(1+W)+1` tokens/step), the `qwen_vanilla_vm.py` mechanism.
Counted as the shared frame cells (reused per nibble/register, not per-nibble
replicas):

| frame cell | positions |
|---|---|
| emit value→byte→nibble split | 3 |
| emit positional-fetch head | 4 |
| ingest slot-decode (6-bit guard + deposit + reg_of_nib) | 8 |
| read CAM per register (5 regs × 4) | 20 |
| frame markers (5 reg + STEP_END) | 6 |
| nibble→token lm_head (16 ids) | 16 |
| **total** | **57** |

With the 30-token frame **ADDED**, all bases stay under 1000:

| basis | no frame | + 30-tok frame | < 1000 |
|---|---|---|---|
| distinct | 21 | 27 | yes |
| looped | 376 | 433 | yes |
| **unrolled** | 663 | **720** | **yes** |
| positions | 376 | 433 | yes |

The frame costs **57 positions**; the corrected unrolled=663 left **337** headroom on
the binding (unrolled) basis, so the frame FITS comfortably — consistent with the
blogspec's ~800-param whole-machine proof. **No budget blown; the <1000 result is
preserved with the frame on** (corrected unrolled 720 < 1000).

---

## Byte-exact ledger (every stage)

- ALU op battery (11 families): **33,082/33,082** L-inf=0 (`--verify`).
- §653 log-sink DIV/MOD battery: **20,000/20,000** L-inf=0.
- 39-op syscall program: register/memory/stdout/toolcalls L-inf=0, both runtimes.
- echo / wc: register/memory L-inf=0 vs reference AND stdout == gcc, both runtimes.
- Census self-check (`--check`): ALU positions 88, distinct 12, whole unrolled < 1000.
- Golden `174ece66` / `e50521f3` / `1c04c3fd` unchanged (all work under `examples/`).
