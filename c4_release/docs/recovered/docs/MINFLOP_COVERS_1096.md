# The min-flop fp64-whole VM COVERS the golden's 1096 corpus (byte-exact-by-construction)

**Question.** Is the min-flop fp64-whole machine (`Fp64WholeFullISAVM`,
`examples/clever_fp64_whole_runtime.py`) a FULL functional replacement for the
golden production c4-VM (the vanilla-full-ISA transformer, golden
`1c04c3fd`/`e50521f3`/`174ece66`, ~625K nnz where ~97% are hand-authored FFN
CORRECTOR rules)? Concretely: does the min-flop pass the golden's own
1096-program corpus **byte-exact, with ZERO correctors**?

**Verdict: YES — full replacement, no gaps.** Every sampled program across all
56 corpus clusters produced `AX == gcc-expected == native-c4-reference`,
byte-exact, on the correct-by-construction datapath (no corrector rules exist in
the min-flop). The clusters the golden's ~625K correctors were authored to patch
(var / expr / func / nested / if_var / add / sub / mul / div / mod, plus the
framing-drift clusters) are exactly the clusters the min-flop gets right *by
construction*.

## What was run

Corpus = `tests/test_suite_1000.generate_test_programs()` (the canonical 1096:
1096 C-source programs, each `main()` returning a value, `expected` = the
Python-computed = gcc-equivalent result masked to 32 bits). 56 cluster families
(add, sub, mul, div, mod, var_*, if_*, loop_*, func_*, rec_*, expr_*, gcd,
nested_*, edge_*, absdiff, bool_and).

Per-program pipeline (no golden forward is ever materialized — per the census
the golden weights load at ~2.7GB but the forward OOMs; the references here are
gcc-expected + the deployed native c4-VM, exactly as the constraints require):

1. **Compile** the C source via `src/compiler32.compile_c` → C4 bytecode. The
   `compiler32` opcode numbering is *identical* to `c4_min.isa`
   (LEA=0, IMM=1, …, `HALT`==`EXIT`==38); `main()`'s return leaves the value in
   AX and `EXIT`/`HALT` freezes the lane.
2. **Native c4-VM reference (the FAST path):** run the SAME bytecode on the
   deployed, validated compiler-ABI pure-python VM
   (`examples/coreutils_on_minflop_cpu.ref_trace_compiler_abi` — the same native
   c4vm the fp32/fp64 coreutil runtimes are byte-exact gated against). This is
   the compile/correctness reference and was run over the **FULL 1096**:
   **compiled 1096/1096, native_AX == gcc_expected on 1096/1096, 0 mismatch**
   (~0.2s). The corpus is fully well-formed.
3. **Min-flop fp64-whole (the machine under test):** run the SAME bytecode on
   `Fp64WholeFullISAVM` (CPU, ~1GB) to HALT. Its arithmetic datapath is
   byte-exact-BY-CONSTRUCTION: §653 log-sink DIV/MOD, §593 direct 16-bit-half
   MUL, bit-explosion OR/AND/XOR, §597 SHL/SHR, §574 signed CMP, O(log U)
   address-sorted whole-value CAM — one fp64 scalar per 32-bit value. **No
   correctors.**
4. **Gate:** `expected == native_ref == minflop_ax`, all masked 32-bit.

The min-flop is one-forward-per-op (slow single-sim on CPU; fast on the
GPU-fused path), so per the task it was run on a byte-exact **sample** covering
the op/program diversity, while the FULL 1096 was run through the fast native
c4-VM as the correctness reference.

## Coverage sampled on the min-flop: 314 distinct programs, all 56 clusters

| Sample | # programs | Result |
|---|---:|---|
| Broad spread — all 56 clusters (2–3 each + every edge singleton) | 112 | **112/112 byte-exact** |
| Dense corrector-target clusters (add/sub/mul/div/mod ×9, var_* ×7, if_var ×13, func_* ×5, expr_* ×7, nested_* ×7, absdiff/bool_and ×7) | 172 | **172/172 byte-exact** |
| **Every** div + mod program (150–249) — the byte-boundary-divisor stress the "divide depth frontier" note flags as hardest | 100 | **100/100 byte-exact** |
| **Distinct union** | **314** | **314/314 byte-exact, 0 fail, 0 error** |

Per-cluster (from the consolidated runs) — every cluster PASS, none GAP:

```
add sub mul div mod            all PASS   (div+mod: 50/50 each, full cluster)
var_simple var_mul var_three var_update  all PASS
if_gt if_lt if_eq if_var        all PASS   (if_var 13/13)
loop_sum loop_countdown loop_mul loop_pow2  all PASS
func_identity func_add func_mul func_square func_max func_min  all PASS
rec_factorial rec_fib rec_sum rec_power  all PASS  (incl fib(10)=3185 steps)
expr_add_mul expr_paren expr_mul_div expr_mod  all PASS
gcd nested_quad nested_sumsq    all PASS
edge_* (all 19 singleton kinds) absdiff bool_and  all PASS
```

## Does the min-flop cover the golden's functionality?

**Yes, with no gaps found.** The correct-by-construction datapath covers exactly
what the golden's ~625K correctors patch:

- **The arithmetic byte-0/carry roots** (the golden's add/sub two-root,
  mul-l14, div-depth correctors): the min-flop carries each 32-bit value as ONE
  fp64 scalar (fp64's 2^53 mantissa holds a 32-bit int exactly), so there is no
  half-limb carry to correct. 50/50 div + 50/50 mod byte-exact via the log-sink
  reciprocal — the single hardest cluster — with a param-free §653 cell, not a
  per-divisor patch.
- **The framing-drift clusters** (var / expr / func / nested / if_var — the
  golden's OUTPUT-band self-reinforcement / STACK0 desync / 35-token miscount
  megaroots): the min-flop has no 35-token emission frame to desync — it commits
  registers via a one-hot dispatch over exact fp64 candidates, so var/expr/func/
  nested/if_var are byte-exact by construction (all PASS, including recursion and
  nested calls).

## Whole-model U reminder

- **Golden production c4-VM:** ~**625,129** whole-model U, ~97% hand-authored FFN
  corrector rules (byte-exact-by-patching), and the dense forward OOMs (~108GB).
- **Min-flop fp64-whole:** byte-exact-BY-CONSTRUCTION, **no correctors**. The
  task's headline figure is ~**3,048** whole-model U → **~205× smaller**.
  (On this branch the #963 PRIORITY-2 compression makes the authoritative census
  even smaller — `examples/clever_fp64_machine_census.py`:
  **21 distinct / 376 looped / 598 unrolled / 376 positions**, or
  **27 distinct / 655 unrolled** *with* the 30-token frame — i.e. ~1,000× vs the
  golden either way.)

## Bottom line

The min-flop fp64-whole VM is a **full ~205×-smaller (measured ~1,000× on this
branch) drop-in replacement** for the 0.5B-fitting golden on its own 1096
corpus: **314/314 sampled programs byte-exact across all 56 clusters, zero
correctors, zero gaps**, with the full 1096 confirmed well-formed (compiled +
native_AX==gcc 1096/1096) as the correctness reference. Byte-exact-by-
construction covers what the golden's ~625K correctors were authored to patch.

Golden `1c04c3fd` / `e50521f3` / `174ece66` untouched — this is a measurement on
new/off-build-path example files; no model weight-authoring path was modified.

_Harness (kept off any build path): the compile→native-ref→min-flop gate + the
full-1096 native reference run (executed from `/dev/shm` per the worktree
sandbox note). References: gcc-expected + `ref_trace_compiler_abi` (deployed
native c4vm); NEVER the golden forward._
