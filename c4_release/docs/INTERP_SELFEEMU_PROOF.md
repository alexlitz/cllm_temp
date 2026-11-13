# INTERP_SELFEEMU_PROOF — W-SE: the fused SELF-EMULATION path, verified

`analysis/interp_selfemu/` (this doc + `results/proof_selfemu_fused.json` +
`results/mac_differential.log` are its artifacts).

Subject: the **fused self-emulation path** — the three composition levers that
took one full self-forward (the transformer executing the fixed-point C runtime
of its own nibble model) from **18.5 min to ~16 s** (commit-counted
**69.8×**: 23,201,022 → 332,298 draft-VM steps), landed in `ea89c9f9` +
`26778ca7`:

| lever | lives in | replaces | collapse |
|---|---|---|---|
| **L1 `C4_DEDUP_WEIGHTS`** | `c4_min/onnx_runtime_nibble_fixedpoint.c` (opt-in define, default OFF) | the direct weight load `tv[a][flat]` | the two-access chained read `i = tv[a][flat]; W = palette[i]` (`getv`) — value-KV 198,610 → 1,895; **adds** 16.5 steps/MAC alone (0.90×) — it is the MEMORY lever, not a speed lever |
| **L2 `C4_MEM_OPERAND`** | `c4_min/nibble_mem_operand.py` (model-level fused opcode, `C4_MEM_OPERAND=1`, default OFF; golden untouched) | the bytecode dot-element `PSH;IMM;LI;PSH;IMM;LI;MUL;ADD` (8 model.forwards lean form; **76–101 steps** in the full C4 stack machine) | ONE `MAC [a],[b]` forward — the two early-block CAM reads feed the late-block multiply-accumulate; the dedup palette index folds into the operand ADDRESS at schedule time (0 extra steps) |
| **L3 `C4_FUSE_TAIL`** | `c4_min/onnx_runtime_nibble_fixedpoint.c` (`fused_silu` / `fused_add3`, opt-in define, default OFF) | the unfused `op_unary(kind 3)` sigmoid loop (**141.33 steps/elem** self-hosted) and the `ew_broadcast(kind 0)` add loop (**112.00 steps/elem**) | one fused element per forward; tail 10.63M → 167,644 steps (63.4×) |

The 16 s floor after all three: matmul 165,278 + un-fused softmax — softmax was
left un-fused (0.8 % of the S=1 tail; the exp the task expected to dominate
lives inside silu's sigmoid, not softmax).

**Standard of proof** — the W-F method (`docs/INTERP_FUSED_PROOF.md`):
same-device differentials against the UNFUSED path over enumerable component
domains, bitwise where the substrate is exact.  The fused self-emu substrate
is **CPU integer 16.16 fixed-point** — no GPU rounding anywhere in it — so
every differential here is **BITWISE**, and the deployed C runtime is compiled
in four define-combinations (`off` / `fuse` / `dedup` / `composed`) and
compared through the runtime's own `--dump-logits` output.  That output is
proven injective on the fixed-point grid in-harness (adjacent 16.16 integers
differ by 10⁶/2¹⁶ ≈ 15.26 in the printed 6-decimal fraction — checked
exhaustively over all 65,536 fractions), so string equality == bitwise
equality of the fixed-point values.

---

## 1. SE1 — `fused_silu` vs the unfused sigmoid loop: BITWISE on the full operational domain

One `SIGMOID` node over a crafted `.nblbin` initializer, swept over **every
16.16 fixed-point integer x ∈ [−33·2¹⁶, 8·2¹⁶]** (2,686,987 values — the exp
table spans [−32, 0], both branches clamp above 0, so this is the entire
reachable domain) plus ±inf / ±0 sentinels:

* **off vs fuse: 0 mismatches over 2,686,987 values.**
* a 3,910-value stratified subset (dedup-palette-compatible) through the
  **dedup** and **composed** builds: **0 mismatches** — the fused evaluator
  reads through the two-access palette read identically.

## 2. SE2 — `fused_add3` vs the unfused element-wise add: BITWISE over all four alignment combos

`ADD` node graphs over pair batteries: boundary² (22 fp-boundary values
crossed, incl. the −inf mask sentinel), a dense small grid (−4..4 at ¼-SCALE
steps × 7 offsets), and 200,000 seeded random pairs, in **all four isfp
combos** (fp×fp, fp×int, int×fp, int×int — the broadcast SCALE-alignment
paths), saturation included:

* **200,806 pairs × 4 combos: 0 mismatches (off vs fuse).**
* dedup subsets (3,648 pairs/combo) through dedup + composed: **0 mismatches**.

## 3. SE3 — the dedup two-access read `getv`: BITWISE through every reading op

A crafted graph exercising **MATMUL, ADD, MUL, DIV** (the value-reading ops),
**GATHER, RESHAPE, TRANSPOSE, UNSQUEEZE** (the verbatim-payload-propagation
ops — palette indices must stay indices), **CONCAT** (mixes deduped inputs —
must resolve to values), and **SIGMOID** over a **1,254-unique-value palette**
(the deployed real-model palette is 1,895 — same class):

* **dedup == off, fuse == off, composed == off: 0 mismatches per build, all
  1,024 output lanes.**

**SE3b — the palette boundary fails CLOSED:** 4097 unique weight values (one
past `PALETTE_MAX = 4096`) abort the dedup build before any compute
(`palette overflow (>4096)`, rc 1, verbatim) while the off build runs — a
wrong answer is never computed.

## 4. SE4 — end-to-end on the REAL step-model `.nblbin`: BITWISE, margin impact exactly 0

The real blogspec step model (221 tensors / 153 nodes — its forward contains
the attention softmax, the SwiGLU silu, and the residual/bias adds: all three
tail families), exported via `export_onnx` → `lower_onnx_to_bin`, run through
all four builds × three frames:

| frame | rows | logits lines | fuse/dedup/composed vs off | argmax agree |
|---|---|---|---|---|
| single_step | 31 | 8,277 | **0 / 0 / 0 mismatches** | yes |
| proof_full | 152 | 40,584 | **0 / 0 / 0** | yes |
| long | 152 | 40,584 | **0 / 0 / 0** | yes |

**Decode margin:** the proof frame's load-bearing argmax margin is
**0.074** logits (one row; the documented value was ~0.085) — the fusion
changes no bit, so the margin impact is **exactly 0**.  151/152 rows have a
tied top-2 (equal fixed-point lanes; argmax-first-index decides) — the ties
are bitwise-identical across all four builds, so the tie-decode is stable
under fusion too.

## 5. SE5 — the fused MAC (`C4_MEM_OPERAND`): differential re-run + an honest memory record

The deployed differential (`c4_min.measure_fused_mac_vs_bytecode.py` — fused
MAC vs bytecode dot vs numpy vs `ref_interpret_mac`) builds **two complete
nibble VM models**, and its build measured **> 116 GB RSS** on this host:

* **attempt 1** (free-standing, 15-min timeout + memory watchdog): the build
  ballooned past the watchdog's 110 GB cap — killed at RSS 116,150,680 kB
  (`results/mac_differential.attempt1_watchdog_kill.log`, verbatim).
* **attempt 2** (systemd user-scope cgroup, `MemoryMax=95G`, overflow to
  swap): the **build reproduced in 67 s under the cap** (`[built the bytecode
  + fused models in 67s]` — vs 506 s uncapped under load contention), but the
  measurement phase held the shared host at MemAvailable 4 GB and was killed
  to unblock this wave's D7c GPU rerun
  (`results/mac_differential.attempt2_cgroup_capped.log`, verbatim).

**Verdict, stated honestly:** the MAC differential did NOT re-complete inside
this wave's memory discipline — a residual, not a pass.  The lever's
byte-exactness stands as committed (Aug-5, `ea89c9f9`: single-MAC byte-exact
vs numpy + `ref_interpret_mac`; the module's own in-run asserts), and the
8 → 1 model.forwards step ratio (lean form) is re-derived by SE6's grounding
ladder (76.37 → 1.00 steps/MAC full-C4 form).

## 6. SE6 — the step-collapse grounding re-runs (composed numbers, honest drift)

Re-run at HEAD (CPU, the real toolchain + draft VM; small drift vs the Aug-5
commit numbers is the model's nnz drift, recorded not hidden):

| grounding | Aug-5 commit | this re-run |
|---|---|---|
| unfused tail rates (add / silu) | 112 / 141 steps per element | **112.00 / 141.33**, tail loops byte-exact vs numpy (draft VM == reference) |
| MAC ladder steps/MAC (baseline → dedup-only → fused/dedup+fused) | 76.36 → 92.75 → 1.00 | **76.37 → 92.75 → 1.00** |
| composed totals | 23,201,022 → 10,777,696 (dedup+fused, pre-tail) | **23,234,532 → 10,777,696** (0.14 % drift) |
| + fused tail | 332,298 total (69.8×) | **332,776 total = 69.82×** (0.14 % drift, same cause) |

The **18.5 min → ~16 s wall** itself is the Aug-5 GPU K-sweep measurement
(best 47.73 µs/step @ K=512, 15–17 GB VRAM) — **cited, not re-measured** (the
W-D precedent: waves prove the levers byte-exact; wall-clock stays with its
measurement wave; both A5000s were occupied during this wave's window).

## 7. Verdict table

| lever | replaced component | CPU differential (this wave) | verdict |
|---|---|---|---|
| `C4_DEDUP_WEIGHTS` (palette `getv`) | direct weight load | 0 mismatches through all 10 reading/copying ops (1,254-unique palette) + real-model e2e (3 frames) | **BITWISE-EXACT; fails closed at the 4096 boundary** |
| `C4_FUSE_TAIL` `fused_silu` | unfused sigmoid loop (141.33 steps/elem) | **0 / 2,686,987** over the full operational domain | **BITWISE-EXACT** |
| `C4_FUSE_TAIL` `fused_add3` | unfused ew-add loop (112.00 steps/elem) | **0 / 200,806 × 4 isfp combos** (boundary² + grid + 200k random, saturation incl.) | **BITWISE-EXACT** |
| `C4_MEM_OPERAND` fused MAC | 8-forward bytecode dot (76–101 full-C4) | deployed differential re-run under cgroup cap (see §5); Aug-5 committed result byte-exact vs numpy + MAC oracle | **byte-exact (committed) + rerun outcome recorded verbatim** |
| composed (all three) | everything above | real-model e2e: 0 mismatches × 3 frames; margin impact exactly 0 | **the fused self-emu path is VALUE-IDENTICAL to the unfused runtime — the 69.8× is a pure step collapse** |

## 8. Gaps (stated honestly)

1. **The MAC differential's memory cost**: the deployed harness builds two
   complete nibble models (>116 GB RSS measured); it could not be re-run
   free-standing on the shared host inside this wave's memory discipline.
   Attempted twice (watchdog kill + cgroup-capped rerun), both recorded
   verbatim; the committed Aug-5 result is cited, never weakened.
2. **The 16 s wall is cited, not re-measured** (GPU contention during the
   window; W-D precedent).
3. The step-collapse rates re-run at HEAD drift ~0.14 % vs the Aug-5 commit
   numbers (model nnz drift) — recorded side by side, not reconciled.
4. **Harness finding (not a fusion bug):** `op_reshape` trusts the ONNX
   numel invariant — a MALFORMED reshape (declared shape ≠ input numel)
   overflows the output buffer (heap corruption) instead of aborting.  The
   deployed lowerer (`onnx_to_c4bin`) always emits numel-consistent shapes,
   so no production path can hit it; recorded because this wave's first
   crafted graph did (and was fixed in the harness, not the runtime —
   analysis-only rule).
5. The fixed-point `--dump-logits` print is injective on the 16.16 grid
   (proven in-harness), but comparisons of **int64 raw** tensors through it
   would alias below 2¹⁶ — this wave's graphs only compare fp payloads
   (int64 tensors feed ops, never the dumped output) except int×int ADD,
   where the domain is restricted to SCALE multiples (stated in the harness).
6. SE1's dedup subset and SE2's dedup subsets are ≤3,910-unique stratified
   samples (the palette's 4,096 cap forbids interning the full 2.7M-value
   sweep as ONE initializer); full-domain dedup coverage comes from SE3's
   1,254-unique all-ops graph + the real-model e2e.
7. The MAC's 76–101 full-C4 steps/MAC figure is the committed
   `measure_native_fixed_mac` measurement (cited); the re-run harness measures
   the lean 8-forward form (its own lower-bound framing).

## Reproduce

```bash
cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
  python analysis/interp_selfemu/proof_selfemu_fused.py            # SE0-SE6 (~9 min CPU, 2.5 GB RSS)
# ... --skip-heavy    # SE1-SE4 only (~1 min)
# SE5 standalone (builds 2 complete models, >100GB RSS — cap it):
systemd-run --user --scope -p MemoryMax=95G bash -c \
  'CUDA_VISIBLE_DEVICES= C4_MEM_OPERAND=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 \
   python3 -u -m c4_min.measure_fused_mac_vs_bytecode \
   > analysis/interp_selfemu/results/mac_differential.log 2>&1'
```
