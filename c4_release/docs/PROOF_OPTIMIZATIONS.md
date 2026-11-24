# PROOF_OPTIMIZATIONS — equivalence of every speed-up used on the three canonical models

*[draft — AI-written, pending review]*

Branch `proof/optimizations` (worktree `.claude/worktrees/proof-optimizations`, off `minflop-canonical`
`8889f499`). Scripts and results: `c4_release/analysis/proof_optimizations/`. Queue verdicts:
`~/c4_runs/proof_queue/done/<id>.json`. A cell says **PROVEN** only when a queue verdict says PROVEN.

Scope: every acceleration used to run `llmvm-fp64`, `llmvm-fp32` and `llmvm-qwen2.5-0.5b` faster,
inventoried from FEATURE_MATRIX ("Acceleration: …" rows), SPECDECODE_E2E_THROUGHPUT.md,
VARIANTS_INDEX.md and the branch `perf/canonical-fastpaths` (lean 0.5B runner
`c4_min/fast_qwen05b.py`, pinned here as the byte-identical snapshot of `49bb6372`,
`vendor/fast_qwen05b_49bb6372.py`, sha `b470686b…`). **Not covered here, owned by other agents:**
speculate-and-verify control logic, the tier-2 lane core (DeviceLog, the CUDA-graph shift/reciprocal
copies) and own-forward (`proof/fastpath-soundness`), and context compaction (`proof/05b-compaction`).
They are cited, not redone.

Each equivalence is stated against the plain path: the shipped `step()` for the min-param
machines; for the 0.5B model, the stock Qwen2 forward on the stored weights with one forward per
emitted token (`run_ar`).

## 0. Summary table

Legend: **PROVEN** (method, domain, queue id) · **QUEUED** · **BATTERY** · **UNSOUND**
(counterexample) · **N/A** (reason) · *cited* (proved by another agent, id given).

| optimization | llmvm-fp64 | llmvm-fp32 | llmvm-qwen2.5-0.5b |
|---|---|---|---|
| **O1** memory read: sorted/dict CAM instead of the attention CAM cell | **QUEUED** `opt-camread-fp64-N5` (Z3 + EXH; passed in-session at N=4: 15,080 reads, plus aliasing, 0 mismatches; negative control REFUTED as expected) | **QUEUED** `opt-camread-fp32-N5` (same; passed in-session at N=3) | N/A. Memory reads are attention over emitted MEM rows. No host lookup is used (`proof/05b-memory-read-path` owns that head) |
| **O1′** the same cell read as a *literal* softmax over the stored weights | **UNSOUND as a description**: a duplicate address averages old and new values (5,7 → 6); a miss returns a wrong row's value (5, not 0). Latest-wins and the zero-fill come from the cell's code (argmax-last, score == 8 gate), not from its 10 weights | same cell file | N/A |
| **O2** lock-step lane batching of the shipped `step()` | **UNSOUND** with I/O: `opt-minparam-lockstep-io-cex` REFUTED (counterexample in §2: lane 1 at PRTF ends with AX 0, serial gives 2) | **UNSOUND** by the same code (`fp32_limb.py:421` reads lane 0's op only). Code reading only; not run | — |
| **O2′** lane batching in the tier-2 core / spec harness | *cited* `proof/fastpath-soundness` S3 (`fastpath-lane-refines`) | *cited* (fp32 adapter BATTERY there) | — |
| **O3** lane batching, 0.5B lane runner (`LaneStepper`): no cross-lane leakage | N/A | N/A | **PROVEN** (op-trace lane-axis check, fail-closed; B=3 and 5; eager and graph-mode op sequences; `opt-05b-lane-separation`). One cross-lane **shape** dependence in eager mode: the attention length Tm = max_b t_b + 1. Equality with B=1 decoding: see O5 |
| **O4** sparse / non-zero-support execution (dropped heads, units, K/V dims, deduplicated vocabulary, stacked q/k/v and gate/up maps) | N/A (hundreds of weights, evaluated directly) | N/A | **PROVEN in exact real arithmetic** (EXH over every head, unit, dim and vocabulary row of the stored weights, `opt-05b-lean-support`, plus Lean+Mathlib lemmas `opt-lean-dedup-argmax`). In fp32 only the summation order, the sign of zero results and the sqrt(1/8) q/k pre-scale differ. Token equality: see O5 |
| **O5** incremental KV-cache decode = full or chunked recompute; and token invariance under lanes and the linear kernel (CSR vs dense) | N/A (no token stream) | N/A | **QUEUED** counterexample search `opt-05b-decodeshape-cpu-{0..7}of8` (CPU, csr+dense, all 88 programs) and `opt-05b-decodeshape-gpu`. In-session smoke on 150 (div) and 875 (mod): 0 disagreements over 9 configurations (BATTERY). Shape invariance is **not a theorem** of the fp32 model: the plain HF path on GPU flips DIV/MOD tokens under chunk 2048 and under batch 4/8 (`perf/vm-specdecode` sweep88, cited). Each shape is trusted only where it was gated |
| **O6** vocabulary dedup in the head (309 of 151,936 rows scored) | N/A | N/A | **PROVEN** (S6 EXH + Lean `dedup_argmax_eq`): equal to the full first-max argmax whenever all generic rows have equal logits. Order-independent once the residual is in the decode box (`05bstep-decode-lemma`, cited) |
| **O7** CUDA graphs | *cited* (`fastpath-recip-shard-*`, R2 shift copy). Replay = eager by capture semantics; BATTERY bitwise | *cited*, same | **ARGUMENT + BATTERY**: the graph-mode op sequence reads no lane value back to the host (O3 trace) and has no host scalar baked in apart from `cap`, which is re-captured on growth. Replay therefore re-executes the traced op sequence on the static buffers. The 88/88 GPU gate is BATTERY |
| **O8** datapath shortcuts (log-sink DIV/MOD for long division, direct MUL for the schoolbook, vectorised bit-explode bitwise for the bit-serial loop, magic fold) | *cited*: `minparam-div64-s0..7` (all v,d), `minparam-units` (U-MUL64, U-BIT64), `gaps-stale-optpasses-fp64pkg` (magic fold, MUL_LEAN, MEM_ORD) | *cited*: `minparam-units` (U-MUL32/U-DIV32/U-BIT32) | N/A |
| **O9** reduced precision (bf16 / fp16) | N/A (needs the 53-bit mantissa) | N/A (needs the 24-bit mantissa) | **UNSOUND**, measured by `perf/canonical-fastpaths`: bf16 4/11, fp16 0/11 battery programs. Opt-in, never a default |
| **O10** step-fold / DRAWPATCH, render fold, megakernel, fused emit, sorted-KV gather on the d3200/nibble variants | N/A. These exist only on variant branches (VARIANTS_INDEX), and FEATURE_MATRIX "model-change folds" is "none" for all three models | N/A | N/A |
| **O11** context compaction / digest-linked segments | *owned elsewhere* | — | *owned* by `proof/05b-compaction` |

## 1. O1 — the min-param CAM read (`cam_read_equiv.py`)

**Objects.** These are imported from the shipped packages, not retyped:
- fp64 `SortedWholeCAMMemory`: a per-lane dict plus a lazily rebuilt sorted key list, read with `bisect`.
- fp32 `HalfLimbCAMMemory`: a sorted key list of 32-bit keys composed from 16-bit halves, read with `torch.searchsorted`.
- `cells.MemoryCAMCell`: the stored-weight attention cell. Its keys are nibble one-hots and its temperature is 40. It takes the **last** row with maximal score, gated on score == 8. The file is byte-identical in both packages.

**Spec.** Per lane, the value of the latest active write whose address equals the query mod 2^32, else 0.

**Statement.** For every read in every sequence of ≤ 5 operations over {active write, inactive write, read} × 5 address symbols:

runtime read = cell read over that lane's active log = spec.

The check runs 2 lanes, and lane 1 runs a shadow sequence. The real memory object is deep-copied at every DFS node, so every interleaving of the lazy-index rebuilds occurs. The fp64 run adds mod-2^32 aliasing (r, r ± 2^32) for ≤ 3 operations.

**Z3 (BV64, all int64 a, q).** With the cell's extracted match lanes (asserted 1.0 × 8), the nibble score equals 8 iff a ≡ q (mod 2^32), and is ≤ 7 otherwise. The fp32 evaluation of that score is exact.

**Why ≤ 5 symbols covers every address (argument, not machine-checked).**
- The runtime touches keys only through `round`, `int64`, `& mask`, dict equality, `sorted` and `bisect`. Its output is therefore a function of the order type of the masked keys and of the values.
- The symbols map to increasing addresses, so every order type of ≤ 5 keys occurs.
- By the Z3 lemma, the cell depends only on the equality pattern of the keys.

**Assumptions.**
- Addresses are integer-valued (|a| < 2^53 on fp64; halves in [0, 2^16) on fp32).
- Stored values are in [0, 2^32). The fp64 runtime masks values; the cell does not.

**Negative control.** A first-write-wins runtime is REFUTED at the second write to 0x1000.

**O1′ result** (`results/cam_literal_softmax_cex.txt`): evaluating the stored cell as a literal softmax
attention gives:

| log | cell.read | literal softmax |
|---|---|---|
| (0x100,5), (0x100,7), query 0x100 | 7 | **6.0** |
| (0x100,5), query 0x101 | 0 | **5.0** |
| unique keys | equal | equal |

So "runtime = the attention" holds only for the cell's selection code. The weights alone carry no recency and no zero-fill.

## 2. O2 — lock-step lanes of the shipped `step()` (`minparam_lockstep_io_cex.py`)

`FullISACleverVM.step` (`vm_fullisa.py:576`) decides whether the step is an I/O step from
`op_f[0]`, i.e. lane 0 only. It runs lane 0's syscall and commits the result to **every** lane:
`self.AX = z(new_ax)`, `self.SP = z(sp)`, `PC += 1`. The driver also stashes lane 0's SP for the
compiler ABI (`api.run_c`).

**Counterexample.** The program is a 3-iteration `printf` loop. Lane 1 is seeded with the serial
state one step ahead (its registers and its own memory dict, as the checkpoint harness seeds lanes).
At batched step 24, lane 1 is at `PRTF` and lane 0 is at `LEA`. Lane 1's `printf` runs as the
datapath no-op:

| | AX after the step |
|---|---|
| batched lane 1 | 0 |
| serial | 2 (the return value of `printf("%d\n", 0)`) |

No error is raised. The opposite case is visible in the code: when lane 0 is at an I/O op, every other lane receives lane 0's AX and SP.

**Domain where lane batching is sound.** SPECDECODE_E2E_THROUGHPUT already restricts the battery to
compute-only segments. Under that restriction, i.e. no lane at OPEN/READ/CLOS/PRTF in any step of
the round, the shipped step is the parent `CleverVM.step`: tensor ops over B plus the per-lane
memory proven in O1 (2-lane shadow). That restriction is not enforced by the harness. The proposed
fix, not applied, is to assert in `step()` that either all live lanes or none are at an I/O op, or to
run I/O lanes serially.

## 3. O3 — 0.5B lane runner lane separation (`q05b_lane_separation.py`)

**Method.**
- Every aten op of `LaneStepper.step` is intercepted. The **lane axis** of every tensor is tracked.
- Seeds: `idx`, `t`, `log`, `K`, `V` are lane-axis 0. Every weight, `cand_ids` embedding, `arange` and the shared counter `n` are lane-free.
- An unseeded tensor is an error, and so is an op without a rule (fail-closed).
- The rules:
  - elementwise and broadcast ops only with a full-size lane axis;
  - no reduction, softmax, argmax, cat or scatter along the lane axis;
  - `index_select` across lanes only as table[lane index];
  - `bmm` batched over the lane axis;
  - sparse `W @ X` with the lanes as the columns of X;
  - views must keep the lane axis;
  - in-place writes never put lane data into a lane-free tensor.
- A full reduction over lanes is MIXED. It may only leave as a host scalar, which is recorded as a shape dependence.

**Result.** PROVEN for B = 3 and 5, 3 steps each, in eager mode (1,540 ops per step) and graph mode
(1,537 ops per step, `use_graph_now` set on CPU so the capture path's Python runs). Each lane's next
token, KV rows, position and log row are computed only from that lane's state and the stored
weights.
- Eager mode has one cross-lane shape dependence: `Tm = int(t.max()) + 1`.
- Graph mode has none.

**Negative control.** A value-neutral `h + 0·mean_over_lanes(h)` in RMSNorm is REFUTED ("mean over the lane axis").

**Not shown.** Bitwise equality with a B = 1 run. Lane i attends over Tm ≥ t_i + 1 positions; the
extra positions are masked to exp(−inf) = 0, and kernel shapes differ. That is a summation-order
question, covered in O5.

## 4. O4/O6 — what the lean runner skips (`q05b_lean_support.py`, `lean/DedupArgmax.lean`)

**EXH over the stored npz** (state dict `5bccf8bb…`, 881,546 non-zeros), against the runner's own built
objects:

| id | statement | extent |
|---|---|---|
| S0 | no duplicate entries; q/k/v biases empty | — |
| S1 | every head that is not evaluated has an all-zero o_proj block | 81 heads evaluated |
| S2 | every dropped unit has a zero gate row, a zero up row or a zero down column | 27,988 units kept |
| S3 | every dropped key dim has a zero k_proj row, and so does its RoPE partner (d ± 32) | — |
| S4 | every dropped value dim has a zero v_proj row | — |
| S5 | every applied CSR row (qkv, o, gate\|up, down, head, norms) equals its stored source row bit for bit under the runner's remapping | — |
| S6 | the 151,628 generic vocabulary rows are one bit-identical class; g0 is the lowest id; `cand_ids` is sorted | — |

The negative control is one ulp on one gate value plus one hidden head. It gives 4 failures.

**Lean+Mathlib** (AXLE, `opt-lean-dedup-argmax`):

| lemma | statement |
|---|---|
| `dedup_argmax_eq` | first-max argmax over (non-generic ∪ {g0}) = first-max argmax over the full vocabulary when the generic logits are equal |
| `sum_drop_zero_weights` | dropping terms with zero weight leaves the sum unchanged |
| `swiglu_dead_unit` | a unit whose gate or up value is 0 contributes 0 |

**Theorem (real arithmetic).** The lean forward equals the stock forward at every position.

**fp32 caveat.** In fp32 the two still differ by:
- the order in which the non-zero products are summed;
- the sign of zero results;
- the runner's √(1/8) pre-scale on q and k, which is not a power of two and rounds.

The model is exact only at ulp resolution (A5), so this theorem does **not** give token equality.

## 5. O5 — decode-shape invariance (`q05b_decode_shapes.py`)

**Claim under test.** The incremental token at every position equals the argmax of a recompute. The
recompute is the same prefix fed as one multi-token forward (≤ 2048 positions), or in chunks of 2048,
512 or 37, or as 4 identical lanes, or through the dense-submatrix kernel. The weights are the same
sparse weights in every case. The search covers all 88 corpus88 programs on CPU (4 shards) and on
GPU (dense, the runner's GPU configuration).

**Status:** queued (`opt-05b-decodeshape-cpu-{0..7}of8`, `opt-05b-decodeshape-gpu`). The in-session smoke on programs 150 and 875 (csr and dense; chunks full/64/7; 2–4 lanes) found 0 disagreements. That is a BATTERY and cannot prove invariance. If a queued shard prints REFUTED, its JSON (`results/q05b_decode_shapes_*`) names the program, token, step and slot, both tokens, and the reference token.

**Prior evidence (another agent's measurement, plain HF path, GPU).** `perf/vm-specdecode`
`sweep88.json`: teacher-forced recompute disagrees with the recorded autoregressive tokens on
programs 900/901 at batch 1 / chunk 2048. It disagrees on 6 programs at batch 4 and on 11 at batch 8
(DIV/MOD programs). `05bstep-coo-locate` (proof/05b-step-opcodes) finds COO-order flips on CPU in
the same divide path. Shape invariance of 0.5B decoding is therefore **not a theorem of the float
model**. Each forward shape is trusted only where it was gated.

## 6. Proposed rows

For `docs/INTERP_PROOF_COVERAGE.md`:
```
### Accelerations on the canonical models — `docs/PROOF_OPTIMIZATIONS.md`
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| fp64/fp32 runtime CAM read == MemoryCAMCell == latest-wins | 🔄 queued (`opt-camread-{fp64,fp32}-N5`; ≤5-op sequences = all order types of ≤5 keys) | ➖ | ➖ | ✅ nibble score==8 ⇔ a≡q mod 2^32, all int64 | ❌ |
| MemoryCAMCell as literal softmax | ❌ REFUTED (duplicate → average, miss → wrong value) | | | | |
| lock-step lanes of shipped step() | ❌ REFUTED (lane-0 I/O intercept; AX 0 vs 2) | | | | |
| 0.5B lean runner skips only exact zeros (heads/units/K,V dims/vocab), CSR rows == stored rows | ✅ every row (`opt-05b-lean-support`) | ➖ | ➖ | ➖ | ✅ dedup argmax, zero-weight sum, dead SwiGLU unit (AXLE) |
| 0.5B LaneStepper lane separation | ✅ op-trace, fail-closed (`opt-05b-lane-separation`) | | | | |
| 0.5B decode-shape invariance (incremental vs recompute vs lanes vs kernel) | 🔄 counterexample search queued; ❌ not provable as stated (GPU flips cited) | | | | |
```
For the "Proofs" row of `docs/FEATURE_MATRIX.md`, append to each column:
- fp64: `; accelerations: CAM read shortcut == cell == latest-wins (Z3 + EXH ≤5-op sequences); lock-step lane batching REFUTED with I/O (lane-0 intercept) — docs/PROOF_OPTIMIZATIONS.md`
- fp32: `; CAM read shortcut == cell (same); lock-step I/O intercept same defect (code reading)`
- 0.5B: `; lean runner: skipped work is exact zeros (EXH all rows) + lane separation (op trace) PROVEN; token equality across forward shapes is NOT a theorem (GPU chunk/batch flips on DIV/MOD; CPU search queued)`

## 7. Rerun
```
cd c4_release/analysis/proof_optimizations
python3 q05b_lean_support.py            # [--negative]
python3 q05b_lane_separation.py         # [--negative]
python3 cam_read_equiv.py --machine fp64 --N 5 --alias-N 3   # [--negative]; fp32 likewise
python3 minparam_lockstep_io_cex.py
python3 q05b_decode_shapes.py --all --shard i/4 --dense --chunks 0 2048 512 37 --lanes 4
~/c4_runs/proof_queue/axle_verify.sh $PWD/lean/DedupArgmax.lean lean-4.36.0
```
