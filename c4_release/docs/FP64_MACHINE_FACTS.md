# FP64 whole-value clever min-flop VM — measured facts (task #959 follow-up)

MEASURE-ONLY. No model/weight changes. Golden `174ece66` / `e50521f3` /
`1c04c3fd` untouched (only new `examples/` scripts added — off the build path;
no `neural_vm/` build-path file imports `examples/`, and `git status` shows only
the two new measurement scripts untracked). `PYTHONHASHSEED=0`, caches on
`/media/data`, RSS well under 20 GB (these are CPU parameter censuses + a small
d_model=64 SwiGLU bench, no 108 GB model load).

Target: `examples/clever_fp64_blogspec_alu.py` (branch `clever-fp64-blogspec-alu`,
worktree `.wt-clever-fp64-alu`) + the whole machine
`examples/clever_vm_fullisa.py` (`FullISACleverVM`) on the `CleverVM` base in
`examples/clever_vm_runtime.py`.

Reproduce (from the worktree's `c4_release/` root, `PYTHONPATH=.`):

```
python -m examples.clever_fp64_blogspec_alu --verify     # ALU byte-exact (L-inf=0)
python -m examples.clever_fp64_blogspec_alu --syscall    # 39-op whole-ISA byte-exact
python -m examples.clever_fp64_blogspec_alu --census     # ALU 12 distinct / 191 positions
python -m examples.clever_fp64_machine_census            # WHOLE-machine census (NEW)
python -m examples.clever_fp64_blogspec_alu --bench --device cpu --batches 1,...   # CPU bench
```

---

## MEASURE 1 — CPU speed (honest perf_counter, warm, build/first-call excluded)

The benched kernel is the `FusedStepModel` — ONE fused SwiGLU (d_model=64,
inter=128), the same shape #959 benched for the 188 ns/step GPU anchor. fp64 and
fp32 on the same machine (RTX A5000 + the host CPU), `torch.set_num_threads(16)`.

| datapath | device | B=1 single-stream | saturating batch | note |
|---|---|---|---|---|
| **fp64** | **CPU** | **~33 µs/step** (33,017 ns) | **~0.21–1.0 µs/lane-step** (best 214 ns @ B≈2–8k) | dispatch/launch-bound at B=1; batch amortizes it |
| fp32 | CPU | ~36.7 µs/step | ~0.22–0.7 µs/lane-step (best 222 ns) | same shape, ~same CPU cost |
| **fp64** | **GPU (A5000)** | — | **189.1 ns/lane-step** @ B=262144 | reproduces the #959 "188 ns/step" anchor |
| fp32 | GPU (A5000) | — | 16.65 ns/lane-step @ B=262144 | fp64 ≈ 1/11 of fp32 here (A5000 fp64 is gimped) |

Headline comparison:

* **CPU fp64 B=1 single-stream ≈ 33 µs/step** — latency-bound by Python/torch
  op-dispatch overhead (one tiny 64×128 SwiGLU per call), NOT by FLOPs.
* **CPU fp64 saturating ≈ 0.21 µs/lane-step (214 ns best)** — once batched, the
  CPU lands within ~1.1× of the GPU's 189 ns/lane-step for this tiny fp64 kernel
  (the A5000 fp64 is so throttled that the 64-core host keeps up on a memory-tiny
  kernel). The saturating floor is batch/thread-contention noisy across runs
  (measured 214–984 ns depending on B and load); 214 ns is the best observed,
  ~0.7–1.0 µs is typical at B=8k–16k.
* **vs the deployed fp32-limb min-flop CPU floor (~25 ms/op):** the fp64
  whole-value step is ~**3–4 orders of magnitude faster per step** than the
  25 ms/op fp32-limb floor (33 µs B=1, 0.21–1.0 µs batched). Caveat: this bench
  is the lean single-SwiGLU per-step kernel, not a full fetch-decode-execute VM
  tick; it is the same kernel the 188 ns GPU figure was taken on, so the
  comparison is apples-to-apples with #959.

Numbers are noisy at the ~±2× level on the saturating floor (thread contention on
a shared 64-core box); the B=1 latency (~33 µs) and the GPU anchor (189 ns) are
stable.

---

## MEASURE 2 — authoritative whole-fp64-machine weight census

Produced by the NEW reproducible script `examples/clever_fp64_machine_census.py`
(extends the census methodology of `examples/clever_nonzero_table.py`; reuses the
REAL torch-tensor cells, not hand-typed constants). Self-check gate passes:
`ALU positions == 191`, `ALU distinct params == 12` (both = #959 headline).

### The four counting bases (stated so the number is never ambiguous)

* **DISTINCT** — unique learnable/baked scalar VALUES held in materialized
  `torch.nn.Parameter` tensors, de-duped GLOBALLY across every cell + the fabric
  (a value repeated anywhere counts once).
* **LOOPED** — weight-tied / Universal-Transformer footprint: ONE stored cell per
  machinery ROLE, counted once. Positions WITHIN a stored cell are counted; what
  is not counted is re-applying the cell per digit/bit.
* **UNROLLED** — standard feed-forward: every arith/div/mul DIGIT PLACE is a
  distinct stored layer (replicas counted). The bit-EXPLOSION bitwise, the CAM,
  cmp and shift are single reused cells (not replicated). Depths (whole-value
  fp64): add 11, mul 20, div 10 decimal MSB-first places.
* **POSITIONS** — total non-zero tensor POSITIONS of ONE physical copy of every
  cell + the fabric (replicas WITHIN a cell counted, e.g. the §653 log-key sink
  table's 8×15=120 rows, the 7-channel dispatch mux's 7×31).

### Per-component (measured)

| component | distinct* | looped | unrolled | positions |
|---|--:|--:|--:|--:|
| add/sub (§591) | 4 | 7 | 77 | 7 |
| mul (§593 direct) | 4 | 8 | 160 | 8 |
| div/mod (§653 log-sink) | 2 | 134 | 1,340 | 134 |
| bitwise (bit-explosion OR+AND+XOR) | 14 | 28 | 28 | 28 |
| cmp (§574) | 2 | 12 | 12 | 12 |
| shift (§597) | 2 | 2 | 2 | 2 |
| memory CAM (LI/LC/SI/SC) | 2 | 10 | 10 | 10 |
| neural dispatch + PC/SP/BP sequencer | 4 | 256 | 256 | 256 |
| embedding + projections (LM-head) | 10 | 22 | 22 | 22 |
| **WHOLE MACHINE (headline)** | **21** | **479** | **1,907** | **479** |

\* the per-component `distinct` column counts each cell's own distinct params and
does NOT sum to the global headline distinct (the headline de-dupes shared values
across cells + fabric — e.g. `1.0`, `1e-6`, `±1e6` appear in many cells but count
once).

### Headline — "how many actual weights is the whole fp64 machine"

* **DISTINCT: 21** unique scalar values the whole machine stores. Full set:
  `{-1e6, -2, -1, 0, 1e-6, 1e-3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 40, 256, 1e4, 1e6, 2^32, 2^52}`.
* **LOOPED (weight-tied / UT): 479** positions — one stored cell per op-family
  role + the CAM + the control fabric, each once.
* **UNROLLED (std feed-forward): 1,907** positions — arith/div/mul replicated per
  digit place; fabric/CAM/bitwise carried once.
* **POSITIONS (one physical build): 479** — equals looped here because every
  op-cell is stored once in the running machine (the datapath reuses each cell per
  digit/bit rather than materializing per-place layers).

The ALU-only piece is **12 distinct / 191 positions** (= #959), i.e. the op-cells
contribute 191 of the 479 machine positions; the rest is CAM 10 + sequencer/
dispatch 256 + embed/LM-head 22 (the control fabric the op-cell census omitted).

### Reconciliation with the prior slippery figures

* **ALU 191 / 12** (#959) — reproduced exactly (`--census`, and the census
  self-check). POSITIONS=191 uses each cell's declarative `.count_nonzero()`
  (includes the §653 log-sink's 120 log-key rows, a structural attention KEY
  table wired from `c4_min.nibble_logsink_div`, not a materialized Parameter);
  DISTINCT=12 scans the materialized `torch.nn.Parameter` scalars only. That sink
  accounting is the whole 191-vs-12 gap — stated, not hidden.
* **whole-machine 473 looped / 2,559 unrolled** (`docs/CLEVER_VM_FULLISA.md` §3,
  reproduced live via `assembled_machine_census()`) — the PRIOR assembled machine
  used the FAT decimal arith decode cell (51 nonzero, reused per place) + the
  bit-serial bitwise (8) + CAM 10 + sequencer/dispatch 256 + embed 22. THIS census
  swaps the fat 51-nonzero decimal decode cell for the LEAN blogspec op-cells
  (add 7 / mul 8 / div 134 / cmp 12 / shift 2) and bit-EXPLOSION bitwise (28).
  Net: the blogspec op-cells are leaner on add/mul/cmp/shift but the §653 log-sink
  carries a 120-row key table (134 positions), and bit-explosion (28) is slightly
  heavier than bit-serial (8), so the whole-machine LOOPED lands at 479 vs the
  prior 473 — essentially the same size, and FAR below the 3,183 looped /
  26,119 unrolled of the original 16×16-LUT-bitwise census.
* **earlier "~48 distinct / 473–2,559 positions"** — the 473/2,559 positions is
  the assembled-machine figure above; the "~48 distinct" was an informal
  whole-machine distinct estimate. The measured distinct on this consistent
  methodology (materialized params, global de-dupe) is **21** — lower because the
  lean blogspec cells share the same handful of scalars (`±1e6`, `1e-6`, `1`,
  place/mask constants) across every op, and the 0..9 decode anchors + CAM temp
  account for the rest.

---

## VERIFY — two facts, empirically

### (a) Register representation: COMPACT scalar registers (NOT a 30-token frame)

Inspected at runtime on a live `FullISACleverVM(B=3, mask=0xFFFFFFFF, fp64)`:

```
PC: Tensor dtype=float64 shape=(3,)   SP: (3,)   BP: (3,)   AX: (3,)
VM.dtype = torch.float64
```

Each register is **ONE fp64 scalar per lane** (shape `(B,)`), updated in place by
a one-hot-commit (`commit_onehot(onehot, stack(candidates))`) in `CleverVM.step`.
There is **no 30-token register frame emitted per VM step**, no nibble
decomposition of the register STATE, and no per-step token emission — the string
`"30"`, `"token"`, `"nibble"` do not appear in the step path
(`CleverVM.step` / `_step_candidates`). This is the **compact scalar register +
per-digit weight-tied cell** datapath, NOT the vanilla blogspec 30-token-emission
way. (The ALU op-cells DO decompose operands into byte/nibble/bit COLUMNS inside a
cell — e.g. `_to_bytes`, the bit-explosion per-bit loop — which is the "per-digit
weight-tied cell"; but the machine's architectural register state is scalar.)

### (b) Whole ISA byte-exact (so "supports the whole ISA" is substantiated)

`--verify` (ALU battery, 33,082 cases + edge cases), all **L-inf = 0**:

```
ADD §591 PASS   SUB §591 PASS   MUL §593 PASS   DIV §653 PASS   MOD §653 PASS
OR/AND/XOR bit-explosion PASS   SHL/SHR §597 PASS   CMP §574 (EQ/NE/LT/GT/LE/GE) PASS
RESULT: ALL L-inf=0 (BYTE-EXACT)  (33,082 cases total)
```

`--syscall` (the 39-op program: MALC/FREE/MSET/MCMP subroutines + OPEN/READ/CLOS/
PRTF I/O + all ALU/cmp/control families), neural form vs reference:

```
byte_exact=True  register_linf=0  memory_linf=0
stdout_exact=True  toolcalls_exact=True  lanes_identical=True
full 39-op ISA covered: 39 ops (incl. ADD/SUB/MUL/DIV/MOD/AND/OR/XOR/SHL/SHR/CMP)
cross-check: this module's rebuilt cells L-inf=0 vs c4 ISA semantics: PASS
RESULT: 39-OP PROGRAM BYTE-EXACT + cells match ISA
```

Both pass — the whole ISA (39 ops) is byte-exact, registers + memory + stdout +
tool-calls all L-inf=0, lane-identical across the batch.
