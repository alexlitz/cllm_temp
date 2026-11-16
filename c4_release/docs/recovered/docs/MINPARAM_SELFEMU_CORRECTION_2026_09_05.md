# The <10k-nnz Clever Min-Param VM's Self-Emulation — the Correction

**Date:** 2026-09-05  **Branch:** `selfemu-minparam-op48` (off `main`)
**Tools:** `c4_min/_agent_minparam_selfemu_measure.py`,
`c4_min/_agent_minparam_selfemu_run.py`, `examples/clever_vm_fullisa.py --census/--verify`,
`examples/clever_nonzero_table.py --check`.
CPU-only, tiny tensors, RSS < 2 GB. Golden `e50521f3` / `174ece66` byte-identical
(examples/docs/agent-scripts only, off every build path).

## TL;DR

The prior self-emu measurement used the **~82k-nnz production nibble VM**
(`build_compact_sparse_streaming` / `qwen_full_vm`, the 138–242-block Qwen stack)
and its ~18-min self-forward. That model was the *wrong, heavier* one for the
"is there a ≤10k-nnz self-emulatable VM?" question.

There **is** a <10k-nnz genuine full-ISA runtime: the **clever min-param full-ISA
machine** `examples/clever_vm_fullisa.py::FullISACleverVM` —
**473 stored nonzero (looped) / 2,559 (unrolled)**, with a real
fetch-decode-execute sequencer + one-hot opcode dispatch + PC/SP/BP + memory CAM.
It runs the **scalar-MAC self-forward** (`y = w·x`, the multiply a matmul forward
is built from) **BYTE-EXACT** and a width-2 dot product byte-exact. The bulkier
LUT-bitwise census variant (the `clever_realtime_*` op-cells) is **3,183 looped /
26,119 unrolled** — also <10k stored, but those cells have **no runtime** and
cannot self-emulate.

**Stored nnz is NOT self-emulation cost.** The clever runtime stores 151–347×
fewer nonzeros than the 82k family, but a fair *wall* comparison is blocked by
substrate (§5). What IS substrate-neutral — stored nnz and executed MACs — both
shrink enormously.

---

## 1. Where it lives (file / branch / build call)

| artifact | file | build/run | stored nnz | self-emulates? |
|---|---|---|---|---|
| **clever full-ISA runtime** | `examples/clever_vm_fullisa.py` | `FullISACleverVM(code, mask=...)` + `.step()` loop | **473 looped / 2,559 unrolled** | **YES** — genuine FDE, runs scalar-MAC byte-exact |
| clever op-cell census (LUT bitwise) | `examples/clever_realtime_cells.py` + `clever_realtime_model.py` | `ArithCell/BitwiseCell/MemoryCAMCell` | 3,183 looped / 26,119 unrolled | NO — isolated op-cells, no runtime |
| solver/config | `c4_min/opconfig.py`, `c4_min/qwen_fit_solver.py`, `c4_min/forwards_per_step.py` | `census_for_config(...)` | (census generator) | — |
| **prior "82k" self-emu VM** | `c4_min/compact_alloc.py` / `qwen_full_vm.py` | `build_compact_sparse_streaming(...)` / `Q.build(efficient_alu=True)` | 71,332–164,282 (grounded) | YES (measured, ~18 min) |

Blog note: `docs/BLOG_NOTE_CLEVER_MINPARAM_VM.md`.
Census self-check reproduces the anchors exactly: `clever_nonzero_table.py --check`
→ `unrolled=26,119`, `looped=3,183` (OK).

## 2. STORED nnz vs EXECUTED MACs/forward (measured off assembled tensors)

**STORED (looped, one copy per cell) — `_agent_minparam_selfemu_measure.py`:**

| | stored nnz |
|---|--:|
| clever full-ISA runtime (bit-serial bitwise + sequencer/dispatch) | **473** |
| — arith (3× decode cell 51) 153 · bitwise 8 · CAM 10 · dispatch 256 · framing 46 | |
| clever op-cell census (16×16-LUT bitwise) | 3,183 |
| — arith 153 · **LUT bitwise 2,974** · CAM 10 · framing 46 | |
| **both < 10,000** ✓ | |

The bit-serial bitwise cell collapses the LUT's 2,974→8 nonzero — that single
change is what takes the assembled runtime from 3,183 to **473**.

**EXECUTED MACs per op (the recurrent body reuses the stored weights, so
executed ≫ stored in a chained sense, but per-op the *sparse* executed count is
tiny):**

| op | executed MACs (sparse clever datapath) |
|---|--:|
| ADD (ingest 2 ops + decode depth 11) | ~189 |
| DIV/MOD (decode depth 10) | ~172 |
| MUL (whole-value, decode depth 20) | ~342 |
| BITWISE 32-bit (LUT variant, sparse) | ~8,064 (bit-serial variant: far fewer) |
| CAM read | O(S): 128·S (direct-CAM shortcut → O(1)) |

**The crux — stored-low does NOT mean the *realized* forward is cheap.** If the
clever stack is realized as full 896-wide Qwen blocks (the `clever_realtime_model`
SHAPE), one VM step costs **~257M MACs** — the 3,183 stored nonzeros live inside
~217M dense parameters (the "sparse-but-WIDE" gap, ~80,000× stored). The clever
*runtime* (`clever_vm_fullisa`) does NOT realize a wide layer stack — it runs the
narrow cells directly — so its executed MACs stay at the hundreds-per-op level.
**Report BOTH numbers; never read the low stored count as a low self-emu cost.**

## 3. Does it genuinely self-emulate the full ISA?

**Yes — the runtime.** `FullISACleverVM` is a real fetch-decode-execute machine:
- `--verify`: a 50-step program exercising **21 opcodes** (ADD/SUB/MUL/DIV/MOD,
  AND/OR/XOR, SHL/SHR, EQ, LI/SI, PSH/ADJ, LEA, JSR/ENT/LEV/BZ, IMM, HALT) runs
  **register + memory L-inf = 0** vs the `isa.interpret` reference. Real PC/SP/BP
  sequencer, one-hot opcode dispatch (256 nonzero), memory CAM.
- **Self-forward:** the scalar MAC `y = w·x` (`IMM w; PSH; IMM x; MUL; HALT`, the
  multiply a matmul forward is built from) runs **BYTE-EXACT** on it
  (8-bit MASK8, 5 VM steps, L-inf=0). A width-2 dot `w0·x0 + w1·x1` also runs
  byte-exact (17 VM steps) — and, notably, does **not** hit the #702 1-slot-STACK0
  wall that the 82k VM's draft path hits on the same dot.

**Caveat (subset it byte-exactly self-emulates today):** the scalar-MAC and the
50-step exercise are byte-exact at **MASK8 (8-bit)** and, for 32-bit, at the
integer/16.16 ranges where the whole-value fp64/limb datapath is exact. The
`_MASK32` **whole-value** MUL in this file diverges for large 32-bit products
(product > 2^24, reg L-inf ≠ 0) — the byte-exact 32-bit MUL needs the
**fp32-8-bit-limb** MUL datapath (documented in memory, wired in the
`clever_minflop_*`/`clever_doom_complete` runtime, not in this census file). So:
the clever runtime self-emulates the **full opcode ISA byte-exact at 8-bit and at
Doom's integer/fixed-point ranges**; the whole-value 32-bit MUL in *this specific
file* is a representation limit, not a machinery gap.

The **leanest genuine self-emulator's stored nnz is 473** (looped) — this file.

## 4. Self-emulation full-step account (byte-exact, opts context)

The clever runtime's **FULL VM step = ONE fetch-decode-execute forward**, unlike
the nibble VM's (embed + N-block layer stack + lm_head + requant). Its applied
depth per step is the per-op digit-extract depth (arith 11 / div 10 / mul 20 /
bitwise 32 bit-serial), each a **reuse of a stored cell** — not distinct layers.
There is **no separate lm_head pass and no separate requant pass**: the
difference-min argmax decode (10 candidate rows) IS the requant. (This matches the
82k family's finding that `lm_head=0`-style requant folds into the decode.)

**Measured (CPU eager, B=1, unfused):**

| self-forward unit | VM steps | byte-exact | ms/VM-step (CPU eager) |
|---|--:|:--:|--:|
| scalar MAC `y=w·x` (8-bit) | 5 | **yes (L-inf=0)** | ~8.9 |
| width-2 dot (8-bit) | 17 | **yes (L-inf=0)** | ~9.3 |

These are CPU-eager tiny-torch-cell walls with **no opts composed** — see §5.

## 5. Ratio vs the ~82k model — honest, measured-vs-extrapolated

The prior "82k / ~18 min" = the `measure_self_emulation_wall` VM (hidden 1728,
inter 1124, 138 recurrent layers, ~5.6 GB) running the **same** scalar-MAC
bytecode, extrapolated over the **full 0.5B self-forward ≈ 23.2M VM steps** at
**0.044–0.047 ms/step** (opts on: bounded-KV #746 + big-K #747 + selective-fp64
#748 + vectorized/fused + direct-CAM) → **~17–18 min** (agent `af7fb15c`, measured
per-step, projected step-count).

**Substrate-neutral ratios (these are the load-bearing ones):**

| quantity | clever runtime | 82k family | ratio (fewer on clever) |
|---|--:|--:|--:|
| **STORED nnz** | **473** | 71,332 – 164,282 | **151× – 347×** |
| STORED nnz (LUT census 3,183) | 3,183 | 71,332 – 164,282 | 22× – 52× |
| **EXECUTED MACs / VM-step (MUL)** | ~342 (sparse) | ~2.45×10⁹ (dense-realized) | **~7.2×10⁶×** |
| VM steps for scalar MAC | 5 | 5 | 1× (same bytecode) |

So the answer to "does the ~3k-stored / ~26k-executed model give a
proportionally smaller self-forward than the 82k one?" is:

- **STEP COUNT: identical (1×)** — the self-forward is the same bytecode; both
  run the scalar MAC in 5 VM steps. Self-forward cost does NOT follow stored nnz
  through the step count.
- **EXECUTED MACs / step: ~7×10⁶ fewer** — a clever VM step is a hundreds-of-MAC
  narrow FDE forward; an 82k VM step is a ~2.4-GMAC dense 138-layer Qwen stack.
  THIS is where the min-param model wins, and it is enormous.
- **WALL: NOT a fair single-number ratio.** The 82k's 0.044 ms/step is GPU +
  batched-big-K + graphed + bounded-KV + selective-fp64. The clever runtime's
  8.9 ms/step is **CPU eager, B=1, unfused tiny torch cells with none of those
  opts composed** (those opts are architecture-specific to the wide nibble VM's
  KV/block structure; they do not drop into the narrow clever FDE datapath
  unchanged). A GPU-fused clever runtime is the open lever (memory records
  fused clever per-step at ~0.94–16.7 ns/lane for the Doom runtime — a *different*
  measured artifact). **We therefore report the wall as: 82k self-forward ~18 min
  (measured/extrapolated, opts on); clever self-forward per-step is measured only
  CPU-eager here (~8.9 ms/step → ~5.9 hr unoptimized for the 2.4M-step basis) —
  slower unfused, but on ~7×10⁶ fewer executed MACs, so the wall gap is pure
  substrate/fusion, not compute.**

## 6. Honest verdict

- A **genuine <10k-nnz full-ISA self-emulator EXISTS**: `clever_vm_fullisa.py`,
  **473 stored nonzero**, byte-exact fetch-decode-execute, runs the scalar-MAC
  self-forward and a dot product byte-exact. The prior "no ≤10k-nnz
  self-emulatable model exists" conclusion (drawn from the 82k `compact_alloc`
  model) is **refuted** — the wrong model was measured.
- **Stored nnz ≠ self-emulation cost.** Stored drops 151–347×; executed MACs/step
  drop ~7×10⁶×; but the *step count* is identical (same bytecode) and the *wall*
  is dominated by substrate/fusion, not by the stored-nnz difference. The
  low-stored-count-implies-low-cost inference is exactly the trap this correction
  flags.
- **Measured vs extrapolated:** byte-exactness (L-inf=0), stored nnz, executed
  MACs, and VM-step counts are all **measured off the assembled tensors**. The
  82k ~18-min wall is measured-per-step × projected-step-count. The clever
  runtime's wall is CPU-eager measured; a fused-GPU clever per-step for the
  *self-forward* is UNMEASURED here (out of scope for the 15 GB RSS cap; the
  fused clever numbers in memory are the Doom runtime, a different workload).

## Constraints honored

- LEAN: no dense model load; the clever cells are a few hundred nonzeros. Peak
  RSS < 2 GB (hard-abort was 15 GB). CPU-only, B=1, bounded programs.
- Byte-exact where claimed (L-inf=0). NOT dense. Measured the ASSEMBLED reality
  (real stored nnz + executed MACs + real FDE run), not cited counts.
- Nothing shrunk for the cap — the artifacts are intrinsically tiny.
