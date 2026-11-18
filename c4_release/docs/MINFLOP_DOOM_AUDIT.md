# Adversarial Audit — "full-neural byte-exact Doom gameplay at realtime on the min-flop transformer"

**Auditor stance:** skeptic. Task: cross-check every headline number, find the weakest
link, flag over-claims/inconsistencies, and separate the strongest-defensible claim from
the aspirational one. **Audit only — no model work, nothing modified.**

**Golden note.** Golden `174ece66` (the wide production VM, `c4_min._fingerprint_build`)
is a **separate artifact** and is untouched by all of this. Every min-flop file audited is
off the build path (`examples/`, `docs/`), so the golden claim holds — but that also means
**none of the min-flop headline numbers are gated by the production test suite.** The
min-flop is an unverified-by-CI research VM.

**Branch/commit ledger.** The session's min-flop work is scattered across ≥8 feature
branches, NOT a single lineage:
- byte-exact 30K runner — `6b6be7ca` on `integrated-minflop-doom-2026-08-09` / `agent-evicted-doom-runner-2026-08-09`
- 18.6 ns integrated-sparse — `7a17f622`, and 0.94 ns fused — `11dafb93`, on `integrated-sparse-minflop-fused`
- 46× sparse kernel — `df94e392` on `minflop-sparse-kernel`
- top-level summary docs — `62c13da4` on `doom-full-neural-realtime-docs`
- fps-neurality curve (the step-count source) — `d0b39724`
- current working-tree branch is `clever-minflop-layerspec-2026-08-09` @ **`491e268b`**, which does **not even contain** the runner/sparse/fused files.

The "agent IDs" in the claim brief (`a46ad162`, `aa14c771`, `afb9a5a8`, …) are
working-tree pair IDs, **not git commits** — none resolve in any ref. Only the paired repo
commits exist. The four "pending" agents (`af38c617`, `aa1bdca2`, `a2720b70`, `a49945215`,
`a564047`) have **no commit in any ref** — they are aspirational placeholders, not
in-flight code.

The `c4_doom/id_port/doom.c4img` image and `doom.c4img.trace` are **not in this checkout**
(external, per MEMORY "NOT in git"), so the byte-exact 30K run **cannot be independently
re-run here** — the audit is on the committed code + docs, not a re-execution.

---

## 1. NUMBER CONSISTENCY — the core contradiction

### 1a. Per-step arithmetic is internally consistent within each doc

`fps = (1e6 / µs_per_step) / step_count` reproduces every headline exactly:
`18.64 ns × 950K = 56.5 fps`; `2.48 ns × 358K = 1126 fps`; `0.107 µs × 950K = 9.84 fps`.
No headline is internally mis-multiplied. **The contradiction is not arithmetic — it is in
which per-step and which step-count-LABEL get combined.**

### 1b. THE headline per-step is a DIFFERENT machine from the byte-exact run — the central swap

There are (at least) five per-step numbers in play. They are **not** the same machine
measured five ways:

| µs/step | source | what was actually timed | byte-exact on the 30K Doom trace? |
|--:|---|---|:--:|
| **0.01864** (18.6 ns) | `7a17f622` INTEGRATED_SPARSE | sparse op-cells on a **Doom opcode *histogram*** (K lanes drawn from `DOOM_MIX`), op-by-op L∞=0 on **synthetic operands** | **NO** — never touches the sequential trace |
| **0.00248** (2.48 ns) | `df94e392` SPARSE_KERNEL | the **ADD op-class in isolation**, fused nonzero kernel | NO — one op class, synthetic |
| **0.101 / 0.123** | `6b6be7ca` DOOM_RUNNER | the **actual byte-exact 30K runner**, dense 10-layer `CompactStepModel` cell + neural dispatch, on **random operands** | this is the machine that ran the trace, but the *timing* uses random inputs |
| **0.107** | `ff31bab4` SPECVERIFY | effective single-stream via spec-verify, `CompactStepModel` proxy | NO |
| **0.0677** | `b512e9a5` shallow | isolated 10-layer ALU cell only | NO |
| **0.94 ns** | `11dafb93` FUSED | torch.compile of a megablock (see §2b) | NO |

**The headline (`DOOM_FULL_NEURAL_REALTIME.md` §6, `56.5 fps`) welds the `18.6 ns` per-step
of `7a17f622` (histogram op-cells) onto the step-count and the byte-exactness proven by
`6b6be7ca` (the 30K runner).** But `6b6be7ca`'s OWN measured per-step is **0.101–0.123
µs** — **5.4–6.6× slower** than 18.6 ns — and its own doc reports **10.4 fps at 950K**, not
56.5. The two are separate artifacts: the sparse d=4 op-cells were *never* run on the
sequential 30K register trace; the 30K trace was run on the *dense 10-layer proxy cell*.

> **If you hold the machine fixed** (the one that actually ran the byte-exact 30K trace,
> `6b6be7ca`), the honest fps at 950K is **8.6–10.4 fps — it MISSES 35 by ~3.4–4×.** The
> 56.5 fps requires swapping in a per-step from a machine that was only histogram-verified.

### 1c. The step-count "~950K" is RELABELED — the second stacked swap

The step-counts come from `d0b39724` / `DOOM_FPS_NEURALITY_CURVE.md` (agent `a88cdd97`).
That doc — the **source of the numbers** — defines them the OPPOSITE way to the headline:

| label in the SOURCE (d0b39724) | steps | source's own verdict |
|---|--:|---|
| **full-neural (everything on transformer)** | **8,068,960** | "~1.2 fps 1-GPU. Misses 35 by ~30×." |
| **+blits-native** (pixel-fill/copy/fp-DIV folded to native macro-ops) | ~947K–1.65M | "**Still misses 35** (render structure dominates)." → 9.87 fps @ 0.107µs |
| game-sim-only (P_* only, all render native) | ~62–68K | "clears 35 by ~4–14×" |

So in the **source**, "full-neural" = **8.07M steps** and the **~950K count is the
`+blits-native` HYBRID** — the established render-blit fold, which the source explicitly
says *still misses 35*. The summary doc (`62c13da4`) **renames the ~950K `+blits-native`
hybrid to "full-neural gameplay tic"** and multiplies it by 18.6 ns to clear 35. Both the
per-step (§1b) and the step-count LABEL (§1c) are swapped in the favorable direction, and
the two swaps stack.

**Verdict on consistency:** internally each doc multiplies correctly, but the headline
`56.5 fps` is produced by (a) a 5.4× per-step from a histogram-only machine + (b) a
step-count that the number's own source labels a render-hybrid, not full-neural. Using
either factor as its own source defines it, the result MISSES 35. **This is a real
cross-agent inconsistency, not a rounding quibble.** Consistent full-neural rows:
`8.07M × 18.6 ns = 6.6 fps` (misses); `950K × 0.107 µs = 9.8 fps` (misses).

### 1d. Are the superseded numbers clearly labeled?

Partly. `7a17f622` and the summary do call the `0.0677/0.1039/0.2793` dense-proxy numbers
"superseded." But the summary does **not** flag that `6b6be7ca`'s **0.101 µs is the
per-step of the ACTUAL byte-exact run** — it is filed only as a proxy, and the reader is
left to assume 18.6 ns applies to the byte-exact machine. That elision is the load-bearing
one.

---

## 2. WEAKEST LINK

The weakest link is **2a**: the sparse machine and the byte-exact machine are not the same
artifact, and the headline depends on treating them as one.

### 2a. Is the 18.6 ns SPARSE machine the SAME one that ran byte-exact 30K? — NO

- `7a17f622` (sparse, 18.6 ns): `verify_byte_exact()` runs each **op-cell against the c4
  reference on K=20000 synthetic operands drawn from a histogram**, and benches on a
  **histogram batch**. It never loads `doom.c4img`, never steps the sequential trace.
- `6b6be7ca` (byte-exact 30K): a **different** datapath — dense 10-layer `CompactStepModel`
  for the ALU cell, host-dict memory (see below) — is the one that reproduces the real
  register trace. Its measured per-step is **0.101 µs**, not 18.6 ns.

So **the sparse datapath has been proven byte-exact only on per-op histograms, NOT on the
30K/552K sequential Doom trace.** The "byte-exact" and "18.6 ns" properties live on two
machines. Closing this = run the sparse cells *as* the 30K runner's execute stage and show
L∞=0 on the sequential trace at the 18.6 ns cost. Not done.

Corollary weaknesses in the byte-exact run itself:
- **Coverage:** 30,000 steps = **10% of the 300K-record trace / 5.4% of the 552,345-instr
  program.** "30,000 real Doom steps" is true but is a small prefix, not the whole game.
- **Verification scope:** the runner asserts L∞=0 on **PC/AX/SP/BP only.** The reference
  trace is `[step,pc,ax,sp,bp]` — it has **no memory column**, so the "10,300 memory
  writes / peak 5,747 live rows" are **counts the runner made, never content-verified**
  against any oracle. Memory-correctness is unproven on this run.
- **Memory is a host dict, not the neural CAM:** the runner's memory is a plain per-lane
  `Dict[int,int]` with `.cpu().numpy()` round-trips per write — the O(1) direct-CAM
  (source of the 0.17 ns read and the O(live-heap) VRAM claim) is a **separate artifact
  never composed into the byte-exact run.** So "neural dispatch + fp32-limb ALU + direct-CAM
  memory in ONE forward loop" overstates: the memory in the loop is a host oracle.
- **fp64 in the byte-exact run:** the runner uses `torch.float64` throughout as a value
  "carrier" (lines 141/152/296/327/453/515). The "**zero fp64**" property is proven on a
  *different* machine (`491e268b`, the 39-op stress program) — **not** on the Doom runner.
  Another artifact-swap in the scorecard's "fp64-tensor creations: 0" row.

### 2b. Is the 0.94 ns FUSED number the INTEGRATED step or a stripped kernel? — likely stripped

The fused megablock (`11dafb93`) returns `ax + (pc_next * 0) + (onehot.sum() * 0)`. The
dispatch FFN one-hot and the PC sequencer are fed through **multiply-by-zero**. The doc
claims this "keeps the one-hot dependence," but `x*0` keeps no *value* dependence —
`torch.compile`/inductor constant-folds `x*0 → 0` and can **dead-code-eliminate the
dispatch FFN matmul and the sequencer add entirely.** Byte-verification still passes
because those terms contribute 0 to the output *by construction*, so passing byte-exact
does **not** prove the dispatch/sequencer were computed in the timed kernel. **The "0.94 ns
integrated (dispatch+ALU+CAM+sequencer)" is very plausibly the ALU-where-cascade + CAM
gather only**, with dispatch + sequencer optimized out. This is the thinnest "measured"
number in the set and should be treated as ALU-fusion headroom, not an integrated-step result.

### 2c. Is "single-stream" real, or does it hide a draft-supply bottleneck? — hidden assumption

Spec-verify (`ff31bab4`) fills the batch with **K future steps of the one stream, supplied
by a "perfect Rust c4 draft" that "materialises the whole step trace ahead of time (free
relative to a forward)."** The draft supply is **assumed free and never measured.** Worse,
`build_perfect_draft` is a *deterministic replay of the exact trace* — the draft already
IS the answer. That is fine as a *soundness* demo (the model re-derives and would reject a
wrong draft) but **circular as a throughput claim**: it only parallelizes because the
entire future is pre-known. For real interactive play the Rust draft must itself run the
game ahead at ≥ target fps — **never benchmarked.** The "single-stream 0.107 µs" is real as
an occupancy result; the "single-stream Doom at realtime" hides an unmeasured draft-supply
dependency.

### 2d. Are the "measured" numbers actually projections? — the fps ALL are; 2-GPU is 2×

- **Every fps figure is a projection** `per-step × step-count`, each factor measured
  separately. The summary is honest about this (§7). **No sustained end-to-end wall-clock
  of a whole neural Doom frame at production step-count exists** — the summary itself
  states this (§7 line 310). (There ARE real wall-clock frame commits — `7ddc6f1d`,
  `667984ba` — but those are the **wide production VM** title frame, a different artifact.)
- **All 2-GPU numbers are a clean 2× projection.** The doc concedes real concurrent runs
  measured ~1.9×, so 2-GPU is ~5% optimistic. Minor, and disclosed.

---

## 3. HONEST GAP LIST — what is NOT proven end-to-end

Genuinely open (no code in any ref; the brief's "in-flight" agent IDs resolve to nothing):
1. **Sparse cells running the full 30K (let alone 552K) trace byte-exact** — the sparse
   d=4 datapath is histogram-verified only; never the sequential-trace execute stage. THE
   gap that the 56.5 fps depends on.
2. **Sustained wall-clock** of a whole neural Doom frame at production step-count — none;
   the fps is pure projection. (brief's `af38c617` — no commit.)
3. **Fused kernel in the full runner** — the 0.94 ns is a probably-stripped standalone
   megablock, not wired into the 30K runner; and its dispatch/seq are `*0`-annihilated.
   (brief's `aa14c771` — no commit.)
4. **Worst-case tic** — all step-counts/op-mixes are a *representative/steady* frame; the
   heaviest gameplay tic is unbounded. (brief's `aa1bdca2` — no commit.)
5. **Adversarial replication** on a fresh checkout / uncontended card — not done; a ~66 ns
   contended run was seen and discarded, showing the number is contention-sensitive.
   (brief's `a2720b70` — no commit.)
6. **Interactive latency / draft-supply throughput** — spec-verify's free-perfect-draft is
   unmeasured for real play (§2c).
7. **Memory-content byte-exactness** and **the neural CAM composed into the byte-exact run**
   — the 30K run checks registers only, with a host-dict memory.
8. **Full program coverage** — 5.4% of instructions; the full WAD-streaming + framebuffer
   path is explicitly not in the loop.

None of the brief's "in-flight" agents (`af38c617/aa1bdca2/a2720b70/a564047/a49945215`)
have a commit. They are **open, not in-flight.**

---

## 4. VERDICT

### Rock-solid (a skeptic must accept)
- **The dense-random-proxy fallacy is real and correctly retired.** The machine as built
  is a d=4 sparse datapath; the 253× FLOP-inflation lived in `torch.randn` proxy weights.
  The **46× sparse-vs-dense ADD** (`df94e392`, 2.48 ns vs 0.115 µs) is measured and
  byte-exact for the ADD class. *Measured-but-narrow* (one op class, synthetic operands,
  memory/launch-bound floor honestly stated).
- **A neural min-flop VM runs a real Doom prefix byte-exact on registers.** `6b6be7ca`
  reproduces PC/AX/SP/BP L∞=0 over 30,000 real steps (10% of the trace), and the neural
  dispatch is load-bearing (τ=3 diverges at step 0). *Measured-but-narrow* — registers
  only, host-dict memory, dense-proxy ALU cell, at **0.101 µs/step**.
- **fp32-limb byte-exactness (zero fp64)** on the 39-op stress runtime (`491e268b`).
  *Rock-solid — but on that runtime, NOT the Doom runner (which does use fp64 carriers).*
- **No entanglement wall** in the feed-forward dispatch; **spec-verify soundness**
  (rejects a corrupted draft). *Rock-solid as soundness/architecture claims.*

### Measured-but-narrow
- **18.6 ns integrated-sparse per-step** — real GPU measurement, but on a Doom *histogram*,
  op-cells verified on *synthetic* operands, **not** the machine that ran the 30K trace.
- **Memory O(1) read / O(live-heap) VRAM at 262K** — measured, but as an isolated head,
  not composed into the byte-exact run.

### Projected
- **Every fps figure** (56.5 / 68 / 112.9 / 136 and all others) — `per-step × step-count`,
  no sustained wall-clock. **All 2-GPU numbers** — 2× (real ~1.9×).

### Thin (over-claim risk)
- **"Full-neural gameplay tic clears 35 fps at 56.5 fps (1-GPU)"** — the single most
  over-stated headline. It stacks (a) a per-step from a histogram-only machine (5.4× faster
  than the byte-exact machine's own 0.101 µs) onto (b) a step-count its own source
  (`d0b39724`) labels a **render-hybrid that "still misses 35."** Consistently sourced,
  full-neural is **6.6–9.8 fps (misses 35 by 3.5–5×)**.
- **"0.94 ns fused integrated step"** — the dispatch + sequencer are `*0`-annihilated;
  byte-verify cannot see them; almost certainly an ALU-where + CAM kernel, not the
  integrated step.

### The strongest DEFENSIBLE claim (what survives the audit)
> A min-flop (d=4-sparse-datapath) clever transformer VM reproduces a **10% prefix of a
> real Doom register trace (PC/AX/SP/BP) byte-exact** via a load-bearing neural dispatch,
> in fp32-limb arithmetic; the ALU op-cells are **46× faster than the dense-random proxy**
> that had made the design look ~100× off realtime; and a **hybrid** that runs the
> **game-sim core (~62–68K steps) neural + rendering native** clears 35 fps by ~4× on one
> GPU (projected from a measured per-step). The dense-proxy "never realtime" conclusion is
> overturned **for the game-sim-core hybrid.**

### The ASPIRATIONAL claim (projected/partial)
> "Full-neural, byte-exact Doom **gameplay tic** at 56.5–68 fps on one GPU" — requires the
> sparse cells to run the full sequential trace (unproven), the ~950K count to be
> full-neural (it is a render-hybrid per its own source), and a sustained wall-clock
> (none). As stated it is not yet defensible.

### #1 gap to close
**Run the sparse d=4 op-cells AS the execute stage of the 30K (ideally 552K) sequential
Doom runner and show L∞=0 at the ~18.6 ns cost — with the neural direct-CAM composed in and
memory contents verified.** That single experiment is what would collapse §1b, §2a, and the
memory gap at once and convert the 56.5 fps headline from thin to at least measured-but-narrow.
Until then, the honest realtime story is the **game-sim-core hybrid (~138–150 fps
projected)**, and the "full-neural tic clears 35" is projected on a favorable per-step ×
favorable step-count relabel.

---

*Audit complete. Nothing modified; golden `174ece66` untouched (all min-flop files are
off the build path and not gated by CI). This file is docs-only.*
