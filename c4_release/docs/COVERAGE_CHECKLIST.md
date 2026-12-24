# Coverage checklist — every place a test exists but NOT on the full data (2026-11-22; refreshed 2026-11-25)

The complement of the feature matrix: **each row = a claim currently backed by a partial
sample, with the full-data test named and its status.** Everything here is measured-where-
stated; unchecked boxes are real gaps, not formatting. Sequenced by dependency.

## A. The canonical 0.5B (llmvm-qwen2.5-0.5b) — refreshed 2026-11-25 *[draft — AI-written, pending review]*

- [x] **Full 1,096 corpus at 100%**: 1,096/1,096 through the package's literal generate loop
  on v1 (1,065 plain + 31 with compaction; 96be2f83). On v2 `8306321d`: 1,082/1,088
  uncompacted on the lean runner; the 6 others are the age-limit programs and pass with
  compaction (`REBUILD_05B_V2.md` §3). Historical: 1,070/1,096 on the phasecomp build, the
  ~12.5k wall, and the re-anchor plan (superseded by END-park) are in git history.
- [x] **Per-step state on the full corpus**: a token-exact pass compares every frame field
  against the reference trace.
- [x] **Lineage reconciliation** (`AUTONOMOUS_ENDPARK_A1_A3.md`).
- [x] **Composed DIV/MOD on a real operand battery**, on v2: 464/464 former failures and
  5,200/5,200 fresh pairs on CPU and GPU; edge set 20,402/20,402; digit steps and the
  FMA-exact setup PROVEN.
- [ ] **Divide token-order invariance**: REFUTED under positive-first / negative-first
  sequential fp32 order (`ca-cif-ordercex-divgate-*`). See G.
- [x] **Spec-decode tier**: sound greedy chunked verify; 968 tok/s at B=1 on GPU, 6,569 tok/s
  at 64 lanes; 1,096/1,096 (v1; `SPECULATION_ALL_MODELS.md`). Re-gating `--rowblock` on v2
  is open.
- [x] **Throughput after optimization**: lean runner 70 tok/s on CPU, 170 tok/s with a GPU
  graph (v1; `CANONICAL_FASTPATHS.md`). KV eviction gives about 2× on long runs (v2).
- [x] **Stability of the final weights**: NOT stable (v1 `A5_CANONICAL_05B_BASIN.md`; v2:
  `feat/fp32-doom-and-sgd-05b`, in progress). Open: a bounded-decode variant; cross-backend
  reproducibility.
- [ ] **Live reads older than ~12K tokens** (design limit [11,956, 12,070]). Fixes in progress:
  `rebuild/05b-v3-memhead` and the v2-reach weights. See G.
- [ ] **I/O (READ/PRTF/putc/tool calls)**: IN PROGRESS, `feat/05b-io`.
- [ ] **Self-host**: IN PROGRESS, `feat/05b-selfhost-paging`. One-liner and if/else compiled
  on the machine exactly (v2-reach weights, code paging); the loop compile is not done.
- [ ] **Self-emulation (any depth) and host-embed**: IN PROGRESS, `feat/05b-emulation`; code
  only, no results.
- [ ] **Doom**: not reachable with the current memory representation (1,048 exact steps, then
  code set too large; `SELFHOST_05B.md` on its branch).
- [ ] **CIF certification beyond the battery**: corpus88 queued. Assumption A5 (silu) is
  REFUTED on this torch (`ca-cif-impl-cpu-2of8`, `ca-cif-impl-cuda`); widen it and re-run.

## B. llmvm-fp64 — full-data gaps (column otherwise complete)

- [x] **Own-forward loopsum machine gate** — PASS 2026-11-23: 143/143 trace rows and
  44/44 ordered writes exact, 2,630,027 machine-steps, 5,437 s; the `--loop` battery is
  now 6/6 (`analysis/ownforward/fp64_loop_battery_2026_11_23.log`)
- [x] **1,096-corpus per-step state traces** — the 1096/1096 compares exit code + stdout,
  NOT per-step register state (matrix cell says so); a per-step full-corpus run at
  ~800 steps/s ≈ 55 h CPU (batched-lane verify would cut it — unmeasured)
  - **DONE 2026-11-23:** full corpus in one code image through the tier-2 core: 1096/1096 accepted, 84,908/84,908 steps exact on (pc,AX,SP,BP), memory checked at every K=64 checkpoint (48,223 cells, 0 mismatches); the stock shipped step() at B=1 matches the same draft on all 84,908 steps (`SPECDECODE_E2E_THROUGHPUT.md`)
- [x] **Spec-decode on the FULL corpus** — the e2e battery was 1.79M steps ≈ 13× corpus
  steps; a corpus-labeled run (per-program accepted-rates) not separately recorded
  - **DONE 2026-11-23:** same run — per-program accept verdicts recorded for all 1,096
- [x] **Tier-2 milestone B: the compact-cell verifier** — ABI bridge *specified exactly*
  (byte-encoded PC i↔8i, branch retarget, LEA/ENT/ADJ halving exact-only-even-frames,
  compiler-absolute data addrs) but NOT built; until then 0.101–0.123 µs/step stays a
  microbench, not e2e
  - **DONE 2026-11-23:** bridge built and gated (1096/1096 programs, 84,908 steps; AX identical on 68,802, address-isomorphic on 16,106). NEGATIVE result: the compact cell is not a faster tier — 56.7K accepted-steps/s CPU, 22K GPU; a full cell step measured 17.6 µs, so 0.101–0.123 µs/step stays a dispatch microbench. Untested: signed DIV/MOD (corpus has no negative-operand division)
- [x] **CUDA-graph capture** — blocked per-family (shift's host-scalar tensor; divmod op
  unpinned); hoisted-buffer fix identified, not built
  - **DONE 2026-11-23:** works — both blockers were per-call host-to-device copies; fixed in a subclass copy (hf_release untouched, bit-identical on 200,169 cases/op). fp64 verify-only 1.44M accepted-steps/s; end-to-end 140–346K, bound by the Python draft. Shared-GPU numbers, lower bounds
- [x] **Byte-write→word-read** (DONE 2026-11-23 as a DRIVER-SIDE shim `bytecam.py`, not a designed cell: small-C gate passes vs native c4vm32, unshimmed control fails 19/25 lines; the WAD parse itself never needed it — first real byte→word load is doom step 22,052,517). **Designed cell built 2026-11-23 as a variant (`c4_min/bytecell/`, `BYTECELL_MEMORY.md`, not applied to the shipped package):** byte-addressed rows, word store = 4 rows, word read = 4 byte reads summed; cost 217→228 stored, 444→455 unrolled (495 if the 4 heads counted separately), 21→25 distinct values; passes with NO driver shim: small-C gate, 1096/1096 corpus (84,908 steps), and a 200,000-step Doom window across the first byte→word load. Still open: apply to the package; title frame and a continuous run on this machine; fp32 variant; the corpus-wide audited run (700/1,096, 0 differences, in flight)
  - original note: **fp32-Doom-style byte-write→word-read (WAD parse)** — the byte-coherent CAM shim is
  designed, not built; blocks the title frame on min-param machines
- [x] **Title frame on the fp64 machine** (DONE 2026-11-23 with the driver-side shim: all 97,552,051 translated steps (67.77M doom) to HALT verified as 47 digest-linked segments, 66.8 CPU-hours, title line sha 2e883404, stdout == oracle; NOT one continuous process — longest continuous from step 0 is 3,584,000 steps). Still open: one continuous whole-program run (2.5–4 days)
  - original note: **Title frame on the fp64 machine** — 114.9M steps ≈ 57 h at 646/s (or less via
  spec-decode — unmeasured)

- [x] **Byte→word shim on fp32** (2026-11-23, driver-side): small-C gate passes vs the native oracle (unshimmed differs on 19/25 lines); Doom window from a checkpoint at doom step 22,050,000 — 14,665 translated steps, registers equal every step, digests equal, 21.7 steps/s; unshimmed fp32 diverges at doom step 22,052,517 like fp64. No fp32 chain back to step 0
- [x] **One continuous fp64 Doom run from step 0**: 97,552,051 steps boot→HALT in one process
  under sound speculation (1,150 s; 6abc37a5). Re-run under the fixed verifier: PASS
  (`svfix-rerun-doom-boot-halt`, 1,885 s), and on fp64 v2 (`fp64h-doom-boot-halt`). The serial
  plain run (no speculation, one thread) FINISHED 2026-12-17: 97,552,051 translated steps
  (67,768,103 doom) boot→HALT, PC/AX/SP/BP/halt equal to the plain-bytes reference at every step,
  390/390 memory+stdout checks equal, stdout sha `f2a03561` (135,377 bytes), end-state sha
  `d82cfee4` equal on machine and reference; driver-side byte-memory shim; 205,302 s wall. It was
  NOT one process: the box crashed, and the run resumed 3 times from its own checkpoints, each
  resume re-running the reference to the checkpoint step and matching the full-state digest
  (`analysis/doom_fp64_continuous/result_2026-12-17.json`).
- [x] **fp64 E1M1 12 frames under the fixed verifier**: `svfix-rerun-e1m1-12frames` PROVEN
  (2026-11-25: 434,534,400 steps, 12/12 frames == committed) †. The earlier run (96a87267) used the
  pre-fix lane verifier.
- [x] **fp64 step horizon**: fixed in `c4-vm-minflop-v2` (SP/BP wrap; `fp64h-compose-v2`
  PROVEN, no step bound). Package swap pending owner; `fp64h-x4-long-v2` queued.
- [x] **Early Doom segments vs the fixed translator**: the four opcode-34 sites execute 0/0/0/1 times in both traces and the one execution is the final step, so no segment needed a rerun

## C. llmvm-fp32 — full-data gaps

- [x] **Own-forward loopsum gate** — PASS 2026-11-24 (fp32): 143/143 trace rows, 44/44 writes, 2,630,027 emulator machine-steps, 90,812 s (older generator; program uses none of the fixed SHL/SHR/DIVMOD cases)
- [x] **Own-forward divide-bearing machine gate** — PASS 2026-11-24 (fp32): 59/59 trace rows, 19/19 writes, 616,810 emulator machine-steps, 28,324 s (generator predates the SHL/SHR/DIVMOD fix; this program uses none of those cases)
  (5/5 counted without it — verify it landed before citing 6/6)
- [x] **Full 1,096 per-step state traces** — same gap as fp64
  - **DONE 2026-11-23:** fp32: 1096/1096, 84,908/84,908 steps exact, same run
- [x] **Spec-decode tier-2 on fp32** — the sync-free core is machine-agnostic in design,
  not fp32-run
  - **DONE 2026-11-23:** 660K verify / 252K end-to-end accepted-steps/s (vs 43 serial), 0 divergences, shared GPU
- [x] **fp32 vanilla carrier** (2026-11-23: one float32 byte-token carrier — the 0.5B engine retargeted — passes lockstep against the shipped fp32 machine, 86/88 corpus; a separate half-limb build not made. Open: re-vendor the END-park engine to clear loop_sum_0/1)
  - original note: — the Qwen2 vanilla build is fp64-only; the limb-split
  variant is unstarted
- [x] **Self-host bytecode diff at scale** (2026-11-23: no real difference — if/else and loop programs compile on the fp32 machine to bytecode equal to the host's mod 2^32; the earlier finding was a comparison artifact. Minor: the machine emits 4 zero data bytes the host omits)
  - original note: — machine self-compiles larger programs with
  correct semantics but different codegen than host cc (76,657-step compile ran
  correctly; the diff mechanism uncharacterized — the if/else + loop characterization
  run was launched, results not yet harvested/committed)

## D. llmvm-qwen2-doom-gamelogic (d3200) — RETIRED 2026-11-23

Removed from the canonical set by user decision; all items in this section are closed as
not-applicable. Findings: `D3200_GLOGIC_FPS_2026_11_21.md` (step wrong above one byte through the
genuine forward; 8-bit memory; host-driven). Carried forward: port its kernel techniques to the
0.5B only behind a byte-exact gate, since the 0.5B's exactness depends on summation order.

## E. Cross-cutting proofs at less than full scope

- [x] **Host-embedding: corpus-in-host** (2026-11-23, NEGATIVE for the named hosts: no runnable carrier fits ProtGPT3-MSA or APT3-275M; in-host run done in the real Qwen2.5-0.5B checkpoint, 14/14 short programs byte-exact, host outputs destroyed. Open: a host big enough to keep its own function alongside the VM)
  - original note: — placement mechanisms EXECUTED on the real
  checkpoints (depth-zero exact, MoE→dense 3.1e-6, padded head 4.1e-5), but the VM
  corpus has never run INSIDE ProtGPT3-MSA or APT3-275M; blocked on the vanilla weights
  (in flight) + host-native outputs preserved/clobbered measurement (unstarted)
- [x] **SGD attractor: composed-machine level** (DONE 2026-11-23: private lanes restore the 3e-4 basin; composed PC/AX/SP/BP+CAM machine 1096/1096 autoregressive, recovers from σ=1e-3 at lr 1e-4 to 1096/1096. NEGATIVE: with weight decay on, exactness breaks at ~16.5k steps — holds only for wd=0 or shorter runs. Fetch and candidate lanes are fixed plumbing, not learned. `SGD_FULLISA_ATTRACTOR.md`)
  - original note: — full-31-op byte-exact + GD-preserved
  holds at ISA read-out level; the composed PC/stack/memory machine and the corpus
  battery are not attractor-gated; basin narrowed 3× at full width (decision family
  72.9% at σ=1e-3); private-key-lane recovery unattempted
- [x] **RL: lr ceiling** (2026-11-23: with 3 seeds the unlevered baseline holds only to 3e-3 — the earlier 'holds at 1e-2' was one seed; with a normalised graft AND weight decay 0 it holds 320/320 at 3e-1 with nonzero graft gradient, 3/3 seeds, 600 steps; host frozen. Open: horizons past 600 steps; fully trainable host)
  - original note: **RL: lr ceiling above 3e-2** — break at 3e-2 measured; higher lrs only via the
  zero-grad saturation artifact; a genuine above-3e-2 survivor is unmeasured
- [ ] **RL: phrasing generalization** (2026-11-23: 91.1% leave-templates-out CV with a mid-layer mean-pooled read, host frozen; 94.0% with two layers unfrozen at NLL drift −0.005; NOT closed — 13/130 templates fail held out, single author)
  - original note: — 64.2% after augmentation (+15.9pp); not closed
- [x] **RL: stateful circuits** (2026-11-23: two-slot scratchpad and load-modify-store loop exact 9/9 with a stochastic readout written back to memory; routing learned from scratch FAILS, from a weak warm-start 2/3 seeds)
  - original note: **RL: stateful circuit beyond STORE→LOAD+ADD** — one scratchpad shape tested
- [x] **Spec-decode: long-context programs** (2026-11-24, 0.5B v1: the 35 programs of 9,000–32,768
  tokens, 29/35 exact; the 6 others diverge at the same tokens as the plain loop (the age
  limit) and pass with compaction; the 14 long/compacted programs 14/14; `SPECULATION_ALL_MODELS.md` §1)
  - original note: the e2e battery's longest program is far below the 12.5k-position wall
- [x] **Depth-3 ISA self-emulation** (DONE 2026-11-23 on fp64: exit 15 in 1,437,850 machine steps == reference; emulator rewritten as a 27-opcode compiler-ABI interpreter). Still open: depth-3 ALU programs on the machine; port the rewritten emulator to the fp32 package. **2026-11-24:** fp32 depth 3 exit 15, 1,437,850 steps, every step verified by the fp32 machine under sound speculation (fe145633; fixed-verifier re-run `svfix-rerun-selfemu-fp32` 7/7 incl. 5 depth-2 ALU programs)
  - original note: — failed twice (template sizing fixed; deeper bug
  open); deprioritized by user priority (own-forward first), still owed if claimed
- [ ] **Blog: code-block tidying** + final LLM sections re-check once the 0.5B column
  settles (the only un-elaborated TODO + the audit's two remaining FLAGs)

## F. Release mechanics (user decisions, not tests)

- [ ] Push llmvm-fp32 to HF (private; package verified, push script staged)
- [ ] Fast-forward c4_doom `byod-build` onto `byod-demo1-merge`; give c4_doom a backup remote (no remote today)
- [ ] Delete or archive the 8-bit HF repos (`llmvm-minimal`, `llmvm-minparam-runtime`)
- [ ] Create the public `github.com/alexlitz/llmvm` when ready
- [ ] GPU-0 reboot — now OPTIONAL (only 2-GPU fps + browser WebGPU want it)

## Sequencing

The 11-22 dependency list is superseded: its items 1, 2, 4 and 5 are done (see sections A–C and
E). For the current order of work, see section G and `STATE_OF_LLMVM_2026_11_25.md`.

## G. Open work, tracked 2026-12-23 (from FEATURE_MATRIX 2026-12-21 §1, §2, §3, §5) *[draft — AI-written, pending review]*

Brought in line with the 2026-12-21 matrix (`FEATURE_MATRIX.md`, snapshot of 2026-12-21 ~20:20 local) and with the
wave-14 open-cell runs of 2026-12-23 (`CHECKLIST_ONNX_BUNDLER_QUINE.md` §12). Every row names the matrix cell it
follows (§1 = testing checklist × model, §2 = GOALS.md rules, §3 = main table, §3.1 = speed, §5 = open cells). The
matrix and the queue record win over this list. Rows the matrix closed since the 12-18 text are checked and cite
their record; rows still open keep `[ ]` and say what is left. "Does not fit" and "infeasible" are kept apart from
plain "not done" (G.3). Owner decisions are listed once, at the end, in the order of `TODO_2026_12_21.md`. The
2026-12-18 text of this section is in git history.

### G.1 Testing checklist items (matrix §1)

1. **1000+ tests** (matrix §1 row 1)
   - [x] 1,096/1,096 every token: 0.5B (v1, v5c, v5h, v5c+mul, v5i+mul, cmp builds), fp64 F / fp32 F (all builds incl.
     Doom and MoE variants), mixed F `1b63ba67` (`fmixed-c1096-*of4-r2`) and under the dtype plan (`fmixp-c1096-*of4`),
     fp64 R / fp32 R.
   - [x] mixed R: **1,096/1,096** (`rmixed-corpus1096-{0..3}of4`; dtype audit `w8rt-mixed-dtype-audit-c1096-*of8`).
     *(was "88/88 sample only" on 12-18)*
2. **100% autoregressive, standard layers, no external memory or logic** (matrix §1 row 2)
   - [x] 0.5B and the F columns; R columns n.a. by design.
   - [ ] 0.5B past 2^24: host rebasing (opt-in, labelled) needs an owner ruling; re-origin by token routing is not built.
   - [x] mixed F: the fp32 cells run in true float32 under the dtype plan since 2026-12-18 (`core.Compiled(plan=...)`,
     `fmixp-*`; every residual lane bit-identical to the all-fp64 evaluation on corpus88; matrix §6 row 18).
     *(was "every run evaluated the network in float64")*
3. **ONNX export passes the tests** (matrix §1 row 3)
   - [x] 0.5B: v5c `b64acf40` 1,096/1,096 in onnxruntime, nothing skipped (`onnx05b-v5c-c1096-*`); v5i+mul+cmp
     `7621d7b1` as the rank-2 graph 1,096/1,096 (`w8-onnx05b-c4form-ort-c1096-*of4`).
   - [x] fp64 F, fp32 F 1,096/1,096 each (896 dense `fonnx-*-r2` + 200 streaming `pcl-fonnx-*-long-*`).
   - [x] mixed F **1,096/1,096** under the dtype plan: 896 dense `fmixp-onnx-c1096-*of4` + 200 streaming
     `fmixp-onnx-long-{0,1}of2` (matrix §6 row 17). *(was "896/896; the 200 longer streams not run")*
   - [x] 0.5B I/O builds exported with a per-row position mask and gated: v5i, v5i-tool, `7621d7b1` (asm+argv, print,
     stdin sets; 2,367,721 tokens == I/O reference; `w8-onnx05b-io-chain`, `ONNX_05B.md` §4.1).
   - [ ] ONNX with the top-1 MoE routing: item 10.
4. **I/O through the pure AR model** (matrix §1 row 4)
   - [x] 0.5B (v3+io, v5i mid-run input; GPU `io05b-gpu-gate-neural` 17/17); fp64 F, fp32 F (I/O builds, `mpfio-*`
     PROVEN); mixed F neural asm + argv 6/6.
   - [x] mixed F print / stdin sets: neural `08271248` print 6/6, stdin 6/6, asm + argv 6/6, all-fp64
     (`fmixed-neural-io-*`) and under the plan (`fmixp-neural-io-*`). *(was "not run")*
5. **Tool-use I/O** (matrix §1 row 5)
   - [x] 0.5B v3 tool, v5i-tool 5/5, GPU `io05b-gpu-gate-tool` 5/5 (277,695 tokens); F tool sets, Doom
     `fdoom-*-iosets-tool` 6/6, MoE `fmoe-*-iosets-tool` 6/6; mixed `fmixed-iosets-tool-r2` 6/6 and under the plan
     `fmixp-iosets-tool` 6/6.
6. **KV eviction on long runs** (matrix §1 row 6)
   - [x] 0.5B proven exact (v2), v5 10M-token runs; F U1–U5 proven, `hz-int64-horizons` proven; Doom title
     boot→HALT on fp64 F, fp32 F (GPU) and mixed F under the plan (3,568,231,241 tokens each); L2 1,049,360,306
     tokens; L5b to 22.6·10^9 / 27.7·10^9 / 25.6·10^9 outer tokens (fp64 F / fp32 F / mixed F).
   - [x] 0.5B v5i-tool Doom boot: **stopped by owner decision** 2026-12-18 17:44 at 756,742 steps / 26,485,971
     emitted tokens exact (WAD opened, no WAD read reached; one opt-in rebase), `REBUILD_05B_V5_UNBOUNDED.md` §12.6.
   - [x] CPU re-runs of the frame Doom title and L2: **stopped by owner decision**; not results (the GPU runs stand).
   - [x] mixed F long runs under the dtype plan on `1b63ba67`: Doom title boot→HALT 3,568,231,241 tokens; E1M1 walk_7
     41,712,875,400 tokens (`LLMVM_MIXED.md` §5.5, §5.7).
7. **ONNX runtime written in C4 C** (matrix §1 row 7)
   - [x] Native gcc `-m32` build of `c4onnx.c`, every emitted token == reference, 1,096/1,096 on every network: fp64 F,
     fp32 F (`obq-c4onnx-fp64-sel-c1096-*`, `obq-c4onnx-fp32-sel-c1096-*` + `-long6`); 0.5B
     (`w8-c4onnx05b-native-c1096-*of8`); mixed F (`w8mx-c4onnx-native-*`; binary32 negative control PASS).
   - [x] On the reference c4 VM, program 100000, on every network: fp32 F `obq-c4onnx-refvm-fp32-100000` (the
     runtime's own bytecode); fp64 F `hp-bundle-refvm-fp64-100000` (the runtime's bytecode inside a bundle); mixed F
     `w8mx-c4onnx-refvm-100000`; 0.5B `w8-c4onnx05b-refvm-c0-r2` (after the `f32_sqrt` fix; the first run REFUTED,
     record kept). *(was "fp64 on the reference VM; mixed F; the 0.5B" open)*
   - [x] Beyond program 100000 (wave 14, 2026-12-23; `w14oc-c4onnx-refvm-*`, `CHECKLIST_ONNX_BUNDLER_QUINE.md` §12):
     the runtime's own bytecode, outside any bundle, a stated sample — fp64 F: programs 100000, 100100, 100150, 100200,
     101026, **5/5 PROVEN**; fp32 F: 100100, 100150, 100200, 101026, **4/4 PROVEN**; mixed F: 100100, 100150, 100200,
     101026, **4/4 PROVEN**.
   - [ ] The rest of the corpus on the reference c4 VM: a sample only. Per network 5 of 1,096 programs on fp64 F (with
     the earlier one), 5 on fp32 F, 5 on mixed F, 1 on the 0.5B. One program takes 1–3 h on the VM (fp64 F 3,100–3,700 s
     for 141–176 tokens; mixed F 7,306 s; fp32 F 10,265 s; 0.5B 50,452 s), so the whole corpus there is not planned.
8. **Bundler (Python + C4 C), single file** (matrix §1 row 8)
   - [x] Whole test_suite_1000, 1,096/1,096: 0.5B (`w8-bundlers05b-all-{0..5}of6`); mixed F
     (`w8mx-bundlers-all-{0..7}of8`); fp64 F and fp32 F (wave 14, 2026-12-23, `w14oc-bundlers-{fp64,fp32}-all-{0..7}of8`,
     8 shards of 137 programs each): the `system_prompt.c` listing == compiler32, the C4-C bundler's output == the Python
     bundler's byte for byte, the bundle's tokens == the reference stream (2,819,436 per network) and its exit == the
     reference exit mod 256 — **1,096/1,096 on each network** (`results/a_bundlers_whole_corpus.json`). *(was "110/110 every 10th" for fp64 F / fp32 F; "the other 986 programs")*
   - [x] A bundle on the reference c4 VM, program 100000: fp32 F and fp64 F `hp-bundle-refvm-{fp32,fp64}-100000`
     PROVEN (TEST) with the opt-in `above_data` loader and no preset (the 12-18 "local PASS with the `__heap_ptr`
     preset" is superseded; matrix §6 row 22); mixed F: wave 14 `w14oc-bundle-refvm-mixed-100000` PROVEN (176/176 tokens, stdout == native, 8,775 s).
     *(was "mixed F" open)*
   - [x] The C4-C bundler as bytecode on the reference c4 VM == the Python bundler (program 100000): fp32 F (888,016 B),
     mixed F (`w8mx-bundlers-all-0of8`, 866,454 B).
   - [x] The `layout_above_data` loader layout: built as an opt-in (commit 2aa6cb4be). Making it the default: owner
     decision (below).
    - [x] The 0.5B C4-C bundler on the reference VM, program 100000: the first attempt was KILLED_MEMORY at the 5 GB cap;
      done 2026-12-23 with the buffered bundler and no payload copy: output == the Python bundler byte for byte, peak RSS
      1.33 GB (`w14-c4bundler05b-refvm-100000` PROVEN TEST; `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.6).
9. **Quine in C4 C via the model, with runtime + weights + bytecode** (matrix §1 row 9)
   - [x] fp64 F, fp32 F: `quine.c` 766,844 B / 962,428 B; native and reference-VM output == source
     (`obq-quine-refvm-native-mode-r2` for fp32); printed by the frame network on GPU: 691,136,706 / 826,677,006
     tokens == reference, output == source.
   - [x] mixed F built: `quine.c` 968,180 B (`d9e8e1ab…`); native and reference-VM output == source; printed by the
     network on GPU under the plan, 864,540,426 tokens == reference, output == source (`w8mx-quine-gpu-full`);
     through the C4-C runtime, reduced data section: mini-10 534,696 tokens == reference
     (`w8mx-quine-cmodel-reduced-mini10` PROVEN; the mini-40 attempt TIMEOUT, record kept). *(was "mixed F not built")*
   - [x] 0.5B: the quine's printer bytecode on the 0.5B, reduced data section, 547,996 tokens == reference
     (`w8-quine05b-printer-reduced-plain`). The full 0.5B quine is not built: infeasible (G.3). *(was "0.5B not built")*
   - [ ] Through the C4-C runtime at full size: not run on any network (fp32 F and mixed F infeasible as built, > 19 days
     *derived*; fp64 F not estimated). The reduced-data gate through the C4-C runtime has no record on fp64 F / fp32 F.
10. **Vanilla transformer: MoE, SwiGLU, vanilla attention; ONNX** (matrix §1 row 10, §3 MoE row)
    - [x] F MoE variants proven: `68fc2cb9` (`fmoe-fp64-check`, `-r2`), `3adb06f6` (`fmoe-fp32-check-r2`), mixed
      `d9005919` (`w8mx-moe-check-allfp64`; under the plan unconditionally `w8mx-moe-check-plan-h`); measured
      1,096/1,096 each (mixed routed under the plan). *(was "a MoE variant of mixed" open)*
    - - [x] ONNX of the MoE routing itself (2026-12-23, wave 14: top-1 routing in the graph, one streaming-KV graph,
   1,096/1,096 on fp64 `68fc2cb9`, fp32 `3adb06f6`, mixed `d9005919`; `w14-onnx-moe-*`;
   `CHECKLIST_ONNX_BUNDLER_QUINE.md` §11).
    - [ ] 0.5B is a dense stock config: owner decision whether that satisfies the item.
    - [ ] Stock-Qwen2 code (softmax1 + ALiBi) on the F columns; a stock-code carrier on mixed R (matrix §2).

### G.2 Beyond the checklist (matrix §2, §3, §3.1, §5)

- [x] Self-host L1–L4 on fp64 R and fp32 R; mixed R L1 3/3 and L2–L4 (`w8rt-mixed-selfhost-l2-r2`, `-l3a`, `-l3b`,
  `-l4`) (matrix §2 self-host).
- [x] Frames, L2 on GPU: fp64 F (bounded I/O build) and fp32 F (unbounded build), listing == compiler32; fp64 F L3a
  3/3 with a host-assisted link (compiler32's symbol table).
- [x] Frames, host-link-free chain (unbounded builds, GPU): L2 901,932,921 tokens (C1 == C0), L3a 3/3, L3b C2 == C1,
  L4 3/3 on fp64 F, fp32 F and mixed F under the plan (matrix §2 self-host; `SELFHOST_LEVELS.md` §12.3). *(was "fp32
  L3a; L3b and L4; mixed F and mixed R L2+" open)*
- [x] L5b on the frame networks (the network evaluating its own stored weights, bit-exact): fp64 F imm2, addsi (bounded)
  and cnt5 (unbounded, 22,642,301,046 outer tokens; bounded cnt5 REFUTED at the 2^34 memory-age horizon, record kept);
  fp32 F imm2, addsi, cnt5 (27,718,828,061); mixed F under the plan (S0/S2 1,096/1,096; S4 imm2 / addsi / cnt5 on GPU)
  (matrix §2 self-emulate).
- [x] L5b on the R columns: fp64 R, fp32 R, mixed R, imm2 71/71, addsi 246/246, cnt5 771/771 each (`w8rt-l5b-*`)
  (matrix §2). *(was "L5b on the R columns and on mixed" open)*
- [ ] L5a on the frame networks: not done on fp64 F, fp32 F, mixed F (matrix §5).
- [x] Horizons pinned (`HORIZONS.md`; `hz-*` records).
- [x] Non-Doom unbounded I/O builds: `in_wrap=True` built as an opt-in (INIDX wraps at 2^22; defaults byte-identical,
  2026-12-18) (matrix Builds). [ ] Owner decides whether it becomes the default (changes six default fingerprints) or
  the "start at a multiple of 2^22" precondition stays.
- [x] Faithful E1M1 image `doom_fidelity.c4img` (26/26 == native linuxdoom on the reference VM).
- [x] Faithful E1M1 through the networks, verified by the network on GPU (matrix §3 faithful-image row): fp64 F —
  script 1–25, lean 1–10, walk_7 1–110, combat_7 1–100, one unseeded stream boot → walk_7 frames 0–110 111/111
  (63,699,955,200 tokens from step 0); fp32 F — the same sets, streams == fp64 F's, unseeded 0–110 111/111; mixed F
  under the plan — script 1–25, lean 1–10, walk_7 1–80, combat_7 1–100, unseeded boot frames 0–1. *(was "Faithful E1M1
  on fp32 F, mixed F" open)*
- [x] Faithful E1M1 under the R packages' sound verifier (the packages' step code, not the network): mixed R script
  0–25 26/26, walk_7 0–120 121/121, combat_7 0–200 201/201; fp32 R walk_7 121/121; fp64 R combat_7 201/201
  (`w8rt-faithful-*`).
- [ ] Still open on the faithful image (matrix §5): mixed F — the unseeded boot past frame 1 (the 2.1M-row attempt ran
  out of GPU memory), walk_7 past frame 80 under the plan; unseeded combat_7 / script streams (every run replays key
  traces); frames past 110 (walk_7) / 100 (combat_7); live keyboard input.
- [x] Ported-step realtime pipeline (a ported step function that re-checks every step; not the network): C1′ walk_7
  600 frames 121.7–187.2 fps; 25.9 → 11.9 ns per step per CPU thread; the C1′ control proven
  (`mirror-c1prime-control-z3`) (matrix §3.1, §4).
- [x] Network Doom speed through the network (matrix §3.1): 35 fps on two GPUs by decode wall with evaluator v14 on the
  fewer-steps images (38.1–38.5 / 40.6–41.8; 33.7–34.2 / 35.9–36.5 with warm-worker start-up); one GPU 21.46 / 23.75;
  the faithful image 3.46 verified fps on one GPU (v13).
- [ ] Network Doom speed, open parts (matrix §5): evaluators v10–v14 not built for fp64 / mixed (sink cells, two-part
  plan); `e8d9b910` under 35 fps once warm-worker start-up is counted; v14's record-mode paths tested, not proven; the
  faithful image on two GPUs not measured; continue or stop: owner decision.
- [x] mixed R Doom: `rmixed-doom-boot-halt`, `rmixed-e1m1-12frames` PROVEN (TEST).
- [x] mixed F step core: proven in both configurations by the r4 split (8 records,
  `fmixed-stepcore-z3-{plan,allfp64}-r4-*`); the `-r2` / `-r3` INCONCLUSIVE records stand (matrix §2, §6 row 19).
  *(was "INCONCLUSIVE, being re-queued in parts; `-allfp64-r3` running")*
- [x] fp32 F signed DIV/MOD step cores PROVEN (`sdm-frames-fp32-stepcore-{div,mod}-r2`,
  `fdoom-fp32-stepcore-z3-{div,mod}-r2`, `-nodiv`).
- [x] 0.5B signed setup `sdm-05b-l2-*of32` PROVEN 32/32 (crash-window REFUTED records void); `sdm-05b-l23-r2`,
  `-gpu-edge`, `-cpu-battery`, `-gpu-corpus88-r3` PROVEN.
- [x] 0.5B v5 + `mul` merged (b2901d160); v5i+mul+cmp edge 20,402/20,402.
- [ ] 0.5B certifier: a corpus88 run on the v5i line is not run; the certified interval forward certified 11/11 programs
  (matrix §1 row 1, TODO Known limits). The 8 comparison-flag programs of v5c+mul were not certified on that build (the
  12-18 text of this section); the recommended cmp build `7621d7b1` carries the corpus 1,096/1,096 and the divide edge
  set 20,402/20,402.
- [x] FEATURE_MATRIX final pass (2026-12-18) and the 2026-12-21 consistency pass (seven columns; §5 rebuilt).
- [x] This section brought in line with the 12-21 matrix (2026-12-23).

### G.3 Cannot be closed on the current build, and older open items

- [ ] 0.5B self-host L2 and above, and L5b: do not fit (36,951 input rows > N_MAX 1,024 on v3; live set); ISA depth 3
  (`code_set_too_large`); positions past 2^24 without rebasing (matrix §5).
- [ ] The full 0.5B quine: infeasible (1,024-row input section; ~3.3·10^10 tokens, *derived*; `CHECKLIST_ONNX_BUNDLER_QUINE.md`
  §9.4).
- [ ] The quine through the C4-C runtime at full size on fp32 F / mixed F: infeasible as built (> 19 days, *derived*).
- [ ] 0.5B SGD stability: v4 not stable on DIV/MOD; `bounded_decode` keeps σ=1e-5 off the divide; a re-quantizing
  divide is design only (matrix §3 SGD-stable row).
- [ ] Streaming CIF for programs > 5K tokens.
- [ ] `SPEC_05B_EVERYWHERE` §10 not-done list.
- [ ] RL phrasing generalization (91.1% held-out; §E).
- [ ] Blog update against the final matrix: the 12-21 pass fixed six places (matrix §6 rows 33–38). `BLOG_SPEC.md` still
  says 30 tokens per VM step ("we end up writing 30 tokens for each VM step"); the canonical frame is 35.
- [ ] Drop `+ b"\0"` in `api.compile_on_machine` (`api.py:202` on `minflop-canonical` ce8a9c65c; `SELFHOST_LEVELS.md` §4.1).
- [ ] Clean up leftover worktrees: owner decision (`TODO_2026_12_21.md`: 42 + 63 directories, nothing deleted). Do not
  touch `~/c4_runs/doom_fp64_continuous`.

Owner decisions (as in `TODO_2026_12_21.md`):
- [ ] Rebasing past 2^24 on the 0.5B (host re-rotation) vs re-origin by token routing.
- [ ] Approve the frame-network Doom design (9-token entries, four opcode tokens, reserved input rows) and the opt-in C1′
  rule; C1′ default for the ported realtime pipeline.
- [ ] Which 0.5B version is canonical (recommendation: v5i + MUL + cmp `7621d7b1`).
- [ ] Canonical Doom image: the faithful image `doom_fidelity.c4img` vs a fewer-steps image (`ff751b71`).
- [ ] `in_wrap` default for the non-Doom unbounded I/O frame builds.
- [ ] `above_data` loader default (the bundle-on-reference-VM passes depend on the opt-in layout).
- [ ] Whether dense 0.5B satisfies "MoE" in `TESTING_CHECKLIST.md`.
- [x] Extend the fp64 / fp32 bundler gates from 110 to 1,096: **done 2026-12-23** (wave 14: 1,096/1,096 on each network, `w14oc-bundlers-{fp64,fp32}-all-{0..7}of8`); nothing left to decide.
- [ ] Compact translation in the native pipeline (driver-side choice, 31% fewer steps on the faithful image).
- [ ] Continue the network speed work, or stop.
- [ ] `llmvm-mixed`: name; variant of llmvm-fp32 or a fourth canonical model; package status (local, not uploaded).
- [ ] Worktree cleanup.
- [ ] Browser deploy: the faithful-image page to `/doom/canonical/` or not; opening `/doom/` publicly.
- [ ] Release: GitHub repo, Hugging Face uploads (0.5B; llmvm-fp32 v2 signed; fp64 v1→v2→v3 swap; the live fp64 card's
  stale claims), model cards, LICENSE.
- [ ] Ship the frame builds as package versions (`MINPARAM_35BYTE_FRAMES.md` §9, `FRAMES_UNBOUNDED_EVICTION.md` §8).
- [ ] Hardware checks: memory test and `e2fsck` (RAM shows 62 GB of 125; direct cuda:0 → cuda:1 copies return zeros).
- [ ] Awaiting the owner: the "Doc Store" question (what should go there; nothing uploaded).
- [ ] Drop `+ b"\0"` in `api.compile_on_machine`.
- [ ] c4_doom `byod-build` fast-forward + backup remote; delete/archive the 8-bit HF repos; public `alexlitz/llmvm` repo.
