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

## G. Open work, tracked 2026-12-17 (rewritten from FEATURE_MATRIX §1–2, in the order of `PLAN_2DAY_2026_12_17.md`) *[draft — AI-written, pending review]*

Queue and run-log states: snapshot 2026-12-17 ~18:10 local. Column names as in `FEATURE_MATRIX.md`:
0.5B, fp64 F / fp32 F (frame networks), fp64 R / fp32 R (runtime packages). Superseded 12-05 text is in
git history.

### G.1 Testing checklist items (PLAN §1 order)

1. **1000+ tests**
   - [x] 1,096/1,096 every token on every column (0.5B v1/v5c/v5h; F base, I/O, unbounded, signed, Doom
     and MoE variants; R per-step 84,908/84,908). FEATURE_MATRIX §1 row 1.
2. **100% autoregressive, standard layers, no external memory or logic**
   - [x] 0.5B and F met; R n.a. by design (evidence per cell, FEATURE_MATRIX §1 row 2).
   - [ ] 0.5B past 2^24: rebasing re-rotates keys on the host (labelled opt-in, used by the v5 Doom run).
     Open: owner ruling, or re-origin by token routing (`REBUILD_05B_V5_UNBOUNDED.md` §12.4, not built).
3. **ONNX export passes the tests**
   - [ ] F: **IN PROGRESS** (`proof/close-open-2026-12`): fp64 896/1,096 (≤ 3,000 tokens), fp32 1,032/1,096
     (≤ 8,000 tokens); the 200 / 64 long programs need sharding by length or a KV-cache ONNX decoder.
   - [ ] 0.5B: not run. Owner `feat/frames-selfhost-gpu` part 2 (no committed result).
4. **I/O through the pure AR model**
   - [x] 0.5B (v3+io, v5i mid-run input) and F (I/O builds, `mpfio-*` PROVEN).
   - [ ] 0.5B GPU gates `io05b-gpu-gate-{neural,tool}`: pending in the queue since 11-25.
5. **Tool-use I/O**
   - [x] 0.5B v3 tool mode, v5i-tool 5/5; F tool sets + Doom variant `fdoom-*-iosets-tool` 6/6, `-io-gate-r2` 1/1.
   - [ ] MoE variant `fmoe-{fp64,fp32}-iosets-tool`: **running** (`feat/frames-e1m1-moe`).
6. **KV eviction on long runs**
   - [x] 0.5B PROVEN exact (v2), v5 10M-token runs; F U1–U5 PROVEN, 10.7M-token runs, E1M1 2.0G tokens exact.
   - [ ] F Doom title to HALT: **running** (fp64 416.7M, fp32 457.2M of 3,568,231,241 tokens exact;
     `~/c4_runs/frames_doom/`). Owner: detached runs; `proof/close-open-2026-12` collects.
   - [ ] 0.5B v5i-tool Doom boot: **running** (run 4, 4.97M tokens exact; `rebuild/05b-v5c-input`).
7. **ONNX runtime written in C4 C**
   - [ ] Not built for any canonical model. **IN PROGRESS** `feat/checklist-onnx-bundler-quine` (no
     committed result). Gate: tokens == onnxruntime == reference on the corpus.
8. **Bundler (Python + C4 C), single file**
   - [ ] Not built for canonical models (July CHK4 was a retired substrate). Same branch.
9. **Quine in C4 C via the model, with runtime + weights + bytecode**
   - [ ] Not built for canonical models (July CHK5 was a retired substrate). Same branch.
10. **Vanilla transformer: MoE, SwiGLU, vanilla attention; ONNX**
    - [x] F MoE variants PROVEN (`fmoe-fp64-check`/`-r2`, `fmoe-fp32-check-r2`), 1,096/1,096 each.
    - [ ] ONNX of the MoE routing itself (top-1 If/Gather) not done; the ONNX graph is the all-cells form.
    - [ ] 0.5B is a dense stock config (no MoE layer): owner decision whether that satisfies the item.

### G.2 Beyond the checklist (PLAN §2 order)

- [x] Self-host L2–L4, runtime form: fp64 R and fp32 R (fp32 L3b and L4 PROVEN 2026-12-17, `feat/selfhost-levels-rerun`).
- [ ] Self-host L2 on the frame networks: **IN PROGRESS** — fp64 F 140,000,000 tokens exact (CPU,
  `~/c4_runs/selfhost_rerun/frames_fp64_l2`), fp32 F unbounded build 10,000,480 tokens exact; GPU path
  `feat/frames-selfhost-gpu`. Gate: listing == host.
- [ ] Frames L3/L4: need a linker without the host compiler (compiler emits its symbol table, or native
  PRTF/READ ops in a frame build). Not started.
- [ ] L5b (exact network emulating itself, fp64 on fp64, fp32 on fp32): **IN PROGRESS** `feat/selfsim-l5b`
  (no committed result). Frames L5a (own-forward on frames): not built.
- [ ] Faithful Doom port: **IN PROGRESS** `fix/doom-port-fidelity` — 4 unmasked angle shifts patched in a
  separate image (`8988d0bf`, `DOOM_MIRROR_DRAFT.md` §15); the signed-compare / sprite-rotation /
  unsigned-division sites of §15.3 open.
- [ ] Doom on the frame networks (title): running (G.1 item 6).
- [ ] Doom gameplay through the real network: fp64 F frames 1–3 verified, 0.00156 fps
  (`DOOM_REAL_VERIFY.md` §0.1, merged). Open: native mirror draft hooked to the GPU frame evaluator; a
  lane crossing an fd-0 read; fp32 F E1M1; the MoE evaluator path on GPU.
- [ ] Ported-step realtime pipeline + interactivity: **IN PROGRESS** `perf/doom-mirror-draft` — 41.02 fps
  contended (C1′, port verifier); patched-image soak ran 660 s / 6,752 frames with no rejection, but at
  10.2 fps under memory pressure (commit 29297f03). Open: soak on a quiet host with bounded RSS; owner
  approval of C1′.
- [ ] `perf/doom-realtime-2` docs (mx 13.13 fps, mixed-precision proofs PROVEN) are not on minflop-canonical: merge the doc.
- [ ] Doom boot on the 0.5B: running (G.1 item 6); first WAD read at ~25.5M positions needs rebasing (owner ruling).
- [ ] 0.5B v5 + `mul` (+ `cmp`): **IN PROGRESS** `rebuild/05b-v5-mul` — gates pass on v5c+mul and v5i+mul,
  proofs re-run PROVEN; `v5mul-*` CIF jobs pending/running; recommendation drafted (§5 there).
- [ ] Open proofs (owner `proof/close-open-2026-12`):
  - fp32 F signed DIV/MOD step core: `sdm-frames-fp32-stepcore-divmod` and `fdoom-fp32-stepcore-z3-divmod`
    INCONCLUSIVE (Z3 `unknown` at assembly); `fdoom-fp32-stepcore-z3-nodiv` pending.
  - 0.5B signed setup `sdm-05b-l2-*of32`: 18/32 PROVEN; shards 1, 11, 12, 19, 20, 24 REFUTED on 12-06 (crash
    window, one-line logs) and 18, 21–23, 25, 27–29 unreadable — re-run all 14 before citing.
  - `sdm-05b-l23`, `-gpu-edge`, `-cpu-battery` pending; `sdm-05b-gpu-corpus88-r2` harness failure (0 forwards).
  - `ogmul-cif-c88-short-*` 16/16 INCONCLUSIVE on v4 (explained in `REBUILD_05B_V5_MUL.md`: memory reads + a
    certifier bug, fixed); `ogmul-recfib-lean-cpu-{a,b}` pending.
- [x] FEATURE_MATRIX complete and current: rewritten 2026-12-17 with five columns and the checklist /
  rules sections (`docs/feature-matrix-2026-12-17`). Final pass on day 2 when in-flight results land.

### G.3 Still open from the 12-05 list (not in the plan)

- [ ] 0.5B memory latest-wins certification on v4 (OG-4): closed only by v5's design (v5-mul branch).
- [ ] 0.5B self-host L2+ and L5b do not fit (input rows, live set).
- [ ] 0.5B SGD attractor: needs a re-quantizing divide (design only).
- [ ] Streaming CIF for programs > 5K tokens.
- [ ] `SPEC_05B_EVERYWHERE` §10 not-done list.
- [ ] RL phrasing generalization (91.1 % held-out).
- [ ] Blog update; BLOG_SPEC 30→35-token frame update (`MINPARAM_35BYTE_FRAMES.md` §10.1).
- [ ] `FRAMES_DOOM.md` result placeholders (`__FP64_RUN__` etc.) unfilled; `FRAMES_E1M1_MOE.md` not yet on minflop-canonical.
- [ ] Clean up leftover worktrees (do not touch `~/c4_runs/doom_fp64_continuous`).

Owner decisions:
- [ ] Rebasing past 2^24 on the 0.5B (host-side RoPE re-rotation) vs re-origin by token routing.
- [ ] Approve the frame-network Doom design (9-token entries, 4 opcode tokens, reserved input rows) and the opt-in C1′ rule.
- [ ] Which 0.5B version is canonical (v4 / v4+`mul` / v5c / v5h / v5i / v5i+mul); v5 changes the prompt protocol and requires eviction.
- [ ] Make the faithful (angle-patched) Doom image canonical.
- [ ] HF uploads (private): 0.5B, llmvm-fp32 (v2 signed), fp64 v1→v2→v3 swap; fix the live fp64 card's stale claims; LICENSE.
- [ ] Ship the frame builds as package versions (`MINPARAM_35BYTE_FRAMES.md` §9, `FRAMES_UNBOUNDED_EVICTION.md` §8).
- [ ] Drop `+ b"\0"` in `api.compile_on_machine` (`SELFHOST_LEVELS.md` §4.1).
- [ ] Open `/doom/` and `/doom/canonical/` publicly; website heading ids.
- [ ] c4_doom `byod-build` fast-forward + backup remote; delete/archive the 8-bit HF repos; public `alexlitz/llmvm` repo.
