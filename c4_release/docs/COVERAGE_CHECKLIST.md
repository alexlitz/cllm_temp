# Coverage checklist — every place a test exists but NOT on the full data (2026-11-22)

The complement of the feature matrix: **each row = a claim currently backed by a partial
sample, with the full-data test named and its status.** Everything here is measured-where-
stated; unchecked boxes are real gaps, not formatting. Sequenced by dependency.

## A. The canonical 0.5B (llmvm-qwen2.5-0.5b)

- [x] **Full 1,096 corpus at 100%** (2026-11-24: DONE — 1,096/1,096 through the package's literal generate loop (1,065 plain + 31 with compaction); v2 re-gated; 6 deep-recursion programs need compaction (memory-head age limit)) — now at **1,070/1,096 (97.6%)**; all 26 non-passes at
  the single ~12.5k-position multi-mechanism wall (park decay fixed at probe level,
  phase drift compensated to ~10.4k, cmp-emission saturated-tie class open).
  - [x] Wall fixed by END-anchored parking instead (park zero-crossing at 13,603 tokens; the store re-anchor would not have helped) — 88/88 on the 88-corpus, 450/451/750 pass
  - [x] (superseded) Implement the **re-anchor protocol** (`AUTONOMOUS_REANCHOR_DESIGN.md`, designed:
    chained N=1 last-store re-emission on MNP rows; surgical wiring; zero extra LUT units)
  - [ ] Gate: 88-corpus ≥ 86/88 **and** 450/451 pass on the re-anchored build
  - [ ] Post-re-anchor **1,096 rerun** (target ≥ 99%; payoff quantified: 26 programs,
    3 families, 1 mechanism class)
  - [ ] Fallback if re-anchor fights the frame format: full rope-lane audit at 13k+
- [x] **Per-step state traces on the full corpus** (DONE 2026-11-23: the validator already compares every frame token against the reference trace, so a pass IS a full-state match at every step; a step-weighted view was added to the runner — the 1,070/1,096 run is 51,056/80,524 steps = 63.4%)
  - original note: — the 1,070/1,096 checks emitted
  tokens/frames; a full per-step (pc,AX,SP,BP,MEM) trace comparison over all 1,096 is not
  separately recorded
- [x] **Lineage reconciliation** (DONE 2026-11-23: no merge needed — 34 mainline fixtures on the END-anchored lineage build: 29 exact vs the word reference, 4 more exact vs the byte-coherent oracle, func_array is a word-semantics fixture that does not terminate under byte-coherent memory; `AUTONOMOUS_ENDPARK_A1_A3.md`)
  - original note: — mainline's cmp-rows-29-32 / lc_pos / fetch2-L1h6 vs the
  divmod base's LEA/MUL/SHL/SHR/DIV/MOD into ONE build (divmod_base = base of record;
  mainline = mechanism lab; merge owed)
- [x] **The composed VM's DIV/MOD on a real operand battery** (2026-11-24: DONE on v2 — 464 former failures + fresh 5,200 battery all exact on CPU and GPU; edge set 20,402/20,402; digit steps + FMA-aware setup PROVEN) — (2026-11-23: RAN on the 0.5B: 7,368/7,832 random-operand programs exact; all 464 failures are a step-2 stack-byte fault BEFORE the divide (fix in progress, `fix/05b-step2-stk-byte`); radix-16 digit steps PROVEN by Z3 on the real weights (`proof/05b-radix16-divide`). Separately, the Newton unit's own battery is complete 260,000/260,000.) Original note: the 0.5B's divide is a radix-16 long-division construction (`divide_radix16_divmod.py`, 9f4b5873), NOT the Newton unit on autonomous/divide-05b; it has only been exercised on tens of operand pairs (the 34-program gate + corpus). Replay the Newton unit's `edge_pairs()` (10,201 pairs) and `battery_pairs()` against the composed VM. Note: that edge set found two defects in the Newton unit's previously "closed" core that sparse gates had missed
- [ ] **Self-host** — blocked until the corpus is at 100% and the ISA carrier is final
- [ ] **Self-emulation (any depth)** — needs the complete carrier
- [ ] **Doom steps** — after self-host: init prefix → title frame → gameplay, all owed
- [x] **Spec-decode tier on the 0.5B** (2026-11-24: DONE — sound greedy chunked verify, 968 tok/s B=1 GPU, 6,569 tok/s 64 lanes; 1,096/1,096; SPECULATION_ALL_MODELS.md) — planned consumer; nothing measured
- [x] **Throughput post-optimization** (2026-11-24: DONE — lean runner 70 tok/s CPU, 170 tok/s GPU graph; speculation above; CANONICAL_FASTPATHS.md) — 1.05 steps/s is the pre-optimization baseline;
  the 196K/s tier is min-param-side only
- [x] **Stability of the final 0.5B weights** (2026-11-23, `A5_CANONICAL_05B_BASIN.md`): NOT stable — the gate survives ~10 weights moved by one float32 ulp, 0/34 with all moved; 0/34 across σ=1e-5…1e-2; one recovery run diverged; exactness also depends on summation order (37/6,089 positions change under a reordered sparse matmul). CPU only. Open: cross-device/backend reproducibility of the byte-exact results; Lipschitz estimate
  - original note: — the #910 construction is proven on
  op-subset + full-ISA-readout level, but the FINAL 0.5B weights have not been
  attractor-gated (recovery σ-sweep, basin, Lipschitz)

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
- [x] **One continuous fp64 Doom run from step 0** (2026-11-24: DONE under sound speculation — 97,552,051 steps boot->HALT in one process, 1,150 s, title 2e883404; the serial plain run continues as extra evidence) — IN FLIGHT: detached single process, 500,000 / 97,552,051 translated steps verified at last report (417 steps/s ≈ 2.7 days); progress in `~/c4_runs/doom_fp64_continuous/progress.json`; resume with `c4_min/doom_minparam/launch_continuous_fp64.sh`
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
- [ ] **Spec-decode: 450/451-class long-context programs** — the e2e battery's longest
  program is far below the 12.5k-position wall; spec-decode behavior AT the wall is
  unmeasured
- [x] **Depth-3 ISA self-emulation** (DONE 2026-11-23 on fp64: exit 15 in 1,437,850 machine steps == reference; emulator rewritten as a 27-opcode compiler-ABI interpreter). Still open: depth-3 ALU programs on the machine; port the rewritten emulator to the fp32 package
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

## Sequencing (dependency order)

1. Vanilla: corpus gate + STK-ENT → fp32 variant → weights materialized
2. Host-embed: corpus-in-host (E) — unblocked by (1)
3. 0.5B: re-anchor (A) → 1,096 rerun → lineage merge → self-host → self-emu → Doom
4. fp64/fp32: per-step full-corpus traces (B/C) — batched-lane verify makes these cheap
5. Divide: 200k battery → COMPLETE (the standalone unit's final cell)
6. Everything in E after its blocker lands; F anytime


## G. Open work, tracked 2026-11-24 *[draft — AI-written, pending review]*

In flight (agent branches):
- [ ] fp64/fp32 35-byte-token frames with every unit as a weight cell (`feat/minparam-35byte-frames`)
- [ ] 0.5B I/O, tool-call + neural modes (`feat/05b-io`)
- [ ] 0.5B self-host via code paging + initial-memory section; Doom on 0.5B (`feat/05b-selfhost-paging`)
- [ ] 0.5B emulation A–D incl. host-embed into a larger Qwen (`feat/05b-emulation`)
- [ ] 0.5B blog-style KV eviction + dominance proof; test whether it removes the >12K-token read limit (`feat/05b-kv-eviction`)
- [ ] Prove everything remaining incl. all optimizations (`proof/complete-all`)
- [ ] fp32 Doom boot->HALT + gameplay; fp32 and 0.5B SGD-stable (`feat/fp32-doom-and-sgd`)
- [ ] Web demo where the fp64 machine verifies every step in the browser (`feat/web-canonical-demo`)
- [ ] Train from random weights to byte-exact (`train/byteexact-from-random`)

Not yet assigned:
- [ ] 0.5B divide is not token-order-invariant: under a legal fp32 summation order (positive products first) `mod_below` emits 0 instead of 254 at position 111 (`ca-cif-ordercex-divgate-posfirst`). Localized to L21 down_proj (the decode 'high' bank: Σ|unit outputs| per row ≈ 3.98×2^24 grid units, so partial sums leave the fp32 grid); stage-1 borrow rows likewise (3.75×2^24). Fix needs every divide down_proj row ≤ 2^24 grid: split rows across ≥4 channels (only 1 free of 896), a hierarchical decode (+1 layer — none spare in the stock 24), or integer-offset steps (needs exact-integer inputs). A divide redesign, after v3 lands. CSR/COO/GPU orders pass.
- [ ] fp64 step horizon: SP/BP not wrapped to 32 bits → exact only for 524,285 steps (proven); wrap them in the cell and re-prove
- [ ] 0.5B memory head: reads of writes older than ~12K tokens lose to fresh zero sinks (design conflict) — redesign if KV eviction doesn't remove it
- [ ] Realtime Doom on a canonical model (now ~130K verified steps/s ≈ 3–4 min/frame on fp64 CPU; needs GPU verify, step-fold, megakernel)
- [ ] Apply the memory-wording fixes to the places listed in CHORE_SHIM_DOOMPAGE_CLEANUPS.md (package docstrings, CLEVER_MINFLOP_HEAP_SCALE.md, space/app.py, STATUS_MAP F20)
- [ ] Refresh STATUS_MAP and FEATURE_MATRIX stale rows (0.5B "Max throughput 1.05 steps/s", "Proofs 128/128", "Step anatomy", fp32 "Doom", "Self-host speed") once wave 3 lands
- [ ] Blog update with this week's results (draft sentences in CHORE_SHIM_DOOMPAGE_CLEANUPS.md; Doom-in-19-min, gameplay, v2, speculation, proofs)

Owner decisions pending:
- [ ] Upload llmvm-qwen2.5-0.5b v2 and llmvm-fp32 to HF (private)
- [ ] Open `/doom/` publicly (now behind login; note the 172.16/12 allow-list path)
- [ ] Website: link to sections of blog posts (needs heading ids in the blog template — also recommended by the zoo work)
- [ ] Emulation Frontier: publish the zoo branch `zoo-specs-and-links`; pricing branch decisions (backfill, sources, matching, cadence, merge with serving/track.py)
