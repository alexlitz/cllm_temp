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
  plain run (`~/c4_runs/doom_fp64_continuous/`) continues as extra evidence; it has no
  committed result yet.
- [ ] **fp64 E1M1 12 frames under the fixed verifier**: queued (`svfix-rerun-e1m1-12frames`).
  The recorded run (96a87267) used the pre-fix lane verifier.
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

## G. Open work, tracked 2026-11-25 *[draft — AI-written, pending review]*

Done since the 11-24 list (merged into `minflop-canonical`):
- [x] 0.5B blog-style KV eviction + dominance proof (`feat/05b-kv-eviction`, 78cc1448). It is
  exact and PROVEN, but it cannot remove the >12K read limit; instead it bounds that limit
  from above at 12,070.
- [x] Prove everything remaining (`proof/complete-all`, 66b60be1; `PROOF_COMPLETE_ALL.md`,
  `PROOF_LEDGER_2026_11_24.md`). Still running: CIF corpus88, A1 interp re-run, opt passes.
- [x] Web demo where the fp64 step verifies every step in the browser (`feat/web-canonical-demo`,
  dcbfee5c). The fixed JS verifier was redeployed and gated (7efa493c, not yet merged).
- [x] Speculation verifier soundness: 6 holes fixed, headline re-runs stand
  (`fix/spec-verifier-soundness`, dcd7b49c).
- [x] fp64 step horizon: SP/BP wrap cell, new package `c4-vm-minflop-v2` (de299fe8).
- [x] Memory-wording fixes (CAM latest-wins from the cell's code) in the package docstrings,
  `CLEVER_MINFLOP_HEAP_SCALE.md` and `space/app.py` (473182f3, 8a391108). The 0.5B is not affected.
- [x] Refresh STATUS_MAP and FEATURE_MATRIX stale rows (this branch, `docs/refresh-2026-11-25`).

In flight (agent branches; latest committed numbers in `STATUS_MAP_2026_11_25.md`):
- [ ] fp64/fp32 35-byte-token frames with every unit a weight cell (`feat/minparam-35byte-frames`
  631285b5): 88/88 and 1,096/1,096 on both; the fp32 step-core proof is running.
- [ ] 0.5B I/O, tool-call and neural modes (`feat/05b-io` 20d5f314): battery 5/5; corpus with
  I/O 960/960 so far; GPU gates queued.
- [ ] 0.5B self-host via code paging (`feat/05b-selfhost-paging` 67713cd5): one-liner and if/else
  exact; loop compile owed; v2-reach weights need an owner decision.
- [ ] 0.5B emulation A–D incl. host-embed into Qwen2.5-1.5B (`feat/05b-emulation` 6c56f301):
  code only.
- [ ] 0.5B v3 memory head without the age limit (`rebuild/05b-v3-memhead` bee59e4e): proofs
  PROVEN; the gates section of its doc is still a placeholder.
- [ ] fp32 Doom boot→HALT + E1M1 (`feat/fp32-doom-and-sgd` c8fc4652): both done under spec;
  confirm the fixed-verifier `live` mask, then merge. fp32 SGD: 1,096/1,096 (battery).
- [ ] 0.5B SGD-stable variant (`feat/fp32-doom-and-sgd-05b` a4928186): `bounded_decode` 34/34 +
  28/28; the divide part is still fragile.
- [ ] Train from random weights to byte-exact (`train/byteexact-from-random` 4e1b1662): rung 1
  (fp64 shape) 1,096/1,096 per step; rung 2 (0.5B shape) fails (0/77).
- [ ] Queued re-runs: `svfix-rerun-e1m1-12frames`, `svfix-rerun-selfemu-fp64-r2`,
  `fp64h-selfemu-d3`, `fp64h-x4-long-v2`, `ca-cif-c88-*`.

Not yet assigned:
- [ ] 0.5B certification gap outside DIV/MUL: the CIF is INCONCLUSIVE on `chained` (DIV, PSH, MOD) at positions 196–199 — the STK bytes of the step after the PSH — identically on v2, v4 and v3+v4b. Not yet localized; no token flip observed.
- [ ] 0.5B MUL is not certifiably order-invariant (`mul_wrap` fails the CIF on v2, v4 and v4b): the L1-gathered MUL operand bits arrive at ±1.5∓0.009, the L10 partial-product units read them raw, and the error doubles through the L12–L17 carry cascade. Needs an L2-style exact operand snap plus integer-offset carries (same recipe as the v4 divide). No token flip observed.
- [ ] **0.5B divide is not token-order-invariant.** Under a legal fp32 summation order
  (positive products first), `mod_below` emits 0 instead of 254 at position 111
  (`ca-cif-ordercex-divgate-posfirst`; negative-first likewise). Localized to L21 `down_proj`:
  in the decode 'high' bank, Σ|unit outputs| per row ≈ 3.98×2^24 grid units, so partial sums
  leave the fp32 grid. The stage-1 borrow rows likewise reach 3.75×2^24. The fix needs every
  divide `down_proj` row ≤ 2^24 grid. Options: split rows across ≥4 channels (only 1 of 896 is
  free), a hierarchical decode (+1 layer; none spare in the stock 24), or integer-offset steps
  (needs exact-integer inputs). This is a divide redesign, after v3 lands. CSR, COO and GPU
  orders pass.
- [ ] **CIF assumption A5 refuted** on torch CPU and CUDA (silu(−88.72) → −0.0). Widen the silu
  rule (absolute error ≤ the subnormal scale for x below about −87) and re-run the battery
  certificate.
- [ ] 0.5B memory head: reads of writes older than ~12K tokens lose to fresh zero sinks. v3 or
  v2-reach is the candidate fix; it needs an owner pick and full gates.
- [ ] Realtime Doom on a canonical model. Now ~130K verified steps/s on fp64 CPU, about 4.7 min
  per E1M1 frame (*derived* from 3,353 s / 12). Needs GPU verify, a faster draft, a megakernel.
- [ ] Signed DIV/MOD in the min-param ISA (Doom uses a driver-side helper today).
- [ ] Re-gate 0.5B speculation `--rowblock` on v2 (`ca-test-gpu-norowblock-v2` produced no
  result line).
- [ ] Blog update with this week's results (draft sentences in `CHORE_SHIM_DOOMPAGE_CLEANUPS.md`).

Owner decisions pending:
- [ ] Upload llmvm-qwen2.5-0.5b v2 and llmvm-fp32 to HF (private); staged on `release/prep-2026-11-25`.
- [ ] Swap `hf_release/c4-vm-minflop` → `c4-vm-minflop-v2` and upload it as the next llmvm-fp64 revision.
- [ ] Pick the 0.5B memory-head fix (v3 vs v2-reach) before the next package version.
- [ ] Open `/doom/` and `/doom/canonical/` publicly (both behind login now).
- [ ] Website: link to sections of blog posts (needs heading ids in the blog template).
- [ ] Emulation Frontier: publish the zoo branch `zoo-specs-and-links`; pricing-branch decisions.
