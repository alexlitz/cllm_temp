# PROOF_LEDGER_2026_11_24 — every construction and optimization × {PROVEN, QUEUED, BATTERY, REFUTED}

*[draft — AI-written, pending review]*

This ledger supersedes `PROOF_LEDGER_2026_11_23.md` for the rows it lists. Rows it does not list
are unchanged from that file. Maintainer: `proof/complete-all` (detail in `PROOF_COMPLETE_ALL.md`).

**Status words.**
- **PROVEN**: a queue verdict says PROVEN on the stated domain (job id given).
- **QUEUED**: submitted, no verdict yet.
- **BATTERY**: sampled or fixed-set evidence.
- **REFUTED**: counterexample recorded. It is a real defect unless marked "expected".
- **OPEN**: no proof and no running job.

"cond." names the hypotheses a PROVEN row still rests on.

**Weights.**
- 0.5B: v2 `8306321d…` (915,996 non-zeros).
- fp64: package `c4-vm-minflop` @ 92360fc2.
- fp32: package `c4-vm-minflop-fp32` @ 218b8934.

## 1. llmvm-fp64

| construction / optimization | status | job / source |
|---|---|---|
| composed step, all ops, every state in I_fp64 | **PROVEN** (172/172) | `ca-mpstep-step-fp64` |
| composition (trace = reference under α), first 524,285 steps from boot | **PROVEN** (Lean core + verdict check) | `ca-mpstep-compose` |
| step horizon beyond 524,285 for adversarial programs | **REFUTED (expected limit)**: diverges at 4,194,305 | `minparam-x4-long` |
| unit lemmas U-MASK, U-SHIFT64, U-MUL64, U-BIT64 (per lane) | **PROVEN**; U-BIT64 lane independence is argued only | `ca-mpstep-units` |
| DIV64 (all v, d) | **PROVEN** | `minparam-div64-s0..7` |
| fetch (`CodeCAM.fetch`), every code length ≥ 1 | **PROVEN** | `ca-mpstep-camfetch-r3` |
| key-value memory (sorted/dict CAM), every op sequence: latest-wins, mod 2^32, zero fill | **PROVEN** (inductive invariant) | `ca-mpstep-camfetch-r3` |
| O1 runtime CAM read == MemoryCAMCell == latest-wins (any log length) | **PROVEN** | `ca-mpstep-camfetch-r3`, `opt-camread-fp64-N5` |
| §591/§600 ADD/SUB columns, §653 log-sink divide, dispatch/commit/fetch one-hots (Nov-13, STALE) | **PROVEN** on the shipped package | `gaps-stale-deployed-fp64pkg` |
| §593 MUL_LEAN, §555 magic fold, MEM_ORD (Nov-13, STALE) | **QUEUED** (re-run, longer timeout) | `ca-stale-optpasses-fp64pkg-r2` |
| A1 interp_proof re-run + round-DIV premise | **QUEUED** (memory fix applied) | `ca-stale-a1-interp-proof-rerun-and-div-round` |
| gather-FFN (STALE) | **PROVEN** (64/64 leaves) | `ca-stale-gather-ffn-gpu` |
| GPU fused verify cell / sorted-KV CUDA (STALE) | **QUEUED** (r1 OOM under GPU contention) | `ca-stale-fused-cells-gpu-r2`, `ca-stale-sorted-kv-gpu` |
| pipelined sound verify (control + data), any draft | **PROVEN** (Lean, abstract) + **PROVEN** finite 2^14-draft family on the real code; code→model step for arbitrary drafts argued | `ca-verify-pipe-lean`, `ca-verify-pipe-exh` |
| pipelined `Packer` chunk label | **REFUTED → fixed** (cd336041) | `ca-verify-pipe-label-cex`, regress `ca-verify-pipe-adv-regress-fp64(-r2)` PASS |
| I/O hybrid returned unaccepted stdout | **REFUTED → fixed** | `ca-verify-io-stdout-cex` |
| C3 seam-memory check = memory equality | **PROVEN** (padding trim argued) | `ca-verify-lane-c3-z3` |
| lane batching, tier-2 `DeviceLog`: own serial memory per lane, unbounded | **PROVEN** | `ca-verify-lane-devicelog-z3` |
| lane batching, shipped `step()` with I/O lanes (O2) | **REFUTED (expected)** | `opt-minparam-lockstep-io-cex` |
| Doom shim "4-byte cell = word composed from its bytes" (INV) | **PROVEN** on the verifier's domain (vendored no-wrap ⊇ C6; fixed shim full 32-bit) | `ca-verify-shim-symexec`, `-bulkload`, `-c6cover` |
| Doom shim wrap D1/D2 (vendored) | **REFUTED** (known; unreached) | `bytemem-shim-wrap` |
| Doom `--resume` stale cells | **REFUTED** (latent; 0 on the real checkpoint) | `ca-verify-shim-resume-cex` |
| E1M1 interactive seam state | **PROVEN** for event sequences ≤ 6 (reduced frame constants) + Lean `seam_sound` | `ca-verify-e1m1-hostequiv-*`, `ca-verify-e1m1-lean-seam` |
| Doom/E1M1 lane verifier: short rounds, fd basename, non-hex frame | **REFUTED** (open defects; recorded runs used only full rounds) | `ca-verify-e1m1-{shortround,fdext,fromhex}-cex` |
| I/O syscalls, self-host, own-forward emulation | **BATTERY** (unchanged) | 11-23 ledger |
| KV eviction (fp64) | owned by the KV-eviction agent | — |

## 2. llmvm-fp32

| construction / optimization | status | job / source |
|---|---|---|
| composed step, all ops incl. PRTF argc 0..7 | **PROVEN** (172/172) | `ca-mpstep-step-fp32` |
| composition, **every number of steps** | **PROVEN** | `ca-mpstep-compose` |
| unit lemmas U-MUL32, U-DIV32, U-SHR32, U-POW2, U-GATE, U-ALG, U-BRIDGE, **U-BIT32** | **PROVEN** | `ca-mpstep-units` |
| `_fetch`, `HalfLimbCAMMemory`, every length / sequence | **PROVEN** | `ca-mpstep-camfetch-r3` |
| half-limb ALU ∀2^64 (Nov-13, STALE) | **PROVEN** on the shipped package | `gaps-stale-limbs-fp32pkg` |
| tier-2 `HalfDeviceLog` lane memory | **PROVEN** | `ca-verify-lane-devicelog-z3` |
| tier-2 fp32 lane datapath == `Fp32LimbFullISAVM.step` | **BATTERY** (84,908 steps) | — |
| pipelined sound verify (fixed) | as fp64 (regress PASS) | `ca-verify-pipe-adv-regress-fp32` |
| byte cell at fp32 (variant, not shipped) | **REFUTED** from 2^24+1 | `bytemem-fp32` |
| 39-op I/O head, self-host, Doom 100k | **BATTERY** (unchanged) | 11-23 ledger |

## 3. llmvm-qwen2.5-0.5b (v2 8306321d)

| construction / optimization | status | job / source |
|---|---|---|
| decode lemma (full vocab, any order), fetch lemma (Δ ≤ 8192 and to 32,767), ZAX, Z3 bridges B1–B4 | **PROVEN** | `05bstep-*-v2d` |
| per-byte units: bitwise, ADD/SUB(+carry), compare, register/memory-record adders, markers (186) | **PROVEN** cond. H_ROW | `05bstep-unit-*-v2d`, `05bstep-reg-*-v2d`, `05bstep-markers-*-v2d` |
| H_NOM (operand gathering exact, all contexts ≤ 32,767) | **PROVEN** | `ca-units05b-selector-all-r3`, `ca-units05b-msel-lemma` |
| H_ROW (row context cannot change the token), all contexts | **OPEN** (general); **PROVEN per certified trace** (CIF) | §2 of PROOF_COMPLETE_ALL |
| SHL/SHR, all 2^64 operands | **PROVEN** cond. N, H_ISO(1e-4), H_ROW (emission row only) | `ca-units05b-arith-shl/-shr(-r3)`, `-z3`, `-emit-*` |
| MUL bit-products and column sums | **PROVEN**; column-digit thresholds **OPEN** | `ca-units05b-arith-mul-p01(-r3)`, `-z3` |
| radix-16 divide: L2 setup exact under any order incl. FMA (lemma E-FMA), digit steps (Z3), decoders | **PROVEN** | `radix16-*-v2d` |
| memory read path: parks, memcam matches, zero sink (END sinks), phase compensation to 32,767 | **PROVEN** | `05b-memread-*-v2d` |
| live reads older than ~11,956 tokens | **design limit** | REBUILD_05B_V2 |
| latest-wins: gaps ≥ 24 (real tier), ≥ 70 (existing) | **PROVEN** | `ca-mem05b-latestwins-real-*`, `05b-memread-memcam-real-*-v2d` |
| latest-wins: gaps 8–14 (gaps 1–7 impossible by grammar) | **OPEN** · BATTERY 10/10 | `ca-mem05b-short-dupgap-battery` |
| compaction invariant (Z3, Lean G0–G6), select-closure, programs ≤ 4 instr. | **PROVEN** | `05b-compaction-*-v2d` |
| compaction census incl. hole H1 | **PROVEN** (cond. S1/S3/E1) | `05b-compaction-head-census-v2d`, `ca-mem05b-h1-nonkey-margin` |
| **order invariance / step correctness per trace (CIF)**: every execution in F emits the reference trace | see the CIF rows below | `ca-cif-*` |
| CIF: package battery (11 programs, 1,831 tokens), widened A5 | **PROVEN** | `ca-cif-battery-r3` |
| CIF: divide gate / DIV-MOD edge grid | under the widened A5 (`-r3`, all shards done, shard verdicts INCONCLUSIVE): per program, 21 of 34 gate programs and 78 of 128 grid programs fully certified (job logs; shard verdicts INCONCLUSIVE); the rest not certified (divide-row accumulator, prompt-row interval divergence) | `ca-cif-divgate-*-r2`, `ca-cif-divmod-*` |
| CIF: corpus88, programs ≤ 5,000 tokens (widened A5) | **PROVEN per program** for 31 of 48 logged so far (9,775 of 11,388 prediction positions); 17 not certified (divide rows, prompt-row interval divergence); shards still running | `ca-cif-c88-short-*-r3`, `ca-cif-c88-short-{5,6,7}of8` |
| CIF: corpus88 long programs (> 5,000 tokens: ids 475, 776, 900, 500, 501, 526, 750, 451, 450) | **not attempted**. 475 and 776 were KILLED_MEMORY under the 8 GB RSS cap (the certifier holds whole-trace interval state); the six longer ones were withdrawn because they would hit the same cap; 900-r3 is still running. Making these fit would need streaming/checkpointing the interval state, which was not done | `ca-cif-c88-long-*` |
| CIF implementation assumptions A3–A6 (CPU, CUDA) | 7/8 CPU shards **PROVEN**. The original A5 is **REFUTED** (torch CPU+CUDA silu = −0.0 on [−104, −88.72]). A5 is widened (flush allowed for x ≤ −80); `-r2` re-checks **PROVEN** (CPU shard 2, CUDA all inputs) | `ca-cif-impl-cpu-*`, `ca-cif-impl-cpu-2of8`, `ca-cif-impl-cuda`, `-r2` |
| CIF interval rules vs real executions (CSR/COO/rev-COO) | PASS (TEST) | `ca-cif-box-check` |
| divide pipeline value-exact in every summation order | **REFUTED** (L3 lane 141: 15 vs 22.5 units of 2^-20, div_below; tokens unchanged) | `ca-cif-internal-order-cex` |
| token-level order counterexample on the divide gate | **QUEUED** (posfirst / negfirst, all matrices); in-session `div_below`: none | `ca-cif-ordercex-divgate-*` |
| GPU spec lanes without `--rowblock` on v2 | **QUEUED** (TEST) | `ca-test-gpu-norowblock-v2` |
| optimizations: KV cache vs recompute, chunking, CSR/COO/dense, CPU/GPU GEMM shapes, `--rowblock`, LaneStepper lanes, CUDA graphs, chunked speculative verify (SpecLanes), lean runner | **PROVEN for every CIF-certified program** (membership in F: `ca-cif-op-inventory` PROVEN; A3–A6 checked per backend: `ca-cif-impl-*`) | §2.4 of PROOF_COMPLETE_ALL |
| lean runner skips only exact zeros; dedup head | **PROVEN on v2** | `ca-opt-05b-lean-support-v2`, `opt-lean-dedup-argmax` |
| LaneStepper lane separation | **PROVEN** (an op-trace property of the runner code; the weights only enter as lane-free tensors) | `opt-05b-lane-separation` |
| bf16 / fp16 | **UNSOUND** (measured) | PROOF_OPTIMIZATIONS O9 |

> **Erratum (2026-11-25, docs/REBUILD_05B_V3.md §4):** `prove_latest_wins.py` and `prove_memcam.py` normalised the far-duplicate suffix log-sum-exp by the global maximum, which underflowed and counted duplicates older than ~770 tokens as zero mass. Both are fixed. Re-run on v2 (`ca-mem05b-latestwins-real-{0..3}of4-fix`): the correlated **gaps ≥ 24** result stands (smallest proven gap 23–24 per shard). prove_memcam's independent-bound robust-tier gap is corrected from 1,400 to 7,000 (`-v2fix`).


