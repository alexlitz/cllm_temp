# Recovered docs manifest (2026-11-16)

Docs from Aug–Sep 2026 agent branches whose worktree branches were deleted; recovered from unreachable git objects (all source commits are pinned under `refs/recovered/all/<sha>`). Path = original path under `c4_release/`; commit = the newest branch tip carrying it.

| doc | commit | date | tip subject |
|---|---|---|---|
| `WORST_CASE_TIC_FPS_NOTE.md` | `a91c5ae6` | 2026-08-09 | doom worst-case tic fps: cross-reference note (analysis in c4_doom) |
| `DOOM_GAMEPLAY_CULMINATION_FINDINGS.md` | `8252e7c6` | 2026-08-05 | doom gameplay culmination: fast + faithful (actual-attn) byte-exact on the real gameplay r |
| `c4_min/BLOCK_PIPELINE_FINDINGS.md` | `44358265` | 2026-08-08 | measure: STEP/BLOCK-PIPELINE parallelism for single-stream doom VM |
| `c4_min/COMPOSED_PEROP_KERNEL_2026_08_09.md` | `af6e5140` | 2026-08-09 | composed per-op kernel: all 4 per-step overheads fused, byte-exact, measured 0.279 us/step |
| `c4_min/DIVMOD_MUL_CORRECT_AUDIT.md` | `7170cfec` | 2026-08-19 | measure: two width-for-depth levers on single-step divmod MULTIPLY+CORRECTION |
| `c4_min/DIVMOD_RADIX_DECODE_DEPTH.md` | `dd2a6bb1` | 2026-08-20 | retire scratch (#929): archive the unimported decode-settlement runner |
| `c4_min/DIV_RADIX_ATTN_SRT.md` | `3083af23` | 2026-09-04 | docs: radix SRT digit-recurrence divide — honest depth x preamble tradeoff |
| `c4_min/DOOM_COMPOSED_CONTINUOUS_FPS_2026_08_05.md` | `dbbd50b7` | 2026-08-05 | doom composed fast-path: honest continuous-frame fps + WAD-hash 96K rebuild + gap to 35 fp |
| `c4_min/DOOM_FIXEDPOINT_GAMEPLAY_FOLD_FINDINGS.md` | `116215ac` | 2026-08-09 | c4_min doom_fixedpoint: validate the native FIXEDMUL/FIXEDDIV fold on the REAL byte-exact  |
| `c4_min/DOOM_PARAM_PRECISION_FLAG_AUDIT_2026_08_05.md` | `0ae5cfc7` | 2026-08-05 | audit: doom c4_min param-count / reduction / precision / flag audit (read-only) |
| `c4_min/DOOM_RENDER_STRUCTURAL_SUPEROPS_2026_08_09.md` | `04c608aa` | 2026-08-09 | doom render superops: findings note for structural folds 52/53 (byte-exact 54edb39f, -0.42 |
| `c4_min/EVICT_GPU_VEC_2026_08_06.md` | `df4e4a23` | 2026-08-06 | c4_min: GPU-vectorize the faithful-path eviction (C4_EVICT_GPU_VEC, default OFF) + honest  |
| `c4_min/FAITHFUL_BF16_SCORE_2026_08_06.md` | `df4e4a23` | 2026-08-06 | c4_min: GPU-vectorize the faithful-path eviction (C4_EVICT_GPU_VEC, default OFF) + honest  |
| `c4_min/FINAL_CONFIRM_E2E_FORWARD_AND_EMIT_SPREAD_2026_09_02.md` | `5db78526` | 2026-09-02 | final-confirm findings: MEASURED e2e whole-ISA forward + emit/read spread truth |
| `c4_min/GAMEPLAY_FRAME_FPS_FINDINGS.md` | `123fe5ed` | 2026-08-05 | c4_min: gameplay-frame composed fps (calibrated to R_RenderPlayerView, NOT the 96K title) |
| `c4_min/GAMEPLAY_FRAME_WALLTIME_FINDINGS.md` | `7ddc6f1d` | 2026-08-09 | measure: REAL wall-clock of byte-exact doom gameplay frame, folded vs per-op |
| `c4_min/GD_BYTEEXACT_STABILITY_RESULTS.md` | `405203c5` | 2026-08-13 | experiment: reparameterize+regularize the byte-exact VM knife-edge — gradient tamed, forwa |
| `c4_min/MEGABLOCK_KSCALE_REOPEN_FINDINGS.md` | `4e6c0fec` | 2026-08-25 | megablock occupancy lever re-opened (block-0 now tiny): K-scaling retest + AI-fusion + rou |
| `c4_min/PERSISTENT_MEGAKERNEL_FINDINGS.md` | `1aa15a81` | 2026-08-25 | compact-residual megablock: skip the passthrough dims — 2.4x (union) / 12.7x (routed) on t |
| `c4_min/REPARAM_STABLE_BASIN_RESULTS.md` | `405203c5` | 2026-08-13 | experiment: reparameterize+regularize the byte-exact VM knife-edge — gradient tamed, forwa |
| `c4_min/SELFEMU_DEDUP_VIA_INPUT_FINDINGS.md` | `063a66a0` | 2026-08-05 | Merge commit '1022c85f' into worktree-agent-a00380bfa30f32df6 |
| `c4_min/SGD_STABLE_BYTEEXACT_RESULTS.md` | `826b1a4a` | 2026-08-13 | experiment: SGD-STABLE byte-exact VM — bounded primitive + margin loss + weight decay flip |
| `c4_min/VANILLA_STEP_SPECULATIVE_DOOM_2026_08_08.md` | `d799a7d7` | 2026-08-08 | vanilla-step (no render-macro) byte-exact doom via speculative batched-verify — MEASURED:  |
| `c4_min/_agent_deentangle_FINDINGS.md` | `df226322` | 2026-08-05 | c4_min: de-entangle the dead-FFN residual chain (C4_DEENTANGLE_RESIDUAL, default OFF) |
| `c4_min/_agent_doom_active_depth_FINDINGS.md` | `97e4ce9e` | 2026-08-05 | c4_min: re-measure FFN-chain depth + occupancy on DOOM's ACTIVE opcode mix (DIV skipped) |
| `c4_min/_agent_persist_chain_FINDINGS.md` | `6ea58f17` | 2026-08-05 | c4_min: PERSIST whole-chain dead-FFN megakernel (C4_MEGABLOCK_PERSIST, default OFF) |
| `c4_min/_agent_selfemu_bake_weights_CHECKPOINT.md` | `726499de` | 2026-08-05 | c4_min: self-emu bake-out CHECKPOINT — full diagnosis + doom-parity reconciliation |
| `c4_min/_archive/README.md` | `dd2a6bb1` | 2026-08-20 | retire scratch (#929): archive the unimported decode-settlement runner |
| `c4_min/selfhost/ffn_batch_bench/README.md` | `7bc8ba2b` | 2026-08-26 | ffn-batch: drop committed rt_bench binary (build artifact), add .gitignore |
| `c4_min/task853_compiler_cfm/_WIDE_GOLDEN_VERIFY_854.md` | `665c468b` | 2026-08-06 | #854 VERIFY: finalize C90 coverage note (144/193, 143/144 exact, +4 div/mod fixed 0 wide r |
| `docs/ATTENTION_HEAD_IR_MIGRATION_PATTERN.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/BLOCK0_FLASH_WHOLESTEP_GRAPH_2026_09_06.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/BLOCK0_INTKV_STORAGE_2026_09_06.md` | `f18e571f` | 2026-09-06 | block0-intkv: graph-safe fallback (fp32 gather inside whole-step CUDA graph) + results doc |
| `docs/BROWSER_C4_PLAYGROUND.md` | `b944da56` | 2026-09-08 | dual-rebuild: verify-throughput bench + measured results doc (Side A/B byte-exact, abs-dra |
| `docs/BYTE_EXACT_COVERAGE_SUITE_2026_08_26.md` | `075e2fce` | 2026-08-26 | test: activate Cap 6 (generic runtime v2, 6/7) + Cap 7 (all-C lever byte-exact) |
| `docs/C4_DRAFT_CLOSE_TO_NATIVE_CONSOLIDATED_2026_09_07.md` | `5fabbdff` | 2026-09-07 | draft: CONSOLIDATE the byte-exact fast-draft arc into one named artifact + doc + gate |
| `docs/C4_EXECUTOR_NATIVE_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_ADDRFOLD_DIAGNOSIS_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_CLOSE_NATIVE_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_FRAMELOCAL_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_GUARDPAGE_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_NATIVE_RUNTIME_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_RESIDENT_REGLOCALS_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_SSA_NATIVE_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_MIRROR_STACKOPT_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C4_SOURCE_ABI_DRAFT_2026_09_07.md` | `ea3741fe` | 2026-09-08 | docs: WHOLE byte-exact Doom title frame 2e883404 via source-ABI native path — measured |
| `docs/C5_BZ_REFIRE_ATTRIBUTION_2026_06_07.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/CHECKPOINT_PARALLEL_DRAFT_2026_09_06.md` | `8ecdfc7b` | 2026-09-06 | docs: checkpoint-parallel Doom draft findings (measured, honest verdict) |
| `docs/CLEVER_DIRECTCAM_REALTIME.md` | `f99218b2` | 2026-08-08 | measured: narrow+shallow+O(1) direct-CAM realtime — the KV-attention decisive test |
| `docs/CLEVER_DOOM_FLOAT_TABLES.md` | `a67a2809` | 2026-08-09 | render-heavy txr-side Doom: byte-exact + MEASURED per-tic fps (1-GPU + REAL 2-GPU aggregat |
| `docs/CLEVER_DOOM_SUBROUTINE.md` | `4e985edc` | 2026-09-01 | logsink fit: MEASURED byte-exact + non-looping + 0.5B fit verdict |
| `docs/CLEVER_MINFLOP_ADAPTIVE_SPECLEN.md` | `cc0c6f35` | 2026-08-09 | clever min-flop: adaptive speculation-length policy vs fixed K, measured (both regimes + 2 |
| `docs/CLEVER_MINFLOP_CPU_EFFICIENT.md` | `62b20211` | 2026-09-07 | minflop-cpu: docs note + drop unused import |
| `docs/CLEVER_MINFLOP_DOOM_EVICTED.md` | `56767c00` | 2026-08-09 | integrated Doom-runner: wire the BOUNDED EVICTED direct-CAM into the runner, byte-exact 30 |
| `docs/CLEVER_MINFLOP_DUALCARD_REAL.md` | `e8cefbce` | 2026-08-09 | dual-card REAL measurement: replace the 2-GPU "x2 projection" with a MEASURED aggregate |
| `docs/CLEVER_MINFLOP_FLOORPUSH.md` | `37ba5555` | 2026-08-09 | min-flop floor-push: attribute the 15x gap + close it byte-exact |
| `docs/CLEVER_MINFLOP_FP32LIMB_PERSTEP.md` | `02ad7ad1` | 2026-08-09 | hard-combat: MEASURED byte-exact game-sim + sustained fps on the neural min-flop |
| `docs/CLEVER_MINFLOP_FUSED_STEP.md` | `11dafb93` | 2026-08-09 | measured: FUSED single-step kernel removes ~96% of the integrated-sparse LAUNCH floor — 18 |
| `docs/CLEVER_MINFLOP_HARD_COMBAT.md` | `02ad7ad1` | 2026-08-09 | hard-combat: MEASURED byte-exact game-sim + sustained fps on the neural min-flop |
| `docs/CLEVER_MINFLOP_INTEGRATED_SPARSE.md` | `11dafb93` | 2026-08-09 | measured: FUSED single-step kernel removes ~96% of the integrated-sparse LAUNCH floor — 18 |
| `docs/CLEVER_MINFLOP_MEGAKERNEL.md` | `ac686f2b` | 2026-08-27 | megakernel: byte-exact cap>=64 caveat + honest cap=64 numbers (E1M1 1.6 fps 2-GPU) |
| `docs/CLEVER_MINFLOP_PEROP_DEPTH.md` | `f57a517e` | 2026-08-09 | BUILD per-op depth-specialization into the running min-flop step + MEASURE (3.36x, byte-ex |
| `docs/CLEVER_MINFLOP_PROGRAM_SUITE.md` | `d48a70a4` | 2026-08-27 | docs: min-flop program-suite honest byte-exact measurement (8/8 PASS, 18/15 structure) |
| `docs/CLEVER_MINFLOP_REPLICATE.md` | `4e9d6ccf` | 2026-08-09 | adversarial replication of a46ad162's 18.6 ns/lane integrated-sparse per-step: REPLICATES  |
| `docs/CLEVER_MINFLOP_SHALLOW.md` | `b512e9a5` | 2026-08-09 | measured: REDUCE min-flop clever VM layer count 15 -> 10 (byte-exact) = 1.54x per-step |
| `docs/CLEVER_MINFLOP_SPARSE_CPU.md` | `08b31127` | 2026-09-08 | minflop-sparse-cpu: measured results + docs (byte-exact, dispatch-bound single-sim, batch  |
| `docs/CLEVER_MINFLOP_SPARSE_DOOM_TRACE.md` | `02ad7ad1` | 2026-08-09 | hard-combat: MEASURED byte-exact game-sim + sustained fps on the neural min-flop |
| `docs/CLEVER_MINFLOP_SPARSE_KERNEL.md` | `df94e392` | 2026-08-09 | min-flop SPARSE kernel: the 253x dense-GEMM FLOP-inflation is NOT architectural — sparse k |
| `docs/CLEVER_MINFLOP_SPECVERIFY.md` | `ff31bab4` | 2026-08-09 | min-flop SPEC-VERIFY: single-stream Doom hits the batched per-step (fills dim-64 occupancy |
| `docs/CLEVER_MINFLOP_TRAFFIC.md` | `ac686f2b` | 2026-08-27 | megakernel: byte-exact cap>=64 caveat + honest cap=64 numbers (E1M1 1.6 fps 2-GPU) |
| `docs/CLEVER_P3_ENTANGLEMENT.md` | `83ec1ddf` | 2026-08-09 | P3: min-flop clever VM one-hot dispatch as a REAL neural forward — the entanglement wall d |
| `docs/CLEVER_TWOTIER_ATTN.md` | `87bc4d28` | 2026-08-08 | clever two-tier attention: model + measure register-local + O(log N) + freeing vs O(N) sca |
| `docs/DIV_GE_FORMAT_INSTALL_BLOCKER_2026_06_10.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/DOOM_05B_BIGK_KBATCH_2026_09_06.md` | `70e2dbe9` | 2026-09-06 | docs: big-K K-batch amortizability verdict — ACTIVATION-bound, substrate-blocked |
| `docs/DOOM_05B_COMPACTARITH_2026_09_06.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `docs/DOOM_05B_COOCOL_2026_09_05.md` | `ec523ba3` | 2026-09-05 | docs: full row+column COO on the exact-0.5B Doom FFN — column-density killed byte-exact |
| `docs/DOOM_05B_SPARSE_PERSTEP_2026_09_05.md` | `70e2dbe9` | 2026-09-06 | docs: big-K K-batch amortizability verdict — ACTIVATION-bound, substrate-blocked |
| `docs/DOOM_CODE_COMPLETE_EVIDENCE.md` | `9145191d` | 2026-08-11 | docs #877: authoritative DOOM code-complete + byte-exact evidence (honest scorecard) |
| `docs/DOOM_FPS_NEURALITY_CURVE.md` | `d0b39724` | 2026-08-09 | docs: Doom fps-vs-neurality curve for min-flop gameplay (measured) |
| `docs/DOOM_FULL_NEURAL_REALTIME.md` | `62c13da4` | 2026-08-09 | docs: full-neural byte-exact Doom gameplay at realtime (~56-68 fps 1-GPU) on the min-flop  |
| `docs/DOOM_GAMEPLAY_DRAFTVERIFY_E2E_2026_09_06.md` | `48b9efa6` | 2026-09-06 | doom-gameplay-e2e: 2-GPU confirmed on BOTH A5000s (0.00416/0.00432us, L-inf=0) + hygiene n |
| `docs/DOOM_GAMEPLAY_REALTIME_CONSOLIDATED.md` | `5f41b8c3` | 2026-09-06 | consolidate: golden-gated pytest (13 gates, all PASS) + docs summary |
| `docs/DOOM_MINFLOP_GAMEPLAY_ATTNFUSED_2026_09_06.md` | `b287fe36` | 2026-09-06 | docs: min-flop GAMEPLAY per-step attention-fused — MEASURED 0.0297us/step (4.2x off FLOP f |
| `docs/DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md` | `6568e002` | 2026-09-06 | docs: Doom TITLE realtime on the min-flop-class runtime — MEASURED byte-exact |
| `docs/DOOM_ON_EXACT_05B_MEASURED_2026_09_05.md` | `8b3fa564` | 2026-09-05 | exact-0.5B doom: honest measured bound doc — title 0.0138fps, gameplay 1.2e-5fps on exact  |
| `docs/DOOM_STOCK05B_QKV_HIERSCREEN_2026_09_06.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `docs/DOOM_STOCK05B_SPECVERIFY_MODE_2026_09_06.md` | `39062216` | 2026-09-06 | stock05b-specverify: honest verdict doc — batched spec-verify CONFIRMS impossible for the  |
| `docs/DRAFT_VERIFY_DOOM_CONSOLIDATED_2026_09_08.md` | `843873ca` | 2026-09-08 | docs: consolidate the byte-exact draft→verify Doom thread into ONE map |
| `docs/DYNAMIC_HIRES_REALTIME_SHADERS_2026_09_06.md` | `95ad8c2f` | 2026-09-06 | demo-dynamic: results doc + CPU byte-exact pytest (9/9) for the animated shaders |
| `docs/FFN_LIKE_OP_BATCHING_SIMD_AUDIT.md` | `7bc8ba2b` | 2026-08-26 | ffn-batch: drop committed rt_bench binary (build artifact), add .gitignore |
| `docs/FLAGDIM_GATE_SUBTRACTION_PACKING_2026_09.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `docs/FP32_FINALIZE_ONE_MODEL_2026_09.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `docs/FP32_WSC_WIDTH_D896_2026_09.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `docs/FULLISA_MONOLITH_2026_09_05.md` | `3c6b33cf` | 2026-09-06 | docs: measured full-ISA d896/24L param count + active-nnz per step |
| `docs/FULLISA_MONOLITH_PARAMCOUNT_2026_09_06.md` | `3c6b33cf` | 2026-09-06 | docs: measured full-ISA d896/24L param count + active-nnz per step |
| `docs/FULL_ISA_ON_QWEN_0P5B_FINAL_2026_09.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `docs/GATE_UPSKIP_ACTIVATION_SPARSITY_2026_09_05.md` | `5abb0a75` | 2026-09-05 | gate-upskip: docs note — honest activation-sparsity findings |
| `docs/GENERIC_C4_TRANSFORMER_RUNTIME.md` | `7743bb37` | 2026-08-27 | v5 docs: close-the-gap — full sparse routing PROVEN + single-chunk dispatch, byte-exact |
| `docs/GENERIC_FNPTR_DISPATCH.md` | `c04b1301` | 2026-09-10 | sbase #903: tail byte-exact via switch-nested-loop break fix (pure-stream 8/9) |
| `docs/GENERIC_RUNTIME_V3_RENDER_KERNELS.md` | `7743bb37` | 2026-08-27 | v5 docs: close-the-gap — full sparse routing PROVEN + single-chunk dispatch, byte-exact |
| `docs/GENERIC_RUNTIME_V4_DEFENSIBLE_BLOCK0_WHOLEFRAME.md` | `7743bb37` | 2026-08-27 | v5 docs: close-the-gap — full sparse routing PROVEN + single-chunk dispatch, byte-exact |
| `docs/GENERIC_RUNTIME_V5_CLOSE_THE_GAP.md` | `7743bb37` | 2026-08-27 | v5 docs: close-the-gap — full sparse routing PROVEN + single-chunk dispatch, byte-exact |
| `docs/GPU_DRAFT_2GPU_2026_09_06.md` | `579a1d81` | 2026-09-06 | parallel-drafts: full 2-GPU study. Binding factor = MEMORY BANDWIDTH (683 GB/s/GPU), not l |
| `docs/GUARDED_RUNTIME_2026_09_06.md` | `f41c9650` | 2026-09-06 | docs: GUARDED_RUNTIME note (design, byte-exact both regimes, measured speedups) + pkg giti |
| `docs/H264_ON_C4_2026_09_06.md` | `97a063e0` | 2026-09-06 | h264-res: results doc (resolution scaling table + transformer decode-fps projection) + REA |
| `docs/H264_RESOLUTION_SCALING_2026_09_06.md` | `97a063e0` | 2026-09-06 | h264-res: results doc (resolution scaling table + transformer decode-fps projection) + REA |
| `docs/INFERENCE_API_DRAFT_VERIFY_2026_09_06.md` | `10e782ed` | 2026-09-06 | api: README (launch/endpoints/methodology/scoping) + docs note |
| `docs/INTERACTIVE_INPUT_LATENCY_2026_08_09.md` | `8724d875` | 2026-08-09 | docs: interactive input->frame LATENCY of min-flop neural Doom (pointer) |
| `docs/INTERP_ORACLE_GATE.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/IO_BURST16_2026_08_26.md` | `075e2fce` | 2026-08-26 | test: activate Cap 6 (generic runtime v2, 6/7) + Cap 7 (all-C lever byte-exact) |
| `docs/JIT_C4_SMC_2026_09_07.md` | `ee3fc2c0` | 2026-09-07 | jit-c4-smc: docs — measured findings (byte-exact, SMC-correct, 2.6x over interp, beats 600 |
| `docs/L6_EQ_VERIFIER_BLIND_2026_06_04.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/LEAN_RUNTIME_SELFEMU_2026_09_05.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/LOGSINK_DIV_FIT_MEASURED_2026_09_01.md` | `4e985edc` | 2026-09-01 | logsink fit: MEASURED byte-exact + non-looping + 0.5B fit verdict |
| `docs/LONG_DIVISION_BUG36_2026_06_09.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/MANDELBROT_NATIVE_EFF_QWEN_CONDITIONAL_2026_09_06.md` | `97b9e575` | 2026-09-06 | mandelbrot-native-eff: results doc + JSON — byte-exact Mandelbrot on genuine Qwen |
| `docs/MINFLOP_COVERS_1096.md` | `d554df3d` | 2026-09-10 | docs: min-flop fp64-whole COVERS the golden's 1096 corpus (byte-exact, no correctors) |
| `docs/MINFLOP_FUSED_VERIFY_14X_RESOLVED.md` | `046ab391` | 2026-09-08 | docs: resolve the min-flop verify 14x gap — measured verdict |
| `docs/MINFLOP_GPU_FUSED_COREUTILS.md` | `921cab0e` | 2026-09-10 | minflop-gpu-fused-cudagraph: CUDA-graph / precomputed-schedule verify — 4.3-5.6x warm sing |
| `docs/MINFLOP_GPU_FUSED_CUDAGRAPH.md` | `921cab0e` | 2026-09-10 | minflop-gpu-fused-cudagraph: CUDA-graph / precomputed-schedule verify — 4.3-5.6x warm sing |
| `docs/MINFLOP_IS_A_VANILLA_TRANSFORMER_2026_09_06.md` | `4b10ec96` | 2026-09-06 | docs: MINFLOP_IS_A_VANILLA_TRANSFORMER — consolidation + reframing note |
| `docs/MINFLOP_MEGAKERNEL_2026_09_06.md` | `8099a3e5` | 2026-09-06 | docs: fused megakernel result — B=1 caveat REMOVED (per-step batch-independent 1.46us, 528 |
| `docs/MINFLOP_OPGATHER_GAMEPLAY_2026_09_06.md` | `1c4f2514a` | 2026-09-06 | opgather-graph: doc — finish 232-kernel count corrections in the megakernel follow-up note |
| `docs/MINFLOP_OPGATHER_GRAPH_2026_09_06.md` | `1c4f2514a` | 2026-09-06 | opgather-graph: doc — finish 232-kernel count corrections in the megakernel follow-up note |
| `docs/MINPARAM_BUILDABLE_DEPTH_926_PHASE2.md` | `23d5fb09` | 2026-08-19 | #926 phase 3: decode reconciliation SETTLED + the buildable fixes BUILT + MEASURED |
| `docs/MINPARAM_BUILDABLE_DEPTH_926_PHASE3.md` | `23d5fb09` | 2026-08-19 | #926 phase 3: decode reconciliation SETTLED + the buildable fixes BUILT + MEASURED |
| `docs/MINPARAM_CENSUS.md` | `0580b505` | 2026-08-09 | docs: definitive code-verified min-param clever VM parameter census |
| `docs/MINPARAM_SELFEMU_CORRECTION_2026_09_05.md` | `a1cb125a` | 2026-09-05 | selfemu-minparam: correction doc + measurement scripts |
| `docs/MINPARAM_TRICKS_CATALOG.md` | `3821bd20` | 2026-08-13 | docs: consolidated MINPARAM + PERF tricks catalogs (docs-only, golden untouched) |
| `docs/MIN_LLM_C4_RUNTIME_MANDELBROT_2026_09_06.md` | `3456e741` | 2026-09-06 | docs: min-LLM -> c4 runtime -> Mandelbrot pipeline results (geometry, byte-exact, wall-clo |
| `docs/NATIVE_EFFICIENT_QWEN_GAMELOGIC_CONDITIONAL_2026_09_06.md` | `aa4cce54` | 2026-09-06 | native-eff-qwen: results doc — game-logic conditional-only realtime on genuine narrow Qwen |
| `docs/NESTED_ATTRIBUTION_2026_06_09.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/OPGATE_DOOM_05B_PERSTEP_FLOOR.md` | `70e2dbe9` | 2026-09-06 | docs: big-K K-batch amortizability verdict — ACTIVATION-bound, substrate-blocked |
| `docs/OS_SNAPSHOT_FAST_DRAFT_2026_09_06.md` | `0374a56b` | 2026-09-06 | os-snapshot-draft: MEASURED findings doc + native-seed feasibility + corrected binding fac |
| `docs/PARALLEL_GPU_DRAFTS_2026_09_06.md` | `579a1d81` | 2026-09-06 | parallel-drafts: full 2-GPU study. Binding factor = MEMORY BANDWIDTH (683 GB/s/GPU), not l |
| `docs/PERF_TRICKS_CATALOG.md` | `3821bd20` | 2026-08-13 | docs: consolidated MINPARAM + PERF tricks catalogs (docs-only, golden untouched) |
| `docs/PERSISTENT_FFN_MEGAKERNEL_2026_09_06.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/PERSTEP_LEVERS_CONSOLIDATED.md` | `cea21786` | 2026-09-05 | docs: fresh self-emu composed numbers — newest per-step levers on the self-emu path |
| `docs/POSEWORK_FOURTH_AXIS_2026_09_05.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/REGISTER_C4_ISA_LEVER3.md` | `e7331f21` | 2026-08-24 | reg-c4: register-augmented ISA + register-allocating optimizer (Lever 3) |
| `docs/RENDER_HEAVY_TXR_FPS_MEASURED.md` | `a67a2809` | 2026-08-09 | render-heavy txr-side Doom: byte-exact + MEASURED per-tic fps (1-GPU + REAL 2-GPU aggregat |
| `docs/RENDER_NEURAL_FUSED_PUSH_879.md` | `5d767a00` | 2026-08-11 | task #879: PUSH render-structure-neural clearly past 35 fps via deeper kernel fusion (byte |
| `docs/RENDER_ON_TRANSFORMER_REALTIME.md` | `075e2fce` | 2026-08-26 | test: activate Cap 6 (generic runtime v2, 6/7) + Cap 7 (all-C lever byte-exact) |
| `docs/SELFEMU_COMPOSE_ASSEMBLED_UTIL_2026_09.md` | `f1d9ab05` | 2026-09-05 | docs: assembled-reality self-emu compose — real util + ms/step + binding factor |
| `docs/SELFEMU_CONSOLIDATED_2026_09_05.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/SELFEMU_FLOP_INVARIANT_AUDIT.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/SELFEMU_FULLSTEP_NNZ_2026_09_05.md` | `b8fecf7d` | 2026-09-05 | docs: self-emulation FULL generate step nnz + step-count + wall (2026-09-05) |
| `docs/SELFEMU_FUSED_MAC_2026_09_05.md` | `f165dc1c` | 2026-09-05 | selfemu fused-MAC: wire into COO matmul + model OOM guard + doc |
| `docs/SELFEMU_L2_OPGATE_2026_09_05.md` | `30bf980e` | 2026-09-06 | persistent-mk: MEASURED results doc — byte-exact + 156MB/step BW eliminated, but 154x SLOW |
| `docs/SELFEMU_MINFLOP_DOOMRT_2026_09_05.md` | `4dd50d91` | 2026-09-05 | docs: self-emu two-model measurement on Doom runtime (byte-exact, K128 55.5us/step) |
| `docs/SELFEMU_NATIVE_EFF_QWEN_2026_09_06.md` | `ee5475f9` | 2026-09-06 | selfemu-optimized: MEASURED result + honest doc — ONE optimized forward = ~23,454 c4-instr |
| `docs/SELFEMU_NEWLEVERS_COMPOSED_2026_09.md` | `cea21786` | 2026-09-05 | docs: fresh self-emu composed numbers — newest per-step levers on the self-emu path |
| `docs/SELFEMU_OPTIMIZED_PASS_2026_09_06.md` | `ee5475f9` | 2026-09-06 | selfemu-optimized: MEASURED result + honest doc — ONE optimized forward = ~23,454 c4-instr |
| `docs/SELFEMU_STEP_WALL_THREE_AXIS_2026_09_05.md` | `a0eea2d1` | 2026-09-05 | docs: add bounded-KV flatness-in-S proof (byte-exact S=300..3000) |
| `docs/SELFEMU_TENSOR_DRIVEN_SPARSITY_2026_09_05.md` | `438bf6d0` | 2026-09-05 | selfemu sparsity probe: deterministic dispatch mux + docs writeup |
| `docs/SELFEMU_UNROLLED_MOE_COO_2026_09_05.md` | `95d7ac3e` | 2026-09-05 | docs: TRUE full-step self-emu measured — unrolled 2559 nnz (non-looping), MoE executes onl |
| `docs/SELF_EMULATION.md` | `1c0eb1b3` | 2026-08-26 | docs: consolidate self-emulation into ONE doc (ops=exactly-c4, I/O strict-vs-burst fold, r |
| `docs/SELF_EMU_ARITH_AND_SPEED_2026_08_05.md` | `97880e92` | 2026-08-05 | self-emu: audit matmul arithmetic (already native int MUL/ADD, not soft-float) + definitiv |
| `docs/SHALLOW_WIDE_DIVMOD_MENU_2026_08_15.md` | `785d30e0` | 2026-08-15 | docs: shallow-wide divmod menu — ranked candidates for width-via-earlier-FFN |
| `docs/SPARSEVM_EMIT_FUSED_DELTA_2026_09_06.md` | `68c0b9e9` | 2026-09-06 | docs: HONEST verdict — fused OUT_NIB megakernel (6.3x wall-clock, byte-exact, weight-agnos |
| `docs/SPARSEVM_HIERSPLIT_2026_09_06.md` | `aa4a88af` | 2026-09-06 | sparsevm-hiersplit: docs/SPARSEVM_HIERSPLIT_2026_09_06.md — the binder IS reducible |
| `docs/SPARSEVM_MEGAFOLD_GAMEPLAY_FPS_2026_09_06.md` | `671531fe` | 2026-09-06 | megafold: LIVE-measured per-step (29.69us byte-exact) + results doc + golden-verified |
| `docs/SPARSEVM_QWEN05B_FPS_2026_09_06.md` | `5893debb` | 2026-09-06 | sparsevm-qwen05b: commit FULL timing JSON + cached build/time scripts (reproducibility art |
| `docs/SPARSEVM_SEMANTIC_ACTIVATION_DEPTH_2026_09_06.md` | `b3ace741` | 2026-09-06 | sparsevm-semantic: docs — honest verdict (semantic levers REAL but realtime NOT reached; b |
| `docs/SRCABI_SEGVERIFY_DUAL_REBUILD_2026_09_08.md` | `b944da56` | 2026-09-08 | dual-rebuild: verify-throughput bench + measured results doc (Side A/B byte-exact, abs-dra |
| `docs/SRCABI_WASM_DRAFT_INTEGRATION_2026_09_08.md` | `b944da56` | 2026-09-08 | dual-rebuild: verify-throughput bench + measured results doc (Side A/B byte-exact, abs-dra |
| `docs/SUSTAINED_GAMEPLAY_FPS_MEASUREMENT.md` | `47c45aaa` | 2026-08-09 | docs: sustained multi-tic Doom gameplay fps — min-flop per-step provenance |
| `docs/UNIFIED_24L_GENUINE_DIVIDE_2026_09.md` | `bb5d5ebb` | 2026-09-05 | docs: UNIFIED-24 genuine-front divide — MEASURED 25L(1 over)/24L(fold) byte-exact, all 19  |
| `docs/VAR_REAL_ATTRIBUTION_2026_06_05.md` | `32a7609d` | 2026-08-06 | docs: rebuild README_DOCUMENTATION index + fix broken cross-links |
| `docs/WSB_MUL_BITWISE_OPGATED_24L.md` | `4c1f98a4` | 2026-09-06 | stock05b-qkv: honest verdict doc — the read-collapse does NOT overturn the stock-0.5B impo |
| `examples/CLEVER_MINFLOP_DOOM_RUNNER.md` | `56767c00` | 2026-08-09 | integrated Doom-runner: wire the BOUNDED EVICTED direct-CAM into the runner, byte-exact 30 |
| `examples/GAMEPLAY_DRAFT_VERIFY_FINDINGS.md` | `579a1d81` | 2026-09-06 | parallel-drafts: full 2-GPU study. Binding factor = MEMORY BANDWIDTH (683 GB/s/GPU), not l |
| `examples/MEMOPT_VANILLA_NOFOLD_CEILING.md` | `eadc0a04` | 2026-08-25 | block-0 dense-ingest -> sparse-gather: REPRODUCED the decisive floor push (the task's exac |
| `examples/VANILLA_NOFOLD_DRAFT_CEILING.md` | `eadc0a04` | 2026-08-25 | block-0 dense-ingest -> sparse-gather: REPRODUCED the decisive floor push (the task's exac |
| `examples/_measured_results/RESULTS.md` | `6ae9e0d7` | 2026-08-10 | doom-complete: MEASURED end-to-end sustained fps via integrated runner |
| `h264_c4/README.md` | `97a063e0` | 2026-09-06 | h264-res: results doc (resolution scaling table + transformer decode-fps projection) + REA |
| `hf_release/api/README.md` | `75288c77` | 2026-09-06 | api README: document the /doom/gpu_draft endpoint + GPU-draft engine (2-GPU speed, byte-ex |
| `hf_release/c4vm_runtime/README.md` | `10e782ed` | 2026-09-06 | api: README (launch/endpoints/methodology/scoping) + docs note |
| `id_port/c90_e2e/CTORTURE_STRUCT_CONT.md` | `56391514` | 2026-08-13 | c-torture wave-2 structs (checkpoint 4, rel): record measured struct-cluster continuation |
| `hf_release/c4-vm-minflop-vanilla/README.md` | `4b10ec96` | 2026-09-06 | docs: MINFLOP_IS_A_VANILLA_TRANSFORMER — consolidation + reframing note |
| `hf_release/c4-vm-minflop-vanilla/reference_interpreter/NOTE.md` | `4b10ec96` | 2026-09-06 | docs: MINFLOP_IS_A_VANILLA_TRANSFORMER — consolidation + reframing note |
