# Blog claim-by-claim audit — 2026-11-20

Draft audited: `LLMVM — Making a Tiny Transformer That Can Run C Code` (Obsidian vault,
1,082 lines). Rule: every claim PASSes only against a source opened during this audit;
anything without a measurement is FLAGged. Six FIXes were applied in place, each tagged
*[draft — AI-written, pending review]*.

**Summary: 97 PASS · 6 FIX · 4 FLAG** (claim clusters, not raw lines — the ~219
claim-bearing lines group into ~107 distinct claims).

## Machine census / weights — PASS
- Per-op table (ADD/SUB 10/5 · MUL 20/5 · DIV/MOD 186/31 · bitwise 57/19 · cmp 24/12 ·
  shifts 4/2 · memory CAM 10/10 · dispatch 111 · embedding 22 · whole 444/217 · 21
  distinct · DIV deepest at 7 layers): **re-run live**,
  `examples/clever_fp64_machine_census.py`, self-check OK (74/12/444 all [OK]).
- 182,784 dense as vanilla d64 decoder: `analysis/host_fit/minflop_host_fit_2026_11_18.json`.

## Divide — PASS (one FIX nearby)
- 51,367 → 8,127 divide nnz; 69,223 → 25,983 whole model; 6.3× leaner; 186-nnz
  reciprocal core; 0.5B per-token fit d411/FFN1124/≤24L; tokens/DIV 6→4:
  `docs/FITS05B_LEAN_DIVIDE_REPORT.md` (:121-122, :139-140, :53).
- fp64 reciprocal worst rel error 2.1e-15, exhausted over all 2³²−1 divisors:
  `docs/INTERP_PROOF.md:91`.
- Self-built reciprocal table, poisoned-table test, 18-of-24-layer divide, FFN 17,534:
  commit `f0af0ec3` (self-built recip CAM → 22L composed byte-exact) +
  `docs/recovered/docs/FULLISA_MONOLITH_PARAMCOUNT_2026_09_06.md` (1.18B dense /
  457,520 nnz).
- **FIX:** "about 150 layers to 22" → **137 → 22** (commit `eed17a92`: "inline+FF depth
  137 → 35"; 22L via `76f65e47` / `47459e4c`).
  *[draft — AI-written, pending review]* **Correction (2026-12-23):** this FIX was wrong; the
  draft's "about 150 → 22" is the recorded chain, with 28 in between. 150 L = strategy F
  radix-2^16 with carries as FFN ripples (commit `9c0860ecb`, recovered: "150L single-forward,
  99.971%=31390/31399", not exact) → 28 L = the same recurrence with one-attention-layer carries
  (commit `3083af23e`; `docs/recovered/c4_min/DIV_RADIX_ATTN_SRT.md`: "collapses F's 150 L → 48 L
  (radix-2^8) / 28 L (radix-2^16)") → 22 L = the reciprocal-multiply divide on those carry layers
  (commit `47459e4c3`: 31,399/31,399 byte-exact). `eed17a92`'s 137 → 35 is the August inline+FF
  fit-solver divide, a different construction. Detail: `BLOG_EVIDENCE_2026_12_23.md` §2a.

## Self-hosting — PASS
- 20.93M verified steps, byte-identical 4 ways, 2.92 s warm (7.16M steps/s):
  `docs/VARIANTS_INDEX.md:19`, `docs/C4_TRANSPILER_ON_TRANSFORMER_M4.md:209`.
- fp32 on-machine cc 19,815 steps, bytecode identical to host: `tests/test_selfhost.py`
  + `docs/GOALS.md` ledger (run 2026-11-19).
- Depth-2 self-emulation incl. the 21-opcode ALU battery: `tests/test_selfemu.py`
  (both packages; runs 2026-11-19/20).

## Doom — PASS (two FIX)
- 553,730 instructions: the shipped-run bytecode (DOOM_ON_MINPARAM_SHIPPED).
  **FIX:** "about 555,000" → "about 554,000 (553,730 measured)".
- Title hash `2e883404` == gcc: `docs/DOOM_ON_TRANSFORMER_CAPSTONE_2026_08_06.md` +
  `docs/BROWSER_C4_PLAYGROUND.md`.
- 30 consecutive E1M5 tics vs gcc: `docs/recovered/docs/DOOM_CODE_COMPLETE_EVIDENCE.md:29`
  (which itself notes the figure is agent-thread-reported).
  **FIX:** "81 consecutive tics" → **30** (81 has no committed carrier).
- 5.31M-step frame / 8.93M no-fold render / 3,668 folded emits / 1,448×:
  `docs/VANILLA_SPARSE_BYTEEXACT_REVERIFY_2026_09_08.md:90`,
  `docs/VANILLA_EXACTMATH_ENDTOEND_FPS_2026_09_08.md:84`.
- Title 57.8 fps: `docs/VARIANTS_INDEX.md:56` (→ recovered
  DOOM_MINFLOP_TITLE_REALTIME_2026_09_06.md). Browser E1M1 23.0 fps:
  `docs/REALTIME_BROWSER_DOOM_REPORT.md:31`. 15.1 ms/step (0.5B monolith, batched):
  `docs/recovered/docs/DOOM_ON_EXACT_05B_MEASURED_2026_09_05.md:77`. 4,796-step folded
  title: `docs/DOOM_REALTIME_ACHIEVED.md`.
- fp64 on the shipped machine: 30K steps, pc/AX/SP/BP identical every step, 857
  steps/s (gated ABI translation): `docs/DOOM_ON_MINPARAM_SHIPPED.md` (canonical
  commits `d4c4deb8`+`197fe278`).
- The optimizations section (DRAWPATCH 6,627,391→4,796; 665M Rust draft; 10–14×/63.6×;
  2.0→0.43 µs; 1.79–1.84×/1.35×/0.788/1.88×; 2,140–5,408× eviction; CUDA-graphs 3.3×
  slower; searchsorted 267.5 vs 1,796 ns, 8/1M divergences; op-gather ~434 ops/s and
  the CSR/COO bit-exactness split; 14.98/12.91 µs → 36.4/42.3 fps throughput vs 8.3/23.1
  honest; AOT 160–221M vs 382M non-exact; WASM checkpoint ~105M steps/s, 18–20 fps e2e;
  min-param 0.101 µs/step + 2.48 ns ADD): verified against
  `DOOM_REALTIME_ACHIEVED.md`, `PERF_LADDER_FINAL.md`, `CUDA_GRAPHS_MULTI_STEP.md`,
  `HONEST_REALTIME_FPS_KV_STRATEGY_2026_08_24.md`,
  `VANILLA_SPARSE_BYTEEXACT_REVERIFY_2026_09_08.md`,
  `VANILLA_EXACTMATH_ENDTOEND_FPS_2026_09_08.md`, `AOT_DRAFT_ENGINE_REPORT.md`,
  `MINFLOP_DOOM_AUDIT.md`, `BROWSER_C4_PLAYGROUND.md` (canonical `6861b79e`).
- Browser: 29 KB WASM `BROWSER_DOOM_REPORT.md:71`; 549M steps/s WGSL verify
  `WEBGPU_DRAFTING_REPORT.md:68`; 18.02B steps / 0 mismatches / 1h49m
  `VARIANTS_INDEX.md:20` (carried by the index; the report file itself no longer
  contains the figure — noted, not fixed).

## Qwen sections — PASS with the standing disclosure
- The 0.5B paragraph's numbers (17,534 FFN, 1.18B/457,520, 18L divide) and the
  host-driven disclosure paragraphs: verified previously and re-checked against
  `docs/FEATURE_MATRIX.md` / `docs/CANONICAL_MODELS.md` / the audit of 2026-11-18.
  The autonomous build is correctly described as in-progress.
- **FIX:** selection logit gap "about 40" → **about 16**
  (`c4_min/qwen_full_vm.py:1470`: "G=16 -> net ~16 logits (softmax weight ~1.0)").

## Proofs — PASS (one FIX)
- Exhaustive divisors, 65,537-value carry check, Z3+Lean, composition:
  `docs/INTERP_PROOF.md` (Lean section: core-only, no sorry, `#print axioms` clean).
- **FIX:** "about 140 theorems in Lean" → **about 130** (counted live:
  interp_lean.lean 14 + interp_lean2.lean 82 + interp_lean_fp.lean 34 = 130).
- Interpretability-testbed claim (scrubbing/zero-ablation recover the circuits;
  gradients/SAEs/transcoders confidently wrong):
  `docs/INTERPRETABILITY_ON_MINFLOP.md` + `_WAVE2.md` + `INTERP_ACDC.md`/`INTERP_SAE.md`.

## Speculation / KV / bundles — PASS (one FIX)
- **FIX:** "draft model can go about 1000× faster" → "thousands of times faster
  (Rust draft ~665 M steps/s vs the transformer's ~857 steps/s)" — the old number
  was both unsourced and an understatement.
- Bundles 150–200 KB: `docs/BLOG_SPEC.md:918` +
  `docs/BLOG_IMPL_CORRESPONDENCE_AUDIT.md:601` (which notes sizes not re-measured —
  carried as spec claim).
- 35-token frame: `docs/BLOG_SPEC.md` + the release rules (`docs/GOALS.md`).

## FLAG — measurements that do not exist yet
1. **Six-defect enumeration** (L1077): each defect is individually documented
   (e.g. `BUG_ROOT_CAUSE_JSR_LEV.md`, `INTERP_PROOF.md` sign-extension/NaN regions)
   but no single committed ledger enumerates exactly those six. → **G5** (write the
   ledger) or trim the list to the individually documented ones.
2. **KV cache "1–10K tokens, logarithmic growth"** (L878): the measured anchor is the
   deep-loop build's flat 5–8 frame cache; the 1–10K figure has no run. → **G1**
   (measure on the long-running autonomous build) or restate from the deep-loop doc.
3. **d3200 end-to-end gameplay fps** (L1032 "goes here when it's done"): correctly
   withheld; needs the GPU-0 reboot. → **G4**.
4. **0.5B autonomous column** (speed, corpus pass-rate): correctly withheld until
   stage 1 gates land. → **G1**.

## Out-of-scope note
`/tmp/mach_500k.log` (500K-step fp64 Doom extension) was still mid-run at audit time
(~200K steps, ~610 steps/s, no crash) — NOT cited, per the rules.

## Addendum (2026-11-20, post-merge)

The E1M5 tic claim was revised after the DEMO1 lineage merge into c4_doom byod-build
(branch `byod-demo1-merge`, merge commit `ac96f9f`): the lineage's committed verification
log (`id_port/_EXTEND_LOG.md`) carries **whole-DEMO1 E1M5, lt=1..5027, byte-exact modulo
5 gcc-UB pixels** (fix-by-fix history 60 → 77 → … → 5027; commits `d7e0269`+`3b6ef2b`),
superseding the audit's earlier 30-tic figure (and the original 81, which had no carrier).
Cited as lineage evidence, not a fresh run — a re-run of the merged branch's verification
on a full BYOD build is queued behind the heavy transpile.
