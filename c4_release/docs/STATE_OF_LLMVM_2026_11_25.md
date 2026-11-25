# State of llmvm, 2026-11-25

*[draft — AI-written, pending review]*

This is a one-page summary for the owner. Every number traces to a footnote in
`FEATURE_MATRIX.md`; per-claim test and proof status is in `STATUS_MAP_2026_11_25.md`; open
work is in `COVERAGE_CHECKLIST.md` §G. "Spec" means speculate-and-verify: every accepted step
or token is checked by the model or machine itself. IN PROGRESS means an unmerged agent
branch, quoted at its latest commit.

## llmvm-qwen2.5-0.5b (canonical): v2, sha `8306321d`, 915,996 non-zeros, not uploaded

| | status |
|---|---|
| Runs as | a stock Qwen2.5-0.5B config, causal, `input_ids` only, 35 byte tokens per VM step |
| ISA | everything except I/O; DIV/MOD is radix-16 inside the frame |
| Corpus 1,096 | 1,096/1,096 (v1, package loop). v2: 1,082/1,088 uncompacted, the rest with compaction |
| DIV/MOD operands | v2: 464/464 + 5,200/5,200 (CPU and GPU), edge set 20,402/20,402 |
| Proven | 145 v2 jobs: decode, fetch to 32,767, memory read path, divide setup incl. FMA. Per-trace order invariance 11/11, conditional on a torch silu assumption that is itself REFUTED |
| **Broken** | **divide not order-invariant**: a legal fp32 summation order flips `mod_below` (L21 `down_proj`) |
| Limit | live reads older than ~12K tokens fail (bracketed at 11,956–12,070); compaction covers it |
| Speed (v1) | plain 19–25 tok/s on GPU; lean runner 70 tok/s CPU; spec 968 tok/s B=1, 6,569 tok/s at 64 lanes |
| KV eviction | exact and proven; about 10× smaller cache, about 2× tok/s |
| IN PROGRESS | I/O (5/5 battery); self-host (one-liner and if/else compiled exactly on v2-reach weights); v3 memory head (age limit proven gone); emulation (code only); SGD-stable variant |
| Not yet | Doom (unreachable with this memory layout); emulation results; HF upload |

## llmvm-fp64: 217 stored weights, uploaded v1; v2 (SP/BP wrap) awaiting swap

| | status |
|---|---|
| Correctness | composed step PROVEN: v1 for the first 524,285 steps; **v2 with no step bound** |
| Corpus | 1,096/1,096, every step (v1 and v2) |
| Self-host / emulation | yes; own-forward 7/7; depth 2 and depth 3 |
| Doom | **boot→HALT, 97.55M steps in one verified process**, re-run under the fixed verifier. E1M1 12/12 frames (re-run under the fixed verifier queued) |
| Browser | `/doom/canonical/`: a JS port of the fp64 step verifies Doom (behind login) |
| Speed | plain 793–810 steps/s; sound pipelined spec 381K–511K steps/s on GPU |
| Caveats | memory, I/O, ABI and signed divide are driver-side in Doom; DIV/MOD unsigned |

## llmvm-fp32: 332 stored weights, packaged, not uploaded

| | status |
|---|---|
| Correctness | composed step PROVEN for every number of steps |
| Corpus / self-host / emulation | 1,096/1,096 every step; self-host 3 programs; own-forward 7/7; depth 3 under spec |
| Speed | plain 43–45 steps/s; spec 315K–406K steps/s on GPU |
| IN PROGRESS | Doom boot→HALT and E1M1 12/12 under spec; SGD construction 1,096/1,096; 35-byte-frame cells (both machines, 1,096/1,096) |

## Open items, in suggested order

1. **0.5B divide redesign**: keep every `down_proj` row under 2^24 grid units, so tokens hold
   in every summation order. Then widen the CIF silu rule and re-certify.
2. **0.5B memory head**: pick v3 or v2-reach, gate it fully, cut v3.
3. **Merge** the 0.5B I/O and self-host branches (finish the loop compile), then build the
   0.5B emulation.
4. **Queued re-runs**: E1M1 under the fixed verifier, fp64 depth 3 on v2, the x4 horizon on v2,
   CIF corpus88.
5. **Owner decisions**: upload 0.5B v2 and fp32; swap fp64 to v2; open the Doom pages.
6. **Realtime Doom** on a canonical model (now ≈ 4.7 min per E1M1 frame on fp64 CPU, *derived*);
   signed DIV/MOD in the ISA; blog update.
