# SELFHOST_05B — self-hosting and long programs on llmvm-qwen2.5-0.5b

*[draft — AI-written, pending review]*

Branch `feat/05b-selfhost-paging` (base: `rebuild/05b-v2`, then `minflop-canonical` with v2
merged, `a07f1a1f`). Everything here is an opt-in wrapper. The canonical v2 weights
(`8306321d`) are unchanged. One new weight set is proposed, **v2-reach** (§3): it changes
three entries of one tensor.

Status legend: ✅ done · 🟡 partial/battery · ❌ not done · 🔄 running.

## 0. Summary

| item | result |
|---|---|
| (a) code paging: prompt holds a resident subset of the program; host re-pages on a fetch miss | ✅ built (`c4_min/paged_longrun.py`); EXH proof on the abstract machine (§2.3); real weights: corpus88 88/88 token-exact under paging (§5) |
| (b) initial-memory section + compiler-ABI start state | ✅ built as code (`c4_min/selfhost_05b.py`); Z3 + EXH proof (§4); ABI equivalence EXH (§4) |
| (c) long-lived values stay readable | ✅ with the **v2-reach** weights: live hit proven for every age < 24,638 tokens (robust tier) / 26,123 (real tier) at every position ≤ 32,767; v2 proves 11,121 / 11,956 (§3) |
| on-machine compile, one-liner | see §5 (filled from the run) |
| on-machine compile, if/else and loop | see §5 |
| 88 corpus compiled on-machine | not attempted (§7) |
| Doom boot→HALT | stops early, see §6 |

## 1. What blocked self-host (from AUTONOMOUS_VM_LONGRUN.md) and what each piece does

| blocker | fix here |
|---|---|
| compiler = 6,383 instructions = 51,065 prompt tokens > 32,768 positions | code paging (§2): only ~1,000–1,300 instructions are resident at a time |
| 460 cells of initial data/argv, no initial-memory section | initial-memory section as code (§4) |
| start state SP = BP = 0x400000, `main(argc, argv)` vs seed SP = BP = 0x10000 | start stub `ADJ 0xFC001; ENT 0` (§4) |
| READ/PRTF (2 sites each) | memory-I/O compiler variant (source in initial memory, result header in memory). The I/O agent's wrapper (`feat/05b-io`, WIP at `4bc87bdb`) is not integrated |
| ~765 live memory cells; reads of writes older than ~12K tokens fail | measured live set (§3.1); **v2-reach** doubles the read reach; R_Z live-set rule; opcode globals inlined in the variant |

## 2. Code paging

### 2.1 Mechanism (`c4_min/paged_longrun.py`)

The prompt is `BOS, entry(i) for i in R (ascending), SEED, seed frame`, then the kept
frames. `R` is the resident set, and each entry is the same 8 tokens `build_prompt` emits
(`MIN, i & 0xFF, (i >> 8) & 0xFF, OP, imm0..3`).

* **Residency rule P1.** Every PC that a frame in the context is fetched through is resident.
  That is PC(f) for every kept frame f, plus PC 0 (the seed's). The next frame fetches
  through PC(last), so it is included.
* **P2.** No two resident instructions share their low 16 bits. Pages are aligned blocks.
  Two pages alias iff they are congruent mod 65536/page, and the pager never co-loads
  aliasing pages. This is what lets programs larger than 65,536 instructions (Doom: 863,695
  translated) be paged. A full-prompt encoding cannot represent them at all.
* **Page miss.** At a frame boundary, if the page of PC(last) is not resident, the host
  rebuilds. It compacts (rules R1–R4 unchanged) and chooses pages in this order: the P1
  pages, then static-successor prefetch (the next page plus every JMP/JSR/BZ/BNZ target in
  the missing page, BFS depth `prefetch`), then most-recently-used pages up to the budget.
  Then it re-prefills.
* **What the host does.** It decodes PC tokens, reads the program to choose pages (as
  compaction reads store widths), and selects verbatim program entries. It never creates
  or alters a token. This is the same strain as compaction ("host routes tokens").
* **Speculation.** The driver takes any engine with `prefill`/`advance`. With a draft, a
  round may run past a boundary where the host rebuilds. Tokens past that boundary are
  discarded, and the rebuild's prefill supplies the next token. Every kept token is
  therefore the argmax in the context the plain paged loop uses.
* **Why paging rather than a denser encoding.** GLM's measurement (`glm/05b-program-fetch`,
  unverified WIP) found 51,101 → 21,950 tokens for the compiler if zero immediates are
  dropped, and 10,608 for fused small immediates. Both need a new entry grammar, i.e. new
  L0/L1 weights. Even at 1 token per instruction, Doom's 863,695 instructions are 26× the
  position range. Paging has no such limit and needs no weight change.

### 2.2 Why it is sound on the real weights

* **Fetch lemma, phase-compensated** (`05bstep-fetch-lemma-comp-{real,robust}-v2d`,
  PROVEN). Quantified over every PC in [0, 2^16), every competing index, every
  Δ ≤ 32,767 and every position ≤ 32,767: the matching anchor outscores every other row
  by > 104 nats, so non-matching weights are exactly 0 in fp32. The statement does not
  depend on which other entries are present. A resident subset that contains PC's entry
  (P1) and no alias of it (P2) therefore fetches exactly what the full program would.
* **The paged prompt has the full prompt's grammar** (BOS, whole 8-token entries, SEED,
  seed frame). H_F (G_INSTRE only on anchor rows, IDXB = ±1.5·index bits) and the head
  census (`05b-compaction-head-census-v2r`: FETCH reads only through PCB → IDXB, D3) hold
  exactly as for the full prompt. Entry rows are only ever read by the entry's own L0/L1
  fixed-distance heads and by FETCH.
* Remaining reads (K1, K3, K4, K5) are those of the compaction proof (PROOF_05B_COMPACTION).
  Positions change at every rebuild, as they already do under compaction.

### 2.3 Proofs and gates

| item | domain | method | job | status |
|---|---|---|---|---|
| real `run_paged` + real `Pager` + real `select_frames` (+R_Z, +prefetch) with the compaction abstract machine, which reads **only resident prompt entries** (non-resident fetch or alias = Poison), emits the byte-memory ISA-oracle stream | all 137,560 programs of 1..4 instructions over the 19-symbol alphabet × 7 configs (minimal residency with a miss on almost every new PC, forced rebuild every 1–2 frames, page 1–2, tail 2–3, R_Z, MRU + 3-page budget, prefetch 2) | EXH | `selfhost05b-paging-exh-len4-r2` | see §8 |
| same, programs of 1..5 instructions | 2,613,659 bodies, 16 shards | EXH | `selfhost05b-paging-exh-len5-{00..15}of16-r2` | see §8 |
| checker teeth: a pager that drops one P1-required PC is caught (Poison) | programs ≤ 3 | EXH | `selfhost05b-paging-teeth-dropmin` | ✅ PROVEN |
| real weights, corpus88 under paging (32-instruction budget, compaction every 8 frames, R_Z) | 88 programs | BATTERY | runs `c88_paged_*` | v2-reach: **88/88 token-exact and halted** (81 with page 4, the 7 needing more P1 room with page 2); 53 programs had ≥ 1 page miss, 116,631 tokens; v2 canonical: see §5 |

## 3. Long-lived values: the memory-read reach and the v2-reach weights

### 3.1 The compiler's live set (reference measurement, `analysis/selfhost_05b/`)

The compaction rules keep one store frame (plus its predecessor) per live word. Measured
on the reference with the real `select_frames`, the compiler needs:

| program | steps | tokens | distinct PCs | latest-writer frames at exit | max kept frames (R_Z, variant) |
|---|---|---|---|---|---|
| one-liner | 15,538 | 543,830 | 2,424 | 246 | 472 (16.5K tokens) |
| if/else | 47,667 | 1,668,345 | 2,805 | 313 | 627 (21.9K) |
| loop | 54,354 | 1,902,390 | 2,776 | 325 | 646 (22.6K) |

These are far above v2's proven live-hit reach of 11,121 tokens robust / 11,956 real
(≈ 320–340 frames). Measured levers:

* **R_Z (zero-valued bytes need no key), no premise.** −2 to −5 %.
* **Opcode globals inlined** in the compiler variant (36 start-up constants, each a live
  word for the whole run). −36 latest writers.
* **R_SP (drop popped stack) is refuted.** Its premise fails: after `ENT n` the STK
  register reads the stale word at the new SP, which is popped data
  (`check_psp.py`: REFUTED at step 392 of the one-liner). It is implemented but off, and
  must stay off.

### 3.2 v2-reach (`c4_min/autonomous_qwen05b_reach.py`)

The memory CAM query (L22 q-head 7, kv group 1) changes on the **query side only**, so the
shared K/V and the group's other heads are unchanged:

| lane | v2 | v2-reach |
|---|---|---|
| pair 22 (zero sink), on ONE | √7.96·G = 6206.964 | √7.94·G = 6199.161 |
| pair 23 (recency/load gate), on ONE / LMQ | −800 / 1600 | −320 / 640 (× 0.4) |

The sink level is now 7.94 G², still above the worst one-nibble mismatch at 7.924 G². The
recency term is 0.4× smaller, so a live exact match beats the ≤ 24-token END sink to a
greater age. The cost is that the newest-of-equal-address step is smaller, so latest-wins
is proven only from a larger gap. Weights: state dict
`a822f1a404ae32e4f658ce8ca79ab4d743cd1ee1d6e2221e748d951bf443c304`, 915,996 non-zeros
(same support), sparse export `~/c4_runs/selfhost_paging/weights/llmvm_qwen05b_v2reach.sparse.npz`
(built without densifying: `patch_sparse` streams the sha).

| statement (prove_memcam.py on the v2-reach dump, all 8 pq shards each) | v2 | **v2-reach** |
|---|---|---|
| live hit wins, every pq ≤ 32,767, robust tier (any fp32 summation order) | age < 11,121 | **age < 24,638** |
| same, real tier | age < 11,956 | **age < 26,123** |
| zero read via END sink ≤ 24 tokens | ✅ every pq | ✅ every pq (sink frontier 976 robust / 1,065 real) |
| latest-wins, real tier | gap ≥ 70 | gap ≥ 140 |
| latest-wins, robust tier | gap ≥ 1,400 | gap ≥ 3,500 |

Jobs `selfhost05b-reach-memcam-{real,robust}-{0..7}of8`: 16/16 PROVEN.
`selfhost05b-reach-provenance`: PROVEN. It checks that the v2 dump equals the v2 package
export on all 168 matrices, that the v2-reach export differs in exactly the 3 recorded
entries, and that the patched dump (sha `59d94693`) equals the v2-reach export.

**Trade-off, stated plainly.** Small-gap latest-wins (equal-address stores 1–4 frames
apart) is battery-only in both builds. v2-reach weakens the proven gap (70 → 140 real).
Battery: corpus88 88/88 under paging on v2-reach (§2.3). Age demonstration: §5.

## 4. Initial memory, argv, start state

`c4_min/selfhost_05b.py`, `image(words, data, argv, extra_mem)`:

1. **Start stub**: `ADJ (0x400004−0x10000)/4; ENT 0` takes SP = BP from 0x10000 (seed) to
   SP = BP = 0x400000. ENT 0 stores the seed BP at 0x400000, above the ABI stack.
2. **Initial-memory section**: for every aligned word with a non-zero initial byte (data
   segment at 0x10000, argv strings + pointer array at 0x18000, compiler source at
   0x1C000), the section is `IMM addr; PSH; IMM word; SI`. The model executes it like any
   code, so every initial byte reaches memory through a store frame the model emits and
   the reference checks. The values are immediates (program constants).
3. **ABI prologue** `IMM argc; PSH; IMM argv; PSH`, then the code with branch targets
   relocated.

| item | method | job | status |
|---|---|---|---|
| group lemma: `IMM a; PSH; IMM v; SI` from any sp/ax/memory (a aligned, word disjoint from the push slot) leaves sp, sets ax = v, memory = mem[sp−4..):=a then [a..a+4):=v | Z3 (bit-vectors + arrays, unsat) | `selfhost05b-init-section` | see §8 |
| per image (3 compiles, 3 compiled programs, Doom): section lists every non-zero word once; reference execution yields the ABI initial memory on every byte outside [STACK_TOP−4, STACK_TOP+4) | EXH | same job | see §8 |
| the 0.5B images halt with the same final PC (relocated), AX, SP, BP as the package compiler-ABI reference (`ref_trace_compiler_abi`, memory preloaded, SP = BP = 0x400000); the compiles return the same result memory as that reference and as the host compiler; the compiled programs exit 42/10/45 | EXH (complete executions) | `selfhost05b-abi-equivalence` | see §8 |

**Compiler variant** (`analysis/selfhost_05b/make_variant.py` → `system_prompt_mem.c`,
bytecode in `system_prompt_mem.json`, 5,906 words + 312 data bytes):

* input from `SRC_IN` instead of `read(0, …)`;
* result header {NCODE, CODE, NDATA, DATA} at `OUT_HDR` instead of the printf listing;
* the 36 opcode-number globals inlined as literals.

No I/O opcode executes. The reference compile output equals the host compiler's for all
three sources (`results/reference_measure.json`). `--no-inline-opcodes` reproduces the
first variant byte for byte.

## 5. Gates on the real weights (every emitted token vs the byte-memory reference)

Runner: `c4_min/run_selfhost_05b.py` (lean sparse runner, B = 1, speculative with the
reference as untrusted draft, chunked prefill). The opt-in last-dim softmax layout
(`LeanVM.softmax_lastdim`, same math, 17× faster at 32K context: 1.84 s → 0.106 s per
140-token forward) is on for all runs below.

RESULTS_TABLE

## 6. Doom on the 0.5B

DOOM_SECTION

## 7. What remains and why

REMAINS_SECTION

## 8. Proof/test jobs

JOBS_TABLE

## 9. Proposed FEATURE_MATRIX / STATUS_MAP text (0.5B column)

MATRIX_TEXT

## 10. Files

* `c4_min/paged_longrun.py`: paged driver, Pager, engines (Lean, HF, RefEngine).
* `c4_min/selfhost_05b.py`: compiler variant loader, image/start stub/initial-memory section, streaming reference.
* `c4_min/autonomous_qwen05b_reach.py`: v2-reach patch (dense builder and sparse streaming).
* `c4_min/run_selfhost_05b.py`: gates (compile, corpus88, agegap, doom).
* `c4_min/doom_image_05b.py`: Doom image as a 0.5B program.
* `c4_min/fast_qwen05b.py`: opt-in `softmax_lastdim` (default off; canonical paths unchanged).
* `analysis/selfhost_05b/`: variant generator, reference measurements, schedule simulator,
  paging checker, init-section and ABI proofs, P_SP check, reach patch/provenance, results.
