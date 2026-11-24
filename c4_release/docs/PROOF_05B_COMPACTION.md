# PROOF_05B_COMPACTION — frame-selection compaction is semantics-preserving

*[draft — AI-written, pending review]*

Target: the 0.5B long-run protocol (`c4_min/autonomous_longrun.py`, design in
`docs/AUTONOMOUS_VM_LONGRUN.md`). At a frame boundary the driver rebuilds the
context as `prompt + a subset of the emitted 35-token frames, verbatim, in order`
and re-prefills. Claim: for any program and any execution prefix, the kept subset
gives every later step the same reads as the full history, so the model emits the
same tokens.

Branch `proof/05b-compaction`; all artifacts in `analysis/proof_05b_compaction/`.
Queue verdicts are in `~/c4_runs/proof_queue/done/05b-compaction-*.json`.

## 1. What a step reads (the dependency kinds)

`absmachine.py` is the formal object. It maps a token context (prompt + any list of
frames) to the next token, using only these reads:

| kind | read | key |
|---|---|---|
| K1 PREV | registers (PC, AX, SP, BP, STK bytes) of the frame immediately before, *in the context stream*; own earlier tokens | fixed token distance (<= 35 + offset) |
| K2 FETCH | opcode/immediate in the prompt | low 16 bits of the stream-predecessor's PC |
| K3 MEM | byte at address a | most recent key for a in the context, else the zero sink |
| K4 HALT | token after a frame's END | that frame's fetched opcode (so its predecessor's PC) |
| K5 POS | 1/N phase compensation, BOS park lanes | absolute position; no machine state |

Keys (K3) are made by frames whose *fetched* opcode is a store: real keys
(MADDR+k -> MVAL byte k, k<1 for SC else 4, from the frame's own tokens) and early
keys for SI/SC (predecessor STK + k -> own AX byte k). Sinks: BOS, and row 33 of every
frame whose fetched opcode is not a store (carrying its own MVAL byte 3).
The abstract machine models mis-fetch: after compaction a run head's stream
predecessor is not its true predecessor, and it is read with whatever opcode that PC
names. Any read decided by a non-zero sink, or any fetch miss, raises `Poison` (counts
as a counterexample).

The selection (`select_frames`): R1 last `tail` frames (default 3); R2 every store frame
that is the latest writer of >= 1 byte; R3 a kept store's predecessor; R4 a store
frame directly after a kept frame (and frame 1 if it is a store: "seed rule").

## 2. The theorem and its proof

Invariant Inv(X, L) on a context X after L emitted frames (frames 1..L, seed 0):
J0 X ⊆ 1..L and L ∈ X; J1 L-1 ∈ X; J2 kept stores have their predecessor;
J3 the true successor of a context frame (or of the seed) that is missing from X is a
non-store; J4 every byte's latest writer is in X.

| lemma | statement |
|---|---|
| G0 | the empty history satisfies Inv |
| G1 | in an Inv context: every frame's model-computed store-ness equals its true store-ness (a run head H is fetched through the PC of X, the last kept frame before it, so it is read with the opcode of X's true successor, which J3 makes a non-store); every store frame and the last frame are faithful (stream predecessor = true predecessor); no non-last frame is read as HALT |
| G2 | the true latest writer of every byte is an effective key, no effective key for that byte is more recent, unwritten bytes have no effective key |
| G3 | Inv(C) ∧ Closure(C,K) ⇒ Inv(K), Closure = what R1(tail>=2)–R4+seed guarantee |
| G4 | Inv is preserved by appending the next emitted frame (latest-writer map updated) |
| G5 | the driver's R3 assertion (`missing predecessor`) can never fire |
| Lemma B | the real `select_frames` code satisfies Closure, on every finite context (bounded, exhaustive) |

Composition (unbounded length): by induction on emission count with G0 base, G4 for each
emitted frame and G3 at each compaction, every context the driver ever builds satisfies
Inv. In an Inv context, G1+G2 say every K1/K2/K3/K4 read has the same value as in the
full history: K1 reads the last frame, faithful by J1/G1c; K2 uses the last frame's PC;
K3 is G2 (early keys: a store frame is faithful, G1b, so its early key equals the real
one); K4 is G1c/G1d. Sinks are zero because every sink frame is a true non-store frame
(G1a), whose MVAL tokens are 0. Hence the next frame is identical, and the step repeats.
The step from "Closure" to the real code is Lemma B (bounded: n <= 12 indices — the only
unbounded-length gap; closed by code inspection in §3).

## 3. Results

Status legend as INTERP_PROOF_COVERAGE.md: ✅ done · 🟡 partial/battery-only · ❌ gap · 🔄 queued.

| item | statement | domain | method | artifact / queue job | status |
|---|---|---|---|---|---|
| G0-G5 (Z3) | the invariant lemmas of §2, each rule's necessity for Inv (sat counter-models), sanity model sat | unbounded histories; st/wr/lw/membership uninterpreted | Z3 | `compaction_z3.py` / `05b-compaction-z3-invariant` | ✅ PROVEN |
| G0-G5 (Lean) | same lemmas, Lean 4 core, no sorry, no sorryAx | unbounded histories, any address type | LEAN | `compaction_lean.lean`, `run_lean.sh` / `05b-compaction-lean-invariant-r2` (the first record `...-lean-invariant` REFUTED rc=134 is the queue's address-space-limit bug: Lean could not create a thread) | ✅ PROVEN |
| G6 sink distance (Lean) | the maximal store run ending at L and the non-store frame before it are in every Inv context (nearest zero sink at the same distance as in the full history) | unbounded histories | LEAN | `compaction_lean.lean` `sink_run_kept` / `05b-compaction-lean-invariant-r3` | ✅ PROVEN |
| Lemma B (code ⇒ Closure) | the real `select_frames` never asserts, satisfies R1(tail>=2)/R2/R3/R4/seed, equals the block characterisation, idempotent | every context over indices 1..n, n <= 12, every {absent, non-store, stale, live} pattern satisfying J0-J2, tail 2 and 3: 5,322,240 contexts | EXH | `check_select.py` / `05b-compaction-select-closure-n12` | ✅ PROVEN (bounded n; unbounded by code inspection, below) |
| trace BMC, real selection | reads at 13 byte addresses + HALT decision equal the full history, no Poison, J0-J3, for every compaction schedule | full symset (10 symbols, overlapping word/byte stores, SI/SC early keys) depth <= 7, tail 3 / tail 2 | BMC | `check_traces.py --part full3/full2` / `05b-compaction-bmc-traces-full-tail3`, `...-full-tail2` | ✅ PROVEN both (8,555,554 traces each; 10.7M / 11.1M contexts) |
| trace BMC, deep | same property | 5 symbols depth <= 9, tails 3 and 2, 5 first-symbol shards; + R4 unnecessary without stores to bytes 0..3 | BMC | `check_traces.py --part deep --deep-depth 9 --shard i/5` / `05b-compaction-bmc-traces-deep9-{0..4}of5` | ✅ PROVEN (5/5 shards) |
| checker teeth | tail=1, -R2, -R3, -R4 each produce a counterexample; seed clause reported | full symset depth <= 6 | BMC | `05b-compaction-bmc-traces-mutants` | ✅ PROVEN |
| end-to-end, real driver | real `run_longrun` + real `select_frames`, absmachine as the model, emits exactly the ISA-oracle stream; 4 configs (compact every 1/2/3 frames, tail 2/3) | all 137,560 programs of 1..4 instructions over a 19-symbol alphabet (+HALT) — 102,821 halt within 40 steps; 411,284 runs, 248,486 compactions | EXH | `check_programs.py --mode exhaustive --max-len 4 --shard i/8` / `05b-compaction-programs-exh-len4-{0..7}of8` | ✅ PROVEN (8/8 shards) |
| end-to-end, length 5 | same | all 2,613,659 programs of 1..5 instructions (1,811,438 halt within 40 steps; 7,245,752 runs, 7,810,376 compactions), 32 shards | EXH | `check_programs.py --max-len 5 --shard i/32` / `05b-compaction-programs-exh-len5-{00..31}of32` | ✅ PROVEN (32/32 shards) |
| real-weights read census | every head classified, 0 holes, D1/D2/D3, key rules = absmachine | all 24 layers × 14 heads, all FFN units of the canonical build | static weight analysis | `head_census.py` / `05b-compaction-head-census` | ✅ PROVEN under S1/S3/E1; hole H1 (§4) |
| real weights, adversarial runs | compaction after every frame on 5 adversarial programs; abstract predictions (pass / exact first bad token) match | 5 programs | BATTERY | `real_model_runs.py` → `results_real_model_runs.log` | 🟡 BATTERY (all agree) |
| real weights, long runs | 100,066-token program, 88/88 corpus with compaction forced (from the long-run branch) | measured | BATTERY | `validate_autonomous_longrun.py` | 🟡 BATTERY |
| random program search | no stream change | 20,000 random programs, 5-16 instr, + mutants | search | `05b-compaction-programs-random-search` | 🟡 search done (INCONCLUSIVE by design): 9,227 halting programs, 36,908 runs, 98,205 compactions, 0 counterexamples; mutants tail=1/-R2/-R3 caught, -R4 and -seed not caught in this sample |

**Lemma B for unbounded n (code inspection, not machine-checked).** `select_frames`
only adds indices that are in the context (R3's `assert` is G5); it starts from
live ∪ tail (R1, R2), and its `while changed` loop exits only after a full pass over
`keep` added nothing, i.e. when every kept i satisfies the R3 and R4 tests and the seed
test. Termination: `keep` grows monotonically inside the finite context. These are
exactly the Closure axioms, for any n. The bounded EXH run checks the same code
mechanically up to n = 12 and additionally its characterisation and idempotence.

**What is proven, put together.** For every program and every prefix, of any length,
every context the driver builds satisfies Inv (Z3+Lean G0/G3/G4 + Lemma B), and in an
Inv context absmachine's K1-K4 reads equal the full history's (G1/G2) — so absmachine
run under compaction emits the same stream as without it. The real driver code is in
the loop for all programs of <= 5 instructions. The link from absmachine to
the real weights is the census: every head is one of absmachine's read kinds and every
key rule matches, under S1/S3/E1 and with hole H1. The numeric side (N1: margins of
the real fp32 model on compacted contexts) is BATTERY only.

## 4. Tie to the real weights: head census

`head_census.py` reads the canonical build (`c4_min/autonomous_qwen05b_divmod_endpark.py`)
and classifies every (layer, q-head) whose o_proj block is non-zero from the weights
alone (labels are only names). Queue job **05b-compaction-head-census: PROVEN**
(results/head_census.json):

| kind | heads | read | dependency kind |
|---|---|---|---|
| FIXED | 77 | RoPE selector on the ONE lane at a decoded distance 0..68; targets are own-frame rows or the previous frame (deepest: previous-frame offset 1); 7 read prompt rows only | K1 PREV |
| FETCH | 2 (L2 h0 op, L2 h7 imm) | content CAM PCB -> IDXB | K2 |
| MEM | 1 (L22 h7) | content CAM MQB -> ADRB + recency/gate lanes; K columns = ONE, ADRB[0..15], BOS, G_MNPE, G_MEME | K3 |
| UNIFORM | 1 (L0 h4) | Q = 0, reads the BOS count (1/N) | K5 POS |
| NO-OUTPUT | 1 (L2 h3 `fetch2_op`) | Q wired, o_proj block zero: writes nothing | — |

Zero unclassifiable heads. Dataflow (abstract interpretation over row offset x residual
dim, through every attention head and every FFN unit): **D1** every emitted token
depends only on its own frame, the frame before it in the stream, PROG, MEM, POS;
**D2** everything the MEM head reads from a key row (K and V) depends only on that
row's own frame, the stream predecessor, PROG, POS, never on MEM (no read-through-
read chains); **D3** fetch queries depend only on the previous frame's PC bytes 0..1;
no cross-frame FIXED read touches a derived (non-embedding) dim. FFN key rules read
back from the weights equal absmachine's: G_MEME = AND(opcode, row) exactly on
{PSH,JSR,ENT,SI rows 30-33, SC row 30, SI rows 6-9, SC row 6}; LST = STORE_OPS; sink =
row 33 AND NOT LST; key address from own MADDR rows 30-33 and predecessor STK rows 6-9
(4 FIXED heads); key value = own input byte.

Assumptions of the census (stated in the claim): **S1** a FIXED head attends exactly at
its decoded distance (a float margin — not proven here); **S3** RMSNorm acts as a per-row
scale; **E1** the row-enable table (which rows carry MSEL/BYTEPOS/ARITH/INSTRE enables),
checked on real hidden states by `real_model_runs.py --probe` on an ordinary 16-frame
context and a compacted one (0 bad of 560 / 280 rows) — BATTERY.

**Hole H1 (the one read the census does not close).** D2 is coarser than absmachine:
the per-row table shows MEM-head K/V columns on rows 0-18 may depend on the stream
predecessor's AX bytes 0-1 and BP bytes 0-1 (rows 5-8, and 0-4/10-18), not only on its
PC and STK. For faithful frames this is harmless (predecessor = true predecessor, same
values as in the full run). For a run head H (stream predecessor X ≠ true predecessor),
those rows mix H's tokens with X's — a combination that never occurs uncompacted.
absmachine treats them as non-keys because H's fetched opcode is a non-store
(G1a), so G_MEME = 0 and G_MNPE = 0 on rows 0-32: their recency lane is −R_REC
(score −R² = −0.64M at a load query) against +R² for keys and the BOS/zero-sink gate
(√7.96·G_MEM)². Even a non-key row whose ADRB matched the queried address at full
amplitude would score 8G² − R² vs the sink's 7.96G² + R², i.e. lose by
2R² − 0.04G² = 1.28M − 0.19M ≈ 1.09M (G_MEM = 2200, R_REC = 800, before RMSNorm/
softmax scaling). That is a hand calculation from the builder constants, not a
machine-checked margin over the real fp32 forward: H1 stays open. The sibling jobs
`05b-memread-memcam-*` (worktree proof-05b-memread) prove MEM-CAM margins for keys and
sinks, not for gated-off non-key rows.

## 5. Side conditions

**S-live (kept frames vs live words).** Lemma B also proves the exact shape of the kept
set: `K = tail ∪ ⋃ {B ∪ {pred B}}` over maximal runs B of consecutive context stores
that contain a live store, start at frame 1, or meet the tail. So
`|K| <= tail + Σ_B (|B|+1) <= tail + 2·(#live store frames)`, and #live store frames
<= #live words touched (one frame writes <= 4 bytes, a word can need up to 4 frames
if written bytewise by SC). Kept context = prompt + 35·|K| tokens. Nothing in the
proof bounds this: a program with many live words grows the context without limit.

**Past the horizon.** In the default trigger mode the driver stops with
`termination = "live_set_too_large"` when `prompt + 35·|K| + 140 >= compact_tokens`
(or when selection keeps everything and the context is still at the limit). That is a
fail-stop: the run reports failure, it never emits from an over-long context. In the
testing mode (`compact_every=N`) there is no such check; that mode is not used for
long runs. The theorem says nothing about emissions after `live_set_too_large`,
because there are none.

**Position re-indexing.** After compaction the driver re-prefills from position 0;
kept frames are contiguous 35-token blocks, so a fixed-distance read (K1, distance
<= 35 + row offset, census check "never beyond the previous frame") lands on the
stream predecessor's token, which is exactly what absmachine models. Which reads are
position-relative:

| read | positional dependence | after compaction |
|---|---|---|
| K1 FIXED selectors | RoPE relative distance, exact | same distance, lands on stream predecessor (modelled) |
| K2 FETCH (content CAM PCB->IDXB) | RoPE content lanes; phase drift with distance to the prompt | distances shrink (subset) — stays inside the range an uncompacted run of <= `compact_tokens` already uses |
| K3 MEM (content CAM + recency lane `REC_PAIR=23`, `R_REC=800`) | recency = +R² cos(θ₂₃ Δ): picks the newest exact-match key; BOS sink shares the baseline | key order preserved (verbatim, in order); every Δ shrinks; but the *pattern* of gaps (e.g. two same-address keys adjacent after removal of the frames between them) also occurs in uncompacted runs only for adjacent stores |
| K5 UNIFORM (BOS count, 1/N phase compensation) / BOS park | absolute position N | N restarts at prompt+35·|K|, inside the compiled 20,000-position compensation horizon whenever the trigger (9,000) is respected |

These are numeric margins of the real model, not part of the discrete theorem. They are
assumption **N1**: *the real model realises absmachine's reads on every context of
<= `compact_tokens` positions whose frames are a verbatim ordered subset of a run.*
N1 is BATTERY here (§3 real-model rows); the per-head float margins of the MEM CAM
are the subject of the sibling `05b-memread-*` queue jobs (not mine).

**Driver bookkeeping.** The host decides is_store from the emitted MEM marker token
(`T_MST`), width from `code[prev_pc]` (full 32-bit PC; the model fetches by the low 16
bits — identical for any program that fits the prompt, < 65,536 instructions), and the
latest-writer map from the emitted MADDR tokens of every store frame. check_programs
drives the real `run_longrun` code, so this bookkeeping is inside the checked domain.

**Not covered.** Programs > 65,536 instructions (fetch aliasing); initial data
segments / I/O opcodes (not in this build); the `tail` argument < 2 (refuted, §6).

## 5b. Against the memory-read frontiers (docs/PROOF_05B_MEMORY_READ_PATH.md)

The memory-read proof (branch `proof/05b-memory-read-path`, jobs `05b-memread-*`)
proves the L22 MEM CAM only inside frontiers: (a) winning key age < 11,958 tokens
(robust 11,392) at query positions < 20,066; (b) latest-wins only for same-byte keys
>= 700 (robust 1,400) tokens apart; (c) an unwritten byte reads zero only while the
nearest zero sink is < 1,231 (robust 1,181) tokens back; nothing past ~22,067. Does
compaction keep reads inside them? `frontier_check.py` instruments every byte read of
absmachine on the context the model actually sees, through the real driver, full
history vs compacted (results/frontier_check.json):

| frontier | preserved by compaction? | why / counterexample |
|---|---|---|
| (a) key age, query position, 22,067 horizon | **yes, with the default trigger** | the driver compacts before `ctx + 35 >= compact_tokens` and stops with `live_set_too_large` otherwise, so every context (hence every key age and query position) is < `compact_tokens` = 9,000 < 11,392. Not true if a caller sets `compact_tokens` > 11,392, nor in the testing mode with `compact_tokens=10**9`. Measured: `dup_gap_shrinks` full history max key age 9,840 → compacted 4,695, max context 8,969. |
| (b) duplicate gap >= 700 | **no** | Selection removes frames *between* two kept stores, so two same-byte keys that were far apart can become close. Shape `dup_gap_shrinks`: `IMM 0x200; PSH; IMM 0x11223344; SI; NOP×25; IMM 0x200; PSH; IMM 0xAB; SC; NOP×280; IMM 0x200; LC; HALT`. The SI frame stays live (bytes 0x201-0x203) and the SC frame is live (0x200); the NOPs are dropped. Gap of the two 0x200 keys: 1,015 tokens in the full history → **140** after the default compaction at 9,000 tokens; the LC read is then outside the proven region. Short variant `dup_gap_short` (20 NOPs, compaction every 3 frames): 840 → 140. Real-weights run of the short variant: queue `05b-compaction-real-dupgap` (BATTERY) — **passes**: every token exact on the real weights at the 140-token gap (abstract prediction confirmed), so the real model's latest-wins works there even though it is outside the proven frontier. Context: the *uncompacted* machine already produces sub-700 same-byte gaps in ordinary code (any store followed within 20 frames by another store to the same byte, e.g. `overlap`, 140 tokens), and the real model passes those (§6 battery). Compaction cannot produce a gap below 35 tokens (kept frames are whole 35-token blocks), which uncompacted runs also reach. So compaction adds no new *kind* of context, but it can move a given program's read from inside (b) to outside it. |
| (c) nearest zero sink < 1,231 | **yes, exactly** | Lemma **G6** (`sink_run_kept`, Lean): in every Inv context the maximal run of store frames ending at the last frame, and the non-store frame before it, are all present, contiguous. So the distance from the next query back to the nearest zero sink (that frame's row 33, or the prompt/BOS when the run reaches frame 1) is identical to the full history's. Measured: identical maxima on all four shapes. The failing shape from the memory-read proof (`IMM 0x4FF; PSH×35; LC`, 1,227 tokens to the nearest sink in our position model) is a base-model limit; compaction neither causes nor fixes it. |

So the theorem of §2 transfers to the real model only on contexts where (b) holds or
where latest-wins at shorter gaps holds by battery; this is now an explicit
assumption of the composition (N1-b). (a) and (c) need no extra assumption beyond the
default trigger.

## 6. Adversarial search

No counterexample to the real rules was found anywhere. Each weakening of the rules
does break, and the abstract machine predicts the break on the real weights:

| search | domain | result |
|---|---|---|
| trace BMC mutants (queue `05b-compaction-bmc-traces-mutants`, PROVEN = all caught) | full symset depth <= 6 | tail=1: 6-frame `N N N N N HALT`, context [6] — HALT missed (HALT frame's predecessor dropped). drop R2: `N N W0 N N N`, context [4,5,6] — live word at 0..3 lost. drop R3: `N N N W0 N N`, context [4,5,6] — the live store 4 is kept without frame 3, is fetched through the seed's PC as a non-store, so its key vanishes and its row-33 sink carries a non-zero byte (Poison). drop R4: `N W0 W2 N N W2`, context [1,2,4,5,6] — frame 4 (non-store) is fetched through frame 2's PC, i.e. as frame 3's store op; its MADDR tokens are 0, so it writes junk zero keys over bytes 0..1 still owned by frame 2. drop seed rule: **no counterexample** (855,554 traces) |
| real weights, `real_model_runs.py` (CPU, BATTERY) | 5 hand-built adversarial programs (halt_tail; r3; r4; overlap = word store + byte overwrite inside it + loads spanning written/unwritten bytes; call = JSR/ENT/local SI/LI/LEV), compaction after every frame | real rules: all 6 runs pass on the real weights (tail=2 everywhere, overlap also tail=3; 2-8 compactions each, kept sets 2-11 frames); `ALL PREDICTIONS CONFIRMED`; row-enable probe E1 0 bad rows. Mutants on the real model fail exactly where absmachine says: tail=1 wrong token at index 140 (step 4); drop R3 index 286 (step 8, AX byte 0 = 0 instead of 136); drop R4 index 426 (step 12, same symptom: junk zero key) |
| random programs (queue `05b-compaction-programs-random-search`, sampled) | 20,000 programs of 5-16 instr | no counterexample to the real rules (9,227 halt; 98,205 compactions); tail=1, -R2, -R3 caught; -R4 not hit by random programs (needs a store to bytes 0..3) |

Two findings that correct the design doc (`AUTONOMOUS_VM_LONGRUN.md`):
1. **R1 needs only two tail frames, not three.** The Z3/Lean lemmas only use L and L-1
   (J1), the BMC passes with tail=2 (queue `...-full-tail2`), and the real model passes
   all adversarial cases with tail=2. tail=1 is refuted (HALT and K1 reads need L's true
   predecessor). The default `tail=3` is correct but carries one redundant frame.
2. **The separate seed clause (keep frame 1 if it is a store) is not needed for read
   equivalence**, only for the invariant J3 at p = 0. A mis-fetched run head read as
   a store through the seed's PC 0 writes junk keys only at bytes 0..3 with value 0,
   and only when frame 1 was dropped, i.e. stale — so a later live writer of every byte
   frame 1 wrote sits after the junk key. (Z3 shows Inv fails without it; BMC shows reads
   do not.) Similarly R4 is only load-bearing when some store touches bytes 0..3 (junk
   keys of mis-fetched non-store heads have MADDR = 0) — queue `...-bmc-traces-deep`.
Neither finding is a defect; no code change is proposed.

## 7. Rerun

From `c4_release/` in the worktree (all CPU):

```
python3 analysis/proof_05b_compaction/compaction_z3.py                 # G0-G5, ~5 s
bash    analysis/proof_05b_compaction/run_lean.sh                      # Lean core 4.36.0-rc2, ~15 s
python3 analysis/proof_05b_compaction/check_select.py --max-n 12 --procs 4
python3 analysis/proof_05b_compaction/check_traces.py --part full3|full2|deep|mutants --procs 4
python3 analysis/proof_05b_compaction/check_programs.py --mode exhaustive --max-len 4 --procs 4 --output /tmp/x.json
python3 analysis/proof_05b_compaction/head_census.py                   # builds the model, ~5 min, <3 GB
python3 analysis/proof_05b_compaction/real_model_runs.py --probe       # BATTERY, ~1 h CPU
```
Each script ends with one `PROOF_RESULT:` line. Queue job definitions:
`~/c4_runs/proof_queue/done/05b-compaction-*.json`.

## 8. Proposed rows for shared files (not edited here)

Proposed section for `docs/INTERP_PROOF_COVERAGE.md`:

```
### X. `c4_min/autonomous_longrun.py` — 0.5B frame-selection compaction (docs/PROOF_05B_COMPACTION.md)
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| invariant G0-G5 (selection + append preserve Inv; reads equal full history), unbounded length | ➖ | ➖ | ➖ | ✅ 05b-compaction-z3-invariant | ✅ 05b-compaction-lean-invariant-r2, -r3 (+G6) |
| real select_frames ⇒ Closure (Lemma B) | ✅ n<=12 (5.3M contexts); unbounded by code inspection | ➖ | ➖ | ➖ | ❌ |
| trace BMC over all compaction schedules | ✅ depth<=7 full symset (tail 3 and 2); depth<=9 deep symset | ➖ | ➖ | ➖ | ➖ |
| real driver end-to-end vs ISA oracle (absmachine as model) | ✅ all 2,613,659 programs <=5 instr (37 queue shards) | ➖ | ➖ | ➖ | ➖ |
| real-weights read census (82 heads → FIXED/FETCH/MEM/UNIFORM, 0 holes) | ✅ static, under S1/S3/E1; hole H1 (gated-off non-key rows of run heads) | ➖ | ➖ | ❌ H1 margin | ❌ |
| numeric margins on compacted contexts (N1) | 🟡 BATTERY (adversarial real runs, 100K-token run, 88/88) | | | ❌ | ❌ |
```

Proposed "Proofs" cell text for the 0.5B column of `docs/FEATURE_MATRIX.md`:

> Long-run compaction: selection proven semantics-preserving for unbounded run length
> at the protocol level (Z3 + Lean invariant, real `select_frames` exhausted to 12-frame
> contexts, real driver exhausted on all 2.6M programs <= 5 instructions); every attention
> head classified from the weights (0 holes, under S1/S3/E1); real-model margins on
> compacted contexts are battery only (hole H1). docs/PROOF_05B_COMPACTION.md
