# HORIZONS — every position and distance limit of every build, proven and tested

*[draft — AI-written, pending review]*

Branch `proof/horizons-2026-12` (off `minflop-canonical` b2b252bc9), 2026-12-18.
Code: `c4_min/minparam_frames/horizons.py` (derived head table, CPU age/gap/late-start
sweeps), `horizons_gpu.py` (the same cases on the GPU evaluator), `horizons_io.py` (I/O
input-row cases), `proofs/check_int64_horizons.py`, the diagnostics `horizons_lanediff.py` and
`horizons_readers.py`. Results: `analysis/horizons/`. Queue jobs: `hz-*`.

The owner asked to "validate further out". Last night's L5b run found the bounded fp64 frame
network's memory-read horizon (SELFSIM_L5B.md §5.2). It was stated by a proof but no test had
reached it. This document lists every horizon, what is proven about it, and how far it is
tested. It then pushes the tests to the int64 limit.

**Headline results**

1. **The GPU frame evaluator had a silent horizon, now fixed** (`0cbb035d9`; §3):
   * `gpu_frames`/`gpu_frames2` (and the copies in `selfsim_l5b/s4_gpu.py` and
     `analysis/selfhost_levels/frames_selfhost_gpu.py`) located cached rows by one
     `searchsorted` over `(group << 35) + position`.
   * That key is wrong once the positions in one lookup span ≥ 2^35 rows (34.36·10^9).
     It is also wrong once a position comes within ngroups·2^35 of 2^63 (int64 overflow).
   * Measured, before the fix: a code read after a 2^35+5-row gap failed at token 6. A memory
     word read 2^35+1000 rows after its write read 0 (mixed Doom build). A start at 2^63 − 2^35
     failed at token 6.
   * After the fix every one of these passes, and the corpus88 GPU gate is 704/704.
   * **No existing GPU result is affected.** Every recorded GPU run had a span < 2^35; the
     largest is L5b fp32u cnt5 at 27.7·10^9. Under that span the old key is exact (§3.3).
2. **The unbounded builds have no position horizon in the network.** The real ceiling is the
   evaluators' int64 distance, d < 2^63:
   * The CPU evaluator raises `OverflowError` at d = 2^63 + 5, and is exact at d = 2^63 − 65.
   * The positional lane is `row mod 2^22`. Late starts up to 2^100 give residuals bit-identical
     to a start at 0, on every lane except the position lanes.
   * Memory words, code rows and input rows were read correctly at ages up to 2^63 − 2^20.
   * Proven over every int64 distance: `hz-int64-horizons`.
   * Only the literal full-cache network (no eviction) has a memory horizon. It fails for a
     word rewritten and then left untouched for more than cap − 1 rows. Eviction removes this.
   * **Exception: the default non-Doom unbounded I/O builds.** Their input-row index has no
     mod-2^22 wrap. A prompt whose input section straddles a multiple of 2^22 fails: 2/11 on fp64
     and on fp32 (§2.3). The Doom variants (fp64, fp32 and mixed = llmvm-mixed) wrap it and pass.
     **Closed opt-in (2026-12-18, §2.4):** `build(io=…, unbounded=True, in_wrap=True)` adds the
     Doom builds' two `in_wrap` cells. The same case then passes 11/11 on fp64 `41511f07` and fp32
     `4274fec4`. The default builds and their fingerprints are unchanged.
3. **The bounded builds' horizons are pinned exactly, at token level:**

   | build | memory read | absolute position |
   |---|---|---|
   | fp64, mixed | exact at d ≤ 2^34 − 1 (tested, token level); half the value at 2^34; 0 from 2^34 + 1. **Proven** on the bounded builds: latest-wins horizon 2^34 − 24 rows (`mpframes-fp64-heads`, `fmixed-heads`; the bound `COMPOSITION_THEOREM.md` uses) and single-entry weight exactly 1 up to 2^34 − 2 (`hz-int64-horizons`, every int64 d); the unbounded builds have no horizon (U5, `fub-*`) | breaks at row 2^53 + 4 |
   | fp32 | exact at d ≤ 2^25 − 2 (tested, token level); half the value 2^25 − 1 … 2^25 + 2; 0 from 2^25 + 3. **Proven** on the bounded build: latest-wins horizon 2^25 − 7 (`mpframes-fp32-heads`) and single-entry weight exactly 1 up to 2^25 − 2 (`hz-int64-horizons`) | breaks at row 2^24 + 3 (known) |

## 1. The table

Notation:
* **d** — the attention distance of a read, in rows.
* **P** — the positional lane.
* **cap** — the memory heads' distance clip (2^33 fp64/mixed, 2^24 fp32).
* "exact" means bit-exact tokens; for the late-start rows the residual is also compared, lane by lane.

Builds:
* **fp64-b** `67c15c67`, **fp64-u** `a0edd29c`, **fp32-b** `6844352e`, **fp32-u** `514959f5`,
  **mixed-b** `040c1f34`, **mixed-u** `13c24264`.
* I/O neural/tool: fp64 `74cb0371` (b) / `958136bd` / `a4c0c7f0`; fp32 `fe150408` / `b0b4387d` / `ba3d8acd`.
* Doom variants (tool I/O, signed, fetch24, ext_io, unbounded): **fp64** `cc937c27`,
  **fp32** `8b5d4fe1`, **mixed** `1b63ba67` (= llmvm-mixed). Their bounded twins are
  `805d262b` / `aed101de` / `e06f9cc4`.
* MoE: `68fc2cb9` (fp64), `3adb06f6` (fp32). These have the same heads and cells as their base
  build (`fmoe-*-check-r2`), so every head horizon carries over.

| # | mechanism (where position enters) | formula / constants | builds | PROVEN (job; what it quantifies over) | TESTED (first failure, or "none up to") |
|---|---|---|---|---|---|
| 1 | **memory read age** (memory heads, latest-write-wins over emitted MEM rows / input rows) | hit logit T/2 − ρ·d. fp64/mixed: T = 2^40, ρ = 32. fp32: T = 2^30, ρ = 16. Weight exactly 1 while d ≤ 2^34 − 2 (fp64) / 2^25 − 2 (fp32): the exact end, PROVEN over all int64 d (next column), not only derived; the heads proofs state the stricter latest-wins horizon 2^34 − 24 / 2^25 − 7 (exp(−l) == 0), the bound `COMPOSITION_THEOREM.md` uses; the tested token-level horizon is one row later for fp64 (2^34 − 1) and coincides for fp32 (2^25 − 2) | **bounded** fp64, mixed, fp32 (+ bounded I/O and Doom twins) | `mpframes-fp64-heads`, `fmixed-heads`: target ≤ 2^34 − 24 (exp(−l) == 0 criterion); `mpframes-fp32-heads`: ≤ 2^25 − 7. `hz-int64-horizons` (C3): weight == 1 exactly on [0, 2^34 − 2] / [0, 2^25 − 2], == 0 from 2^34 + 24 / 2^25 + 6, over all int64 d | **fp64-b**, **mixed-b**: exact at d ≤ 2^34 − 1; d = 2^34 gives half the value (21 for 42); d ≥ 2^34 + 1 reads 0 (fine scan, step 2, `cpu2_s*.json`; coarse to 2^63 − 2^20 in `memage.json`). **fp32-b**: exact at d ≤ 2^25 − 2; 2^25 − 1 … 2^25 + 2 read half; ≥ 2^25 + 3 read 0. The L5b failure (d = 2^34 + 604,336) is the same mechanism |
| 2 | memory read age | logit T/2 − ρ·min(d, cap) ≥ 2^38 (fp64) / 2^28 (fp32) at every d | **unbounded** fp64, fp32, mixed; I/O unbounded; Doom fp64, fp32, mixed; MoE | `fub-*-unbounded-check`, `fdoom-*-unbounded-check`, `fmixed-unbounded-check-r2` U5: a single entry has weight 1 at ANY d ≥ 0 (and eviction leaves one entry per key). `hz-int64-horizons` (C2): weight == 1 at every int64 d | Word written once, read after D rows: **none up to 2^63 − 2^20** on fp64-u, fp32-u, mixed-u and the three Doom builds, with and without eviction; 18 magnitudes from 2^24 − 100 to 2^63 − 2^20 (`memage.json`). Same on the GPU evaluator after the fix (2^34, 2^35 ± 5·10^4, 2^40). CPU evaluator: OverflowError (raises, not silent) at d ≥ 2^63; exact at d = 2^63 − 65 |
| 3 | memory, **rewritten** word, full cache (no eviction) | after both writes pass the cap they tie: (old + new)/2, which rounds to the old byte here | unbounded, no eviction (the literal dense network) | not exact by construction; FRAMES_UNBOUNDED_EVICTION §3 states it (cap − g) | Newest write at d ≤ cap − 1: exact. ≥ cap: reads the old value. fp64-u: exact at D = 2^33 − 36, wrong from 2^33 − 32 (read at D + 35). Same on mixed-u, fp64/mixed Doom (cap 2^33) and fp32-u, fp32 Doom (cap 2^24). **With eviction: none up to 2^63 − 2^20** on all six |
| 4 | **absolute position, bounded builds** (P = row, float) | P exact while row < 2^53 (fp64, mixed) / 2^24 (fp32); dist detectors on P − PM | fp64-b, mixed-b, fp32-b and bounded twins | The role decode is proven for every **distance** (P − PM) < 2^24 (`mpframes-*-embed-unembed-exh-r2`). **The absolute magnitude of P is not quantified** by any proof | **fp64-b**: corpus88 from 2^53 − 1000 (`hz-fp64b-c88-row2p53m1000`, a negative control): first wrong token at row 2^53 + 4, then the evaluator's "support flag != 1" assertion. Loop: exact from 2^52 − 1000 and from 2^53 − 20,000 (GPU); fails from 2^53 − 1000. A gap of 2^52 is exact; 2^53 − 5 fails. **mixed-b**: identical. The bounded I/O and Doom twins have the same P lane and were not run separately. **fp32-b**: first bad row 16,777,219 = 2^24 + 3 (FRAMES_UNBOUNDED_EVICTION §5) |
| 5 | **absolute position, unbounded builds** (P = row mod 2^22; dist detectors decode (P − PM) mod 2^22) | P ∈ [0, 2^22) always; no float carries the row | all unbounded / Doom / mixed / MoE | U1 (P read only by marker, dist detectors, instart, INIDX), U3 (decode exact for every raw value in (−2^22, 2^22)), E2 (role decode for every dist < 2^22): `fub-*`, `fdoom-*`, `fmixed-*-r2`. Since P is always in [0, 2^22), these cover every row. The remaining ceiling is the evaluator's integer type (§4) | **none up to 2^100** (CPU) / 2^63 − 20,000 (CPU corpus) / 2^63 − 2^20 (int64 batch runner). Loop program (12,986 tokens) from 15 starts: 2^24 − 1000 … 2^100 − 1000, plus 2^64 + 7. Every start crosses a 2^22 wrap. On fp64-u, fp32-u, mixed-u every residual lane except P/PM is **bit-identical to the start-0 run**. On the Doom builds the only other differing lanes are INIDX/IA and their halves (§2.2). corpus88 (130,218 tokens each): `hz-{fp64,fp32,mixed}u-c88-row{2p53m1000,2p62m1000,2p63m20000}`, `hz-{fp64,fp32,mixed}doom-c88-row{2p53m1000,2p62m1000,2p63m2p20}`, `hz-fp64doommoe-c88-row2p62m1000`: see §5 for verdicts. Earlier: rows 2^24 − 3000, 2^31 + 5, 2^40 + 7 (`fub`/`fdoom`/`fmixed`/`fmoe` row gates) |
| 6 | **code read age** (fetch head: the instruction whose index == PC) | ρ = 0: no distance term | all | `*-heads`: content match exact on all byte pairs, any distance | Program loaded G rows before execution (gap before SEED): **none up to 2^63 − 2^20** on every unbounded and Doom build (13 gaps from 2^22 − 3000 to 2^63 − 2^20). On bounded builds only the absolute-position limit (row 4) applies: fp64-b fails at gap 2^53 − 5 because the rows then sit past 2^53. GPU: failed past a 2^35 span before the fix, passes after (§3) |
| 7 | **program-entry gathers** (prog heads build the fetch keys at entry rows) | T/2 − ρ·d. Exact on [0, 15]; protocol needs ≤ 6 (8-token entries) / 7 (fetch24) | all | `*-heads` (dmax 6/7); `hz-int64-horizons` C1 | Always within an entry, so it cannot age. Across a gap their outputs on non-entry rows change (I0, I0SQ, IOP_38). Those lanes feed only the fetch head's keys and values, whose support flag is 0 on non-entry rows, so they are never cached (`horizons_readers.py`) |
| 8 | **register / previous-frame read** (gather heads) | T/2 − ρ·d, exact on [0, 126] (fp64) / [0, 61] (fp32); protocol ≤ 34 | all | `*-heads` (dmax 34), C1 | Every frame re-emits every register, so a register untouched for N steps is read from the previous frame at d ≤ 34 for any N. Tested by the loop (40 iterations) and the earlier 10.7M-token runs. Cannot age in a valid stream |
| 9 | **latest marker** (frame position decode) | T/2 − ρ·d, exact on [0, 15]; protocol ≤ 8 | all | `*-heads`, C1 | Same as row 8: always ≤ 8 |
| 10 | **emit head** (non-step rows read the latest step row) | exact on [0, 126] / [0, 61]; protocol ≤ 34 | all | `*-heads`, C1 | Same as row 8 |
| 11 | **input-row index** INIDX = P − PIN − 1 (instart head: input row → last program-entry row) | instart: T = 2^32, ρ = 128 (fp64/mixed); T = 2^28, ρ = 32 (fp32). Exact on [0, 2^24 − 1] / [0, 2^22 − 1] | I/O builds, Doom builds | `fub-*-heads`, `fdoom-*-heads`: dmax = 2^23 (fp64) / 2^21 (fp32); C1 now gives the exact end 2^24 − 1 / 2^22 − 1. Input keys: every index < 2^21 (`fdoom-*-embed-unembed-exh`) | Bounded by the layout: input rows sit at most (data rows + 2^21 reserved) after the program end. Doom title 24,032 + 1,015,546; E1M1 ~1.9M of 2^21. See row 12 for the wrap |
| 12 | **INIDX across the 2^22 wrap** | Doom builds and the opt-in `in_wrap=True` I/O builds: INIDX = (P − PIN − 1) mod 2^22 (in_wrap cells). Default non-Doom unbounded I/O builds: no wrap | I/O unbounded (non-Doom): fp64 `958136bd`/`a4c0c7f0`, fp32 `b0b4387d`/`ba3d8acd` | U3 proves the Doom INIDX wrap for every raw value. For the default non-Doom I/O builds U3 states the precondition: runs start at a multiple of 2^22. In_wrap builds (fp64 `41511f07`/`b52a92dc`, fp32 `4274fec4`/`687f89d3`, mixed `610c8e98`/`9583209d`): U3 proves the wrap for every raw value (`iw-*-unbounded-check`, §2.4) | **Counterexample** on the default non-Doom unbounded I/O builds: with the wrap 3 rows into the input section, fp64 and fp32 neural asm+stdin pass 2/11 each (§2.3). Doom fp64: the same case passes. **In_wrap builds: 11/11 (fp64, fp32), tool sets 5/5 (fp64, fp32, mixed)** (§2.4) |
| 13 | **input-row read age** (stdin bytes, argv, tool results: memory heads keyed on input rows) | as rows 1–2 | I/O, Doom | as rows 1–2 | Unbounded: **none up to 2^62**. Input rows read after a 2^62-row gap: fp64 neural 11/11 (asm + stdin), fp32 and mixed neural 6/6 (asm + argv); 2^35 + 5: fp64 5/5. Bounded fp64 neural: 5/5 at a 2^34 − 10^4 gap, **1/5 at 2^34 + 5** (§2.3) |
| 14 | **reserved input positions** (Doom mid-run input) | input rows at prompt positions n_data … 2^21 − 2 | Doom builds | `fdoom-*-embed-unembed-exh` (keys for every index < 2^21) | Capacity, not distance: Doom title 1,039,578 rows; E1M1 1,910,455 after 26 frames (FRAMES_E1M1_MOE.md). Deliveries are read at the whole run's length of distance, which rows 2 and 6 cover |
| 15 | **instruction count** (fetch index bytes) | 16-bit (8-token entries) / 24-bit (fetch24) | all | `*-embed-unembed-exh` | Codec capacity: 65,536 / 16,777,216 instructions |
| 16 | **evaluator integer types** | core.Runner: Python-int rows, int64 distances. batch_u / ONNX: int64 positions. GPU: int64 composite keys (§3) | — | — | core.Runner: starts to 2^100 exact; d ≥ 2^63 raises OverflowError. batch_u (`doom_corpus_gate`): exact from 2^63 − 2^20. GPU, fixed: exact from 2^63 − 20,000 and across 2^36 gaps; raises if no int64 key exists. ONNX: int64 position input (not run past 2^40 here) |

## 2. Details

### 2.1 Memory-age method

`horizons.py run --age D --age-after-step k` uses the shipped fast evaluator (core.Runner),
teacher-forced. After the END row of step k it moves every cached memory-head entry D rows
back (r_i → r_i − D). A word written at or before step k is then read at distance D plus the
in-program distance. For `addsi` (write at step 3, read at step 5) that is D + 35, located by
the fine scans: the half-value read sits exactly at D + 35 = 2^34 (fp64) / 2^25 (fp32).

The `rewrite` program writes 42 and then 43 to one word and ages both writes.
`horizons_gpu.py` does the same on the GPU caches, with the start shifted by D so positions
stay ≥ 0.

### 2.2 Late starts: what changes in the residual

* **Base unbounded builds.** Every lane except P and PM is bit-identical to the start-0 run,
  for starts 2^24 − 1000 … 2^100 − 1000.
* **Doom builds.** INIDX, IA, NEGX, PIN and (mixed) the IA halves IAL, IK_lo, IK_hi, HMID also
  differ: on non-input rows INIDX = P − PIN − 1 holds a position-dependent value.
  * `horizons_readers.py` shows these lanes are read only by the `in_addr`, `norm` and `keyword`
    cells.
  * The keyword cells are gated by INROW, so the value reaches a memory key only on input rows,
    where INIDX is proven (U3).
* **Gaps.** The program-entry gather lanes (I0, I0SQ, IOP_38) differ on the rows after the gap.
  They are read only by the fetch head's key and value, whose support flag is 0 there.

Tokens are exact in every case.

### 2.3 I/O builds: input-row age and the INIDX wrap

`horizons_io.py` drives the io_gate cases through the 0.5B I/O host loop
(`io05b_run.run_io`: input section, re-prefill on TOOL_CALL). Every token is compared with the
0.5B I/O reference, and stdout with the reference stdout. Results: `analysis/horizons/io/*.json`.

| case | build | result |
|---|---|---|
| **INIDX wrap 3 rows into the input section** (`--wrap-into 3`: start 2^32 − rows-before-input − 3) | fp64 neural unbounded `958136bd`, asm + stdin | **2/11: COUNTEREXAMPLE.** data_print and flag_read fail at token 24, stdin_read at 149, echo/upper/sum_numbers/read_buffer/count_lines/interactive at 2,841–5,186 with wrong stdout. Only the two programs that read no shifted input row pass |
| same | fp32 neural unbounded `b0b4387d` | **2/11**, same failures |
| wrap 3 rows *before* the input section (`--wrap-into -3`: the whole input section after the wrap) | fp64 neural unbounded | 11/11 |
| wrap 3 rows into the input section | **fp64 Doom** `cc937c27` (in_wrap cells) | 1/1 (flag_read, the program that failed above at token 24) |
| wrap 3 rows into the input section, tool + argv sets (tool_cat_file: 23 re-prefills, 208k tokens) | fp64 Doom `cc937c27` | **5/5** |
| tool results read after a 2^40 gap (re-prefill) | fp64 tool unbounded `a4c0c7f0`, asm + tool | 5/5 |
| tool results read after a 2^62 gap | fp64 Doom (asm + tool) / fp32 Doom (asm) / mixed Doom `1b63ba67` (asm) | 5/5 / 1/1 / 1/1 |
| late start 2^40 − 1000 (wrap inside the run) | mixed Doom, asm + tool + argv | 6/6 |
| late start 2^62 | fp64 neural unbounded, asm + argv | 6/6 |
| input rows read after a 2^35 + 5 gap | fp64 neural unbounded, asm | 5/5 |
| input rows read after a 2^62 gap | fp64 neural unbounded, asm + stdin (echo … interactive: 36k–88k tokens each) | **11/11** |
| same | fp32 neural unbounded, mixed neural unbounded (`08271248`), asm + argv | **6/6**, **6/6** |
| input rows read after 2^34 − 10^4 rows | **bounded** fp64 neural `74cb0371`, asm | 5/5 |
| input rows read after 2^34 + 5 rows | bounded fp64 neural, asm | **1/5**: the bounded memory horizon (row 1) applied to input rows. data_print and flag_read fail at token 21, stdin_read at 41 |

**Consequence.** The non-Doom unbounded I/O builds (fp64 `958136bd`/`a4c0c7f0`, fp32
`b0b4387d`/`ba3d8acd`, mixed `08271248`/`245d45eb`) are not position-free:
* their prompt must not straddle a multiple of 2^22. FRAMES_UNBOUNDED_EVICTION §2 states this as
  a precondition ("an I/O run must start at a row that is a multiple of 2^22"), and the test
  shows the precondition is load-bearing;
* with a start at a multiple of 2^22 and input rows only in the prompt, the precondition holds
  for the whole run.

The Doom variants compute INIDX mod 2^22 (U3-proven for every raw value), and they pass the
same case.

### 2.4 The INIDX wrap for the non-Doom I/O builds (opt-in, 2026-12-18)

Branch `fix/io-wrap-heap-ptr` (commit `e6664ca44`, frozen queue worktree `/home/alexlitz/c4_wt/iowrap-q`).
Results: `analysis/horizons/in_wrap/`. Queue jobs: `iw-*`.

**Mechanism.** The Doom builds' wrap is moved from "fetch24 only" to a build option, in the same code
path (`frame.io_key_flags`). There are no hand-written weights:
* `build(..., in_wrap=None)` is the default: wrap on iff `fetch24`. Every existing build is therefore
  unchanged. All 36 default fingerprints (fp64, fp32 and mixed × base/neural/tool × bounded/unbounded
  × signed, and the Doom builds and their bounded twins) are identical before and after
  (`fps_before.json` == `fps_after.json`). **No existing hash changed.**
* `in_wrap=True` (I/O + unbounded only; asserted) adds the two `in_wrap` relu cells. With
  NEGX = [P − PIN − 1 < 0], it sets INIDX = P − PIN − 1 + 2^22·NEGX.
* New fingerprints: fp64 neural/tool `41511f07`/`b52a92dc`, fp32 `4274fec4`/`687f89d3`,
  mixed `610c8e98`/`9583209d`. The signed variants are `c44e0cda`/`50c7da64`, `2e7aefb3`/`b0f96cd1` and
  `7146c473`/`67e8e441` (built, not gated).
* Flags: `--in-wrap` on `io_gate`, `horizons_io` (which now prints a `PROOF_RESULT` line) and the
  proofs `check_unbounded`, `check_heads`, `check_embed_unembed`, `check_alu` and `check_recip`.

**Gates** (all 41 `iw-*` queue jobs PROVEN/PASS; token-level frame network, fast evaluator, eviction on; every token is compared with the
0.5B I/O reference, and stdout with the reference):

| case | fp64 in_wrap | fp32 in_wrap | mixed in_wrap |
|---|---|---|---|
| wrap 3 rows into the input section, asm + stdin (the §2.3 counterexample, 2/11 before) | **11/11** `iw-fp64-hz-wrapinto3-asm-stdin` | **11/11** `iw-fp32-hz-wrapinto3-asm-stdin` | **11/11** `iw-mixed-hz-wrapinto3-asm-stdin` |
| wrap 3 rows before the input section, asm + stdin | **11/11** | **11/11** | **11/11** |
| wrap 3 rows into the input section, tool set (flag_read, tool_hello, tool_missing, tool_stdin, argv_echo) | **5/5** | **5/5** | **5/5** |
| standing io_gate, start 0: neural asm+argv / print / stdin | 6/6 / 6/6 / 6/6 | 6/6 / 6/6 / 6/6 | not run |
| standing io_gate, tool: small set / tool_cat_file | 5/5 / 1/1 (208,496 tokens) | 5/5 / 1/1 (208,496 tokens) | not run |

**Proofs** (queue, on the real built weights):

| job | fp64 | fp32 | mixed |
|---|---|---|---|
| `iw-*-{neural,tool}-unbounded-check`: U1–U5. U2 is cell-for-cell equal to the bounded build except the dist detectors and `{in_wrap: 2, in_addr: 1}`. U3 proves INIDX == (P − PIN − 1) mod 2^22 for all 8,388,607 raw values | PROVEN ×2 | PROVEN ×2 | PROVEN ×2 |
| `iw-*-{neural,tool}-heads`: 55 heads select exactly one row | PROVEN ×2 | PROVEN ×2 | PROVEN ×2 |
| `iw-*-{neural,tool}-embed-unembed-exh` (dist < 2^22; E5: input keys for every index < 2^21, in both the no-wrap and the wrap placement) | PROVEN ×2 | PROVEN ×2 | PROVEN ×2 |
| `iw-*-{neural,tool}-stepcore-z3` (36 opcodes incl. I/O, negative controls) | PROVEN ×2 | PROVEN ×2 | **PROVEN ×2 in both configurations** (2026-12-18, split as the r4 Doom runs: `mixcells-iw-{neural,tool}-stepcore-{plan,allfp64}-nodivmod` (34 opcodes, negative controls refuted, 1,256–1,322 s) + `-{plan,allfp64}-divmod` (DIV, MOD; unsigned builds, so no sign-case split was needed; 31 s), given `mixcells-iw-{neural,tool}-recip` PROVEN; LLMVM_MIXED §5.6) |
| mixed only: the 153 fp32 cells outside the step-core slice, exact under the dtype plan | — | — | **PROVEN ×2** `mixcells-iw-{neural,tool}-outside` (LLMVM_MIXED §5.6) |

**Owner decision.** The fix is opt-in, so the default I/O builds still need the start-at-a-multiple-of-2^22
rule. Making `in_wrap=True` the default for unbounded I/O builds would change the six default unbounded I/O
fingerprints (`958136bd`, `a4c0c7f0`, `b0b4387d`, `ba3d8acd`, `08271248`, `245d45eb`) to the ones above. It
would also need the long gates re-run under the new hashes. The gates listed here were run; the 1,096 corpus
is not an I/O gate and does not use these builds.

## 3. The GPU evaluator key (found and fixed here)

### 3.1 The defect

`gpu_frames.GpuFrameRunner._lookup` handles every head of `GpuFrameRunner2` that has a cache.
It sorts the head's cached entries by (key-hash group, position) and finds a query's latest
candidate by one `torch.searchsorted` over `comp = (gid << 35) + position`.
`_lookup_multi` and the capped-memory `lookup_capped` (copied into `s4_gpu.py` and
`frames_selfhost_gpu.py`) do the same.

The key is order-isomorphic to (group, position) only if two conditions hold:
* every position used in one lookup lies inside one interval of 2^35 rows (entries, queries
  and window lower bounds);
* `ngroups·2^35 + position < 2^63`.

When either fails, a query lands in another group's range and the lookup misses. A missed read
returns the softmax1 sink, 0, and nothing is raised. The absolute start position does not
matter until it nears 2^63. The span does: a run whose program rows (or an old memory word)
are 2^35 rows behind the query.

### 3.2 Counterexamples (old code, `analysis/horizons/gpu1.json`)

| case | build | old GPU | CPU |
|---|---|---|---|
| program loaded 2^35 + 5 rows before execution (gap) | fp64-u, fp32-u, mixed Doom | token 6 wrong (got 0, want 4) | exact |
| gap 2^35 − 20,000 | same | exact | exact |
| memory word read 2^35 + 1000 / 2^40 rows after its write | mixed Doom | reads 0 | exact |
| start 2^63 − 2^35, 2^63 − 20,000 | fp64-u, fp32-u, mixed Doom | token 6 wrong | exact |

### 3.3 Fix and gate

`gpu_frames.keyspace()` gives the key `(group << shift) + (position − base)`:
* `base` is the minimum position in the lookup, minus the window, rounded down to 2^20;
* `shift` is the bit length of the span.

It raises `RuntimeError` when no int64 key exists, so failure is now loud.

Commit `0cbb035d9`:
* all four lookup paths use it;
* the two copies of `lookup_capped` now call the shared one;
* `e1m1_gpu.py` and `quine_gpu.py` use the runner methods, so they get the fix too.

For a span < 2^35 the new key is the old key shifted by a constant, so the lookups are
identical.

Gates:
* `gpu1_fixed.json`: all 44 cases. Every evaluator counterexample passes. The two
  network-level failures, fp64-b at memory d = 2^34 and at rows past 2^53, still fail, as they
  should.
* `gpu_c88_fixed.json`: corpus88 on fp64-b, fp32-b, fp64-u, fp32-u and mixed Doom, plus fp64-u,
  fp32-u and mixed Doom from row 2^35 + 5. **704/704 exact.**

**Existing GPU results.** Every recorded run started at row 0, so its span is its final row:

| run | final row (span) | under 2^35 = 34,359,738,368? |
|---|---|---|
| L5b fp32u cnt5 | 496,181 + 27,718,828,061 = 27,719,324,242 | yes |
| L5b fp32u addsi / imm2 | 10.76·10^9 / 3.63·10^9 | yes |
| L5b fp64 cnt5 (REFUTED by the network, §5.2 of SELFSIM_L5B) | 17.18·10^9 | yes |
| L5b fp64 addsi / imm2 | 8.89·10^9 / 3.16·10^9 | yes |
| L5b fp64u cnt5 (finished 2026-12-18: PASS, `s4_fp64u_cnt5.json`) | 344,981 + 22,642,301,046 = 22,642,646,027 | yes |
| Doom title on frames (DOOM_REAL_VERIFY) | 3.57·10^9 | yes |

All runs were teacher-forced with every token compared, so under the 2^35 span their lookups
were exact. Their PASS and REFUTED verdicts stand. The E1M1 lane runs and the self-host runs
were not inspected one by one. Their positions are bounded by construction (2^21 reserved rows
plus frames), far below 2^35.

## 4. Proofs and their quantifiers

| statement | job | quantifier | stops short of all positions? |
|---|---|---|---|
| every head selects one row exactly | `mpframes-*-heads`, `fub-*-heads`, `fdoom-*-heads`, `fmixed-heads-r2` | target distance ≤ protocol dmax; mismatch at any d | The memory "horizon" line (2^34 − 24 / 2^25 − 7) is computed WITHOUT the cap. On the unbounded builds the cap (U5) supersedes it, but the job output still prints the uncapped number |
| unbounded U1–U5 | `fub-*-unbounded-check`, `fdoom-*`, `fmixed-unbounded-check-r2` | U3: every raw P − PM in (−2^22, 2^22); U4: every d_j ≥ 0 (exhaustive where rounding occurs, monotone beyond); U5: any d ≥ 0 | No: P ∈ [0, 2^22) by construction, so U1 + U3 cover every row. The integer distance is the evaluator's (int64) |
| role decode, emission | `*-embed-unembed-exh` | every dist < 2^24 (bounded) / 2^22 (unbounded) | **Bounded builds: yes.** The absolute value of P is not quantified. Measured break at 2^53 + 4 (fp64) / 2^24 + 3 (fp32) |
| **single-entry weight over all int64 d** (new) | `hz-int64-horizons` | every d in [0, 2^63), every head of 21 builds | Closes the distance quantifier for every head. The proof: l(d) is monotone, and the exact interval ends are computed on the evaluator arithmetic |
| position invariance of the unbounded builds | (no weight proof; it is a property of the evaluator code) | — | Tested: residuals bit-identical across 15 starts up to 2^100 (§2.2) |

## 5. Gates run here (verdicts)

Queue (`~/c4_runs/proof_queue/done/hz-*.json`; frozen worktree `/home/alexlitz/c4_wt/horizons-q`):

| job | evaluator | verdict |
|---|---|---|
| `hz-int64-horizons` (EXH by monotonicity, 21 builds) | evaluator float arithmetic | **PROVEN** |
| `hz-{fp64,fp32,mixed}u-c88-row{2p53m1000,2p62m1000,2p63m20000}`: corpus88 from rows 2^53 − 1000, 2^62 − 1000, 2^63 − 20,000, eviction on | core.Runner (CPU) | **PASS 9/9** (88/88 each, 130,218 tokens) |
| `hz-{fp64,fp32,mixed}doom-c88-row{2p53m1000,2p62m1000,2p63m2p20}` | EvictBatchRunner (int64) | **PASS 9/9** (88/88 each) |
| `hz-fp64doommoe-c88-row2p62m1000` (MoE routed) | EvictBatchRunner | **PASS** 88/88 |
| `hz-fp64b-c88-row2p53m1000` (negative control, bounded fp64) | core.Runner | **fails as predicted**: first wrong token at row 2^53 + 4 (programs 1046/1047), then the evaluator's support-flag assertion |

Local:
* `memage.json`: 486 memory-age cases.
* `cpu2_s{0,1}.json`: 606 cases (fine scans, gaps, late starts).
* `gpu1.json` / `gpu1_fixed.json`: 44 + 44 GPU cases.
* `gpu_c88_fixed.json`: 704 GPU corpus runs.
* `io/*.json`: the I/O cases (§2.3).

## 6. The 0.5B (from REBUILD_05B_V5_UNBOUNDED.md; no new runs)

| horizon | mechanism | proven | tested |
|---|---|---|---|
| absolute position < 2^24 | HF computes `position_ids.float()`; fp32 positions collide from 2^24 (fl32(2^24 + 1) = 2^24), so stock RoPE cannot separate consecutive positions | trivially true (stated) | — |
| v5h/v5i selector bank (2, ½, 1, 2) | RoPE selector over every query position | `05b-v5hio-selbank-{00..15}of16` PROVEN 16/16: margin ≥ 0.0968 G² for every N < 2^24, d ≤ 68, δ′ ≤ 104 (v5c bank proven only < 12,582,912) | jump gates 182/182 at 16.7M |
| anchor readouts (fetch, memory) | RoPE anchor phasor readout | `05b-v5hio-readout-*` PROVEN 8/8: residual ≤ 2.74e-4 for N ∈ [33, 2^24) | — |
| memory CAM, no recency | hit / zero sink | `05b-v5c-memcam` / `05b-v5hio-memcam`: margin ≥ 13,168 nats at every N < 2^24, every key age, every cache ≤ 2^40 rows satisfying the eviction invariant | — |
| past 2^24 | host rebasing (re-rotates cached keys; needs an owner ruling) | — | jumps to 1.6·10^7, 10^8, 10^9, 4·10^9: 7/7 each; corpus sample 91/91 at 1.6·10^7 and 10^9; 1.02M-token run with 6 rebases. Run length is then bounded by slow-pair angle error at \|p\| ≈ 10^9 (estimate, not measured) |
| delivery-relative input | per delivery ≤ N_MAX − DLEN rows; total unbounded | weights unchanged (v5i proofs) | §12.5 gates |

## 7. What remains

* **Non-Doom unbounded I/O builds.** The Doom builds' `in_wrap` cells are now available as the opt-in
  `in_wrap=True` (§2.4). It passes the wrap case 11/11 on fp64 and fp32, and its proofs are listed there.
  Still open: whether to make it the default, which changes the six default unbounded I/O fingerprints.
  Until then the default builds keep the start-at-a-multiple-of-2^22 rule.
* **The literal full-cache network** (no eviction) keeps the rewritten-word horizon (row 3).
  It is a property of a T5-style distance cap with no recency beyond the cap. Eviction is the
  intended decode path.
* **Bounded builds.** Their horizons are real and now exact (rows 1, 4). No fix is proposed;
  the unbounded builds supersede them.
* **ONNX export.** It takes int64 positions. It was not re-run past the previously gated starts
  here (the old rows reached 2^40). The arithmetic is the same min/cast as core.Runner.
* **CUDA-extension path of gpu_frames2** (`splin.cu`, FFN only). Not re-run after the key fix.
  The extension does not touch the lookup keys.
* **Ageing tests move cache entries.** They model "this word was written D rows ago" without
  running D rows. Absolute rows are separately covered by late starts, and the two compose in
  the GPU cases (start = D + 1000).
