# PROOF_CA_verify — soundness of the speculation / verification machinery (fp64, fp32, Doom, E1M1)

*[draft — AI-written, pending review]*

Branch `proof/complete-all-verify` (agent worktree, base `proof/complete-all` e825890a).
Artifacts: `c4_release/analysis/proof_ca_verify/{pipeline,devicelog,shim,e1m1}/`.
Queue verdicts: `~/c4_runs/proof_queue/done/ca-verify-*.json`. A row is **PROVEN** only
when its queue verdict says PROVEN. BATTERY = a sampled or fixed draft set. REFUTED rows
are real defects; each gives its counterexample.

Earlier results are cited, not redone: `fastpath-control-z3` (Theorem S, Z3),
`fastpath-lane-refines` (R1/R2/R5), `fastpath-recip-shard-*` (S4),
`fastpath-adversarial` (the C1-only rule is unsound), `opt-minparam-lockstep-io-cex` (O2,
I/O lanes in the shipped `step()`), `bytemem-fp32` (fp32 byte cell above 2^24) and
`bytemem-shim-wrap` / `bytemem-z3-shim-wrap` (shim wrap bugs D1/D2). All of those are
known variant defects.

## 1. Pipelined sound verify (llmvm-fp64 / llmvm-fp32): control and data

| # | claim | domain / assumptions | status |
|---|---|---|---|
| V1 | **Defect: the draft chose the chunk index.** `pipelined_tier2.Packer.pack` (at e825890a) took `c = raw["c"]` from the draft's message. `c == 0` selects C0 (compare against boot) and `c > 0` selects C0′ (compare against the previous tail). A draft that re-sends chunk 0 at position 1 with label `c=0` passes C0 instead of C0′, so a replay is counted as new steps. | Real code loaded verbatim from git `e825890a`. Loop program, K=16, B=4, fp64 CPU. Serial truth is the stock `step()` at B=1. | **REFUTED** (`ca-verify-pipe-label-cex`). Serial-chunks mode reports **1,035 accepted steps and `halted_verified` for a program whose serial run has 987 steps**, and the accepted stream first differs from the serial stream at row 48. The python-pipelined mode also accepts a non-serial stream (1,008 steps, first differing row 48). The native mode rejects, because its main process uses its own counter for C0′ and the packer only reaches C0 for label 0. |
| V1-fix | `Packer` now counts chunks itself (`first_c`, `stride`; the native packer w sees w, w+W, …) and ignores the label. The same replay is rejected (`C0_boot` at chunk 1, 48 accepted) in all three modes. | — | fixed in `analysis/speculation_all/pipelined_tier2.py` (cd336041). Regression gate: `ca-verify-pipe-adv-regress-fp64` / `-fp32` (TEST, see §5) |
| V2 | **Theorem `pipeline_sound`** (Lean). Fix any state type, any lane step F, and any serial step G with `G s = F s` whenever the op at `reg s` is lane-executable. Fix any draft (checkpoints `cp c i`, rows `d c t`). Suppose chunk 0 passes C0 (registers and memory = boot). Suppose every chunk c < C passes C1/C2/C3/C4 on its SB full segments plus the 1-step tail (prefix SB·K+1) and C0′ against chunk c−1's tail, where c is the verifier's own index. Suppose chunk C passes them up to prefix p_C. Then every accepted row (chunks c<C: rows t<SB·K; chunk C: rows t<a≤p_C) equals `reg(G^(c·SB·K+t+1) boot)`. **`pipeline_state`**: the lane's full pre-state (registers, memory and any external state carried in σ) at every accepted step *is* the serial state, so its memory write and its I/O request (any function of the pre-state) are the serial ones. No accepted lane step is an I/O step (C4). **`relabel_replay_unsound`** formalises V1: if a later chunk may be checked against boot, a 2-state machine yields a replay that passes every check with a non-serial row. | Unbounded: every K≥1, SB, C, state space, F, G and draft. C2/C3 follow the guard semantics of verify_pack, where a failure at seam i makes the prefix (i+1)·K. | **PROVEN** (`ca-verify-pipe-lean`, core Lean v4.36.0-rc2, no sorry, standard axioms) |
| V3 | The real code path (`Packer` with the fix, `Verifier.verify` accounting, `SegmentPack.add_program`/`finalize`, `verify_pack` with real fp64 lanes) was run on every draft that combines any subset of 14 lies: AX+1 in each of chunk 0's 5 rows; AX+1 in chunk-0 checkpoints 1 and 2; +1 on a stack cell in chunk-0 checkpoint memories 1 and 2; AX+1 or cell+1 in chunk 1's start checkpoint; AX+1 in chunk-1 rows 0 and 1; chunk-1 label 1→0. For every draft, every accepted row equals the stock serial row and the honest draft is accepted in full. Combined lies include the consistent pairs: a checkpoint lie together with the row C2 compares it with, and a tail lie together with the next chunk's start that C0′ compares it with. | Exactly the 2^14 = 16,384 drafts of that family. Loop program, K=2, B=3, two chunks. | **PROVEN on that finite family** (`ca-verify-pipe-exh`, EXH, 143 s). This ties V2's hypotheses to the code: the code's prefix and accounting never accept beyond what the checks allow. It is not a proof for all drafts. |
| V4 | **C3 code = memory equality.** Part A: the real `_lookup` code object on symbolic torch returns a hit iff some ok row matches the query, and then the value of the LAST matching row. Part B: the core of `tier2_core.seam_memory_equal` (the loop body after the column slicing, AST-extracted, fail-closed on any other statement), with `_lookup` replaced by exactly the Part-A spec, symbolic K, M, N, B. If the core accepts lane b, then for every address q ≥ 0 the lane memory equals the next checkpoint's memory: `F_b(q) = G_b(q)`, where F is the latest active log row, else the latest base row, else 0 (= DeviceLog.read, L1 below), and G is the latest next row, else 0. | All K, M, N, B ≥ 1, all table contents. Six cases: {log hit, base-only hit, no hit} × {next hit, none}. Premises are satisfiable at a small size. A core without `e3` is refuted (negative control). Every Z3 hint is a valid instance of an asserted universal. Not machine-checked: the padding trim before the core. Rows are packed at the front by `finalize`/`verify_pack.up`, and real keys are ≥ 0, so trimming to the selected lanes' maximum real row count drops only padding. | **PROVEN** (`ca-verify-lane-c3-z3`; in-session 10 s) |

V2 + V3 + V4 + §2 + the cited S3/S4 give the composed statement for the fixed pipeline,
for any draft: every accepted step of `run_stream` (serial, python-pipelined or native
mode) equals the stock serial fp64 step, and its registers, memory write and I/O request
(none) are the serial ones. The composition still rests on one item that is not
machine-checked: the padding trim (V4). The tier2 adapter's `Fp64Adapter.step_body`
being `CleverVM.step` is S3/R2/R5 plus code reading (PROOF_FASTPATH_SOUNDNESS §1.4). For
fp32 the lane datapath equality (`Fp32Adapter` vs `Fp32LimbFullISAVM.step`) is still only
BATTERY (84,908 corpus steps), so the composition holds for fp32 only modulo that.

| V5 | **Defect: the I/O hybrid returned unverified output.** `io_hybrid.run_io` runs every draft stretch's I/O step with the package executor while packing, before verification, on the draft's pre-state and memory. It then returned the executor's whole stdout. Draft: honest, except that the memory at the 3rd printf has the loop variable 2 changed to 3. | Shipped code from git `e825890a`, printf loop, fp64 CPU. | **REFUTED** (`ca-verify-io-stdout-cex`, queued; in-session the result is `REFUTED`). The run stops at `C3_end_memory_at_io` with 2 I/O steps accepted, but the returned stdout is `0\n1\n3\n` (honest: `0\n1\n2\n`). The existing IO1/IO2 adversarial rows already show it: 0 and 1 accepted I/O steps, but 3 lines of stdout. Scope: the self-host gate is not affected, because it requires `halted_verified`, where every I/O step is accepted. **Fixed**: `run_io` records the stdout length after each I/O step and returns only the output of accepted I/O steps (`0\n1\n` here; the honest run is unchanged). |

**I/O hybrid (`io_hybrid.py`).** It uses its own stretch counter j, so V1 does not apply
there. Its induction is V2's with an executor step between blocks: C3-END ties the memory
at the I/O op, and C0″ ties the next block to the executor's output. The executor is the
package's own `CompilerABINeuralIO.dispatch`, but its commit (AX←result, SP←popped,
PC+1) is retyped in `io_hybrid.py`. That commit is an assumption, BATTERY-checked by
IO0–IO2. The Lean model does not include the executor block (open, see §6).

## 2. Lane batching: per-lane memory (O2′, `fastpath-lane-refines` R1/R4 upgraded)

| # | claim | domain | status |
|---|---|---|---|
| L1 | The real method code objects of `tier2_core.DeviceLog` (fp64) and `tier2_fp32.HalfDeviceLog` (fp32) were re-bound to a symbolic torch subset (`devicelog/symtorch.py`, fail-closed). **R**: reset leaves every row inactive and installs the base. **W**: write with `wcount=j` sets exactly row j of every lane (dropped for j ≥ K) and changes nothing else. **I**: the invariant "rows < j hold this lane's history, rows ≥ j are inactive" is preserved. **L1–L3**: `read(q)` at lane b returns the latest ACTIVE row i<j of lane b with `addr==q[b]` (fp32: the same key function `_key(hi,lo)` applied to stored rows and queries), else the last base row of lane b, else 0. Every term uses lane b's column only. Hence, by induction on the number of writes, each lane reads exactly its own memory for every segment length. | All K, B, M ≥ 1 (with the case split M=1 / M≥2 that `max(1,M)` branches on), all lanes, all contents. 22 Z3 obligations unsat. Premises are checked satisfiable (non-vacuity). A mutant that drops the flip and reads the earliest match is refuted. Assumption: torch `argmax` returns the FIRST maximal index (documented torch behaviour). | **PROVEN** (`ca-verify-lane-devicelog-z3`, 32 s) — replaces R1's small-scope EXH |
| L2 | R4, the `id(q)`-keyed read memo, never returns a stale value. In the real `step_body` of both adapters, at every read, each earlier query that has been freed provably co-existed with the current query object (so their ids differ), or the current query is the same object and was not mutated. Every memo hit equals a fresh read. A synthetic negative control (two freed temporaries) is flagged. | fp64: all inputs, because the read trace does not depend on values (R5 AST scan, re-run). Per step there are 6 reads; the freed `BP+4.0` temporary is followed by reads of the live `SP`/`AX` objects. fp32: 4 distinct live queries per step with 0 hits, on the 3 traced programs; fp32 path value-independence was NOT AST-scanned. | **PROVEN** for fp64 / traced-only for fp32 (`ca-verify-lane-memo`, TEST verdict PASS, 109 s) |
| L3 | No cross-lane leakage anywhere in the lane step. Every aten op of `Fp64Adapter.step_body` / `Fp32Adapter.step_body` was traced (TorchDispatchMode, B=7, distinct from every other size; 5 steps × 3 programs per machine) under fail-closed lane-axis rules, adapted from the O3 method of PROOF_OPTIMIZATIONS: elementwise ops need aligned lane axes; reductions, flip, select, squeeze, slice and gather are never along the lane axis; lane-free tables may be indexed by lane indices; in-place writes never put lane data into a lane-free tensor. Registers, halted flags, log rows and the output buffer stay on their lane axes. No untracked tensor appears. A negative control (a value-neutral cross-lane flip in `DeviceLog.read`) is detected. | fp64: all inputs, because the op sequence does not depend on values (R5). fp32: the traced op sequence only. The op count is the same in all three programs (54,335 for 5 steps), but fp32 value-independence was not AST-scanned. | queued `ca-verify-lane-ops` (TEST); in-session PASS |

## 3. Doom verifier: the byte-shim word-cell assumption

**Precise statement.** INV(c): the shim's word view at c (`cells.get(c, 0)`) equals the
little-endian word of the flat bytes c..c+3, and the sorted key index equals the cell set.
The lanes of `doom_verify` / `e1m1_verify` read `LayeredByteMem.word` (the LE composition),
so lane reads equal serial reads exactly when INV holds at every address the serial step reads.

| # | claim | domain / assumptions | status |
|---|---|---|---|
| D1 | Z3 symbolic execution of the real `bytecam.ByteCells` methods, with symbolic-length loops summarised. Base: the empty CAM satisfies INV. Step: `write_word` (SI/PSH/JSR/ENT, `io_write_word`), `write_byte` (SC) and `write_bytes` of any length n ≤ 2^32−6 (READ, data image) each preserve INV at every c. Read: under INV(q), `read(q)` returns the LE word. Hence INV holds for unbounded store sequences. | Vendored pre-fix `bytecam.py` (sha `006c7dbb`, the one doom_verify's serial side imports): the no-wrap domain (store bytes < 2^32, c ≤ 2^32−4), which contains the C6 domain [0, 2^32−8]. Fixed `c4_min/doom_minparam/bytecam.py` (sha `7d16a33f`, the one e1m1_verify imports): the full 32-bit domain. Controls: the vendored code on the full domain is SAT (word store at 0 leaves cell 2^32−2 stale, the known D1 wrap, cited); refresh and bulk-load mutants are SAT. Argued, not machine-checked: `SortedWholeCAMMemory.read` reduces to `get` because `_dirty` is never set in shim mode. | **PROVEN** (`ca-verify-shim-symexec`, 888 s) |
| D2 | `bulk_load_pages` on a FRESH CAM establishes INV (AST-extracted; induction over each page's nonzero bytes). | as D1 | **PROVEN** (`ca-verify-shim-bulkload`) |
| D3 | C6 covers every access. A taint-tracking run of the real fp64 `_step_candidates` shows each memory read reaches only the candidates of ops whose C6 check covers that address: mem[SP] → ops 11, 12, 14–29; mem[AX] → LI/LC; mem[BP], mem[BP+4] → LEV. Ops 34–37 depend on no read. No tainted value reaches the host. Every I/O load/store goes through the lane shim's domain check. | Assumes candidates of unselected ops are finite (0·x exact in `commit_onehot`; per-op proofs). | **PROVEN** (`ca-verify-shim-c6cover`) |
| D4 | The shim the serial runs import is the one proven (hash provenance). | — | PASS (`ca-verify-shim-provenance`, TEST) |
| D5 | **Defect (latent): resume path.** `run_machine_bc --resume` first stores the data image (`build()`), then runs `bulk_load_pages` on that non-fresh CAM. A data-image cell whose window is all-zero in the checkpoint stays stale. Minimal case: read 7 vs byte truth 0, in both bytecam versions. The page digest does not detect it. | Real Doom data + `start.ckpt` (41.5M): 0 stale cells. The continuous run had 0 restarts, but its launcher always passes `--resume`. | **REFUTED** (`ca-verify-shim-resume-cex`). No completed run is affected. Fix proposal: clear the CAM (or start fresh) before `bulk_load_pages` on resume |

Not covered here: the vendored `run_machine.py` hard-codes the package path of the deleted
`speculation-all` worktree. That package is byte-identical to this worktree's
`hf_release`, but the script does not run as-is.

## 4. E1M1 verifier: interactive host rules as checked seam state

| # | claim | domain / assumptions | status |
|---|---|---|---|
| E1 | **Host rules = serial host.** Checked by AST on the real source. `LiteHost.read_stdin` equals `common.Host.read_stdin` up to the `on_read` logging callback. The two `dispatch` methods differ only in the argument to `after_output`. Executor stdout is write-only (PRTF/PUTCHAR), and every write is followed by `after_output`, so the serial host's stdout drain is not visible to the program. Every `LiteHost` transition and every READ result depends only on `state()`. `loop_script` is the default `True` at every call site. Checked by exhaustion: every event sequence of length ≤ 6 (reads, 1–2-byte outputs, lane restarts at a seam). The frame constants are rewritten to 4 small (length, prefix) pairs. After every event the serial host's mapped state equals `LiteHost.state()`, and every READ result is equal. | Event sequences of length ≤ 6, frame constants reduced (shards T1P1–T4P2) | **PROVEN on that domain** (`ca-verify-e1m1-hostequiv-T1P1/-T2P1/-T3P2/-T4P2`, 61–100 min each; negative control `-neg` PROVEN) |
| E2 | **Lean `seam_sound`.** For any lane and serial steps with G(abs s) = abs(F s): boot (C0), the per-step register check (C1) and seam equality of (memory, external state) imply that every accepted step equals the serial interactive run. **`seam_needed`**: dropping the seam check is unsound. | Unbounded | **PROVEN** (`ca-verify-e1m1-lean-seam`, core Lean, no sorry) |
| E3 | **Defect (any draft): short rounds.** In `doom_verify.LaneVerifier.verify_round`, which `e1m1_verify` inherits, the last lane of a round whose length is not a multiple of K keeps stepping up to K. Its extra stores go into `own` and are compared against the draft delta, so a draft can copy them into the delta. The next round then starts from memory that holds stores the serial machine has not made yet. | Real code. Round lengths 11 then 2, K=8. | **REFUTED** (`ca-verify-e1m1-shortround-cex`): both rounds are accepted, and at step 12 AX is 7 where the serial machine has 0. The recorded honest runs (Doom boot→HALT, E1M1 12 frames) used only full non-final rounds, so they are not affected. Fix proposal: mask lane writes for t ≥ that lane's length, or require every non-final round to be full. This also applies to `doom_verify` (§3). |
| E4 | **Defect: incomplete fd seam state.** The seam keeps only (fd, basename, offset), so a file opened as `sub/x` is re-opened as `WAD_DIR/x`. | Real code | **REFUTED** (`ca-verify-e1m1-fdext-cex`). E1M1 opened only `./doom1.wad` in an 11.85M-step probe (a sample, not a proof), which is safe. Fix: keep the resolved path. |
| E5 | **Defect: a frame-shaped line that is not valid hex.** The serial host raises (the run aborts), while `LiteHost` counts it as a frame. | Real code | **REFUTED** (`ca-verify-e1m1-fromhex-cex`). All 12 recorded frames decoded, so the recorded run is not affected. |

Assumptions not proven here: lane memory reads equal the shim's (this is §3 D1–D3, on C6's
domain); the lane's I/O commit equals the I/O branch of `FullISACleverVM.step` (code
reading). Separately, `run_loop.py` runs the unsigned `translate_doom` stream, not the
signed stream that `e1m1_verify` checks.

## 5. Queue jobs

| job id | method | verdict | wall |
|---|---|---|---|
| ca-verify-pipe-label-cex | concrete cex (expected REFUTED) | REFUTED | 15 s |
| ca-verify-pipe-lean | LEAN (local) | PROVEN | 15 s |
| ca-verify-pipe-exh | EXH (2^14 drafts) | PROVEN | 143 s |
| ca-verify-lane-devicelog-z3 | Z3 (symbolic code) | PROVEN | 32 s |
| ca-verify-lane-memo | TEST | PASS | 109 s |
| ca-verify-lane-c3-z3 | Z3 (symbolic code) | PROVEN | 37 s |
| ca-verify-lane-ops | TEST (op trace) | PASS | 32 s |
| ca-verify-io-stdout-cex | concrete cex (expected REFUTED) | REFUTED | 16 s |
| ca-verify-pipe-adv-regress-fp64 / -fp64-r2 / -fp32 | TEST (after the fixes) | PASS / PASS / PASS | 255 / 182 / 1451 s |
| ca-verify-shim-symexec | Z3 | PROVEN | 888 s |
| ca-verify-shim-bulkload / -c6cover | Z3 / taint | PROVEN / PROVEN | — |
| ca-verify-shim-provenance | TEST | PASS | 6 s |
| ca-verify-shim-resume-cex | concrete cex | REFUTED | 48 s |
| ca-verify-e1m1-hostequiv-T1P1 / T2P1 / T3P2 / T4P2 / -neg | EXH + AST | PROVEN ×5 | 61–100 min |
| ca-verify-e1m1-lean-seam | LEAN | PROVEN | 21 s |
| ca-verify-e1m1-shortround-cex / -fdext-cex / -fromhex-cex | concrete cex | REFUTED ×3 | 6–88 s |

## 6. Open

- V3 covers a finite draft family. For all drafts, the code-to-model step rests on V2 + V4 + L1 + code reading of `verify_pack`'s prefix reduction. That reduction is not symbolically executed: it is numpy with data-dependent loops.
- V4: the padding trim in `seam_memory_equal` is argued, not machine-checked.
- fp32: lane datapath = `Fp32LimbFullISAVM.step` is BATTERY only. Value-independence of the fp32 op sequence was not AST-scanned (L2, L3 hold on traced paths only).
- The I/O hybrid's executor commit is retyped, and the Lean model has no executor block.
- E1 is exhaustive only up to length-6 event sequences, with reduced frame constants. Not proven for unbounded sequences.
- E3 (short rounds), E4, E5 and D5 (resume) are defects with fixes proposed but not applied (doom/e1m1 code was left unchanged).

## 7. Proposed rows (for the coordinator; shared files not edited)

FEATURE_MATRIX, fp64/fp32 "Speculation" cell, append: `soundness: pipelined verifier
Lean-proven for any F and any draft (PipelineSound.lean); C3 and per-lane DeviceLog Z3-proven
on the real code (symbolic sizes); two harness defects found and fixed (draft-chosen chunk
index → replay accepted; I/O hybrid returned unaccepted stdout) — docs/PROOF_CA_verify.md`.
Doom/E1M1 cell: `shim word-cell invariant Z3-proven for unbounded store sequences on C6's
domain; E1M1 host-seam Lean + EXH(≤6 events); open defects: short-round lane stores
(REFUTED, honest runs unaffected), resume-path stale cells, fd basename, non-hex frame line`.
