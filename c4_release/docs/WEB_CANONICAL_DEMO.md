# Web demo: Doom with every step verified by the llmvm-fp64 machine, in the browser

*[draft — AI-written, pending review]*

Branch `feat/web-canonical-demo` (worktree `/home/alexlitz/c4_runs/wt_web_canonical`, off
`minflop-canonical` `33b9847f`). Code: `c4_release/analysis/web_canonical/`. Results:
`c4_release/analysis/web_canonical/results/`. No stored weight of any package was changed.
`feat/minparam-35byte-frames` had no commits beyond `minflop-canonical` when this was built, so the page ports
the **package's** fp64 step (with the package's own exact integer shortcuts), not a 35-byte-frame cell version.

Every number below was measured on this workstation (64 logical CPUs, shared; load average 70–160
during every run, recorded in each result JSON) unless marked *derived*.

## What the page runs (the caption, in full)

The caption on `canonical.html` says exactly this:

* An **untrusted** plain JavaScript interpreter (the draft) runs the Doom program translated to the
  llmvm-fp64 instruction set.
* Verifier threads recompute **every** step with the **llmvm-fp64** step function
  (`hf_release/c4-vm-minflop`), ported line for line to JavaScript doubles: fetch, one-hot decode,
  the per-op cells (§653 log-sink DIV/MOD, §593 16-bit half-product MUL, bit-explosion OR/AND/XOR,
  place-value shifts, signed compare) and the one-hot commit, including the package's integer
  shortcuts inside those cells (`.round().to(int64)`, round-half-even).
* A step counts only if it passes the sound rule C0–C6 (below). A frame is drawn only after every
  step that produced it was accepted.
* **Not the model:** memory is byte-addressed driver-side memory with the semantics of the Python
  verifiers' byte-coherent shim, not the package's CAM cell. File reads of `doom1.wad`, printf,
  putchar and keyboard input are executed per segment by driver code ported from the Python
  verifier. The translation to the machine's 4-byte-slot ABI is driver-side. That includes the
  signed-divide helper routines (the machine's DIV/MOD are unsigned).
* By default only the op the one-hot selects is evaluated. That equals the package's all-candidate
  commit (argument and gate below). `?cells=all` evaluates every candidate.
* It is not a transformer forward pass and not llmvm-qwen2.5-0.5b.

## Design

| piece | file | trusted? | port of |
|---|---|---|---|
| fp64 step | `web/fp64_step.js` | yes | `vm_runtime.CleverVM.step` + `vm_fullisa.FullISACleverVM._step_candidates` + `fp64_whole.Fp64WholeFullISAVM` (divmod_logsink, mul_direct_halves, bitwise) |
| segment verifier, checks C0–C6 | `web/verifier.js` | yes | `analysis/speculation_all/doom/doom_verify.py` `LaneVerifier` / `LayeredByteMem` |
| I/O boundary + host input/frame rules | `web/doom_io.js` | yes (driver) | `vendor/run_machine.py` DoomIO + `_format`, `run_machine_bc.py` DoomIOBC, `doom_indefinite/common.py`, `e1m1_verify.py` LiteHost |
| ABI translation (+ signed divide bridge) | `web/program.js` | yes (driver) | `vendor/translate.py`, `doom_indefinite/translate_signed.py` |
| orchestration, input log, frame scan | `web/pipeline.js` | yes | `e1m1_verify.main` / `doom_verify.main` |
| draft | `web/draft.js` | **no** | plays the role of `bytecam.FlatM3` / `e1m1_verify.make_draft` |
| workers / page | `web/worker.js`, `web/canonical.html` | — | — |

**The rule** (per segment of K = 8,192 draft steps, rounds of 32 segments assigned round-robin to the
verifier threads; every thread applies every round's byte delta so its memory stays at the round
boundary):

* **C0.** Round 0 must start from the boot state the verifier builds itself from the image:
  registers (0, 0, stack_top, stack_top), data segment at `data_base`, and the boot seam state.
* **C1.** The lane's (PC, AX, SP, BP) equals the proposal after every step.
* **C2.** By construction. Segment i+1 is seeded with the proposal after segment i, which C1
  checks. Across rounds the orchestrator, not the draft, chains round r to round r−1's last proposal.
* **C3 memory.** The lane's end memory must equal base_i overwritten by the draft's byte delta D_i.
  This is checked on every byte in keys(lane stores) ∪ keys(D_i): exact full-memory seam equality.
* **C3 I/O.** The lane's printed bytes equal the proposal. Its external state (open files and
  offsets, next fd, pending input, owed input batches, frame count, current line length and prefix)
  equals the next segment's proposed seed.
* **C4.** The op at every pre-state PC is in range and is one the lane executes.
* **C5.** A halt must be the lane's own fetched HALT at the last step.
* **C6.** Registers are integral and in [0, 2³²), with SP and BP ≤ 2³²−8. Every address the selected
  op reads, and every address a store or the I/O boundary touches, lies in [0, 2³²−8].

Acceptance is the verified prefix. The first failed check stops everything, and nothing after it is
drawn. Keyboard batches are committed by the page (`pipeline.js`) and sent to both the draft and the
verifiers, so the draft cannot choose them.

**Representation difference from `LiteHost`.** The host's owed input is kept as frame indices
rather than bytes. The bytes come from the trusted input log at the next fd-0 read. The bytes
appended to `pending` are the same.

**Selected-op evaluation equals the package's commit.** The package computes all 40 candidates and
commits Σₖ onehot[k]·candₖ. The one-hot is exactly {0, 1}. Every candidate is a finite double: the
shift exponent is clamped to 32, and the log-sink reciprocal is finite for every 32-bit divisor
including 0. So 0·cand = 0, and the sum is the selected candidate. `stepAll` (literal) and `stepSel`
are gated bit-identical below.

**The one memoisation.** In the per-bit product, `silu(S·bit)` only takes bit ∈ {0, 1}. Both values
are evaluated once with the same expression. This is memoisation, not an approximation.

**DIV/MOD and `Math.exp/log`.** JavaScript's `exp`/`log` may differ from torch's in the last ulp of
the reciprocal. The relative error of the sink is ≲10⁻¹⁴, so a·recip is within 10⁻⁴ of a/b for
a < 2³². The rounded guess is therefore ⌊a/b⌋ or ⌊a/b⌋+1, and the package's single ±1 correction
(done in integers) makes it exact either way. So the cell's output is the exact quotient and
remainder in both. This is an argument, not a proof; it is backed by the 2.0M-case battery below.

## Gates (all PASS)

| gate | what | result | file |
|---|---|---|---|
| translation | JS translation == Python `translate_doom` / `translate_doom_signed` | title 863,695 and E1M1 894,559 translated instructions, sha256 equal | `results/gate_translation.json` |
| port battery | JS `stepAll` and `stepSel` vs the **package's** `CleverVM.step` on an `Fp64WholeFullISAVM`, 200,000 random single-step cases (all 40 ops, ~5,000 each, edge-heavy registers, imm and memory words) | **0 mismatches in either mode**: PC, AX, SP, BP, halt, write address / value / active / byte-width all `===` | `results/gate_port_battery.json` (`gates/port_battery.py` + `gate_port_battery.mjs`) |
| DIV/MOD cell | JS log-sink cell vs exact division: all 16×16 edge pairs, every divisor 1..4,096 at extreme dividends, all powers of two, 2M random | 2,016,640 cases, 0 mismatches | same |
| trajectory | JS draft vs the Python draft whose every step the Python package lanes accepted (title boot→HALT, E1M1 12 frames): sha256 of u32 (PC, AX, SP, BP) after every step, plus stdout | equal over the first 20,000,000 steps of both programs | `results/trace_{python,js}_draft_{title,e1m1}_20000000.json` |
| node, title | boot → HALT, 6 verifier threads | **97,552,051 steps all accepted, HALT verified**, 129,457 lane I/O steps, stdout 135,377 B sha256 `f2a03561…` == Python run, title line sha256 `2e883404…`; 10.9 s | `results/node_title_w6.json` |
| node, E1M1 | from boot, scripted input, 12 frames | **12/12 frames == committed c4vm32 hashes**, 434,634,752 steps accepted (the run stops after frame 11 is verified), 55 s | `results/node_e1m1_12f_w6.json` |
| node, literal cells | E1M1 first 30M steps with `stepAll` (every candidate + one-hot commit) | all accepted, 447K steps/s (6 threads) | `results/node_e1m1_cellsall_30M_w6.json` |
| node, negative controls | boot, reg, mem, memnew, out, inbyte (×2 programs) | 7/7 rejected by the predicted check at a serial prefix | `results/tamper_node.json` |
| Chromium (headless, 158), local | same page as deployed | E1M1 12/12 frames == committed; title PASS (HALT, `f2a03561`, `2e883404`); 6/6 tampers rejected in-browser with the banner shown | `results/headless_local_final.json` |

Negative controls (in node and in the browser):

| tamper (draft lies) | rejected by | accepted prefix |
|---|---|---|
| boot state AX = 1 | C0_boot | 0 |
| AX ^ 0x100 at step 1,234,567 (title) / 3,000,000 (E1M1) | C1_step_regs | exactly the tampered step |
| a stored byte +1 | C3_seam_mem | end of the segment (its registers are honest) |
| a byte the program never stored (0x00FFFFF0) | C3_seam_mem | end of the segment |
| one extra printed byte | C3_seam_io | end of the segment |
| pending keyboard byte flipped in a seam state | C3_seam_io | the seam before it |

## Rates (measured, contended host)

| run | threads | accepted steps/s | frames/s | first frame | notes |
|---|---|---|---|---|---|
| node, title boot→HALT | 1 draft + 6 verifiers | 9.6M | — | — | 97.55M steps in 10.9 s; Python sound verifier did the same in 1,150 s |
| node, E1M1 12 frames | 1 + 6 | 7.9M | ≈0.45 (frame 1→11 every ≈2.3 s) | 29.4 s | draft-bound: draft 41.8 CPU-s of 55 s |
| Chromium 158 headless, E1M1 | 1 + 6 | 5.0M | 0.26 | 55 s | |
| Chromium 158 headless, title | 1 + 6 | 4.6M | — | — | 22.4 s to verified HALT |
| node, `cells=all` | 1 + 6 | 0.45M | — | — | literal all-candidate commit |

One thread, E1M1, node: draft 16–20M steps/s; one verifier 6.3–6.7M steps/s (`gates/bench_draft.mjs`).
A frame is about 19.1M machine steps. The first E1M1 frame comes after about 225M.

## Deployment

(see below)

## Optional: a 0.5B page — not built

Not built. Reasons:

* **The weights are small enough to ship.** The sparse export is 1.67 MB
  (`hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz`).
* **Exactness is the problem.** `llmvm-qwen2.5-0.5b` is exact only at float32-ulp resolution, and
  its results depend on summation order (`A5_CANONICAL_05B_BASIN.md`).
* SPECULATION_ALL_MODELS §2.4 shows GEMM-shape-dependent DIV/MOD flips even between CUDA kernels.
* A JavaScript or WebGPU forward would have its own summation order. It would need its own
  token-for-token gate on the 1,096 corpus before any page could claim it runs the model.
* That work did not fit alongside the fp64 page and its gates. No tokens/s was measured.

## Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

(see below)
