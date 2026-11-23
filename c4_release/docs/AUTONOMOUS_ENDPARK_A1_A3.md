# Checklist A1–A3: END-anchored parking, state-trace verdicts, lineage merge

*[2026-11-23; branch autonomous/qwen05b-base-wip; every number below is from a run]*

## A1 — re-anchor (implemented as END-anchored parking)

**What changed from the design.** `AUTONOMOUS_REANCHOR_DESIGN.md` proposed
re-emitting the last store on every non-store frame so CAM keys never age.
That would not have fixed the wall: the failing read at step 357 had a
24-token-old key with healthy phasors. The distance that decays is
query-to-BOS. Every dead-query park (bos_park, bytecopy / wacopy /
arith-gather parks, the marker-row park) scores
`gain^2 * cos(theta_21 * position)` against the single BOS key at position 0.
With `theta_21 = 1e6^(-21/32) = 1.1548e-4` the park crosses zero at
`pi / (2 theta_21) = 13,603` tokens and is an anti-park beyond it. Scaling the
gain (the park x10 experiment) cannot move a zero crossing, which is why it
only shifted the failure from step 357 to step 374.

**The fix** (`c4_min/autonomous_qwen05b_divmod_endpark.py`): copy
`K[lane 21, MID_BOS]` to `K[lane 21, MID_END]` in every (layer, kv group) that
has a park. Each frame's END token becomes an equivalent park key, so a park
target is always at most 35 tokens back. No query-side change, no new
channels (894/896 with phase compensation), no frame-format change, no
reference-protocol change. Phase compensation stays: it covers the separate
key-age decay of the CAM content pairs.

**Gates (all on the END-anchored build):**

| gate | result |
|---|---|
| divmod CUDA gate | 34/34 all_exact (report names the endpark source, 894 channels) |
| corpus 450 / 451 / 750 | all pass, halt, zero mismatches |
| 88-corpus | **88/88** — 63,764 forwards, 130,218 tokens, 2,955 s |
| 1,096-corpus | see the result section appended when the detached run finishes |

The LMATCH tie-scaling probe from the design is moot: no keys were added.

**Correction to an earlier claim.** The statement that the phasecomp-only
build passed the divmod gate 34/34 was wrong about what it tested: the
validator's module-global model was not rebound, so that run exercised the
plain divmod build (its report shows 893 channels). The phasecomp-only build
has corpus evidence (86/88, 1,070/1,096) but no divmod-gate run of its own.

## A2 — the corpus number is a state-trace number

The validator already compares every emitted token against the reference
trace serialized frame by frame: PC, AX, SP, BP, STK (marker + 4 bytes each),
the MEM marker, 4 address bytes, 4 value bytes, END — then HALT. A `pass`
requires the whole stream to be exact and the reference exit to equal the
corpus's expected value. So a passing program is one whose
(pc, AX, SP, BP, STK, MEM) matched the reference at every step; no separate
state comparison exists to add.

What was missing is a step-weighted view. `run_corpus1096.py` now records
`state_steps_exact` / `state_steps_expected` and the first-bad machine field
per program. Applied retroactively to the phasecomp run:

- programs: 1,070/1,096 (97.6%)
- state steps exact before first divergence: **51,056 / 80,524 (63.4%)**
- first-bad fields: STK 19, BP 7

The step-weighted number is much lower than the program count because the 26
failures were the longest programs. Matrix wording should say "1,096
programs, every frame token (full machine state) compared" and quote both
figures.

## A3 — mainline wins: no merge needed

The 34 mainline battery fixtures (ten cmp cases, lc_pos, bitwise, LC/SC,
func, arrays, loops) were run through the END-anchored divmod-lineage build.

- 29/34 exact against the corpus validator's word-memory reference.
- 3 (`lc_pos`, `sc_full`, `sc_lc`) are outside that reference's op set, and
  `si_array` uses overlapping stores at 0x30/0x31, which a word-dictionary
  reference mis-models. Re-judged against the lineage's own byte-coherent
  oracle, all four are exact.
- `func_array` also stores at 0x30/0x31. Under byte-coherent semantics the
  program does not terminate (the oracle runs to its 4,096-step bound). The
  model matched the oracle on all 386 steps it emitted before the 600 s
  watchdog. It is a fixture written for word semantics, not a model
  disagreement.

No fixture shows the lineage missing behaviour the mainline has. The
mainline's cmp rows-29-32 lookahead, lc_pos zero-fill and fetch2 relocation
fixed bugs that the lineage's own cmp / byte-memory / fetch designs do not
have. **No port.** divmod_base stays the base of record.
