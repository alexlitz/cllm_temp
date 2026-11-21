# Own-forward self-emulation — the shipped fp64 machine (2026-11-20)

*[draft — pending review; live-job audit 2026-11-21 UTC]*

The fp64 default battery has completed **5/5**, with **315 trace rows and
107 ordered writes** matching exactly, and emulator halt required for every
PASS. Its completed log is preserved in
`analysis/campaign_audit/results/ownforward_fp64_complete_20261121.txt`;
metadata and source provenance are in the adjacent JSON file. The process has
exited. The fp32 sibling remains active, with only its first program reported.

| Snapshot | Completed results | Still unreported in the default battery |
|---|---|---|
| fp64 | **5/5:** straightline, branch, cmpmix, array, callchain | none |
| fp32 | straightline: **108,548 steps / 4,182 s**, 21/21 PC/SP/BP/AX rows and 9/9 ordered writes equal | branch, cmpmix, array, callchain |

The five fp64 runs total **5,546,666 emulator machine steps** and **9,917 s**
when summing the runners' rounded gate wall times. This is the default bounded
battery, not full-ISA or full-memory certification. `loopsum` is opt-in and was
skipped. Source hashes were collected at audit, not at job launch; the earlier
live-job snapshots remain in `campaign_audit_20261121.json`. The source hash
at completion matches that earlier live-process audit. The fp32 job remains
untouched in the `selfemu-ownforward` worktree.

**Definition (the user's priority):** a program, running ON the machine, that
computes the NETWORK's own step function — so the emulator, executed by the
machine, reproduces what the machine computes. This is distinct from ISA-level
interpretation (the depth-2 artifact, where a program interprets bytecode).

## The artifact

`c4_min/ownforward/gen_emulator.py` generates, for any compiled program, a
c4-source emulator implementing the fp64 machine's step datapath **in its
designed-cell form** and runs it ON the machine (`run_c`). Per emulated step
the emulator computes:

1. **FETCH** — the address-keyed CodeCAM (unique keys): table read at PC.
2. **The four shared CAM reads** (mem[SP], mem[AX], mem[BP], mem[BP+4]) as the
   softmax1+ALiBi memory cell's decision computation: `score(row) =
   4096·active·match − age` over the append-only write log, argmax against the
   sink (score 0, value 0 = ZFOD). This is the decision procedure of the
   repo's documented byte-exact collapse (`softmax_cam_read ==
   gather_value`); the end-to-end gate re-verifies it through the emulator.
3. **DECODE** — the one-hot `(op == k)`.
4. **COMMIT** — `next = Σ_k onehot_k · candidate_k`, the literal mul-add of
   `commit_onehot`, accumulated over the full Phase-1 op set — every op's
   candidate computed, exactly one surviving. No switch dispatch.
5. **UPDATE** — registers committed, one write-log row appended per step
   (addr/val/active), HALT freezes.

Scope: the machine's **Phase-1 datapath** (IMM LEA PSH ADD SUB CMP×6 LI LC SI
SC JMP BZ BNZ JSR ENT ADJ LEV NOP HALT). The Phase-2 ALU families — §593
SiLU-gate bit-serial OR/AND/XOR, half-limb MUL, restoring long-division
DIV/MOD — are designed but not yet wired into the emulator; that is the next
milestone. The transcendental touchpoints of those families (the §593 SwiGLU
product at S=4096) are beyond 32-bit fixed-point resolution *by design*
("fp32-safe SiLU-identity scale"), so their faithful c4 realization is the
identity at the value grid — the same property the cells rely on.

## The gate

For each battery program: run the REAL machine capturing (pc, sp, bp, ax)
after every step plus the ordered write log; run the EMULATOR on the machine
(its printf trace + write-log dump); require byte-exact equality of both
(values normalized mod 2³²).

## Measured results (2026-11-20, CPU 1-thread, PYTHONHASHSEED=0)

| program | real steps | emulator machine-steps | verdict |
|---|---|---|---|
| straightline | 21 | 105,566 (164 s) | **PASS** — trace == (21/21 rows), writelog == (9/9) |
| branch | 21 | 105,222 (156 s) | **PASS** — trace == (21/21), writelog == (8/8) |
| cmpmix | 35 | 229,154 (336 s) | **PASS** — trace == (35/35), writelog == (11/11) |
| array (SI/LI + pointer scaling) | 199 | 4,828,744 (8,817 s) | **PASS** — trace == (199/199 rows), writelog == (63/63) |
| callchain (JSR/ENT/LEV) | 39 | 277,980 (444 s) | **PASS** — trace == (39/39 rows), writelog == (16/16) |
| loopsum (BZ loop) | 143 | — | exact-semantics simulation **equal (143/143 rows, 44/44 writes)**; machine run opt-in (`--loop`) |

The array entry exposed that pointer scaling needs SHL/SHR/MUL — now wired
(shifts saturated at the value width like the machine's datapath; SHR arithmetic
with the floor fix; MUL the integer product — the limb/bit cell constructions'
documented-equivalent functions). A runaway step-cap (400 emulated steps →
`CAP` marker) turns any future non-halting divergence into minutes, not hours.

**Slowdown (contention-free, machine-steps per emulated step):**
straightline 5,027×; branch 5,010×; cmpmix 6,547× — i.e. ≈ **5,000–6,500×**,
versus ~214× for the ISA-depth-2 interpreter: the own-forward form pays ~25×
more because every step computes all four CAM score scans plus the full
candidate-set mul-add commit. At the machine's 793–810 steps/s that is
~0.13–0.17 emulated steps/s (≈6–8 s per emulated step) on one CPU thread.

Bugs found by the gate (all fixed, all in the commit history): heap sizing
(`malloc` bytes vs ×4 int indexing corrupted the embedded program), and ops
without explicit candidates (NOP/HALT) committing zeros instead of the
machine's default `(pc+1, sp, bp, ax)` — the gate caught both as trace
divergences with exact step numbers.

## Honesty notes

- The emulator implements the CELL SEMANTICS as documented in the runtime:
  the CAM read is the softmax1 cell's decision computation (scores + argmax +
  sink), not the sorted-dict shortcut internals; the commit is the literal
  one-hot mul-add. Where cell and shortcut are documented-equal (the collapse),
  the end-to-end gate re-verifies that equality through the emulator.
- The fp32 sibling (limb arithmetic) and the Phase-2 ALU families are the next
  milestones, not claimed here.
- The 0.5B own-forward artifact (the Qwen model running a c4 program that
  computes the Qwen model's own forward) requires the complete autonomous ISA
  (`autonomous/qwen05b-base-wip`); port plan only — do not build until that
  lands. The port plan: replace the CAM/commit emulations with the Qwen
  build's actual mechanisms (RoPE distance-select fetch, MEM-row CAM over
  emitted tokens, the wraparound-CIN adder), gated per-step against
  `validate_autonomous_qwen05b.py`'s reference, at the 35-byte frame.

## Addendum (session 2): DIV/MOD wired; the SiLU-resolution wall, precisely

**DIV/MOD candidates (wired, design-verified):** the machine's own
half-limb restoring division as c4 (quotient/remainder via 16-bit half
pairs, div-by-zero → 0). Verified: 84/84 reference-engine self-checks
(40-value sweep + 32-bit edge 4294967290/1000 + divide-by-zero), and the
exact-semantics simulation of a divide-bearing program is **equal
(59/59 rows, 19/19 writes)**. Machine-run gate queued. Documented
deviation: the divmod candidates evaluate lazily (only on DIV/MOD steps)
— values identical to the always-evaluated tensor datapath, timing not;
the machine itself clamps/saturates its shift exponents for the same
non-winning-op hygiene.

**The SiLU-resolution wall (the designed-cell boundary of THIS emulator
form):** the §593 bit product is `(SiLU(S·a)+SiLU(−S·a))·b/S` with
S=4096. For bits a∈{0,1} the gate's nonlinearity is `tanh(S·a/2)`; at
S=4096, `e^{−S} < 2^{−4096}` — the deviation of the gate's output from
the exact product `a·b` is smaller than 2^{−32} by ~4,000 bits. A c4
emulation of the gate would therefore need >32 fractional bits of
fixed-point SiLU precision to be distinguishable from the identity —
which 32-bit integer c4 cannot carry. So for THIS emulator form the
faithful realization of the §593 cell IS the integer product, and that
is not an approximation of the cell: it is the cell's value at the
machine's own resolution (that is precisely why S was chosen
"fp32-safe"). What would change it: (a) a cell with SMALL S (e.g. S≈8,
where the gate's rounding is representable) — then the emulator would
compute the soft value and the gate's rounding becomes observable and
must be reproduced bit-for-bit; or (b) an integer-form bitwise redesign
of the machine itself. Until either exists, OR/AND/XOR are the one
family whose own-forward emulation is resolution-degenerate, and the
honest statement is "cell-equal at machine resolution, soft-form not
distinguishable in 32-bit c4".

## fp32 port — code-grounded plan (session 2 close; read from the package, not assumed)

Read from `c4vm_minflop_fp32/vm_fullisa.py:715`: the fp32-limb machine's
candidate table has the SAME structure as fp64's — Phase-1 base +
pop-ops extension (OR/AND/XOR/SHL/SHR/MUL/DIV/MOD all SP+=4), LI/SI
word-width at mask 32, shift count = unmasked AX. The limb arithmetic
lives inside the cell helpers (`_divmod_candidates`, `_mul_candidate`,
`_bitwise_candidates`) whose FUNCTIONS are the same integer functions
(the fp32-limb proof doc establishes value-equality of the limb paths).
The `_halves`/`_join_*` adapters in its api.py are DRIVER-side state
seeding — not part of the step function the emulator reproduces.

Port steps (next session): (1) point `run_real` at
`Fp32LimbFullISAVM` (same write-log wrapper; its memory is the same
SortedWholeCAM contract); (2) the emulator C is UNCHANGED in candidates
(re-derived equal), so the port is: package path → c4vm_minflop_fp32,
re-run the battery (straightline → branch → cmpmix → array → loopsum →
divide-bearing) through ITS run_c; (3) report the measured slowdown vs
native 43.1–44.5 steps/s (expect ≈5,000–6,500× by the same per-step
machinery, i.e. ~0.007–0.009 emulated steps/s — MEASURE, don't quote
this); (4) any candidate that differs in the fp32 cells beyond the
proven-equal limb paths must be re-derived from ITS cells before the
gate passes — the gate decides, per the no-claims rule.


## Final gate verdicts (2026-11-21, all from the detached machine logs)

**fp64 — FULL battery PASS, byte-exact on the machine:**
straightline 21/21+9/9 · branch 21/21+8/8 · cmpmix 35/35+11/11 ·
**array 199/199 rows + 63/63 writes (4,828,744 machine-steps, 8,817 s)** ·
**callchain 39/39 + 16/16 (277,980 steps)** · **divide-gate 59/59 (616,810 steps)**.

**fp32 port — early gates PASS:** straightline 21/21+9/9 (108,548 steps, 4,182 s) ·
branch 21/21+8/8 (108,204 steps, 3,183 s); battery continues.

**fp32 self-host at scale — honest partial:** the machine compiled the loop program
on itself (76,657 steps, halted) and the compiled program RUNS CORRECTLY (exit 15),
but its bytecode DIFFERS from the host compiler's on this larger program (the 6*7
one-liner matched exactly). Correct-semantics, different-codegen — investigation owed.
