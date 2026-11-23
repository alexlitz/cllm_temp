# Own-forward self-emulation — the shipped fp64 machine (2026-11-20)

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
| array (SI/LI + pointer scaling) | 199 | run in flight | exact-semantics simulation **equal (199/199 rows, 63/63 writes)**; machine-run log `/tmp/ownforward3.log` |
| callchain (JSR/ENT/LEV) | — | — | machine run queued behind array (same log) |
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

## Session 3 (2026-11-23): machine verdicts harvested from logs

Every row below is copied from a gate log; nothing is inferred. Slowdown =
machine steps per emulated step. All runs are 1 CPU thread on a heavily loaded
host (load average 65-90), so wall times are upper bounds, not benchmarks.

### fp64 machine (`/tmp/ownforward3.log`, `/tmp/ownforward_div.log`)

| program | emulated steps | machine steps | slowdown | wall | verdict |
|---|---|---|---|---|---|
| straightline | 21 | 105,566 | 5,027x | 164 s | PASS, trace 21/21, writes 9/9 |
| branch | 21 | 105,222 | 5,010x | 156 s | PASS, 21/21, 8/8 |
| cmpmix | 35 | 229,154 | 6,547x | 336 s | PASS, 35/35, 11/11 |
| array | 199 | 4,828,744 | 24,265x | 8,817 s | PASS, 199/199, 63/63 |
| callchain | 39 | 277,980 | 7,128x | 444 s | PASS, 39/39, 16/16 |
| divide (DIV+MOD) | 59 | 616,810 | 10,454x | not logged | PASS, 59/59 rows |

The slowdown is not a constant: each emulated step scans the whole write log
four times (the CAM reads), so cost grows with the number of writes so far.
`array` (63 writes over 199 steps) pays 24,265x where `straightline` pays 5,027x.

### fp32 machine (`/tmp/ownforward_fp32.log`)

| program | emulated steps | machine steps | slowdown | wall | machine steps/s | verdict |
|---|---|---|---|---|---|---|
| straightline | 21 | 108,548 | 5,169x | 4,182 s | 26.0 | PASS, 21/21, 9/9 |
| branch | 21 | 108,204 | 5,153x | 3,183 s | 34.0 | PASS, 21/21, 8/8 |
| cmpmix | 35 | 234,124 | 6,689x | 6,878 s | 34.0 | PASS, 35/35, 11/11 |
| array | 199 | 4,857,002 | 24,407x | 130,948 s | 37.1 | PASS, 199/199, 63/63 |
| callchain | 39 | 283,518 | 7,270x | 7,876 s | 36.0 | PASS, 39/39, 16/16 |

The emulator source is the same one the fp64 machine runs; no candidate needed
re-deriving for the limb machine (the gate decided: 5/5). The fp32 machine ran
at 26-37 steps/s under load against its unloaded 43.1-44.5, so own-forward
emulation on fp32 measured 0.0015 emulated steps/s on `array` (199 steps in
36.4 h) and 0.005-0.007 on the short programs.

### Still running (verdicts will come from these logs only)

- fp64 `loopsum` (battery with `--loop`): `/tmp/ownforward_fp64_loop.log`
- fp32 `loopsum`: `/tmp/ownforward_fp32_loopsum.log` (`--only loopsum`)
- fp32 `divide`: `/tmp/ownforward_fp32_divide.log` (`--only divide`)
