# Doom on llmvm-fp64 closer to realtime: two GPUs, macro instructions, mixed precision

*[draft — AI-written, pending review]*

Branch `perf/doom-realtime-2` (worktree `~/c4_wt/doom-rt2`, off `minflop-canonical` `d5994828`).
Code: `analysis/doom_realtime/` (Rust `doom_rt` / `doom_gpu`, CUDA `gpu/gpu_verify.cu`, AOT
`aot/gen_aot.py`), `c4_min/mx/` (macro-instruction machine), `c4_min/mixed_precision/` (mixed
machine), `analysis/proof_minparam_step/` (proofs). Results: `analysis/doom_realtime/results/rt2/`.
No stored weight of any package was changed; `hf_release/` is untouched. The new machines are
opt-in (`LLMVM_MX=1`, `LLMVM_MACHINE=fp32|mixed`); with neither set every path is the old one
(port batteries re-run: fp64 Rust 0/0, CUDA all/sel/conv 0/0 on 200,000 cases).

**Conditions.** Shared host (Threadripper PRO 5975WX, 64 logical CPUs, 4 L3/CCDs; load average
21–37 during the runs, other users' Python jobs at 100% on ~18 cores). Both RTX A5000s shared:
cuda:0 carried another agent's job (9 GB, 85–92% utilisation) throughout; cuda:1 was mostly idle.
"fps" = verified frames per second over E1M1 frames 1–11 from boot, as in DOOM_GPU_VERIFIER.md; a
frame counts only after every step that produced it was accepted. Every run checked every frame
hash against the committed c4vm32 hashes. Comparisons are interleaved series, 3 runs per
configuration; the tables give median (range). Numbers marked *derived* are arithmetic on
measured numbers, not measurements.

## 1. Answer

- **B (macro instructions) is the lever.** A peephole translator plus an opt-in machine
  (`llmvm-fp64-mx`) cuts E1M1 from **19.09M to 7.39M machine steps per frame** (measured, 2.58×),
  keeping one 35-token frame per step (one memory write at most). Frames are byte-identical: 12/12
  and 26/26 E1M1 frames, title boot→HALT (35.6M steps instead of 97.6M, stdout `f2a03561`). Proofs
  are PROVEN on the queue (§6). **Verified fps: 13.13 (9.09–13.61) on 2 GPUs, 11.85 (10.98–12.69)
  on one GPU, against 5.68 / 6.15 for the base ISA in the same interleaved series; the best base
  configuration (1 GPU + 4 CPU threads) gave 7.88 (7.54–8.37).** Not 20 fps: that needs 148M
  accepted mx steps/s (*derived*: 7.39M × 20); measured 57–60M.
- **A (two GPUs) moves nothing on the base ISA and +11% on mx.** On the base ISA the GPU kernel is
  busy ~45–52% of the wall; the bound is the draft *inside the pipeline* (124–148M steps/s while
  busy, against 447–607M alone), and a second GPU's host bookkeeping slowed it: 1 GPU 6.15 fps,
  2 GPUs 5.68 (series 3). With mx each frame is fewer but heavier steps, one GPU is busy 64% of
  the wall, and 2 GPUs gave 13.13 vs 11.85 fps. All gates pass on the 2-GPU path.
- **C (mixed precision) is a 4–5× verifier-kernel win and nothing end to end yet.** In the fp64
  whole-value machine almost every value cell carries ≥ 32-bit integers (measured, §4.1), so the
  useful split is the fp32 16-bit-limb machine with fp64 only in MUL, SHR, DIV/MOD. On one A5000,
  in-kernel accepted steps/s on E1M1: fp64 182M (171–185M), fp32 892M (249–918M), mixed 822M
  (138–843M) (series 3). End to end it changes nothing while the draft is the bound (base ISA, one
  GPU: fp64 6.15, fp32 5.44, mixed 6.73 fps, ranges overlapping).
- **Composition.** B first (it divides both the draft's and the verifier's work per frame), then
  the in-pipeline draft slowdown, then C and A, which only matter once the verifier is the bound.

## 2. B.1 — where the 19.1M steps per frame go (measured)

`doom_rt --profile`: per-PC execution counts of the reference trajectory (the draft interpreter,
checked against the committed frame hashes) over frames 1–11; function names from recompiling
the image source with the image's compiler (`profile/dump_symbols.py`; recompiled code == the
committed image instruction for instruction). Tables: `results/rt2/profile/{attr_bridge,ngrams_bridge,function_table}.json`.

### 2.1 By function

| function | steps/frame | share | calls/frame | steps/call | what it is |
|---|---|---|---|---|---|
| I_FinishUpdate | 5.25M | 27.5% | 1 | 5.25M | prints the 320×200 frame as 128,000 hex chars (82 steps/pixel) — the harness's output |
| R_DrawSpan | 4.32M | 22.6% | 213 | 20,268 | floor/ceiling spans, ~138 steps/pixel |
| c4_memcpy | 3.05M | 16.0% | 1,095 | 2,783 | byte loop, 43 steps/byte |
| FixedDiv2 | 1.06M | 5.5% | 160 | 6,612 | 48-iteration bit-serial division |
| R_DrawColumn | 0.99M | 5.2% | 671 | 1,473 | wall/sprite columns |
| __name_eq | 0.60M | 3.2% | 6,541 | 92 | lump-name compare (W_CheckNumForName) |
| R_RenderSegLoop | 0.56M | 3.0% | 35 | 16,189 | |
| V_DrawPatch | 0.43M | 2.2% | 133 | 3,215 | |
| W_CheckNumForName | 0.38M | 2.0% | 9 | 42,715 | linear lump search |
| FixedMul | 0.28M | 1.5% | 2,153 | 130 | |
| everything else | 1.97M | 10.3% | | | |

### 2.2 By idiom (measured: each row is the steps/frame its fusion removes, applied cumulatively in this order; `results/rt2/profile/mx/*.json`)

| idiom | steps/frame | share of 19.09M |
|---|---|---|
| ABI padding of the 8-byte-slot image: the 2nd PSH of each push, `ADJ 1` after each pop op, `PSH;PSH;JSR;ADJ 2` | 5.84M | 30.6% |
| local load `LEA k; LI` | 1.79M | 9.4% |
| push of a loaded local (`LEA k; LI; PSH; PSH`) | 1.25M | 6.5% |
| push of a local's address (`LEA k; PSH; PSH`) | 0.60M | 3.2% |
| immediate operand (`PSH; PSH; IMM c; op; ADJ 1`) | 1.72M | 9.0% |
| local operand (`PSH; PSH; LEA k; LI; op; ADJ 1`) | 0.50M | 2.6% |
| *subtotal removed by mx* | *11.70M* | *61.3%* |
| `i = i ± 1` on a local | 0.50M | 2.6% |
| byte load `a[i]` (`ADD; LC`) | 0.37M | 1.9% |
| compare + branch | 0.24M | 1.2% |
| store + jump | 0.05M | 0.3% |
| *subtotal removed by mx2 (reference only)* | *1.15M* | *6.0%* |
| left: 6.24M/frame, of which hex output (I_FinishUpdate) ≈ 1.9M, byte memcpy ≈ 1.0M, FixedDiv2 ≈ 0.3M, FixedMul ≈ 0.09M (mx counts) | 6.24M | 32.7% |

Straight-line n-grams (a window counts only when no instruction after its first is a jump
target): `PSH PSH` 3.03M/frame, `LEA LI` 1.79M, `LI PSH` 1.52M, `PSH IMM` 1.51M,
`PSH PSH LEA LI` 1.23M, `ADD ADJ1` 0.91M (`ngrams_bridge.json`).

**Stale-stack reads.** `doom_rt --profile --dead` tracks words below SP that were popped and not
written since. Over the whole 12-frame run, the reference reads such a word 3 times, all in
`P_SpawnPlayer` at BP−48 (an uninitialised local, during level setup): the program's output
depends on garbage left by earlier pushes. Consequence for every fusion: it must leave the
stale words P_SpawnPlayer reads unchanged. A fusion that drops a push without a "shadow" write
gave **0/12** committed frames (measured: OPI without the shadow write; STL); with the shadow write
12/12 (`stale_stack_reads_base.json`).

## 3. B.2 — macro instructions within one frame

Each mx instruction is one step = one 35-token frame: new PC/AX/SP/BP and **at most one memory
write**. Allowed extra: one more read (`mem[BP + 4·imm]`) and an operand mux in front of the
unchanged ALU cells. The peephole translator (`src/macros.rs`) rewrites the translated program
by dynamic programming over straight-line windows (fewest instructions), refusing any window that
contains a control-flow target after its first instruction.

| mx instruction | replaces | one write? | steps saved/frame (measured, on top of `abi`) |
|---|---|---|---|
| `PSH imm` (SP −= 4+4imm), pop ops with imm (SP += 4+4imm), `LEV imm` (SP = BP+8+4imm), `JSRP` | PSH;PSH / op;ADJ 1 / LEV;ADJ 2 / PSH;PSH;JSR | yes (the pad word is not written) | **5.84M** (19.09 → 13.25M) |
| `LDL k`: AX = mem[BP+4k] | LEA k; LI | no write | 1.79M |
| `LDLP k`: LDL + push | LEA k; LI; PSH; PSH | yes | 2.50M |
| `LEAP k`: AX = BP+4k + push | LEA k; PSH; PSH | yes | 0.60M |
| `OPI op c`: mem[SP−8] = AX; AX = AX op c (16 ops) | PSH;PSH; IMM c; op; ADJ 1 | yes (shadow push) | 2.24M |
| `OPL op k`: mem[SP−8] = AX; AX = AX op mem[BP+4k] (16 ops) | PSH;PSH; LEA k; LI; op; ADJ 1 | yes (shadow push) | 1.36M |
| **all of the above** | | | **11.70M → 7.39M steps/frame**, 12/12 and 26/26 frames == committed |
| `STL k` (store to a local, address push removed) | LEA k;PSH;PSH;…;SI;ADJ 1 | yes | 1.01M, but **0/12 frames** (stale stack); not wired |

Second-level fusions, **measured in the reference (draft) only, not built into a machine** (mx2,
`LLMVM_MX_RULES=…,mx2`): 7.39M → **6.24M** steps/frame, 12/12 frames
(`results/rt2/profile/mx2_breakdown.json`):

| idiom | steps saved/frame | cost on the network (*derived*, not built) |
|---|---|---|
| `INCL/DECL k` (local += ±1; read + write of the same word, no stack temps) | 0.50M | 1 extra read (have it), adder, write to BP+4k |
| byte load `a[i]` (`ADD;LC`, `ADD_L;LC`) | 0.37M | a **dependent** read (address from a read): +1 attention layer after the operand read |
| compare + branch (`CMP_L/CMP_I; BZ/BNZ`) | 0.24M | needs two immediates (target + operand) packed in one 32-bit imm; PC mux on the compare bit |
| store + jump (`SI; JMP`) | 0.05M | PC from imm on the SI candidate |
| FIXEDMUL intrinsic (one step per `FixedMul` call) | ≈0.09M (*derived*: 2,153 calls × ~42 mx steps) | the 4th half product (ah·bh, < 2^32) + carry: still exact in fp64 |
| FIXEDDIV intrinsic | ≈0.34M (*derived*) | (a·2^16)/b has a 48-bit dividend: the log-sink reciprocal's 1.3·10⁻¹¹ relative error gives up to ~3,700 absolute error there, so one ±1 correction no longer suffices — not one cell |
| hex output (`I_FinishUpdate`, 1.98M/frame after mx) | — | the output is one PUTCHAR step per character; two characters per pixel cannot share one frame |
| byte memcpy (1.07M/frame after mx) | — | `dst[i] = src[i]; i++` needs two writes per byte |

### 3.1 What each mx instruction costs the network (*derived*; only the fp64 state-vector machine
and its Rust/CUDA ports were built)

| piece | fp64 machine (built) | 35-token frame network (not built) | 0.5B |
|---|---|---|---|
| imm on PSH/pops/LEV, JSRP, LEAP | new SP/write candidates from existing adders (ENT already makes SP−4−4imm, ADJ SP+4imm, LEA BP+4imm) | dispatch rows only; no head, no depth | same; plausible |
| the 5th read `mem[BP+4imm]` (LDL, LDLP, OPL) | one more CAM read | one more memory head **keyed on LEA's sum**, which exists only after the fetch: +1 attention layer and the address-square lanes of one head (today's 4 memory heads are keyed on previous-frame registers and run in parallel with the fetch) | needs a free layer after fetch + adder; not checked |
| OPI / OPL operand mux | the ALU producers called on (AX, x) | two selects (left: STK or AX; right: AX or x) in front of the ALU inputs; dispatch factored as base-op one-hot × {stack, imm, local} | same |
| shadow push of OPI/OPL | PSH's write path (address SP−8) | PSH's write path | same |
| dispatch | 40 → 82 one-hot rows | +42 opcode tokens/one-hot rows (or 4 + a 3-way mode) | vocabulary rows |

Measured machine-side facts: 42 new opcodes (36 wired: 42, 43, 45, 62, 46–61, 66–81), one more read
per step, the Python/Rust/CUDA step code +~150 lines each.

## 4. C — mixed precision

### 4.1 Which values need more than fp32 (measured on the real fp64 step, all 434.6M E1M1 steps)

`cargo build --features audit` records every named intermediate of `step_all` (every candidate,
every step) while verifying E1M1 from boot (12/12 frames). "not f32" = the value is not exactly a
float32. Full table: `results/rt2/mixed/fp64_audit_e1m1_12f.json`.

| cell / value | max |value| | max integer bits | not exactly fp32 | needs fp64? |
|---|---|---|---|---|
| fetch index, PC+1 | 8.9·10^5 | 20 | 0% | no |
| LC byte, sign-extend; bitwise per-bit product; DIV digits; MUL 16-bit half limbs; 2^n | ≤ 65,535 | ≤ 16 | 0% | no |
| LEA BP+4imm, ADJ SP+4imm, ENT SP | 1.7·10^10 | 35 | 62–88% | yes, as a whole value |
| PSH SP−4, LEV BP+8 | 2.7·10^8 | 28–29 | 58–84% | yes, as a whole value |
| ADD/SUB, compares (sign fold), IMM, LI/LC/SI values | 4.3·10^9–8.6·10^9 | 32–33 | 13–33% | yes, as a whole value |
| bitwise operand peel floor(a/2^i), place-value sum | 4.3·10^9 | 32 | 2.2–2.3% | yes, as a whole value |
| SHL v·2^n | 1.8·10^19 | 64 | 17% | **yes** |
| MUL half products al·bl, al·bh, ah·bl | 4.3·10^9 | 32 | 10–23% | **yes** (products of 16-bit halves) |
| MUL low sum | 5.6·10^14 | 49 | 27% | **yes** |
| DIV ln(16^j d), exp terms, sum, reciprocal, a·recip | ≤ 4.3·10^9, non-integer | — | 42–99% | **yes** (rounding: the ±1 correction relies on ~48-bit precision) |
| DIV qi·bi | 5.7·10^9 | 33 | 16% | **yes** |
| one-hot commit h·cand, sum | 4.3·10^9 | 32 | 0.6% / 19% | yes, as a whole value |

So in the whole-value design almost every wire is a ≥ 32-bit integer. Carrying each value as two
16-bit halves (the llmvm-fp32 representation) makes everything except three cells fp32-exact; those
three intrinsically need > 24 bits: **MUL** (half products up to 2^32), **SHL/SHR** (2^n scaling of
a 32-bit value) and **DIV/MOD** (non-integer reciprocal). The fp32 machine pays for avoiding them
with 16 byte products + an 8-limb carry chain (MUL, and SHL through MUL), a 32-round restoring
division (DIV/MOD) and two such divisions (SHR).

### 4.2 The mixed machine (built, opt-in)

`c4_min/mixed_precision/machine.py`: `MixedFullISAVM(Fp32LimbFullISAVM)` overrides exactly three
methods; each joins the halves in fp64 (hi·2^16 + lo, exact), calls the **llmvm-fp64 package's own
cell method** (`Fp64WholeFullISAVM._mul_candidate`, `._divmod_candidates`,
`FullISACleverVM._shift_candidates`), and splits back (floor(x/2^16), x − 2^16·hi; exact, cast to
fp32 exactly). Everything else is the fp32 package unchanged. Ports: `src/limb.rs` (fp32 and mixed),
`gpu/gpu_verify.cu` `step_limb<MIXED>` (registers converted to/from u32 with integer bit ops only, so
the fp32 kernel issues no fp64 arithmetic in its step; the per-step checks keep ~3 fp64 ops).

| gate | fp32 | mixed |
|---|---|---|
| port battery, 200,000 random single steps (the fp64 battery's case generator), Rust vs package | 0 / 0 | 0 / 0 |
| CUDA vs package, and bit-for-bit vs Rust | 0 / 0 | 0 / 0 |
| E1M1 12 frames from boot (CPU and GPU verifier) | 12/12 every run | 12/12 every run |

| | llmvm-fp64 | llmvm-fp32 | llmvm-mixed |
|---|---|---|---|
| sequential stages in the deepest cell (state-vector machine) | DIV: 8-digit log-sink + 1 correction | DIV 32 rounds; SHR 2×32 rounds | as fp64 |
| frame network layers | 18 (measured census, MINPARAM_35BYTE_FRAMES.md) | 104 (32-round division) | ~18–20 (*derived*; not built) |
| frame network weights stored/unrolled | 1,999 / 3,521 | 1,898 / 7,531 | not built |
| CPU verifier, 1 thread, first 30M E1M1 steps (boot) | 35.6M steps/s | 24.7M | 25.2M |
| GPU in-kernel accepted steps/s, E1M1 12 frames, one A5000, series 3 | **182M** (171–185M) | **892M** (249–918M) | **822M** (138–843M) |
| same, series 2 (noisier: builds ran during it) | 190M (157–194M) | 920M (473–1,143M) | 754M (700–1,110M) |
| GPU kernel busy / wall, 1 GPU, series 3 | 0.52 | 0.12 | 0.13 |
| verified fps, 1 GPU, series 3 | 6.15 (5.76–6.26) | 5.44 (3.98–7.15) | 6.73 (3.72–7.49) |

The kernel win is real (4–5×) but the end-to-end fps does not follow: the GPU was busy 2–10% of
the wall time with fp32/mixed. The draft is the bound (§5).

### 4.3 Proofs (queue)

- `rt2-mixed-step-z3` (Z3): (1) MIXMUL, MIXDIV, MIXSHR — the three mixed producers meet the
  MUL32/DIV32/SHR32 specifications for all half inputs, every fp64 join/split op exact, results in
  [0, 2^16) (fp32 cast exact), given the already-proven MUL64/DIV64/SHIFT64 (`ca-mpstep-units`);
  FOLD at 24 bits; a seeded split defect refuted. (2) `proof_step.py --machine mixed`: every opcode,
  all control cases, every state, each fp32 op exact at 24 bits **in the code's evaluation order**.
  Local smoke run of (1): PROVEN. Queue verdict: TBD-Q.

## 5. A — two GPUs

`doom_gpu --gpus 0,1`: one verifier thread per device, each with its own copy of the CUDA library
(separate host context) and `cudaSetDevice` in its own thread. Every closed batch is owned by one
GPU (least-loaded, or `--owner rr`); the other GPU receives the same rounds as pseudo-lanes (only
their claimed deltas, in order), exactly as CPU threads apply other rounds' claims. Verdicts are
decided in order by the orchestrator. The soundness argument of DOOM_GPU_VERIFIER.md §2 carries
over unchanged.

| gate (2-GPU path) | result |
|---|---|
| tampers (7 + 2 honest), owner round-robin | 7/7 + 2/2; rejections landed on both GPUs (`tamper_gpu2_rr.json`) |
| tampers, owner least-loaded | 7/7 + 2/2 |
| tampers, 2 GPUs + 2 CPU threads | 7/7 + 2/2 |
| soundness counterexamples A–D, on device 0 and on device 1 | PASS / PASS |
| title boot→HALT, `--cross-check-base` | 97,552,051 steps, HALT, `f2a03561`, `2e883404`; both GPU bases == host memory (0 bytes differ) |
| E1M1 12 frames | 12/12 in every run |
| mx machine: tampers on 2 GPUs (rr) and 1 GPU + 2 CPU; A–D | 7/7 + 2/2; 7/7 + 2/2; PASS |

### 5.1 Series 1 (verifiers on the draft's CCD; `results/rt2/gpu2/series_summary.json`)

| configuration | fps | accepted steps/s | draft rate while busy | draft busy / wall | GPU kernel busy / wall |
|---|---|---|---|---|---|
| draft alone (K 8192) | — | — | **569M** (544–618M) | — | — |
| CPU only, 4 threads | 6.47 (5.83–6.55) | 103M | 127M | 0.81 | — |
| 1 GPU | 5.86 (4.34–6.04) | 90M | 122M | 0.72 | 0.46 |
| 2 GPUs | 5.19 (4.16–5.61) | 80M | 100M | 0.84 | 0.38 |
| 1 GPU + 4 CPU threads | **7.01** (6.95–7.13) | 104M | 129M | 0.85 | 0.40 |
| 2 GPUs + 4 CPU threads | 5.70 (5.19–5.88) | 88M | 110M | 0.83 | 0.31 |

### 5.2 Where the bound is

- **The draft, not the verifier.** In every configuration the draft is busy 72–90% of the wall and
  each GPU's kernel 31–46%. The draft runs 431M steps/s alone with the GPU round shape (K 1024)
  and 586M with K 8192, but **85–184M inside the pipeline**.
- **Contention, not bookkeeping.** Moving every other thread off the draft's CCD (cores 0–23,
  32–55; the orchestrator pinned too) raised the in-pipeline draft rate from 134M to 184M (single
  runs, `results/rt2/gpu2/diag/`). A second GPU *lowered* it (91–117M): every GPU keeps its own
  host mirror and receives every round's deltas, which is more memory traffic on the host.
  Pinning is fragile on a shared host: one draft-alone run on core 63 measured 49M steps/s while
  another user's thread shared the core.
- **So two GPUs give nothing here.** Realtime from GPUs needs a faster in-pipeline draft first.

## 6. B.3 — the mx machine end to end

`c4_min/mx/machine.py`: `MxFp64VM(Fp64WholeFullISAVM)` with the 82-way dispatch; the ALU of
OPI/OPL is the package's own producers on (AX, x). Reference: `c4_min/mx/abi_mx.py`, generated
from the package's `ref_trace_compiler_abi` source with the mx branches added
(`gen_abi_mx.py`). Ports: `src/fp64.rs` (`step_sel`, `step_all`), CUDA `step_sel`/`step_conv`
(`--cells all` is not ported for mx and is refused), the verifier's C4 op table and a C6 domain
check for the new read, the AOT draft (`gen_aot.py --mx`).

| gate | result |
|---|---|
| mx port battery: 200,000 random steps over every mx opcode (imm-generalised ops weighted up), 5 memory words per case | Python machine == hand-written mx reference on 50,000 non-I/O cases (0 mismatches); Rust step_all/step_sel 0/0; CUDA sel/conv 0/0 vs package, bit-identical to Rust |
| AOT mx draft == interpreter mx draft | states sha256 `19e3338a…` both, 165,937,152 steps |
| E1M1, CPU verifier | 12/12 frames == committed, 165,937,152 steps accepted (base: 434,634,752) |
| E1M1, 2 GPUs | 12/12 |
| title boot→HALT | 35,612,071 steps (base 97,552,051), HALT verified, stdout `f2a03561…` (== base), title line `2e883404` |
| tampers / A–D | §5 table |
| proof `rt2-mx-step-z3` (Z3, `proof_step.py --machine mx`: every opcode of the 82-way dispatch except 34..37 — the 36 base ops and the 36 mx ops —, all 4 control cases, every state of the fp64 invariant, every imm, I/O argc 0..7) | **PROVEN** (154.5 s): 316/316 cases, 317,288 fp64-exactness obligations, modulo the cited unit lemmas (FETCH64, CAM64, MUL64, DIV64, BIT64, SHIFT64, POW2: PROVEN in `ca-mpstep-units`, `ca-mpstep-camfetch-r3`); 4/4 seeded defects REFUTED (OPI without the shadow push, LDL without ×4, a pop ignoring imm, JSRP storing PC). (The job's scope string reads "ops=all 0..39 except 34..37": that is the default label; the case count shows the 36 mx opcodes were included.) |

### 6.1 Verified fps, mx vs base (series 3; `results/rt2/series3_summary.json`)

Interleaved, 3 runs each; draft pinned to core 63, every other thread on cores 0–23, 32–55;
each ISA with its own AOT draft. Every run 12/12 frames == committed.

| configuration | base ISA fps | mx fps | base accepted steps/s | mx accepted steps/s | draft busy / wall (base, mx) | GPU busy / wall (base, mx) |
|---|---|---|---|---|---|---|
| draft alone, K 8192 | 607M steps/s = 31.8 frames/s (*derived*) | 394M steps/s = 53.3 frames/s (*derived*) | | | | |
| draft alone, K 1024 (the GPU round shape) | 447M | 338M | | | | |
| CPU only, 4 threads | 6.61 (6.57–6.73) | 5.88 (4.88–5.89) | 109M | 37M | 0.84, 0.25 | — |
| 1 GPU | 6.15 (5.76–6.26) | **11.85** (10.98–12.69) | 92M | 57M | 0.73, 0.70 | 0.52, 0.64 |
| 2 GPUs | 5.68 (5.23–5.78) | **13.13** (9.09–13.61) | 94M | 58M | 0.82, 0.70 | 0.43, 0.51 |
| 1 GPU + 4 CPU threads | **7.88** (7.54–8.37) | 10.05 (5.17–11.33) | 116M | 55M | 0.84, 0.72 | 0.45, 0.46 |
| 2 GPUs + 4 CPU threads | 7.38 (6.75–7.89) | 10.00 (6.76–14.24) | 111M | 60M | 0.85, 0.79 | 0.43, 0.48 |

- mx steps are fewer but heavier: the GPU verifies 94M mx steps/s in-kernel on one GPU (base 182M),
  i.e. 79 ms of kernel per frame against 105 ms (*derived*). With 4 CPU threads alone the mx
  verifier, not the draft, is the bound (draft busy 0.25).
- The in-pipeline draft runs ~95–104M mx steps/s (~13–14 frames/s, *derived*), against 394M alone.

## 7. How A, B and C compose

Measured (series 3, medians): base 1 GPU 6.15 → **B** (mx) 11.85 (×1.93) → **B + A** (mx, 2 GPUs)
13.13 (×1.11). **A** alone (base, 2 GPUs) 5.68 (×0.92). **C** alone (base, fp32 / mixed kernel)
5.44 / 6.73 (no reliable change; the GPU is busy 12–13% of the wall).

- **B moves the bound first** because it divides both sides' work per frame: draft and verifier
  each do 2.58× fewer steps (each step a little heavier). It is the only change that raised fps
  in every configuration where the draft was the bound.
- **The sequential draft caps the pipeline, but not where expected.** Alone, the AOT draft now does
  447–607M base steps/s (31.8 frames/s) and 338–394M mx steps/s (53 frames/s, *derived*): above
  20 fps for mx. Inside the pipeline it does 95–150M. The gap is contention on the shared host
  (§5.2), and it is now the first bound on the way to 20 fps.
- **A next, once B makes verification visible**: with mx one GPU is busy 64% of the wall and the
  second GPU helped (+11%). On the base ISA it hurt.
- **C last**: a 4.5–5× faster kernel (fp32 / mixed) only pays when the GPU is the bound. The mx ISA
  was built on the fp64 machine only; an mx version of the mixed machine would cut the GPU cost per
  mx frame by roughly that factor (*derived*, not built), which would matter once the in-pipeline
  draft reaches ~150M steps/s.

## 8. What remains

1. **The in-pipeline draft slowdown** (§5.2) is the bound for the base ISA and, together with the
   GPU (busy 64% on one GPU), for the mx machine.
   It is contention on a shared host; no profiler (`perf`) is installed to localise it further.
2. **The mx and mixed machines are state-vector machines only.** Neither was built as a
   35-token frame network nor on the 0.5B; their network costs in §3.1 and §4.2 are *derived*.
3. **mx2, FIXEDMUL, FIXEDDIV** were measured in the reference or estimated, not built or proven.
4. **The stale-stack dependence.** The frame gates are the evidence that the program never reads
   the pad words the mx pushes no longer write; nothing stronger. The P_SpawnPlayer read is the
   only stale read in the measured run.
5. **The mixed step proof names its order**: fp32 exactness is checked in the code's evaluation
   order (every intermediate an integer < 2^24), not for all summation orders.

## 9. Rerun

```
cd c4_release/analysis/doom_realtime
export CARGO_TARGET_DIR=/tmp/drt2_target; ./build_native.sh; GPU_OUT=$CARGO_TARGET_DIR/libgpu_verify.so ./gpu/build_gpu.sh
aot/build_aot.sh e1m1 2; LLMVM_MX=1 aot/build_aot.sh e1m1 2          # /tmp/aot_e1m1{,_mx}
# B.1
$CARGO_TARGET_DIR/release/doom_rt --mode e1m1 --profile p.bin --frames 12 [--dead]
python3 profile/analyze.py p.bin; python3 profile/ngrams.py p.bin /tmp/aot_e1m1/prog.bin ng.json
profile/mx_savings.sh                                                # per-rule steps/frame + frame hashes
# batteries
python3 ../web_canonical/gates/port_battery.py 200000; python3 gates/port_battery_limb.py fp32|mixed; python3 gates/port_battery_mx.py
LLMVM_MACHINE=fp32|mixed or LLMVM_MX=1 $CARGO_TARGET_DIR/release/{port_battery,gpu_battery} <base> ...
# gates
DOOM_GPU=$CARGO_TARGET_DIR/release/doom_gpu TAMPER_OUT=... python3 gates/tamper_gpu.py gpu2_rr --lib ... --gpus 0,1 --owner rr
# series
gates/gpu2_series.sh OUT; gates/rt2_series2.sh OUT; gates/rt2_series3.sh OUT; python3 profile/summarize_series.py OUT
# proofs (queue): analysis/proof_minparam_step/variant_proof_job.py mx|mixed
```

## 10. Commits

TBD-C
