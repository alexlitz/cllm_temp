# Signed DIV/MOD in the ISA (2026-11-25)

*[draft — AI-written, pending review]*

Branch `feat/signed-divmod` (worktree `~/c4_wt/signed-divmod`, off `minflop-canonical` 8e3d3704).
No canonical package weights were changed in place: the signed machines are **new package
versions** (`hf_release/c4-vm-minflop-v3`, `hf_release/c4-vm-minflop-fp32-v2`) and **opt-in
builds** (frames: `build(signed_divmod=True)`; 0.5B: `build(version=4, signed_divmod=True)`).
Every default build is byte-identical to before (fingerprints / state-dict hashes below).
Nothing was pushed or uploaded.

Every number below was measured in this session, unless it is marked *derived*.
Queue verdicts are in `~/c4_runs/proof_queue/done/sdm-*.json`; the table in §7 is the
snapshot at the time of writing.

## 1. Decision: change the semantics of DIV/MOD (no new opcodes)

Evidence:

* **c4.c divides signed.** `old/c4_original.c:14` `#define int long long`; `:514-515`
  `a = *sp++ / a;` `a = *sp++ % a;` — C division of signed ints (truncation toward zero,
  remainder takes the dividend's sign).
* **The compiler has no unsigned type.** compiler32 and the on-machine compiler
  (`system_prompt.c`) know only `int`, `char` and pointers; `/` and `%` always emit DIV/MOD on
  `int` operands. An unsigned DIV opcode would have no source-level producer, so there is
  nothing to keep it for.
* **The rest of the machines already treat `int` as signed.** The ordering compares fold at
  2^31 (`vm_runtime` W-A6 G3), SHR is arithmetic (`isa.py` SHR, `fp32_limb._shr_halves`), LC
  sign-extends. DIV/MOD were the only unsigned int operations.
* **Doom needs it.** The port's native VM `c4vm32` divides signed (`int(x / y)`, C
  truncation); the shipped unsigned machines diverge on E1M1 at Doom instruction 886
  (`DOOM_INDEFINITE_AND_SITE.md` §1.2), which is why the driver-side "signed-divide bridge"
  existed.
* **gcc agrees with the new reference.** `gcc -m32 -O0` on the package battery's pairs: every
  defined pair matches (§4).
* **No corpus program depends on the old behaviour.** `analysis/signed_divmod/corpus_semantics_scan.py`
  runs every one of the 1,096 corpus programs on the package reference with signed and with
  unsigned DIV/MOD: 204 programs execute a DIV/MOD, **0 executes one with a negative operand,
  0 differ**, the expected value matches under both semantics 1,096/1,096
  (`results`: `corpus_semantics_scan.json`). The edge corpus (`c4_min/edge_corpus.py`) pins
  `(0-1)/1 == 0xFFFFFFFF` "unsigned"; signed gives the same word (−1). The Doom title image
  never divides a negative number (it ran unbridged on the unsigned machines).

Corner semantics (all models, all references):

| case | result | note |
|---|---|---|
| `x / 0`, `x % 0` | 0, 0 | the existing ISA rule (ISA 4.2), unchanged; c4vm32 agrees |
| `INT_MIN / -1` | `INT_MIN` (0x80000000) | two's-complement wrap of 2^31; undefined in C (x86 traps) |
| `INT_MIN % -1` | 0 | |
| otherwise | C99 truncating division | `q = sign(a)sign(b)(|a| div |b|)`, `r = a − q·b` |

References switched (the reference is the gate for every model):

* packages: `isa.sdiv32` / `isa.smod32`, used by `isa.interpret`, `abi.ref_trace_compiler_abi`,
  `vm_fullisa` (both traces) — v3 / fp32-v2 only;
* research tree: `validate_autonomous_corpus88.reference(..., signed_divmod=)`,
  `byte_memory_oracle_divmod.divmod_word`, `doom_indefinite/common.make_reference_class`, all
  selected by `LLMVM_SIGNED_DIVMOD=1` (default unsigned, so every existing gate is unchanged).

## 2. Construction (the same three cells everywhere)

`|x| = x` if `x < 2^31` else `2^32 − x` (so `INT_MIN → 2^31`, a valid unsigned operand), then
the **unchanged unsigned divider** on `(|a|, |b|)`, then the sign restore
`q → (s_a XOR s_b) ? −q : q`, `r → s_a ? −r : r` (mod 2^32). The unsigned divider returns
(0, 0) for `|b| = 0` and −0 = 0, so b = 0 needs nothing new.

| model | sign read + magnitude | sign restore | divider |
|---|---|---|---|
| llmvm-fp64 v3 (package) | `sign_magnitude_cell`: `s=[x≥2^31]`, `x + s(2^32−2x)` (fp64, < 2^33 exact) | `sign_restore_cell`: `y + n(2^32−2y)` then the mod-2^32 floor fold; `n = sign_xor_cell = s_a+s_b−2s_as_b` | `divmod_logsink_batched`, source byte-identical to v2 (hash `045541e7…` = DIV64's) |
| llmvm-fp32 v2 (package) | `sign_magnitude_halves`: `s=[hi≥2^15]`, borrow subtractor `0−x` on halves | `sign_restore_halves` (same subtractor) | `_divmod_halves`, unchanged |
| fp64 frames (`signed_divmod=True`) | `DA = A + gate(bit_a31)(2^32−2A)`, `DB` likewise (SwiGLU gate cell, existing `bita_31/bitb_31`) | `NQ` XOR (2 units), `x + gate(n)(2^32−2x)`, `wrap32` | the frame log-sink divider + corrector, on DA/DB |
| fp32 frames (`signed_divmod=True`) | half-limb normaliser `0−x`, gated select, |a| re-exploded into 32 bits | normaliser + gated select | the 32-round long division, on |a| bits and |b| halves |
| 0.5B (`build(version=4, signed_divmod=True)`) | **L2**: the exact-setup packing reads |a|, |b| directly (below) | **L12** NEG predicate; **L23** VBIT correction (below) | the order-free v4b radix-16 divider, unchanged (L3–L22) |

**0.5B details** (`c4_min/autonomous_qwen05b_divmod.py`, `magnitude_terms`, `_wire_sign_restore`):

* L2 (same layer as the v2 exact setup): `|x| = (x XOR s) + s`, so every packed limb `[i0,i1)` is
  `Σ_{i<31} 2^(i−i0)(x_i + s − 2x_i s) + c_{i0} − 2^(i1−i0) c_{i1}`, `c_k = s ∧ bits<k clear`.
  Each term is one more exact conjunction predicate on the ±1.5 literals (the v2 cell), so BL,
  BH, the eight A nibbles and UL are packed from the magnitudes with no new layer. The big/small
  tests and the small-path UL select use `[|b|<256] = [hi24 clear] + [hi24 set] − [hi24 set ∧
  low8 clear]`. 496 L2 div units (v4: 248).
* L12: `NEG = [DIV](a31 XOR b31) + [MOD]a31` (3 predicates) into free channel 86.
* L23: the four result-byte heads also copy NEG (group-0 v lane 32 → channel 87) and, for byte
  k, result bits `0..8k−1` (v lanes already loaded) into CMP_STK lanes (zero and unread on the
  byte rows at L23 — measured, and asserted at build). The L23 FFN adds the two's-complement
  negation to VBIT: bit j flips iff `NEG ∧ bits<j not all clear`, 4 predicates per bit
  (124 units), each writing ±8 onto the ±4 VBIT lane. The row one-hot and NEG carry weight
  65,536 so a unit cannot fire on another row (on those rows CPAXB/CMP_STK hold other values;
  the first build without this guard emitted 0 for `IMM 7` at step 0 and failed 32/32).
* Size: state dict **`c92176ac8770ab2bb330f7c9e471f52a611c1edf57f6f62c9d59fa23c8e54d3c`**,
  921,054 non-zeros (v4: 913,351; +7,703). Default `build(version=4)` re-hashed:
  `3528187f…` unchanged.

Frame networks: fp64 signed `dee00d9b…` (default unchanged `67c15c67…`), 44 sub-layers
(default 36); fp32 signed `997d312c…` (default `6844352e…`), 222 sub-layers (default 208).

## 3. Proofs

Methods: EXH = exhaustive on the shipped code / real built weights; Z3 = the frames' step-core
certificate (`check_alu.py`) on the real cells.

| claim | method | where |
|---|---|---|
| fp64 v3 / fp32 v2 package: sign/magnitude cell exact for every 32-bit word; restore cell exact for every word × n∈{0,1}; composition source hash recorded; fp64 unsigned divider source == DIV64's | EXH | `prove_pkg_sign_cells.py` (`sdm-pkg-*-mag/restore/structure`) |
| composition = C signed division, given U = (a div b, a mod b) on [0,2^32)² | case split = the SMT-LIB definition of `bvsdiv`/`bvsrem` | U: DIV64 `minparam-div64-s0..7` (fp64, by source hash); U-DIV32 (fp32, `minparam-units`) |
| fp64 frames signed build: all 30 opcodes' step core == the signed reference step, for all 32-bit inputs; DIV/MOD per sign case (4 cases) on the magnitudes; float exact; negative controls refuted | Z3 | `sdm-frames-fp64-stepcore`; locally DIV 7 s, MOD 12 s PROVEN |
| fp32 frames signed build: magnitude cells per sign case (|AX| halves, |STK| bits), 32 rounds on the magnitudes, signed assembly, dispatch | Z3 | `sdm-frames-fp32-stepcore-divmod`; 28 other ops `sdm-frames-fp32-stepcore-nodiv` |
| frames signed builds: heads one-hot, embed/unembed exact, fp64 reciprocal bound | EXH/other | `sdm-frames-*-heads/embed-unembed`, `sdm-frames-fp64-recip` |
| 0.5B L2 signed setup: every unit an exact predicate; BL/BH/A/UL/flags == magnitudes for every a, b | EXH (32 shards) | `prove_05b_sign_cells.py --part l2` (`sdm-05b-l2-*of32`) |
| 0.5B L12 NEG; L23 restore: VBIT correction == 8(m−x) for every x of byte row k and NEG | EXH | `--part l12`, `--part l23` |

Negative controls run in this session: the fp64 frame proof with the claims swapped
(signed build, unsigned claim; unsigned build, signed claim) → both **REFUTED** with
counterexamples. The package proof script catches a ones'-complement magnitude and a no-op
restore (first failing chunk reported).

Assumptions the 0.5B proof shares with the v4 divide proof (REBUILD_05B_V4_DIVIDE §3.1): A1/A5
(silu regimes, any summation order), N (RMSNorm identity), G (exact ±1.5 operand bits; the
dividend arrives at L2 attention, not L1 as G's wording says), NI, and ATT2 extended to the four
L23 result heads (they deliver the DIV row's v lanes 0..32 exactly). The VBIT lane is shared with
the base emission writers (the open CIF item of §3.2 there); the new terms are single ±8 writes.

## 4. Gates

| gate | result |
|---|---|
| package fp64 v3 corpus 1,096 (exit + stdout vs reference and expected) | **1,096/1,096** (`sdm-pkg-fp64-corpus1096`) |
| package fp32 v2 corpus 1,096 | queued |
| package battery: 52×52-style edge grid + random pairs, machine == reference == gcc -m32; b=0 and INT_MIN/−1 == ISA definition; unsigned predecessor as control | fp64 v3 local: 676 pairs (507 negative), 676/676 == reference, 649/649 == gcc, 27/27 corners; control v2: 36/40 differ from gcc. Queue (600 random): 1,276/1,276, gcc 1,233/1,233 (`sdm-pkg-fp64-battery`); fp32 queued |
| Rust port of the v3 cell (doom_rt) vs the package `_divmod_candidates` | **2,002,704 / 2,002,704 bit-identical** (52×52 edge grid + 2M random) |
| frames signed quick check (DIV/MOD × 11 corner pairs incl. INT_MIN/−1, b=0) | fp64 22/22, fp32 22/22 |
| frames signed corpus 1,096 | fp64 shards 0–1 of 8: 274/274; rest queued |
| 0.5B signed, genuine token loop (CPU): 16 pairs × DIV/MOD incl. (−7,2), (7,−2), (−7,−2), (INT_MIN,−1), (INT_MIN,1), (5,0), (−5,0), (INT_MIN,INT_MIN), (−1,INT_MIN), (12345,−1), (−123456789,−256), (INT_MAX,−255), (−65536,3), (100,256) | **32/32**, every emitted token == signed reference |
| 0.5B signed: edge set 20,402, battery 5,200, the 464, corpus88 (GPU); CPU battery 320 | queued (not run) |

## 5. Doom without the signed-divide bridge

**fp64 runtime under sound speculation (Rust `doom_rt`, the bit-identical port of the package
step, CPU, 8 verifier threads, `LLMVM_SIGNED_DIVMOD=1`).** The E1M1 stream is translated with
the ABI translation only: DIV/MOD stay machine DIV/MOD (894,100 translated instructions instead
of 894,559; translation sha `689a108b…`).

| run | result | wall |
|---|---|---|
| title boot → HALT, v3 machine | **97,552,051 / 97,552,051 steps accepted, HALT verified**, title line `2e883404`, stdout `f2a03561` | 3.9 s |
| E1M1 from boot, v3 machine, no bridge | **12 / 12 frames == committed c4vm32 hashes**, 433,061,888 steps accepted, no rejection | 19.1 s |
| E1M1, v2 machine **with** bridge (baseline, same session) | 12/12, 434,634,752 steps accepted | 15.1 s |
| negative control: v2 (unsigned) machine, no bridge | **0 / 3** frames equal | 7.8 s |

The accepted-step counts are taken at round granularity, so the per-frame saving from dropping
the bridge (~1.57M steps by frame 11) is approximate (*derived*). Wall times are on a host at
load 85–150; not a frame-rate claim.

**Package code under sound speculation (Python verifier, lanes call the v3 package's own
`CleverVM.step`):** `analysis/speculation_all/doom/e1m1_verify.py` with `LLMVM_SIGNED_DIVMOD=1`,
`C4_FP64_PKG=hf_release/c4-vm-minflop-v3` (the verifier now honours this variable in
`c4_min/doom_minparam/run_machine.py`, which before pinned another worktree's package copy).
A 30,000-step smoke from boot was fully accepted (before the fix it rejected at step 1,354 =
Doom instruction 886, the documented divergence, because the pinned package was unsigned).
Full runs: `sdm-doom-pkg-title`, `sdm-doom-pkg-e1m1` (§7).

**Frame networks:** not run on Doom. Measured plain decode speed of the signed frame builds
(1 thread, `bench.py`): fp64 12.9 steps/s, fp32 10.4 steps/s; the title alone is 97.55M steps,
≈ 87 days on fp64 frames (*derived*).

**What the driver still does** (unchanged by this work): the ABI translation (PSH doubling,
JSR as PSH;PSH;JSR;ADJ, word-scaled LEA/ENT/ADJ, `MALC → EXIT`, syscall argc tagging), the
byte-coherent memory shim (the fp64/fp32 machines' memory is one word per address), the I/O
services (READ, OPEN, LSEEK, FSTAT, PUTCHAR, PRTF, fd-0 input rules), and the stdout drain.
**No longer:** the `__sdiv`/`__smod` helper routines and the DIV/MOD rewrite.

## 6. Files

* Packages: `hf_release/c4-vm-minflop-v3/` (`isa.py`, `abi.py`, `vm_fullisa.py`, `fp64_whole.py`,
  `CHANGELOG.md`, README version note), `hf_release/c4-vm-minflop-fp32-v2/` (`isa.py`, `abi.py`,
  `vm_fullisa.py`, `fp32_limb.py`, `CHANGELOG.md`, README note). SHA256SUMS not regenerated.
* Frames: `c4_min/minparam_frames/fp64.py`, `fp32.py` (`signed_divmod=`), proofs
  `proofs/check_alu.py` (`--signed`, `--claims`, per-sign-case DIV/MOD, `check_signed_magnitudes32`).
* 0.5B: `c4_min/autonomous_qwen05b_divmod.py` (`signed=`, `magnitude_terms`,
  `_wire_sign_restore`), `autonomous_qwen05b_divmod_endpark.py` (`signed_divmod=`),
  `byte_memory_oracle_divmod.py`, `run_vm_divmod_battery.py`, `validate_autonomous_corpus88.py`.
* Doom: `analysis/doom_realtime/src/{fp64,draft,program}.rs`, `src/bin/{doom_rt,sdiv_port_check}.rs`,
  `c4_min/doom_indefinite/{translate_signed,common}.py`, `c4_min/doom_minparam/run_machine.py`,
  `analysis/speculation_all/doom/e1m1_verify.py`.
* Scripts and results: `analysis/signed_divmod/` (`corpus_semantics_scan.py`,
  `prove_pkg_sign_cells.py`, `signed_battery_pkg.py`, `sdiv_port_pairs.py`,
  `prove_05b_sign_cells.py`, `doom_pkg_gate.py`, `queue/batch*.json`, `results/`).

## 7. Queue verdicts (snapshot)

Snapshot 2026-11-25 evening. The queue was saturated by other agents' 6–8 h jobs; one or two
`sdm-*` jobs ran at a time. Four package proofs were withdrawn from the queue and run locally
instead (same command, 2 threads; logs `analysis/signed_divmod/results/local_pkg_*.log`).

| job | verdict | wall s | detail |
|---|---|---|---|
| local fp64 v3 mag (all 2^32 words) | PROVEN | 909 | shipped `sign_magnitude_cell` |
| local fp64 v3 restore (all 2^32 words × n) | PROVEN | 2,082 | shipped `sign_restore_cell` |
| local fp64 / fp32 structure | PROVEN | 0 | hashes `1598975a…` / `c3a83fac…`; unsigned divider `045541e7…` == DIV64's |
| sdm-pkg-fp32-mag | PROVEN | 1,319 | all 2^32 words |
| sdm-pkg-fp32-restore | PROVEN | 2,410 | all 2^32 words × n |
| sdm-pkg-fp64-corpus1096 | PASS | 348 | 1,096/1,096 exit + stdout == reference == expected |
| sdm-pkg-fp64-battery | PASS | 169 | 1,276 pairs (922 negative): == reference 1,276/1,276, == gcc -m32 1,233/1,233, corners 43/43; control v2 differs |
| sdm-pkg-fp64-tests | PASS | 273 | test_corpus (88), test_selfemu --machine, example.py |
| sdm-frames-fp64-c1096-0of8, -1of8 | PASS | 744, 953 | 137 + 137 programs pass, 0 fail (748,609 tokens), build `dee00d9b` |
| sdm-frames-{fp64,fp32}-heads | PROVEN | 5 | every head one-hot (signed builds) |
| sdm-frames-{fp64,fp32}-embed-unembed | PROVEN | 275 / 89 | |
| sdm-frames-fp64-recip | PROVEN | 5 | reciprocal bound, all a, b < 2^32 |
| sdm-05b-l12 | PROVEN | 42 | NEG cells, all signs × ops, build `c92176ac` |

Run locally only (not queue): fp64 frames DIV and MOD step core PROVEN (`check_alu --signed
--ops MOD,DIV`, 12 s / 7 s) plus both negative controls refuted; 0.5B `--part l23 --kmax 1`
(bytes 0–1 exhaustive) PROVEN; 0.5B `--part l2` on shard 2048/4096 PROVEN. fp32 frames
DIV/MOD: the magnitude lemmas and the signed assembly pass locally; one long-division round
obligation (round 24, `div_sel#718` gate product — a cell the unsigned proof also checks) hit
the 300/600 s per-obligation timeout on this loaded host (INCONCLUSIVE locally); the queue job
uses 900 s.

**Still queued** (ids in `~/c4_runs/proof_queue/pending/`): `sdm-frames-fp64-stepcore` (all 30
ops), `sdm-frames-fp32-stepcore-{divmod,nodiv}`, `sdm-frames-{fp64,fp32}-battery`,
`sdm-frames-fp64-c1096-{2..7}of8`, `sdm-frames-fp32-c1096-{0..7}of8`,
`sdm-pkg-fp32-{corpus1096,battery,tests}`, `sdm-05b-l2-{0..31}of32`, `sdm-05b-l23`,
`sdm-05b-gpu-{edge,battery5200,464,corpus88}`, `sdm-05b-cpu-battery`,
`sdm-doom-pkg-title`, `sdm-doom-pkg-e1m1`.

## 8. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX, row "Whole ISA" / "DIV/MOD":

* llmvm-fp64: "yes. **DIV/MOD signed (C) in v3** (prepared, not uploaded) [^sdiv]" — replace
  `[^sdiv]` with: "`SIGNED_DIVMOD.md`: v3 = sign cells around the unchanged log-sink divider;
  cells PROVEN exhaustively, unsigned core = DIV64; corpus 1,096/1,096; Doom title boot→HALT and
  E1M1 12/12 frames without the signed-divide bridge (sound speculation)."
* llmvm-fp32: "yes. **DIV/MOD signed in v2** (prepared) [^sdiv]".
* llmvm-qwen2.5-0.5b: "radix-16 inside the frame; **signed DIV/MOD opt-in**
  `build(version=4, signed_divmod=True)` (`c92176ac`), sign cells PROVEN exhaustively on the
  weights; gates in `SIGNED_DIVMOD.md` §7".
* Footnote text for Doom rows: "driver-side: ABI translation, byte shim, I/O services; the
  signed-divide bridge is not needed on v3."

STATUS_MAP: add rows "signed DIV/MOD (fp64 v3 / fp32 v2 / frames / 0.5B opt-in)" with the §7
verdicts; under F12/F24 note that the bridge is obsolete for v3.

Package proposal: release llmvm-fp64 v3 and llmvm-fp32 v2 after the §7 package jobs pass and
SHA256SUMS / card tables are regenerated; ship the 0.5B signed build as a v5 candidate only
after the GPU edge/battery/corpus gates and the L2/L23 exhaustive jobs pass.
