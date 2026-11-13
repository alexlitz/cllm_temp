# INTERP_ORACLE_PROOF — W-O: the oracle-trustworthiness foundation layer

`analysis/interp_oracle/proof_oracles.py` (this doc +
`analysis/interp_oracle/results/oracle_proof.json` — post-fix — and
`oracle_proof_prefix.json` — the pre-fix baseline — are its artifacts).

**Why this layer exists.**  Every proof in the INTERP campaign
(`docs/INTERP_PROOF_COVERAGE.md` A1–A9, W-T, W-D) is stated RELATIVE to a
reference oracle (`ref_interpret`, `ref_state_trace_syscalls`,
`ref_trace_compiler_abi`, `native_c4`, gcc-native, …).  Two oracle forks
already surfaced *through* the proofs: the `ref_state_trace_syscalls`
unsigned-CMP fork (fixed in `fb6859c0`, the W7 finding) and FX-2's flag of a
third latent instance in `examples/coreutils_on_minflop_cpu.py::
ref_trace_compiler_abi`.  Until W-O the oracles themselves had never been
cross-verified as a population — a wrong oracle would make every "✅ == ref"
row in the campaign vacuous.  W-O closes that: an inventory of every oracle
implementation, a cross-differential over the whole ISA on the semantic fork
classes the campaign found (sign-crossing CMP pairs, SHR v<0 with counts in
[0,64), shift counts ≥ 32 and ≥ 2^16, JSR past 256 instructions, wide
IMM/LEA, signed-char LC, sign-class DIV/MOD), with gcc `-m32 -std=c90`
native as ground truth wherever C90 defines the result, the c4 C reference
where present, and BOTH deployed example machines as the ISA anchor's
tie-in.  Every divergence is witnessed verbatim; the compute-path forks are
FIXED (matching the ISA); the documented family differences are reported,
never silently thresholded.

**Standard of proof** — identical to `docs/INTERP_PROOF.md`: exhaustive
enumeration of every ENUMERABLE fork domain + stated-N seeded dense samples
for the rest + verbatim witnesses.  "Never weaken": a divergence is either
fixed (compute-path, matching the ISA) or reported with a witness.

---

## 1. The oracle inventory

Width semantics per oracle.  "CMP" = LT/GT/LE/GE signedness at 32 bits,
"SHR" = sign-fill of the popped operand, "count" = SHL/SHR shift-count
convention, "JSR" = stored return-address width, "DIV/MOD" = division
convention, "LC" = signed-char load, "bitwise" = AND/OR/XOR value width,
"IMM/LEA" = immediate/address-arithmetic width.  ⚠ = a fork W-O found
(pre-fix); ✅ = ISA-conformant (post-fix where a fix landed); 8-bit = the
width-correct byte-machine convention.

| # | oracle | location | CMP | SHR | count | JSR | DIV/MOD | LC | bitwise | IMM/LEA | exercised by (gates) |
|---|--------|----------|-----|-----|-------|-----|---------|----|---------|---------|----------------------|
| 1 | `isa.interpret` (8-bit) | `c4_min/isa.py::interpret` | 8-bit unsigned (width; the signed fold at the fixed 2³¹ bit is the identity below 2³¹) | ✅ arith @8 | ✅ as-is | — (no call ops) | ✅ unsigned floor, b0→0 | 8-bit (width) | 8-bit (width) | 8-bit (width) | byte-frame corpus (`verify_unified`, `codegen_fuse`, `test_dcam_emit`, `shifter_bakeoff` smoke) |
| 2 | `ref_interpret mask=0xFF` | `c4_min/nibble_pure_forward_complete.py` | 8-bit unsigned (width) | ✅ arith @8 | ✅ as-is | 8-bit (width) | ✅ unsigned floor | 8-bit | 8-bit (width) | 8-bit (width) | the byte-frame golden corpus (`run_edge_ops` byte cases, kbatch self-forwards) |
| 3 | `ref_interpret mask=0xFFFFFFFF` — "the AUTHORITATIVE 32-bit oracle" (W7) | same | ✅ signed @bit31 | ✅ arith | ✅ as-is | ⚠→✅ was `&0xFF` (forks ≥256 instrs) | ✅ unsigned floor, b0→0 | byte-mem (see §8) | ⚠→✅ was hardcoded `&0xFF` | ⚠→✅ was hardcoded `&0xFF` | `run_edge_ops` (M32 golden), `shifter_bakeoff`, W7 signed-CMP battery (`analysis/interp_deployed`), `verify_word32_vm` claim (A), transpiler batteries (informational) |
| 4 | `ref_interpret_words` | `c4_min/nibble_runtime.py` | ⚠→✅ LT was plain unsigned | — (no SHL/SHR) | — | — (no call ops) | — (not implemented) | ⚠→✅ was unsigned | — | ✅ full width | the MALC/FREE/MSET/MCMP intrinsic-equivalence diff (`test_nibble_runtime`, `audit_matrix`) |
| 5 | `ref_interpret_word32` | `c4_min/selfhost/word32_draft_vm.py` | ✅ signed | ⚠→✅ was LOGICAL | ⚠→✅ was `&31` | ✅ full width | ⚠→✅ was C-trunc signed | ⚠→✅ was unsigned | ✅ 32-bit | ✅ full width | the selfhost grounding gates (`verify_word32_vm`, `test_word32_self_emulation`, `ground_true_self_emulation`, `validate_real_scale_word32`) |
| 6 | `ref_state_trace_full` (8-bit) | `examples/clever_vm_fullisa.py` | 8-bit unsigned (width) | ✅ arith @8 | ✅ as-is | 8-bit (width) | ✅ floor | ✅ signed @width | 8-bit (width) | 8-bit (width) | the Phase-1 full-ISA program gate |
| 7 | `ref_state_trace_syscalls` | same | ✅ signed (fb6859c0) | ✅ arith | ✅ as-is | ✅ full width | ✅ unsigned floor, b0→0 | ✅ signed | ✅ @width | ✅ @width | W-A5/W7 (`analysis/interp_deployed/proof_deployed.py`), the syscall-program + coreutil machine gates |
| 8 | `ref_trace_compiler_abi` | `examples/coreutils_on_minflop_cpu.py` | ✅ signed (landed signed in this lineage; see §2) | ✅ arith | ⚠→✅ was `&31` | ✅ full width | ✅ unsigned floor, b0→0 | ✅ signed | ✅ @width | ✅ @width | THE min-flop coreutils gate (12 utils, limb VM vs ref vs gcc) |
| 9 | `ref_traced` | `analysis/decompiler/_trace_ref.py` | ✅ signed | ✅ arith | ⚠→✅ was `&31` | ✅ full width | ✅ unsigned floor, b0→0 | ✅ signed | ✅ @width | ✅ @width | decompiler round-trip checker (`analysis/decompiler/checker.py`, `roundtrip.py`) |
| 10 | `ref_alu32` | `analysis/interp_hypothesis_test.py` | ✅ signed | ✅ arith | documented domain: imm ∈ [0,31] | — | ✅ unsigned floor (domain b ≥ 1) | — | — | — | the Hypothesis ALU suite (9/9, coverage §D) |
| 11 | `native_c4.run` | `id_port/c90_e2e/native_c4.py` | ✅ signed | ✅ arith | ✅ as-is | ✅ full width | **C-trunc signed** (documented c4.c/C semantics — see §8) | ✅ signed | ✅ 32-bit | byte-offset LEA (SCALE=1, CELL=8 — its documented c4 ABI) | the transpiler batteries (`run_battery_ext/flash`, hardened passrate, ctorture32 master) |
| 12 | `c4vm32` | `c4_doom/id_port/c4vm32.py` (OUT of repo) | ✅ signed | ✅ arith | **`&31`** (gcc/i386 convention — see §8) | ✅ full width (byte-scaled PC) | **C-trunc signed** (documented) | ✅ signed | ✅ 32-bit | byte-offset LEA | the Doom title/port runs; the value-semantics sibling of the transpiler's `c4vm32u` (§8: ABSENT) |
| 13 | `pf_speculative` draft (`C4_SHIFT32=1`) | `c4_min/pf_speculative.py` | ✅ signed (`C4_DRAFT_CMP32`) | ✅ arith | ⚠→✅ was `&31` | ✅ full width | ✅ unsigned floor | ✅ signed | 8-bit floor / 32-bit gated | ✅ full width | the speculative fast-path drafts + doom fixedpoint + the #829 pow2 reduction |
| 14 | `coreutil_driver` ref32 | `c4_min/coreutil_driver.py` | ✅ signed | ✅ arith | ⚠→✅ was `&31` | ✅ full width | ✅ unsigned floor | ✅ signed | ✅ 32-bit | ✅ full width | `run_coreutil` (the genuine-transformer coreutil driver) |
| 15 | **gcc `-m32 -std=c90 -O0` (i386)** | ground truth | ✅ signed | ✅ arith (sar) | `&31` (i386 hw; C90 UB at ≥ width) | n/a | C-trunc signed; b=0 / INT_MIN÷−1 = SIGFPE | ✅ signed char (x86) | ✅ 32-bit | ✅ 32-bit | every gcc-TV table in the campaign |
| 16 | `old/c4_original.c` | repo `old/` (64-bit: `#define int long long`) | ✅ signed @64 | ✅ arith @64 | unmasked (host gcc x86-64: `&63`) | n/a (its own compiled code) | C-trunc signed @64 (INT_MIN/−1 wraps, no trap) | ✅ | @64 | @64 | the historical c4 reference; batched straight-line oracle here |
| 17 | `c4vm32u` (the 281/281 machine's VM) | `c4_doom/id_port/c4vm32u.py` | **ABSENT** from every accessible tree (the `/tmp/wt_c90_*` worktrees are gone) — a W-O recorded reproducibility gap; its STRIDE=4 value semantics are covered by `c4vm32` (#12) | | | | | | | | `id_port/c90_e2e/transpiler_harness32.py` (W-T's 281/281 + TV gate) |

Supporting rows (no differential; static): `nibble_exact_steps.ref_interpret_exact` /
`nibble_mem_operand.ref_interpret_mac` (flag-gated C4_EXACT_STEPS variants, default
off), `clever_vm_runtime.ref_state_trace` (Phase-1 8-bit, no ALU family),
`measure_doom_fixedpoint` / `measure_incremental_speculative` / `doom_nameeq_work/*`
(measurement mirrors of the c4vm32 family — doom-domain shift counts < 32).

## 2. The FX-2 disposition (the third-instance flag)

FX-2 flagged "`ref_trace_compiler_abi`, mask=0xFFFFFFFF with plain unsigned CMP at
~line 325, no gate exercising its sign-crossing path".  Empirically (this tree AND
the parent `minflop-canonical` checkout): the CMP block at those lines is **signed
two's-complement already** (`git blame` → the Route-A assembly commit `1063407d`;
the fb6859c0 series' alignment evidently landed in this lineage pre-assembly).
The LATENT fork in that exact function was instead the **SHL/SHR shift-count
mask** at lines 319/324: `(v << (ax & 31))` — forking from BOTH deployed
machines (which take the count AS-IS and collapse at ≥ 32) on every count ≥ 32,
e.g. `SHL(5, 32) = 5` vs the machine's `0`, `SHL(v, 0x10000) = v` vs `0`
(the limb machine's G2 fix domain).  W-O fixes it (§5) and the sign-crossing
CMP paths are now gate-exercised (§4's `cmp_signcross` classes run the
compiler-ABI trace itself; the coreutils gate re-run covers the function
end-to-end).

## 3. Method — programs, ground truth, exhaustion

**Uniform programs.**  Every ALU case is one program:
`build_const(a); PSH; build_const(b); OP; HALT` (a = popped operand, b = AX),
where `build_const` composes 32-bit constants byte-wise MSB-first via
`PSH; IMM 8; SHL` / `PSH; IMM byte; ADD` — ADD, not OR, because
`ref_interpret` keeps its bitwise family at the 8-bit fold (a fork in itself,
§4) and ADD is mask-aware in every oracle.  The same program runs unchanged on
every oracle, gcc, and both machines.  Structural classes: JSR-return-width
(filler + `JSR` with the sentinel written ONLY at the correct return slot, so a
wrapped-return loop can never fake a pass), IMM width, LEA wrap (delta
`(bp+4k) mod width`), LC signed char (self-seeded via `SC`).

**ISA anchor.**  `isa_anchor(op, a, b, mask)` mirrors the deployed machines'
`_step_candidates` exactly: signed CMP fold at the FIXED 2³¹ bit; SHR
arithmetic at the width's sign bit; shift count AS-IS with collapse at the
width (SHL→0, SHR→sign-fill; ≥ 2ⁿ counts included, the limb machine's G2
fold); DIV/MOD unsigned floor with b=0→0; LC signed char; JSR ret at register
width.  The anchor is TIED to the real datapaths by the machine spot-check:
the same fork-class programs run through `Fp64WholeFullISAVM` (fp64 whole) and
`Fp32LimbFullISAVM` (the min-flop limb cell), CPU, B=1 — **54 class-rows,
3,084 cases, 0 divergences from the anchor** (pre-fix run; the oracles forked,
the machines did not).  The 1096-layer full VM model is never loaded.

**gcc ground truth.**  One batched C file per (class, op): `volatile` operand
arrays, `-O0` so the i386 units execute at runtime, one `%d` per case.
C-definedness: on shift counts ≥ width, DIV/MOD by zero, and INT_MIN/−1, C90
is UB (gcc's executed i386 artifact is recorded but agreement is not required
there — the ISA's own definition governs; every such class is listed in §8).

**c4 C reference.**  `old/c4_original.c` compiled natively
(`gcc -w -static-libgcc`; it is a 64-bit `#define int long long` VM), run on
straight-line literal programs.  Its 64-bit width itself decides some classes
(shift-count `&63`, INT_MIN/−1 wrapping instead of trapping) — recorded as
the documented c4-width semantic.

**Domains.**  Exhausted: CMP over the 46-value sign-edge cross product
(2,116 pairs/op) × 6 ops; SHR/SHL on 16 negative sign-edge values × counts
[0,64); non-negative SHR control × counts [0,64); shift counts over
{0..35, 40, 48, 63, 64, 65, 127, 128, 255, 256, 65534..65537, 65568, 65569,
131072, 2²⁰} × 10 values × {SHL, SHR}; DIV/MOD over the 21-value sign-edge
cross product (b ≠ 0) + the b=0 row; LC over all 256 bytes; JSR over
{4..8, 254..258, 300, 511, 512, 1023, 1024, 4095, 4096}; IMM over 8 width
edges; LEA over 6 wrap edges.  Dense-sampled (seeded `Random(0xC0FFEE)`,
N stated per class in the JSON): CMP quadrants N=1,500/op; ALU wrap control
N=1,500/op + the 18×18 edge product.  Machine rows are stride-sampled at
≤ 60/class (N recorded per row).

## 4. Pre-fix differential — the forks, verbatim

Full per-class tables: `results/oracle_proof_prefix.json` (`classes[*]` per
oracle per case; `structural.*`; witnesses embedded).  Headline counts
(`bad` = disagreements with the ISA anchor):

| class | forked oracles (bad/ok) | verbatim witness |
|---|---|---|
| `shr_neg_counts_exh` (v<0, k∈[0,64)) | `word32_draft_vm` 1007/17; `ref_trace_compiler_abi` 369/655; `_trace_ref.ref_traced` 369/655; `c4vm32` 369/655 | `word32 SHR(0x80000000, 1)`: logical shift gives `0x40000000`, ISA/gcc/machines give `0xC0000000`; the `&31` trio gives `SHR(0x80000000, 32) = 0x80000000` vs the anchor's sign-fill `0xFFFFFFFF` |
| `shl_neg_counts_exh` / `shr_pos_counts_ctrl` / `shift_count_edges` | same four oracles | `SHL(5, 0x20) = 0x5` (`&31` → shift by 0) vs anchor `0x0`; `SHL(1, 0x10000) = 0x1` vs `0x0` — the exact "shift counts ≥ 2^16" class |
| `divmod_sign_exh` (b≠0) | `word32_draft_vm` 129/312; `native_c4` 129/312; `c4vm32` 129/312 (all THREE match gcc's C-trunc — the documented ISA-vs-C gap, §8; only `word32_draft_vm` mis-claimed ISA semantics) | `DIV(0x1, 0xFFFFFFFF)`: C-trunc `0xFFFFFFFF` (−1) vs the ISA's unsigned floor `0x0`; `MOD(0x1, 0xFFFFFFFF)`: `0x0` vs `0x1` |
| `divmod_bzero` | none (all oracles already 0 — the ISA extension) | gcc: SIGFPE (excluded from the gcc binary; recorded) |
| `alu_wrap_dense` AND/OR/XOR | `ref_interpret mask=0xFFFFFFFF` 1553/1743/1734 (8-bit hardcoded bitwise at the 32-bit width; also diverges from gcc AND from the 32-bit machines) | `AND(0x9F8E429A, 0x235A3598)` = `0x98` (byte) vs `0x030A0098` |
| `cmp_signcross` (exh + dense, 6 ops) | **none** — every oracle's CMP is signed at 32 bits post-fb6859c0-lineage | (the FX-2 CMP claim; see §2) |
| structural `jsr_retaddr_width` | `ref_interpret mask=0xFFFFFFFF` 11/17 (v2 probe; the v1 probe false-passed — note in the JSON) | `n_filler=255`: got AX=`0x11` (wrapped-return loop) vs want `0x5a`; the fork begins exactly at JSR slot 255 (ret 256 → `0x00`) — the ">256 instructions" class |
| structural `imm_width` / `lea_wrap` | `ref_interpret mask=0xFFFFFFFF` 7/8 and 3/6 | `IMM 0x100` → `0x0` (was `& 0xFF`); `LEA 1` delta `0xFFFFFF04` (wrap at the byte, not the width) |
| structural `lc_signed_exh` | `ref_interpret_words` 128/256; `word32_draft_vm` 128/256 | `LC(byte 0x80)` → `0x80` (unsigned) vs the ISA/machines/gcc `0xFFFFFF80` |
| structural `rt_words_lt_direct` | `ref_interpret_words` 6/6 | `LT(0x80000000, 1)` → `0` (unsigned) vs the ISA's `1` |

**Machine spot-check (pre-fix, same run): all clean** — both deployed
machines agree with the anchor on every fork case; every divergence above is
oracle-side, not machine-side.

## 5. The fixes (compute-path only; zero weight/state_dict changes)

1. **`examples/coreutils_on_minflop_cpu.py::ref_trace_compiler_abi`** (the
   task-named file): SHL/SHR count taken AS-IS with the ≥ 32 collapse (was
   `ax & 31`).  CMP was already signed (§2).
2. **`analysis/decompiler/_trace_ref.py::ref_traced`** (the declared fork of
   the above): same shift-count fix.
3. **`c4_min/nibble_pure_forward_complete.py::ref_interpret`**: IMM, LEA,
   AND/OR/XOR, and the JSR return address masked at the VALUE WIDTH
   (`& mask`) instead of hardcoded `& 0xFF` — byte-identical at
   `mask=0xFF` (the whole byte-frame corpus), correct at 0xFFFFFFFF.
4. **`c4_min/nibble_runtime.py::ref_interpret_words`**: LT signed fold at
   bit 31 (was plain unsigned); LC signed-char (was unsigned).
5. **`c4_min/selfhost/word32_draft_vm.py::ref_interpret_word32`**: SHR
   arithmetic + collapse (was logical); SHL count collapse (was `&31`);
   DIV/MOD unsigned floor b0→0 (was C-trunc signed — its own module
   docstring already claimed unsigned); LC signed char; SC byte store.
6. **`c4_min/pf_speculative.py`** (`C4_SHIFT32=1` draft) and
   **`c4_min/coreutil_driver.py::ref32`**: shift-count collapse (was `&31`),
   matching the model's own tight shifter (`shifter_bakeoff.ref_shift32`)
   and both machines.

## 6. Post-fix differential + gates

**Post-fix matrix** (anchor = the deployed-machine semantics; `pre`/`post` =
anchor divergences before/after §5; `ok` = agreeing cases run; `skip` = cases
the oracle cannot represent — no SHL/no call ops in the partial oracles, >0xFF
operands for the 8-bit width machines; full per-case tables in the JSONs).
gcc ok/bad is over C-DEFINED cases: the residual `bad` column is EXACTLY the
two documented non-oracle differences — (i) the ISA's unsigned-floor DIV/MOD on
negative operands vs C's signed trunc (a deliberate ISA semantic: the MACHINES
disagree with gcc on the same 66+58 cases/op; `native_c4`/`c4vm32`, which
implement C semantics, have gcc-bad = 0), and (ii) 8-bit-width artifacts (an
8-bit VM's ADD(1,0xFF)=0 vs the 32-bit C 0x100 — width, not semantics).

| oracle | pre | post | ok | skip | gcc ok/bad |
|---|---|---|---|---|---|
| `isa.interpret` (8-bit) | 0 | 0 | 2,098 | 33,878 | 1,671/225 (width) |
| `ref_interpret mask=0xFF` | 0 | 0 | 2,098 | 33,878 | 1,671/225 (width) |
| `ref_interpret mask=0xFFFFFFFF` | **5,030** | **0** | 35,976 | 0 | 34,055/241 (DIV/MOD gap) |
| `nibble_runtime.ref_interpret_words` | 0 | 0 | 387 | 35,589 | 387/0 |
| `word32_draft_vm.ref_interpret_word32` | **2,109** | **0** | 35,976 | 0 | 34,055/241 (gap) |
| `ref_state_trace_full` (8-bit) | 0 | 0 | 2,098 | 33,878 | 1,671/225 (width) |
| `ref_state_trace_syscalls` | 0 | 0 | 35,976 | 0 | 34,055/241 (gap) |
| `ref_trace_compiler_abi` | **1,112** | **0** | 35,976 | 0 | 34,055/241 (gap) |
| `decompiler._trace_ref.ref_traced` | **1,112** | **0** | 35,976 | 0 | 34,055/241 (gap) |
| `id_port.native_c4.run` (c4/C family) | 243 | 243* | 35,733 | 0 | 34,296/0 |
| `interp_hypothesis_test.ref_alu32` | 0 | 0 | 20,554 | 15,422 | 20,311/241 (gap; documented shift domain) |
| `c4vm32` (c4/C family, out-of-repo) | 1,355 | 1,355* | 34,621 | 0 | 34,296/0 |
| machine `Fp64WholeFullISAVM` (CPU B=1) | 0 | 0 | 1,542 | 0 | 1,352/22 (gap) |
| machine `Fp32LimbFullISAVM` (CPU B=1) | 0 | 0 | 1,542 | 0 | 1,352/22 (gap) |
| structural (JSR/IMM/LEA/LC/LT) | pf32 10+11†, words 134, word32 128 | **0** | — | — | — |

\* the c4/C-family references keep their DOCUMENTED c4.c/C semantics (signed
trunc DIV/MOD; c4vm32's i386 `&31` shift count) — they agree with gcc on
EVERY C-defined case (0 gcc-bad); their anchor divergence is the recorded
family difference, not an oracle fault (their own batteries are gcc-TV gates).
† pf32's structural pre-fix total = 10 (IMM 7 + LEA 3, in-run) + 11 (JSR,
jsr-v2 probe against the HEAD module — see the JSON's `_jsr_probe_note`).

**Verdict: post-fix, EVERY ISA-family oracle agrees with the anchor (and
therefore with each other and with both deployed machines) on all 35,976 ALU
cases + 287 structural cases per oracle; the only remaining divergences are
the two documented c4/C-family references and the documented ISA-vs-C
classes.**

**Machine spot-check (both runs):** 54 class-rows, 3,084 cases, 0 anchor
divergences for BOTH `Fp64WholeFullISAVM` and `Fp32LimbFullISAVM` — the
anchor is the machines; every pre-fix divergence above was oracle-side.

**Gates re-run (no gate depended on any forked behavior):**

| gate | exercises | pre-fix | post-fix |
|---|---|---|---|
| `examples/coreutils_on_minflop_cpu.py` (12 utils, limb VM vs `ref_trace_compiler_abi` vs gcc) | #8 (+ the machine) | 12/12 byte-exact | **12/12 byte-exact, per-util verdicts + step counts IDENTICAL** |
| `c4_min/run_edge_ops.py --no-neural` (golden = `ref_interpret` @ M32) | #3 | 67/67 golden | **67/67 golden** |
| `python -m c4_min.selfhost.verify_word32_vm` (claims A/B/C) | #3 + #5 | PASS | **PASS** |
| `python -m c4_min.selfhost.test_word32_self_emulation` | #5 | rc 0 | **rc 0** |
| `c4_min/test_nibble_runtime.py` | #4 | 10/10 | **10/10** |
| `analysis/interp_deployed/proof_deployed.py --quick` (W7: three-way signed-CMP battery + fresh random programs) | #3, #7, machine | (documented PASS) | **PASS — W7 `oracle_signed_violations: 0`, `signed_cmp_violations: 0`, `random_step_violations: 0`; W1 133/134 Z3 (the 1 recorded instance unchanged)** |
| pf_speculative draft (`C4_SHIFT32=1`) targeted fork-class probe | #13 | (fork) | **SHL(5,32)=0, SHL(1,0x10000)=0, SHR(0x80000000,33)=0xFFFFFFFF — anchor-exact** |
| `c4_min/coreutil_driver.py` | #14 | — | no `<<`/`>>` in any `examples/coreutils/*.c` source (the fix is inert on its own workload; identical arithmetic for counts < 32) |

## 7. Honest gaps (reported, not fixed)

1. **`c4vm32u` is ABSENT from every accessible tree** (the W-T 281/281
   harness imports it from `/tmp/wt_c90_doom_mine/id_port/c4vm32u.py`, and
   those worktrees are gone).  Its STRIDE=4 value semantics are believed
   identical to `c4vm32` (STRIDE=8) — only the ABI stride differs — but the
   actual file cannot be re-run; W-T's committed TV evidence predates this.
   Reproducibility gap, recorded.
2. **ISA-vs-C on negative DIV/MOD (C-defined)**: the ISA/machines compute
   UNSIGNED floor (`DIV(0x1, 0xFFFFFFFF) = 0`, `MOD = 1`); gcc/C compute
   signed trunc (`0xFFFFFFFF`, `0`).  The oracles are now internally
   consistent; the difference is the ISA's own documented convention
   (`isa.py` / ISA_SPEC 4.2).  Any C program compiled onto the machine that
   divides negatives would diverge from gcc — a machine-level C-conformance
   boundary, out of W-O scope, now precisely measured (66+58 sign-edge
   cases/op).
3. **C90-UB classes** (recorded, agreement not required): shift count ≥ 32
   (ISA collapses to 0/sign-fill; gcc-i386 masks `&31`; c4_original@64-bit
   masks `&63`), DIV/MOD by zero (ISA: 0; C: SIGFPE), INT_MIN/−1 (ISA: wraps;
   C: SIGFPE; c4_original@64: wraps).  All three conventions are witnessed
   verbatim in the JSONs.
4. **`ref_interpret` @32-bit keeps its BYTE-MEMORY contract** (LI/SI/LC/SC
   and the stack are `& 0xFF`-wide cells even at `mask=0xFFFFFFFF`): that is
   the documented 8-bit-frame data model its proofs rely on
   (`verify_word32_vm` claim B depends on the truncation) — an op-level
   oracle, NOT a full 32-bit program VM (which is what `native_c4`'s
   docstring already says).  Not a fork; a scope statement.
5. **c4/C-family references keep c4.c semantics** (`native_c4`, `c4vm32`,
   `old/c4_original.c`): signed-trunc DIV/MOD, c4_original's 64-bit width
   (`#define int long long` — its shift counts fold `&63`, INT_MIN/−1 wraps).
   They are the right oracles for gcc-TV batteries (gcc-bad = 0) and the
   wrong ones for machine-TV — the inventory row says which is which.
6. **`c4vm32` lives outside the repo** (`c4_doom` is not in git); the harness
   takes it via `--c4vm32-path` and SKIPs (recorded) when absent.
7. **8-bit oracles are width machines**: JSR ret beyond 0xFF and CMP order at
   the 8-bit fold are WIDTH semantics (the signed fold at the fixed 2³¹ bit
   is the identity there); their rows are judged against the width-parameterized
   anchor and the >0xFF domain is skip-counted, not silently dropped.

**Fix list (files, this commit):** `examples/coreutils_on_minflop_cpu.py`,
`analysis/decompiler/_trace_ref.py`, `c4_min/nibble_pure_forward_complete.py`,
`c4_min/nibble_runtime.py`, `c4_min/selfhost/word32_draft_vm.py`,
`c4_min/pf_speculative.py`, `c4_min/coreutil_driver.py` — all compute-path
interpreter/oracle code; **zero weight/state_dict changes** (tooling + oracle
files only, none on any model build path; the golden hash is untouched by
construction).

## Reproduce

```bash
cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_oracle/proof_oracles.py
#   ~31 min measured (CPU-only; gcc -m32 + the c4 reference + 11 Python
#   oracles + both example machines), RSS ~1.5 GB
# ... --quick        # smoke (~3 min, no machines with --no-machines)
# pre-fix baseline (this commit's parent state): checkout the parent of the
#   fix commit, run the same command with --out .../oracle_proof_prefix.json
```
