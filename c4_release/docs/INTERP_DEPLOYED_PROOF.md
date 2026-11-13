# INTERP_DEPLOYED_PROOF — W-A5: the wiring-composition proof for the DEPLOYED fp64-whole runtime

`analysis/interp_deployed/proof_deployed.py` (this doc +
`analysis/interp_deployed/results/deployed_proof.json` and
`deployed_proof_full.json` are its artifacts).  Subject: the DEPLOYED
fp64-whole runtime — `examples/clever_fp64_whole_runtime.py ::
Fp64WholeFullISAVM` — i.e. `FullISACleverVM` (fetch / one-hot decode /
40-way commit / I/O boundary, `examples/clever_vm_fullisa.py`) on
`CleverVM` (sequencer fabric, `examples/clever_vm_runtime.py`), with the
fp64 whole-value datapath swaps (§653 log-sink DIV/MOD, §593 direct MUL,
§593 bit-explosion bitwise, O(log U) sorted CAM) and the shared fp32 RoPE
READ head (`c4_min/nibble_io_position.py::_read_run_rope_sink`).

Whole-model U (W0, reproduced from the live census): core **444** at
default optimizer flags (**487** flag-off) + READ head **80** = **524
default / 567 pre-optimizer** — the INTERP_PROOF_COVERAGE A5 subject.

**Standard of proof** — identical to `docs/INTERP_PROOF.md`: mechanized
numerical proof (full-domain exhaustion + IEEE-754 representability/ulp
arithmetic + Z3 validity-by-unsat following `analysis/interp_z3.py`), NOT
a Lean formalization.  The transcendental boundary (σ/log/exp) carries
over unchanged: the only transcendental on this datapath is the §653
sink, whose deployed implementation is proven BIT-IDENTICAL to the
substrate's L9 subject (W2d) and re-exhausted itself (`--full`: all
2³²−1 divisors).

---

## 1. The composition map — shared cells vs new wiring

The deployed machine is WIRING over §-cells.  Three kinds of component:

**(a) Shared §-cells already proven in INTERP_PROOF** (cited, not
re-proven; where the deployed code is a different IMPLEMENTATION of the
same cell, the implementation is tied to the proven subject by
bit-identity or its own exhaustion):

| deployed path | substrate construction | INTERP_PROOF citation | tie-in here |
|---|---|---|---|
| `_divmod_candidates` → `reciprocal_logsink_batched` | §653 softmax1 log-sink reciprocal (`attn_sink`) | **L9** (all 2³² divisors, ε_r ≤ 2.11e−15) + **L10** margin | W2d: bit-identical outputs on every divisor checked + own ε_r sweep (`--full`: all 2³²−1) |
| `_bitwise_candidates` per-bit product (`silu(1e6·a)·b/1e6`, `C4_OPT_MUL_LEAN`; 2-node form flag-off) | §593 per-bit product | **L1** (silu exact linearity) + **L6** (pos+neg == product) | W2f: 2×2 exhaustion through the deployed code both flag states |
| `MulCell`/`AddSubCell`/`CmpCell` (the census's CELL forms, `examples/clever_fp64_blogspec_alu.py`) | §593 / §591 / §574 cells | **L1+L7** / **L1+L2+L3** / **L8** | cited for the cell forms; the RUNTIME paths use the leaner direct forms below |

**(b) Lean deployed forms of the same §-methods** (the runtime path is
arithmetically simpler than the cell — its proof is a *new* wiring
lemma, not a re-run of the cell lemma):

| deployed path | method | wiring lemma |
|---|---|---|
| ADD/SUB candidates (`fp_mask(u±v, 2³²)`) | §591 "direct thing" at whole-value width = plain fp64 add/sub + floor mask | **T2a** (Z3 IEEE: fpAdd/fpSub of 32-bit ints is exact) + **W2a** (fp_mask exhausted over ALL 3·2³² reachable integers) + **T1b** (Int model) |
| `_mul_candidate` → `mul_direct_halves` | §593 direct half-products (plain fp64 products, place-value combine) | **T1c** (Z3 Int: the decomposition ≡ A·B mod 2³²) + **W2c** (every half-product exact over ALL 2³² pairs per term; combine battery) + **T2b[8]** |
| `_shift_candidates` | §597 scale-by-2ⁿ + clamp(0,32) + §599 modulus-floor | **T1f** (33 pure-BV shift identities + Int↔BV bridges k≤7 + the wrap lemma) + **W2b** (fp_mask(v·2ᵏ) exhausted at wrap-critical k, theorem for the rest) |
| width-aware CMP (EQ/NE/LT/GT/LE/GE) | §574 sign read at whole-value width = the two's-complement where-fold + compare (in the base `CleverVM._step_candidates` since the W-A6 G3 fix; the former `Fp64WholeFullISAVM` override computing the same fold is deleted) | **T1g** (Z3: fold order == signed BV order, all 6) |

**(c) NEW wiring with no substrate counterpart**:

| component | treatment |
|---|---|
| dispatch: `CodeCAM.fetch`, `one_hot_opcode`, `commit_onehot` | **T1a** (Z3 one-hot select, all 40 lanes) + **W5** (exhaustive: all 40 op ids, all 40 one-hots, in/out-of-range PCs) |
| `SortedWholeCAMMemory` (O(log U) latest-wins CAM, lazy sort) | **T1i** (Z3 array latest-wins anchor) + **W4** (differential vs reverse-scan `DirectCAMMemory` vs dict, incl. the no-dirty-flag existing-key overwrite adversarial) |
| register file / sequencer arithmetic (IMM/LEA/PSH/LI/LC/SI/SC/JMP/BZ/BNZ/JSR/ENT/ADJ/LEV/HALT) | **T1h** (LC sign fold) + **W2a/T1b** (masks) + **W7** (fresh random-program per-step differential vs the reference oracle at 32-bit) + **W3** (all 40×7 candidate lanes finite — the NaN-poisoning guard for the one-hot mux) |
| DIV/MOD commit path (±1 corrector, `C4_OPT_MAGIC_FOLD` round, b=0 mask) | **T1d** (Z3: the deployed single-round stale-hi corrector is complete from q̂∈{q−1,q,q+1}) + **T1d-ovf** (int64 no-overflow) + **T1e** (Z3: fold's round lands in {q,q+1} given the W2d margin) + **T2c** (§555 magic floor, flag-off path) |
| READ head (fp32 RoPE sink: normal-softmax BOS sink + binary-distance RoPE + 8-bit band) | **W6** — exhaustive ∀-argument (below) |

## 2. The W-lemmas

**W0 — composition map (static).**  Census self-check passes (ALU 74
positions, whole unrolled 444 default / 487 flag-off); READ head U
measured from the deployed weight fill = 80 (W_q 32 + W_k 32 + W_v 8 +
W_o 8 at n_freqs 16); whole-model U 524 default / 567 pre-optimizer.
Optimizer flags recorded (`C4_OPT_MUL_LEAN` / `C4_OPT_MAGIC_FOLD` /
`C4_OPT_DROP_DECOR` all default-on; proofs are for the default state;
flag-OFF leans on the optdecomp P1/P2 exhaustion proofs + T2c).

**W1 — Z3 wiring lemmas** (validity by unsat): 134 lemmas, 133 proven.
The one open instance (recorded verbatim): `T2b fp64-mul-exact[16]`
(Z3's FP bit-blast budget) — superseded by **W2c**, which exhausts the
deployed 16-bit half-product over ALL 2³² pairs per term (a complete
proof, stronger than any sampled SMT instance).

**W2a — fp_mask, full domain.**  `fp_mask(x, 2³²) == x mod 2³²` for
EVERY integer x ∈ [−2³², 2³³) — all 3·2³² values the ADD/SUB/IMM/LEA/
PSH/LI/SI/JSR/ENT/bitwise/DIV-commit paths can carry (ADD sums < 2³³,
SUB differences > −2³²).  Why it is exact everywhere: x/2³² is dyadic
with ≤ 33 significant bits (representable → IEEE division returns it
exactly), `floor` of an exact integer is exact, 2³²·floor has ≤ 33
significant bits (representable → product exact), and the difference is
an exact integer < 2³² (representable → subtraction exact).  The
exhaustion confirms the implementation is that arithmetic.

**W2b — SHL-path masks.**  x = v·2ᵏ up to 2⁶⁴: scaling by a power of two
never rounds (mantissa unchanged; no overflow below 2¹⁰²⁴), so the same
exactness chain holds for every (v, k); exhausted over all v < 2²⁴ at
k ∈ {1, 31, 32} + 2¹⁸ random + edges per mid-k.

**W2c — MUL half-products, full exhaustion.**  Each of the three
half-product terms (`p_ll, p_lh, p_hl` — plain fp64 products of 16-bit
halves) is exact over ALL 2³² half pairs (product < 2³² < 2⁵³ → IEEE
multiply returns the exact product).  The combine `p_ll + (p_lh+p_hl)·2¹⁶`
is a sum of exact integers < 2⁵³ (representable → exact), and the
int64 fold + mask is exact integer arithmetic.  With **T1c** (the
decomposition ≡ A·B mod 2³², Z3) this proves MUL for all 2⁶⁴ pairs.

**W2d — §653 reciprocal on the deployed implementation.**  ε_r =
|r·b − 1| over ALL **4,294,967,295** divisors (the `--full` run; the
default run covers 2²⁴ + adversarial): **ε_r ≤ 2.109e−15** — the same
bound INTERP_PROOF's L9 measured for the substrate (2.11e−15) — plus
BIT-IDENTITY vs the substrate's `attn_sink` sinkval lane (L9's
subject) on every divisor checked (all of them in the default run,
2.68e8 of them in the full sweep): the deployed batched code is the
same op sequence, so L9's exhaustion transfers; the deployed function
is also swept itself.  Margin arithmetic (L10-style): |qf − a/b| ≤
2³²·(ε_r + 2⁻⁵³) = 9.5e−6 ≪ 0.25.

**W2e — divmod adversarial pairs.**  Exact quotients (a = k·b lanes),
small divisors, powers of two, byte boundaries: L-inf = 0.

**W2f — bit products + pow ladder.**  silu(1e6·b)·b/1e6 == b exactly
for b ∈ {0,1} (L1) in BOTH flag states; 2ᵏ exact for k = 0..32.

**W3 — per-op candidate differential (the deployed wiring).**  The
DEPLOYED `_step_candidates` (the real candidate producers under the
dispatch) probed batched at B = 2¹⁴ over 2²⁰ random + edge pairs per ALU
op vs the reference ALU semantics: L-inf = 0 on all 16 ALU ops
(ADD/SUB/MUL/DIV/MOD/AND/OR/XOR/SHL/SHR/EQ/NE/LT/GT/LE/GE, including
b=0 DIV/MOD → 0).  All 40×7 candidate lanes finite on every probed
state — the guard that the one-hot commit can never meet 0·∞ = NaN.

**W4 — CAM differential.**  `SortedWholeCAMMemory` vs the reverse-scan
`DirectCAMMemory` vs a plain dict on randomized write/read sequences
(latest-write-wins, ZFOD-0), including the ADVERSARIAL lazy-sort path:
write a NEW key → read (forces the sort) → re-write an EXISTING key
(no dirty flag — the sorted key index must remain valid because the key
SET is unchanged) → read the new value.  0 violations.  fp64
whole-value addresses round-trip exactly (all 32-bit ints < 2⁵³).

**W5 — dispatch exhaustion.**  Decode exactly-one-hot for all 40 op
ids; commit selects lane k for every one-hot k over extreme candidate
magnitudes (1e300); CodeCAM fetch exact for every in-range PC and
flagged for every out-of-range PC.

**W6 — the READ head (the one fp wiring component), a complete
∀-argument.**  The head: each buffered byte sits at RoPE distance o+1;
the query for offset o IS the byte's own row (W6c: q == k bitwise —
`F.linear` with the identical identity W_q/W_k), so the self-score is
the strict maximum and the BOS 0-logit sink absorbs the rest.  Cross
scores depend only on the distance difference Δ, so the margin analysis
is a FINITE object: W6a sweeps EVERY Δ ∈ 1..65536 at the deployed fp32
precision (host-fp64 cos/sin scalars, one fp32 rounding per lane,
40-lane dot) — the post-scale self-vs-cross gap is ≥ **7.5121** at the
worst Δ (710), over several query rows.  W6b: the aggregate leak
Σ_Δ e^−gap + e^−60 ≤ **6.51e−4** at the worst buffer length 65534 →
matched weight ≥ 0.99935; a value bit reads as
`x_own_bit + Σⱼ wⱼ·Vⱼ[bit]` — bit=0 ⇒ ≤ leak + fp32 slop
(65536·1.2e−7 ≈ 7.9e−3) < 0.5 and bit=1 ⇒ ≥ 1, decode margin ≥ 0.4915
≫ 0.  **Conclusion: byte-exact for EVERY buffer ≤ 65534 bytes (the
nf=16 sizing window) at the deployed fp32 head** — no sampling in the
select argument.  W6d batteries: fresh real-head reads (0 mismatches,
incl. ZFOD short-read) + fp64-head == fp32-head equality.

**W7 — whole-machine gates + a fresh random-program differential.**
Re-runs the existing byte-identity gates (full-ISA program, all-31-opcode
probes, 20k DIV battery, 39-op syscall program on the deployed machine —
all L-inf=0) and adds 25 FRESH random 32-bit programs (random op mixes
over the neural ops, random immediates incl. edge patterns): per-step
register trace + final memory L-inf = 0 vs `ref_state_trace_syscalls`,
plus a 10-program signed-CMP battery against the AUTHORITATIVE 32-bit
oracle `nibble_pure_forward_complete.ref_interpret` (bit-31 operands
built via SHL): AX byte-exact on every step.

*Finding recorded (oracle, not machine) — **FIXED**:* the differential
initially flagged 48 steps — root cause is a REFERENCE-ORACLE
divergence: `ref_state_trace_syscalls` ordered LT/GT/LE/GE **unsigned**
(its own 8-bit-slice convention, cf. the comment in `c4_min/isa.py ::
interpret`), while the c4 ISA, `ref_interpret`, and the machine's
width-aware CMP are **signed** two's-complement at 32 bits (now in the
base `CleverVM._step_candidates` — the W-A6 G3 fix; the per-subclass
override that used to carry it is deleted).  The oracle now folds at
the fixed 2^31 sign bit exactly like `ref_interpret` (W-A6 oracle fix,
commit `fb6859c0`; unchanged under the 8-bit fold), so the 4 ordering
CMPs are BACK IN W7's random mix, and the signed-CMP battery is now a
THREE-WAY per-step AX check — deployed machine vs `ref_interpret` vs
`ref_state_trace_syscalls` (`oracle_signed_violations: 0`); the signed
order is additionally verified candidate-level against the ISA
semantics (W3, L-inf=0).

## 3. The per-step induction (stated, not mechanized)

For every machine state with all registers exact integers in range and
every fetched (op, imm):

1. fetch returns code[PC] exactly, or flags out-of-range (**W5**);
2. decode is exactly-one-hot (**W5**/**T1a**);
3. every one of the 40 candidates is finite (**W3**) and the winning
   candidate equals the reference op semantics (**W2 + W3 + T1c/T1d/
   T1e/T1f/T1g/T1h** — every dispatch op covered);
4. the commit selects exactly the winner (**T1a/W5**);
5. the memory write/read is latest-wins/ZFOD exact (**W4/T1i**);
6. the next state's registers are again exact integers in range
   (**T2a + W2a/W2b**).

By induction on steps, the deployed machine's full trace equals the
reference oracle's for every program over the 31 neural ops.  This
composition is a standard induction argument over the per-step lemmas;
it is NOT mechanized here (no proof assistant) — the per-step lemmas
are the mechanized content.  W7's random-program differential exercises
the composition end-to-end on fresh programs.

## 4. Result table — op × {shared-cell lemma | wiring lemma | residual gap}

| op / fabric | shared-cell lemma (INTERP_PROOF) | wiring lemma (this artifact) | residual gap |
|---|---|---|---|
| ADD | §591 cell: L1, L2, L3 (census cell form) | W2a + T2a-add[32] + T1b + W3 + W7 | — |
| SUB | §591 cell: L1, L2, L11 | W2a + T2a-sub[8/12/16] + theorem + W3 + W7 | fpSub[32] SMT instance open (representability theorem + 2²⁰-pair differential) |
| MUL | §593 cell: L1, L7 | T1c + W2c (ALL 2³² pairs/term) + T2b[8] + W3 + W7 | T2b[16] SMT instance open — superseded by W2c's full exhaustion |
| DIV / MOD | §653: L9 (+W2d bit-identity & own sweep) + L10 margin | T1d + T1d-ovf + T1e + T2c (flag-off) + W2d/W2e + W3 + W7 | — |
| AND / OR / XOR | §593 per-bit: L1 + L6 | W2f (2×2, both flag states) + T1c recombine + W2a + W3 + W7 | — |
| SHL / SHR | §597 method (lean runtime form) | T1f (33 pure-BV + bridges k≤7 + wrap) + W2b + W3 + W7 | Int↔BV shl bridge k=8..32 open (definitional; pure-BV side closed) |
| EQ/NE/LT/GT/LE/GE | §574 cell: L8 | T1g + W3 + W7 | — |
| IMM / LEA / PSH / LI / LC / SI / SC | — | W2a + T1b + T1h + W3 + W7 | — |
| JMP / BZ / BNZ / HALT / NOP | — | T1a + W5 + W7 | — |
| JSR / ENT / ADJ / LEV (32-bit frame) | — | W2a + W7 (incl. full-width JSR ret-addr) | — |
| dispatch fabric (fetch/decode/commit) | — | T1a (40 lanes) + W5 | — |
| memory CAM | — | T1i + W4 | — |
| register file | — | T2a + W2a + W3 + W7 | — |
| READ head (stdin READ(0), fp32 RoPE sink) | — | W6 (exhaustive Δ sweep 1..65536 + leak bound 6.5e−4 + batteries) | buffers > 65534 bytes (n_freqs resizes; not swept) |
| OPEN / CLOS / PRTF + file READ | — | — | **battery-only**: §851 boundary (host FileRunner/tool-calls); gates = 39-op syscall program + coreutils echo/sort/wc/seq vs gcc |
| MALC / FREE / MSET / MCMP | — | executed body = base ops (covered by §3) | **battery-only**: compile-time inlining (LibSubroutineLinker label re-basing) ≡ reference intrinsics, gated by the 39-op program + coreutils |

## 5. Honest bottom line

* **Closes ∀ (mechanized numerical standard):** the 31 neural ops'
  per-step semantics over all operand values (Z3 + full-domain
  exhaustion + IEEE representability), the dispatch/commit/CAM fabric,
  and the READ head's select+decode for every buffer ≤ 65534 bytes.
  Whole-machine byte-exactness for the 31-op core then follows by the
  (stated, not mechanized) step induction; every gate + 25 fresh random
  programs instantiate it.
* **Does not close:** (1) the 4 cross-boundary I/O syscalls — host
  semantics by construction, evidence = the syscall gate re-run here +
  the coreutils-vs-gcc tables (docs/FP32_ROPE_HEAD_REPORT.md §(b)); (2)
  the lib-subroutine lowering equivalence — compile-time label
  arithmetic, same gates; (3) the induction itself in a proof
  assistant; (4) three Z3 instances left open where a stronger
  instrument in this same artifact covers the claim (T2b[16] ⊂ W2c
  exhaustion; T2a-sub[32] at 8/12/16 + theorem; shl Int↔BV bridge k≥8,
  definitional).  (5) READ-head buffers beyond the nf=16 window
  (≤ 65534 bytes) — the prior 20K-byte battery and the doc's 1..20,000
  sweep are the evidence; a per-nf sweep would extend W6 mechanically.
* **Flag dependence:** proofs are for the DEFAULT optimizer state
  (all three `C4_OPT_*` on).  Flag-OFF branches rest on the optdecomp
  P1/P2 exhaustion proofs (cited) + T2c re-proven here for the
  flag-OFF magic floor.

## Reproduce

```bash
cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_deployed/proof_deployed.py          # 18 min measured (RSS 3.3 GB)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_deployed/proof_deployed.py --full   # 39 min measured (the §653 sweep over ALL 2^32-1 divisors; RSS 3.4 GB)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_deployed/proof_deployed.py --quick  # smoke (~4 min)
```

Artifacts: `analysis/interp_deployed/results/deployed_proof.json`,
`analysis/interp_deployed/results/deployed_proof_full.json`
(`torch 2.10.0+cu128`, `z3 5.4.1`, CPU-only, `PYTHONHASHSEED=0`).
