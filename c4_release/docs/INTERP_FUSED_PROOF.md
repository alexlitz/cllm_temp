# INTERP_FUSED_PROOF — W-F: fused-kernel faithfulness (the two GPU-fused cells, the sorted-KV fast read, the gather megakernel)

`analysis/interp_fused/` (this doc + the three result JSONs are its artifacts):

| artifact | subject | results |
|---|---|---|
| `proof_fused_cells.py` | `Fp64FusedVerifyCell` (examples/coreutils_fp64_gpu_fused.py) + `FusedVerifyCell` (examples/coreutils_minflop_gpu_fused.py) | `results/proof_fused_cells.json` |
| `proof_sorted_kv.py` | the honest sorted-searchsorted KV read (LEVER S) | `results/proof_sorted_kv.json` |
| `proof_gather_ffn.py` | the gather/nnz FFN kernels (COO + fused Triton + megakernel) | `results/proof_gather_ffn.json` |

**Standard of proof** — identical to `docs/INTERP_PROOF.md` /
`INTERP_DEPLOYED_PROOF.md` / `INTERP_FP32LIMB_PROOF.md`: mechanized numerical
proof (bitwise differentials over the parents' proven component domains +
full-domain exhaustion where enumerable + Z3 validity-by-UNSAT + margin
arithmetic), not a Lean formalization.  The parents' proven lemmas define the
domains: W2a-W3/W4/W5/W2d for the fp64 parent, L0-L14 for the fp32-limb
parent, section-B/MO for the CAM select.  The transcendental boundary carries
over; every GPU claim names its measured libdevice dependence.  `examples/` is
imported, never modified (flags via env only).  The 1096-layer VM is never
loaded.  GPU: one idle RTX A5000 (CUDA_VISIBLE_DEVICES=1), `torch
2.10.0+cu128`, triton 3.6.0, z3 5.4.1.

---

## 1. The composition map — what each fusion replaces (F0)

`Fp64FusedVerifyCell` (fp64 whole-value, parent `Fp64WholeFullISAVM`):

| replaced parent component | fused replacement | proof here |
|---|---|---|
| serial per-step python loop | K-batched `verify_batch` = the parent's own fetch → `one_hot_opcode` → the parent's `_step_candidates` → the parent's `commit_onehot` formula over batch == K | F1c whole-step differential (CPU bitwise) |
| live `SortedWholeCAMMemory` reads (7/step) | `_Fp64InjectedCAM` positional shim, `READ_SLOT_MAP (0,1,2,3,0,1,0)` | F1a read-order probe |
| `FullISACleverVM._shift_candidates` | capture-safe clone (device-resident `self._two` instead of per-call `torch.tensor(2.0)`) | F1b shift differential |
| `_divmod_candidates` (`divmod_logsink_batched`) | capture-safe clone — device-resident `_pow16`; **always** the §555 magic floor (parent default `C4_OPT_MAGIC_FOLD=1` folds it to one `round()`); **TWO** ±1 corrector rounds (parent batched form: ONE) | F1b divmod differential (both flag states, vs exact int) |
| `_bitwise_candidates` | capture-safe clone — **always** the 6-weight §593 gate (parent default `C4_OPT_MUL_LEAN=1`: 3-weight lean) | F1b bitwise differential (both flag states) |
| eager dispatch | `PrecomputedFp64VerifyGraph` CUDA graph (claimed dispatch-only) | F1e graph==per-batch cross-check |

`FusedVerifyCell` (fp32-limb, parent `Fp32LimbFullISAVM`): overrides ONLY
`__init__` + adds `verify_batch` — `_fetch`/`_one_hot`/`_candidates` and the
commit formula are the parent's, unmodified.  Replaced: the serial loop
(K-batched), the live `HalfLimbCAMMemory` reads (4/step, positional shim), and
the alive/halted gating + `mem.write` (the driver checks the committed values
against the byte-exact draft instead — a spec-verify, fail-closed on
mismatch).

## 2. The fp64 whole-value fused cell — CPU exact, CUDA characterized (F1)

**F1a — the injected-read alignment lemma.**  A recording CAM proves the parent
issues exactly **7 reads per step in the fixed order
[SP, AX, BP, BP+4, SP, AX, SP]** and that every read's address is the
corresponding slot's address computed from the packed registers (64 random
lanes, all 40 opcodes fetchable) — the positional shim's `READ_SLOT_MAP` is
sound: ignoring the address is equivalent to serving the live CAM read.

**F1b — the three capture-safe clones are BITWISE the parent on CPU** (the
domains are the parents' W2b/W2e/W2f/W3 domains):

| clone | domain | result |
|---|---|---|
| shift | 262,181 values (boundary + random) × 4,115 shift counts (0..32, 33..64, 2^31, 2^32−1, random) — 1.08e9 lane-checks | **0 mismatches, bitwise** |
| bitwise | 566,617 pairs (boundary², boundary×random, random²) × {OR,AND,XOR}, BOTH `C4_OPT_MUL_LEAN` states | **0 mismatches, bitwise** |
| divmod | 263,227 pairs (W2e adversarial exact-quotient/±1/pow-2/byte-boundary/small-divisor/b=0 + 2^18 random), vs the parent under BOTH `C4_OPT_MAGIC_FOLD` states, AND vs exact int64 `//`,`%` | **0 + 0 mismatches** |

So the clone differences (always-magic-floor + two corrector rounds;
always-6-weight gate) change NOTHING on CPU: the extra corrector round is a
no-op once q is exact (T1d), and the 6-weight gate adds exactly `−0.0`
(ML-2).  This is a proof about the deployed code paths, not a re-derivation —
it upgrades the file's "byte-identical arithmetic" comments to measured
bitwise identity.

**F1c — whole-step differential (CPU, bitwise).**  Fused `verify_batch` vs the
parent machine composed with a LIVE seeded CAM (fetch → one-hot →
`_step_candidates` → `commit_onehot`), 6 batches × 512 lanes of
adversarial+random register states × every opcode (PC = the op's index):
**0 mismatches on all 7 committed channels** (3,072 lanes).

**F1d — CUDA numerics (the honest characterization, and the wave's main
finding).**  On CUDA:

*Exact / margin-safe on GPU:*

| item | result |
|---|---|
| silu(±1e6·bit) saturation (the §593 fp64 gate) | **bitwise exact** on CUDA (0 / ±0 as on CPU) |
| the 16^j log-key ladder `_pow16` | **bitwise exact** (2^{4j}, j ≤ 7 — not in the bad-pow set below) |
| §653 reciprocal ε_r | **ALL 4,294,967,295 divisors swept on GPU** (25 s): max ε_r = **2.1094237467878e−15** at b = 100,663,570 — the SAME bound as the CPU's proven W2d (2.109e−15).  The reciprocal's BITS differ from CPU on 241,688/1,048,576 sampled divisors (CUDA log/exp last-bit), but the margin absorbs it: |
| DIV/MOD decode margin | \|qf − a/b\| ≤ (2^32−1)·ε_r ≈ **9.06e−6 ≪ 0.5** → the magic floor lands in {q−1, q, q+1}; T1d's corrector (the clone has TWO rounds, one suffices) repairs ⇒ DIV/MOD **exact ∀ pairs** given the ε_r sweep.  Empirical: **1,049,885 adversarial+random pairs through the fused clone ON GPU vs exact int64: 0 mismatches** |
| MUL (`mul_direct_halves` — pure products, no transcendental) | 1,699,851 pairs on GPU vs exact: **0 mismatches** |

*THE FINDING — `torch.pow(2.0, k)` on CUDA fp64 is NOT exact*: k ∈
**{11, 21, 29, 31}** within the cell's ≤ 32 domain (and 39 outside) return
2^k − ~1 ulp (e.g. `pow(2.0, 11) = 2047.9999999999998`).  The §597 shift
scale `torch.pow(self._two, n)` and the §593 bitwise place-value ladder
`2.0 ** shifts` multiply by these, so **on CUDA the fused fp64 cell is NOT
byte-exact**:

| component (GPU vs exact int / CPU) | divergence | worst | witness |
|---|---|---|---|
| SHL (n ∈ {11,21,29,31}) | **every sampled lane with v·2.27e−13 ≥ 0.5** (1,048,576/1,048,576 lanes at those counts; v ≳ 2.2e12) | −1 (masked-integer) | v=0xda0cc786, n=11 → 1715220479, exact 1715220480 |
| SHR | 61/9,961,472 lanes | ±1 | (division rounds to nearest; rarely crosses) |
| OR/AND/XOR | 36,144/1,699,851 lanes (2.1%) | **±1 — a byte flip** | OR(0x800, 0x0) → **2047** (bit 11's weight 2^11−1ulp; exact 2048) |
| whole `verify_batch` (vs CPU cell) | 1/2,048 adversarial lanes | committed `ax` non-integral on GPU | XOR lane: GPU 648397064.9999999 vs CPU 648397065.0 |

Operational consequence, stated exactly: the fp64 fused cell is a
**fail-closed verifier** — the driver's `all_matched` check compares every
committed value to the byte-exact draft and ABORTS on mismatch (a wrong byte is
never shipped).  On CUDA, any program step that SHLs by 11/21/29/31 at large v,
or hits the 2.1% bitwise dust pattern, makes the gate REJECT a correct trace
(false-abort), never accept a wrong one.  The ∀ claim "GPU-fused == CPU
fp64-whole" is therefore **program-scoped on CUDA, refuted in general** by the
witness above; it holds bitwise on CPU (F1b/F1c).  Root cause is libdevice
`pow`, not the fusion's structure (CPU clones are bitwise-exact; the limb cell
below, which never calls fp64 pow, is clean).

**F1e — end-to-end (the example's own gates, re-run on the idle GPU).**
echo / wc / seq (seq and wc exercise DIV/MOD) through the CUDA-graph path with
the `--cross-check` graph==per-batch assertion: **ALL PASS** — `all_matched`,
register/write L∞ = 0, gpu == gcc == CPU-fp64-whole, graph == per-batch,
genuine fp64-on-device cell (warm 1.0-1.7 µs/verified step).

## 3. The fp32-limb fused cell — bitwise-clean on CUDA (F2)

* **F2a** — the parent issues exactly **4 reads/step in the order [SP, AX, BP,
  BP+4]** (recording CAM over the real `_candidates`): the positional shim is
  sound.
* **F2b** — whole-step differential vs the parent with a LIVE
  `HalfLimbCAMMemory` (CPU): 6 × 512 adversarial lanes × every opcode × all 13
  half-channels: **0 mismatches, bitwise**.
* **F2c** — CUDA numerics: this cell is **bitwise GPU == CPU everywhere
  measured**: silu(4096·a) == 4096·a and silu(−4096·a) == ±0 for ALL a ∈
  [0,256) on CUDA; the §593 byte gate all **65,536 byte pairs** bitwise GPU ==
  CPU == exact int; `torch.pow(2,k)` fp32 halves exact for all k ∈ [0,64);
  whole-batch GPU vs CPU **0/2,048 lane mismatches**.  This also CLOSES the
  fp32 half of the limb proof's stated gap G6 ("silu/pow go through libdevice —
  NOT machine-checked here") for exactly the domains the datapath uses: the
  limb silu arguments are only 0 or |x| ≥ 4096 (saturated — exact on any
  conforming binary32), unlike general-argument silu (see §5 G0).
* **F2d** — end-to-end: echo / wc / seq, graphed + cross-check: **ALL PASS**
  (`all_matched`, L∞=0, gpu == gcc == CPU-limb, genuine fp32 cell).

## 4. The honest sorted-searchsorted KV read — select-equivalence PROVEN (task 2)

`proof_sorted_kv.py` proves the LEVER-S claim (sorted-key searchsorted
latest-match == the campaign's proven CAM argmax latest-wins select —
INTERP_RUNTIME_PROOF §B, INTERP_OPT_PROOF MO, INTERP_DEPLOYED_PROOF W4/T1i):

* **Z1 — Z3 Int lemmas (validity by UNSAT, the `interp_z3.py` pattern):
  43/43 proven.**  SEL-2a (group-end: every position above it holds keys > q —
  contiguity), SEL-2b (the group's LAST position carries the MAX write index,
  from Idx strictly increasing — the sorted-by-(addr, idx) premise), SEL-2c
  (strictly-sorted bracket miss ⇒ no key == q — the ZFOD case), SEL-3
  (strictly sorted ⇒ at most one match — the deployed unique-key CAMs), EQ-1
  (the bisect bracket position is unique — `torch.searchsorted` (right=False)
  and `bisect_left` are the same characterization), SEL-4 (the log → sorted
  bridge: for EVERY one of the 6 stable-sort permutation branches of a concrete
  3-entry log with inactive writes, sorted-group-latest == latest-ACTIVE-wins),
  INV-1/1b/2 (insert at the bisect position preserves sortedness — duplicates
  allowed; bisect-right too; strict sort preserved for the unique-key CAMs).
* **Z2 — exhaustive abstract enumeration**: ALL store logs over addr {0,1,2} ×
  val {0,1,2} × active {0,1}, lengths 1..5 — **2,000,718 sequences /
  8,002,872 reads, 0 mismatches** vs the dict latest-active-wins oracle
  (incl. ZFOD).
* **Z3 — through the REAL deployed CAMs**: the same enumeration through
  `HalfLimbCAMMemory` and `SortedWholeCAMMemory` (lengths ≤ 4): **111,150
  sequences / 444,600 reads each, 0 wrong values AND 0 sortedness/uniqueness
  invariant violations after every store** (the sortedness-preservation-under-
  the-store-schedule claim, executed; includes the lazy-rebuild dirty-flag
  path).
* **Z4 — `torch.searchsorted` == `bisect_left`**: every non-decreasing
  multiset over {0..4} up to length 6 (462 arrays) × every query 0..5, on CPU
  AND CUDA int64: **0 mismatches**.
* **Z5 — continuity**: the committed randomized gate
  (`examples/test_sorted_kv_read_equiv.py`, reverse-scan vs sorted) re-run:
  **byte-exact, worst L∞ = 0**.

Combined with the campaign's already-proven select lemmas, the fast read is
select-equivalent to the proven CAM semantics: latest-write-wins, ZFOD-0,
duplicates resolved by write index, inactive writes skipped.

## 5. The gather/nnz megakernel — differential faithfulness on enumerable slices (task 3)

`proof_gather_ffn.py`.  **G0 pins a confound first** (it explains two apparent
divergences and why the harness is same-device): CUDA fp32 `torch.silu` is NOT
bit-identical to CPU on general arguments — 549/4257 lanes differ by last bits
on a slice's own `up` values (sigmoid 13,191/100,000; exp 30,323/100,000 on a
±20 battery) — while the LINEAR layers are bitwise cross-device on 1-read rows
(CPU/GPU × GEMM/gather, all four equal).  The limb datapath never sees
general-arg silu (§3), which is why it is clean.  All differentials below are
same-device; cross-device path comparisons would conflate libm/libdevice.

* **G1 — structured slices** (same device, fp32; dense `F.linear` chain as the
  ORACLE at toy size only — the never-dense rule forbids running the VM dense;
  a slice-size reference is the campaign's W3 method):

  | slice | COO vs dense | fused 2-launch vs dense | fused 1-launch vs dense | deterministic |
  |---|---|---|---|---|
  | all-1-read | **BITWISE (L∞=0)** — the shipped claim CONFIRMED | 9.5e−7 (rel 1.2e−7) | 9.5e−7 | fused ✓✓, COO ✓ |
  | 2-read | 1.9e−6 | 1.4e−6 | 1.4e−6 | fused ✓✓ |
  | 4-read / dense-row mixes | ≤ 1.1e−5 | ≤ 1.1e−5 | ≤ 1.1e−5 | fused ✓✓; **COO NOT bitwise run-to-run on multi-read columns (atomic index_add order) — recorded verbatim** |
  | no-bias / wide-K | ≤ 9.5e−7 | ≤ 9.5e−7 | ≤ 9.5e−7 | ✓ |

  The fused-Triton kernels are bitwise-deterministic; their ~1e−7 relative
  residue vs dense on the 1-read slice is the Triton `tl.exp`-based silu vs
  torch's silu (a last-bit difference, margin-irrelevant), NOT an
  accumulation-order effect (single terms have no order).
* **G3 — the 8-block dependent chain** (`TritonBlockGSChain`, realistic ±0.3
  weights so the deep product stays finite): eager vs sequential dense
  reference **L∞ 4.8e−7** (rel 9.2e−8); **CUDA-graph vs eager BITWISE
  (L∞ = 0)** — the dispatch-only claim confirmed on this slice; eager rerun
  bitwise-identical.  (The kernels use `tl.atomic_add` for multi-read
  accumulation by design, so bitwise determinism is not a claimed invariant —
  the contract is the decode margin; on this slice the atomics happened to
  agree.)  *Harness pitfall, recorded: `TritonBlockGSChain.forward` scatters
  into its input residual IN PLACE (an alias for a contiguous fp32 input) — a
  differential harness must clone per call or it silently double-applies the
  chain.*
* **G4 — real-proportion slice** (D=64, Dff=256, W_up 3.1% nnz, W_down 0.39%
  nnz, K=256): COO vs dense 1.9e−6, fused 3.8e−6 — **all ≪ the 0.5 nibble
  decode margin** (the contract the kernels claim: exact on the nonzeros,
  order-only residue far below decode).

Honest scope: SYNTHETIC slices (the real 242-block chain is not loaded — the
~108 GB rule); the shipped 9/9-program byte-identical battery (incl. a 42-step
Doom slice) is cited, not re-run; CooLinear's atomic order is measured, not
proven fixed.

---

## 6. Verdict table (per cell, per kernel)

| cell / kernel | CPU vs parent (bitwise) | GPU vs CPU / exact | verdict |
|---|---|---|---|
| fp64 fused: batched verify (fetch/one-hot/commit) | ✅ 0 mismatches (3,072 adversarial lanes × 7 channels) | ✅ structurally; 1/2,048 lanes diverge via the pow ladder below | **faithful on CPU; CUDA see bitwise ops/shift rows** |
| fp64 fused: injected-read shim (7 reads) | ✅ read order + addresses probed exact | ✅ same code | **proven alignment** |
| fp64 fused: shift clone (§597) | ✅ 1.08e9 lane-checks, 0 mismatches | ❌ **CUDA `pow(2,k)` 1-ulp at k∈{11,21,29,31}** → SHL −1 for v ≳ 2.2e12 (all sampled lanes at those counts); SHR 61/9.96M | **CPU exact; CUDA byte-divergent (fail-closed)** |
| fp64 fused: bitwise clone (§593) | ✅ 566,617 pairs × 3 ops × both flags, 0 | ❌ 36,144/1.7M lanes ±1 (witness OR(0x800,0x0)→2047) | **CPU exact; CUDA byte-divergent (fail-closed)** |
| fp64 fused: divmod clone (§653+§555) | ✅ 263,227 pairs × both flags + vs exact int, 0 | ✅ ε_r = 2.1094e−15 over ALL 2^32−1 divisors (== CPU's proven bound); margin 9.06e−6 ≪ 0.5; 1,049,885 pairs on GPU vs exact: **0 mismatches** | **EXACT on both devices (margin-proven + empirical)** |
| fp64 fused: MUL (§593 halves) | ✅ (inherited; parent W2c) | ✅ 1.7M pairs vs exact: 0 | **EXACT** |
| fp64 fused: CUDA-graph dispatch | — | ✅ graph == per-batch on echo/wc/seq (the example's cross-check) | **dispatch-only confirmed** |
| limb fused: batched verify (13 channels) | ✅ 0 mismatches (3,072 lanes) | ✅ **bitwise GPU == CPU** (0/2,048) | **faithful, both devices** |
| limb fused: injected-read shim (4 reads) | ✅ probed exact | ✅ | **proven alignment** |
| limb fused: silu/pow libdevice (G6) | — | ✅ all 65,536 byte-pair gates bitwise GPU==CPU==exact; pow2 halves exact k∈[0,64) | **G6's silu/pow half CLOSED for the datapath domains** |
| sorted-KV read (searchsorted latest-match) | ✅ Z3 43/43 + 2.0M-seq abstract + 111k-seq through each REAL CAM + searchsorted==bisect_left CPU&CUDA + committed gate | ✅ | **select-equivalence PROVEN** |
| gather FFN: COO (CooLinear) | ✅ 1-read slices BITWISE vs dense; multi-read ≤ 1.1e−5 | ⚠ not bitwise run-to-run on multi-read columns (atomic order) | **faithful to accumulation order; decode-exact** |
| gather FFN: fused Triton 2-launch / 1-launch | — | ✅ deterministic; ≤ 3.8e−6 vs dense ≪ 0.5 margin; 1-read residue = Triton-vs-torch silu last-bit | **decode-exact; not bitwise (by design)** |
| gather megakernel chain + CUDA graph | — | ✅ graph == eager BITWISE (8-block slice); eager vs dense 4.8e−7 | **dispatch-only confirmed on the slice** |

## 7. Gaps (stated honestly)

1. **CUDA fp64 `torch.pow(2,k)`** is 1 ulp low at k ∈ {11,21,29,31,39} on this
   stack (A5000, torch 2.10.0+cu128) — the fp64 fused cell's SHL/SHR/bitwise
   are byte-divergent ON CUDA (witnesses in §2; fail-closed under
   `all_matched`).  Not fixed here (analysis-only; fixing means a
   device-resident exact 2^k table in `examples/` — out of scope by rule).
   The end-to-end gates pass on echo/wc/seq because those programs never hit
   the divergent lanes; a SHL-by-11-at-large-v program would false-abort.
2. **The fp64 whole-machine induction** stays as W-A5 stated it (per-step
   lemmas ∀ + stated induction, not mechanized); this wave adds the fused
   cells' per-step lemmas to that composition.
3. **CUDA silu/exp/sigmoid on GENERAL arguments** are last-bit different from
   CPU (G0) — irrelevant to the limb datapath (saturated domain, §3) and to
   the decode margins measured, but any future fused path that computes silu
   on general args cross-device inherits it.
4. **CooLinear's atomic accumulation order** is measured (not bitwise
   run-to-run on multi-read columns), consistent with its own contract; no
   order-stability claim is made or needed for decode-exactness.
5. **Gather differentials are synthetic slices**; the real 242-block chain +
   the shipped 9/9 battery are cited, not re-run (RSS rule).  The
   `GraphedTritonBlockGSChain` in-place-residual aliasing is a recorded
   harness hazard (benign in the pipeline).
6. The fp64 cell's **I/O syscall accept-points and the draft's** byte-exactness
   are the parent example's own gates (re-run green here via F1e/F2d); the
   draft executor itself is outside this wave's proof perimeter (it is the
   CPU driver's proven L∞=0 subject).
7. Z3 lemmas are solver certificates (UNSAT) over Int encodings with concrete
   small-n expansions (the MO-3 style), not mechanized in a proof assistant;
   the exhaustive enumerations (Z2/Z3) carry the small-domain completeness.

## Reproduce

```bash
cd c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=  python analysis/interp_fused/proof_sorted_kv.py            # 148 s (CPU)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 python analysis/interp_fused/proof_sorted_kv.py --device cuda:0  # + CUDA searchsorted arm
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 python analysis/interp_fused/proof_fused_cells.py --device cuda:0 --full   # 152 s (GPU 1; --full = all 2^32-1 divisors)
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=  python analysis/interp_fused/proof_fused_cells.py --quick    # CPU-only smoke, 18 s
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 python analysis/interp_fused/proof_gather_ffn.py             # 3 s (GPU 1)
```
