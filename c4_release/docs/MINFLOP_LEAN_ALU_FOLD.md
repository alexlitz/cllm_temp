# MINFLOP LEAN ALU FOLD (task #960)

Fold the #959-proven BLOG_SPEC lean ALU methods **back into the deployed min-flop
runtime**, byte-exact. Per the standing directive, the min-flop is the canonical
basis; optimizations found elsewhere get folded into it.

- **Source (proven, byte-exact):** `examples/clever_fp64_blogspec_alu.py`
  (branch `clever-fp64-blogspec-alu`) — the 6 blog-spec ALU methods as real
  SwiGLU cells, L-inf=0.
- **Target (deployed):** `examples/clever_minflop_fp32_runtime.py`
  (`Fp32LimbFullISAVM`, the fp32 half-limb machine that ran the coreutils
  byte-exact on `coreutils-minflop-cpu`) + its shared cells
  `examples/clever_realtime_cells.py` / `clever_fp32_fullops.py` /
  `clever_vm_fullisa.py`.
- **Branch / worktree:** `minflop-lean-alu-fold` / `.wt-minflop-lean-fold`
  (off `coreutils-minflop-cpu`). Local commits only, NOT pushed.

---

## TL;DR

Two blog-spec lean methods are folded IN and are **byte-exact on the deployed
fp32-limb datapath**:

1. **BITWISE (OR/AND/XOR) — §593 bit-explosion.** The per-bit product term
   `a_k·b_k` is now the §593 two-node SwiGLU gate
   `(SiLU(S·a)+SiLU(-S·a))·b/S` instead of a bare `*` — the exact mechanism
   `clever_fp64_blogspec_alu.BitExplodeBitwiseCell` uses (AND=a·b, OR=a+b−a·b,
   XOR=a+b−2·a·b, per-bit §593 product + §591 place-value recombine).
2. **MUL — §593 direct product.** Each radix-256 partial byte product in
   `limb_mul_from_limbs` is the §593 SwiGLU product instead of a bare `*`.

The **log-sink §653 DIV is NOT folded** — it cannot be fp32-limb byte-exact (the
32-bit reciprocal needs >2^24 mantissa; measured below). The deployed div (the
half-limb long division `_divmod_halves`) is left as-is and stays byte-exact.

`SCALE_593 = 4096.0` (a **power of two** == the ALU radix) is load-bearing: it
keeps `S·a` and `1/S` exactly fp32-representable so the §593 gate returns each
partial byte product with **zero fp32 residual**.

---

## Honest correction to the task premise

The task brief states the deployed min-flop's "current bitwise uses the fat LUTs
(the 2,974-position chunk)". **That is not the case for this deployed runtime.**
`Fp32LimbFullISAVM` already carried a *lean* bit-serial bitwise cell
(`BitSerialBitwise`, **8 positions**, a bit-peel expression), NOT the 2,974-position
16×16 LUT triple.

The 2,974-position LUT lives only in the **whole-config-space census TABLE**
(`clever_nonzero_table.py`, which imports `clever_realtime_cells.BitwiseCell`) as
a *reference config* — it was never in the deployed runtime. So the §593 fold's
real wins here are:

- it makes the deployed bitwise the **exact blog-spec mechanism** (per-bit §593
  direct product + §591 place-value recombine), and
- the whole assembled deployed machine stays lean (477 looped / 2,563 unrolled
  nonzero) vs the 2,974-LUT config's 3,183 / 26,119 — the bit-serial+§593 bitwise
  is *248× lighter* than that LUT, byte-exact.

The census below reports both the honest deployed-cell footprint and the
2,974-LUT reference point, so the comparison the task asked for is present and
reproducible.

---

## What changed (surgical, off the golden build path)

| file | change |
|---|---|
| `examples/clever_vm_fullisa.py` | `BitSerialBitwise`: added `use_swiglu_product` (default **True**); the per-bit product `a_k·b_k` is now the §593 SwiGLU gate (`_bit_product`); 4 shared §593 gate scalars declared as real params; `count_nonzero` reports them. |
| `examples/clever_fp32_fullops.py` | added `swiglu_mul593` + `SCALE_593=4096` + `USE_SWIGLU_MUL_593` (default **True**); `limb_mul_from_limbs` uses the §593 product per partial. |
| `examples/minflop_lean_alu_census.py` | **new** — reproducible before/after census of the deployed model + the log-sink fp32 feasibility probe. |

Both changed files are **entirely off the golden model build path**: `grep`
confirms no `neural_vm/` module and `tools/_isa_golden_hash.py` imports
`clever_fp32_fullops` / `clever_vm_fullisa` / `BitSerialBitwise`. The golden
model state_dict (174ece66 / e50521f3 / 1c04c3fd) is structurally unaffected.

Both folds are clean toggles: `use_swiglu_product=False` /
`USE_SWIGLU_MUL_593=False` revert to the bare `*` and are **also** byte-exact
(escape hatch, verified).

---

## Why power-of-two SCALE is load-bearing (measured)

`swiglu_mul593(a,b) = (SiLU(S·a)+SiLU(-S·a))·b/S`. For byte operands `a,b ∈ [0,256)`:

| SCALE | max residual (byte×byte) | low-32 MUL mismatches (160k random ops) |
|---|---|---|
| 256 / 1024 / 4096 (pow2) | **0.0** | **0** |
| 1e4 (the fp64 source scale) | 3.9e-3 | **148 / 20000** (off-by-1) |

A non-power-of-two scale leaves a ~1e-3 residual per partial; summed across the
16 column partials before the `floor`, it flips the carry by ±1. The full-64
product happens to hide this (errors cancel across carry columns), but the
**low-32** result the runtime uses does not — so the power-of-two scale is
required for byte-exactness on the fp32 datapath.

---

## BYTE-EXACT GATE (all measured, on the DEPLOYED model)

### Op battery — the deployed `_candidates` ALU, 32-bit, N=512

Random 32-bit operands (incl. `0`, `0xFFFFFFFF`, `0x80000000`, byte-boundary),
driven through the deployed runtime's `_candidates`, mask=`_MASK32`, vs a Python
reference:

```
  OR   L-inf=0  PASS      MUL  L-inf=0  PASS      DIV  L-inf=0  PASS
  AND  L-inf=0  PASS      ADD  L-inf=0  PASS      MOD  L-inf=0  PASS
  XOR  L-inf=0  PASS      SUB  L-inf=0  PASS
  OP-BATTERY (32-bit, N=512) ALL byte-exact: True
```

### `clever_minflop_fp32_runtime.py --verify` (with folds active)

```
  [31-op fullisa, 8-bit]  register L-inf=0  memory L-inf=0  -> BYTE-EXACT
  [39-op syscall program] register L-inf=0  memory L-inf=0 (over 49 cells)
                          stdout=exact  toolcalls=exact
                          all lanes identical: True  all registers fp32: True
                          fp64-tripwire hits: 0
  >>> the WHOLE 39-op min-flop runtime runs FP32 byte-exact (zero fp64): YES
```

### Coreutils harness (rev / tr / od / base64), CPU, B=2, vs `gcc -m32 -std=c90`

```
  [PASS] rev     reg_linf=0 mem_linf=0 stdout==gcc=True op64/65=0/0
  [PASS] tr      reg_linf=0 mem_linf=0 stdout==gcc=True op64/65=0/0
  [PASS] od      reg_linf=0 mem_linf=0 stdout==gcc=True op64/65=0/0
  [PASS] base64  reg_linf=0 mem_linf=0 stdout==gcc=True op64/65=0/0
```

### Doom fixed-point path (`clever_fp32_fullops.py --verify`)

```
  MUL_full64  PASS   FixedMul  PASS   FixedDiv  PASS
  ADD/SUB/CMP/SHL/SHR/LEA/bitwise/mem  PASS   DIV/MOD_radix4096  PASS
  byte-exact for ALL Doom ops in fp32 (no fp64/fp128)? YES
```

The Doom byte-exact path IS reachable in this checkout via `clever_fp32_fullops`
(the shared cell the min-flop uses); it stays byte-exact with the §593 MUL fold.

---

## Census — BEFORE vs AFTER on the DEPLOYED model

`python examples/minflop_lean_alu_census.py` (reproducible, CPU-only):

### (1) BITWISE cell (`BitSerialBitwise`, OR+AND+XOR in ONE shared cell)

| | positions | distinct | breakdown |
|---|--:|--:|---|
| BEFORE (plain-`*` bit-peel) | 8 | 7 | op_coeffs 7 + radix2_base 1 |
| AFTER (§593 bit-explosion) | 12 | 7 | op_coeffs 7 + radix2_base 1 + **§593 gate 4** |

The §593 per-bit product gate is 4 shared SwiGLU scalars (up ±S, gate, down),
reused across all 32 bits (depth, not replicas). +4 positions to become the
exact blog-spec mechanism; still lean.

### (2) Reference — the 16×16 LUT bitwise triple (the "2,974" config)

`OR+AND+XOR` LUT positions = **2,974** (from `clever_realtime_cells.BitwiseCell`).
This LUT is NOT in the deployed runtime; the deployed bit-serial+§593 bitwise
(**12** positions) is **248× lighter**, byte-exact.

### (3) Whole assembled deployed machine

| | bitwise cell | looped total | unrolled total |
|---|--:|--:|--:|
| BEFORE (plain `*`) | 8 | 473 | 2,559 |
| AFTER (§593 folds) | 12 | 477 | 2,563 |
| 2,974-LUT-bitwise census config | (2,974) | 3,183 | 26,119 |

The deployed assembled machine is **2,706 lighter (looped)** than the 2,974-LUT
config. MUL's §593 fold is footprint-**neutral** in this census (the limb
schoolbook is a *reused* shared decode cell — the fold changes the ALU
*mechanism* to the blog-spec §593 direct product, not the stored cell count).

---

## Log-sink §653 DIV on the fp32-limb datapath — status: NOT foldable (honest)

Probed the §653 log-sink reciprocal (`c4_min/nibble_logsink_div.reciprocal_logsink`)
+ `qf = a·recip` over 20,016 adversarial cases (large-a/small-b + byte-boundary
divisors like `0x01FFFFFF`):

| reciprocal dtype | worst \|a·recip − a/b\| | cases exceeding ±1.5 (W=2 correction can't fix) |
|---|--:|--:|
| fp64 | **0.0000** | 0 |
| fp32 | **43.3333** | 3 |

The §653 reciprocal `1/b` needs **>2^24 mantissa** (a 32-bit `b` → `1/b` with ~32
significant bits after the point). fp32 has only ~24 mantissa bits, so `a·recip`
lands up to **43** away from the true quotient — beyond the ±1 the W=2 remainder
correction repairs → **NOT byte-exact**. Making it fp32-limb byte-exact would
need either an fp64 band (breaking the "no fp64 anywhere" invariant the deployed
machine is built on) or a limb-carried reciprocal that reconstructs exactly the
>2^24 precision the fp32-limb datapath deliberately avoids.

**Decision (per the task):** leave the deployed div AS-IS. The deployed
`_divmod_halves` (half-limb MSB-first long division) is already fp32 byte-exact
(op-battery + coreutils DIV/MOD L-inf=0) and is NOT broken. This matches the
memory note on the divide depth↔preamble frontier: 32-bit reciprocal precision
is never free.

---

## Reproduce

```bash
export PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4cache_minflop_lean
export PYTHONPATH=<repo>/c4_release
cd <repo>/c4_release

# folds active (default) — whole 39-op runtime byte-exact
python examples/clever_minflop_fp32_runtime.py --verify --device cpu --batch 2

# coreutils byte-exact vs gcc
python examples/coreutils_on_minflop_cpu.py --util rev    --batch 2
python examples/coreutils_on_minflop_cpu.py --util tr     --batch 2
python examples/coreutils_on_minflop_cpu.py --util od     --batch 2
python examples/coreutils_on_minflop_cpu.py --util base64 --batch 2

# Doom fixed-point path byte-exact
python examples/clever_fp32_fullops.py --verify

# before/after census + log-sink fp32 feasibility probe
python examples/minflop_lean_alu_census.py
```

Golden 174ece66 / e50521f3 / 1c04c3fd untouched (the clever VM is `examples/` off
every model build path; the changed files are imported by no `neural_vm/` module
nor the golden-hash tool).
