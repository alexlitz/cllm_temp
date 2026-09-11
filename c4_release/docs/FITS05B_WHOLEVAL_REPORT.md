# fits-0.5B whole-ISA: WHOLE-VALUE redesign — PROBE (RED for the size gate)

Branch `task-wholeval` (off `005d0860`). Golden `174ece66 / e50521f3 / 1c04c3fd`
UNTOUCHED (all work is behind default-OFF flags / off the model build path).

Env for every run below (as the task specifies):
`PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache C4_LOGSINK_DIV=1`

> **BOTTOM LINE.** A whole-value (one-fp64-scalar-per-32-bit-value) redesign CANNOT
> go below the current **28,265 U** *while keeping the non-negotiable full-32-bit
> L-inf=0 gate*. The blocker is measured, not assumed: a whole-value 32-bit **result
> or large product/quotient scalar cannot survive the SHARED RMSNorm envelope** — it
> must be decomposed to nibbles, and a >~2^36 compute scalar pollutes even the nibble
> decode during its own multi-block MSB extract. The whole-value method the fp64 cell
> uses is byte-exact only *outside the model* (python-int recombine, no shared RMS).
> Per the directive ("Byte-exact is the gate — never trade full-32-bit for size"),
> **no smaller build is shipped as the full-32 default.** The current 28,265 U build
> already IS whole-value where whole-value is byte-exact (the §653 log-sink DIV/MOD
> compute + whole-value `q·b`); the rest is split *because 2^53 / the RMS envelope
> forces it*.

---

## 0. Baseline (real run, `_measure_full32_coreU`)

```
divide (ls*)   8,127   MUL (nibble schoolbook)  7,383   bitwise   2,756
shift          3,548   add/sub                  3,675   cmp         523
alu-other        472   base                     1,781
CORE U = 28,265 U   (139 blocks)   full32=True  K=1e13
```

Per-block: the single fattest block in the whole model is `alu-mul-split` = **4,948 U**
(splitting the 36 nibble products into low/high nibbles). The next fattest chunks are
the DIV quotient MSB-decompose (`ls-q-*` = 2,332) and the tight-shifter peel
(`bw-tshift-*-fpeel` = 632 each). Nearly **half the model (13,497 / 28,265) is the
per-digit OUTPUT decompose/split tax** — the extract/snap/reduce/split blocks that turn
a computed scalar into the 8 AX nibbles the LM argmax reads.

The DEFAULT build is byte-exact end-to-end (`_e2e_battery_916`: 42/42 programs,
246/246 steps, 31/31 divmod, wide 10/10 + random 400/400) and L-inf=0 on the
`_full32_battery` edge grid for every op (ADD/SUB/MUL/AND/OR/XOR/SHL/SHR/EQ/NE/… all 0).

## 1. The fp64 whole-value ALU cell IS byte-exact — but OUT of the model

`examples/clever_fp64_blogspec_alu.py --verify` → **all 11 ops L-inf=0** (33,082 cases).
`--census` → **88 abstract weight positions** total (add 7, direct-mul 8, log-sink div 31,
bit-explode OR/AND/XOR 28, cmp 12, shift 2). This is where the task's "~567 U" comes from.

CRUX (why the 88-position cell does NOT transfer to the model):

1. **The cell counts SHARED cells reused across DEPTH** (one add cell reused 4×, one
   §593 product gate reused for all 4 chunks, one per-bit cell reused 32×). A fixed-depth
   stacked transformer at ≤24 layers/token cannot loop a cell — each layer is a *distinct*
   weight set, so the "reused" cells materialise as *replicated* blocks.
2. **The cell does the >2^53 MUL recombine in python-int object arrays** and reads results
   as python ints — it never puts a 2^40 accumulator or a 2^32 result into a residual under
   a shared RMSNorm. The model must.

## 2. The RMS-envelope blocker — MEASURED (the crux the task named)

Real `rmsnorm_identity_gamma(2560, K=1e13)` applied to a residual holding a compensator K,
a value lane, and a polluting whole-value scalar V (`/tmp/rms_probe.py`, `/tmp/rms_probe2.py`):

| what is decoded | polluting V tolerated | verdict |
|-----------------|----------------------:|---------|
| a **nibble** (≈15) lane | up to **~2^40** (err 0.09), fails at 2^42 | nibbles are ROBUST |
| a **whole-value 2^32** scalar lane | **err 376 even at V=2^24**; err 772 at V=2^32 | whole-value result UNREADABLE |

The math: a 2^32-magnitude value read within ±0.5 needs `1−r < 2^-33`, i.e. residual energy
`S < ~2^54`; but the value's own square is 2^64 ≫ 2^54, so RMSNorm shifts it by hundreds.
**A whole-value 32-bit RESULT can never be read from a scalar lane after RMSNorm — it MUST
be nibble-decomposed.** That decompose (the 13,497 U tax) is forced, not wasteful.

## 3. Per-op probe verdict (every number from a real in-model run)

| op | whole-value in-model? | evidence |
|----|-----------------------|----------|
| **MUL** | **BLOCKER (needs splitting)** | whole-value direct §593 (`C4_MUL_DIRECT`, MUL_ACC≈2^40): `_full32_battery` MUL **303/2660**, `1·0x80000000→0x800000bc`. The 2^40 accumulator pollutes the RMS *during its own 8-nibble MSB decompose*. 16-bit HALF-word split (`C4_MUL_HALFWORD`, MUL_ACC<2^33): **167/2160** (garbage: `1·1→0x11864b78`) — the small intermediates STILL corrupt the sharp-threshold extract in the shared residual. Nibble schoolbook (every scalar <1920) is the byte-exact form. |
| **DIV / MOD** | **whole-value-CLEAN (already)** | the §653 log-sink is ALREADY whole-value: softmax1 reciprocal sink → 2 Newton → `q·b` as ONE fp64 SiLU multiply (`whole_value_correct`, not schoolbook). Byte-exact full-32 via the divmod token pipeline. Its 8,127 U is dominated by the quotient MSB-decompose (2,332) — the same forced nibble-output tax, not per-digit compute. |
| **ADD / SUB** | **needs splitting (byte-column)** | full-32 L-inf=0 via the per-byte carry chain (`compile_addsub_blocks`, 3,675 U). The result a±b IS a clean small scalar, but it must still be nibble-decomposed to land in AX → the byte-column carry chain is the decompose. |
| **BITWISE** | **needs bit-explosion (split)** | full-32 L-inf=0 via the 8-nibble compact bit-plane extract + per-bit §593 combine (2,756 U). Bits ARE the split; no whole-value form exists (bitwise is inherently per-bit). |
| **SHL / SHR** | **needs splitting** | full-32 L-inf=0 via the tight direct-nibble shifter (3,548 U); arithmetic SHR sign-fills. A whole-value `a·2^n` scalar reaches 2^63 (> 2^53) so it must be done on byte columns anyway. |
| **CMP** | **whole-value-CLEAN, tiny** | 523 U (byte lexicographic cascade + signed finalize); the verdict is 0/1 (nibble-robust). Not worth a redesign. |

**Can a whole-value distinct-layer whole-ISA fit ≤896/≤24 byte-exact full-32-bit?**
The ≤896/≤24 fit is provided by the token-pipeline SLICING (`_token_pipeline_whole_isa`),
independent of the U count — the compact per-token residual is 460 ≤ 896, FFN-hidden 1052,
≤24 layers/token regardless of MUL mode. So *fit is not the constraint; the full-32 gate is.*
**Verdict: NO whole-value form of the hard ops (MUL foremost) is byte-exact full-32 at this
geometry.** Whole-value is already used wherever it IS byte-exact (DIV/MOD compute, CMP).

## 4. What a whole-value MUL WOULD buy if the gate were relaxed (measured, NOT shipped)

`C4_MUL_DIRECT=1` (whole-value §593, MUL group 7,383 → **2,386 U**, total **23,268 U**):
- `_e2e_battery_916`: **42/42 programs, 246/246 steps, 31/31 divmod, wide 10/10 + 400/400** —
  byte-exact on the range REAL c4 programs use (8-bit immediates → in-envelope products).
- `_full32_battery` MUL: **303/2660** — FAILS the adversarial full-32 grid.

So the whole-value MUL is a legitimate **−4,997 U** lever *for the 8-bit-immediate program
range*, but it VIOLATES the full-32 L-inf=0 gate. Not shipped as default; left behind the
existing `C4_MUL_DIRECT` flag (unchanged) for anyone who accepts the narrower range.
The `C4_MUL_HALFWORD` probe builder is kept behind a **default-OFF** flag (neither byte-exact
nor leaner: 28,260 U MUL group) purely as the reproducible negative result.

## 5. Honest achievable floor + the real lever

- **Full-32-bit byte-exact floor = 28,265 U** (the current build). It is already
  whole-value where whole-value survives the shared RMS (DIV/MOD compute, CMP); the split
  ops are split *because the RMS envelope / 2^53 forces it*, exactly as the probe predicted
  for MUL's 2^64 → 2^53 concern (which surfaces at ~2^40 in practice, via RMS pollution).
- The only genuine full-32 byte-exact reduction lever that remains is a **byte-identical**
  shrink of the fattest split block (`alu-mul-split`, 4,948 U) — a scheduling/staircase
  dedup, NOT a whole-value change. That is a separate byte-identity task, not a redesign.

## Flags (all reversible; default build BYTE-IDENTICAL to 28,265 U)

- `C4_MUL_DIRECT=1` (pre-existing) — whole-value §593 MUL; **−4,997 U** but only byte-exact
  for the in-envelope (real-program 8-bit-immediate) range, NOT the full-32 grid.
- `C4_MUL_HALFWORD=1` (NEW, default OFF) — the 16-bit half-word split probe builder;
  neither byte-exact nor leaner (reproducible negative result). Default OFF → build unchanged.

## Entry points

- `python -m c4_min._measure_full32_coreU` — the per-op core-U ledger (28,265).
- `python -m c4_min._full32_battery [--ops=MUL] [--n=N]` — the full-32 L-inf=0 gate.
- `python -m c4_min._e2e_battery_916` — the end-to-end byte-exact program battery.
- `python examples/clever_fp64_blogspec_alu.py --verify --census` — the fp64 whole-value
  cell (byte-exact out-of-model; 88 abstract positions).
