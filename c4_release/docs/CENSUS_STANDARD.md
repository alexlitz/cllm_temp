# CENSUS_STANDARD.md — the ONE canonical weight-count standard for the clever-VM machines

**Purpose.** End the "which weight-count number is it" confusion. Every prior
figure I quoted for the clever min-flop VM (21, 27, 376, 433, 479, 663, 720,
2563, 420, 10469, …) was a *different metric of a different configuration*,
reported without a fixed vocabulary. This document defines **exactly five
metrics** — `D`, `R`, `U`, `N`, `K` — computed **deterministically**
(`PYTHONHASHSEED=0`, fixed fp rounding) by ONE tool, `examples/c4_census.py`.
No number in the deliverable table is hand-typed; each is emitted by the tool
from the real `torch` cell tensors (D/R/U/N) or the torch profiler (K).

> **DEPTH-CONVENTION FIX (fp64-whole U).** The fp64-whole `U` was previously **598**
> — a STALE value: it charged MUL the fp32-limb radix-256 **schoolbook depth 20**
> and ADD the **8-nibble carry-chain depth 11**, while leaving DIV/bitwise/cmp/shift
> at the op-family "one reused cell = **1**" (a MIXED convention). The fp64-WHOLE
> machine (`Fp64WholeFullISAVM`) does a **direct** §593 half-product MUL and a
> whole-value §591 ADD, so their real in-model depths are **4** and **2**; DIV is
> counted CONSISTENTLY in-model at **7** (the deepest op). The corrected fp64-whole
> `U` is **663** (no-frame) / **720** (+frame). See the `U` definition below and
> `docs/UNROLLED_FULLISA_SPEC.md §1` for the per-op stage-by-stage cites.

This is **measure-only**: nothing here touches a model build path. The golden
state-dicts `174ece66 / e50521f3 / 1c04c3fd` are byte-identical before and after
(`examples/` + `docs/` are off every build path — verified in the tool's
`--golden-check`).

---

## The two machines under census

| tag | class | file | datapath |
|-----|-------|------|----------|
| **fp64-whole** | `Fp64WholeFullISAVM` | `examples/clever_fp64_whole_runtime.py` | ONE fp64 scalar per 32-bit value; §653 log-sink DIV, §593 direct MUL, bit-explosion BITWISE, O(log U) sorted CAM |
| **fp32-limb** | `Fp32LimbFullISAVM` | `examples/clever_minflop_fp32_runtime.py` | TWO fp32 16-bit halves per value; 32-round half-limb long-division DIV, radix-256 schoolbook MUL, 32-round bit-serial BITWISE, direct-CAM |

Both realize the **same 39-op C4 ISA** (31-op running band `FULLISA_OPS` +
HALT==EXIT, plus the 8 syscalls: MALC/FREE/MSET/MCMP as pure bytecode = 0 new
weights, and the OPEN/READ/CLOS/PRTF I/O boundary of which only the neural stdin
read head carries weights). They are **weight-tied**: one physical copy of each
op-cell is stored and re-applied (per digit-place / per bit / per access) — a
Universal-Transformer-style shared block, NOT a distinct-layer transformer.

The census counts the **union of real cells the running machine carries**:

1. **ALU** — add/sub, mul, div/mod, bitwise (or/and/xor), cmp, shift.
2. **memory CAM** — the shared LI/LC/SI/SC address-match + value-read head.
3. **neural-dispatch sequencer** — opcode one-hot decode + the 7-channel one-hot
   commit mux (PC/SP/BP/AX + write addr/val/active) + the shared per-step
   framing scalars.
4. **embed + unembed** — token embedding + LM-head decode framing.
5. **30-token nibble register frame** *(optional, `--frame`)* — the BLOG_SPEC
   discrete-nibble register-emission frame that REPLACES the compact scalar
   register I/O (the `qwen_vanilla_vm.py` mechanism). Reported separately so a
   figure is never ambiguous about whether the frame is included.

---

## The five metrics (precise definitions)

### D — Distinct ("unique params")
Count of **unique scalar weight VALUES**, deduped **globally** across every cell
+ the fabric, at a **fixed fp rounding of 1e-9** (`round(float(v), 9)`).

- Counts every non-zero value materialized in a `torch.nn.Parameter` of any cell.
- PLUS the **structural fabric/framing constants** the running machine uses but
  that are not stored as a dedicated Parameter tensor (the one-hot gather value
  `1.0`; the sequencer framing scalars `{PC+1, stride 4, mask+1, sign base,
  JSR+1, ENT 0, branch 0, LEV +8}`; embed/unembed digit anchors `0..9`). These
  are **enumerated explicitly** in the tool (a concrete listed set), NOT
  hand-summed as an opaque "+8". A value already present from a Parameter is
  deduped (counts once).
- D is the answer to "how many *different numbers* does the machine store".

### R — Realized (the headline "size as it exists")
**Stored weight POSITIONS in the weight-tied model as it actually runs** — each
shared cell counted **ONCE per role/slot it occupies**, i.e. the non-zero tensor
positions of ONE physical copy of every cell + the fabric.

- This is the old "looped" / "positions" / "nonzero" number. For these SPARSE
  weight-tied machines those three **coincide**: there is exactly one physical
  copy of each op-cell, so "positions of one build" == "looped footprint" ==
  "nnz". The tool asserts `R == looped == positions` and prints all three so the
  coincidence is visible, not assumed.
- R is the honest **"this is the size of the artifact on disk / in memory"**.
- **Framing-accounting note.** Two conventions exist for the shared-control
  bookkeeping and the tool reports the *clean* one (one physical nnz per cell +
  the shared control counted ONCE): fp64-whole R=376, fp32-limb R=453. The
  earlier deployed `assembled_machine_census` convention PADS a per-stored-layer
  framing overhead (4 scalars per layer), giving fp32-limb R=477 / U=2563 — the
  numbers I originally quoted. That pad is a bookkeeping choice, NOT extra
  distinct weights; the tool's `--reconcile` maps 2563 to it explicitly.

### U — Unrolled (the distinct-layer-transformer equivalent)
**Per-application count** — un-tie the shared cell across every application, the
way a *distinct-layer* transformer would store a fresh copy per layer.

- **fp64-whole depths are the MEASURED in-model realization layers** of the actual
  candidate functions (`examples/clever_fp64_whole_runtime.py`), under ONE
  consistent convention (a §593/§591 gate = 1 layer; a place-value combine = 1; a
  mask/floor/round = 1; PARALLEL products collapse to 1; operand extraction is the
  ingest, not an ALU layer): **ADD/SUB = 2, MUL = 4, DIV/MOD = 7 (the deepest),
  BITWISE = 3, CMP = 2, SHIFT = 2**. The SAME rule is applied to every op — DIV is
  counted in-model (7), NOT the op-family shorthand "1". (The fp32-limb keeps its
  genuine datapath depths: DIV 10 places / MUL 20 schoolbook / **bit-serial bitwise
  32 bit-rounds** — those are the real fp32-limb rounds, not the fp64-whole ones.)
- The shared control (CAM, sequencer, embed) does NOT replicate (depth 1). **The
  depth rule is applied to BOTH machines' own datapaths** — the U difference is a
  *faithful consequence of the datapath* (fp64-whole direct-mul-4 / log-sink-7 /
  bit-explode-3 vs fp32-limb schoolbook-20 / long-division-10 / bit-serial-32), NOT
  a rule change. **The old fp64 add=11/mul=20/div=1 was the fp32-limb depths
  mis-applied (with a mixed div=1) → the stale U=598; the corrected U is 663.**
- The shared control (sequencer/dispatch/framing/embed) is carried ONCE in U
  too (it is genuinely not replicated per arithmetic place); the per-stored-layer
  framing overhead is added per replicated arithmetic layer, matching
  `assembled_machine_census`.

### N — Dense (total tensor entries INCL zeros)
`p.numel()` of a **standard dense transformer densification** of the same
computation, using the machine's own geometry
`(vocab, d_model, hidden, layers)`:

```
N(layers) = embed(vocab*d) + layers*(attn 4*d^2 + FFN 2*d*hidden) + unembed
```

Reported for BOTH forms:
- **N-tied** — the weight-tied / Universal-Transformer densification: **1 shared
  block**, embedding tied to unembed (`layers=1`, `unembed=0`).
- **N-unrolled** — unrolled to the **max op-chain depth** (the binding depth a
  distinct-layer transformer must replicate = the deepest measured op chain,
  **DIV/MOD=7 for fp64-whole**; the fp32-limb bit-serial 32-round bitwise makes its
  binding depth deeper), untied embeddings. (Was mis-set to mul=20 under the stale
  fp32-limb schoolbook depth → fp64-whole N-unrolled 526,848; corrected 207,360.)

N is what "if you re-expressed the exact same computation as a *vanilla dense*
transformer, how many `p.numel()`" — the ~108GB-OOM-flavoured number. It is a
DENSE COUNT (includes zeros) and is the reason the sparse machine is 3–4
orders of magnitude smaller than its dense equivalent. **N is never
materialized** — it is an arithmetic count of the formula, computed with
python ints. No dense tensor is ever allocated (RSS stays trivial).

### K — Kernels/step (operational cost — explicitly NOT a weight count)
**CUDA kernel launches + CPU aten dispatches per fused verify step**, from the
torch profiler on ONE `verify_batch()` forward at matched batch `K=256`,
reusing the #965 method (`docs/FP64_GPU_FUSED.md §1`).

- This is the **launch-bound operational wall**, a runtime property of the
  datapath's op sequence — it is NOT a count of weights. It is included because
  several prior figures (10469, 420, …) were K, not any of D/R/U/N, and
  conflating them was a big source of the confusion.
- Requires a GPU. On CPU-only the tool prints `K = n/a (no CUDA)` and does NOT
  fabricate a number. On GPU it profiles both fused cells with an identical
  method and prints the measured launches + dispatches.

---

## Determinism

- `PYTHONHASHSEED=0` (set in the tool's `__main__`; also honored if exported).
- D uses a fixed `round(v, 9)` and a *sorted* value list.
- R/U/N are integer counts of fixed cell structures (no randomness).
- K is a hardware measurement; it is reported with the device name and is the
  only metric that can vary run-to-run (within profiler noise). The tool prints
  the raw counts, not a smoothed figure.

## How to run

```
PYTHONHASHSEED=0 python examples/c4_census.py                 # both machines, D/R/U/N (+K if GPU)
PYTHONHASHSEED=0 python examples/c4_census.py --dump-fp64     # the realized-weight dump (D value list + per-component R)
PYTHONHASHSEED=0 python examples/c4_census.py --reconcile     # map every prior number to its metric
PYTHONHASHSEED=0 python examples/c4_census.py --kernels       # force the K profiler (needs CUDA)
PYTHONHASHSEED=0 python examples/c4_census.py --golden-check   # assert examples/+docs/ are off the build path
PYTHONHASHSEED=0 python examples/c4_census.py --all           # everything
```
