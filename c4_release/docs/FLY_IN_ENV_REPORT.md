# FLY-IN-ENV — compute on the fly connectome's wiring AND memory in the environment, in ONE byte-exact run

**Closing the loop.** The two halves — (1) the min-flop c4 ALU routed onto genuine
FlyWire synapses (`analysis/connectome_embed/run_on_connectome.py`), and (2) the c4
computer's mutable state held in an external World accessed by a moving fly-agent
(`analysis/world_memory/world.py`) — were byte-exact **separately**. This report
JOINS them: ONE VM whose arithmetic rides fly synapses **and** whose every byte of
state lives in the world, no CAM, running real c4 programs byte-exact.

Join driver: **`analysis/fly_in_env/run_fly_in_env.py`**.

---

## (a) The join — how `ConnectomeCoupledVM` + `WorldMemory` wire together

`build_fly_in_env_vm(rc, kind, ...)` in `run_fly_in_env.py`:

1. **Fly-routed compute.** `make_coupled_vm(rc, ...)` (from `run_on_connectome.py`)
   builds a `ConnectomeCoupledVM` — a subclass of `Fp64WholeFullISAVM` whose
   `_mul_candidate` / `_bitwise_candidates` compute the §593 SwiGLU product (MUL +
   per-bit AND/OR/XOR) **through** the `RoutedController` `rc`, i.e. the value on
   each ALU edge is the product of the weights along the realized **fly** path
   (direct synapse / 1-hop inhibitory relay / multi-hop fly path). It comes up with
   a `SortedWholeCAMMemory` (asserted).
2. **Memory in the world.** We then **overwrite** `vm.mem` with a `WorldMemory`
   (grid) or `SpatialWorldMemory` (arena) — the drop-in CAM replacement whose
   `read`/`write` are an embodied agent flying to the addressed cell and
   sensing/depositing. We `assert not isinstance(vm.mem, SortedWholeCAMMemory)`
   (no CAM in the run path) and **re-seed** the data segment into the world (the
   discarded CAM's seed is gone), then re-install the compiler ABI and re-seed the
   registers.

The result is a **single VM object** exercising both properties: its ALU calls into
the fly-routed `rc`, and its every memory access is a world traversal. Both are
asserted in the same run, before stepping: `verify_maps(rc)` int-Linf == 0 (compute
genuinely on wiring) and `used_cam == False` (memory genuinely in the world).

---

## (b) Byte-exact result for `rev` + `sort` (L-inf=0, == gcc)

Command:
```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
  PYTHONPATH=$(pwd) python analysis/fly_in_env/run_fly_in_env.py --all --all-modes
```

| util | mode          | steps | reg L-inf | mem L-inf | cells | stdout==ref | stdout==gcc | stdout |
|------|---------------|-------|-----------|-----------|-------|-------------|-------------|--------|
| rev  | abstract-grid | 853   | **0**     | **0**     | 34    | True        | True        | `b'cba\nfed\n'` |
| rev  | spatial-arena | 853   | **0**     | **0**     | 34    | True        | True        | `b'cba\nfed\n'` |
| sort | abstract-grid | 2839  | **0**     | **0**     | 63    | True        | True        | `b'fig\nkiwi\npear\n'` |
| sort | spatial-arena | 2839  | **0**     | **0**     | 63    | True        | True        | `b'fig\nkiwi\npear\n'` |

Both utils are DIV/MOD-heavy (line loop / key compare). `stdin` for `rev` is
`b"abc\ndef\n"` → reversed per line; `sort` sorts `b"pear\nfig\nkiwi\n"`. All four
runs: **BYTE-EXACT — reg/mem L-inf=0, stdout == c4-reference (`ref_trace_compiler_abi`)
== `gcc -m32 -std=c90`.**

---

## (c) BOTH properties confirmed in ONE run

Every run object simultaneously reports:

**PROPERTY 1 — compute genuinely on fly wiring** (the SAME `rc` the ALU calls into):

- fly-routed §593 product / §591 add / §574 zero-detect maps == min-flop reference,
  **int-Linf = 0** (all 8 sub-maps PASS: §593 product, MUL 32×32, AND, OR, XOR, §591
  add, §574 zero-detect, §574 EQ decision).
- concrete weighted controller primitives on **genuine fly wiring = 27/27 (100.0%)**,
  external_bypass = 0 (20 direct / 4 1-hop inhibitory relay / 3 multi-hop).
- full controller dataflow on wiring = **413/413 (100.0%)** — hop histogram
  `1-hop(direct)=347  2-hop(relay)=58  3-hop=6  4-hop=2`, bypass = 0. (The study's
  9 "tail edges" are explicitly resolved via multi-hop fly paths, not bypass.)

**PROPERTY 2 — memory genuinely in the world** (the SAME VM object):

- `used_cam = False` (`vm.mem` is `World+FlyAgent`; no `SortedWholeCAMMemory` in the
  run path — asserted by type).
- World flight log:

| util | reads  | writes | accesses | world cells | grid distance (Σ\|Δcell\|) | spatial distance (Σ Manhattan) |
|------|--------|--------|----------|-------------|----------------------------|--------------------------------|
| rev  | 5,961  | 277    | 6,238    | 34          | 747,813,845,310 pointer-steps | 164,285,744 tiles |
| sort | 19,862 | 842    | 20,704   | 63          | 1,182,549,496,234 pointer-steps | 541,952,020 tiles |

Same bytes, both memory layouts; the spatial arena only changes the flight *distance*
(the 2-D taxicab layout localizes sequential access), not the bytes sensed.

---

## (d) Spatial version

Done — `SpatialWorldMemory` (each address → a 2-D `(x,y)` arena tile, agent flies a
Manhattan path per access) runs the **same bytes** as the abstract grid for both
`rev` and `sort` (reg/mem L-inf=0, stdout == gcc), with a shorter total flight
distance (2-D locality). See the distance column above.

---

## (e) Honesty

This is a **simulation**, stated plainly:

- **World** = a byte-cell array + a moving-pointer agent (grid) / a 2-D tile + a
  Manhattan-flying agent (spatial). There is **no aerodynamic flight model** (out of
  scope); the point is memory-in-environment (state in the world, not a CAM; the
  read/write head is the agent's move+sense / move+deposit).
- **Fly wiring** = we use the fly's **TOPOLOGY** (real FlyWire synapses: direct /
  1-hop inhibitory relay / multi-hop path) but impose **our** min-flop weight VALUES
  on it (not the fly's biological synapse strengths). The compute genuinely rides
  those synapses: the realized fly-routed linear maps are asserted L-inf=0 against
  the min-flop reference, and 100% of controller edges are on wiring.

Both properties hold in the **same run object** (not two separate runs), gated
byte-exact. Full program completion was reached for both `rev` (853 steps) and
`sort` (2839 steps) — no slice truncation was needed.

Golden untouched (`analysis/` and `docs/` are off every model build path).
