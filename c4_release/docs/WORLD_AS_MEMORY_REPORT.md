# World-as-Memory — the c4 computer with its MEMORY IN THE ENVIRONMENT, byte-exact

**Verdict: RUNS, BYTE-EXACT, with NO content-addressable data structure in the
run path.** The c4 computer's entire mutable state (RAM + stack + the
registers-in-memory the calling convention spills) is held in an external
**WORLD** of byte-cells, and every memory access is performed by an embodied
**FLY-AGENT** that MOVES to a location and SENSES (read) or DEPOSITS (write) a
byte. There is no `SortedWholeCAMMemory` / no address index / no recency log: the
world simply *holds every byte*, and "which cell holds this address" is resolved
by the agent standing on that cell — **embodiment is the address decode**. Real
memory-using c4 programs (`rev`, `sort`) run **byte-exact**: register L-inf = 0,
memory L-inf = 0, and stdout == the pure-python c4 reference == `gcc -m32
-std=c90`, in BOTH an abstract-grid version and a spatial-arena version.

This is a **DEMO / SIMULATION**: the world is an array of byte-cells and the agent
is a position pointer that moves over it (accumulating a flight log / flight
distance). There is **no aerodynamic flight model** — that is explicitly OUT OF
SCOPE. The point is *memory-in-environment*: state lives in the world, not in a
CAM, and the read/write HEAD is the agent's move+sense / move+deposit.

## The factoring

* **COMPUTE** — the fp64-whole min-flop c4 VM (`examples/clever_fp64_whole_runtime.py`,
  `Fp64WholeFullISAVM`: §653 log-sink DIV/MOD + §593 direct MUL + bit-explosion
  bitwise, one fp64 scalar per 32-bit value). This is the same reference-oracle-
  targeting min-flop compute; only its memory is swapped. (Running a *full
  connectome-routed* compute here too would be heavy; per the brief we use the
  fp64-whole VM as the compute and say so — the point is memory-in-environment.)
* **MEMORY** — the **World + FlyAgent**, a drop-in replacement for the VM's
  `SortedWholeCAMMemory`. It exposes exactly the two methods the VM's datapath and
  the `_CAMemShim` I/O boundary call — `read(query_addr)` and
  `write(addr, val, active)` on `(B,)` fp64 tensors — but backed by the world and a
  moving agent per lane.

`analysis/world_memory/run_world_memory.py::_build_world_vm` constructs the VM,
`assert isinstance(vm.mem, SortedWholeCAMMemory)`, then **overwrites `vm.mem`** with
a `WorldMemory` / `SpatialWorldMemory` and `assert not isinstance(vm.mem,
SortedWholeCAMMemory)`. The CAM is gone by construction; the data segment is
re-seeded by having the agent *deposit* each literal byte at its address.

## How the World+Agent replaces the CAM

| CAM (`SortedWholeCAMMemory`) | World + FlyAgent |
|---|---|
| `read(addr)` = `bisect` over a sorted key index (O(log U) content-address) | agent **flies its pointer to `cell[addr]`** and **senses** the byte there |
| `write(addr,val)` = insert into an `addr -> val` dict + mark index dirty | agent **flies to `cell[addr]`** and **deposits** the byte |
| latest-write-wins via a recency log / dict overwrite | a cell simply *is* the last byte deposited there (stigmergy — the WRITE overwrites the cell in place) |
| ZFOD-0 for a never-written address | a never-deposited cell senses as 0 |
| content-addressing done by a **data structure** | content-addressing done by the agent **physically moving** to the address |

The two methods are byte-identical in semantics to the CAM (latest-write-wins,
value-per-slot, ZFOD-0), so the whole VM — fetch, one-hot decode, 40-way dispatch,
DIV/MOD, calling convention, the I/O syscall boundary — runs unchanged, with its
every memory access now a physical world traversal.

Value-per-slot (not byte-shredded): the c4 CAM stores a whole 32-bit word at a
slot and the `_CAMemShim` masks to a byte for 1-byte loads; the world keeps the
same convention (a cell holds the whole value last deposited), which is what keeps
it byte-identical to the CAM.

## (a) Abstract-grid version — byte-exact + flight log

The world is a grid of byte-cells keyed by the 32-bit address; the agent's
position is a **1-D pointer** that moves to `cell[addr]`. Flight distance =
`Σ |Δ cell index|`.

```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
  PYTHONPATH=. python analysis/world_memory/run_world_memory.py --util rev --grid
```

`rev` (reverse each stdin line; STOREs bytes to RAM + LOADs them back + uses the
STACK; DIV/MOD in the line loop), stdin `b"abc\ndef\n"`:

| metric | value |
|---|---|
| steps | 853 |
| register L-inf | **0** |
| memory L-inf | **0** (34 ref cells) |
| stdout | `b'cba\nfed\n'` |
| stdout == c4-reference | **True** |
| stdout == gcc -m32 -std=c90 | **True** |
| **byte-exact** | **YES (L-inf = 0)** |
| flight reads / writes | 5,961 / 277 |
| occupied world cells | 34 |
| total program flight distance | 747,813,845,310 pointer-steps |

The memory-access **flight log** (first program accesses; the agent flies from its
prior cell to the addressed cell, senses/deposits):

```
  # op            addr        value       from         to       dist
  0 READ      0x400000            0    0x18004   0x400000    4095996
  1 READ           0x0            0   0x400000        0x0    4194304
  2 READ      0x400000            0        0x0   0x400000    4194304
  3 READ      0x400004            0   0x400000   0x400004          4
 ...
 14 WRITE     0x3ffffc            1   0x400000   0x3ffffc          4   <- deposit onto the stack
 15 READ      0x3ffffc            1   0x3ffffc   0x3ffffc          0   <- sense it back
 ...
 23 READ       0x18004        98304   0x3ffffc    0x18004    4095992   <- fly to the data seg
```

**Why 5,961 reads for a 34-cell program** (honest note): the min-flop VM computes
*every* opcode's candidate next-state each step and then one-hot-commits the live
one. The candidate datapath speculatively senses `mem[SP]` (the pop operand),
`mem[AX]` (LI), `mem[BP]` and `mem[BP+4]` (LEV) on **every** step
(`clever_vm_fullisa.py:_step_candidates`), so the agent genuinely flies to and
senses ~4–5 candidate cells per step (× 853 steps ≈ 5,961). This is the VM's real
memory-access pattern faithfully embodied — not double-reading in the adapter.

The huge grid distance (~7.5e11) is dominated by the address gaps between the
stack (`0x3ffffc`), the data segment (`0x18004`), and the low speculative
addresses (`0x0`, `0x1`): a 1-D pointer pays the full `|Δaddr|` for each jump.

## (b) Spatial-arena version — same bytes, physical traversal

Each address maps to a 2-D `(x, y)` tile (`x = addr % W`, `y = addr // W`,
`W = 65536`); the agent has an `(x, y)` position and must **fly a Manhattan path**
(`|Δx| + |Δy|` steps) to the addressed tile before sensing/depositing.

```
PYTHONHASHSEED=0 ... python analysis/world_memory/run_world_memory.py --util rev --spatial
```

| metric | value |
|---|---|
| steps | 853 |
| register L-inf | **0** |
| memory L-inf | **0** (34 ref cells) |
| stdout | `b'cba\nfed\n'` (== gcc, == c4-reference) |
| **byte-exact** | **YES (L-inf = 0)** |
| total program flight distance | **164,285,744 tiles** (Manhattan) |

The spatial layout is **just addressing latency** — the bytes are identical
(byte-exact, L-inf = 0), only the distance the agent flies changes. The 2-D layout
brings the same accesses from ~7.5e11 pointer-steps (1-D) down to ~1.64e8 tiles,
because a `W`-wide row folds the address gaps into two dimensions.

## Second program (`sort`) — not `rev`-specific

```
PYTHONHASHSEED=0 ... python analysis/world_memory/run_world_memory.py --util sort --all
```

`sort` (853 ops, DIV/MOD, more RAM + stack + comparisons), stdin
`b"pear\nfig\nkiwi\n"`:

* both versions **byte-exact** (register L-inf = 0, memory L-inf = 0 over 63 ref
  cells), stdout `b'fig\nkiwi\npear\n'` == gcc == c4-reference;
* 2,839 steps, 63 occupied world cells; abstract reads/writes 19,862 / 842;
  spatial total flight distance 541,952,020 tiles.

## Byte-exact gate (the contract)

For each program, on the World-backed VM vs the pure-python c4 reference
(`ref_trace_compiler_abi`) and gcc:

* register L-inf (AX/SP/BP) = **0**
* memory L-inf over every reference cell (sensed through the world) = **0**
* stdout == c4-reference **and** stdout == `gcc -m32 -std=c90`

and **no `SortedWholeCAMMemory` in the run path** — confirmed by construction
(overwrite + `assert not isinstance(...)`; `used_cam=False` in every result).

## Files

* `analysis/world_memory/world.py` — `World` / `FlyAgent` (abstract 1-D grid),
  `SpatialWorld` / `SpatialFlyAgent` (2-D arena, Manhattan flight),
  `WorldMemory` / `SpatialWorldMemory` (drop-in CAM-interface adapters), and the
  `FlightRecord` log.
* `analysis/world_memory/run_world_memory.py` — couples the World memory into
  `Fp64WholeFullISAVM`, runs a util, and applies the byte-exact gate; prints the
  flight log + total flight distance.

MEASURE-ONLY: `analysis/` is off every model build path; the golden state_dict is
untouched; the world is sparse (a dict of occupied cells — the 32-bit address
space is never densified).
