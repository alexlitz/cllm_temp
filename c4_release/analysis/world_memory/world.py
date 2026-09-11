#!/usr/bin/env python3
r"""world.py — MEMORY IN THE ENVIRONMENT.  The c4 computer's mutable state (RAM +
stack + registers-in-memory) held ENTIRELY in an external WORLD of byte-cells,
accessed by an embodied FLY-AGENT that MOVES to a location to read/write.

THE IDEA (from the brief)
=========================
The connectome-run c4 controller uses an external ``SortedWholeCAMMemory`` for
state + content-addressing.  Here the memory instead lives IN A WORLD: the fly
READS by flying to a location and SENSING the byte there; it WRITES by flying
there and DEPOSITING a byte (stigmergy).  The content-addressing the fixed wiring
cannot do (which cell holds this address's byte) is done by the agent PHYSICALLY
MOVING to the address — **embodiment is the address decode**.  There is NO
``SortedWholeCAMMemory`` / no content-addressable data structure in the run path:
the world holds every byte, and "which cell wins" is resolved by the agent
standing on that cell.

WHAT THIS IS (honesty)
======================
A DEMO / SIMULATION: the world is an array of byte-cells and the agent is a
position pointer that moves over it (accumulating a flight log / flight distance).
There is NO aerodynamic flight model — that is explicitly OUT OF SCOPE.  The point
is *memory-in-environment*: state lives in the world, not in a CAM, and the
read/write HEAD is the agent's move+sense / move+deposit.  The COMPUTE is the
byte-exact fp64-whole min-flop c4 VM (``Fp64WholeFullISAVM``); only its
memory/CAM is replaced by the World+Agent.  We gate BYTE-EXACT vs the reference
c4 VM (``ref_trace_compiler_abi``) + gcc: reg/mem L-inf == 0, stdout identical.

TWO VERSIONS
============
1. ABSTRACT-GRID (``World`` / ``FlyAgent`` / ``WorldMemory``): the world is a
   grid of byte-cells keyed by the 32-bit address; the agent's position is a
   1-D pointer that MOVES to ``cell[addr]`` to sense/deposit.  A read = move +
   sense the (latest-deposited) byte at that cell; a write = move + deposit.
   Byte-identical latest-write-wins / ZFOD-0 semantics to the CAM.
2. SPATIAL-ARENA (``SpatialWorld`` / ``SpatialFlyAgent`` / ``SpatialWorldMemory``):
   each address maps to a 2-D (x,y) location in an arena; the agent has an (x,y)
   position and must FLY A MANHATTAN PATH to the addressed location before
   sensing/depositing.  Same program, same BYTE-EXACT result — the spatial layer
   is just addressing LATENCY (total flight distance); the bytes are identical.

INTERFACE
=========
``WorldMemory`` / ``SpatialWorldMemory`` are DROP-IN replacements for the VM's
``SortedWholeCAMMemory``: they expose exactly ``read(query_addr) -> (B,) fp64``
and ``write(addr, val, active)`` on ``(B,)`` tensors (the only two methods the
Fp64WholeFullISAVM datapath + the ``_CAMemShim`` I/O boundary call).  So we drop
one onto ``vm.mem`` and the whole VM runs unchanged, its every memory access now
a physical world traversal.

MEASURE-ONLY: analysis/ off every model build path.  Golden untouched.  Sparse
(the world is a dict of occupied cells — the 32-bit address space is never
densified).  Deterministic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

_MASK32 = 0xFFFFFFFF
DT = torch.float64


# =========================================================================== #
# THE FLIGHT LOG — one record per memory access (the "flight log" of the agent
# moving over the world to read/write).
# =========================================================================== #
@dataclass
class FlightRecord:
    op: str            # "READ" or "WRITE"
    addr: int          # 32-bit address the agent flew to
    value: int         # byte/word sensed (READ) or deposited (WRITE)
    from_pos: int      # agent pointer/location before the move (1-D cell index)
    to_pos: int        # agent pointer/location after the move (== cell of addr)
    distance: float    # steps the agent moved (abstract: |Δ cell|; spatial: |Δx|+|Δy|)
    lane: int = 0      # which batch lane (agent) performed it


# =========================================================================== #
# (1) ABSTRACT-GRID WORLD — a grid of byte-cells keyed by 32-bit address; the
# agent's position is a 1-D pointer.  READ = move-to-cell + sense; WRITE =
# move-to-cell + deposit.  Sparse (occupied cells only); the world holds every
# byte that was ever deposited, latest deposit wins (a WRITE overwrites the cell).
# =========================================================================== #
class World:
    r"""A grid of byte-cells (the c4 RAM + stack), held EXTERNALLY.  Sparse:
    ``cells[lane]`` is a dict addr32 -> byte-value for the occupied cells only (the
    32-bit address space is never materialized densely).  A cell that was never
    deposited into reads as 0 (ZFOD — zero-fill-on-demand), matching the c4 VM.

    This is the ENVIRONMENT that holds the state — there is no CAM, no address
    index, no recency log: a cell simply *is* the latest byte deposited at that
    location (a WRITE overwrites it in place, which is what physical stigmergy
    does).  ``sense``/``deposit`` are the only ways in and out."""

    def __init__(self, B: int):
        self.B = B
        self.cells: List[Dict[int, int]] = [dict() for _ in range(B)]

    def sense(self, lane: int, addr: int) -> int:
        """Return the byte currently at ``cell[addr]`` (0 if never deposited)."""
        return self.cells[lane].get(addr & _MASK32, 0)

    def deposit(self, lane: int, addr: int, value: int) -> None:
        """Set ``cell[addr]`` to ``value`` (latest deposit wins — overwrite in place)."""
        self.cells[lane][addr & _MASK32] = value & _MASK32

    def occupied(self, lane: int = 0) -> int:
        return len(self.cells[lane])


class FlyAgent:
    r"""An embodied agent with a 1-D POSITION POINTER over the abstract world grid.
    To READ address ``a`` it MOVES its pointer to cell ``a`` and SENSES; to WRITE it
    MOVES to cell ``a`` and DEPOSITS.  Every move is logged (the flight log) with
    the distance travelled (abstract distance = |Δ cell index|).  The agent IS the
    read/write head: content-addressing = the pointer landing on the right cell."""

    def __init__(self, world: World, lane: int = 0, log: Optional[List[FlightRecord]] = None):
        self.world = world
        self.lane = lane
        self.pos = 0                                  # 1-D pointer (starts at cell 0)
        self.total_distance = 0.0
        self.n_reads = 0
        self.n_writes = 0
        self.log = log                                # optional shared flight log

    def _fly_to(self, addr: int) -> float:
        d = float(abs((addr & _MASK32) - self.pos))
        self.total_distance += d
        frm = self.pos
        self.pos = addr & _MASK32
        return d, frm

    def read(self, addr: int) -> int:
        d, frm = self._fly_to(addr)
        v = self.world.sense(self.lane, addr)
        self.n_reads += 1
        if self.log is not None:
            self.log.append(FlightRecord("READ", addr & _MASK32, v, frm, self.pos, d, self.lane))
        return v

    def write(self, addr: int, value: int) -> None:
        d, frm = self._fly_to(addr)
        self.world.deposit(self.lane, addr, value)
        self.n_writes += 1
        if self.log is not None:
            self.log.append(FlightRecord("WRITE", addr & _MASK32, value & _MASK32,
                                         frm, self.pos, d, self.lane))


# =========================================================================== #
# (2) SPATIAL-ARENA WORLD — each address maps to a 2-D (x,y) location; the agent
# has an (x,y) position and FLIES A MANHATTAN PATH to the addressed location before
# sensing/depositing.  Same bytes, but the access is a physical traversal.
# =========================================================================== #
def _addr_to_xy(addr: int, arena_w: int) -> Tuple[int, int]:
    """Map a 32-bit address to a 2-D arena location (row-major).  A deterministic
    layout: x = addr % W, y = addr // W.  Nearby addresses stay near in x (a c4
    word is 4 consecutive bytes -> 4 adjacent columns), which is why sequential
    access costs little flight; a far jump (data seg -> stack) costs a long flight."""
    a = addr & _MASK32
    return a % arena_w, a // arena_w


class SpatialWorld(World):
    r"""The world laid out as a 2-D ARENA.  Same sparse byte-cells (keyed by
    address), but each address ALSO has an (x,y) coordinate the agent must reach.
    The bytes are identical to ``World`` — the 2-D layout only governs how far the
    agent must fly, not what it senses."""

    def __init__(self, B: int, arena_w: int = 1 << 16):
        super().__init__(B)
        self.arena_w = arena_w

    def xy(self, addr: int) -> Tuple[int, int]:
        return _addr_to_xy(addr, self.arena_w)


class SpatialFlyAgent:
    r"""An embodied agent with a 2-D (x,y) POSITION in the arena.  To access address
    ``a`` it FLIES A MANHATTAN PATH from its current (x,y) to (x,y)=arena(a), then
    senses/deposits.  Flight distance = |Δx| + |Δy| (the taxicab path length).  The
    agent IS the read/write head; content-addressing = flying to the right tile."""

    def __init__(self, world: SpatialWorld, lane: int = 0,
                 log: Optional[List[FlightRecord]] = None):
        self.world = world
        self.lane = lane
        self.x = 0
        self.y = 0
        self.total_distance = 0.0
        self.n_reads = 0
        self.n_writes = 0
        self.log = log

    def _fly_to(self, addr: int) -> Tuple[float, int]:
        tx, ty = self.world.xy(addr)
        d = float(abs(tx - self.x) + abs(ty - self.y))   # Manhattan path
        self.total_distance += d
        frm = self.y * self.world.arena_w + self.x
        self.x, self.y = tx, ty
        return d, frm

    def read(self, addr: int) -> int:
        d, frm = self._fly_to(addr)
        v = self.world.sense(self.lane, addr)
        self.n_reads += 1
        if self.log is not None:
            self.log.append(FlightRecord("READ", addr & _MASK32, v, frm,
                                         self.y * self.world.arena_w + self.x, d, self.lane))
        return v

    def write(self, addr: int, value: int) -> None:
        d, frm = self._fly_to(addr)
        self.world.deposit(self.lane, addr, value)
        self.n_writes += 1
        if self.log is not None:
            self.log.append(FlightRecord("WRITE", addr & _MASK32, value & _MASK32, frm,
                                         self.y * self.world.arena_w + self.x, d, self.lane))


# =========================================================================== #
# THE VM MEMORY ADAPTER — a DROP-IN for Fp64WholeFullISAVM.mem (SortedWholeCAMMemory).
# Exposes exactly read(query_addr)/write(addr,val,active) on (B,) fp64 tensors, but
# backed by the World + one FlyAgent PER LANE.  This is where the CAM is REPLACED:
# instead of a searchsorted over a sorted key index (content-addressing in a data
# structure), each lane's agent FLIES to the address and senses/deposits.
# =========================================================================== #
class _BaseWorldMemory:
    """Common adapter: per-lane byte-cells sensed/deposited by moving agents.

    IMPORTANT — WORD vs BYTE.  The c4 VM's CAM stores VALUE-PER-SLOT: a write of a
    32-bit word to address ``a`` makes ``read(a)`` return that whole word (NOT 4
    separate byte cells).  The ``_CAMemShim`` then masks to a byte for 1-byte loads.
    To stay byte-identical to the CAM we keep the SAME value-per-slot convention:
    the world cell at ``a`` holds whatever whole value was last deposited there.
    (The spatial layout still maps ``a`` to a single tile — the value at that tile
    is the whole slot value, exactly as the CAM slot held it.)"""

    def __init__(self, B: int, device, dtype=DT, keep_log: bool = False):
        self.B = B
        self.device = device
        self.dtype = dtype
        self.keep_log = keep_log
        self.log: List[FlightRecord] = [] if keep_log else None
        self._world = None
        self._agents: List = []

    # ---- the CAM interface the VM calls ----
    def write(self, addr: torch.Tensor, val: torch.Tensor, active: torch.Tensor):
        a32 = addr.round().to(torch.int64) & _MASK32
        v32 = val.round().to(torch.int64) & _MASK32
        act = active > 0.5
        for b in range(self.B):
            if not bool(act[b]):
                continue
            self._agents[b].write(int(a32[b].item()), int(v32[b].item()))

    def read(self, query_addr: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        q32 = query_addr.round().to(torch.int64) & _MASK32
        for b in range(self.B):
            out[b] = float(self._agents[b].read(int(q32[b].item())))
        return out

    # ---- flight statistics ----
    def flight_stats(self, lane: int = 0) -> dict:
        ag = self._agents[lane]
        return {
            "reads": ag.n_reads, "writes": ag.n_writes,
            "accesses": ag.n_reads + ag.n_writes,
            "total_flight_distance": ag.total_distance,
            "occupied_cells": self._world.occupied(lane),
        }


class WorldMemory(_BaseWorldMemory):
    """Abstract-grid World memory: 1-D pointer per lane."""

    def __init__(self, B: int, device, dtype=DT, keep_log: bool = False):
        super().__init__(B, device, dtype, keep_log)
        self._world = World(B)
        self._agents = [FlyAgent(self._world, lane=b, log=self.log) for b in range(B)]


class SpatialWorldMemory(_BaseWorldMemory):
    """Spatial-arena World memory: 2-D (x,y) agent per lane, Manhattan flight."""

    def __init__(self, B: int, device, dtype=DT, keep_log: bool = False,
                 arena_w: int = 1 << 16):
        super().__init__(B, device, dtype, keep_log)
        self._world = SpatialWorld(B, arena_w=arena_w)
        self._agents = [SpatialFlyAgent(self._world, lane=b, log=self.log)
                        for b in range(B)]
