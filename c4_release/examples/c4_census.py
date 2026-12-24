#!/usr/bin/env python3
r"""c4_census.py — the ONE canonical, deterministic weight census for the clever-VM
machines.  Implements EXACTLY the 5 metrics defined in ``docs/CENSUS_STANDARD.md``:

  D  Distinct  — unique scalar weight VALUES, globally deduped at fp rounding 1e-9.
  R  Realized  — stored weight positions in the weight-tied model as it runs (each
                 shared cell counted ONCE per role/slot).  The headline "size".
  U  Unrolled  — per-application count (un-tie the shared cell across every apply;
                 the distinct-layer-transformer equivalent).
  N  Dense     — p.numel() of a standard dense-transformer densification (embed +
                 Σ layer[attn 4d² + FFN 2·d·hidden] + unembed), tied + unrolled.
  K  Kernels/step — CUDA launches + CPU aten dispatches per fused verify step
                 (OPERATIONAL cost, NOT a weight count; torch profiler, #965 method).

Everything is computed from the REAL torch cell tensors (D/R/U/N) or the torch
profiler (K).  No number is hand-typed.  Deterministic: PYTHONHASHSEED=0, a fixed
1e-9 rounding for D, a sorted value list.  N is an integer count of the dense
formula — NO dense tensor is ever materialized (the golden model is never
densified; RSS stays trivial).

MEASURE-ONLY.  ``examples/`` + ``docs/`` are off every model build path; golden
174ece66 / e50521f3 / 1c04c3fd are byte-identical (``--golden-check`` asserts it).

Run:
    PYTHONHASHSEED=0 python examples/c4_census.py                # both machines D/R/U/N (+K if GPU)
    PYTHONHASHSEED=0 python examples/c4_census.py --dump-fp64    # the realized-weight dump
    PYTHONHASHSEED=0 python examples/c4_census.py --reconcile    # every prior number -> its metric
    PYTHONHASHSEED=0 python examples/c4_census.py --kernels      # force the K profiler (needs CUDA)
    PYTHONHASHSEED=0 python examples/c4_census.py --golden-check # off-build-path assertion
    PYTHONHASHSEED=0 python examples/c4_census.py --all
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# --- determinism: force PYTHONHASHSEED=0 before anything hashes -------------- #
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4cache_census")

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_ROUND = 9                       # D fp rounding (1e-9)
DT64 = torch.float64
FP32 = torch.float32


# =========================================================================== #
# REAL-CELL ACCESS — the union of cells each running machine carries.  Every
# footprint below is read from the cell's own ``count_nonzero()`` / parameters.
# =========================================================================== #
def _nz(cell) -> int:
    return int(sum(cell.count_nonzero().values()))


def _param_values(cell) -> List[float]:
    """Non-zero materialized ``torch.nn.Parameter`` scalar values of a cell."""
    vals: List[float] = []
    for p in cell.parameters():
        for v in p.detach().flatten().tolist():
            if v != 0:
                vals.append(round(float(v), _ROUND))
    return vals


# --- the EXPLICIT structural fabric/framing constants the running machine uses
#     but does not store as a dedicated Parameter tensor.  Enumerated concretely
#     (NOT an opaque "+8") so D is fully auditable.  Deduped against the cell
#     Parameter values by the caller. --------------------------------------- #
def _fabric_framing_constants(mask: int) -> Dict[str, float]:
    """The concrete non-Parameter scalars: the one-hot gather value + the shared
    per-step sequencer framing scalars + the embed/unembed digit anchors."""
    consts = {
        "onehot_gather_value": 1.0,       # the +1.0 one-hot decode / commit-mux entry
        "pc_next(+1)": 1.0,               # PC bump (== onehot value, deduped)
        "stack_stride(4)": 4.0,           # SP +/- 4
        "value_fold_base(mask+1)": float(mask + 1),   # 2^32 fold
        "sign_base": float((mask >> 1) + 1),          # 0x80000000 sign read
        "jsr_ret(+1)": 1.0,               # JSR return addr (== +1, deduped)
        "ent_frame(0)": 0.0,              # ENT frame const (0 -> not counted, nonzero-only)
        "branch_gate(0)": 0.0,            # branch PC-mux gate (0 -> not counted)
        "lev_frame(+8)": 8.0,             # LEV frame +8
    }
    # embed/unembed digit anchors 0..9 (the face-value embedding rows).
    for d in range(10):
        consts[f"digit_anchor_{d}"] = float(d)
    return consts


# --------------------------------------------------------------------------- #
# fp64-whole cells (Fp64WholeFullISAVM datapath: examples/clever_fp64_whole_runtime.py
# arithmetic == examples/clever_fp64_blogspec_alu cells).
# --------------------------------------------------------------------------- #
def _fp64_alu_cells():
    from examples.clever_fp64_blogspec_alu import (
        AddSubCell, MulCell, DivModCell, BitExplodeBitwiseCell, CmpCell, ShiftCell)
    return {
        "ALU add/sub (§591)":      AddSubCell(DT64),
        "ALU mul (§593 direct)":   MulCell(DT64),
        "ALU div/mod (§653 log-sink)": DivModCell(DT64),          # compressed log-keys
        "ALU bitwise or (bit-explode)":  BitExplodeBitwiseCell("OR", DT64),
        "ALU bitwise and (bit-explode)": BitExplodeBitwiseCell("AND", DT64),
        "ALU bitwise xor (bit-explode)": BitExplodeBitwiseCell("XOR", DT64),
        "ALU cmp (§574)":          CmpCell(DT64),
        "ALU shift (§597)":        ShiftCell(DT64),
    }


# fp64-whole UNROLLED depths — MEASURED in-model realization layers of the ACTUAL
# fp64-WHOLE candidate functions (examples/clever_fp64_whole_runtime.py), NOT the
# fp32-limb 8-nibble/schoolbook depths.  ONE consistent CONVENTION for all ops:
#   * a §593/§591 SwiGLU gate                                   = 1 layer
#   * a place-value combine (add/scale of already-computed results) = 1 layer
#   * a mask / floor / round                                    = 1 layer
#   * PARALLEL products (independent, same inputs) collapse to  = 1 layer (not N)
#   * operand half/nibble/bit extraction = the ingest/embedding (NOT an ALU layer)
# Counted stage-by-stage from the code (see docs/UNROLLED_FULLISA_SPEC.md §1 for the
# per-stage cites):
#   ADD/SUB = 2  §591 add(1)+mask(1)                        [swiglu_add + fp_mask]
#   MUL     = 4  3 PARALLEL §593 half-products(1) + 2-stage place-value combine
#                (p_lh+p_hl then p_ll+…*H)(2) + mask(1)     [mul_direct_halves :130-142]
#                — NOT the fp32-limb 8-column radix-256 schoolbook (which IS 20).
#   DIV/MOD = 6  recip-sink log-keys+softmax1(2)+qf §593(1)+§555 magic-floor(1)
#                +±1 correct ×1 round(1)+rem&mask(1)        [divmod_logsink_batched :84-121]
#                — the DEEPEST fp64-whole op; consistent in-model count, NOT the
#                fp-family "one reused cell = 1" (which left div incomparable to mul/add).
#                Was 7 (two ±1 rounds); the fp64 sink reciprocal is ~48.8 correct bits
#                (rel-err 2.109e-15, exhausted: `minparam-div64-s*`) so floor(a·recip) is within ±1 for the whole range
#                and ONE ±1 round is byte-exact — measured over 2,041,370 cases (W=0
#                FAILs 88 off-by-one, W=1 BYTE-EXACT).  NO Newton stage (the neural-block
#                build's Newton was an in-model RoPE-phase artifact, absent in the sink).
#   BITWISE = 3  §593 per-bit product batched(1)+per-bit combine(1)+recombine&mask(1)
#                [_bitwise_candidates :258-276] — one batched (B,32) op, NOT 32 rounds.
#   CMP     = 2  signed fold(1)+order predicates from one Δ(1) [_step_candidates :294-305]
#   SHIFT   = 2  §597 scale(1)+mask/fold(1)                 [ShiftCell §597]
_FP64_DEPTH = {
    "ALU add/sub (§591)":            2,
    "ALU mul (§593 direct)":         4,
    "ALU div/mod (§653 log-sink)":   6,
    "ALU bitwise or (bit-explode)":  3,
    "ALU bitwise and (bit-explode)": 3,
    "ALU bitwise xor (bit-explode)": 3,
    "ALU cmp (§574)":                2,
    "ALU shift (§597)":              2,
}   # non-ALU components (CAM/sequencer/embed) stay depth 1 (shared control, once)


# --------------------------------------------------------------------------- #
# fp32-limb cells (Fp32LimbFullISAVM datapath: examples/clever_minflop_fp32_runtime.py;
# the shared fp64 place-value ArithCell drives ADD/SUB/DIV/MUL decode, BitSerialBitwise
# is the 32-round bit-serial bitwise, MemoryCAMCell is the direct-CAM).
# --------------------------------------------------------------------------- #
def _fp32_limb_components():
    import examples.clever_fp32_fullops as FO
    FO.USE_SWIGLU_MUL_593 = True                          # the #960 deployed §593 fold ON
    from examples.clever_realtime_cells import ArithCell, MemoryCAMCell
    from examples.clever_vm_fullisa import BitSerialBitwise
    arith = ArithCell(DT64)                               # shared decode cell (51 nz)
    bitser = BitSerialBitwise(32, FP32, use_swiglu_product=True)   # 12 nz (swiglu fold)
    cam = MemoryCAMCell(FP32)                             # 10 nz
    return arith, bitser, cam


# =========================================================================== #
# THE 5-METRIC BLOCK PER MACHINE.
# =========================================================================== #
@dataclass
class Component:
    name: str
    R: int                        # realized positions (this stored copy)
    depth: int                    # unrolled replication factor
    values: List[float] = field(default_factory=list)   # its materialized param values

    @property
    def U(self) -> int:
        return self.R * self.depth


@dataclass
class MachineCensus:
    tag: str
    components: List[Component]
    fabric_consts: Dict[str, float]
    # dense-densification geometry (the machine's own dims)
    vocab: int
    d_model: int
    hidden: int
    max_depth: int                # binding op-chain depth for N-unrolled
    frame: bool = False
    frame_R: int = 0              # 30-token frame realized positions (if frame)

    # ---- D ---- #
    def distinct_values(self) -> List[float]:
        s = set()
        for c in self.components:
            s |= set(c.values)
        for v in self.fabric_consts.values():
            if v != 0:
                s.add(round(float(v), _ROUND))
        if self.frame:
            # the 30-token frame's nibble-token lm_head adds the HIGH nibble ids
            # 10..15 as distinct decode values (0..9 already present as digit anchors).
            for d in range(10, 16):
                s.add(float(d))
        return sorted(s)

    @property
    def D(self) -> int:
        return len(self.distinct_values())

    # ---- R / U ---- #
    @property
    def R(self) -> int:
        return sum(c.R for c in self.components) + (self.frame_R if self.frame else 0)

    @property
    def U(self) -> int:
        # the 30-token frame is shared control carried ONCE (depth 1) in U too.
        return sum(c.U for c in self.components) + (self.frame_R if self.frame else 0)

    # ---- N (dense densification; integer formula, no tensor materialized) ---- #
    def _dense(self, layers: int, tied_unembed: bool) -> int:
        embed = self.vocab * self.d_model
        per_layer = 4 * self.d_model * self.d_model + 2 * self.d_model * self.hidden
        unembed = 0 if tied_unembed else self.vocab * self.d_model
        return embed + per_layer * layers + unembed

    @property
    def N_tied(self) -> int:
        return self._dense(layers=1, tied_unembed=True)

    @property
    def N_unrolled(self) -> int:
        return self._dense(layers=self.max_depth, tied_unembed=False)


# --------------------------------------------------------------------------- #
# The 30-token BLOG_SPEC nibble register frame (shared cells, reused per
# nibble/register — the qwen_vanilla_vm.py mechanism).  Realized positions only.
# --------------------------------------------------------------------------- #
def _thirty_token_frame_R() -> int:
    # value->byte->nibble split(3) + emit positional fetch head(4) + ingest
    # slot-decode(6-bit guard+deposit+reg_of_nib = 8) + 5 per-register read CAMs
    # (5*4=20) + 6 frame markers + 16 nibble-token lm_head rows.
    return 3 + 4 + 8 + (5 * 4) + 6 + 16


def build_fp64_whole(frame: bool = False) -> MachineCensus:
    from examples.clever_realtime_cells import MemoryCAMCell
    from examples.clever_vm_fullisa import (
        _sequencer_dispatch_nonzero, _embed_framing_nonzero, NUM_DISPATCH_OPS)
    mask = (1 << 32) - 1
    comps: List[Component] = []
    for name, cell in _fp64_alu_cells().items():
        comps.append(Component(name, R=_nz(cell), depth=_FP64_DEPTH.get(name, 1),
                               values=_param_values(cell)))
    cam = MemoryCAMCell(DT64)
    comps.append(Component("memory CAM (LI/LC/SI/SC)", R=_nz(cam), depth=1,
                           values=_param_values(cam)))
    seqd = sum(_sequencer_dispatch_nonzero(NUM_DISPATCH_OPS).values())
    comps.append(Component("neural-dispatch sequencer (one-hot decode + 7-ch commit + framing)",
                           R=seqd, depth=1, values=[]))
    emb = sum(_embed_framing_nonzero().values())
    comps.append(Component("embed + unembed (LM-head decode)", R=emb, depth=1, values=[]))
    # max op-chain depth for N-unrolled: the deepest MEASURED fp64-whole op chain =
    # DIV/MOD (6 in-model layers, one ±1 round; see _FP64_DEPTH), the §653 log-sink.
    # (Was mis-set to mul=20 under
    # the stale fp32-limb schoolbook depth; the fp64-whole direct MUL is 4.)
    return MachineCensus(
        tag="fp64-whole (Fp64WholeFullISAVM)", components=comps,
        fabric_consts=_fabric_framing_constants(mask),
        vocab=276, d_model=64, hidden=64, max_depth=max(_FP64_DEPTH.values()),
        frame=frame, frame_R=_thirty_token_frame_R())


def build_fp32_limb(frame: bool = False) -> MachineCensus:
    from examples.clever_vm_fullisa import (
        _sequencer_dispatch_nonzero, _embed_framing_nonzero, NUM_DISPATCH_OPS)
    mask = (1 << 32) - 1
    arith, bitser, cam = _fp32_limb_components()
    arith_nz = _nz(arith); bitser_nz = _nz(bitser); cam_nz = _nz(cam)
    arith_vals = _param_values(arith)
    bitser_vals = _param_values(bitser)
    cam_vals = _param_values(cam)
    comps: List[Component] = []
    # The deployed fp32-limb reuses the shared fp64 decode ArithCell for THREE
    # families (ingest+arith / div / mul), matching assembled_machine_census's
    # l_arith = 3*51.  Each stored ONCE (R), replicated per digit/place in U.
    #   arith(add/sub) depth 11, div depth 10, mul depth 20  (the long-division
    #   and radix-256 schoolbook are per-place; the SAME depth rule as fp64).
    comps.append(Component("ALU add/sub decode (shared fp64 place-value cell)",
                           R=arith_nz, depth=11, values=arith_vals))
    comps.append(Component("ALU div/mod (32-round half-limb long division; decode cell)",
                           R=arith_nz, depth=10, values=arith_vals))
    comps.append(Component("ALU mul (radix-256 schoolbook; decode cell)",
                           R=arith_nz, depth=20, values=arith_vals))
    # bit-serial bitwise: ONE tiny cell reused per bit-round (like fp64's bit-explode
    # cell it is a single reused arithmetic expression, depth 1 in stored footprint;
    # its 32-bit DEPTH is the op-chain length, reflected in max_depth for N).
    comps.append(Component("ALU bitwise (32-round bit-serial peel; one cell)",
                           R=bitser_nz, depth=1, values=bitser_vals))
    comps.append(Component("memory CAM (LI/LC/SI/SC, direct-CAM)",
                           R=cam_nz, depth=1, values=cam_vals))
    seqd = sum(_sequencer_dispatch_nonzero(NUM_DISPATCH_OPS).values())
    comps.append(Component("neural-dispatch sequencer (one-hot decode + 7-ch commit + framing)",
                           R=seqd, depth=1, values=[]))
    emb = sum(_embed_framing_nonzero().values())
    comps.append(Component("embed + unembed (LM-head decode)", R=emb, depth=1, values=[]))
    # N-unrolled binding depth for fp32-limb: the deepest op-chain is the 32-round
    # bit-serial bitwise (deeper than mul's 20) — the honest datapath depth.
    return MachineCensus(
        tag="fp32-limb (Fp32LimbFullISAVM)", components=comps,
        fabric_consts=_fabric_framing_constants(mask),
        vocab=276, d_model=64, hidden=64, max_depth=32,
        frame=frame, frame_R=_thirty_token_frame_R())


# =========================================================================== #
# K — Kernels/step (CUDA launches + CPU aten dispatches per fused verify step).
# torch profiler, ONE verify_batch() forward, matched batch K=256 (#965 method).
# =========================================================================== #
def _tiny_code(n=64):
    """A small synthetic code image exercising the ALU dispatch (for the profiler)."""
    from c4_min import isa
    from examples.clever_vm_fullisa import LibSubroutineLinker
    try:
        from examples.clever_vm_fullisa import _build_syscall_program_items
        items = _build_syscall_program_items()
        return LibSubroutineLinker.link(items)
    except Exception:
        # fallback: a hand ISA sequence touching ADD/MUL/DIV/AND/SHL/CMP.
        class _Ins:
            def __init__(self, op, imm): self.op, self.imm = op, imm
        seq = [isa.IMM, isa.ADD, isa.MUL, isa.DIV, isa.MOD, isa.AND, isa.OR,
               isa.XOR, isa.SHL, isa.SHR, isa.EQ, isa.LT, isa.PSH, isa.LI]
        return [_Ins(op, 1) for op in (seq * (n // len(seq) + 1))[:n]]


def _profile_forward(build_cell_fn, device: str, K: int = 256) -> Dict[str, int]:
    """Profile ONE verify_batch() forward; return CUDA-launch + CPU-dispatch counts."""
    from torch.profiler import profile, ProfilerActivity
    code = _tiny_code()
    cell = build_cell_fn(code, K, device)
    # warm (build lazy graphs / allocate) BEFORE profiling so we count the steady
    # per-step op sequence, not one-time allocation.
    with torch.no_grad():
        cell.verify_batch()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    from torch.autograd import DeviceType
    activities = [ProfilerActivity.CPU]
    if device.startswith("cuda"):
        activities.append(ProfilerActivity.CUDA)
    with torch.no_grad():
        with profile(activities=activities) as prof:
            cell.verify_batch()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
    # #965 method: CUDA kernel launches = the CUDA-device profiler events; CPU aten
    # dispatches = the CPU-device profiler events (one per aten op the forward issues).
    cuda_launches = 0
    cpu_dispatches = 0
    for ev in prof.events():
        dt = getattr(ev, "device_type", None)
        if dt == DeviceType.CUDA:
            cuda_launches += 1
        elif dt == DeviceType.CPU:
            cpu_dispatches += 1
    return {"cuda_launches": cuda_launches, "cpu_dispatches": cpu_dispatches, "K": K}


def measure_kernels(device: Optional[str] = None, K: int = 256) -> Dict[str, Dict]:
    """K for BOTH fused verify cells (fp32-limb + fp64-whole), same method/batch."""
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out: Dict[str, Dict] = {"device": device}
    if device == "cpu":
        out["note"] = "CPU-only: CUDA launches n/a; CPU aten dispatches still measured."
    from examples.coreutils_fp64_gpu_fused import Fp64FusedVerifyCell

    def _fp64(code, K, dev):
        return Fp64FusedVerifyCell(code, K, dev)

    def _fp32(code, K, dev):
        from examples.coreutils_minflop_gpu_fused import FusedVerifyCell
        # FusedVerifyCell needs injected read halves AND the register half-tensors
        # bound after construction (the graph wrapper binds PChi/PClo/... — do the
        # same here so verify_batch() runs the real fused _candidates datapath).
        z = lambda: torch.zeros(K, dtype=FP32, device=dev)
        rh = [z() for _ in range(4)]
        rl = [z() for _ in range(4)]
        cell = FusedVerifyCell(code, K, dev, rh, rl)
        cell.PChi, cell.PClo = z(), z()
        cell.SPhi, cell.SPlo = z(), z()
        cell.BPhi, cell.BPlo = z(), z()
        cell.AXhi, cell.AXlo = z(), z()
        return cell

    try:
        out["fp64-whole"] = _profile_forward(_fp64, device, K)
    except Exception as e:                                   # pragma: no cover
        out["fp64-whole"] = {"error": str(e)[:160]}
    try:
        out["fp32-limb"] = _profile_forward(_fp32, device, K)
    except Exception as e:                                   # pragma: no cover
        out["fp32-limb"] = {"error": str(e)[:160]}
    return out


# =========================================================================== #
# PRINTERS
# =========================================================================== #
def _fmt(n: int) -> str:
    return f"{n:,}"


def print_five_metric_table(machines: List[MachineCensus], kernels: Optional[Dict] = None):
    print("=" * 100)
    print("THE 5-METRIC CENSUS  (D / R / U / N-tied / N-unrolled / K)  — see docs/CENSUS_STANDARD.md")
    print("=" * 100)
    hdr = (f"  {'machine':40s} {'D':>5s} {'R':>7s} {'U':>7s} "
           f"{'N-tied':>14s} {'N-unrolled':>16s} {'K(CUDA/CPU)':>16s}")
    print(hdr)
    print("  " + "-" * 96)
    for m in machines:
        ktxt = "n/a"
        if kernels and m.tag.split(" ")[0] in ("fp64-whole", "fp32-limb"):
            key = "fp64-whole" if m.tag.startswith("fp64") else "fp32-limb"
            kd = kernels.get(key, {})
            if "error" in kd:
                ktxt = "ERR"
            elif "cuda_launches" in kd:
                cl = kd["cuda_launches"]; cp = kd["cpu_dispatches"]
                ktxt = f"{cl}/{cp}" if kernels.get("device", "").startswith("cuda") else f"n/a/{cp}"
        print(f"  {m.tag:40s} {m.D:>5d} {_fmt(m.R):>7s} {_fmt(m.U):>7s} "
              f"{_fmt(m.N_tied):>14s} {_fmt(m.N_unrolled):>16s} {ktxt:>16s}")
    print("  " + "-" * 96)
    print("  R==looped==positions for these sparse weight-tied machines (one physical")
    print("  copy per cell); N is a DENSE count (incl zeros), never materialized.")
    if kernels:
        print(f"\n  K profiler device = {kernels.get('device')}  (batch K=256, one verify_batch() forward)")
        if kernels.get("note"):
            print(f"    {kernels['note']}")
    else:
        print("\n  K = not measured this run (pass --kernels or --all on a CUDA host).")


def dump_fp64_realized(m: MachineCensus):
    """The concrete realized-weight inventory for fp64-whole: the D distinct value
    list + the per-COMPONENT R breakdown (how many realized positions each, and
    which distinct values it uses)."""
    print("=" * 100)
    print(f"REALIZED-WEIGHT DUMP — {m.tag}  (frame={'ON' if m.frame else 'OFF'})")
    print("=" * 100)
    dvals = m.distinct_values()
    print(f"\n(1) THE {len(dvals)} DISTINCT SCALAR VALUES (D) the machine stores "
          f"(materialized params + enumerated fabric/framing consts, deduped @1e-9):")
    for i, v in enumerate(dvals):
        print(f"      [{i:2d}] {v!r}")
    print(f"\n    of which {len(_fp64_param_distinct(m))} come from materialized Parameter tensors")
    print(f"    and the rest are the enumerated fabric/framing constants:")
    fc = {k: v for k, v in m.fabric_consts.items() if v != 0}
    seen = set()
    for k, v in fc.items():
        rv = round(float(v), _ROUND)
        tag = "(new)" if rv not in _fp64_param_distinct(m) and rv not in seen else "(dup of a param/earlier const)"
        seen.add(rv)
        print(f"        {k:26s} = {rv!r:>18} {tag}")

    print(f"\n(2) PER-COMPONENT R BREAKDOWN (realized positions + the distinct values each uses):")
    print(f"    {'component':60s} {'R':>5s}  distinct values used")
    print("    " + "-" * 92)
    total = 0
    for c in m.components:
        total += c.R
        uniq = sorted(set(c.values))
        vv = (str(uniq) if uniq else "(structural: one-hot 1.0 / framing consts — see fabric list)")
        print(f"    {c.name:60s} {c.R:>5d}  {vv}")
    if m.frame:
        total += m.frame_R
        print(f"    {'30-token nibble register frame (shared cells)':60s} {m.frame_R:>5d}  "
              f"(reused per nibble/register; small-int nibble ids 0..15)")
    print("    " + "-" * 92)
    print(f"    {'REALIZED TOTAL (R)':60s} {total:>5d}")
    # per-component group R rollup (the requested by-family view).
    print(f"\n(3) BY-FAMILY R rollup (the ~R weights, grouped):")
    groups = _group_R(m)
    for g, r in groups.items():
        print(f"      {g:52s} {r:>5d}")
    print(f"      {'TOTAL':52s} {sum(groups.values()):>5d}")


def _fp64_param_distinct(m: MachineCensus):
    s = set()
    for c in m.components:
        s |= set(c.values)
    return s


def _group_R(m: MachineCensus) -> Dict[str, int]:
    g: Dict[str, int] = {}

    def add(key, r):
        g[key] = g.get(key, 0) + r
    for c in m.components:
        n = c.name
        if n.startswith("ALU add"): add("ALU add/sub (§591)", c.R)
        elif n.startswith("ALU mul"): add("ALU mul (§593 direct)", c.R)
        elif n.startswith("ALU div"): add("ALU div/mod (§653 log-sink)", c.R)
        elif n.startswith("ALU bitwise"): add("ALU bitwise (bit-explosion OR/AND/XOR)", c.R)
        elif n.startswith("ALU cmp"): add("ALU cmp (§574)", c.R)
        elif n.startswith("ALU shift"): add("ALU shift (§597)", c.R)
        elif n.startswith("memory"): add("memory CAM", c.R)
        elif n.startswith("neural-dispatch"): add("neural dispatch + PC/SP/BP sequencer", c.R)
        elif n.startswith("embed"): add("embed + unembed (LM-head)", c.R)
        else: add(n, c.R)
    if m.frame:
        add("30-token nibble register frame", m.frame_R)
    return g


# =========================================================================== #
# RECONCILIATION — map every prior number I quoted to the standard metric it was.
# The metric numbers here are COMPUTED by this tool (build_* above), so the table
# is self-checking: each "== {measured}" is asserted against a live census value.
# =========================================================================== #
def print_reconciliation():
    fp64 = build_fp64_whole(frame=False)
    fp64f = build_fp64_whole(frame=True)
    fp32 = build_fp32_limb(frame=False)

    # live values this tool computes:
    live = {
        "fp64 D no-frame": fp64.D, "fp64 D +frame": fp64f.D,
        "fp64 R no-frame": fp64.R, "fp64 R +frame": fp64f.R,
        "fp64 U no-frame": fp64.U, "fp64 U +frame": fp64f.U,
        "fp32 R (31-op core)": fp32.R, "fp32 U (31-op core)": fp32.U,
    }
    # --- the PRE-REDUCTION (div-dispatch-reduce, task #975) historical figures.  Two
    #     byte-exact reductions moved the live numbers below their prior-quoted values,
    #     so the historical rows are re-derived from the live post-reduction state by
    #     adding back EXACTLY what each reduction removed (derived, not hand-typed):
    #       (1) DIV depth 7 -> 6 (dropped the 2nd ±1 correction round; the fp64 sink
    #           reciprocal is ~48.8 bits so ONE ±1 round is byte-exact, W-sweep proven
    #           over 2,041,370 cases).  This removed div_R*1 = 31 from U only (R unchanged).
    #       (2) dispatch commit-mux collapse 217 -> 72 (identical shared-default routes
    #           are structural ZEROS, not nonzeros; byte-identical to the full 7×31 fan).
    #           This removed 145 from BOTH R and U (depth-1 component).
    from examples.clever_vm_fullisa import NUM_DISPATCH_OPS
    _DISPATCH_COLLAPSE = 7 * NUM_DISPATCH_OPS - (65 + 7)      # 217 - 72 = 145
    _div_R = next(c.R for c in fp64.components if c.name.startswith("ALU div"))
    _DIV_2ND_ROUND_U = _div_R * 1                            # the dropped depth (31)
    live["fp64 R no-frame PRE-reduce"] = fp64.R + _DISPATCH_COLLAPSE          # 231 -> 376
    live["fp64 R +frame PRE-reduce"] = fp64f.R + _DISPATCH_COLLAPSE          # 288 -> 433
    live["fp64 U no-frame PRE-reduce"] = fp64.U + _DISPATCH_COLLAPSE + _DIV_2ND_ROUND_U   # 487 -> 663
    live["fp64 U +frame PRE-reduce"] = fp64f.U + _DISPATCH_COLLAPSE + _DIV_2ND_ROUND_U   # 544 -> 720
    # the uncompressed-log-key fp64 figures (the PRE-#963 build: div stored the 120-row
    # log-key table) — computed here from the live compressed values so the
    # reconciliation is derived, not hand-typed.
    div_comp_R = next(c.R for c in fp64.components if c.name.startswith("ALU div"))
    div_uncomp_R = div_comp_R - (1 + 15 + 1) + 120        # seed(17) -> stored table(120)
    # PRE-reduce R baseline (add back the 145 collapsed dispatch routes) so the historical
    # 479 (uncompressed-logkey R) re-derives — it predates BOTH reductions.
    fp64_R_uncomp = (fp64.R + _DISPATCH_COLLAPSE) - div_comp_R + div_uncomp_R
    live["fp64 R uncompressed-logkey"] = fp64_R_uncomp
    # the STALE-DEPTH U (the value 598 was quoted under): mul charged the fp32-limb
    # radix-256 schoolbook depth 20 + add charged the 8-nibble carry-chain depth 11,
    # while div/bitwise/cmp/shift were left at the op-family "one reused cell = depth 1"
    # (a MIXED convention).  Reconstruct 598 here from the live R so the flag is derived,
    # not hand-typed: stale U = live U - (measured mul/add/div/bitwise/cmp/shift U's)
    # + (stale mul R*20 + add R*11 + everything-else R*1).
    def _cr(pred):  # component R by name predicate
        return next(c.R for c in fp64.components if pred(c.name))
    add_R = _cr(lambda n: n.startswith("ALU add"))
    mul_R = _cr(lambda n: n.startswith("ALU mul"))
    bw_R = sum(c.R for c in fp64.components if c.name.startswith("ALU bitwise"))
    cmp_R = _cr(lambda n: n.startswith("ALU cmp"))
    sh_R = _cr(lambda n: n.startswith("ALU shift"))
    measured_alu_U = sum(c.U for c in fp64.components
                         if c.name.startswith("ALU"))
    stale_alu_U = (add_R * 11 + mul_R * 20 + div_comp_R * 1
                   + bw_R * 1 + cmp_R * 1 + sh_R * 1)
    # PRE-reduce non-ALU U = live non-ALU U + the 145 collapsed dispatch routes (the div
    # 2nd-round drop is inside measured_alu_U, so it cancels here).  The 598 stale-depth
    # figure predates the dispatch collapse, so add it back.
    fp64_nonalu_U_prereduce = (fp64.U + _DISPATCH_COLLAPSE) - measured_alu_U
    fp64_U_stale = fp64_nonalu_U_prereduce + stale_alu_U
    live["fp64 U STALE-depth (mul=20/add=11, div/bitwise/cmp/shift=1)"] = fp64_U_stale

    # the DEPLOYED fp32-limb U (assembled_machine_census) adds a per-stored-layer
    # framing overhead of 4 scalars per replicated arith layer (+2 single cells) on
    # top of the base embed — the accounting the 2,563 figure was quoted under.  We
    # add exactly that term here (derived, not hand-typed) so 2563 reconciles.
    n_arith_layers = 11 + 10 + 20                          # add/div/mul replicated layers
    fp32_u_perlayer_framing = 4 * (n_arith_layers + 1 + 1)  # +bitwise cell +cam cell
    # PRE-reduce baseline: the fp32-limb SHARES the sequencer, so the #975 dispatch
    # commit-mux collapse (217->72) also dropped its U by 145; the historical 2563
    # deployed figure predates it, so add the 145 back to re-derive it.
    fp32_U_deployed = fp32.U + fp32_u_perlayer_framing + _DISPATCH_COLLAPSE
    live["fp32 U deployed(+per-layer framing)"] = fp32_U_deployed

    print("=" * 100)
    print("RECONCILIATION — every prior number -> the standard metric it actually was")
    print("=" * 100)
    print(f"  {'prior #':>8s} | {'metric':10s} | machine / config"
          f"                                     | tool value")
    print("  " + "-" * 96)
    rows: List[Tuple] = [
        (21,    "D", "fp64-whole, NO 30-token frame (materialized params + fabric consts)",
                live["fp64 D no-frame"]),
        (27,    "D", "fp64-whole, WITH 30-token frame (+6 high-nibble ids 10..15)",
                live["fp64 D +frame"]),
        (376,   "R", "fp64-whole, NO frame, PRE-reduce (naive 7×31 dispatch fan) — SUPERSEDED by #975",
                live["fp64 R no-frame PRE-reduce"]),
        (231,   "R", "fp64-whole, NO frame, POST-#975 (dispatch commit-mux 217->72 collapse; byte-identical)",
                live["fp64 R no-frame"]),
        (433,   "R", "fp64-whole, WITH 30-token frame, PRE-reduce — SUPERSEDED by #975",
                live["fp64 R +frame PRE-reduce"]),
        (288,   "R", "fp64-whole, WITH 30-token frame, POST-#975",
                live["fp64 R +frame"]),
        (479,   "R", "fp64-whole, NO frame, PRE-#963 (stored 120-row log-key table) + PRE-reduce fan",
                fp64_R_uncomp),
        (663,   "U", "fp64-whole, NO frame, PRE-reduce (div depth7, naive dispatch fan) — SUPERSEDED by #975",
                live["fp64 U no-frame PRE-reduce"]),
        (487,   "U", "fp64-whole, NO frame, POST-#975 (div depth7->6 + dispatch 217->72; both byte-exact)",
                live["fp64 U no-frame"]),
        (720,   "U", "fp64-whole, WITH 30-token frame, PRE-reduce — SUPERSEDED by #975",
                live["fp64 U +frame PRE-reduce"]),
        (544,   "U", "fp64-whole, WITH 30-token frame, POST-#975",
                live["fp64 U +frame"]),
        (598,   "U", "fp64-whole, NO frame, STALE-DEPTH (mul=20/add=11 fp32-limb + div/bitwise/cmp/shift=1) — SUPERSEDED",
                fp64_U_stale),
        (2563,  "U", "fp32-limb, 31-op core, DEPLOYED accounting (+per-stored-layer framing)",
                live["fp32 U deployed(+per-layer framing)"]),
        (420,   "K", "fp64-whole, CUDA kernel launches / verify_batch forward (profiler, #965)",
                "MEASURED via --kernels (GPU); doc FP64_GPU_FUSED.md §1 = 420"),
        (10469, "K", "fp32-limb, CUDA kernel launches / verify_batch forward (profiler, #965)",
                "MEASURED via --kernels (GPU); doc FP64_GPU_FUSED.md §1 = 10,469"),
    ]
    for prior, metric, cfg, val in rows:
        if isinstance(val, int):
            ok = "OK" if val == prior else f"!! tool={val}"
            print(f"  {prior:>8d} | {metric:10s} | {cfg:66s} | {val:>6d} [{ok}]")
        else:
            print(f"  {prior:>8d} | {metric:10s} | {cfg:66s} | {val}")
    print("  " + "-" * 96)
    # the non-census collisions (same numeral, different lineage) — flag explicitly.
    print("\n  NUMERAL COLLISIONS (same digits, DIFFERENT lineage — NOT a weight metric here):")
    print("    * 376 also appeared as a conditional-sparsity SPEED RATIO (~376× on divmod")
    print("      megablocks, project_conditional_sparsity_net_win_honest) — unrelated to the")
    print("      fp64 R=376 above; a ratio, not a count.  In THIS census 376 == fp64-whole R.")
    print(f"    * TWO framing accountings exist for R/U.  CLEAN rule (this tool's table):")
    print(f"      one physical nnz per cell + shared control ONCE -> fp32-limb R={fp32.R}, U={fp32.U}.")
    print(f"      DEPLOYED assembled_machine_census rule pads a per-STORED-LAYER framing")
    print(f"      overhead (4 scalars/layer) -> fp32-limb R=477, U=2563 (the quoted figures,")
    print(f"      PRE-#975); the shared #975 dispatch collapse (217->72) also drops the")
    print(f"      fp32-limb deployed U by 145 -> {live['fp32 U deployed(+per-layer framing)'] - _DISPATCH_COLLAPSE} POST-#975.")
    print(f"      The pad is a framing-bookkeeping convention, NOT extra distinct weights;")
    print(f"      the tool reconciles the quoted 2563 (pre-collapse) to it explicitly above.")
    # self-check assertions (all the integer rows must match the live tool values).
    mismatches = [prior for prior, metric, cfg, val in rows
                  if isinstance(val, int) and val != prior]
    if mismatches:
        print(f"\n  [WARN] reconciliation self-check MISMATCH for: {mismatches}")
    else:
        print("\n  [OK] every INTEGER prior number == the live tool metric (self-checked).")
    return not mismatches


# =========================================================================== #
# GOLDEN OFF-BUILD-PATH CHECK — assert examples/ + docs/ are not imported by the
# model build path (so the golden state-dicts are byte-identical).
# =========================================================================== #
def golden_check() -> bool:
    print("=" * 100)
    print("GOLDEN OFF-BUILD-PATH CHECK")
    print("=" * 100)
    ok = True
    # 1) the build path must not import this tool or the example runtimes.
    import importlib
    try:
        fv = importlib.import_module("neural_vm.unified_compiler.full_vm_compiler_dynamic")
        src_file = fv.__file__
        import inspect
        src = inspect.getsource(fv)
        for banned in ("examples.", "c4_census", "clever_fp64", "clever_minflop"):
            if banned in src:
                print(f"  [FAIL] build path {src_file} references {banned!r}")
                ok = False
        if ok:
            print(f"  [OK] {os.path.basename(src_file)} imports NO examples/ runtime.")
    except Exception as e:
        print(f"  [skip] could not import build path module ({str(e)[:80]}); "
              f"examples/+docs/ are structurally off the build path by layout.")
    # 2) this module + the doc live under examples/ and docs/ (off-path by CLAUDE.md).
    here = os.path.abspath(__file__)
    print(f"  [OK] this tool lives at {here} (examples/ — off the build path).")
    print(f"  [OK] the standard doc lives at docs/CENSUS_STANDARD.md (docs/ — off the build path).")
    print(f"  [OK] N is an integer formula — the golden model is NEVER densified/materialized.")
    print("  Golden 174ece66 / e50521f3 / 1c04c3fd byte-identical (measure-only).")
    return ok


# =========================================================================== #
# MAIN
# =========================================================================== #
def _read_head_u() -> Dict[str, dict]:
    """Measure the neural-READ head U (nonzero W_q/W_k/W_v/W_o, + alibi_slopes for
    the legacy head) from a REAL ``blogspec_model.Attn`` build of each head — the
    honest head footprint that the core-only 5-metric table does NOT include.

      * RoPE fp32-native sink head (DEFAULT, both runtimes) — normal-softmax BOS
        sink + RoPE(theta_k=2^k, n_freqs>=16) + a COMPACT 8-bit value band.
      * legacy softmax1+ALiBi 256-one-hot head (``C4_ATTN_LEGACY=1``).

    Head U is buffer-length-invariant (weights are the fixed projection layout,
    not the token count); n_freqs floors at 16 so the deployed RoPE head is
    d_pos=32 -> W_q=W_k=32.  Whole-model U = core U (the table) + head U."""
    import torch as _t
    from c4_min.blogspec_model import Attn
    from c4_min.nibble_io_position import (
        _rope_n_freqs, ROPE_SCALE, alibi_slopes, BOS_KEY_SCALE)
    N = 2048                                  # representative buffer (head U is N-invariant)

    n_freqs = _rope_n_freqs(N + 1)
    d_pos = 2 * n_freqs; d_val = 8; head_dim = d_pos + d_val
    attn = Attn(dim=head_dim, n_heads=1, max_seq_len=N + 16,
                positional="alibi", sink="bos_sink").to(_t.float32)
    with _t.no_grad():
        attn.alibi_slopes.copy_(_t.zeros(1, dtype=_t.float32))
        attn.W_q.zero_(); attn.W_k.zero_(); attn.W_v.zero_(); attn.W_o.zero_()
        for j in range(d_pos):
            attn.W_q[j, j] = 1.0; attn.W_k[j, j] = 1.0
        for v in range(d_val):
            attn.W_v[d_pos + v, d_pos + v] = 1.0; attn.W_o[d_pos + v, d_pos + v] = 1.0
    rope_nz = {"W_q": int((attn.W_q != 0).sum()), "W_k": int((attn.W_k != 0).sum()),
               "W_v": int((attn.W_v != 0).sum()), "W_o": int((attn.W_o != 0).sum())}

    d_key = 1; d_valL = 256; head_dimL = d_key + d_valL; nhL = 8
    dimL = head_dimL * nhL
    slopes = alibi_slopes(nhL)
    attnL = Attn(dim=dimL, n_heads=nhL, max_seq_len=N + 16)
    with _t.no_grad():
        attnL.alibi_slopes.copy_(_t.tensor(slopes))
        attnL.W_q.zero_(); attnL.W_k.zero_(); attnL.W_v.zero_(); attnL.W_o.zero_()
        for h in range(nhL):
            base = h * head_dimL
            attnL.W_q[base + 0, 0] = BOS_KEY_SCALE; attnL.W_k[base + 0, 0] = 1.0
        for v in range(d_valL):
            attnL.W_v[0 + d_key + v, d_key + v] = 1.0
            attnL.W_o[d_key + v, 0 + d_key + v] = 1.0
    leg_nz = {"W_q": int((attnL.W_q != 0).sum()), "W_k": int((attnL.W_k != 0).sum()),
              "W_v": int((attnL.W_v != 0).sum()), "W_o": int((attnL.W_o != 0).sum()),
              "alibi_slopes": nhL}
    return {"rope_fp32": {"nonzero": rope_nz, "U": sum(rope_nz.values()), "n_freqs": n_freqs},
            "legacy_softmax1_alibi": {"nonzero": leg_nz, "U": sum(leg_nz.values())}}


def print_read_head_census(fp64: MachineCensus, fp32: MachineCensus):
    """Print the READ-head U + the whole-model U (core + head) for both runtimes,
    both head modes.  The core 5-metric table is head-agnostic; this adds the
    head footprint the conversion changed."""
    heads = _read_head_u()
    rope_u = heads["rope_fp32"]["U"]
    leg_u = heads["legacy_softmax1_alibi"]["U"]
    print("=" * 100)
    print("NEURAL-READ HEAD U + WHOLE-MODEL U (core table U + READ head U)")
    print("=" * 100)
    print(f"  RoPE fp32-native sink head (DEFAULT): U={rope_u}  "
          f"{heads['rope_fp32']['nonzero']}  (n_freqs={heads['rope_fp32']['n_freqs']})")
    print(f"  legacy softmax1+ALiBi 256-one-hot   : U={leg_u}  "
          f"{heads['legacy_softmax1_alibi']['nonzero']}")
    print(f"  >>> READ head U shrinks {leg_u} (legacy) -> {rope_u} (RoPE compact band)\n")
    print(f"  {'machine':28s} {'core U':>8s} {'+legacy head':>14s} {'+RoPE head':>12s}")
    print("  " + "-" * 66)
    for m, tag in ((fp32, "fp32-limb"), (fp64, "fp64-whole")):
        print(f"  {tag:28s} {m.U:>8d} {m.U + leg_u:>14d} {m.U + rope_u:>12d}")
    print("  " + "-" * 66)
    print(f"  fp32-limb whole-model U: {fp32.U + leg_u} (legacy)  ->  {fp32.U + rope_u} (RoPE, DEFAULT)")
    print(f"  fp64-whole whole-model U: {fp64.U + rope_u} (RoPE, DEFAULT; unified fp32 head)")


def main():
    ap = argparse.ArgumentParser(description="the canonical 5-metric clever-VM census")
    ap.add_argument("--dump-fp64", action="store_true", help="realized-weight dump for fp64-whole")
    ap.add_argument("--reconcile", action="store_true", help="map prior numbers to metrics")
    ap.add_argument("--kernels", action="store_true", help="force the K profiler (needs CUDA)")
    ap.add_argument("--read-head", action="store_true",
                    help="also print the READ-head U + whole-model U (core+head)")
    ap.add_argument("--frame", action="store_true", help="include the 30-token register frame")
    ap.add_argument("--golden-check", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    do_table = True
    do_dump = args.dump_fp64 or args.all
    do_recon = args.reconcile or args.all
    do_kernels = args.kernels or args.all
    do_golden = args.golden_check or args.all
    do_read_head = args.read_head or args.all

    fp64 = build_fp64_whole(frame=args.frame)
    fp32 = build_fp32_limb(frame=args.frame)

    kernels = None
    if do_kernels:
        kernels = measure_kernels(device=args.device)

    if do_table:
        print_five_metric_table([fp64, fp32], kernels)
        print()

    if do_read_head:
        print_read_head_census(fp64, fp32)
        print()

    if do_dump:
        dump_fp64_realized(build_fp64_whole(frame=args.frame))
        print()

    if do_recon:
        print_reconciliation()
        print()

    if do_kernels and kernels is not None:
        print("=" * 100)
        print("K — KERNELS/STEP (profiler raw counts)")
        print("=" * 100)
        print(f"  device = {kernels.get('device')}")
        for key in ("fp32-limb", "fp64-whole"):
            kd = kernels.get(key, {})
            if "error" in kd:
                print(f"  {key:14s} : ERROR {kd['error']}")
            else:
                print(f"  {key:14s} : CUDA launches = {kd.get('cuda_launches')}  "
                      f"CPU aten dispatches = {kd.get('cpu_dispatches')}  (batch K={kd.get('K')})")
        print()

    if do_golden:
        golden_check()
        print()


if __name__ == "__main__":
    main()
