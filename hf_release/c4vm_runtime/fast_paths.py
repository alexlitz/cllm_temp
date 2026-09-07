"""fast_paths.py -- the concrete FAST-PATH kernels the guarded dispatcher dispatches
into, pulled/adapted from the branch kernels named in the brief:

  * render fold macro-ops (FIXEDMUL / FIXEDDIV) -- byte-exact native references
    from ``c4_min.doom_render_fold`` (branch ``doom-sparsevm-megafold``).  These
    are the ``fold_fn`` the ``RenderFoldSuperinstr`` guard probes against their
    unfolded C-body reference.
  * op-homogeneous gather (opcode-MoE routing) -- the stable-sort-by-opcode
    dispatch from ``_agent_minflop_opgather_step`` (branch ``doom-minflop-opgather``),
    abstracted here to the datapath-selection primitive so the runtime can route a
    batch of VM lanes to homogeneous per-op sub-batches (block-skipping absent ops).

The heavy full-model builds (PackedVM / Fp32LimbFullISAVM / the d3200-131L vanilla
Qwen) are NOT imported here -- they OOM the process (dense d3200/131L ~10.8B).  The
guarded dispatcher operates on the FFN / emit / VM-step ALGEBRA these kernels
implement, which is self-contained.  Where a branch kernel's pure reference is
importable (the render-fold fixed-point bodies), we re-export it directly so the
guard probes the REAL macro-op, not a re-implementation.
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# --- render fold: pull the REAL byte-exact fixed-point macro-op references ------
# c4_min.doom_render_fold ships FixedMul / FixedDiv2 / FixedDiv as pure 32-bit
# two's-complement references (byte-exact to the ported C bodies).  We re-export
# them as the macro-op ``fold_fn`` and provide the ``unfold_fn`` (a plain-Python
# re-derivation of the same C body) so the ``RenderFoldSuperinstr`` guard can probe
# fold==unfold before taking the macro.
# Make the repo root importable so ``c4_min`` resolves even when this package is
# imported as a plain script (Python puts the script dir, not the repo root, on
# sys.path[0]).  hf_release/ is two levels up from this file; the repo root is one
# more.  We add both candidates defensively.
_THIS = os.path.dirname(os.path.abspath(__file__))
for _up in (os.path.dirname(os.path.dirname(_THIS)),          # <repo>/c4_release
            os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))):  # <repo>
    if os.path.isdir(os.path.join(_up, "c4_min")) and _up not in sys.path:
        sys.path.insert(0, _up)

FIXEDMUL, FIXEDDIV, RENDSEG, MAPPLANE, RENDBSP = 50, 51, 52, 53, 54
try:
    from c4_min.doom_render_fold import (
        fixed_mul as fold_fixed_mul,
        fixed_div2 as fold_fixed_div2,
        fixed_div as fold_fixed_div,
        FIXEDMUL, FIXEDDIV, RENDSEG, MAPPLANE, RENDBSP,
    )
    HAVE_RENDER_FOLD = True
except Exception:  # pragma: no cover -- render fold not on the path
    HAVE_RENDER_FOLD = False
    # Fallback: the pure-Python fixed-point bodies are defined below (unfold_*),
    # so the macro-op fold_fn still resolves to a correct reference even without
    # the branch module -- the guard probes fold==unfold either way.
    def fold_fixed_mul(a, b):
        return unfold_fixed_mul(a, b)

    def fold_fixed_div2(a, b):
        return unfold_fixed_div2(a, b)

    def fold_fixed_div(a, b):  # pragma: no cover
        return unfold_fixed_div2(a, b)

_MASK32 = 0xFFFFFFFF
_SIGN = 0x80000000


def _sx(v: int) -> int:
    v &= _MASK32
    return v - (1 << 32) if v & _SIGN else v


# ---- UNFOLDED reference bodies (the loop the macro replaces) -------------------
# These are the plain per-instruction C bodies (what the VM would decode step by
# step); the macro-op ``fold_fn`` claims to reproduce their exact 32-bit result.
# The guard probes fold(a,b) == unfold(a,b) before taking the macro.
def unfold_fixed_mul(a: int, b: int) -> int:
    """The FixedMul C body, computed the long way (no fold)."""
    A = _sx(a); B = _sx(b)
    ah = A >> 16; al = A & 65535
    bh = B >> 16; bl = B & 65535
    r = ((ah * bh) & _MASK32) << 16
    r = (r + ah * bl + bh * al) & _MASK32
    r = (r + (((al * bl) >> 16) & 65535)) & _MASK32
    return r & _MASK32


def unfold_fixed_div2(a: int, b: int) -> int:
    """The FixedDiv2 48-iteration bit-serial C body (unfolded loop)."""
    A = _sx(a); B = _sx(b)
    neg = 0
    if A < 0:
        A = (0 - A) & _MASK32; neg += 1
    else:
        A &= _MASK32
    if B < 0:
        B = (0 - B) & _MASK32; neg += 1
    else:
        B &= _MASK32
    bb = B & _MASK32
    q = 0; rem = 0; i = 47
    while i >= 0:
        bit = (_sx(A) >> (i - 16)) & 1 if i >= 16 else 0
        rem = ((rem << 1) | bit) & _MASK32
        q = (q << 1) & _MASK32
        fr = (rem ^ 0x80000000) & _MASK32
        fb = (bb ^ 0x80000000) & _MASK32
        if _sx(fr) >= _sx(fb):
            rem = (rem - bb) & _MASK32
            q = (q | 1) & _MASK32
        i -= 1
    q &= _MASK32
    if (neg & 1) == 1:
        q = (0 - q) & _MASK32
    return q & _MASK32


# Default probe inputs covering sign/overflow/boundary corners of the fixed-point
# ops (the same corners the branch harness verifies): positive, negative, INT_MIN,
# large, small, zero-ish.
FIXEDMUL_PROBES: List[Tuple[int, int]] = [
    (0x00010000, 0x00020000), (0xFFFF0000, 0x00010000),
    (0x7FFFFFFF, 0x00010000), (0x80000000, 0x00010000),
    (0x00008000, 0x00008000), (0x12345678, 0x0000ABCD),
    (0x00000000, 0x11111111), (0xDEADBEEF, 0x00010000),
]
FIXEDDIV_PROBES: List[Tuple[int, int]] = [
    (0x00020000, 0x00010000), (0xFFFE0000, 0x00010000),
    (0x00010000, 0x00030000), (0x7FFF0000, 0x00020000),
    (0x80000000, 0x00010000), (0x12345678, 0x00098765),
    (0x00000001, 0x7FFFFFFF), (0xDEADBEEF, 0x0000CAFE),
]


def render_macro_pairs():
    """Return the list of (name, fold_fn, unfold_fn, probes) render macro-ops the
    guard can spot-verify.  Only the LEAF fixed-point ops have a self-contained
    on-VM reference; the whole-function folds (RENDSEG/MAPPLANE/RENDBSP) are
    verified against a per-frame CPU draft, not a closed-form body, so they are
    listed for the dispatcher but carry no closed-form ``unfold_fn`` here."""
    if not HAVE_RENDER_FOLD:
        return []
    return [
        ("FIXEDMUL", fold_fixed_mul, unfold_fixed_mul, FIXEDMUL_PROBES),
        ("FIXEDDIV", fold_fixed_div2, unfold_fixed_div2, FIXEDDIV_PROBES),
    ]


# ======================================================================== #
#  Op-homogeneous gather primitive (opcode-MoE routing, WEIGHT-AGNOSTIC).   #
#                                                                          #
#  Given a batch of live opcodes per lane, produce the stable-sorted        #
#  homogeneous groups + segment bounds so the runtime runs each PRESENT     #
#  op's datapath ONCE on its lane-slice, block-skipping absent ops.  This   #
#  is the routing skeleton from `_agent_minflop_opgather_step._opgather_step`#
#  without the CleverVM state dependency -- the datapath the caller plugs in.#
# ======================================================================== #
def opcode_route(op_ids):
    """Stable-sort lanes by opcode -> (order, inverse, segments).

    ``op_ids``: 1-D integer tensor of the live opcode per lane.
    Returns:
      order    -- permutation putting lanes into contiguous homogeneous groups.
      inv      -- inverse permutation (scatter back to lane order).
      segments -- list of (opcode, start, end) for each PRESENT opcode.

    Absent opcodes produce no segment (block-skip): their datapath NEVER runs.
    Byte-exact / weight-agnostic -- pure host-side routing, no weight change."""
    import torch
    op_i = op_ids.round().to(torch.int64) if op_ids.dtype.is_floating_point else op_ids.to(torch.int64)
    B = op_i.numel()
    order = torch.argsort(op_i, stable=True)
    ops_sorted = op_i[order]
    inv = torch.empty_like(order)
    inv[order] = torch.arange(B, device=op_i.device)
    # segment bounds via run-length on the sorted opcodes
    segments = []
    if B > 0:
        uniq, counts = torch.unique_consecutive(ops_sorted, return_counts=True)
        start = 0
        for op, c in zip(uniq.tolist(), counts.tolist()):
            segments.append((int(op), start, start + int(c)))
            start += int(c)
    return order, inv, segments


__all__ = [
    "HAVE_RENDER_FOLD",
    "fold_fixed_mul", "fold_fixed_div2", "fold_fixed_div",
    "unfold_fixed_mul", "unfold_fixed_div2",
    "FIXEDMUL_PROBES", "FIXEDDIV_PROBES", "render_macro_pairs",
    "opcode_route",
    "FIXEDMUL", "FIXEDDIV", "RENDSEG", "MAPPLANE", "RENDBSP",
]
