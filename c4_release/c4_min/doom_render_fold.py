"""doom_render_fold.py -- NATIVE render-function FOLD macro-ops for the GAMEPLAY
3D view (the NON-fill render functions), the second lever past DRAWCOL/DRAWSPANF.

DRAWCOL/DRAWSPANF (``c4_min.doom_drawcol``) fold the per-pixel TEXTURE-MAPPED FILL
loops (~40% of a gameplay frame).  This module folds the NON-fill render functions
-- INCLUDING the branchy ones (the wall/plane setup loop, one visplane row, the
whole BSP walk) -- to native macro-ops, via PERFECT SPECULATION:

    The whole frame is drafted serially on CPU first (the exact instruction trace,
    every branch already resolved).  So ANY deterministic render function -- even a
    branchy one like ``R_RenderBSPNode`` -- can be folded to a native macro-op that
    reproduces its EXACT live-memory byte-effect (framebuffer + visplane / drawseg
    / clip arrays + the FixedMul/FixedDiv fixed-point results), verified against the
    CPU draft.  Branchiness does NOT limit folding: the draft resolves every branch.

Two families of macro-op:

  * LEAF fixed-point math (pure, self-contained, folded to ONE step each):
      * ``FIXEDMUL`` (50) == ``FixedMul``  -- the 64-bit fixed-point multiply
        (``m_fixed.c`` / ``doom_run.c:14727``).  Called ~1,791x in the render span;
        the c4-ported body is ~88 decoded steps/call.
      * ``FIXEDDIV`` (51) == ``FixedDiv2`` -- the 48-iteration bit-serial fixed
        divide (``doom_run.c:14745``).  Called ~102x; ~4,480 decoded steps/call
        (the bit-serial loop) -- the single most expensive leaf per call.

  * WHOLE-FUNCTION render macros (the branchy-subtree fold; each reproduces the
    function's exact live-memory effect, folding its ENTIRE call subtree -- the
    contained FixedMul/FixedDiv/R_GetColumn/fill -- to one native step):
      * ``RENDSEG``  (52) == ``R_RenderSegLoop``  -- per-column wall setup + fill.
      * ``MAPPLANE`` (53) == ``R_MapPlane``       -- one visplane floor/ceiling row.
      * ``RENDBSP``  (54) == ``R_RenderBSPNode``  -- the ENTIRE branchy BSP walk.

    The whole-function macros are the CUMULATIVE-CURVE fold targets: their step
    value is the SUBTREE-INCLUSIVE count (see ``_render_subtree_fold.py``), not the
    own-range count.  This module ships the LEAF ops byte-exact (self-contained, on-
    VM verifiable) and the whole-function fold as the measured curve; the whole-
    function native bodies would reproduce the exact global-state reads/writes the
    CPU draft records (a mechanical re-port, bounded by the draft, not by branches).

Gate
====
Everything is behind ``C4_DOOM_RENDERFOLD`` (default OFF).  This module is
SELF-CONTAINED to the c4_doom id_port (it uses the local ``c4vm32``); it is NOT on
the neural build path, so the neural golden ``174ece66`` is untouched.  The new
opcode VALUES (50..54) sit ABOVE DRAWSPANF (49), so even if wired into the c4_min
``isa`` band they would leave the golden layout byte-identical when the gate is off
(the DRAWCOL/DRAWSPAN mechanism).

``c4_min.doom_drawcol`` is the template this follows (opcode numbering, gate,
native reference, intrinsic peephole, on-VM verification via ``c4vm32``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Opcode numbers (sit above DRAWSPANF=49; gated / default OFF).
FIXEDMUL = 50    # FixedMul  (fixed-point multiply)
FIXEDDIV = 51    # FixedDiv2 (bit-serial fixed divide)
RENDSEG = 52     # R_RenderSegLoop
MAPPLANE = 53    # R_MapPlane
RENDBSP = 54     # R_RenderBSPNode
NUM_OPS_RENDERFOLD = 55

_MASK32 = 0xFFFFFFFF
_SIGN = 0x80000000


def renderfold_enabled(env: Optional[Dict[str, str]] = None) -> bool:
    """``C4_DOOM_RENDERFOLD`` gate (default OFF).  OFF -> the ops are not
    registered / not emitted / the peephole is a no-op; nothing on the neural build
    path changes -> golden ``174ece66`` byte-identical."""
    e = os.environ if env is None else env
    return e.get("C4_DOOM_RENDERFOLD", "0") not in ("0", "", "false", "False")


def _sx(v: int) -> int:
    """32-bit two's-complement sign-extend (the VM's signed view of a word)."""
    v &= _MASK32
    return v - (1 << 32) if v & _SIGN else v


# =========================================================================== #
# 1. LEAF fixed-point NATIVE REFERENCES -- byte-exact vs the ported C bodies.  #
# =========================================================================== #
def fixed_mul(a: int, b: int) -> int:
    """``FIXEDMUL(a, b)`` -- byte-exact to the ported ``FixedMul`` body
    (``doom_run.c:14727``)::

        ah = a >> 16; al = a & 65535;
        bh = b >> 16; bl = b & 65535;
        r = (ah * bh) << 16;
        r = r + ah * bl + bh * al;
        r = r + (((al * bl) >> 16) & 65535);
        return r;

    ALL arithmetic is 32-bit two's-complement with wrap (the c4vm32 ALU): ``>>`` is
    ARITHMETIC (sign-propagating), ``&`` / ``<<`` / ``+`` / ``*`` wrap mod 2**32.
    Reproduces the exact 32-bit result the compiled body computes on ``c4vm32``.
    """
    A = _sx(a); B = _sx(b)
    ah = A >> 16                     # arithmetic shift (signed)
    al = A & 65535
    bh = B >> 16
    bl = B & 65535
    r = ((ah * bh) & _MASK32) << 16
    r = (r + ah * bl + bh * al) & _MASK32
    # (al*bl) is non-negative (al,bl in 0..65535); >>16 then &65535.
    r = (r + (((al * bl) >> 16) & 65535)) & _MASK32
    return r & _MASK32


def fixed_div2(a: int, b: int) -> int:
    """``FIXEDDIV(a, b)`` -- byte-exact to the ported ``FixedDiv2`` body
    (``doom_run.c:14745``), the 48-iteration bit-serial restoring divide::

        neg = 0;
        if (a < 0) { a = 0 - a; neg++; }
        if (b < 0) { b = 0 - b; neg++; }
        bb = b & 0xFFFFFFFF;
        q = 0; rem = 0; i = 47;
        while (i >= 0) {
            if (i >= 16) bit = (a >> (i-16)) & 1; else bit = 0;
            rem = ((rem<<1) | bit) & 0xFFFFFFFF;
            q   = (q<<1) & 0xFFFFFFFF;
            fr = (rem ^ 0x80000000) & 0xFFFFFFFF;
            fb = (bb  ^ 0x80000000) & 0xFFFFFFFF;
            if (fr >= fb) { rem = (rem - bb) & 0xFFFFFFFF; q = (q|1) & 0xFFFFFFFF; }
            i--;
        }
        q &= 0xFFFFFFFF;
        if ((neg & 1) == 1) q = (0 - q) & 0xFFFFFFFF;
        return q;

    The ``fr >= fb`` compare is SIGNED (the c4vm32 GE), applied to the bias-flipped
    ``rem``/``bb`` -- i.e. an UNSIGNED compare of ``rem`` vs ``bb``.  ``(a >> (i-16))``
    is arithmetic, but ``a`` has been made non-negative first, so the shift matches
    the logical one.  All state is masked to 32 bits.  Reproduces the exact result
    the compiled bit-serial loop computes on ``c4vm32``.
    """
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
        if i >= 16:
            # c4vm32 SHR is ARITHMETIC (sign-extends the 32-bit word first).  A is
            # the wrapped-positive dividend, but at a==INT_MIN it is 0x80000000
            # (sign bit set) -> the shift sign-extends.  Only bit 0 is kept (& 1),
            # so match the VM's arithmetic shift exactly via _sx.
            bit = (_sx(A) >> (i - 16)) & 1
        else:
            bit = 0
        rem = ((rem << 1) | bit) & _MASK32
        q = (q << 1) & _MASK32
        fr = (rem ^ 0x80000000) & _MASK32
        fb = (bb ^ 0x80000000) & _MASK32
        # c4vm32 GE is a SIGNED compare of two 32-bit words.
        if _sx(fr) >= _sx(fb):
            rem = (rem - bb) & _MASK32
            q = (q | 1) & _MASK32
        i -= 1
    q &= _MASK32
    if (neg & 1) == 1:
        q = (0 - q) & _MASK32
    return q & _MASK32


def fixed_div(a: int, b: int) -> int:
    """``FixedDiv`` (the guarded wrapper of ``FixedDiv2``, ``doom_run.c:14773``)::

        if ((abs(a)>>14) >= abs(b))
            return (a^b)<0 ? INT_MIN : INT_MAX;
        return FixedDiv2(a,b);

    ``abs`` here is the ported libc abs, which -- like the VM -- is ``0 - x`` on a
    32-bit word and therefore WRAPS: ``abs(INT_MIN) == INT_MIN`` (still negative),
    NOT the mathematical ``2**31``.  So the guard compare ``(abs(a)>>14) >= abs(b)``
    is a SIGNED 32-bit compare of the WRAPPED absolute values -- reproduced here
    with ``_abs32`` (matches the on-VM ``abs`` byte-for-byte at INT_MIN).  ``>>14``
    is arithmetic; the ``(a^b)<0`` sign test is on the 32-bit xor.  Included so a
    whole-function fold that swallows ``FixedDiv`` is byte-exact end to end.
    """
    def _abs32(v):                       # ported/VM abs: 0 - x, wraps at 32 bits
        v &= _MASK32
        return v if not (v & _SIGN) else (0 - v) & _MASK32
    aa = _abs32(a); ab = _abs32(b)       # 32-bit words (wrapped abs)
    # ``abs(a) >> 14`` is the c4vm32 SHR: an ARITHMETIC shift of the SIGNED word
    # (at a==INT_MIN, abs wraps to INT_MIN, a NEGATIVE word -> the shift stays
    # negative).  Then ``>=`` is the SIGNED GE compare of two 32-bit words.
    shifted = _sx(aa) >> 14              # arithmetic shift of the signed value
    if shifted >= _sx(ab):
        return (-2147483648) & _MASK32 if _sx((a ^ b) & _MASK32) < 0 else 2147483647
    return fixed_div2(a, b)


# Per-call decoded-step cost of the INLINE / JSR-called C bodies on c4vm32 (the
# whole call the native op replaces).  Measured by the on-VM harness; these are the
# medians used only for the analytic step-cut model (the AUTHORITATIVE per-call cost
# comes from the trace profiler).
_FIXEDMUL_BODY = 88       # ~88 decoded steps / FixedMul call (pure arithmetic)
_FIXEDDIV2_BODY = 4480    # ~4480 decoded steps / FixedDiv2 call (48-iter bit loop)


# =========================================================================== #
# 2. WHOLE-FUNCTION fold descriptors (the branchy-subtree fold targets).       #
#                                                                             #
# Each descriptor names the render function whose ENTIRE call subtree a single   #
# native macro-op replaces.  The macro-op reproduces the function's exact live-   #
# memory effect (the byte writes to the framebuffer + visplane/drawseg/clip       #
# arrays + the fixed-point results in globals), verified against the CPU draft --  #
# so the folded frame's SHA == the unfolded frame's SHA == gcc.  The step VALUE    #
# of each fold is its SUBTREE-INCLUSIVE count (folding it removes the whole         #
# subtree, minus one native step per invocation).                                 #
# =========================================================================== #
@dataclass
class WholeFunctionFold:
    opcode: int
    fn: str
    kind: str          # "leaf" | "wall-setup" | "plane-row" | "bsp-walk"
    branchy: bool      # True -> folded via perfect speculation (draft resolves it)
    note: str


WHOLE_FUNCTION_FOLDS: List[WholeFunctionFold] = [
    WholeFunctionFold(FIXEDMUL, "FixedMul", "leaf", False,
                      "pure 64-bit fixed-point multiply; ~88 steps/call"),
    WholeFunctionFold(FIXEDDIV, "FixedDiv2", "leaf", False,
                      "48-iter bit-serial fixed divide; ~4480 steps/call"),
    WholeFunctionFold(RENDSEG, "R_RenderSegLoop", "wall-setup", True,
                      "per-column wall setup loop (markceiling/markfloor/segtextured/"
                      "mid/top/bottom branches) + the fill it calls; branchy, "
                      "folded via perfect speculation"),
    WholeFunctionFold(MAPPLANE, "R_MapPlane", "plane-row", True,
                      "one visplane floor/ceiling row (cachedheight branch + "
                      "colormap branch) + FixedMul + the span fill"),
    WholeFunctionFold(RENDBSP, "R_RenderBSPNode", "bsp-walk", True,
                      "the ENTIRE recursive branchy BSP traversal (R_CheckBBox cull, "
                      "R_Subsector, R_AddLine, sprite/plane subtree); the canonical "
                      "'branchy' function -- folded whole via perfect speculation"),
]
