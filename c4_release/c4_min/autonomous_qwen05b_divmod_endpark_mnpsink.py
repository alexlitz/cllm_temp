"""OPT-IN fix for the step-2 STK zero-read: memory-row flags from the emitted marker.

Wraps the canonical END-park build (autonomous_qwen05b_divmod_endpark) and,
only when ``mnp_sink_fix=True`` (the default of THIS module's build; the
canonical module is untouched), rewires two flags.  ``build(mnp_sink_fix=False)``
returns weights byte-identical to the canonical build (tests/test_mnpsink_fix.py
checks the state-dict hash against the package manifest).

Defect (docs/FIX_05B_STEP2_STK_BYTE.md).  The memcam (L22 head 7) ranks keys
by  exact address match 8 G^2  >  emitted-zero sink 7.96 G^2  >  one-nibble
mismatch (7 + cos(pi/8)) G^2, so the sink's gain may err by only ~+0.5 %.
The sink flag G_MNPE (row 33 of a non-store frame) and the store-key flag G_MEME
(rows 30..33 of a store frame) are computed in the L3 FFN from the FETCHED
opcode (G_MNPE = unit(msel33 - LST), LST = unit(store op_dim) with threshold
0.5).  On the SEED frame (prompt) the L1 pcb0 head's previous-PC distance
(34 + offset) lands on instruction 0's immediate byte 3, so seed rows fetch
op = CAM(PC = imm0 >> 24).  If that is a near-tie involving a store op (PSH
weight 0.39..0.5), LST sits in SiLU's negative lobe (-0.007..-0.01), G_MNPE
becomes 1.014..1.02 and the seed sink outscores the real store key: the next
load (STK at step 2 of IMM a; PSH; IMM b; ...) reads 0.

Fix: derive both flags from the frame's emitted MEM marker, which is MST on
store frames and MNP otherwise (the seed frame's marker is MNP).  The L0 heads
mval5..mval8 (q-heads 7..10; Delta 5..8; byte-row queries; keys = MEM markers)
already copy the marker's MID one-hot into value lanes.
  * G_MNPE := MNP lane of mval8 (Delta 8 = row 33) via one o_proj entry; the L3
    unit is removed.  G_MNPE = sum_i p_i [token_i == MNP] <= 1 by softmax
    convexity (MID lane is exactly 1.0, v/o weights 1.0): the sink can never
    exceed its designed 7.96 G^2, whatever the fetch produced.
  * NMNP (new channel, the first unused residual channel) := MNP lanes of
    mval5..mval8 (rows 30..33 of a non-store frame), and every G_MEME unit
    for MVAL rows 30..33 gets gate -2*NMNP: with NMNP ~ 1 the gate is
    40*(2 - 1.5 - 2) = -60, silu(-60) ~ 0, so no non-store frame (the seed in
    particular) can carry a store key; on store frames NMNP ~ 0 and the unit is
    unchanged.  Without this, JSR-first programs (seed fetch = JSR exactly)
    would have a row 33 that is both store key and sink (REC lane 3R instead
    of R: +2 R^2 = 0.26 G^2, i.e. a sink scoring above an exact match).
Unchanged: the SI/SC early AX-row keys (offsets 6..9) - no marker is visible
there yet; see the doc's residual-hazard note.
"""
from __future__ import annotations

from . import autonomous_qwen05b_divmod_endpark as _EP
from . import autonomous_qwen05b_v2_fixes as _FX

_DIVMOD = _EP._DIVMOD
MVAL_HEADS, VL_MID, A_GATE = _FX.MVAL_HEADS, _FX.VL_MID, _FX.A_GATE


def __getattr__(name):
    return getattr(_EP, name)


def apply_mnp_sink_fix(vm):
    return _FX.apply_mnp_sink_fix(vm, _DIVMOD)


def build(device=None, verbose=False, phasecomp=True, mnp_sink_fix=True):
    # v1 base: this module is the opt-in fix 1 alone (v2 = endpark.build(version=2)).
    vm = _EP.build(device=None, verbose=verbose, phasecomp=phasecomp, version=1)
    if mnp_sink_fix:
        apply_mnp_sink_fix(vm)
    if device:
        vm.model.to(device)
    return vm
