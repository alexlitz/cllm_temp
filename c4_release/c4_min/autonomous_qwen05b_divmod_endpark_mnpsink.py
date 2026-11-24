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

import torch

from . import autonomous_qwen05b_divmod_endpark as _EP

_DIVMOD = _EP._DIVMOD
MVAL_HEADS = {5: 7, 6: 8, 7: 9, 8: 10}   # Delta -> L0 q-head (base: H(0, 7 + (j - 5)))
VL_MID = 8                                # base value-lane offset of the MID one-hot
A_GATE = 40.0                             # base FFN.unit gate slope


def __getattr__(name):
    return getattr(_EP, name)


def _reads(model, layer, channel):
    lay = model.model.layers[layer]
    return any(bool((w[:, channel] != 0).any()) for w in (
        lay.self_attn.q_proj.weight, lay.self_attn.k_proj.weight, lay.self_attn.v_proj.weight,
        lay.mlp.gate_proj.weight, lay.mlp.up_proj.weight))


def _channel_unused(model, channel):
    if bool((model.model.embed_tokens.weight[:, channel] != 0).any()):
        return False
    for L, lay in enumerate(model.model.layers):
        if _reads(model, L, channel):
            return False
        if bool((lay.self_attn.o_proj.weight[channel] != 0).any()) or \
           bool((lay.mlp.down_proj.weight[channel] != 0).any()):
            return False
    return True


def apply_mnp_sink_fix(vm):
    B, model = vm.B, vm.model
    HD = _DIVMOD.HD
    m = _DIVMOD.MID_NAMES.index("MNP")
    mid_mnp = B.MID[0] + m
    att = model.model.layers[0].self_attn
    mlp3 = model.model.layers[3].mlp
    gmnpe, gmeme = B.G_MNPE[0], B.G_MEME[0]
    # --- structural checks: we patch exactly what the docstring names -------
    for delta, h in MVAL_HEADS.items():
        assert float(att.v_proj.weight[(h // 7) * HD + VL_MID + m, mid_mnp]) == 1.0
        assert float(att.o_proj.weight[B.ROLE[0] + _DIVMOD.ROLE_NAMES.index("MVAL"),
                                       h * HD + VL_MID + m]) == 1.0
    mnpe_units = torch.nonzero(mlp3.down_proj.weight[gmnpe] != 0).reshape(-1).tolist()
    assert len(mnpe_units) == 1, mnpe_units
    u = mnpe_units[0]
    assert float(mlp3.gate_proj.weight[u, B.MSEL[0] + 33]) > 0 > float(mlp3.gate_proj.weight[u, B.LST[0]])
    meme_units = torch.nonzero(mlp3.down_proj.weight[gmeme] != 0).reshape(-1).tolist()
    mval_meme = [k for k in meme_units
                 if any(float(mlp3.gate_proj.weight[k, B.MSEL[0] + o]) > 0 for o in range(30, 34))]
    other_meme = [k for k in meme_units if k not in mval_meme]
    assert len(mval_meme) == 4 * len(_DIVMOD.STORE_OPS) - 3, mval_meme   # SC: offset 30 only
    assert all(any(float(mlp3.gate_proj.weight[k, B.MSEL[0] + o]) > 0 for o in range(6, 10))
               for k in other_meme)
    # G_MNPE now exists from L0: no layer before its old writer (L3 FFN) may read it.
    assert not any(_reads(model, L, gmnpe) for L in range(4))
    nmnp = B.D
    assert nmnp < model.config.hidden_size and _channel_unused(model, nmnp), nmnp
    with torch.no_grad():
        att.o_proj.weight[gmnpe, MVAL_HEADS[8] * HD + VL_MID + m] = 1.0
        for h in MVAL_HEADS.values():
            att.o_proj.weight[nmnp, h * HD + VL_MID + m] = 1.0
        mlp3.gate_proj.weight[u].zero_()
        mlp3.up_proj.weight[u].zero_()
        mlp3.down_proj.weight[:, u].zero_()
        for k in mval_meme:
            mlp3.gate_proj.weight[k, nmnp] = -2.0 * A_GATE
    B.NMNP = (nmnp, 1)
    B.D = nmnp + 1
    vm.mnp_sink_fix = dict(nmnp_channel=nmnp, g_mnpe=gmnpe, removed_l3_unit=u,
                           gated_g_meme_units=mval_meme, untouched_g_meme_units=other_meme)
    return vm


def build(device=None, verbose=False, phasecomp=True, mnp_sink_fix=True):
    vm = _EP.build(device=None, verbose=verbose, phasecomp=phasecomp)
    if mnp_sink_fix:
        apply_mnp_sink_fix(vm)
    if device:
        vm.model.to(device)
    return vm
