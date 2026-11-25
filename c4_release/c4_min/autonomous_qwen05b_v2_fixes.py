"""Post-build weight fixes of the llmvm-qwen2.5-0.5b v2 build (docs/REBUILD_05B_V2.md).

Imported by autonomous_qwen05b_divmod_endpark.build(version=2).  Every function
takes the built ``vm`` and the divmod module (for MID/ROLE names, HD), checks
the structure it patches, and changes only the entries named in its docstring.
No new heads, no new FFN units; fix 1 adds one residual channel.

  * apply_mnp_sink_fix  - fix 1, memory-row flags from the emitted MEM marker
                          (docs/FIX_05B_STEP2_STK_BYTE.md; moved here unchanged).
  * apply_end_sink      - fix 3, every frame's END row is a zero-value memcam sink.
Fix 2 (phase-compensation horizon) and fix 4 (divide step gain) are build
parameters of the endpark / divmod builders, not post-build patches.
"""
from __future__ import annotations

import torch

MVAL_HEADS = {5: 7, 6: 8, 7: 9, 8: 10}   # Delta -> L0 q-head (base: H(0, 7 + (j - 5)))
VL_MID = 8                                # base value-lane offset of the MID one-hot
A_GATE = 40.0                             # base FFN.unit gate slope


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


@torch.no_grad()
def apply_mnp_sink_fix(vm, divmod):
    """Fix 1.  See docs/FIX_05B_STEP2_STK_BYTE.md section 5.

    * G_MNPE := MNP lane of L0 head mval8 (one o_proj entry); the L3 unit is removed.
    * NMNP (first unused channel) := MNP lanes of mval5..8; the G_MEME units of MVAL
      rows 30..33 get gate -2*A on NMNP, so a non-store frame never carries a store key.
    """
    B, model = vm.B, vm.model
    HD = divmod.HD
    m = divmod.MID_NAMES.index("MNP")
    mid_mnp = B.MID[0] + m
    att = model.model.layers[0].self_attn
    mlp3 = model.model.layers[3].mlp
    gmnpe, gmeme = B.G_MNPE[0], B.G_MEME[0]
    for delta, h in MVAL_HEADS.items():
        assert float(att.v_proj.weight[(h // 7) * HD + VL_MID + m, mid_mnp]) == 1.0
        assert float(att.o_proj.weight[B.ROLE[0] + divmod.ROLE_NAMES.index("MVAL"),
                                       h * HD + VL_MID + m]) == 1.0
    mnpe_units = torch.nonzero(mlp3.down_proj.weight[gmnpe] != 0).reshape(-1).tolist()
    assert len(mnpe_units) == 1, mnpe_units
    u = mnpe_units[0]
    assert float(mlp3.gate_proj.weight[u, B.MSEL[0] + 33]) > 0 > float(mlp3.gate_proj.weight[u, B.LST[0]])
    meme_units = torch.nonzero(mlp3.down_proj.weight[gmeme] != 0).reshape(-1).tolist()
    mval_meme = [k for k in meme_units
                 if any(float(mlp3.gate_proj.weight[k, B.MSEL[0] + o]) > 0 for o in range(30, 34))]
    other_meme = [k for k in meme_units if k not in mval_meme]
    assert len(mval_meme) == 4 * len(divmod.STORE_OPS) - 3, mval_meme   # SC: offset 30 only
    assert all(any(float(mlp3.gate_proj.weight[k, B.MSEL[0] + o]) > 0 for o in range(6, 10))
               for k in other_meme)
    # G_MNPE now exists from L0: no layer before its old writer (L3 FFN) may read it.
    assert not any(_reads(model, L, gmnpe) for L in range(4))
    nmnp = B.D
    assert nmnp < model.config.hidden_size and _channel_unused(model, nmnp), nmnp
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


@torch.no_grad()
def apply_end_sink(vm, divmod):
    """Fix 3: every frame's END row (offset 34) is a zero-value memcam sink.

    The memcam (L22 'memcam' head) already treats the BOS key as the zero sink:
    K[GATE_PAIR, BOS] = sqrt(7.96) G (the sink level between an exact match 8 G^2
    and a one-nibble mismatch (7 + cos pi/8) G^2), K[REC_PAIR, BOS] = 2 R (the
    store-key recency baseline, with its quadrature lane REC_PAIR + HD/2), and
    V[j, BOS] = -1.5 for the eight value bits (= byte 0, LMATCH 0).  This copies
    exactly those BOS entries of the memcam's kv group to the END id, the same way
    autonomous_qwen05b_divmod_endpark re-anchors the ONE-driven parks (lane 21).
    END is an embedding one-hot (MID_END = 1 only on END tokens), carries no
    address phase (ADRB is written only on G_MEME rows) and no MBYTE, so its score
    is exactly the BOS sink's score at its own position: a never-written byte then
    always has a sink at most one frame (35 tokens) behind the query, whatever the
    store history.  Checked: no other query head of the kv group reads the copied
    K lanes or the copied V lanes, and the END column is zero there before.
    """
    model, B = vm.model, vm.B
    HD, HALFH = divmod.HD, divmod.HD // 2
    nq = model.config.num_attention_heads
    # The memcam is the only head whose query reads the MQB address phases and
    # whose key group reads the ADRB key phases.
    kvh = model.config.num_attention_heads // model.config.num_key_value_heads
    found = [(L, h) for L, lay in enumerate(model.model.layers) for h in range(nq)
             if bool((lay.self_attn.q_proj.weight[h * HD:(h + 1) * HD,
                                                   B.MQB[0]:B.MQB[0] + 16] != 0).any())
             and bool((lay.self_attn.k_proj.weight[(h // kvh) * HD:(h // kvh + 1) * HD,
                                                   B.ADRB[0]:B.ADRB[0] + 16] != 0).any())]
    assert len(found) == 1, found
    L, qh = found[0]
    att = model.model.layers[L].self_attn
    group = nq // model.config.num_key_value_heads
    kv = qh // group
    others = [h for h in range(kv * group, (kv + 1) * group) if h != qh]
    bos = B.MID[0] + divmod.MID_NAMES.index("BOS")
    end = B.MID[0] + divmod.MID_NAMES.index("END")
    lanes = [divmod.GATE_PAIR, divmod.REC_PAIR, divmod.GATE_PAIR + HALFH, divmod.REC_PAIR + HALFH]
    k_rows = [kv * HD + lane for lane in sorted(set(lanes))]
    v_rows = [kv * HD + j for j in range(8)]
    for h in others:
        for lane in set(lanes):
            assert not bool((att.q_proj.weight[h * HD + lane] != 0).any()), (L, h, lane)
        for j in range(8):
            assert not bool((att.o_proj.weight[:, h * HD + j] != 0).any()), (L, h, j)
    copied = {}
    for row in k_rows:
        g = float(att.k_proj.weight[row, bos])
        assert float(att.k_proj.weight[row, end]) == 0.0, row
        if g != 0.0:
            att.k_proj.weight[row, end] = g
            copied[("k", row - kv * HD)] = g
    for row in v_rows:
        v = float(att.v_proj.weight[row, bos])
        assert v == -1.5 and float(att.v_proj.weight[row, end]) == 0.0, (row, v)
        att.v_proj.weight[row, end] = v
        copied[("v", row - kv * HD)] = v
    assert {divmod.GATE_PAIR, divmod.REC_PAIR} <= {lane for kind, lane in copied if kind == "k"}, copied
    vm.end_sink = dict(layer=L, q_head=qh, kv_group=kv, entries=len(copied),
                       copied={f"{k}{lane}": val for (k, lane), val in copied.items()})
    return vm


@torch.no_grad()
def apply_fetch_phase_compensation(vm, divmod, phase_module):
    """Fix 5: RoPE-compensate the instruction-fetch CAM (L2 fetch_op / fetch_imm).

    The fetch CAM puts PC bit b (query, PCB) and index bit b (key, IDXB) on RoPE pair
    24 + b % 8, real lane for b < 8 and imaginary lane for b >= 8, so its score carries
    the relative phase theta_n * (p_query - p_key).  The memory CAM uses the same pairs
    and cancels that phase by pre-rotating both sides by -theta_n * p (autonomous_phase_
    compensation).  This applies the identical construction to the fetch:
      * L0 FFN: the same spline (same design, same horizon as the memory compensation,
        driven by the same L0 uniform-head scalar x = 1/(p+1)) writes cos/sin(theta_n p)
        for n = 0..7 into QAXB[0:16]; QAXB is unwritten and unread before the L3 attention.
      * L1 FFN: multiply each complex pair z_n = PCB[n] + i PCB[n+8] (and IDXB likewise)
        by exp(-i theta_n p) with the SiLU(z)-SiLU(-z)=z product units, remove the
        original pair through the residual, and clear the QAXB coefficients.
    PCB and IDXB are written only by L1 attention and read only by L2 q/k (asserted),
    so after RoPE the fetch score no longer depends on positions at all.
    """
    model, B = vm.model, vm.B
    pc = vm.phase_compensation
    scalar, horizon = pc['reciprocal_channel'], pc['horizon']
    one = B.ONE[0]
    phases = list(range(B.QAXB[0], B.QAXB[0] + 16))
    layers = model.model.layers

    def touches(L, lo, n):
        a, f = layers[L].self_attn, layers[L].mlp
        r = any(bool((w[:, lo:lo + n] != 0).any()) for w in (a.q_proj.weight, a.k_proj.weight,
                a.v_proj.weight, f.gate_proj.weight, f.up_proj.weight))
        w = any(bool((W[lo:lo + n] != 0).any()) for W in (a.o_proj.weight, f.down_proj.weight))
        return r, w
    for band in (B.PCB, B.IDXB):
        for L in range(len(layers)):
            r, w = touches(L, band[0], 16)
            assert (r, w) == ((False, True) if L == 1 else (True, False) if L == 2 else (False, False)), (band, L, r, w)
    for L in range(3):
        assert touches(L, phases[0], 16) == (False, False), L
    assert not bool((model.model.embed_tokens.weight[:, phases[0]:phases[0] + 16] != 0).any())

    def allocate(L, count):
        start = vm.ffn_units.get(L, 0)
        assert start + count <= model.config.intermediate_size, (L, start, count)
        mlp = layers[L].mlp
        assert torch.count_nonzero(mlp.gate_proj.weight[start:start + count]) == 0
        assert torch.count_nonzero(mlp.down_proj.weight[:, start:start + count]) == 0
        vm.ffn_units[L] = start + count
        return mlp, start

    knots, gains, changes, intercept, slope = phase_module.spline_design(
        horizon=horizon, theta=model.config.rope_theta)
    count = len(knots)
    mlp, start = allocate(0, count + 2)
    rows = slice(start, start + count)
    mlp.gate_proj.weight[rows, one] = torch.tensor(knots * gains, dtype=torch.float32)
    mlp.gate_proj.weight[rows, scalar] = -torch.tensor(gains, dtype=torch.float32)
    mlp.up_proj.weight[rows, one] = 1.
    mlp.down_proj.weight[phases, rows] = torch.tensor((changes / gains[:, None]).T, dtype=torch.float32)
    for index, source, coefficients in ((start + count, one, intercept), (start + count + 1, scalar, slope)):
        mlp.gate_proj.weight[index, one] = 32.
        mlp.up_proj.weight[index, source] = 1.
        mlp.down_proj.weight[phases, index] = torch.tensor(coefficients, dtype=torch.float32) / 32

    mlp, index = allocate(1, 160 + 16)
    for band in (B.PCB, B.IDXB):
        for n in range(8):
            real, imag = band[0] + n, band[0] + n + 8
            cosine, sine = phases[2 * n], phases[2 * n + 1]
            for coefficient, source, destination, sign in (
                    (cosine, real, real, 1), (sine, imag, real, 1),
                    (cosine, imag, imag, 1), (sine, real, imag, -1)):
                for gate_sign in (1, -1):
                    mlp.gate_proj.weight[index, coefficient] = gate_sign
                    mlp.up_proj.weight[index, source] = 1.
                    mlp.down_proj.weight[destination, index] = sign * gate_sign
                    index += 1
            for channel in (real, imag):
                mlp.gate_proj.weight[index, one] = 32.
                mlp.up_proj.weight[index, channel] = 1.
                mlp.down_proj.weight[channel, index] = -1 / 32
                index += 1
    for channel in phases:                      # clear the coefficients after their last read
        mlp.gate_proj.weight[index, one] = 32.
        mlp.up_proj.weight[index, channel] = 1.
        mlp.down_proj.weight[channel, index] = -1 / 32
        index += 1
    vm.fetch_phase_compensation = dict(horizon=horizon, knots=count, coefficient_channels=phases,
                                       spline_layer=0, rotation_layer=1, added_ffn_units={0: count + 2, 1: 176})
    return vm


@torch.no_grad()
def apply_instruction_entry_role_veto(vm, divmod):
    """Fix 5b: a frame row can never be an instruction-entry (fetch-key) row.

    G_INSTRE (L0 FFN) = [G_MIN7 + G_IDX6 + G_IDX5 + ISBYTE >= 3.5] marks the anchor row of
    each prompt instruction (last immediate byte: T_MIN at Delta 7, index bytes at Delta 6/5).
    G_MIN7 comes from an always-on Delta-7 selector; deep into a run its RoPE sidelobes reach
    a prompt T_MIN token (measured G_MIN7 = 1.0 on generated byte rows near position 29k), so
    generated rows become pseudo fetch keys (index = this frame's PC bytes, value OPB = 0) and
    the fetch returns OPB = 0 (loop_sum:37 / loop_mix:19 near position 28,950).  Every frame
    byte row carries a ROLE one-hot from the L0 role resolvers (an L0-attention output, so it
    is available to the same FFN); prompt instruction rows carry none.  The G_INSTRE unit
    gets gate -2*A on each ROLE lane: with ROLE = 1 the gate is A*(4 - 2 - 3.5) = -1.5A,
    SiLU(-60) ~ 1e-25; prompt rows (ROLE = 0) are unchanged.
    """
    model, B = vm.model, vm.B
    mlp0 = model.model.layers[0].mlp
    units = torch.nonzero(mlp0.down_proj.weight[B.G_INSTRE[0]] != 0).reshape(-1).tolist()
    assert len(units) == 1, units
    u = units[0]
    conds = (B.G_MIN7[0], B.G_IDX6[0], B.G_IDX5[0], B.ISBYTE[0])
    a = float(mlp0.gate_proj.weight[u, conds[0]])
    assert a > 0 and all(float(mlp0.gate_proj.weight[u, c]) == a for c in conds), u
    roles = list(range(B.ROLE[0], B.ROLE[0] + B.ROLE[1]))
    assert all(float(mlp0.gate_proj.weight[u, r]) == 0.0 for r in roles)
    for r in roles:
        mlp0.gate_proj.weight[u, r] = -2.0 * a
    vm.instruction_entry_role_veto = dict(unit=u, gate_slope=a, role_lanes=roles)
    return vm
