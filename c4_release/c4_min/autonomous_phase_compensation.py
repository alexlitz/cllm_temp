"""Compile a bounded token-derived position correction into ordinary weights.

No position, phase table, reference state or custom mask is supplied at runtime.
An unused uniform-attention head reads the one BOS value. Its reciprocal-count
output drives a fixed spline; late FFNs pre-rotate memory address phases.
"""
from __future__ import annotations

import math
import numpy as np
import torch


def spline_design(horizon=20000, stride=32, adaptive=.125, sharpness=32., theta=1e6):
    positions = [0]
    while positions[-1] < horizon:
        step = max(1, min(stride, int(math.sqrt(adaptive * (positions[-1] + 1)))))
        positions.append(min(horizon, positions[-1] + step))
    positions = np.asarray(positions[::-1], dtype=np.float64)
    knots = 1. / (positions + 1.)
    frequencies = np.asarray([theta ** (-pair / 32.) for pair in range(24, 32)])
    angles = positions[:, None] * frequencies
    values = np.stack((np.cos(angles), np.sin(angles)), axis=-1).reshape(-1, 16)
    slopes = np.diff(values, axis=0) / np.diff(knots)[:, None]
    changes = slopes[1:] - slopes[:-1]
    gains = sharpness / np.minimum(np.diff(knots)[:-1], np.diff(knots)[1:])
    return knots[1:-1], gains, changes, values[-1] - knots[-1] * slopes[-1], slopes[-1]


@torch.no_grad()
def compile_phase_compensation(vm, base, horizon=20000):
    model, bands = vm.model, vm.B
    assert model.config.hidden_size == 896 and model.config.intermediate_size == 4864
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.device.type == 'cpu', 'Compile weights before placing the model on a device'
    scalar = bands._a('POSITION_RECIPROCAL', 1)[0]
    bands.D = bands._off
    assert bands.D <= model.config.hidden_size
    phases = list(range(bands.QAXB[0], bands.QAXB[0] + 16))
    bos = bands.MID[0] + base.MID_NAMES.index('BOS')
    lane, head = 8 + base.MID_NAMES.index('BOS'), 4
    attention = model.model.layers[0].self_attn
    assert torch.count_nonzero(attention.q_proj.weight[head*64:(head+1)*64]) == 0
    assert torch.count_nonzero(attention.o_proj.weight[:, head*64:(head+1)*64]) == 0
    assert torch.count_nonzero(attention.v_proj.weight[lane]) == 1
    assert attention.v_proj.weight[lane, bos] == 1
    # Q=0 makes all causal scores equal; the one BOS value averages to 1/N.
    attention.o_proj.weight[scalar, head*64 + lane] = 1.

    def allocate(layer, count):
        start = vm.ffn_units.get(layer, 0)
        assert start + count <= model.config.intermediate_size, (layer, start, count)
        mlp = model.model.layers[layer].mlp
        assert torch.count_nonzero(mlp.gate_proj.weight[start:start+count]) == 0
        assert torch.count_nonzero(mlp.up_proj.weight[start:start+count]) == 0
        assert torch.count_nonzero(mlp.down_proj.weight[:, start:start+count]) == 0
        vm.ffn_units[layer] = start + count
        return mlp, start

    # QAXB is last read by the L8 query-address FFN. All units see that layer's
    # original input, so clearing at its output preserves those address reads.
    mlp, start = allocate(8, 16)
    for index, channel in enumerate(phases, start):
        mlp.gate_proj.weight[index, bands.ONE[0]] = 32.
        mlp.up_proj.weight[index, channel] = 1.
        mlp.down_proj.weight[channel, index] = -1/32

    knots, gains, changes, intercept, slope = spline_design(
        horizon=horizon, theta=model.config.rope_theta)
    count = len(knots)
    mlp, start = allocate(9, count + 2)
    rows = slice(start, start + count)
    mlp.gate_proj.weight[rows, bands.ONE[0]] = torch.tensor(knots*gains, dtype=torch.float32)
    mlp.gate_proj.weight[rows, scalar] = -torch.tensor(gains, dtype=torch.float32)
    mlp.up_proj.weight[rows, bands.ONE[0]] = 1.
    mlp.down_proj.weight[phases, rows] = torch.tensor((changes/gains[:, None]).T, dtype=torch.float32)
    for index, source, coefficients in ((start+count, bands.ONE[0], intercept),
                                        (start+count+1, scalar, slope)):
        mlp.gate_proj.weight[index, bands.ONE[0]] = 32.
        mlp.up_proj.weight[index, source] = 1.
        mlp.down_proj.weight[phases, index] = torch.tensor(coefficients, dtype=torch.float32)/32

    # SiLU(z)-SiLU(-z)=z. Eight ordinary units implement four products per
    # complex pair; two more remove the original pair through the residual.
    mlp, index = allocate(10, 160)
    for band in (bands.MQB, bands.ADRB):
        for nibble in range(8):
            real, imag = band[0]+2*nibble, band[0]+2*nibble+1
            cosine, sine = phases[2*nibble], phases[2*nibble+1]
            for coefficient, source, destination, sign in (
                    (cosine, real, real, 1), (sine, imag, real, 1),
                    (cosine, imag, imag, 1), (sine, real, imag, -1)):
                for gate_sign in (1, -1):
                    mlp.gate_proj.weight[index, coefficient] = gate_sign
                    mlp.up_proj.weight[index, source] = 1.
                    mlp.down_proj.weight[destination, index] = sign*gate_sign
                    index += 1
            for channel in (real, imag):
                mlp.gate_proj.weight[index, bands.ONE[0]] = 32.
                mlp.up_proj.weight[index, channel] = 1.
                mlp.down_proj.weight[channel, index] = -1/32
                index += 1
    vm.phase_compensation = dict(horizon=horizon, reciprocal_channel=scalar,
        coefficient_channels=phases, uniform_head=(0, head), bos_value_lane=lane,
        knots=count, added_ffn_units={8:16, 9:count+2, 10:160},
        recency_unchanged=True, runtime_position_overlay=False)
    return vm
