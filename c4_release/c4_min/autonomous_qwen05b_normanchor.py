"""Isolated normalization experiment; canonical VM sources are unchanged.

The base file is an immutable snapshot. All changes below are compiled into
ordinary weights before execution. No forward overrides or host overlays.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import torch

_SOURCE=Path(__file__).with_name("autonomous_qwen05b_anchor_base.py")
_spec=importlib.util.spec_from_file_location("c4_min.autonomous_qwen05b_anchor_base",_SOURCE)
_BASE=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=_BASE
_spec.loader.exec_module(_BASE)

NORM_GAIN=2**20
# 896 = 24**2+16**2+8**2. Both RMSNorm multipliers are exact powers
# of two while the bounded payload does not change rounded variance.
ANCHORS=(24.*NORM_GAIN,16.*NORM_GAIN,8.*NORM_GAIN)


def __getattr__(name):
    return getattr(_BASE,name)


def build(device=None,verbose=False,strip_anchor=True):
    _BASE.NORM_K=ANCHORS[0]
    vm=_BASE.build(device=None,verbose=verbose)
    model=vm.model
    vm.B.NORM_AUX=vm.B._a("NORM_AUX",2)
    vm.B.D=vm.B._off
    assert vm.B.D <= model.config.hidden_size
    anchor_channels=(vm.B.COMP[0],vm.B.NORM_AUX[0],vm.B.NORM_AUX[0]+1)
    with torch.no_grad():
        for channel,value in zip(anchor_channels,ANCHORS):
            model.model.embed_tokens.weight[:,channel]=value
        model.model.norm.weight.fill_(NORM_GAIN)
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(NORM_GAIN)
            layer.post_attention_layernorm.weight.fill_(NORM_GAIN)
        if strip_anchor:
            start=vm.ffn_units.get(23,0)
            mlp=model.model.layers[23].mlp
            assert start+len(anchor_channels)<=model.config.intermediate_size
            for index,channel in enumerate(anchor_channels,start):
                # At the measured exact normalization point, SiLU(32)=32
                # in fp32. Power-of-two scales cancel each anchor exactly.
                mlp.gate_proj.weight[index,vm.B.ONE[0]]=32.
                mlp.up_proj.weight[index,channel]=1.
                mlp.down_proj.weight[channel,index]=-1/32
            vm.ffn_units[23]=start+len(anchor_channels)
    vm.norm_anchor_channels=anchor_channels
    vm.norm_anchor_values=ANCHORS
    vm.norm_anchor_gain=NORM_GAIN
    if device:
        model.to(device)
    return vm
