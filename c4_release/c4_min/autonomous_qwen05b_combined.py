"""Isolated weight-only composition: DIV/MOD, memory phase, then BOS parking.

The underlying forward remains the stock Qwen2ForCausalLM implementation.
Canonical and frozen component builders are not modified by this module.
"""
from __future__ import annotations
import math
import torch
from . import autonomous_qwen05b_divmod as _BASE
from .autonomous_phase_compensation import compile_phase_compensation

PARK_PAIR=21
PARK_WINDOW_CENTER=10000
HORIZON=20000


def __getattr__(name):
    return getattr(_BASE,name)


@torch.no_grad()
def center_bos_parking(vm,center=PARK_WINDOW_CENTER):
    """Apply commit7205fce8's query rotation once, after all head wiring."""
    assert not hasattr(vm,'parking_phase'), 'Parking rotation was already compiled'
    model=vm.model
    assert model.device.type=='cpu'
    angle=_BASE.rope_theta_j(PARK_PAIR)*center
    count=0
    for layer in model.model.layers:
        q=layer.self_attn.q_proj.weight.view(model.config.num_attention_heads,_BASE.HD,-1)
        real=q[:,PARK_PAIR,:].clone()
        imaginary=q[:,PARK_PAIR+_BASE.HALFH,:].clone()
        # Every component reserves this pair for real-valued BOS parking.
        # A nonzero imaginary input would indicate a conflicting use or a
        # pre-rotated component that must not be silently rotated twice.
        assert torch.count_nonzero(imaginary)==0
        count+=int(torch.count_nonzero(real))
        q[:,PARK_PAIR,:]=math.cos(angle)*real+math.sin(angle)*imaginary
        q[:,PARK_PAIR+_BASE.HALFH,:]=-math.sin(angle)*real+math.cos(angle)*imaginary
    vm.parking_phase=dict(pair=PARK_PAIR,center=center,declared_window=[0,2*center],
                          angle=angle,nonzero_input_coefficients=count,
                          applications=1,keys_unchanged=True)
    return vm


def build(device=None,verbose=False):
    vm=_BASE.build(device=None,verbose=verbose)
    compile_phase_compensation(vm,_BASE,horizon=HORIZON)
    center_bos_parking(vm)
    cfg=vm.model.config
    assert (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,
            cfg.num_attention_heads,cfg.num_key_value_heads,cfg.vocab_size)==(896,4864,24,14,2,151936)
    assert vm.B.D<=896 and max(vm.ffn_units.values())<=4864
    assert type(vm.model).__name__=='Qwen2ForCausalLM'
    assert vm.model.model.embed_tokens.weight.data_ptr()==vm.model.lm_head.weight.data_ptr()
    vm.composition=dict(order=['DIV/MOD','phase_compensation','centered_BOS_parking','device_move'],
                        stock_forward=True,frame_tokens=35,extension_tokens=0)
    if device:vm.model.to(device)
    return vm
