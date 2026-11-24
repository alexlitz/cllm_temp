"""Isolated strict-frame unsigned DIV/MOD experiment; canonical sources unchanged.

The base file is an immutable snapshot. All changes below are compiled into
ordinary weights before execution. No forward overrides or host overlays.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import torch

_SOURCE=Path(__file__).with_name("autonomous_qwen05b_divmod_base.py")
_spec=importlib.util.spec_from_file_location("llmvm_qwen05b.autonomous_qwen05b_divmod_base",_SOURCE)
_BASE=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=_BASE
_spec.loader.exec_module(_BASE)

NORM_GAIN=2**20
# 896 = 24**2+16**2+8**2. Both RMSNorm multipliers are exact powers
# of two while the bounded payload does not change rounded variance.
ANCHORS=(24.*NORM_GAIN,16.*NORM_GAIN,8.*NORM_GAIN)


def __getattr__(name):
    return getattr(_BASE,name)


def build(device=None,verbose=False,strip_anchor=True,step_gain=128):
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
    _wire_divmod(vm,step_gain=step_gain)
    if device:
        model.to(device)
    return vm


def _wire_divmod(vm,step_gain=128):
    """Six three-layer large digits or eight two-layer small digits, then MOD.

    New result reads occur at L23 attention. L22 low-remainder scalars are
    read by the last FFN directly, including the later AX byte2 token.

    step_gain: gate scale of every paired-SiLU step unit and L2/L8 predicate
    (128 = the v1 weights).  R.silu_exact_step_gain() gives the smallest power
    of two whose OFF gates are exact fp32 zeros; the change is a power-of-two
    rescale of those units' whole gate rows and inverse rescale of their down
    columns, so ON outputs are bit-identical.
    """
    from . import divide_radix16_feasibility as R
    from . import divide_radix16_divmod as D
    B=vm.B;one=B.ONE[0]
    B.DIV_EN=B._a('DIV_EN',1);B.DIV_BIG=B._a('DIV_BIG',1);B.D=B._off
    assert B.D<=896
    # These legacy flag bands have no readers/writers in this frozen base.
    B.DIV_SMALL=B.BSIGN;B.MOD_BIG=B.ZB
    B.MOD_SMALL=(B.ZR[0],1);B.MOD_BYTE2=(B.ZR[0]+1,1)
    en,big,small=B.DIV_EN[0],B.DIV_BIG[0],B.DIV_SMALL[0]
    mb,ms,m2=B.MOD_BIG[0],B.MOD_SMALL[0],B.MOD_BYTE2[0]
    od=B.OPB[0]+_BASE.isa.DIV;om=B.OPB[0]+_BASE.isa.MOD
    mid=B.MID[0]+_BASE.MID_NAMES.index('AX')
    mapping={R.L.ONE:one,R.L.COMP:B.COMP[0]}
    for old,new,n in ((R.L.BL,B.IMM2[0],12),(R.L.BORROW,B.IMM_ENT[0],32),
                      (R.L.NEXT_HIGH,B.IMMB[0],31),(R.L.QBIT,B.ARITH_BITS[0],32),
                      (D.RB,B.ARITH_BITS[0],32)):
        mapping.update({old+i:new+i for i in range(n)})
    vm.div_layout={name:mapping[getattr(R.L,name)] for name in
                   ('BL','BH','UL','UH','A','BORROW','NEXT_LOW','NEXT_HIGH','VALID','QBIT')}
    vm.div_flags={'enable':en,'big':big,'small':small,'mod_big':mb,'mod_small':ms,'mod_byte2':m2}
    counts={i:vm.ffn_units.get(i,0) for i in range(24)};original=dict(counts)

    def unit(layer,gate,up,writes):
        index=counts[layer];assert index<4864,(layer,index);counts[layer]+=1
        m=vm.model.model.layers[layer].mlp
        for channel,value in gate.items():m.gate_proj.weight[index,channel]+=value
        for channel,value in up.items():m.up_proj.weight[index,channel]+=value
        for channel,value in writes.items():m.down_proj.weight[channel,index]+=value

    assert step_gain>=128 and step_gain&(step_gain-1)==0,step_gain
    ratio=step_gain/128
    def predicate(layer,terms,threshold,writes,up=None):
        gate={channel:step_gain*value for channel,value in terms.items()}
        gate[one]=gate.get(one,0.)-step_gain*threshold
        unit(layer,gate,up or {one:1.},{channel:value/(step_gain/2) for channel,value in writes.items()})

    enabled={od:1.,om:1.,mid:1.};mod_enabled={om:1.,mid:1.}
    below={B.AZB[0]+j:-2/3 for j in range(8,32)}
    zero={B.AZB[0]+j:-2/3 for j in range(32)}
    def setup(up,writes):predicate(2,enabled,1.5,writes,up)
    def pack(src,start,n):
        return {**{src+start+i:R.SCALE*(1<<i)/3 for i in range(n)},one:R.SCALE*((1<<n)-1)/2}

    def wire(layer,compiler,flag,lowbyte=False,byte2=False):
        for index,(raw_gate,raw_up,raw_writes) in enumerate(compiler.units):
            quotient=any(R.L.QBIT<=k<R.L.QBIT+32 for k in raw_writes)
            gate={mapping[k]:v for k,v in raw_gate.items()}
            up={mapping[k]:v for k,v in raw_up.items()}
            writes={}
            for k,value in raw_writes.items():
                if byte2:
                    assert D.RB<=k<D.RB+8
                    writes[B.VBIT[0]+k-D.RB]=8*value
                else:
                    writes[mapping[k]]=value*(16 if R.L.QBIT<=k<R.L.QBIT+32 else 1)
                    if lowbyte and D.RB<=k<D.RB+8:
                        writes[B.VBIT[0]+k-D.RB]=8*value
            if quotient:
                assert gate=={one:32.}
                gate={flag:512.,od:512.,one:-992.}
            elif gate=={one:32.}:gate={flag:32.}
            elif up=={one:1.}:up={flag:1.}
            else:
                gate[one]=gate.get(one,0.)-8192;gate[flag]=8192
            if index in compiler.step_units and ratio!=1:
                # Whole-row power-of-two rescale (flag gate included): every
                # pre-activation scales exactly, so only OFF leaks change (to 0).
                assert not quotient
                gate={k:v*ratio for k,v in gate.items()}
                writes={k:v/ratio for k,v in writes.items()}
            unit(layer,gate,up,writes)

    with torch.no_grad():
        m=vm.model.model.layers[2].mlp
        occupied=m.down_proj.weight[B.IMM2[0]:B.IMM2P[0]+32,:original[2]].abs().sum(0)!=0
        for op in (od,om):m.gate_proj.weight[:original[2],op]-=4096*occupied.to(torch.float32)
        setup({one:1.},{en:1.,big:1.})
        predicate(2,{**enabled,**below},25.5,{big:-1.,small:1.})
        predicate(2,{**enabled,**zero},33.5,{small:-1.})
        predicate(2,mod_enabled,1.5,{mb:1.})
        predicate(2,{**mod_enabled,**below},25.5,{mb:-1.,ms:1.})
        predicate(2,{**mod_enabled,**zero},33.5,{ms:-1.})
        for j in range(32):setup({B.IMMB[0]+j:-1.},{B.IMMB[0]+j:1.})
        setup(pack(B.AZB[0],0,16),{mapping[R.L.BL]:1.})
        setup(pack(B.AZB[0],16,16),{mapping[R.L.BH]:1.})
        # Big divisors start with three input nibbles; small ones with one.
        setup(pack(B.CMP_STK[0],20,12),{mapping[R.L.UL]:1.})
        delta=pack(B.CMP_STK[0],28,4)
        for channel,value in pack(B.CMP_STK[0],20,12).items():delta[channel]=delta.get(channel,0.)-value
        predicate(2,{**enabled,**below},25.5,{mapping[R.L.UL]:1.},delta)
        for digit in range(8):setup(pack(B.CMP_STK[0],4*(7-digit),4),{mapping[R.L.A+digit]:1.})
        for byte in range(4):
            predicate(8,{od:1.,om:1.,B.MSEL[0]+5+byte:1.},1.5,{B.ARITH_ROWS[0]+byte:1.})
        predicate(8,{om:1.,B.MSEL[0]+7:1.},1.5,{m2:1.})

        for digit in range(2,8):
            for stage,compiler in enumerate((R.stage1(),R.stage2(digit),R.stage3(digit))):
                wire(3+3*(digit-2)+stage,compiler,big)
        for digit in range(8):
            wire(3+2*digit,D.small_stage1(),small)
            wire(4+2*digit,D.small_stage2(digit),small)
        wire(19,D.decoder_small()[0],ms)
        for index,compiler in enumerate(D.decoder_big()):
            wire(21+index,compiler,mb,lowbyte=index==2)
        # Later byte2 cannot read QBIT16..23 written in L23. Its L23 attention
        # instead copies the scalar prepared at L22, then this FFN decodes it.
        att=vm.model.model.layers[23].self_attn
        att.v_proj.weight[33,mapping[R.L.BORROW+3]]=1.
        att.o_proj.weight[mapping[R.L.NEXT_LOW],2*_BASE.HD+33]=1.
        extra=R.Compiler();D.byte_bits(extra,R.L.NEXT_LOW,D.RB)
        wire(23,extra,m2,byte2=True)
    vm.ffn_units=counts
    vm.div_added_units={i:counts[i]-original[i] for i in range(24)}
    vm.div_scratch_contract='unsigned DIV/MOD; strict35 frame; final residue scalar gather'
