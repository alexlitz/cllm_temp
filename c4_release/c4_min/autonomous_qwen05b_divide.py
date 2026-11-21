"""Isolated strict-frame unsigned DIV experiment; canonical sources unchanged.

The base file is an immutable snapshot. All changes below are compiled into
ordinary weights before execution. No forward overrides or host overlays.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import torch

_SOURCE=Path(__file__).with_name("autonomous_qwen05b_divide_base.py")
_spec=importlib.util.spec_from_file_location("c4_min.autonomous_qwen05b_divide_base",_SOURCE)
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
    _wire_divide(vm)
    if device:
        model.to(device)
    return vm


def _wire_divide(vm):
    """Compile opcode-disjoint radix16 division into the existing 24 layers.

    L2 gathers/initializes; seven large-divisor digits occupy L3..23.
    Divisors1..15 use 1920 valid table rows at each of L13..20.
    All table weights depend only on the finite ISA, never a runtime input.
    """
    from . import divide_radix16_feasibility as R
    B=vm.B
    B.DIV_EN=B._a('DIV_EN',1)
    B.DIV_BIG=B._a('DIV_BIG',1)
    B.D=B._off
    assert B.D<=896
    en,big=B.DIV_EN[0],B.DIV_BIG[0]
    one=B.ONE[0]
    op=B.OPB[0]+_BASE.isa.DIV
    mid=B.MID[0]+_BASE.MID_NAMES.index('AX')
    mapping={R.L.ONE:one,R.L.COMP:B.COMP[0]}
    for old,new,n in ((R.L.BL,B.IMM2[0],12),
                      (R.L.BORROW,B.IMM_ENT[0],32),
                      (R.L.NEXT_HIGH,B.IMMB[0],31),
                      (R.L.QBIT,B.ARITH_BITS[0],32)):
        mapping.update({old+i:new+i for i in range(n)})
    vm.div_layout={name:mapping[getattr(R.L,name)] for name in
                   ('BL','BH','UL','UH','A','BORROW','NEXT_LOW','NEXT_HIGH','VALID','QBIT')}
    counts={i:vm.ffn_units.get(i,0) for i in range(24)}
    original=dict(counts)

    def unit(layer,gate,up,writes):
        index=counts[layer]
        assert index<4864,(layer,index)
        counts[layer]+=1
        m=vm.model.model.layers[layer].mlp
        for channel,value in gate.items(): m.gate_proj.weight[index,channel]+=value
        for channel,value in up.items(): m.up_proj.weight[index,channel]+=value
        for channel,value in writes.items(): m.down_proj.weight[channel,index]+=value

    def predicate(layer,terms,threshold,writes,up=None):
        gate={channel:128*value for channel,value in terms.items()}
        gate[one]=gate.get(one,0.)-128*threshold
        unit(layer,gate,up or {one:1.},{channel:value/64 for channel,value in writes.items()})

    enabled={op:1.,mid:1.}
    def setup(up,writes): predicate(2,enabled,1.5,writes,up)
    def pack(src,start,n):
        # +/-1.5 input bits -> SCALE times an unsigned integer.
        return {**{src+start+i:R.SCALE*(1<<i)/3 for i in range(n)},
                one:R.SCALE*((1<<n)-1)/2}

    with torch.no_grad():
        # The fetched immediate is irrelevant on DIV. Suppress its old affine
        # expansion before reclaiming IMM2; keep every other opcode unchanged.
        m=vm.model.model.layers[2].mlp
        occupied=m.down_proj.weight[B.IMM2[0]:B.IMM2P[0]+32,:original[2]].abs().sum(0)!=0
        m.gate_proj.weight[:original[2],op]-=4096*occupied.to(torch.float32)
        setup({one:1.},{en:1.,big:1.})
        small={**enabled,**{B.AZB[0]+j:-2/3 for j in range(4,32)}}
        predicate(2,small,29.5,{big:-1.})
        for j in range(32): setup({B.IMMB[0]+j:-1.},{B.IMMB[0]+j:1.})
        setup(pack(B.AZB[0],0,16),{mapping[R.L.BL]:1.})
        setup(pack(B.AZB[0],16,16),{mapping[R.L.BH]:1.})
        setup(pack(B.CMP_STK[0],24,8),{mapping[R.L.UL]:1.})
        for digit in range(8):
            setup(pack(B.CMP_STK[0],4*(7-digit),4),{mapping[R.L.A+digit]:1.})
        for divisor in range(1,16):
            terms={**enabled,**{B.AZB[0]+j:(2/3 if divisor>>j&1 else -2/3) for j in range(32)}}
            predicate(2,terms,33.5,{mapping[R.L.BORROW+divisor]:1.,mapping[R.L.NEXT_LOW]:1.})
        for byte in range(1,4):
            predicate(8,{op:1.,B.MSEL[0]+5+byte:1.},1.5,{B.ARITH_ROWS[0]+byte:1.})

        # Adapt the tested component compiler: only BIG rows may write these
        # aliased bands. Step units use a zero up operand on other opcodes,
        # avoiding any assumption about their potentially large gate values.
        for digit in range(1,8):
            for stage,compiler in enumerate((R.stage1(),R.stage2(digit),R.stage3(digit))):
                layer=3*digit+stage
                for gate,up,writes in compiler.units:
                    gate={mapping[k]:v for k,v in gate.items()}
                    up={mapping[k]:v for k,v in up.items()}
                    writes={mapping[k]:v*(16 if R.L.QBIT<=k<R.L.QBIT+32 else 1) for k,v in writes.items()}
                    if gate=={one:32.}: gate={big:32.}
                    elif up=={one:1.}: up={big:1.}
                    else:
                        gate[one]=gate.get(one,0.)-8192
                        gate[big]=8192
                    # The final quotient nibble has no later layer to read it.
                    # Route its already-computed validity predicates to VBIT
                    # in this same down projection, alongside the QBIT write.
                    if layer==23:
                        for bit in range(4):
                            q=mapping[R.L.QBIT+bit]
                            if q in writes: writes[B.VBIT[0]+bit]=8*writes[q]
                    unit(layer,gate,up,writes)

        for digit in range(8):
            layer=13+digit
            for divisor in range(1,16):
                for remainder in range(divisor):
                    for nibble in range(16):
                        quotient,next_remainder=divmod(16*remainder+nibble,divisor)
                        terms={en:4.,mapping[R.L.BORROW+divisor]:1.,mapping[R.L.NEXT_LOW+remainder]:1.}
                        terms.update({B.CMP_STK[0]+4*(7-digit)+bit:(2/3 if nibble>>bit&1 else -2/3) for bit in range(4)})
                        writes={}
                        if next_remainder!=remainder:
                            writes[mapping[R.L.NEXT_LOW+remainder]]=-1.
                            writes[mapping[R.L.NEXT_LOW+next_remainder]]=1.
                        for bit in range(4):
                            if quotient>>bit&1: writes[mapping[R.L.QBIT+4*(7-digit)+bit]]=1.
                        predicate(layer,terms,9.5,writes)
        # On AX marker, q0..7 from earlier layers supply the small-divisor
        # byte and upper nibble of the large-divisor byte. Large lower nibble
        # arrives directly from stage2 above. Later bytes use the original
        # L20 marker gather plus L23 emitter, with DIV-specific row enables.
        for bit in range(8):
            predicate(23,{en:1.},.5,{B.VBIT[0]+bit:1.},
                      {mapping[R.L.QBIT+bit]:8.,one:-4.})
    vm.ffn_units=counts
    vm.div_added_units={i:counts[i]-original[i] for i in range(24)}
    vm.div_scratch_contract='DIV only; MOD unsupported; strict35 frame'
