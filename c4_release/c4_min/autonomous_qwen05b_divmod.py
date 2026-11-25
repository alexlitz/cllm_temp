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
_spec=importlib.util.spec_from_file_location("c4_min.autonomous_qwen05b_divmod_base",_SOURCE)
_BASE=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=_BASE
_spec.loader.exec_module(_BASE)

NORM_GAIN=2**20
# 896 = 24**2+16**2+8**2. Both RMSNorm multipliers are exact powers
# of two while the bounded payload does not change rounded variance.
ANCHORS=(24.*NORM_GAIN,16.*NORM_GAIN,8.*NORM_GAIN)


def __getattr__(name):
    return getattr(_BASE,name)


def build(device=None,verbose=False,strip_anchor=True,step_gain=128,exact_setup=False,divide='v2',
          signed=False):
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
    _wire_divmod(vm,step_gain=step_gain,exact_setup=exact_setup,divide=divide,signed=signed)
    if device:
        model.to(device)
    return vm


def _wire_divmod(vm,step_gain=128,exact_setup=False,divide='v2',signed=False):
    """Six three-layer large digits or eight two-layer small digits, then MOD.

    New result reads occur at L23 attention. L22 low-remainder scalars are
    read by the last FFN directly, including the later AX byte2 token.

    step_gain: gate scale of every paired-SiLU step unit and L2/L8 predicate
    (128 = the v1 weights).  R.silu_exact_step_gain() gives the smallest power
    of two whose OFF gates are exact fp32 zeros; the change is a power-of-two
    rescale of those units' whole gate rows and inverse rescale of their down
    columns, so ON outputs are bit-identical.

    exact_setup (v2): the L2 operand setup uses only fp32-exact products.  The
    v1 setup converts +-1.5 bit patterns with weights 2^i/3 and -2/3; each
    product w*x rounds back onto the grid only when it is rounded by itself, so
    an FMA or split-K GEMM (GPU at 9..16 lanes, COO order) leaves the 1/3
    residue in UL (2^-15 S on a 12-bit pack) and the x16-per-digit recurrence
    amplifies it into a wrong quotient.  Here every L2 div unit is a predicate
    whose gate has power-of-two multiples of the +-1.5 inputs and of the 0/1
    op/marker one-hots, so every product and partial sum is an exact multiple
    of step_gain/2 in any summation order, with or without FMA: one unit per
    operand bit writes bit*2^i*S, and the 'b < 256' / 'b == 0' tests are
    conjunctions of the bit literals (1.5*E - sum AZB at its extreme).

    divide='v4' (opt-in, needs exact_setup): the digit stages and decoders come from
    divide_radix16_v4 (integer-offset steps, clamped candidate high residue; every
    accumulator exact in every summation order, docs/REBUILD_05B_V4_DIVIDE.md), and L2 also
    clears the IMM_ENT scratch band (BORROW/NEXT_LOW) exactly, as it already clears IMMB.
    divide='v4b': v4 with divide_radix16_v4.decoder_big_v4b (L21 floor bank, L22 all four
    remainder bytes into ARITH_BITS) and without the L23 byte-2 scalar copy + decoder.

    signed=True (opt-in, needs divide='v4b'): c4.c's SIGNED truncating DIV/MOD
    (docs/SIGNED_DIVMOD.md) around the unchanged unsigned divider.
      * L2: the operand setup packs the MAGNITUDES |a|, |b| instead of a, b.  |x| =
        (x XOR s) + s with s = bit 31, i.e. per packed limb [i0, i1):
          sum_{i0<=i<i1, i<31} 2^(i-i0) (x_i + s - 2 x_i s) + c_{i0} - 2^(i1-i0) c_{i1},
        c_k = s AND (bits 0..k-1 clear) (the +1 carry), c_0 = s.  Every term is one more
        exact conjunction predicate on the +-1.5 bit literals (the v2 exact-setup cell), so
        the setup keeps its any-order exactness.  The big/small flags and the small-path
        UL select test |b| < 256 = [hi24 clear] + [hi24 set] - [hi24 set, low8 clear].
      * L12: NEG = [DIV](a31 XOR b31) + [MOD] a31 on the DIV/MOD row (3 predicates) into a
        free channel.
      * L23: the four result-byte heads also copy NEG (v lane 32) and, for byte k, result
        bits 0..8k-1 (v lanes 0..8k-1, already loaded) into row scratch (CMP_STK lanes,
        zero and unread on the byte rows at L23); the L23 FFN then adds the
        two's-complement negation to VBIT: bit j -> x_j XOR (NEG AND bits 0..j-1 not all
        clear), as 4 predicates per bit on 0/1 inputs, each writing +-8 (VBIT is +-4).
    """
    assert not signed or divide=='v4b','signed DIV/MOD is built on the v4b divide'

    from . import divide_radix16_feasibility as R
    from . import divide_radix16_divmod as D
    assert divide in ('v2','v4','v4b'),divide
    if divide in ('v4','v4b'):
        assert exact_setup
        from . import divide_radix16_v4 as V
        STG=V
    else:
        V=None
        STG=type('STG',(),dict(stage1=staticmethod(R.stage1),stage2=staticmethod(R.stage2),
                 stage3=staticmethod(R.stage3),small_stage1=staticmethod(D.small_stage1),
                 small_stage2=staticmethod(D.small_stage2),decoder_small=staticmethod(D.decoder_small),
                 decoder_big=staticmethod(D.decoder_big)))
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

    def conj(layer,ones,bits,writes):
        # Exact conjunction predicate on 0/1 one-hots (`ones`) and +-1.5 bit
        # literals (`bits`: channel -> +1 for bit set, -1 for bit clear).  In
        # 1.5-units P = 1.5*sum(ones) + sum(sign*x) is maximal (= T + 1/2) only
        # when every literal holds; every other input is <= T - 1.  Weights
        # are step_gain*{1.5, +-1}, threshold T*step_gain: all exact multiples
        # of step_gain/2, so the gate is exact in every order; ON = step_gain/2.
        top=1.5*len(ones)+1.5*len(bits)
        terms={**{c:1.5 for c in ones},**{c:float(v) for c,v in bits.items()}}
        predicate(layer,terms,top-0.5,writes)

    with torch.no_grad():
        m=vm.model.model.layers[2].mlp
        occupied=m.down_proj.weight[B.IMM2[0]:B.IMM2P[0]+32,:original[2]].abs().sum(0)!=0
        for op in (od,om):m.gate_proj.weight[:original[2],op]-=4096*occupied.to(torch.float32)
        if exact_setup:
            S=R.SCALE;UL,BL,BH,A0=(mapping[getattr(R.L,k)] for k in ('UL','BL','BH','A'))
            azb,stk=B.AZB[0],B.CMP_STK[0]
            hi24={azb+j:-1 for j in range(8,32)};all32={azb+j:-1 for j in range(32)}
            setup({one:1.},{en:1.,big:1.})               # integer weights: already exact
            hi24s={azb+j:1 for j in range(8,32)};lo8c={azb+j:-1 for j in range(8)}
            for op in (od,om):                            # b < 256 (bits 8..31 clear): BIG -> SMALL
                conj(2,(op,mid),hi24,{big:-1.,small:1.})
                conj(2,(op,mid),all32,{small:-1.})        # b == 0: SMALL off
                if signed:                                # -255 <= b <= -1: |b| < 256 too
                    conj(2,(op,mid),hi24s,{big:-1.,small:1.})
                    conj(2,(op,mid),{**hi24s,**lo8c},{big:1.,small:-1.})   # b = -256: big
            predicate(2,mod_enabled,1.5,{mb:1.})
            conj(2,(om,mid),hi24,{mb:-1.,ms:1.})
            conj(2,(om,mid),all32,{ms:-1.})
            if signed:
                conj(2,(om,mid),hi24s,{mb:-1.,ms:1.})
                conj(2,(om,mid),{**hi24s,**lo8c},{mb:1.,ms:-1.})
            for j in range(32):setup({B.IMMB[0]+j:-1.},{B.IMMB[0]+j:1.})   # single-term up: exact
            if divide in ('v4','v4b'):
                for j in range(32):setup({B.IMM_ENT[0]+j:-1.},{B.IMM_ENT[0]+j:1.})
            for op in (od,om) if not signed else ():
                for i in range(16):
                    conj(2,(op,mid),{azb+i:1},{BL:S*(1<<i)})
                    conj(2,(op,mid),{azb+16+i:1},{BH:S*(1<<i)})
                # UL0 = a >> 20 (big) or a >> 28 (small = 'b < 256' conjunction).
                for i in range(20,32):
                    conj(2,(op,mid),{stk+i:1},{UL:S*(1<<(i-20))})
                    small_weight=(1<<(i-28) if i>=28 else 0)-(1<<(i-20))
                    conj(2,(op,mid),{**hi24,stk+i:1},{UL:S*small_weight})
                for digit in range(8):
                    for bit in range(4):
                        conj(2,(op,mid),{stk+4*(7-digit)+bit:1},{A0+digit:S*(1<<bit)})
            if signed:
                # Magnitude packing: every packed limb of |b| / |a| as a signed sum of exact
                # conjunction predicates (magnitude_terms); one unit per distinct literal set,
                # writing all its limb weights at once.
                small_forms=((hi24,1),(hi24s,1),({**hi24s,**lo8c},-1))   # [|b| < 256], b = 0 incl.
                for op in (od,om):
                    acc={}
                    def add(lits,lane,w):
                        key=tuple(sorted(lits.items()))
                        acc.setdefault(key,{});acc[key][lane]=acc[key].get(lane,0.)+w
                    for lits,w in magnitude_terms(azb,0,16):add(lits,BL,S*w)
                    for lits,w in magnitude_terms(azb,16,32):add(lits,BH,S*w)
                    for digit in range(8):
                        lo=4*(7-digit)
                        for lits,w in magnitude_terms(stk,lo,lo+4):add(lits,A0+digit,S*w)
                    # UL0 = |a| >> 20 (big) or |a| >> 28 (small: |b| < 256)
                    for lits,w in magnitude_terms(stk,20,32):add(lits,UL,S*w)
                    delta=magnitude_terms(stk,28,32)+[(l,-w) for l,w in magnitude_terms(stk,20,32)]
                    for lits,w in delta:
                        for form,sign in small_forms:
                            add({**lits,**form},UL,S*w*sign)
                    for key,writes in acc.items():
                        writes={c:v for c,v in writes.items() if v!=0.}
                        if writes:conj(2,(op,mid),dict(key),writes)
        else:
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
            for stage,compiler in enumerate((STG.stage1(),STG.stage2(digit),STG.stage3(digit))):
                wire(3+3*(digit-2)+stage,compiler,big)
        for digit in range(8):
            wire(3+2*digit,STG.small_stage1(),small)
            wire(4+2*digit,STG.small_stage2(digit),small)
        wire(19,STG.decoder_small()[0],ms)
        for index,compiler in enumerate(V.decoder_big_v4b() if divide=='v4b' else STG.decoder_big()):
            wire(21+index,compiler,mb,lowbyte=index==2)
        if signed:
            _wire_sign_restore(vm,B,predicate,conj,od,om,mid,one)
        # Later byte2 cannot read QBIT16..23 written in L23. Its L23 attention
        # instead copies the scalar prepared at L22, then this FFN decodes it.
        if divide!='v4b':   # v4b: byte 2 rides the base head-2 bit copy (bits ready at L22)
            att=vm.model.model.layers[23].self_attn
            att.v_proj.weight[33,mapping[R.L.BORROW+3]]=1.
            att.o_proj.weight[mapping[R.L.NEXT_LOW],2*_BASE.HD+33]=1.
            if V is not None:extra=V.byte2_decoder()
            else:extra=R.Compiler();D.byte_bits(extra,R.L.NEXT_LOW,D.RB)
            wire(23,extra,m2,byte2=True)
    vm.ffn_units=counts
    vm.div_added_units={i:counts[i]-original[i] for i in range(24)}
    vm.divide=divide
    vm.div_unit_ranges={i:(original[i],counts[i]) for i in range(24)}
    vm.signed_divmod=bool(signed)
    vm.div_scratch_contract=(('signed' if signed else 'unsigned')+
                             ' DIV/MOD; strict35 frame; final residue scalar gather')


# ---------------------------------------------------------------- signed DIV/MOD ---
NEG_CH, NEG23_CH = 86, 87          # free residual channels (no reader/writer in the v4 build)


def magnitude_terms(src, i0, i1):
    """[(literals, weight)] with  sum weight * [all literals hold] == (|x| >> i0) mod 2^(i1-i0)
    for the 32-bit word x whose bits are the +-1.5 literals src+0..src+31 (|x| = 2^32 - x for
    x >= 2^31, so INT_MIN -> 2^31).  |x| = (x XOR s) + s, s = bit 31:
      limb = sum_{i0<=i<i1, i<31} 2^(i-i0) (x_i + s - 2 x_i s) + c_{i0} - 2^(i1-i0) c_{i1},
    c_k = [s and bits 0..k-1 clear] (c_0 = s, c_32 = 0)."""
    s31 = src + 31
    out, ps = [], 0
    for i in range(i0, min(i1, 31)):
        out.append(({src + i: 1}, float(1 << (i - i0))))
        out.append(({src + i: 1, s31: 1}, -float(2 << (i - i0))))
        ps += 1 << (i - i0)
    if i0 == 0:
        ps += 1
    else:
        out.append(({s31: 1, **{src + j: -1 for j in range(i0)}}, 1.0))
    if i1 < 32:
        out.append(({s31: 1, **{src + j: -1 for j in range(i1)}}, -float(1 << (i1 - i0))))
    if ps:
        out.append(({s31: 1}, float(ps)))
    return out


def _wire_sign_restore(vm, B, predicate, conj, od, om, mid, one):
    """NEG at L12 (DIV/MOD row), the L23 copies, and the L23 VBIT negation units."""
    m = vm.model
    with torch.no_grad():
        for ch in (NEG_CH, NEG23_CH):       # the channels must be untouched by the base build
            assert m.model.embed_tokens.weight[:, ch].abs().sum() == 0
            for L in m.model.layers:
                a, f = L.self_attn, L.mlp
                for w in (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, f.gate_proj.weight,
                          f.up_proj.weight):
                    assert w[:, ch].abs().sum() == 0, ch
                for w in (a.o_proj.weight, f.down_proj.weight):
                    assert w[ch, :].abs().sum() == 0, ch
    a31, b31 = B.CMP_STK[0] + 31, B.AZB[0] + 31
    conj(12, (od, mid), {a31: 1, b31: -1}, {NEG_CH: 1.})
    conj(12, (od, mid), {a31: -1, b31: 1}, {NEG_CH: 1.})
    conj(12, (om, mid), {a31: 1}, {NEG_CH: 1.})
    HD = _BASE.HD
    att = m.model.layers[23].self_attn
    lowb = B.CMP_STK[0]                  # rows 6..8: zero and unread at L23 (probed + asserted)
    with torch.no_grad():
        assert att.v_proj.weight[32].abs().sum() == 0
        assert att.o_proj.weight[lowb:lowb + 24, :].abs().sum() == 0
        att.v_proj.weight[32, NEG_CH] = 1.
        for k in range(4):
            assert att.o_proj.weight[:, k * HD + 32].abs().sum() == 0
            att.o_proj.weight[NEG23_CH, k * HD + 32] = 1.
            for j in range(8 * k):
                assert att.o_proj.weight[:, k * HD + j].abs().sum() == 0, (k, j)
                att.o_proj.weight[lowb + j, k * HD + j] = 1.
    # L23 FFN: on byte row k (ARITH_ROWS+k), bit j = 8k + jj of the result x:
    #   VBIT_jj += 8 * NEG * [bits < j not all clear] * (1 - 2 x_j)
    #           = 8*( P(N,~x_j) - P(N,x_j) - P(N,~x_j,~x_<j) + P(N,x_j,~x_<j) )
    # with 0/1 inputs: literal +1 for "= 1", -1 for "= 0"; threshold (#positive) - 1/2.
    # The row one-hot and NEG23 carry weight GUARD: on other rows ARITH_BYTE / CMP_STK hold
    # other values (CPAXB, +-1.5 bits, immediates), whose literal sum is assumed < GUARD - 1/2 (gated runs),
    # so a unit can only be ON on its own byte row with NEG23 = 1 (where its literals are 0/1).
    GUARD = 65536.

    def lit_pred(lits, writes, ones):
        pos = sum(1 for v in lits.values() if v > 0)
        terms = {c: float(v) for c, v in lits.items()}
        terms.update({c: GUARD for c in ones})
        predicate(23, terms, GUARD * len(ones) + pos - 0.5, writes)
    for k in range(4):
        row = B.ARITH_ROWS[0] + k
        for jj in range(8):
            j = 8 * k + jj
            if j == 0:
                continue
            xj = B.ARITH_BYTE[0] + jj
            low = {}
            for i in range(j):           # bits below j: this byte's (ARITH_BYTE), lower bytes (LOWB)
                low[(B.ARITH_BYTE[0] + i - 8 * k) if i >= 8 * k else (lowb + i)] = -1
            vb = B.VBIT[0] + jj
            ones = (row, NEG23_CH)
            lit_pred({xj: -1}, {vb: 8.}, ones)
            lit_pred({xj: 1}, {vb: -8.}, ones)
            lit_pred({xj: -1, **low}, {vb: -8.}, ones)
            lit_pred({xj: 1, **low}, {vb: 8.}, ones)
