"""CPU component probe for radix-16 division; not a causal VM implementation.

Inputs are exact test-fixture residual states. Every arithmetic transition
uses stock Qwen2 RMSNorm and SwiGLU at hidden896/intermediate4864 in fp32.
No reference values are injected after initialization. Reference integers
are used only to score the intermediate states and final result.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2RMSNorm

HIDDEN, INTERMEDIATE = 896, 4864
BASE = 1 << 16
SCALE = 1 / (1 << 20)
FLAG_SCALE = 1 / 16
MASK = (1 << 32)-1


class Layout:
    ONE, COMP, BL, BH, UL, UH = range(6)
    A = 6                  # Eight dividend nibbles, most significant first.
    BORROW = 14            # 16 candidate low-limb borrow counts.
    NEXT_LOW = 30          # 16 candidate radix-shift carry counts.
    NEXT_HIGH = 46         # 16 candidate next high residues.
    VALID = 62             # 15 prefix validity flags (candidate1..15).
    QBIT = 77              # 32 quotient bits, little-endian.
    USED = 109
    BACKGROUND = 128


L = Layout()


class Compiler:
    """Compile sums of gated linear terms into a genuine stock SwiGLU."""
    def __init__(self, compensate_linear=False):
        self.units = []
        self.compensate_linear = compensate_linear
        # Indices of the paired-SiLU step units (see step()); a builder may
        # rescale exactly these units' gates by a power of two (fp32-exact).
        self.step_units = set()

    def unit(self, gate, up, writes):
        self.units.append((gate, up, writes))

    def linear(self, terms, writes):
        if self.compensate_linear:
            # g(1)=1 and g'(1)=-1; normalized x*g(n) cancels the first-order
            # RMSNorm scale error for unconditional copies/residual clearing.
            for sign, coefficient in ((1., -1-2/math.e), (-1., -3-2*math.e)):
                self.unit({L.ONE: sign}, terms,
                          {dst: coefficient*value for dst, value in writes.items()})
        else:
            self.unit({L.ONE: 32.}, terms, {dst: value/32 for dst, value in writes.items()})

    def step(self, terms, threshold, writes):
        # Difference of two saturated SiLUs: stable integer-half threshold.
        for displacement, sign in ((-.25, 1.), (.25, -1.)):
            gate = {src: 128*value for src, value in terms.items()}
            gate[L.ONE] = gate.get(L.ONE, 0.)-128*(threshold+displacement)
            self.step_units.add(len(self.units))
            self.unit(gate, {L.ONE: 1.}, {dst: sign*value/64 for dst, value in writes.items()})

    def gated(self, flag_terms, value_terms, writes):
        self.unit({src: value*32/FLAG_SCALE for src, value in flag_terms.items()},
                  value_terms, {dst: value/32 for dst, value in writes.items()})

    def compile(self):
        cfg = Qwen2Config(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE,
                          hidden_act="silu")
        mlp = Qwen2MLP(cfg).to(torch.float32).requires_grad_(False)
        assert len(self.units) <= INTERMEDIATE
        with torch.no_grad():
            for parameter in mlp.parameters():
                parameter.zero_()
            for index, (gate, up, writes) in enumerate(self.units):
                for src, value in gate.items():
                    mlp.gate_proj.weight[index, src] = value
                for src, value in up.items():
                    mlp.up_proj.weight[index, src] = value
                for dst, value in writes.items():
                    mlp.down_proj.weight[dst, index] = value
        return mlp


def silu_exact_step_gain(base=128):
    """Smallest power-of-two step gate scale >= base whose OFF gates are exact zeros.

    step() pairs gates at gain*(d +- 1/4) for a half-integer margin d = +-1/2, so the
    least negative OFF gate is -gain/4 (and -gain/2 for a single-unit predicate).  At
    the base 128 that is silu(-32) = -4e-13, a per-step leak.  Scaling a whole gate row
    by a power of two is exact in fp32 in every summation order, so ON outputs
    (silu(x) == x exactly for x >= 17) are unchanged when the down weight is divided
    by the same factor.  The returned gain is found by evaluating torch's fp32 SiLU.
    """
    gain = base
    while float(torch.nn.functional.silu(torch.tensor(-gain/4., dtype=torch.float32))) != 0.:
        gain *= 2
    return gain


def stage1():
    c = Compiler()
    for k in range(16):
        # d_low = u_low-k*b_low. Its floor is in [-k, 0].
        for borrow in range(k):
            c.step({L.BL: k/SCALE, L.UL: -1/SCALE}, borrow*BASE+.5,
                   {L.BORROW+k: SCALE})
    return c


def stage2(digit, compensate_linear=False):
    c = Compiler(compensate_linear)
    for k in range(16):
        # Candidate high difference already includes the low-limb borrow.
        terms = {L.UH: 1., L.BH: -k, L.BORROW+k: -1.}
        if k:
            c.step({src: value/SCALE for src, value in terms.items()}, -.5,
                   {L.VALID+k-1: FLAG_SCALE})
        if digit == 7:
            c.linear(terms, {L.NEXT_HIGH+k: 1.})
        else:
            # Prepare (16*r+next_a) before selection; otherwise this split
            # would require a fourth dependent layer per radix digit.
            c.linear({src: 16*value for src, value in terms.items()}, {L.NEXT_HIGH+k: 1.})
            for carry in range(1, 16):
                c.step({L.UL: 1/SCALE, L.BL: -k/SCALE, L.BORROW+k: BASE/SCALE},
                       carry*4096-.5, {L.NEXT_LOW+k: SCALE, L.NEXT_HIGH+k: SCALE})
    return c


def stage3(digit, compensate_linear=False):
    c = Compiler(compensate_linear)
    # Keep floor counts separate from low residues until this final affine
    # selection. Mixing 65536*step with a tiny raw residue in a down projection
    # loses low bits through cancellation, even without RMSNorm.
    factor = 1. if digit == 7 else 16.
    first = {L.UL: factor-1., L.BORROW: factor*BASE}
    if digit != 7:
        first.update({L.NEXT_LOW: -BASE, L.A+digit+1: 1.})
    c.linear(first, {L.UL: 1.})
    for k in range(1, 16):
        terms = {L.BL: -factor, L.BORROW+k: factor*BASE, L.BORROW+k-1: -factor*BASE}
        if digit != 7:
            terms.update({L.NEXT_LOW+k: -BASE, L.NEXT_LOW+k-1: BASE})
        c.gated({L.VALID+k-1: 1.}, terms, {L.UL: 1.})
    c.linear({L.UH: -1., L.NEXT_HIGH: 1.}, {L.UH: 1.})
    for k in range(1, 16):
        c.gated({L.VALID+k-1: 1.}, {L.NEXT_HIGH+k: 1., L.NEXT_HIGH+k-1: -1.}, {L.UH: 1.})
    for bit in range(4):
        terms = {}
        for k in range(1, 16):
            change = ((k >> bit) & 1)-(((k-1) >> bit) & 1)
            if change:
                terms[L.VALID+k-1] = change/FLAG_SCALE
        c.linear(terms, {L.QBIT+4*(7-digit)+bit: FLAG_SCALE})
    # Reclaim scratch through actual residual writes, without host clearing.
    for channel in range(L.BORROW, L.QBIT):
        c.linear({channel: -1.}, {channel: 1.})
    return c


def cases(extra=24):
    edges = [(0, 16), (1, 16), (15, 16), (16, 16), (17, 16), (MASK, 16),
             (MASK, 17), (MASK, 255), (MASK, 256), (MASK, 257), (MASK, 65535),
             (MASK, 65536), (MASK, (1 << 31)), (1 << 31, 1 << 31),
             ((1 << 31)-1, 1 << 31), (MASK, MASK), (MASK-1, MASK),
             (0x12345678, 0x10101), (0xDEADBEEF, 257)]
    for b, q in ((17, 255), (257, 65535), (65535, 255)):
        edges += [(b*q+d, b) for d in (-1, 0, 1)]
    rng = random.Random(193)
    edges += [(rng.randrange(1 << 32), rng.randrange(16, (1 << 32) if j % 2 else (1 << 16)))
              for j in range(extra)]
    return edges


@torch.inference_mode()
def probe(pairs, norm_k=3000., background_channels=0, start_digit=1, normalize=True,
          compensate_linear=False, norm_anchors=None, norm_gain=None, device="cpu"):
    """start_digit1 skips a provably-zero leading quotient nibble for b>=16."""
    assert start_digit in (0, 1)
    assert all(b >= 16 for _, b in pairs), "Small divisors require a separate circuit."
    x = torch.zeros(len(pairs), HIDDEN, dtype=torch.float32, device=device)
    x[:, L.ONE] = 1.
    anchors=[norm_k] if norm_anchors is None else list(norm_anchors)
    x[:, L.COMP] = anchors[0]
    for index,value in enumerate(anchors[1:]):
        x[:, HIDDEN-1-index] = value
    x[:, L.BACKGROUND:L.BACKGROUND+background_channels] = 1.5
    for row, (a, b) in enumerate(pairs):
        x[row, L.BL] = (b & 65535)*SCALE
        x[row, L.BH] = (b >> 16)*SCALE
        x[row, L.UL] = (a >> (28-4*start_digit))*SCALE
        for j in range(8):
            x[row, L.A+j] = ((a >> (28-4*j)) & 15)*SCALE
    norm = Qwen2RMSNorm(HIDDEN, eps=1e-6).to(device) if normalize else torch.nn.Identity()
    if normalize:
        norm.weight.fill_(norm_k/math.sqrt(HIDDEN) if norm_gain is None else norm_gain)
    initial_norm_one = float(norm(x)[0, L.ONE])
    first = [None]*len(pairs)
    traces = [[] for _ in pairs]
    reference_r = [a >> 28 if start_digit else 0 for a, _ in pairs]
    units = []
    for digit in range(start_digit, 8):
        for compiler in (stage1(), stage2(digit, compensate_linear), stage3(digit, compensate_linear)):
            units.append(len(compiler.units))
            mlp = compiler.compile().to(device)
            x = x+mlp(norm(x))
        for row, (a, b) in enumerate(pairs):
            u = 16*reference_r[row]+((a >> (28-4*digit)) & 15)
            qdigit, reference_r[row] = divmod(u, b)
            want_u = reference_r[row] if digit == 7 else 16*reference_r[row]+((a >> (24-4*digit)) & 15)
            expected = (want_u & 65535, want_u >> 16)
            got = (float(x[row, L.UL]/SCALE), float(x[row, L.UH]/SCALE))
            bits = x[row, L.QBIT+4*(7-digit):L.QBIT+4*(8-digit)]/FLAG_SCALE
            gotq = sum(int(value > .5) << bit for bit, value in enumerate(bits))
            record = {"digit":digit, "quotient_digit":gotq, "expected_quotient_digit":qdigit,
                      "low":got[0], "high":got[1], "expected_low":expected[0], "expected_high":expected[1]}
            traces[row].append(record)
            if first[row] is None and (gotq != qdigit or max(abs(got[j]-expected[j]) for j in (0,1)) >= .5):
                first[row] = record
    results = []
    for row, (a,b) in enumerate(pairs):
        bits = x[row, L.QBIT:L.QBIT+32]/FLAG_SCALE
        q = sum(int(value > .5) << bit for bit,value in enumerate(bits))
        # Reporting only: host rounding is not a compiled MOD byte decoder.
        lo, hi = float(x[row,L.UL]/SCALE), float(x[row,L.UH]/SCALE)
        r = round(lo)+BASE*round(hi)
        results.append({"a":a,"b":b,"quotient":q,"expected_quotient":a//b,
                        "rounded_remainder_for_audit_only":r,"expected_remainder":a%b,
                        "quotient_exact":q==a//b,"rounded_remainder_exact":r==a%b,
                        "first_failure":first[row],"digit_trace":traces[row]})
    return {"norm_k":anchors[0],"norm_anchors":anchors,"norm_gain":norm_gain,"device":device,
            "background_channels":background_channels,
            "background_value":1.5,"rmsnorm_enabled":normalize,
            "linear_first_order_compensation":compensate_linear,
            "initial_normalized_one":initial_norm_one,"hidden":HIDDEN,"intermediate":INTERMEDIATE,
            "stages":len(units),"mlp_forward_calls":len(units),
            "ffn_units":units,"scratch_channels":L.USED,
            "start_digit":start_digit,"component_only":True,"causal_model_run":False,
            "mod_byte_decoder_implemented":False,"small_divisors_implemented":False,
            "quotient_exact":sum(r["quotient_exact"] for r in results),
            "rounded_remainder_exact":sum(r["rounded_remainder_exact"] for r in results),
            "all_intermediate_limbs_within_half_unit":sum(r["first_failure"] is None for r in results),
            "total":len(results),"cases":results}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--report",required=True)
    p.add_argument("--extra",type=int,default=24)
    p.add_argument("--three-anchor",action="store_true")
    p.add_argument("--gain-exponent",type=int,default=20)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    pairs=cases(args.extra)
    import resource
    import time
    started=time.monotonic()
    reports=[]
    if args.three_anchor:
        gain=2**args.gain_exponent
        reports.append(probe(pairs,norm_anchors=[24*gain,16*gain,8*gain],
                             norm_gain=gain,background_channels=256,device=args.device))
    else:
        for norm_k, background, normalize in ((3000.,0,False),(3000.,0,True),(3000.,64,True),(1e12,64,True)):
            report=probe(pairs,norm_k=norm_k,background_channels=background,normalize=normalize)
            reports.append(report)
            print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
        report=probe(pairs,norm_k=3000.,background_channels=64,compensate_linear=True)
        reports.append(report)
        print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
    if args.three_anchor:
        print(json.dumps({k:v for k,v in reports[0].items() if k!='cases'}),flush=True)
    resources={"elapsed_seconds":time.monotonic()-started,
               "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(json.dumps(resources),flush=True)
    Path(args.report).write_text(json.dumps({"resources":resources,"probes":reports},indent=2)+'\n')


if __name__=="__main__":
    main()
