"""llmvm-fp32-frames: the fp32 half-limb min-param machine behind a 35-byte frame.

Every 32-bit value is TWO float32 lanes (16-bit halves, lo + 2^16 hi).  Every
intermediate is an integer below 2^22 (or a power-of-two multiple of one), so
float32 is exact.  Units: half-limb add/sub with a two-stage carry normaliser,
byte schoolbook MUL with a byte carry chain, 32-round radix-2 long division
(the fp32 package's DIV/MOD method), bit-explosion bitwise, a 5-stage bit
barrel shifter for SHL/SHR, two-limb signed compares, SwiGLU one-hot dispatch.
The frame interface (embed, roles, fetch, memory heads, emission) is shared with
the fp64 build (frame.py) with float32 head constants.
"""
from __future__ import annotations

from typing import List

import numpy as np

from . import codec as C
from . import frame as F
from .cells import Cells
from .core import Spec
from .fp64 import BIN, EXT_REQ, IO_KEEP, O, io_flags, signed_divmod_default

H16 = 65536.0
ROUND_C32 = 1.5 * 2.0 ** 23


def halves_of_bytes(c: Cells, b, lo, hi, step=True):
    c.lin(lo, [(b[0], 1.0), (b[1], 256.0)], role="half", step=step)
    c.lin(hi, [(b[2], 1.0), (b[3], 256.0)], role="half", step=step)


def norm(c: Cells, lo_raw, hi_raw, out_lo, out_hi, lo_b=0.0, hi_b=0.0, step=True, tag="n"):
    """(lo, hi) = carry-normalised (lo_raw + lo_b, hi_raw + hi_b) mod 2^32.
    Inputs integer with |raw| < 2^21."""
    mid = c._name("HMID")
    c.lin(out_lo, lo_raw, lo_b, role="norm_id", step=step)
    c.lin(mid, hi_raw, hi_b, role="norm_id", step=step)
    c.floordiv_pow2(lo_raw, 16, [(out_lo, -H16), (mid, 1.0)], role="norm_q", step=step, xb=lo_b)
    c.lin(out_hi, [(mid, 1.0)], role="norm_id", step=step)
    c.floordiv_pow2([(mid, 1.0)], 16, [(out_hi, -H16)], role="norm_q", step=step)


def bytes_of_halves(c: Cells, lo, hi, outs, step=True):
    c.lin(outs[0], [(lo, 1.0)], role="bytes_id", step=step)
    c.floordiv_pow2([(lo, 1.0)], 8, [(outs[0], -256.0), (outs[1], 1.0)], role="bytes_q", step=step)
    c.lin(outs[2], [(hi, 1.0)], role="bytes_id", step=step)
    c.floordiv_pow2([(hi, 1.0)], 8, [(outs[2], -256.0), (outs[3], 1.0)], role="bytes_q", step=step)


def build(verbose=False, io=None, signed_divmod=None, unbounded=False, cam_dcap=None,
          fetch24=False, ext_io=False, in_wrap=None) -> Spec:
    """io: None (base frame build) | "neural" | "tool" (0.5B I/O protocol, byte memory).
    signed_divmod: c4.c's signed truncating DIV/MOD (docs/SIGNED_DIVMOD.md); default from
    LLMVM_SIGNED_DIVMOD=1 (else unsigned).
    unbounded: periodic position lane + clipped memory-head distance (FRAMES_UNBOUNDED_EVICTION);
    cam_dcap overrides the memory-head distance cap (test builds only).
    fetch24 / ext_io: opt-in Doom variant (docs/FRAMES_DOOM.md), see fp64.build.
    in_wrap: input-row index INIDX mod 2^22 (frame.build_frame_front); None = on iff fetch24,
    True = opt-in for a non-Doom unbounded I/O build (docs/HORIZONS.md §2.3)."""
    assert not ext_io or io == "tool", "ext_io extends the tool-mode protocol"
    sdm = signed_divmod_default(signed_divmod)
    s = Spec(np.float32, C.VOCAB_IO if io else C.VOCAB, ROUND_C32)
    c = Cells(s)
    H = F.HEADS32
    if unbounded:
        H = F.unbounded(H, "fp32")
        if cam_dcap:
            H["cam_dcap"] = int(cam_dcap)
    F.build_frame_front(c, H, io, fetch24=fetch24, ext=ext_io, in_wrap=in_wrap)
    st = True
    # ------------------------------------------------ previous-frame words --
    for r in C.REGS:
        halves_of_bytes(c, [f"G{r}_b{j}" for j in range(4)], f"{r}_lo", f"{r}_hi")
    if not io:
        halves_of_bytes(c, [f"GV_b{j}" for j in range(4)], "GV_lo", "GV_hi", step=False)
    F.fetch(c, H, [f"GPC_b{j}" for j in range(4)], None)
    halves_of_bytes(c, [f"IMM_b{j}" for j in range(4)], "IMM_lo", "IMM_hi")
    gv = [[("GV_lo", 1.0)], [("GV_hi", 1.0)]]

    def read_word(word, first_bytes, tag, out, base=0):
        rb = []
        for k in range(4):
            if k == 0 and first_bytes:
                qb = first_bytes
            else:
                qb = [f"Q{tag}{k}_b{j}" for j in range(4)]
                norm(c, [(word + "_lo", 1.0)], [(word + "_hi", 1.0)], f"Q{tag}{k}_lo", f"Q{tag}{k}_hi",
                     lo_b=float(base + k))
                bytes_of_halves(c, f"Q{tag}{k}_lo", f"Q{tag}{k}_hi", qb)
            F.mem_read_byte(c, H, qb, f"RB_{tag}_{k}", f"q{tag}{k}")
            rb.append(f"RB_{tag}_{k}")
        halves_of_bytes(c, rb, out + "_lo", out + "_hi")

    if io:
        F.io_key_flags(c, H)
        halves_of_bytes(c, [f"GA_b{j}" for j in range(4)], "FA_lo", "FA_hi", step=False)
        norm(c, [("FA_lo", 1.0), ("JOFF", 1.0)], [("FA_hi", 1.0)], "FK_lo", "FK_hi", step=False)
        # input row address: i (< 2^21 rows) + kind base (all bases are multiples of 2^16)
        c.lin("IAH", [("KB_IB", C.IN_BASE / H16), ("KB_IS", C.STDIN_BASE / H16),
                      ("KB_F", C.FLAG_BASE / H16)], role="in_addr")
        c.lin("IAL", [("INIDX", 1.0)], role="in_addr")
        norm(c, [("IAL", 1.0)], [("IAH", 1.0)], "IK_lo", "IK_hi", step=False)
        for h in ("lo", "hi"):
            c.gate([("KF", 1.0)], 0, [(f"FK_{h}", 1.0)], 0, [(f"MKW_{h}", 1.0)], role="keyword")
            c.gate([("INROW", 1.0)], 0, [(f"IK_{h}", 1.0)], 0, [(f"MKW_{h}", 1.0)], role="keyword")
        bytes_of_halves(c, "MKW_lo", "MKW_hi", [f"MK_b{j}" for j in range(4)], step=False)
        for j in range(4):
            c.prod([(f"MK_b{j}", 1.0)], 0, [(f"MK_b{j}", 1.0)], 0, [(f"MK_sq{j}", 1.0)], role="square")
        read_word("AX", [f"GAX_b{j}" for j in range(4)], "AX", "RAX")
        read_word("BP", [f"GBP_b{j}" for j in range(4)], "BP", "RBP")
        norm(c, [("BP_lo", 1.0)], [("BP_hi", 1.0)], "BP4_lo", "BP4_hi", lo_b=4.0)
        bytes_of_halves(c, "BP4_lo", "BP4_hi", [f"BP4_b{j}" for j in range(4)])
        read_word("BP", [f"BP4_b{j}" for j in range(4)], "BP4", "RBP4", base=4)
    else:
        F.mem_read(c, H, [f"GAX_b{j}" for j in range(4)], gv, [[("RAX_lo", 1.0)], [("RAX_hi", 1.0)]], "qax")
        F.mem_read(c, H, [f"GBP_b{j}" for j in range(4)], gv, [[("RBP_lo", 1.0)], [("RBP_hi", 1.0)]], "qbp")
        norm(c, [("BP_lo", 1.0)], [("BP_hi", 1.0)], "BP4_lo", "BP4_hi", lo_b=4.0)
        bytes_of_halves(c, "BP4_lo", "BP4_hi", [f"BP4_b{j}" for j in range(4)])
        F.mem_read(c, H, [f"BP4_b{j}" for j in range(4)], gv, [[("RBP4_lo", 1.0)], [("RBP4_hi", 1.0)]], "qbp4")
    Al, Ah, Bl, Bh = "STK_lo", "STK_hi", "AX_lo", "AX_hi"
    # ------------------------------------------------------- bit explosion --
    bits = {}
    for tag, src in (("a", "GSTK"), ("b", "GAX")):
        for j in range(4):
            bl = f"{src}_b{j}"
            c.lin(f"bit{tag}_{8*j}", [(bl, 1.0)], role="bits_id", step=st)
            for k in range(1, 9):
                outs = [(f"bit{tag}_{8*j+k-1}", -2.0)]
                if k < 8:
                    outs.append((f"bit{tag}_{8*j+k}", 1.0))
                c.floordiv_pow2([(bl, 1.0)], k, outs, role="bits_q", step=st)
    # ------------------------------------------------------------ bitwise --
    for i in range(32):
        half = "ANDLO" if i < 16 else "ANDHI"
        c.relu([(f"bita_{i}", 1.0), (f"bitb_{i}", 1.0)], -1.0, [(half, float(2 ** (i % 16)))],
               role="and_bit", step=st)
    # --------------------------------------------------------------- cmp --
    dhi = [(Ah, 1.0), ("bita_31", -H16), (Bh, -1.0), ("bitb_31", H16)]
    dlo = [(Al, 1.0), (Bl, -1.0)]
    c.is_eq(dhi, 0, "EQH", role="cmp_eq", step=st)
    c.is_eq(dlo, 0, "EQL", role="cmp_eq", step=st)
    c.ge([(l, -w) for l, w in dhi], 1, "LTH", role="cmp_lt", step=st)
    c.ge([(l, -w) for l, w in dlo], 1, "LTL", role="cmp_lt", step=st)
    c.ge(dhi, 1, "GTH", role="cmp_gt", step=st)
    c.ge(dlo, 1, "GTL", role="cmp_gt", step=st)
    c.and2("EQH", "EQL", "CMP_EQ", role="and", step=st)
    c.lin("CMP_LT", [("LTH", 1.0)], role="cmp_comb", step=st)
    c.and2("EQH", "LTL", "CMP_LT", role="and", step=st)
    c.lin("CMP_GT", [("GTH", 1.0)], role="cmp_comb", step=st)
    c.and2("EQH", "GTL", "CMP_GT", role="and", step=st)
    # ------------------------------------------------------- add/sub/lea --
    norm(c, [(Al, 1.0), (Bl, 1.0)], [(Ah, 1.0), (Bh, 1.0)], "ADD_lo", "ADD_hi")
    norm(c, [(Al, 1.0), (Bl, -1.0)], [(Ah, 1.0), (Bh, -1.0)], "SUB_lo", "SUB_hi")
    norm(c, [("BP_lo", 1.0), ("IMM_lo", 4.0)], [("BP_hi", 1.0), ("IMM_hi", 4.0)], "LEA_lo", "LEA_hi")
    # --------------------------------------------------------------- mul --
    for i in range(4):
        for j in range(4 - i):
            c.prod([(f"GSTK_b{i}", 1.0)], 0, [(f"GAX_b{j}", 1.0)], 0, [(f"MC_{i+j}", 1.0)],
                   role="mul_byte", step=st)
    # byte carry chain
    prev = None
    for k in range(4):
        t = [(f"MC_{k}", 1.0)] + ([(prev, 1.0)] if prev else [])
        c.lin(f"MR_{k}", t, role="mul_id", step=st)
        if k < 3:
            kk = f"MK_{k}"
            c.floordiv_pow2(t, 8, [(f"MR_{k}", -256.0), (kk, 1.0)], role="mul_q", step=st)
            prev = kk
        else:
            c.floordiv_pow2(t, 8, [(f"MR_{k}", -256.0)], role="mul_q", step=st)
    c.lin("MUL_lo", [("MR_0", 1.0), ("MR_1", 256.0)], role="half", step=st)
    c.lin("MUL_hi", [("MR_2", 1.0), ("MR_3", 256.0)], role="half", step=st)
    # ------------------------------------------------- div/mod: long division --
    c.relu([(Bl, -1.0), (Bh, -1.0)], 1.0, [("BZERO", 1.0)], role="zero_det", step=st)
    dbit, DBl, DBh = "bita_{}", Bl, Bh
    if sdm:
        # signed: the long division below runs on |A|, |B|.  Negation (0 - x) mod 2^32 by
        # the half-limb carry normaliser, selected by the sign bit; |A| is re-exploded into
        # bits (per half, every value < 2^17: fp32-exact).
        for (xl, xh), sb, tag in (((Al, Ah), "bita_31", "DA"), ((Bl, Bh), "bitb_31", "DB")):
            norm(c, [(xl, -1.0)], [(xh, -1.0)], f"N{tag}_lo", f"N{tag}_hi", step=st)
            for h, x in (("lo", xl), ("hi", xh)):
                c.lin(f"{tag}_{h}", [(x, 1.0)], role="div_mag_id", step=st)
                c.gate([(sb, 1.0)], 0, [(f"N{tag}_{h}", 1.0), (x, -1.0)], 0, [(f"{tag}_{h}", 1.0)],
                       role="div_sign", step=st)
        for h in ("lo", "hi"):
            src = f"DA_{h}"
            base = 0 if h == "lo" else 16
            c.lin(f"dbit_{base}", [(src, 1.0)], role="bits_id", step=st)
            for k in range(1, 17):
                outs = [(f"dbit_{base + k - 1}", -2.0)]
                if k < 16:
                    outs.append((f"dbit_{base + k}", 1.0))
                c.floordiv_pow2([(src, 1.0)], k, outs, role="bits_q", step=st)
        dbit, DBl, DBh = "dbit_{}", "DB_lo", "DB_hi"
    Bl_, Bh_ = Bl, Bh
    Bl, Bh = DBl, DBh
    rlo: List = []
    rhi: List = []
    for i in range(32):
        bit = dbit.format(31 - i)
        plo = [(l, 2 * w) for l, w in rlo] + [(bit, 1.0)]      # 2r + bit, low half (raw)
        phi = [(l, 2 * w) for l, w in rhi]
        tp, tt, ge = c._name("DTP"), c._name("DTT"), c._name("DGE")
        c.floordiv_pow2(plo, 16, [(tp, 1.0)], role="div_tp", step=st)
        c.floordiv_pow2(plo + [(Bl, -1.0)], 16, [(tt, 1.0)], role="div_tt", step=st)
        dhi_ = phi + [(Bh, -1.0), (tt, 1.0)]
        c.ge(dhi_, 0, ge, role="div_ge", step=st)
        nlo, nhi = c._name("DRLO"), c._name("DRHI")
        dlo_ = plo + [(Bl, -1.0), (tt, -H16)]
        rplo = plo + [(tp, -H16)]
        rphi = phi + [(tp, 1.0)]
        c.gate([(ge, 1.0)], 0, dlo_, 0, [(nlo, 1.0)], role="div_sel", step=st)
        c.gate([(ge, -1.0)], 1.0, rplo, 0, [(nlo, 1.0)], role="div_sel", step=st)
        c.gate([(ge, 1.0)], 0, dhi_, 0, [(nhi, 1.0)], role="div_sel", step=st)
        c.gate([(ge, -1.0)], 1.0, rphi, 0, [(nhi, 1.0)], role="div_sel", step=st)
        rlo, rhi = [(nlo, 1.0)], [(nhi, 1.0)]
        qb = 31 - i
        c.lin("Q_lo" if qb < 16 else "Q_hi", [(ge, float(2 ** (qb % 16)))], role="div_qbit", step=st)
    Bl, Bh = Bl_, Bh_
    qlo, qhi = [("Q_lo", 1.0)], [("Q_hi", 1.0)]
    if sdm:
        # sign restore: q negated iff exactly one operand is negative, r takes the dividend's
        # sign; negation by the carry normaliser, selected by the sign
        c.lin("NQ", [("bita_31", 1.0), ("bitb_31", 1.0)], role="div_xor", step=st)
        c.relu([("bita_31", 1.0), ("bitb_31", 1.0)], -1.0, [("NQ", -2.0)], role="div_xor", step=st)
        for (xl, xh), n, tag in ((("Q_lo", "Q_hi"), "NQ", "SQ"), ((rlo, rhi), "bita_31", "SR")):
            xl = [(xl, 1.0)] if isinstance(xl, str) else xl
            xh = [(xh, 1.0)] if isinstance(xh, str) else xh
            norm(c, [(l, -w) for l, w in xl], [(l, -w) for l, w in xh], f"N{tag}_lo", f"N{tag}_hi",
                 step=st)
            for h, x in (("lo", xl), ("hi", xh)):
                c.lin(f"{tag}_{h}", x, role="div_restore_id", step=st)
                c.gate([(n, 1.0)], 0, [(f"N{tag}_{h}", 1.0)] + [(l, -w) for l, w in x], 0,
                       [(f"{tag}_{h}", 1.0)], role="div_sign", step=st)
        qlo, qhi = [("SQ_lo", 1.0)], [("SQ_hi", 1.0)]
        rlo, rhi = [("SR_lo", 1.0)], [("SR_hi", 1.0)]
    c.gate([("BZERO", -1.0)], 1.0, qlo, 0, [("DIV_lo", 1.0)], role="div_zero", step=st)
    c.gate([("BZERO", -1.0)], 1.0, qhi, 0, [("DIV_hi", 1.0)], role="div_zero", step=st)
    c.gate([("BZERO", -1.0)], 1.0, rlo, 0, [("MOD_lo", 1.0)], role="div_zero", step=st)
    c.gate([("BZERO", -1.0)], 1.0, rhi, 0, [("MOD_hi", 1.0)], role="div_zero", step=st)
    # ------------------------------------------------------------ shifts --
    c.ge([(Bl, 1.0), (Bh, 32.0)], 32, "BIG32", role="shift_big", step=st)
    shl = [[(f"bita_{i}", 1.0)] for i in range(32)]
    shr = [[(f"bita_{i}", 1.0)] for i in range(32)]
    for k in range(5):
        sh = 2 ** k
        nshl, nshr = [], []
        for i in range(32):
            src = shl[i - sh] if i - sh >= 0 else []
            d = c._name("SHLD")
            c.gate([(f"bitb_{k}", 1.0)], 0, src + [(l, -w) for l, w in shl[i]], 0, [(d, 1.0)],
                   role="barrel", step=st)
            nshl.append(shl[i] + [(d, 1.0)])
            src = shr[i + sh] if i + sh <= 31 else shr[31]
            d = c._name("SHRD")
            c.gate([(f"bitb_{k}", 1.0)], 0, src + [(l, -w) for l, w in shr[i]], 0, [(d, 1.0)],
                   role="barrel", step=st)
            nshr.append(shr[i] + [(d, 1.0)])
        shl, shr = nshl, nshr
    for name, vec in (("SHL", shl), ("SHR", shr)):
        for half in (0, 1):
            w = [(l, ww * float(2 ** (i % 16))) for i in range(16 * half, 16 * half + 16)
                 for l, ww in vec[i]]
            c.gate([("BIG32", -1.0)], 1.0, w, 0, [(f"{name}_{'lo' if half == 0 else 'hi'}", 1.0)],
                   role="shift_big", step=st)
    c.and2("BIG32", "bita_31", "SHRNEG", role="and", step=st)
    c.lin("SHR_lo", [("SHRNEG", H16 - 1)], role="shr_fill", step=st)
    c.lin("SHR_hi", [("SHRNEG", H16 - 1)], role="shr_fill", step=st)
    # --------------------------------------------------------- dispatch --
    def disp(gates, gb, val: str, out: str):
        for h in ("lo", "hi"):
            v = [(f"{val}_{h}", 1.0)] if isinstance(val, str) else val[h]
            c.gate(gates, gb, v, 0, [(f"{out}_{h}", 1.0)], role="dispatch", step=st)

    for k in ("ADD", "SUB", "MUL", "DIV", "MOD", "SHL", "SHR"):
        disp([(O(k), 1.0)], 0, k, "AXN")
    disp([(O("AND"), 1.0)], 0, {"lo": [("ANDLO", 1.0)], "hi": [("ANDHI", 1.0)]}, "AXN")
    disp([(O("OR"), 1.0)], 0, {"lo": [(Al, 1.0), (Bl, 1.0), ("ANDLO", -1.0)],
                               "hi": [(Ah, 1.0), (Bh, 1.0), ("ANDHI", -1.0)]}, "AXN")
    disp([(O("XOR"), 1.0)], 0, {"lo": [(Al, 1.0), (Bl, 1.0), ("ANDLO", -2.0)],
                                "hi": [(Ah, 1.0), (Bh, 1.0), ("ANDHI", -2.0)]}, "AXN")
    for k, lane, neg in (("EQ", "CMP_EQ", False), ("NE", "CMP_EQ", True),
                         ("LT", "CMP_LT", False), ("GE", "CMP_LT", True),
                         ("GT", "CMP_GT", False), ("LE", "CMP_GT", True)):
        if neg:
            c.gate([(O(k), 1.0)], 0, [(lane, -1.0)], 1.0, [("AXN_lo", 1.0)], role="dispatch", step=st)
        else:
            c.gate([(O(k), 1.0)], 0, [(lane, 1.0)], 0, [("AXN_lo", 1.0)], role="dispatch", step=st)
    disp([(O("IMM"), 1.0)], 0, "IMM", "AXN")
    disp([(O("LEA"), 1.0)], 0, "LEA", "AXN")
    disp([(O("LI"), 1.0)], 0, "RAX", "AXN")
    keep_ax = [(O(k), 1.0) for k in ("JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "PSH", "SI",
                                     "NOP", "HALT")]
    if io:
        keep_ax += [(O(k), 1.0) for k in IO_KEEP + ["SC"] + (EXT_REQ if ext_io else [])]
        if ext_io:      # PUTCHAR returns its argument: AX <- mem[SP]
            disp([(O("PUTCHAR"), 1.0)], 0, "STK", "AXN")
        c.ge([("RB_AX_0", 1.0)], 128, "LCNEG", role="lc_sign", step=st)
        disp([(O("LC"), 1.0)], 0, {"lo": [("RB_AX_0", 1.0), ("LCNEG", 65280.0)],
                                   "hi": [("LCNEG", 65535.0)]}, "AXN")
    disp(keep_ax, 0, "AX", "AXN")
    # SP
    norm(c, [("SP_lo", 1.0)], [("SP_hi", 1.0)], "SPM4_lo", "SPM4_hi", lo_b=-4.0)
    norm(c, [("SP_lo", 1.0)], [("SP_hi", 1.0)], "SPP4_lo", "SPP4_hi", lo_b=4.0)
    norm(c, [("SP_lo", 1.0), ("IMM_lo", -4.0)], [("SP_hi", 1.0), ("IMM_hi", -4.0)],
         "SPENT_lo", "SPENT_hi", lo_b=-4.0)
    norm(c, [("SP_lo", 1.0), ("IMM_lo", 4.0)], [("SP_hi", 1.0), ("IMM_hi", 4.0)], "SPADJ_lo", "SPADJ_hi")
    norm(c, [("BP_lo", 1.0)], [("BP_hi", 1.0)], "SPLEV_lo", "SPLEV_hi", lo_b=8.0)
    disp([(O("PSH"), 1.0), (O("JSR"), 1.0)], 0, "SPM4", "SPN")
    disp([(O(k), 1.0) for k in BIN + ["SI"] + (["SC"] if io else [])], 0, "SPP4", "SPN")
    disp([(O("ENT"), 1.0)], 0, "SPENT", "SPN")
    disp([(O("ADJ"), 1.0)], 0, "SPADJ", "SPN")
    disp([(O("LEV"), 1.0)], 0, "SPLEV", "SPN")
    disp([(O(k), 1.0) for k in ("LEA", "IMM", "JMP", "BZ", "BNZ", "LI", "NOP", "HALT")
           + (tuple(IO_KEEP) + ("LC",) if io else ())
           + (tuple(EXT_REQ) + ("PUTCHAR",) if ext_io else ())], 0, "SP", "SPN")
    # BP
    disp([(O("ENT"), 1.0)], 0, "SPM4", "BPN")
    disp([(O("LEV"), 1.0)], 0, "RBP", "BPN")
    disp([(O("ENT"), -1.0), (O("LEV"), -1.0)], 1.0, "BP", "BPN")
    # PC
    c.relu([(Bl, -1.0), (Bh, -1.0)], 1.0, [("AXZ", 1.0)], role="zero_det", step=st)
    c.and2(O("BZ"), "AXZ", "TAKEN", role="and", step=st)
    c.and2(O("BNZ"), "AXZ", "TAKEN", role="and", step=st, neg_b=True)
    norm(c, [("PC_lo", 1.0)], [("PC_hi", 1.0)], "PC1_lo", "PC1_hi", lo_b=1.0)
    gimm = [(O("JMP"), 1.0), (O("JSR"), 1.0), ("TAKEN", 1.0)]
    disp(gimm, 0, "IMM", "PCN")
    disp([(O("LEV"), 1.0)], 0, "RBP4", "PCN")
    disp([(l, -w) for l, w in gimm] + [(O("LEV"), -1.0)], 1.0, "PC1", "PCN")
    # memory row
    c.lin("STORE", [(O(k), 1.0) for k in ("PSH", "SI", "JSR", "ENT") + (("SC",) if io else ())],
          role="store", step=st)
    disp([(O("PSH"), 1.0), (O("JSR"), 1.0), (O("ENT"), 1.0)], 0, "SPM4", "MADDR")
    disp([(O("SI"), 1.0)] + ([(O("SC"), 1.0)] if io else []), 0, "STK", "MADDR")
    if io:
        outs, reqs = io_flags(io, ext_io)
        c.lin("PRT", [(O(k), 1.0) for k in outs], role="io_flag", step=st)
        c.lin("REQ", [(O(k), 1.0) for k in reqs], role="io_flag", step=st)
        for k in outs:
            c.gate([(O(k), 1.0)], 0, [("GSTK_b0" if k == "PUTCHAR" else "GAX_b0", 1.0)], 0,
                   [("MADDR_lo", 1.0)], role="dispatch", step=st)
        c.gate([(O("SC"), 1.0)], 0, [("GAX_b0", 1.0)], 0, [("MVAL_lo", 1.0)], role="dispatch", step=st)
    disp([(O("PSH"), 1.0), (O("SI"), 1.0)], 0, "AX", "MVAL")
    disp([(O("JSR"), 1.0)], 0, "PC1", "MVAL")
    disp([(O("ENT"), 1.0)], 0, "BP", "MVAL")
    bytes_of_halves(c, "SPN_lo", "SPN_hi", [f"NB_SP_{j}" for j in range(4)])
    if io:
        stk_bytes_io32(c, H)
    else:
        F.mem_read(c, H, [f"NB_SP_{j}" for j in range(4)], gv, [[("RSP_lo", 1.0)], [("RSP_hi", 1.0)]], "qsp")
        c.is_eq([("MADDR_lo", 1.0), ("SPN_lo", -1.0)], 0, "AEQL", role="eqdet", step=st)
        c.is_eq([("MADDR_hi", 1.0), ("SPN_hi", -1.0)], 0, "AEQH", role="eqdet", step=st)
        c.relu([("STORE", 1.0), ("AEQL", 1.0), ("AEQH", 1.0)], -2.0, [("HIT", 1.0)], role="and3", step=st)
        disp([("HIT", 1.0)], 0, "MVAL", "STKN")
        disp([("HIT", -1.0)], 1.0, "RSP", "STKN")
    c.and2(O("HALT"), "VALID", "HALT_NEXT", role="and", step=st)
    for name, lane in (("PC", "PCN"), ("AX", "AXN"), ("BP", "BPN"), ("STK", "STKN"),
                       ("MA", "MADDR"), ("MV", "MVAL")):
        if io and name in ("STK", "MV"):
            continue                        # computed above (byte-wise)
        bytes_of_halves(c, f"{lane}_lo", f"{lane}_hi", [f"NB_{name}_{j}" for j in range(4)])
    nb = {f: [f"NB_{f}_{j}" for j in range(4)] for f in C.REGS + ["MA", "MV"]}
    F.build_emit(c, H, nb, "STORE", "HALT_NEXT",
                 io_flags=dict(PRT="PRT", REQ="REQ") if io else None)
    return s


def stk_bytes_io32(c: Cells, H):
    """STK' bytes with byte memory (fp32 halves); see fp64.stk_bytes_io."""
    st = True
    bytes_of_halves(c, "MVAL_lo", "MVAL_hi", [f"NB_MV_{j}" for j in range(4)])
    rb = []
    for k in range(4):
        if k == 0:
            qb = [f"NB_SP_{j}" for j in range(4)]
        else:
            qb = [f"QSP{k}_b{j}" for j in range(4)]
            norm(c, [("SPN_lo", 1.0)], [("SPN_hi", 1.0)], f"QSP{k}_lo", f"QSP{k}_hi", lo_b=float(k))
            bytes_of_halves(c, f"QSP{k}_lo", f"QSP{k}_hi", qb)
        F.mem_read_byte(c, H, qb, f"RB_SP_{k}", f"qsp{k}")
        rb.append(f"RB_SP_{k}")
    norm(c, [("SPN_lo", 1.0), ("MADDR_lo", -1.0)], [("SPN_hi", 1.0), ("MADDR_hi", -1.0)], "D0_lo", "D0_hi")
    vals = sorted({(j - k) % 2 ** 32 for j in range(4) for k in range(4)})
    for v in vals:
        c.is_eq([("D0_lo", 1.0)], float(v & 0xFFFF), f"DEQL_{v}", role="eqdet", step=st)
        c.is_eq([("D0_hi", 1.0)], float(v >> 16), f"DEQH_{v}", role="eqdet", step=st)
        c.and2(f"DEQL_{v}", f"DEQH_{v}", f"DEQ_{v}", role="and", step=st)
    c.lin("STW_0", [("STORE", 1.0)], role="store_w", step=st)
    c.lin("STW_W", [("STORE", 1.0), (O("SC"), -1.0)], role="store_w", step=st)
    for k in range(4):
        for j in range(4):
            v = (j - k) % 2 ** 32
            c.relu([("STW_0" if j == 0 else "STW_W", 1.0), (f"DEQ_{v}", 1.0)], -1.0,
                   [(f"HIT_{k}_{j}", 1.0)], role="and", step=st)
        for j in range(4):
            c.gate([(f"HIT_{k}_{j}", 1.0)], 0, [(f"NB_MV_{j}", 1.0)], 0, [(f"NB_STK_{k}", 1.0)],
                   role="dispatch", step=st)
        c.gate([(f"HIT_{k}_{j}", -1.0) for j in range(4)], 1.0, [(rb[k], 1.0)], 0,
               [(f"NB_STK_{k}", 1.0)], role="dispatch", step=st)
