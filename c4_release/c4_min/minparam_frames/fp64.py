"""llmvm-fp64-frames: the fp64 whole-value min-param machine behind a 35-byte frame.

Every 32-bit value is ONE float64 lane.  Every unit of the step is a designed
cell evaluated as written (no host arithmetic): section 591 add + wrap, section
593 direct half-products for MUL, section 653 softmax1 log-sink reciprocal +
one +/-1 corrector for DIV/MOD, bit-explosion bitwise, section 597 shifts via a
gated power-of-two chain, section 574 signed compares, one-hot dispatch through
SwiGLU gates, exact-match fetch and memory heads over the token history.
"""
from __future__ import annotations

import math

import numpy as np

from . import codec as C
from . import frame as F
from .cells import Cells
from .core import Spec

M32 = float(2 ** 32)
ROUND_C64 = 1.5 * 2.0 ** 52

OPS = dict(LEA=0, IMM=1, JMP=2, JSR=3, BZ=4, BNZ=5, ENT=6, ADJ=7, LEV=8, LI=9, LC=10, SI=11,
           SC=12, PSH=13, OR=14, XOR=15, AND=16, EQ=17, NE=18, LT=19, GT=20, LE=21, GE=22,
           SHL=23, SHR=24, ADD=25, SUB=26, MUL=27, DIV=28, MOD=29, OPEN=30, READ=31, CLOS=32,
           PRTF=33, HALT=38, NOP=39, LSEEK=40, FSTAT=41, GETCHAR=64, PUTCHAR=65)
IO_KEEP = ["PRTF", "READ", "OPEN", "CLOS"]          # registers as NOP (I/O builds)
EXT_REQ = ["LSEEK", "FSTAT", "GETCHAR"]             # ext_io: tool requests, registers as NOP


def io_flags(mode, ext=False):
    """(output ops, request ops) of the 0.5B I/O protocol.  ext (tool mode only, FRAMES_DOOM.md):
    PUTCHAR is an output frame (byte = mem[SP] & 255, AX <- mem[SP]); LSEEK, FSTAT, GETCHAR are
    requests."""
    if mode == "neural":
        return ["PRTF"], ["READ"]
    return (["PUTCHAR"] if ext else []), ["OPEN", "READ", "CLOS", "PRTF"] + (EXT_REQ if ext else [])
BIN = ["OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR", "ADD", "SUB",
       "MUL", "DIV", "MOD"]


def O(name):
    return f"OPC_{OPS[name]}"


def word_of_bytes(c: Cells, bytes_, out, step=True):
    c.lin(out, [(b, float(256 ** j)) for j, b in enumerate(bytes_)], role="word", step=step)
    return out


def ln_pwl_slopes(f0=-60.0):
    """f(0)=f0, f(d)=ln d (d=1..15) as f0 + sum_k s_k relu(d-k)."""
    f = [f0] + [math.log(d) for d in range(1, 16)]
    s = [f[1] - f[0]]
    for k in range(1, 15):
        s.append((f[k + 1] - f[k]) - (f[k] - f[k - 1]))
    return f0, s


SIGNED_DEFAULT = __import__("os").environ.get("LLMVM_SIGNED_DIVMOD", "0") == "1"


def signed_divmod_default(signed_divmod=None) -> bool:
    return SIGNED_DEFAULT if signed_divmod is None else bool(signed_divmod)


def build(verbose=False, io=None, signed_divmod=None, unbounded=False, cam_dcap=None,
          fetch24=False, ext_io=False, in_wrap=None) -> Spec:
    """io: None (base frame build) | "neural" | "tool" (0.5B I/O protocol, byte memory).
    signed_divmod: DIV/MOD are c4.c's signed truncating division (docs/SIGNED_DIVMOD.md)
    instead of the unsigned floor; default from LLMVM_SIGNED_DIVMOD=1 (else unsigned).
    unbounded: periodic position lane + clipped memory-head distance (FRAMES_UNBOUNDED_EVICTION);
    cam_dcap overrides the memory-head distance cap (test builds only).
    fetch24 / ext_io: opt-in Doom variant (docs/FRAMES_DOOM.md): 24-bit instruction index;
    LSEEK/FSTAT/GETCHAR tool requests and PUTCHAR output frames (ext_io needs io="tool").
    in_wrap: input-row index INIDX mod 2^22 (frame.build_frame_front); None = on iff fetch24,
    True = opt-in for a non-Doom unbounded I/O build (docs/HORIZONS.md §2.3)."""
    assert not ext_io or io == "tool", "ext_io extends the tool-mode protocol"
    sdm = signed_divmod_default(signed_divmod)
    s = Spec(np.float64, C.VOCAB_IO if io else C.VOCAB, ROUND_C64)
    c = Cells(s)
    H = F.HEADS64
    if unbounded:
        H = F.unbounded(H, "fp64")
        if cam_dcap:
            H["cam_dcap"] = int(cam_dcap)
    F.build_frame_front(c, H, io, fetch24=fetch24, ext=ext_io, in_wrap=in_wrap)
    st = True
    # ------------------------------------------------ previous-frame words --
    W = {}
    for r in C.REGS:
        W[r] = word_of_bytes(c, [f"G{r}_b{j}" for j in range(4)], f"W_{r}")
    if not io:
        word_of_bytes(c, [f"GV_b{j}" for j in range(4)], "W_GV", step=False)
    # ------------------------------------------------------------- fetch --
    F.fetch(c, H, [f"GPC_b{j}" for j in range(4)], None)
    word_of_bytes(c, [f"IMM_b{j}" for j in range(4)], "IMM")
    # ------------------------------------------------------- memory reads --
    # LI: mem[AX]; LEV: mem[BP], mem[BP+4]
    if io:
        F.io_key_flags(c, H)
        word_of_bytes(c, [f"GA_b{j}" for j in range(4)], "W_FA", step=False)
        c.gate([("KF", 1.0)], 0, [("W_FA", 1.0), ("JOFF", 1.0)], 0, [("MKW", 1.0)], role="keyword")
        c.gate([("INROW", 1.0)], 0, [("IA", 1.0)], 0, [("MKW", 1.0)], role="keyword")
        c.bytes_of([("MKW", 1.0)], [f"MK_b{j}" for j in range(4)], role="bytes")
        for j in range(4):
            c.prod([(f"MK_b{j}", 1.0)], 0, [(f"MK_b{j}", 1.0)], 0, [(f"MK_sq{j}", 1.0)], role="square")

        def read_word(word, first_bytes, tag, out, base=0):
            rb = []
            for k in range(4):
                if k == 0 and first_bytes:
                    qb = first_bytes
                else:
                    qb = [f"Q{tag}{k}_b{j}" for j in range(4)]
                    c.bytes_of([(word, 1.0)], qb, xb=float(base + k), role="bytes", step=st)
                F.mem_read_byte(c, H, qb, f"RB_{tag}_{k}", f"q{tag}{k}")
                rb.append(f"RB_{tag}_{k}")
            word_of_bytes(c, rb, out)

        read_word("W_AX", [f"GAX_b{j}" for j in range(4)], "AX", "RD_AX")
        read_word("W_BP", [f"GBP_b{j}" for j in range(4)], "BP", "RD_BP")
        c.bytes_of([("W_BP", 1.0)], [f"BP4_b{j}" for j in range(4)], xb=4.0, role="bytes", step=st)
        read_word("W_BP", [f"BP4_b{j}" for j in range(4)], "BP4", "RD_BP4", base=4)
    else:
        F.mem_read(c, H, [f"GAX_b{j}" for j in range(4)], [[("W_GV", 1.0)]], [[("RD_AX", 1.0)]], "qax")
        F.mem_read(c, H, [f"GBP_b{j}" for j in range(4)], [[("W_GV", 1.0)]], [[("RD_BP", 1.0)]], "qbp")
        c.bytes_of([("W_BP", 1.0)], [f"BP4_b{j}" for j in range(4)], xb=4.0, role="bytes", step=st)
        F.mem_read(c, H, [f"BP4_b{j}" for j in range(4)], [[("W_GV", 1.0)]], [[("RD_BP4", 1.0)]], "qbp4")
    A, B = "W_STK", "W_AX"          # binary ops: left = stack top, right = AX
    # ------------------------------------------------------- bit explosion --
    for v, tag in ((A, "a"), (B, "b")):
        c.lin(f"bit{tag}_0", [(v, 1.0)], role="bits_id", step=st)
        for k in range(1, 33):
            outs = [(f"bit{tag}_{k-1}", -2.0)]
            if k < 32:
                outs.append((f"bit{tag}_{k}", 1.0))
            c.floordiv_pow2([(v, 1.0)], k, outs, role="bits_q", step=st)
    # ------------------------------------------------------------ bitwise --
    for i in range(32):
        c.relu([(f"bita_{i}", 1.0), (f"bitb_{i}", 1.0)], -1.0, [("ANDV", float(2 ** i))],
               role="and_bit", step=st)
    # --------------------------------------------------------------- cmp --
    dlin = [(A, 1.0), (B, -1.0), ("bita_31", -M32), ("bitb_31", M32)]   # signed a - b
    c.is_eq(dlin, 0, "CMP_EQ", role="cmp_eq", step=st)
    c.ge([(l, -w) for l, w in dlin], 1, "CMP_LT", role="cmp_lt", step=st)
    c.ge(dlin, 1, "CMP_GT", role="cmp_gt", step=st)
    # ------------------------------------------------------- add/sub/lea --
    c.wrap32([(A, 1.0), (B, 1.0)], "ADDV", step=st)
    c.wrap32([(A, 1.0), (B, -1.0)], "SUBV", step=st)
    c.wrap32([("W_BP", 1.0), ("IMM", 4.0)], "LEAV", step=st)
    # --------------------------------------------------------------- mul --
    al = [("GSTK_b0", 1.0), ("GSTK_b1", 256.0)]; ah = [("GSTK_b2", 1.0), ("GSTK_b3", 256.0)]
    bl = [("GAX_b0", 1.0), ("GAX_b1", 256.0)]; bh = [("GAX_b2", 1.0), ("GAX_b3", 256.0)]
    c.prod(al, 0, bl, 0, [("P_LL", 1.0)], role="mul_half", step=st)
    c.prod(al, 0, bh, 0, [("P_MID", 1.0)], role="mul_half", step=st)
    c.prod(ah, 0, bl, 0, [("P_MID", 1.0)], role="mul_half", step=st)
    c.lin("M16", [("P_MID", 1.0)], role="mul_m16_id", step=st)
    c.floordiv_pow2([("P_MID", 1.0)], 16, [("M16", -65536.0)], role="mul_m16_q", step=st)
    c.wrap32([("P_LL", 1.0), ("M16", 65536.0)], "MULV", step=st)
    # ----------------------------------------------------------- div/mod --
    c.relu([(B, -1.0)], 1.0, [("BZERO", 1.0)], role="zero_det", step=st)      # [AX == 0]
    if sdm:
        # signed: the unsigned divider below runs on the magnitudes |A|, |B| (sign read =
        # bit 31 from the bit explosion; |x| = x + s*(2^32 - 2x), 2^31 -> 2^31)
        for x, sb, mag in ((A, "bita_31", "DA"), (B, "bitb_31", "DB")):
            c.lin(mag, [(x, 1.0)], role="div_mag_id", step=st)
            c.gate([(sb, 1.0)], 0, [(x, -2.0)], M32, [(mag, 1.0)], role="div_sign", step=st)
        A, B = "DA", "DB"
    # nibbles of (AX - 1) mod 2^32
    c.lin("NIB_0", [(B, 1.0)], b=-1.0, role="nib_id", step=st)
    for k in range(1, 9):
        outs = [(f"NIB_{k-1}", -16.0)]
        if k < 8:
            outs.append((f"NIB_{k}", 1.0))
        c.floordiv_pow2([(B, 1.0)], 4 * k, outs, role="nib_q", step=st, xb=-1.0)
    f0, slopes = ln_pwl_slopes()
    for j in range(8):
        for k, sk in enumerate(slopes):
            c.relu([(f"NIB_{j}", 1.0)], -float(k), [(f"LOGK_{j}", sk)], role="ln_pwl", step=st)
    c.sink([([(f"LOGK_{j}", 1.0)], f0 + j * math.log(16.0)) for j in range(8)],
           [("RECIP", 1.0)], role="recip_sink", step=st)
    c.prod([(A, 1.0)], 0, [("RECIP", 1.0)], 0, [("QY", 1.0)], role="div_qy", step=st)
    c.rnd([("QY", 1.0)], -0.5, [("Q0", 1.0)], role="div_floor", step=st)
    c.prod([("Q0", 1.0)], 0, [(B, 1.0)], 0, [("C1", 1.0)], role="div_qb", step=st)
    c.ge([("C1", 1.0), (A, -1.0)], 1, "OVER", role="div_over", step=st)
    c.lin("C1P", [("C1", 1.0)], role="div_c1p", step=st)
    c.gate([("OVER", 1.0)], 0, [(B, 1.0)], 0, [("C1P", -1.0)], role="div_fix", step=st)
    c.lin("Q1", [("Q0", 1.0), ("OVER", -1.0)], role="div_q1", step=st)
    c.ge([(A, 1.0), ("C1P", -1.0), (B, -1.0)], 0, "UNDER", role="div_under", step=st)
    c.lin("QV", [("Q1", 1.0), ("UNDER", 1.0)], role="div_q", step=st)
    c.lin("RV", [(A, 1.0), ("C1P", -1.0)], role="div_r", step=st)
    c.gate([("UNDER", 1.0)], 0, [(B, 1.0)], 0, [("RV", -1.0)], role="div_fix", step=st)
    qv, rv = "QV", "RV"
    if sdm:
        # sign restore: q negated iff exactly one operand is negative, r takes the dividend's
        # sign; x -> x + n*(2^32 - 2x), then the mod-2^32 fold (2^32 -> 0)
        c.lin("NQ", [("bita_31", 1.0), ("bitb_31", 1.0)], role="div_xor", step=st)
        c.relu([("bita_31", 1.0), ("bitb_31", 1.0)], -1.0, [("NQ", -2.0)], role="div_xor", step=st)
        for x, n, raw, out in (("QV", "NQ", "SQV", "SQW"), ("RV", "bita_31", "SRV", "SRW")):
            c.lin(raw, [(x, 1.0)], role="div_restore_id", step=st)
            c.gate([(n, 1.0)], 0, [(x, -2.0)], M32, [(raw, 1.0)], role="div_sign", step=st)
            c.wrap32([(raw, 1.0)], out, role="div_wrap", step=st)
        qv, rv = "SQW", "SRW"
        A, B = "W_STK", "W_AX"
    c.gate([("BZERO", -1.0)], 1.0, [(qv, 1.0)], 0, [("DIVV", 1.0)], role="div_zero", step=st)
    c.gate([("BZERO", -1.0)], 1.0, [(rv, 1.0)], 0, [("MODV", 1.0)], role="div_zero", step=st)
    # ------------------------------------------------------------ shifts --
    c.ge([(B, 1.0)], 32, "BIG32", role="shift_big", step=st)
    c.lin("PW_0", [], b=1.0, role="pw_one", step=st)
    c.lin("PI_0", [], b=1.0, role="pw_one", step=st)
    for i in range(5):
        k = 2 ** i
        c.lin(f"PW_{i+1}", [(f"PW_{i}", 1.0)], role="pw_id", step=st)
        c.gate([(f"bitb_{i}", 1.0)], 0, [(f"PW_{i}", float(2 ** k - 1))], 0,
               [(f"PW_{i+1}", 1.0)], role="pw_step", step=st)
        c.lin(f"PI_{i+1}", [(f"PI_{i}", 1.0)], role="pw_id", step=st)
        c.gate([(f"bitb_{i}", 1.0)], 0, [(f"PI_{i}", float(2.0 ** -k - 1))], 0,
               [(f"PI_{i+1}", 1.0)], role="pw_step", step=st)
    c.prod([("PW_5", 1.0)], 0, [(A, 1.0)], 0, [("SHX", 1.0)], role="shl_scale", step=st)
    c.lin("SHLV0", [("SHX", 1.0)], role="shl_id", step=st)
    c.rnd([("SHX", 2.0 ** -32), ("PW_5", 2.0 ** -33)], -0.5, [("SHLV0", -M32)],
          role="shl_floor", step=st)
    c.gate([("BIG32", -1.0)], 1.0, [("SHLV0", 1.0)], 0, [("SHLV", 1.0)], role="shift_big", step=st)
    c.prod([(A, 1.0)], 0, [("PI_5", 1.0)], 0, [("SHY", 1.0)], role="shr_scale", step=st)
    c.rnd([("SHY", 1.0), ("PI_5", 0.5)], -0.5, [("SHRF", 1.0)], role="shr_floor", step=st)
    c.gate([("bita_31", 1.0)], 0, [("PI_5", -M32)], 0, [("SHRF", 1.0)], role="shr_sign", step=st)
    c.wrap32([("SHRF", 1.0)], "SHRW", step=st)
    c.gate([("BIG32", -1.0)], 1.0, [("SHRW", 1.0)], 0, [("SHRV", 1.0)], role="shift_big", step=st)
    c.and2("BIG32", "bita_31", "SHRNEG", role="and", step=st)
    c.lin("SHRV", [("SHRNEG", M32 - 1)], role="shr_fill", step=st)
    # --------------------------------------------------------- dispatch --
    keep_ax = [O(k) for k in ("JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "PSH", "SI",
                              "NOP", "HALT")]
    if io:
        keep_ax += [O(k) for k in IO_KEEP + ["SC"] + (EXT_REQ if ext_io else [])]
        if ext_io:      # PUTCHAR returns its argument: AX <- mem[SP]
            c.gate([(O("PUTCHAR"), 1.0)], 0, [(A, 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
        # LC: sign-extended byte at AX
        c.ge([("RB_AX_0", 1.0)], 128, "LCNEG", role="lc_sign", step=st)
        c.lin("LCV", [("RB_AX_0", 1.0), ("LCNEG", M32 - 256)], role="lc_val", step=st)
        c.gate([(O("LC"), 1.0)], 0, [("LCV", 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    alu = dict(ADD="ADDV", SUB="SUBV", MUL="MULV", DIV="DIVV", MOD="MODV", SHL="SHLV",
               SHR="SHRV")
    for k, lane in alu.items():
        c.gate([(O(k), 1.0)], 0, [(lane, 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    c.gate([(O("AND"), 1.0)], 0, [("ANDV", 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    c.gate([(O("OR"), 1.0)], 0, [(A, 1.0), (B, 1.0), ("ANDV", -1.0)], 0, [("AXN", 1.0)],
           role="dispatch", step=st)
    c.gate([(O("XOR"), 1.0)], 0, [(A, 1.0), (B, 1.0), ("ANDV", -2.0)], 0, [("AXN", 1.0)],
           role="dispatch", step=st)
    for k, lane, neg in (("EQ", "CMP_EQ", False), ("NE", "CMP_EQ", True),
                         ("LT", "CMP_LT", False), ("GE", "CMP_LT", True),
                         ("GT", "CMP_GT", False), ("LE", "CMP_GT", True)):
        if neg:
            c.gate([(O(k), 1.0)], 0, [(lane, -1.0)], 1.0, [("AXN", 1.0)], role="dispatch", step=st)
        else:
            c.gate([(O(k), 1.0)], 0, [(lane, 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    c.gate([(O("IMM"), 1.0)], 0, [("IMM", 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    c.gate([(O("LEA"), 1.0)], 0, [("LEAV", 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    c.gate([(O("LI"), 1.0)], 0, [("RD_AX", 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    c.gate([(k, 1.0) for k in keep_ax], 0, [(B, 1.0)], 0, [("AXN", 1.0)], role="dispatch", step=st)
    # SP
    c.wrap32([("W_SP", 1.0)], "SPM4", xb=-4.0, step=st)
    c.wrap32([("W_SP", 1.0)], "SPP4", xb=4.0, step=st)
    c.wrap32([("W_SP", 1.0), ("IMM", -4.0)], "SPENT", xb=-4.0, step=st)
    c.wrap32([("W_SP", 1.0), ("IMM", 4.0)], "SPADJ", step=st)
    c.wrap32([("W_BP", 1.0)], "SPLEV", xb=8.0, step=st)
    g_m4 = [(O("PSH"), 1.0), (O("JSR"), 1.0)]
    g_p4 = [(O(k), 1.0) for k in BIN + ["SI"] + (["SC"] if io else [])]
    keep_sp = [(O(k), 1.0) for k in ("LEA", "IMM", "JMP", "BZ", "BNZ", "LI", "NOP", "HALT")
               + (tuple(IO_KEEP) + ("LC",) if io else ())
               + (tuple(EXT_REQ) + ("PUTCHAR",) if ext_io else ())]
    c.gate(g_m4, 0, [("SPM4", 1.0)], 0, [("SPN", 1.0)], role="dispatch", step=st)
    c.gate(g_p4, 0, [("SPP4", 1.0)], 0, [("SPN", 1.0)], role="dispatch", step=st)
    c.gate([(O("ENT"), 1.0)], 0, [("SPENT", 1.0)], 0, [("SPN", 1.0)], role="dispatch", step=st)
    c.gate([(O("ADJ"), 1.0)], 0, [("SPADJ", 1.0)], 0, [("SPN", 1.0)], role="dispatch", step=st)
    c.gate([(O("LEV"), 1.0)], 0, [("SPLEV", 1.0)], 0, [("SPN", 1.0)], role="dispatch", step=st)
    c.gate(keep_sp, 0, [("W_SP", 1.0)], 0, [("SPN", 1.0)], role="dispatch", step=st)
    # BP
    c.gate([(O("ENT"), 1.0)], 0, [("SPM4", 1.0)], 0, [("BPN", 1.0)], role="dispatch", step=st)
    c.gate([(O("LEV"), 1.0)], 0, [("RD_BP", 1.0)], 0, [("BPN", 1.0)], role="dispatch", step=st)
    c.gate([(O("ENT"), -1.0), (O("LEV"), -1.0)], 1.0, [("W_BP", 1.0)], 0, [("BPN", 1.0)],
           role="dispatch", step=st)
    # PC
    c.relu([(B, -1.0)], 1.0, [("AXZ", 1.0)], role="zero_det", step=st)
    c.and2(O("BZ"), "AXZ", "TAKEN", role="and", step=st)
    c.and2(O("BNZ"), "AXZ", "TAKEN", role="and", step=st, neg_b=True)
    c.lin("PC1", [("W_PC", 1.0)], b=1.0, role="pc_inc", step=st)
    gimm = [(O("JMP"), 1.0), (O("JSR"), 1.0), ("TAKEN", 1.0)]
    c.gate(gimm, 0, [("IMM", 1.0)], 0, [("PCN", 1.0)], role="dispatch", step=st)
    c.gate([(O("LEV"), 1.0)], 0, [("RD_BP4", 1.0)], 0, [("PCN", 1.0)], role="dispatch", step=st)
    c.gate([(l, -w) for l, w in gimm] + [(O("LEV"), -1.0)], 1.0, [("PC1", 1.0)], 0,
           [("PCN", 1.0)], role="dispatch", step=st)
    # memory row
    c.lin("STORE", [(O(k), 1.0) for k in ("PSH", "SI", "JSR", "ENT") + (("SC",) if io else ())],
          role="store", step=st)
    c.gate([(O("PSH"), 1.0), (O("JSR"), 1.0), (O("ENT"), 1.0)], 0, [("SPM4", 1.0)], 0,
           [("MADDR", 1.0)], role="dispatch", step=st)
    c.gate([(O("SI"), 1.0)] + ([(O("SC"), 1.0)] if io else []), 0, [(A, 1.0)], 0,
           [("MADDR", 1.0)], role="dispatch", step=st)
    if io:
        outs, reqs = io_flags(io, ext_io)
        c.lin("PRT", [(O(k), 1.0) for k in outs], role="io_flag", step=st)
        c.lin("REQ", [(O(k), 1.0) for k in reqs], role="io_flag", step=st)
        for k in outs:  # output frame: the address field's byte 0 carries the output byte
            c.gate([(O(k), 1.0)], 0, [("GSTK_b0" if k == "PUTCHAR" else "GAX_b0", 1.0)], 0,
                   [("MADDR", 1.0)], role="dispatch", step=st)
        c.gate([(O("SC"), 1.0)], 0, [("GAX_b0", 1.0)], 0, [("MVAL", 1.0)], role="dispatch", step=st)
    c.gate([(O("PSH"), 1.0), (O("SI"), 1.0)], 0, [(B, 1.0)], 0, [("MVAL", 1.0)],
           role="dispatch", step=st)
    c.gate([(O("JSR"), 1.0)], 0, [("PC1", 1.0)], 0, [("MVAL", 1.0)], role="dispatch", step=st)
    c.gate([(O("ENT"), 1.0)], 0, [("W_BP", 1.0)], 0, [("MVAL", 1.0)], role="dispatch", step=st)
    # stack top after the step: own write wins, else memory at SP'
    c.bytes_of([("SPN", 1.0)], [f"NB_SP_{j}" for j in range(4)], step=st)
    if io:
        stk_bytes_io(c, H, "SPN", "MADDR", lambda w, outs, xb: c.bytes_of(
            [(w, 1.0)], outs, xb=xb, role="bytes", step=st), M32)
    else:
        F.mem_read(c, H, [f"NB_SP_{j}" for j in range(4)], [[("W_GV", 1.0)]], [[("RD_SP", 1.0)]],
                   "qsp")
        c.is_eq([("MADDR", 1.0), ("SPN", -1.0)], 0, "ADDR_EQ_SP", role="eqdet", step=st)
        c.and2("STORE", "ADDR_EQ_SP", "HIT", role="and", step=st)
        c.gate([("HIT", 1.0)], 0, [("MVAL", 1.0)], 0, [("STKN", 1.0)], role="dispatch", step=st)
        c.gate([("HIT", -1.0)], 1.0, [("RD_SP", 1.0)], 0, [("STKN", 1.0)], role="dispatch", step=st)
    # halt
    c.and2(O("HALT"), "VALID", "HALT_NEXT", role="and", step=st)
    # bytes of the next frame
    for name, lane in (("PC", "PCN"), ("AX", "AXN"), ("BP", "BPN"), ("STK", "STKN"),
                       ("MA", "MADDR"), ("MV", "MVAL")):
        if io and name in ("STK", "MV"):
            continue                        # computed above (byte-wise)
        c.bytes_of([(lane, 1.0)], [f"NB_{name}_{j}" for j in range(4)], step=st)
    nb = {f: [f"NB_{f}_{j}" for j in range(4)] for f in C.REGS + ["MA", "MV"]}
    F.build_emit(c, H, nb, "STORE", "HALT_NEXT",
                 io_flags=dict(PRT="PRT", REQ="REQ") if io else None)
    return s


def stk_bytes_io(c: Cells, H, spn: str, maddr: str, bytes_fn, modulus: float):
    """STK' byte k (I/O builds, byte memory): if this step stores byte j of its value at
    SP'+k (address + j == SP' + k mod 2^32, j < width) that byte, else memory at SP'+k.
    fp64 words; ``bytes_fn(word, outs, xb)`` extracts bytes of word + xb."""
    st = True
    bytes_fn("MVAL", [f"NB_MV_{j}" for j in range(4)], 0.0)
    rb = []
    for k in range(4):
        qb = [f"NB_SP_{j}" for j in range(4)] if k == 0 else [f"QSP{k}_b{j}" for j in range(4)]
        if k:
            bytes_fn(spn, qb, float(k))
        F.mem_read_byte(c, H, qb, f"RB_SP_{k}", f"qsp{k}")
        rb.append(f"RB_SP_{k}")
    c.wrap32([(spn, 1.0), (maddr, -1.0)], "D0", step=st)
    vals = sorted({(j - k) % 2 ** 32 for j in range(4) for k in range(4)})
    for v in vals:
        c.is_eq([("D0", 1.0)], float(v), f"DEQ_{v}", role="eqdet", step=st)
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
