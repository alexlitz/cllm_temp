"""llmvm-mixed-frames: the fp32 half-limb frame machine with fp64 ISLANDS for MUL and DIV/MOD.
*[draft — AI-written, pending review]*  docs/LLMVM_MIXED.md

Every 32-bit value is two lanes (16-bit halves) as in llmvm-fp32-frames (fp32.py), and every cell
of that build is reused unchanged EXCEPT:
  * MUL: the byte schoolbook (10 byte products + byte carry chain) is replaced by the fp64 build's
    section-593 direct half products (fp64.py) on the joined values;
  * DIV/MOD: the 32-round restoring long division is replaced by the fp64 build's softmax1
    log-sink reciprocal + one +-1 corrector (fp64.py), signed variant included;
  their results are split back into halves exactly (floor(x / 2^16) by the magic-round floor).
The network's reference dtype is float64 (the spec dtype, fp64 head constants, fp64 magic
rounding).  The halves cells never hold a value >= 2^24 (each the fp32 build's cell, with its
proven bounds), so they are fp32-exact sublayers; the islands and the attention sublayers are
fp64.  The per-sublayer dtype plan is computed by `dtype_plan()` below and stated in the doc.
"""
from __future__ import annotations

from typing import List

import numpy as np

from . import codec as C
from . import frame as F
from .cells import Cells
from .core import Spec
import math

from .fp64 import BIN, EXT_REQ, IO_KEEP, O, io_flags, signed_divmod_default, word_of_bytes, ln_pwl_slopes, ROUND_C64
from .fp32 import halves_of_bytes, norm, bytes_of_halves, stk_bytes_io32  # noqa: F401  (the fp32 build's cells)

H16 = 65536.0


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
    # ----------------------------------------- fp64 islands: MUL and DIV/MOD (fp64.py cells) --
    A = word_of_bytes(c, [f"GSTK_b{j}" for j in range(4)], "W_STK")
    B = word_of_bytes(c, [f"GAX_b{j}" for j in range(4)], "W_AX")
    M32 = float(2 ** 32)          # = fp64.M32 (|x| = x + s(2^32 - 2x)); was 2^32 - 1: defect in ec3f93d1
    al = [("GSTK_b0", 1.0), ("GSTK_b1", 256.0)]; ah = [("GSTK_b2", 1.0), ("GSTK_b3", 256.0)]
    bl = [("GAX_b0", 1.0), ("GAX_b1", 256.0)]; bh = [("GAX_b2", 1.0), ("GAX_b3", 256.0)]
    c.prod(al, 0, bl, 0, [("P_LL", 1.0)], role="mul_half", step=st)
    c.prod(al, 0, bh, 0, [("P_MID", 1.0)], role="mul_half", step=st)
    c.prod(ah, 0, bl, 0, [("P_MID", 1.0)], role="mul_half", step=st)
    c.lin("M16", [("P_MID", 1.0)], role="mul_m16_id", step=st)
    c.floordiv_pow2([("P_MID", 1.0)], 16, [("M16", -65536.0)], role="mul_m16_q", step=st)
    c.wrap32([("P_LL", 1.0), ("M16", 65536.0)], "MULV", step=st)
    c.relu([(B, -1.0)], 1.0, [("BZERO", 1.0)], role="zero_det", step=st)      # [AX == 0]
    if sdm:
        for x, sb, mag in ((A, "bita_31", "DA"), (B, "bitb_31", "DB")):
            c.lin(mag, [(x, 1.0)], role="div_mag_id", step=st)
            c.gate([(sb, 1.0)], 0, [(x, -2.0)], M32, [(mag, 1.0)], role="div_sign", step=st)
        A, B = "DA", "DB"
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
        c.lin("NQ", [("bita_31", 1.0), ("bitb_31", 1.0)], role="div_xor", step=st)
        c.relu([("bita_31", 1.0), ("bitb_31", 1.0)], -1.0, [("NQ", -2.0)], role="div_xor", step=st)
        for x, n, raw, out in (("QV", "NQ", "SQV", "SQW"), ("RV", "bita_31", "SRV", "SRW")):
            c.lin(raw, [(x, 1.0)], role="div_restore_id", step=st)
            c.gate([(n, 1.0)], 0, [(x, -2.0)], M32, [(raw, 1.0)], role="div_sign", step=st)
            c.wrap32([(raw, 1.0)], out, role="div_wrap", step=st)
        qv, rv = "SQW", "SRW"
    c.gate([("BZERO", -1.0)], 1.0, [(qv, 1.0)], 0, [("DIVV", 1.0)], role="div_zero", step=st)
    c.gate([("BZERO", -1.0)], 1.0, [(rv, 1.0)], 0, [("MODV", 1.0)], role="div_zero", step=st)
    # back to halves: lo = x - 2^16 floor(x / 2^16), hi = floor(x / 2^16)  (0 <= x < 2^32)
    for v, k in (("MULV", "MUL"), ("DIVV", "DIV"), ("MODV", "MOD")):
        c.lin(f"{k}_lo", [(v, 1.0)], role="split_id", step=st)
        c.floordiv_pow2([(v, 1.0)], 16, [(f"{k}_lo", -H16), (f"{k}_hi", 1.0)], role="split_q", step=st)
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




FP64_ROLES = {"mul_half", "mul_m16_id", "mul_m16_q", "wrap32", "zero_det", "div_mag_id", "div_sign",
              "nib_id", "nib_q", "ln_pwl", "recip_sink", "div_qy", "div_floor", "div_qb", "div_over",
              "div_c1p", "div_fix", "div_q1", "div_under", "div_q", "div_r", "div_xor",
              "div_restore_id", "div_wrap", "div_zero", "split_id", "split_q", "word"}

# ------------------------------------------------------------------ dtype plan --
# Per-sublayer dtype plan (docs/LLMVM_MIXED.md §5.1).  The residual stream and every attention
# sublayer are fp64 (fp64 head constants, positions up to the unbounded caps).  An FFN sublayer
# is fp32 iff none of its units is an fp64 island (FP64_ROLES), a log-sink reciprocal cell (kind
# sink), or a frame/position/emission cell (FRAME_ROLES: positions and distances exceed 2^24);
# otherwise fp64.  An fp32 sublayer casts its inputs to fp32, evaluates in fp32 (round cells
# with the fp32 magic constant 1.5*2^23) and adds its output to the fp64 residual.  The step-core
# proof (proofs/check_alu.py --kind mixed) checks every unit of an fp32 sublayer that it slices
# at mant 24 / round range 2^22 (exact integers below 2^24 in ANY summation order) and the rest
# at mant 53.
FRAME_ROLES = {"marker", "distdeta", "distdetb", "distdetc", "role", "gather_byte", "gather_flag",
               "prog_byte", "prog_op", "fetch", "memory", "square", "emit", "emit_select",
               "in_wrap", "in_addr", "instart", "inidx", "embed", "unembed"}


def is_island(u):
    """an fp64-island cell: a FP64_ROLES role, or a helper's derived role (role + _id/_q/a/b),
    or a log-sink cell."""
    r = u.role or ""
    base = {r} | {r[:-len(x)] for x in ("_id", "_q", "a", "b") if r.endswith(x)}
    return u.kind == "sink" or bool(base & FP64_ROLES)


def cell_plan(spec):
    """FFN unit name -> 'fp32' | 'fp64' (per-cell plan: an fp32 block inside a sublayer)."""
    out = {}
    for s_, L in enumerate(spec.sub):
        if s_ % 2:
            for u in L:
                big = is_island(u) or (u.role or u.name) in FRAME_ROLES
                out[u.name] = "fp64" if big else "fp32"
    return out


def dtype_plan(spec):
    """sublayer index -> 'fp32' | 'fp64': attention fp64; an FFN sublayer is fp32 iff all its
    cells are fp32 under cell_plan."""
    cp = cell_plan(spec)
    return {s_: ("fp32" if s_ % 2 and L and all(cp[u.name] == "fp32" for u in L) else "fp64")
            for s_, L in enumerate(spec.sub)}


def unit_precision(spec):
    """unit name -> (mant, round_lim) under cell_plan (for proofs/symbolic.py mant_of); the
    per-sublayer plan's fp32 cells are a subset, so a proof under this map covers both."""
    from fractions import Fraction as Fr
    return {n: ((24, Fr(2) ** 22) if d == "fp32" else (53, Fr(2) ** 51))
            for n, d in cell_plan(spec).items()}


def compile_plan(spec):
    """Compiled network evaluated under the dtype plan: cell_plan's 'fp32' cells in float32 (input
    cast from the fp64 residual, fp32 magic rounding 1.5*2^23, fp32 output summed in float32 and
    added to the residual), every other cell, attention and the residual in float64.  The weights
    (and the fingerprint) are the spec's; only the evaluation precision differs."""
    return spec.compile(plan=cell_plan(spec))
