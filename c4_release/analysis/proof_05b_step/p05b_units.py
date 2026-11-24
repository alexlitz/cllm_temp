"""Per-opcode UNIT lemmas (conditional exhaustion) on the canonical 0.5B weights.

Each unit fixes a real reference context (p05b_unit_engine.context: NOP + the opcode,
a teacher-forced previous frame with scrambled registers, the reference step's frame),
picks one emitting row p, substitutes the unit's operand lanes at the point where the
model has just gathered them (the output of the gathering attention layer), and runs the
REAL network for row p from there (p05b_unit_engine: all later layers, attention against
the reference keys/values of rows < p plus the row's own recomputed key/value; CSR
order).  Token units require, for EVERY point of the domain, argmax == spec token with
a positive margin AND the final-norm input inside the decode box BOX_0.25(target, own)
(so the head's summation order cannot matter: decode lemma).  Lane units require the
named lanes to equal the spec within 1e-3 at the named layer input.

Statement form:  under H_ROW (the row's non-operand lanes and all other rows equal the
reference context's) and H_NOM (substituted lanes carry the nominal encoding the
gathering head writes: exact +-1.5 bit patterns / 0-1 bits), for EVERY value of the
operand domain the spec holds.  ``--contexts K`` repeats the full exhaustion in K
independent reference contexts (different registers, own tokens, immediates): H_ROW
evidence.  Measured: the gathered patterns are exact (+-1.5 bit-for-bit) in every
reference used (asserted); 0/1 lanes deviate by <= 6e-8.

Units (``--unit``):
  bw:OP:j         OR/XOR/AND, AX byte j (frame offset 6+j).  L3-attn output STKB=pat(a),
                  AXB2=pat(b); 65,536 points; token = OP(a, b).
  alu:OP:j        ADD/SUB, AX byte j.  L3-attn output STKB=pat(a), AXB2=pat(b); for j>0
                  the carry-in lane CIN at the L22 input := c for every c in the realised
                  carry value set of ``carry:OP:j`` (j=0: CIN from the model's own L3
                  constant: ADD 0, SUB 1); 65,536 x |C| points; token = byte of
                  a + b' + c, b' = b (ADD) / 255-b (SUB).
  carry:OP:j      carry derivation on AX byte row j>=1: L6-attn output A2B=bits(a'),
                  B2B=bits(b') (the previous byte's ADDER operands, copied from the row
                  above) and the own-token bit lanes BITB=pat(r'), r'=(a'+b'+c')&255, all
                  2^17 (a',b',c'); lane CIN at the L22 input == [a'+b'+c' >= 256].
  cmpbyte:OP:j    comparison, AX byte0 row (offset 6).  L2-attn output CMP_STK byte j =
                  pat(a), AZB byte j = pat(b); 65,536 points; at the L10 input
                  CMP_LT[j] == [a<b], CMP_GT[j] == [a>b] (j=3 signed).
  cmpcomb:OP      same row; L10 input CMP_LT/CMP_GT := every consistent per-byte outcome
                  (3^4 = 81); token = [relation] (lexicographic, byte 3 signed).
  cmpzero:OP:j    rows AX bytes 1..3 of a comparison: token 0 for every (a, b) of byte j
                  (L3-attn output STKB/AXB2 substituted; 65,536 points).
"""
from __future__ import annotations
import argparse, itertools, json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_unit_engine as U  # noqa: E402
import p05b_model as PM  # noqa: E402
import p05b_decode_lemma as DL  # noqa: E402
from c4_min import isa  # noqa: E402

OPS = {"imm": isa.IMM, "psh": isa.PSH, "lea": isa.LEA, "adj": isa.ADJ, "ent": isa.ENT,
       "jmp": isa.JMP, "jsr": isa.JSR, "bz": isa.BZ, "bnz": isa.BNZ, "nop": isa.NOP,
       "si": isa.SI, "sc": isa.SC, "li": isa.LI, "lc": isa.LC, "halt": isa.HALT,
       "mul": isa.MUL, "shl": isa.SHL, "shr": isa.SHR, "lev": isa.LEV,
       "or": isa.OR, "xor": isa.XOR, "and": isa.AND, "add": isa.ADD, "sub": isa.SUB,
       "eq": isa.EQ, "ne": isa.NE, "lt": isa.LT, "gt": isa.GT, "le": isa.LE, "ge": isa.GE}
M32 = 0xFFFFFFFF
RES = Path(__file__).resolve().parent / "results"
_DEC = {}
PA = torch.stack([U.pat(v) for v in range(256)])
BB = torch.stack([torch.tensor([float((v >> j) & 1) for j in range(8)]) for v in range(256)])


def dec():
    if not _DEC:
        E, _ = DL.load_E()
        _DEC["E"], _DEC["sem"] = E, DL.semantics(E)
    return _DEC["E"], _DEC["sem"]


def mix(i, s):
    x = (i * 0x9E3779B1 + s * 0x85EBCA6B + 0x1234567) & M32
    x ^= x >> 15
    x = (x * 0x2C1B3C6D) & M32
    x ^= x >> 12
    return x


def ref(op, ci, imm=0, ax=None):
    st = dict(ax=mix(ci, 1), sp=(mix(ci, 2) & ~3) | 0x1000, bp=mix(ci, 3), stk=mix(ci, 4))
    if ax is not None:
        st["ax"] = ax
    ids, row_of, cur = U.context(op, imm, st)
    return st, U.Ref(ids), row_of


def ref_imm(op, ci):
    """immediate for register-arithmetic contexts (small frames for ENT/ADJ)"""
    if op in (isa.ENT, isa.ADJ, isa.LEA):
        return (mix(ci, 9) % 64) - (32 if op == isa.LEA else 0)
    return mix(ci, 9)


# Adder-operand sources (builder _wire "A/B operand routing"): (op, role) -> A source
# (band, lane offset per byte r, encoding, substitution layer).  Encoding 'pat':
# +-1.5 pattern -> bits(v).
def a_source(op, role, r):
    PC_DEF = {isa.IMM, isa.PSH, isa.ADD, isa.SUB, isa.LI, isa.LC, isa.SI, isa.SC, isa.ENT,
              isa.ADJ, isa.NOP, isa.HALT, isa.LEA, isa.MUL, isa.SHL, isa.SHR, isa.OR,
              isa.XOR, isa.AND, isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE}
    if role == 0:
        if op in (isa.JMP, isa.JSR):
            return ("IMMB", 8 * r, 3)
        if op in PC_DEF:
            return ("PREVB", 0, 3)
    if role == 1:
        if op == isa.IMM:
            return ("IMMB", 8 * r, 3)
        if op == isa.LEA:
            return ("QBPB", 8 * r, 3)
        if op in (isa.PSH, isa.JMP, isa.JSR, isa.BZ, isa.BNZ, isa.SI, isa.SC, isa.ENT,
                  isa.ADJ, isa.NOP, isa.HALT, isa.EQ):
            return ("PREVB", 0, 3)
    if role == 2 and op in (isa.ADD, isa.SUB, isa.SI, isa.SC, isa.IMM, isa.JMP, isa.NOP,
                            isa.HALT, isa.LEA, isa.PSH, isa.JSR, isa.ADJ, isa.ENT, isa.OR,
                            isa.EQ, isa.MUL):
        return ("PREVB", 0, 3)
    if role == 3:
        if op == isa.ENT:
            return ("CPSPB", 0, 4)
        if op != isa.LEV:
            return ("PREVB", 0, 3)
    if role == 4 and op == isa.PSH:
        return ("CPAXB", 0, 4)
    return None


def lane(B, name, off=0, n=8):
    b = getattr(B, name)
    return slice(b[0] + off, b[0] + off + n)


class Unit:
    """L0/mid: start point; setter(X, idx); at: {L: fn(x, idx)}; then either
    wants (token unit) or check(xstop, idx) -> max error with stop layer."""
    pass


def mk_bw(op, j, ci, B):
    st, R, row_of = ref(op, ci)
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(6 + j), 3, True, 65536
    a, b = torch.arange(65536) >> 8, torch.arange(65536) & 255
    u.wants = {isa.OR: a | b, isa.XOR: a ^ b, isa.AND: a & b}[op].long()
    x = R.taps[("mid", 3)][u.p]
    assert torch.equal(x[lane(B, "STKB")], U.pat((st["stk"] >> 8 * j) & 255))
    assert torch.equal(x[lane(B, "AXB2")], U.pat((st["ax"] >> 8 * j) & 255))

    def setter(X, idx):
        X[:, lane(B, "STKB")] = PA[a[idx]]
        X[:, lane(B, "AXB2")] = PA[b[idx]]
    u.setter, u.at = setter, {}
    return u


def carry_values(op, j):
    f = RES / f"unit_carry_{op}_{j}.json"
    if f.exists():
        return sorted(set(json.loads(f.read_text())["cin_values"]))
    return None


def mk_alu(op, j, ci, B, name):
    st, R, row_of = ref(op, ci)
    u = Unit()
    u.R, u.p, u.L0, u.mid = R, row_of(6 + j), 3, True
    if j == 0:
        cvals, cint = [None], [0 if op == isa.ADD else 1]
    else:
        cvals = carry_values(name, j)
        assert cvals, f"run carry:{name}:{j} first (realised carry value set)"
        cint = [round(c) for c in cvals]
    nc = len(cvals)
    n = 65536 * nc
    u.n = n
    k = torch.arange(n)
    a, b, ci_ = (k // nc) >> 8, (k // nc) & 255, k % nc
    bb = b if op == isa.ADD else 255 - b
    u.wants = ((a + bb + torch.tensor(cint)[ci_]) & 255).long()
    x = R.taps[("mid", 3)][u.p]
    assert torch.equal(x[lane(B, "STKB")], U.pat((st["stk"] >> 8 * j) & 255))
    assert torch.equal(x[lane(B, "AXB2")], U.pat((st["ax"] >> 8 * j) & 255))

    def setter(X, idx):
        X[:, lane(B, "STKB")] = PA[a[idx]]
        X[:, lane(B, "AXB2")] = PA[b[idx]]
    u.setter = setter
    u.at = {}
    if j > 0:
        cv = torch.tensor(cvals, dtype=torch.float32)

        def setc(x, idx):
            x[:, B.CIN[0]] = cv[ci_[idx]]
        u.at = {22: setc}
    u.cvals = cvals
    return u


def mk_carry(op, j, ci, B, E, sem):
    st, R, row_of = ref(op, ci)
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(6 + j), 6, True, 131072
    k = torch.arange(u.n)
    a, b, c = (k // 2) >> 8, (k // 2) & 255, k % 2
    r = (a + b + c) & 255
    u.target = ((a + b + c) >= 256).double()
    bitb = list(sem["bitb"])
    x = R.taps[("mid", 6)][u.p]
    assert float(x[B.BYTEPOS[0]]) > 0.5
    own = R.ids[u.p] - PM.VBASE
    assert own < 256 and torch.equal(x[bitb], U.pat(own))

    def setter(X, idx):
        X[:, lane(B, "A2B")] = BB[a[idx]]
        X[:, lane(B, "B2B")] = BB[b[idx]]
        X[:, bitb] = PA[r[idx]]
    u.setter, u.at, u.stop = setter, {}, 22

    def check(xs, idx):
        return (xs[:, B.CIN[0]].double() - u.target[idx]).abs(), xs[:, B.CIN[0]]
    u.check = check
    return u


def mk_carryk(op, k, ci, B, E, sem):
    st, R, row_of = ref(op, ci, ref_imm(op, ci))
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(k), 6, True, 131072
    kk = torch.arange(u.n)
    a, b, c = (kk // 2) >> 8, (kk // 2) & 255, kk % 2
    r = (a + b + c) & 255
    u.target = ((a + b + c) >= 256).double()
    bitb = list(sem["bitb"])
    x = R.taps[("mid", 6)][u.p]
    assert float(x[B.BYTEPOS[0]]) > 0.5, "not a byte row"
    own = R.ids[u.p] - PM.VBASE
    assert own < 256 and torch.equal(x[bitb], U.pat(own))

    def setter(X, idx):
        X[:, lane(B, "A2B")] = BB[a[idx]]
        X[:, lane(B, "B2B")] = BB[b[idx]]
        X[:, bitb] = PA[r[idx]]
    u.setter, u.at, u.stop = setter, {}, 22

    def check(xs, idx):
        return (xs[:, B.CIN[0]].double() - u.target[idx]).abs(), xs[:, B.CIN[0]]
    u.check = check
    return u


def mk_adder(op, k, ci, B, name):
    """A_BITS/B_BITS (0/1) at the L7 input, CIN at the L22 input (byte rows: realised
    carry set of carryk:OP:k; byte 0: the model's own CIN, which must be 0 or 1)."""
    st, R, row_of = ref(op, ci, ref_imm(op, ci))
    u = Unit()
    u.R, u.p, u.L0, u.mid = R, row_of(k), 7, False
    x7 = R.taps[("pre", 7)][u.p]
    x22 = R.taps[("pre", 22)][u.p]
    first = k in (1, 6, 11, 16, 21, 26, 30)
    if first:
        cvals = [None]
        c0 = float(x22[B.CIN[0]])
        assert abs(c0 - round(c0)) < 1e-3, c0
        cint = [round(c0)]
    else:
        f = RES / f"unit_carryk_{name}_{k}.json"
        assert f.exists(), f"run carryk:{name}:{k} first"
        cvals = sorted(set(json.loads(f.read_text())["cin_values"]))
        cint = [round(c) for c in cvals]
    nc = len(cvals)
    u.n = 65536 * nc
    kk = torch.arange(u.n)
    a, b, ci_ = (kk // nc) >> 8, (kk // nc) & 255, kk % nc
    u.wants = ((a + b + torch.tensor(cint)[ci_]) & 255).long()
    for nm in ("A_BITS", "B_BITS"):
        v = x7[lane(B, nm)]
        assert torch.all((v - v.round()).abs() < 1e-6), (nm, v)

    def setter(X, idx):
        X[:, lane(B, "A_BITS")] = BB[a[idx]]
        X[:, lane(B, "B_BITS")] = BB[b[idx]]
    u.setter, u.at = setter, {}
    if not first:
        cv = torch.tensor(cvals, dtype=torch.float32)

        def setc(x, idx):
            x[:, B.CIN[0]] = cv[ci_[idx]]
        u.at = {22: setc}
    u.cvals = cvals
    return u


def mk_route(op, k, ci, B, taken=None):
    """A-operand routing: the A source band := pat(v) for all 256 v at the output of
    its gathering attention layer; A_BITS at the L7 input == bits(v) (1e-3), B_BITS
    unchanged from the reference."""
    role, r = (k - 1) // 5, (k - 1) % 5 - 0
    r = (k - 1) - 5 * role
    ax = None
    if op in (isa.BZ, isa.BNZ):
        ax = 0 if taken else 0x100
    st, R, row_of = ref(op, ci, ref_imm(op, ci), ax=ax)
    src = a_source(op, role, r)
    if op in (isa.BZ, isa.BNZ) and role == 0:
        is_taken = (op == isa.BZ) == (ax == 0)
        src = ("IMMB", 8 * r, 3) if is_taken else ("PREVB", 0, 3)
    assert src, (op, role)
    band, off, Ls = src
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(k), Ls, True, 256
    v = torch.arange(256)
    x7 = R.taps[("pre", 7)][u.p]
    bref = x7[lane(B, "B_BITS")].double()
    xs0 = R.taps[("mid", Ls)][u.p][lane(B, band, off)]
    assert torch.all((xs0.abs() - 1.5).abs() < 1e-6), ("source not a +-1.5 pattern", band, xs0)

    def setter(X, idx):
        X[:, lane(B, band, off)] = PA[v[idx]]
    u.setter, u.at, u.stop = setter, {}, 7

    def check(xs, idx):
        ea = (xs[:, lane(B, "A_BITS")].double() - BB[v[idx]].double()).abs().max(1).values
        eb = (xs[:, lane(B, "B_BITS")].double() - bref).abs().max(1).values
        return torch.maximum(ea, eb), None
    u.check = check
    u.src = src
    return u


def mk_reg(op, k, ci, B, name, taken=None):
    """register byte emission from its A source: the A-source band := pat(v) at the
    output of its gathering attention layer (exact +-1.5 copies), all 256 v; B operand
    as routed in the reference context (constant / immediate-derived); CIN: byte 0 =
    the model's own value, bytes 1-3 overridden at the L22 input with every value of
    the realised carry set of carryk:OP:k.  Token = (v + b + c) & 255."""
    role = (k - 1) // 5
    r = (k - 1) - 5 * role
    ax = None
    if op in (isa.BZ, isa.BNZ):
        ax = 0 if taken else 0x100
    st, R, row_of = ref(op, ci, ref_imm(op, ci), ax=ax)
    if k >= 26:                       # memory-record rows: MADDR 26..29, MVAL 30..33
        r = (k - 26) if k < 30 else (k - 30)
        tab = {isa.PSH: ("CPSPB", "CPAXB", 4), isa.JSR: ("CPSPB", "PCPB2", 4),
               isa.SI: ("CPSTKB", "CPAXB", 4), isa.SC: ("CPSTKB", "CPAXB", 4)}
        maddr, mval, Lm = tab[op]
        src = (maddr, 0, 4) if k < 30 else (mval, 0, 5 if mval == "PCPB2" else 4)
        role = 5
    else:
        src = a_source(op, role, r)
    if op in (isa.BZ, isa.BNZ) and role == 0:
        is_taken = (op == isa.BZ) == (ax == 0)
        src = ("IMMB", 8 * r, 3) if is_taken else ("PREVB", 0, 3)
    assert src, (op, role)
    band, off, Ls = src
    u = Unit()
    u.R, u.p, u.L0, u.mid = R, row_of(k), Ls, True
    x7 = R.taps[("pre", 7)][u.p]
    x22 = R.taps[("pre", 22)][u.p]
    bvec = x7[lane(B, "B_BITS")]
    assert torch.all((bvec - bvec.round()).abs() < 1e-6)
    bval = int(sum(int(round(float(bvec[i]))) << i for i in range(8)))
    if k in (1, 6, 11, 16, 21, 26, 30):
        cvals = [None]
        c0 = float(x22[B.CIN[0]])
        assert abs(c0 - round(c0)) < 1e-3, c0
        cint = [round(c0)]
    else:
        f = RES / f"unit_carryk_{name}_{k}.json"
        assert f.exists(), f"run carryk:{name}:{k} first"
        cvals = sorted(set(json.loads(f.read_text())["cin_values"]))
        cint = [round(c) for c in cvals]
    nc = len(cvals)
    u.n = 256 * nc
    kk = torch.arange(u.n)
    v, ci_ = kk // nc, kk % nc
    u.wants = ((v + bval + torch.tensor(cint)[ci_]) & 255).long()
    xs0 = R.taps[("mid", Ls)][u.p][lane(B, band, off)]
    assert torch.all((xs0.abs() - 1.5).abs() == 0), ("source not an exact +-1.5 pattern", xs0)

    def setter(X, idx):
        X[:, lane(B, band, off)] = PA[v[idx]]
    u.setter, u.at = setter, {}
    if cvals != [None]:
        cv = torch.tensor(cvals, dtype=torch.float32)

        def setc(x, idx):
            x[:, B.CIN[0]] = cv[ci_[idx]]
        u.at = {22: setc}
    u.cvals, u.src, u.bval = cvals, src, bval
    return u


def mk_marker(op, k, ci, B):
    """marker emission at frame offset k in {5,10,15,20,25,34} (row whose own token is
    the previous register's byte 3): the row's own token (layer-0 input = its embedding
    row) := every byte value 0..255; token = the reference marker (AX/SP/BP/STK marker,
    MST/MNP by op, END)."""
    st, R, row_of = ref(op, ci, ref_imm(op, ci))
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(k), 0, False, 256
    want = R.ids[u.p + 1] - PM.VBASE
    assert want >= 256
    assert R.ids[u.p] - PM.VBASE < 256
    u.wants = torch.full((256,), want, dtype=torch.long)
    m = U.model()
    Ebytes = m.E[:256].clone()

    def setter(X, idx):
        X[:] = Ebytes[idx]
    u.setter, u.at = setter, {}
    u.own_var = True
    return u


def mk_cmpbyte(op, j, ci, B):
    st, R, row_of = ref(op, ci)
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(6), 2, True, 65536
    a, b = torch.arange(65536) >> 8, torch.arange(65536) & 255
    sa = torch.where(a >= 128, a - 256, a) if j == 3 else a
    sb = torch.where(b >= 128, b - 256, b) if j == 3 else b
    lt, gt = (sa < sb).double(), (sa > sb).double()
    x = R.taps[("mid", 2)][u.p]
    assert torch.equal(x[lane(B, "CMP_STK", 8 * j)], U.pat((st["stk"] >> 8 * j) & 255))
    assert torch.equal(x[lane(B, "AZB", 8 * j)], U.pat((st["ax"] >> 8 * j) & 255))

    def setter(X, idx):
        X[:, lane(B, "CMP_STK", 8 * j)] = PA[a[idx]]
        X[:, lane(B, "AZB", 8 * j)] = PA[b[idx]]
    u.setter, u.at, u.stop = setter, {}, 10

    def check(xs, idx):
        e = torch.maximum((xs[:, B.CMP_LT[0] + j].double() - lt[idx]).abs(),
                          (xs[:, B.CMP_GT[0] + j].double() - gt[idx]).abs())
        return e, None
    u.check = check
    return u


def mk_cmpcomb(op, ci, B):
    st, R, row_of = ref(op, ci)
    u = Unit()
    u.R, u.p, u.L0, u.mid = R, row_of(6), 10, False
    outs = list(itertools.product((-1, 0, 1), repeat=4))
    u.n = len(outs)
    want = []
    for o in outs:
        hi = next((o[k] for k in (3, 2, 1, 0) if o[k] != 0), 0)
        want.append(int({isa.EQ: hi == 0, isa.NE: hi != 0, isa.LT: hi < 0, isa.GT: hi > 0,
                         isa.LE: hi <= 0, isa.GE: hi >= 0}[op]))
    u.wants = torch.tensor(want)
    LT = torch.tensor([[float(o[k] < 0) for k in range(4)] for o in outs])
    GT = torch.tensor([[float(o[k] > 0) for k in range(4)] for o in outs])

    def setter(X, idx):
        X[:, lane(B, "CMP_LT", 0, 4)] = LT[idx]
        X[:, lane(B, "CMP_GT", 0, 4)] = GT[idx]
    u.setter, u.at = setter, {}
    return u


def mk_cmpzero(op, j, ci, B):
    st, R, row_of = ref(op, ci)
    u = Unit()
    u.R, u.p, u.L0, u.mid, u.n = R, row_of(6 + j), 3, True, 65536
    a, b = torch.arange(65536) >> 8, torch.arange(65536) & 255
    u.wants = torch.zeros(65536, dtype=torch.long)

    def setter(X, idx):
        X[:, lane(B, "STKB")] = PA[a[idx]]
        X[:, lane(B, "AXB2")] = PA[b[idx]]
    u.setter, u.at = setter, {}
    return u


def run_unit(u, sel=None, batch=2048):
    R, p = u.R, u.p
    assert R.selfcheck(p, u.L0, u.mid)[0] == 0.0
    base = R.taps[("mid" if u.mid else "pre", u.L0)][p]
    pts = torch.arange(u.n) if sel is None else sel
    E, sem = dec()
    cols = torch.as_tensor(sem["cols"])
    own = R.ids[p] - PM.VBASE
    out = dict(points=len(pts), row=p, own=own, bad=[], nbad=0)
    minm, maxe, vals = float("inf"), 0.0, set()
    for s in range(0, len(pts), batch):
        idx = pts[s:s + batch]
        X = base.repeat(len(idx), 1)
        u.setter(X, idx)
        at = {L: (lambda x, f=f, idx=idx: f(x, idx)) for L, f in u.at.items()}
        if hasattr(u, "wants"):
            lg, xf = R.run_from(u.L0, p, X, want_x=True, mid=u.mid, at=at)
            w = u.wants[idx]
            ok, mg = U.margins(lg, w)
            viol = torch.zeros(len(idx), dtype=torch.float64)
            owns = idx if getattr(u, "own_var", False) else None
            for t in torch.unique(w).tolist():
                m_ = w == t
                if owns is None:
                    lo, hi = DL.box(E, sem, t, own, 0.25, 1e-3)
                    xc = xf[m_][:, cols].double()
                    viol[m_] = torch.maximum(torch.as_tensor(lo)[cols] - xc,
                                             xc - torch.as_tensor(hi)[cols]).max(1).values
                else:
                    for ii in torch.nonzero(m_)[:, 0].tolist():
                        lo, hi = DL.box(E, sem, t, int(owns[ii]), 0.25, 1e-3)
                        xc = xf[ii, cols].double()
                        viol[ii] = torch.maximum(torch.as_tensor(lo)[cols] - xc,
                                                 xc - torch.as_tensor(hi)[cols]).max()
            badm = (~ok) | (viol > 0)
            minm = min(minm, float(mg.min()))
            out["max_box_violation"] = max(out.get("max_box_violation", -9.0), float(viol.max()))
            for b_ in torch.nonzero(badm)[:, 0].tolist():
                if len(out["bad"]) < 20:
                    out["bad"].append(dict(point=int(idx[b_]), want=int(w[b_]),
                                           margin=float(mg[b_]), box=float(viol[b_])))
            out["nbad"] += int(badm.sum())
        else:
            xs = R.run_from(u.L0, p, X, mid=u.mid, at=at, stop_at=u.stop)
            e, v = u.check(xs, idx)
            maxe = max(maxe, float(e.max()))
            if v is not None:
                vals |= set(v.tolist())
            bad = e > 1e-3
            out["nbad"] += int(bad.sum())
            for b_ in torch.nonzero(bad)[:, 0].tolist():
                if len(out["bad"]) < 20:
                    out["bad"].append(dict(point=int(idx[b_]), err=float(e[b_])))
    if hasattr(u, "wants"):
        out["min_margin"] = minm
    else:
        out["max_err"] = maxe
        if vals:
            out["values"] = sorted(vals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--contexts", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    B = U.bands()
    E, sem = dec()
    kind, *rest = a.unit.split(":")
    t0 = time.time()
    rep = dict(unit=a.unit, contexts=[])
    for ci in range(a.contexts):
        if kind == "bw":
            u = mk_bw(OPS[rest[0]], int(rest[1]), ci, B)
        elif kind == "alu":
            u = mk_alu(OPS[rest[0]], int(rest[1]), ci, B, rest[0])
            rep["carry_values"] = u.cvals
        elif kind == "carry":
            u = mk_carry(OPS[rest[0]], int(rest[1]), ci, B, E, sem)
        elif kind == "marker":
            u = mk_marker(OPS[rest[0]], int(rest[1]), ci, B)
        elif kind == "carryk":
            u = mk_carryk(OPS[rest[0]], int(rest[1]), ci, B, E, sem)
        elif kind == "adder":
            u = mk_adder(OPS[rest[0]], int(rest[1]), ci, B, rest[0])
            rep["carry_values"] = u.cvals
        elif kind == "reg":
            u = mk_reg(OPS[rest[0]], int(rest[1]), ci, B, rest[0],
                       taken=(rest[2] == "ax0") if len(rest) > 2 else None)
            rep.setdefault("per_context", []).append(dict(source=u.src, b=u.bval,
                                                          carry_values=u.cvals))
        elif kind == "route":
            u = mk_route(OPS[rest[0]], int(rest[1]), ci, B,
                         taken=(rest[2] == "ax0") if len(rest) > 2 else None)
            rep["source"] = u.src
        elif kind == "cmpbyte":
            u = mk_cmpbyte(OPS[rest[0]], int(rest[1]), ci, B)
        elif kind == "cmpcomb":
            u = mk_cmpcomb(OPS[rest[0]], ci, B)
        elif kind == "cmpzero":
            u = mk_cmpzero(OPS[rest[0]], int(rest[1]), ci, B)
        else:
            raise SystemExit("unknown unit " + kind)
        sel = torch.arange(0, u.n, max(1, u.n // 512)) if a.smoke else None
        r = run_unit(u, sel)
        r["context"] = ci
        rep["contexts"].append(r)
        if kind in ("carry", "carryk"):
            rep["cin_values"] = sorted(set(rep.get("cin_values", [])) | set(r.get("values", [])))
        print(json.dumps({k: v for k, v in r.items() if k != "values"}, default=float)[:500],
              flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    RES.mkdir(exist_ok=True)
    name = a.unit.replace(":", "_")
    if not a.smoke:
        (RES / f"unit_{name}.json").write_text(json.dumps(rep, indent=1, default=float))
    ok = all(c["nbad"] == 0 for c in rep["contexts"])
    if a.smoke:
        print("PROOF_RESULT: INCONCLUSIVE smoke slice of unit %s (%s)" % (a.unit, "ok" if ok else "FAIL"))
        sys.exit(1)
    if ok:
        extra = ""
        if "cin_values" in rep:
            extra = "; realised CIN values %s" % ["%.9g" % v for v in rep["cin_values"]]
        print("PROOF_RESULT: PROVEN unit %s: every point of the operand domain (%d) in each of %d "
              "reference contexts, conditional on H_ROW/H_NOM%s" % (
                  a.unit, rep["contexts"][0]["points"], a.contexts, extra))
        sys.exit(0)
    print("PROOF_RESULT: REFUTED unit %s: %s" % (
        a.unit, json.dumps([c["bad"][:3] for c in rep["contexts"]], default=float)[:900]))
    sys.exit(1)


if __name__ == "__main__":
    main()
