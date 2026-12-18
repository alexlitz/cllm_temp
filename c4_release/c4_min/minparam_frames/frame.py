"""The 35-byte frame interface shared by the framed fp64 and fp32 machines.

Per row (every token, one forward each):
  embed      token -> X (byte value) / marker-type / opcode lanes; P = position
  marker     latest-marker head -> type of the latest marker and its position
  roles      dist = P - P_marker; ROLE(type, dist) one-hots (exact relu cells)
  gathers    on step rows (input END/SEED): the previous frame's bytes by role
  program    on every row: the instruction entry's index/op/imm (keys at (MIN,7) rows)
  fetch      exact-match head: instruction whose index == PC
  memory     exact-match heads over the MEM rows of earlier frames (latest wins)
  emit       latest-step-row head -> the next frame's bytes; per-role select;
             unembedding = parabola logits 2bx - b^2 over the 256 byte tokens,
             one gain per frame marker.
The number-format-specific datapath (ALU, dispatch) is supplied by the caller
through `Datapath` callbacks.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

from . import codec as C
from .cells import Cells
from .core import Spec

NOPS = 40
EXT_OPS = [40, 41, 64, 65]          # LSEEK FSTAT GETCHAR PUTCHAR (ext_io builds, docs/FRAMES_DOOM.md)
TYPES = ["PC", "AX", "SP", "BP", "STK", "MEM", "END", "MIN"]
REG_ROLES = {r: range(0, 5) for r in C.REGS}
ROLE_SET = [(r, d) for r in C.REGS for d in range(5)] + [("MEM", d) for d in range(9)] + \
           [("END", 0)] + [("MIN", d) for d in range(1, 8)]

# head families: (T, rho).  Margins are checked by proofs/check_frame_heads.py.
HEADS64 = dict(marker=(2.0 ** 15, 1024.0), frame=(2.0 ** 13, 32.0), prog=(2.0 ** 12, 128.0),
               fetch=(2.0 ** 12, 0.0), cam=(2.0 ** 40, 32.0), emit=(2.0 ** 13, 32.0),
               instart=(2.0 ** 32, 128.0))
HEADS32 = dict(marker=(2.0 ** 12, 128.0), frame=(2.0 ** 10, 8.0), prog=(2.0 ** 10, 32.0),
               fetch=(2.0 ** 10, 0.0), cam=(2.0 ** 30, 16.0), emit=(2.0 ** 10, 8.0),
               instart=(2.0 ** 28, 32.0))
BIG_LOGIT = 2.0 ** 20

# Unbounded builds (docs/FRAMES_UNBOUNDED_EVICTION.md): the positional lane is P = r mod
# POS_MOD (a periodic lane instead of the absolute row index), the dist detectors decode
# (P - P_marker) mod POS_MOD, and the memory heads use a clipped ALiBi distance
# min(d, CAM_DCAP) (a T5-style capped relative bias) so a live word is readable at any age.
POS_MOD = 2 ** 22
CAM_DCAP = dict(fp64=2 ** 33, fp32=2 ** 24)


def unbounded(heads: Dict, kind: str) -> Dict:
    return dict(heads, pos_mod=POS_MOD, cam_dcap=CAM_DCAP[kind])


def role(t, d):
    return f"ROLE_{t}_{d}"


def opcodes(ext: bool = False) -> List[int]:
    """opcode one-hots of a build: 0..39, plus LSEEK/FSTAT/GETCHAR/PUTCHAR (ext_io builds)."""
    return list(range(NOPS)) + (EXT_OPS if ext else [])


def op_token(o: int) -> int:
    """local token id of opcode o (o < 40: the 0.5B's; ext ops: codec.L_OPX)."""
    return C.L_OP0 + o if o < NOPS else C.L_OPX[o]


def entry_len(fetch24: bool = False) -> int:
    """tokens per program entry: [MIN, index bytes (2 | 3), OP, imm b0..b3]"""
    return 9 if fetch24 else 8


def build_frame_front(c: Cells, heads: Dict, io: str = None, fetch24: bool = False,
                      ext: bool = False, in_wrap: bool = None) -> Dict:
    """Embedding, roles, step-row gathers, program-entry gathers.  Returns lane names.
    io (None | "neural" | "tool"): the 0.5B I/O protocol (input-section rows, think/tool tokens,
    byte-coherent memory keyed on emitted value-byte rows and input rows).
    fetch24: 9-token program entries [MIN, i0, i1, i2, OP, imm] (24-bit instruction index).
    ext: opcode one-hots for LSEEK, FSTAT, GETCHAR, PUTCHAR (new token ids codec.L_OPX).
    in_wrap (I/O + unbounded builds): input-row index INIDX = (P - PIN - 1) mod POS_MOD (two
    in_wrap relu cells + NEGX term, see io_key_flags).  None = the historical default: on for
    fetch24 (Doom) builds, off otherwise, so every existing fingerprint is unchanged; True
    opts a non-Doom unbounded I/O build in (docs/HORIZONS.md §2.3)."""
    s = c.s
    if in_wrap is None:
        in_wrap = fetch24           # (bounded fetch24 builds: no POS_MOD, so no cells)
    else:
        assert not in_wrap or (io and heads.get("pos_mod")), "in_wrap needs an unbounded I/O build"
    s.in_wrap = bool(in_wrap)
    ops = opcodes(ext)
    s.oplist = ops
    s.fetch24 = fetch24
    E = entry_len(fetch24)
    s.lane("X"); s.lane("P"); s.pos_lane = "P"
    M = heads.get("pos_mod")
    if M:
        s.pos_mod = M
    for t in TYPES + ["BOS"]:
        s.lane("TY_" + t)
    s.lane("MSTF")
    for o in ops:
        s.lane(f"OP_{o}")
    # ---- embedding table -------------------------------------------------
    for b in range(1, 256):
        s.embed[b] = [("X", float(b))]
    for r in C.REGS:
        s.embed[C.L_REG[r]] = [("TY_" + r, 1.0)]
    s.embed[C.L_MST] = [("TY_MEM", 1.0), ("MSTF", 1.0)]
    s.embed[C.L_MNP] = [("TY_MEM", 1.0)]
    s.embed[C.L_END] = [("TY_END", 1.0)]
    s.embed[C.L_SEED] = [("TY_END", 1.0)]
    s.embed[C.L_MIN] = [("TY_MIN", 1.0)]
    s.embed[C.L_BOS] = [("TY_BOS", 1.0)]
    for o in ops:
        s.embed[op_token(o)] = [(f"OP_{o}", 1.0)]
    if io:
        for l in ("INROW", "KB_IB", "KB_IS", "KB_F"):
            s.lane(l)
        for v in range(256):
            s.embed[C.L_IB0 + v] = ([("X", float(v))] if v else []) + [("INROW", 1.0), ("KB_IB", 1.0)]
            s.embed[C.L_IS0 + v] = ([("X", float(v))] if v else []) + [("INROW", 1.0), ("KB_IS", 1.0)]
        s.embed[C.L_IE] = [("X", 1.0), ("INROW", 1.0), ("KB_F", 1.0)]
        s.embed[C.L_IEOF] = [("X", 2.0), ("INROW", 1.0), ("KB_F", 1.0)]
        s.embed[C.L_THEND] = [("TY_MEM", 1.0)]          # sits where the MEM marker sits
        s.embed[C.L_THSTART] = []                       # a plain row (role (MEM, 2))
        s.embed[C.L_TOOL] = [("TY_END", 1.0)]           # replaces END: frame ends here
    # ---- latest marker ---------------------------------------------------
    T, rho = heads["marker"]
    from .core import Head
    h = Head(c._name("marker"), q=[([], T), ([], -T / 2)],
             k=[([("TY_" + t, 1.0) for t in TYPES + ["BOS"]], 0.0), ([], 1.0)],
             v=[[("P", 1.0)]] + [[("TY_" + t, 1.0)] for t in TYPES],
             o=[[("PM", 1.0)]] + [[("LT_" + t, 1.0)] for t in TYPES],
             rho=rho, support="flag", flag_dim=0, role="marker")
    s.add_head(h, ["PM"] + ["LT_" + t for t in TYPES])
    # ---- dist detectors and roles ---------------------------------------
    dist = [("P", 1.0), ("PM", -1.0)]
    for d in range(9):
        c.is_eq(dist, d, f"D_{d}", role="distdet")
        if M:       # periodic lane: P - PM = d or d - M
            c.is_eq(dist, d - M, f"D_{d}", role="distdet")
    for (t, d) in ROLE_SET + ([("MIN", 8)] if fetch24 else []):
        c.and2("LT_" + t, f"D_{d}", role(t, d), role="role")
    s.step_lane = role("END", 0)
    # ---- step-row gathers: previous frame -------------------------------
    T, rho = heads["frame"]
    for r in C.REGS:
        for j in range(4):
            c.recency_head(role(r, j + 1), [[("X", 1.0)]], [[(f"G{r}_b{j}", 1.0)]], T, rho,
                           role="gather_byte", step=True)
    c.recency_head(role("MEM", 0), [[("MSTF", 1.0)]], [[("STORE_PREV", 1.0)]], T, rho,
                   role="gather_flag", step=False)
    for j in range(4):
        c.recency_head(role("MEM", 1 + j), [[("X", 1.0)]], [[(f"GA_b{j}", 1.0)]], T, rho,
                       role="gather_byte", step=False)
        if not io:
            c.recency_head(role("MEM", 5 + j), [[("X", 1.0)]], [[(f"GV_b{j}", 1.0)]], T, rho,
                           role="gather_byte", step=False)
    c.recency_head(role("PC", 0), [[("TY_PC", 1.0)]], [[("VALID", 1.0)]], T, rho,
                   role="gather_flag", step=True)
    # ---- program-entry gathers (all rows; keys used at (MIN,7) rows) ----
    T, rho = heads["prog"]
    nidx = E - 6                    # index bytes per entry
    for j in range(nidx):
        c.recency_head(role("MIN", 1 + j), [[("X", 1.0)]], [[(f"I{j}", 1.0)]], T, rho,
                       role="prog_byte")
    c.recency_head(role("MIN", 1 + nidx), [[(f"OP_{o}", 1.0)] for o in ops],
                   [[(f"IOP_{o}", 1.0)] for o in ops], T, rho, role="prog_op")
    for j in range(4):
        c.recency_head(role("MIN", 2 + nidx + j), [[("X", 1.0)]], [[(f"IM_b{j}", 1.0)]], T, rho,
                       role="prog_byte")
    for j in range(nidx):
        c.prod([(f"I{j}", 1.0)], 0, [(f"I{j}", 1.0)], 0, [(f"I{j}SQ", 1.0)], role="square")
    if io:
        return dict(step=role("END", 0))
    # memory key flag: step row whose previous frame stored
    c.and2(role("END", 0), "STORE_PREV", "CAMFLAG", role="and")
    for j in range(4):
        c.prod([(f"GA_b{j}", 1.0)], 0, [(f"GA_b{j}", 1.0)], 0, [(f"GA_sq{j}", 1.0)], role="square")
    return dict(step=role("END", 0))


def io_key_flags(c: Cells, heads):
    s = c.s
    last = role("MIN", entry_len(getattr(s, "fetch24", False)) - 1)
    """Byte-memory key flags (I/O builds).  A row is a memory key if it is (a) an input-section
    row, or (b) the row whose input is value byte j of a store frame (role (MEM, 5+j)), j = 0
    always, j >= 1 only for word stores (SC writes one byte).  The store flag is the frame's MST
    marker token; the byte-store flag is the frame's opcode, read early from the step row."""
    T, rho = heads["emit"]
    c.recency_head(role("END", 0), [[(f"OPC_{12}", 1.0)]], [[("BYTEF_E", 1.0)]], T, rho,
                   role="emit", step=False)
    c.and2(role("MEM", 5), "STORE_PREV", "KF", role="and")
    for j in range(1, 4):
        c.relu([(role("MEM", 5 + j), 1.0), ("STORE_PREV", 1.0), ("BYTEF_E", -1.0)], -1.0,
               [("KF", 1.0)], role="and3")
    c.lin("JOFF", [(role("MEM", 5 + j), float(j)) for j in range(1, 4)], role="joff")
    # input row index i = P - P(last program row) - 1: a long-reach recency head finds the last
    # program-entry row (role (MIN,7)); the section follows the program directly
    T2, rho2 = heads["instart"]
    c.recency_head(last, [[("P", 1.0)]], [[("PIN", 1.0)]], T2, rho2, role="instart")
    M = heads.get("pos_mod")
    if getattr(s, "in_wrap", False) and M:
        # unbounded: the input section can straddle a multiple of POS_MOD (a long fetch24
        # program, or any run that does not start at a multiple of POS_MOD), so
        # i = (P - PIN - 1) mod POS_MOD: NEGX = [P - PIN - 1 < 0] (two relus on an integer,
        # exact), then i = P - PIN - 1 + POS_MOD*NEGX (all terms integers < 2^23).
        # On by default for fetch24 (Doom) builds; opt-in (in_wrap=True) for the others.
        c.relu([("P", -1.0), ("PIN", 1.0)], 1.0, [("NEGX", 1.0)], role="in_wrap")
        c.relu([("P", -1.0), ("PIN", 1.0)], 0.0, [("NEGX", -1.0)], role="in_wrap")
        c.lin("INIDX", [("P", 1.0), ("PIN", -1.0), ("NEGX", float(M))], b=-1.0, role="in_addr")
    else:
        c.lin("INIDX", [("P", 1.0), ("PIN", -1.0)], b=-1.0, role="in_addr")
    # (unbounded builds without in_wrap: P - PIN needs no wrap only if the prompt -- program and
    # input section -- does not straddle a multiple of POS_MOD, i.e. the run starts at a
    # multiple of POS_MOD; FRAMES_UNBOUNDED_EVICTION.md §2, counterexample HORIZONS.md §2.3)
    c.lin("IA", [("INIDX", 1.0), ("KB_IB", float(C.IN_BASE)),
                 ("KB_IS", float(C.STDIN_BASE)), ("KB_F", float(C.FLAG_BASE))], role="in_addr")
    c.lin("MKFLAG", [("KF", 1.0), ("INROW", 1.0)], role="keyflag")


def mem_read_byte(c: Cells, heads, q_bytes: Sequence[str], out: str, tag: str):
    """Byte read (I/O builds): exact-match latest-write head over the byte keys."""
    sq = []
    for j in range(4):
        l = f"{tag}_sq{j}"
        c.prod([(q_bytes[j], 1.0)], 0, [(q_bytes[j], 1.0)], 0, [(l, 1.0)], role="square", step=True)
        sq.append(l)
    T, rho = heads["cam"]
    c.match_head(q_bytes, sq, [f"MK_b{j}" for j in range(4)], [f"MK_sq{j}" for j in range(4)],
                 "MKFLAG", [[("X", 1.0)]], [[(out, 1.0)]], T, rho, role="memory", step=True,
                 dcap=heads.get("cam_dcap", 0))


def fetch(c: Cells, heads, pc_bytes: Sequence[str], imm_out: Callable):
    """Instruction fetch at step rows: op one-hot OPC_k + immediate (via imm_out lanes).
    fetch24 builds match 3 index bytes (PC byte 3 must be 0), else 2 (PC bytes 2, 3 zero)."""
    s = c.s
    ops = getattr(s, "oplist", list(range(NOPS)))
    E = entry_len(getattr(s, "fetch24", False))
    nidx = E - 6
    for j in range(nidx):
        c.prod([(pc_bytes[j], 1.0)], 0, [(pc_bytes[j], 1.0)], 0, [(f"PCSQ{j}", 1.0)],
               role="square", step=True)
    T, rho = heads["fetch"]
    v = [[(f"IOP_{o}", 1.0)] for o in ops] + [[(f"IM_b{j}", 1.0)] for j in range(4)]
    o = [[(f"OPC_{k}", 1.0)] for k in ops] + [[(f"IMM_b{j}", 1.0)] for j in range(4)]
    c.match_head(pc_bytes[:nidx], [f"PCSQ{j}" for j in range(nidx)], [f"I{j}" for j in range(nidx)],
                 [f"I{j}SQ" for j in range(nidx)], role("MIN", E - 1), v, o, T, rho, role="fetch",
                 step=True, q_zero=pc_bytes[nidx:4])


def mem_read(c: Cells, heads, addr_bytes: Sequence[str], val_v: List, val_o: List, tag: str,
             have_sq: Sequence[str] = None):
    """Exact-match latest-write read over earlier frames' MEM rows."""
    if have_sq is None:
        have_sq = []
        for j in range(4):
            sq = f"{tag}_sq{j}"
            c.prod([(addr_bytes[j], 1.0)], 0, [(addr_bytes[j], 1.0)], 0, [(sq, 1.0)],
                   role="square", step=True)
            have_sq.append(sq)
    T, rho = heads["cam"]
    c.match_head(addr_bytes, have_sq, [f"GA_b{j}" for j in range(4)],
                 [f"GA_sq{j}" for j in range(4)], "CAMFLAG", val_v, val_o, T, rho,
                 role="memory", step=True, dcap=heads.get("cam_dcap", 0))


def build_emit(c: Cells, heads, next_bytes: Dict[str, Sequence[str]], store: str, halt_next: str,
               io_flags: Dict[str, str] = None):
    """Emission: latest step row's next-frame bytes -> per-role select -> unembedding.
    io_flags: {"PRT": lane, "REQ": lane} (I/O builds: output and request frames)."""
    s = c.s
    T, rho = heads["emit"]
    fields = C.REGS + ["MA", "MV"]
    v, o = [], []
    for f in fields:
        for j in range(4):
            v.append([(next_bytes[f][j], 1.0)]); o.append([(f"EB_{f}_{j}", 1.0)])
    v += [[(store, 1.0)], [(halt_next, 1.0)]]
    o += [[("STOREF", 1.0)], [("HALTF", 1.0)]]
    if io_flags:
        v += [[(io_flags["PRT"], 1.0)], [(io_flags["REQ"], 1.0)]]
        o += [[("PRTF_F", 1.0)], [("REQ_F", 1.0)]]
    c.recency_head(role("END", 0), v, o, T, rho, role="emit")
    # HALT status of the frame that just ended (read at its last row)
    Tf, rf = heads["frame"]
    c.recency_head(role("MEM", 8), [[("HALTF", 1.0)]], [[("HALT_IN", 1.0)]], Tf, rf,
                   role="gather_flag")
    # byte select
    sel = []
    for r in C.REGS:
        for d in range(4):
            sel.append((role(r, d), f"EB_{r}_{d}"))
    for d in range(4):
        sel.append((role("MEM", d), f"EB_MA_{d}"))
        sel.append((role("MEM", 4 + d), f"EB_MV_{d}"))
    for rl, eb in sel:
        c.relu([(eb, 1.0), (rl, 256.0)], -256.0, [("XO", 1.0)], role="emit_select")
    c.and2(role("STK", 4), "STOREF", "G_MST", role="and")
    if io_flags:
        c.relu([(role("STK", 4), 1.0), ("STOREF", -1.0), ("PRTF_F", -1.0)], 0.0, [("G_MNP", 1.0)],
               role="andn2")
        c.and2(role("STK", 4), "PRTF_F", "G_THEND", role="and")
        c.and2(role("MEM", 1), "PRTF_F", "G_THSTART", role="and")
        c.and2(role("MEM", 8), "REQ_F", "G_END", role="and", neg_b=True)
        c.and2(role("MEM", 8), "REQ_F", "G_TOOL", role="and")
    else:
        c.and2(role("STK", 4), "STOREF", "G_MNP", role="and", neg_b=True)
    c.and2(role("END", 0), "HALT_IN", "G_HALT", role="and")
    c.and2(role("END", 0), "HALT_IN", "G_PCM", role="and", neg_b=True)
    # unembedding
    for b in range(256):
        s.unembed[b] = ([("XO", 2.0 * b)] if b else [], -float(b * b))
    gains = {C.L_REG["AX"]: role("PC", 4), C.L_REG["SP"]: role("AX", 4),
             C.L_REG["BP"]: role("SP", 4), C.L_REG["STK"]: role("BP", 4),
             C.L_MST: "G_MST", C.L_MNP: "G_MNP", C.L_END: role("MEM", 8),
             C.L_HALT: "G_HALT", C.L_REG["PC"]: "G_PCM"}
    if io_flags:
        gains.update({C.L_END: "G_END", C.L_THEND: "G_THEND", C.L_THSTART: "G_THSTART",
                      C.L_TOOL: "G_TOOL"})
    for tok, lane in gains.items():
        s.unembed[tok] = ([(lane, BIG_LOGIT)], -1.0)
    s.out_ids = sorted(s.unembed.keys())
