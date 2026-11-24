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
TYPES = ["PC", "AX", "SP", "BP", "STK", "MEM", "END", "MIN"]
REG_ROLES = {r: range(0, 5) for r in C.REGS}
ROLE_SET = [(r, d) for r in C.REGS for d in range(5)] + [("MEM", d) for d in range(9)] + \
           [("END", 0)] + [("MIN", d) for d in range(1, 8)]

# head families: (T, rho).  Margins are checked by proofs/check_frame_heads.py.
HEADS64 = dict(marker=(2.0 ** 15, 1024.0), frame=(2.0 ** 13, 32.0), prog=(2.0 ** 12, 128.0),
               fetch=(2.0 ** 12, 0.0), cam=(2.0 ** 40, 32.0), emit=(2.0 ** 13, 32.0))
HEADS32 = dict(marker=(2.0 ** 12, 256.0), frame=(2.0 ** 10, 8.0), prog=(2.0 ** 10, 32.0),
               fetch=(2.0 ** 10, 0.0), cam=(2.0 ** 22, 8.0), emit=(2.0 ** 10, 8.0))
BIG_LOGIT = 2.0 ** 20


def role(t, d):
    return f"ROLE_{t}_{d}"


def build_frame_front(c: Cells, heads: Dict) -> Dict:
    """Embedding, roles, step-row gathers, program-entry gathers.  Returns lane names."""
    s = c.s
    s.lane("X"); s.lane("P"); s.pos_lane = "P"
    for t in TYPES + ["BOS"]:
        s.lane("TY_" + t)
    s.lane("MSTF")
    for o in range(NOPS):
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
    for o in range(NOPS):
        s.embed[C.L_OP0 + o] = [(f"OP_{o}", 1.0)]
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
    for (t, d) in ROLE_SET:
        c.and2("LT_" + t, f"D_{d}", role(t, d), role="role")
    s.lanes_alias = {"IS_STEP": role("END", 0)}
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
        c.recency_head(role("MEM", 5 + j), [[("X", 1.0)]], [[(f"GV_b{j}", 1.0)]], T, rho,
                       role="gather_byte", step=False)
    c.recency_head(role("PC", 0), [[("TY_PC", 1.0)]], [[("VALID", 1.0)]], T, rho,
                   role="gather_flag", step=True)
    # ---- program-entry gathers (all rows; keys used at (MIN,7) rows) ----
    T, rho = heads["prog"]
    c.recency_head(role("MIN", 1), [[("X", 1.0)]], [[("I0", 1.0)]], T, rho, role="prog_byte")
    c.recency_head(role("MIN", 2), [[("X", 1.0)]], [[("I1", 1.0)]], T, rho, role="prog_byte")
    c.recency_head(role("MIN", 3), [[(f"OP_{o}", 1.0)] for o in range(NOPS)],
                   [[(f"IOP_{o}", 1.0)] for o in range(NOPS)], T, rho, role="prog_op")
    for j in range(4):
        c.recency_head(role("MIN", 4 + j), [[("X", 1.0)]], [[(f"IM_b{j}", 1.0)]], T, rho,
                       role="prog_byte")
    c.prod([("I0", 1.0)], 0, [("I0", 1.0)], 0, [("I0SQ", 1.0)], role="square")
    c.prod([("I1", 1.0)], 0, [("I1", 1.0)], 0, [("I1SQ", 1.0)], role="square")
    # memory key flag: step row whose previous frame stored
    c.and2(role("END", 0), "STORE_PREV", "CAMFLAG", role="and")
    for j in range(4):
        c.prod([(f"GA_b{j}", 1.0)], 0, [(f"GA_b{j}", 1.0)], 0, [(f"GA_sq{j}", 1.0)], role="square")
    return dict(step=role("END", 0))


def fetch(c: Cells, heads, pc_bytes: Sequence[str], imm_out: Callable):
    """Instruction fetch at step rows: op one-hot OPC_k + immediate (via imm_out lanes)."""
    for j in range(2):
        c.prod([(pc_bytes[j], 1.0)], 0, [(pc_bytes[j], 1.0)], 0, [(f"PCSQ{j}", 1.0)],
               role="square", step=True)
    T, rho = heads["fetch"]
    v = [[(f"IOP_{o}", 1.0)] for o in range(NOPS)] + [[(f"IM_b{j}", 1.0)] for j in range(4)]
    o = [[(f"OPC_{k}", 1.0)] for k in range(NOPS)] + [[(f"IMM_b{j}", 1.0)] for j in range(4)]
    c.match_head(pc_bytes[:2], ["PCSQ0", "PCSQ1"], ["I0", "I1"], ["I0SQ", "I1SQ"],
                 role("MIN", 7), v, o, T, rho, role="fetch", step=True,
                 q_zero=pc_bytes[2:4])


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
                 role="memory", step=True)


def build_emit(c: Cells, heads, next_bytes: Dict[str, Sequence[str]], store: str, halt_next: str):
    """Emission: latest step row's next-frame bytes -> per-role select -> unembedding."""
    s = c.s
    T, rho = heads["emit"]
    fields = C.REGS + ["MA", "MV"]
    v, o = [], []
    for f in fields:
        for j in range(4):
            v.append([(next_bytes[f][j], 1.0)]); o.append([(f"EB_{f}_{j}", 1.0)])
    v += [[(store, 1.0)], [(halt_next, 1.0)]]
    o += [[("STOREF", 1.0)], [("HALTF", 1.0)]]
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
    for tok, lane in gains.items():
        s.unembed[tok] = ([(lane, BIG_LOGIT)], -1.0)
    s.out_ids = sorted(s.unembed.keys())
