"""OPT-IN I/O wrapper over the llmvm-qwen2.5-0.5b v2 builder (docs/IO_05B.md).

``build_io(mode)`` = ``autonomous_qwen05b_divmod_endpark.build()`` (v2, unchanged) followed by
post-build weight additions.  The default build is untouched: nothing here runs unless
``build_io`` is called, and the base builder is imported, not edited.

Stock Qwen2.5-0.5B shape, causal, ``input_ids`` only, literal greedy loop.  The 35-token
step frame is unchanged except for the I/O tokens below.

Token protocol (all ids in the VBASE range the base already uses; ``T_*`` below):

* Input section (prompt, between the program and ``T_SEED``):
  ``T_IB(v)`` input byte, ``T_IE`` boundary ("more input may follow"), ``T_IEOF`` end of
  input.  Row ``i`` (0-based count of input-section tokens) becomes a memory write:
  ``T_IB(v)``  -> byte ``v`` at ``IN_BASE + i`` (data segment);
  ``T_IS(v)``  -> byte ``v`` at ``STDIN_BASE + i`` (stdin, tool results);
  ``T_IE``/``T_IEOF`` -> byte 1/2 at ``FLAG_BASE + i``.
  The program's initialised data segment is the first rows (it lands at its compiled
  address 0x10000 + i); stdin bytes follow.  The model recovers ``i`` itself (counting head
  + threshold bank, below); the host supplies only the tokens.
* Neural stdout (mode ``neural``): op PRTF (33) is the one-byte output primitive.  Its frame is
  ``PC AX SP BP STK  </think> BYTE(AX&255) <think> 0 0 0 0 0 0  END`` -- the MEM section's
  marker/addr0/addr1 tokens become ``T_THINK_END``, the visible byte, ``T_THINK_START``.
  Registers behave as NOP.
* Requests (``T_TOOL_CALL`` in place of the frame's END): mode ``neural``: READ (31) = "need
  more stdin"; mode ``tool``: OPEN/READ/CLOS/PRTF (30-33).  Registers behave as NOP; the host
  answers by appending tokens to the input section (stdin block, or the tool result) and
  re-prefilling the model's own frames verbatim.

Mechanisms (weights; every addition asserts the lanes/heads/units it uses were free):

1. Counting head (L0 q-head 5, kv group 0): key lane 31 = 16*(INB + INMARK + BOS - ONE), so
   every input-section row and BOS has key exactly 0 (power-of-two weights: exact under FMA)
   and every other row scores ~-48; the value is the BOS one-hot.  Output
   x = 1/(1 + #input rows up to here) into channel IN_RECIP.
2. Threshold banks.  A step s_k = [i >= k] is a SiLU pair with gates G(t_k - x) +- W/2 (t_k between
   x(k-1) and x(k)).  L0 (coarse, k = 16, 32, ...): telescoped one-hots N1 = nibble 1 and N2 =
   nibble 2 of i in scratch lanes (ANIB / BNIB, unused before L21).  L1: N1/N2 sharpened in place
   to 0/1.  L2 (fine, k = 16j + r): each step also carries 2^20 (N1[j&15] + N2[j>>4] - 2) in its
   gate, so only the row's own block can fire; they telescope N0 = nibble 0.  Every lane is a sum
   of at most ~16 terms, which keeps the fp32 error bound order-independent and small.
3. Phase stage (L3 FFN): each one-hot drives a G=512 SiLU pair whose ON output is a constant
   (independent of the one-hot's small error), writing the nibble's cos/sin into ADRB; the
   constant high nibbles of IN_BASE / STDIN_BASE / FLAG_BASE come from the kind lanes; G_MEME := 1
   at L0.  The existing L4 MBYTE copy, L10 phase compensation and L22 memcam then treat the row
   exactly like a stored byte.  The scratch lanes are cleared at L3.
4. Output byte route (neural): L7 head (fresh kv group 0) copies the AX byte-0 token (Delta 19)
   at frame row 25 into IO_CH; L7 FFN routes it into the adder's A operand at row 25 for PRTF.
5. Emission: input-section tokens carry no ISBYTE / PHASE lanes, so without a veto T_IB(v) could
   tie with BYTE(v); L23 writes -24 on the INB/INS/INMARK lanes of every row.  Lane D: the three special tokens' embeddings are their base token's row (MNP,
   BYTE(0), END) plus 1 on D, a channel no weight reads.  L23 FFN writes D = -12 on every row
   and +24 more on the rows that must emit a special token, so a special token's logit equals
   its base token's logit -12 everywhere else and +12 where wanted.
6. Op aliasing: the T_OP token of each I/O op also carries the NOP opcode lane, so the frame's
   register/STK/MEM routing is NOP's; the I/O op's own lane gates mechanisms 4-5.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from . import isa
from . import autonomous_qwen05b_divmod_endpark as EP

VBASE = EP.VBASE
T_IB0 = VBASE + 320


def T_IB(v: int) -> int:
    return T_IB0 + (v & 0xFF)


T_IE = VBASE + 576
T_IEOF = VBASE + 577
T_THINK_END = VBASE + 578
T_THINK_START = VBASE + 579
T_TOOL_CALL = VBASE + 580
T_IS0 = VBASE + 600


def T_IS(v: int) -> int:
    return T_IS0 + (v & 0xFF)


INPUT_IDS = list(range(T_IB0, T_IB0 + 256)) + list(range(T_IS0, T_IS0 + 256)) + [T_IE, T_IEOF]
NEW_IDS = INPUT_IDS + [T_THINK_END, T_THINK_START, T_TOOL_CALL]

IN_BASE = 0x10000          # = compiler32 data_base: data segment lands at its compiled address
STDIN_BASE = 0x00C00000    # stdin / tool-result bytes (T_IS)
FLAG_BASE = 0x00E00000     # boundary / EOF flags
N_MAX = 1024               # input-section rows the threshold bank resolves (indices 0..N_MAX-1)
FLAG_IE, FLAG_EOF = 1, 2

# residual channels (all verified unused by the v2 build before use)
CH_IN_RECIP = 895
CH_INB = 879
CH_INMARK = 751
CH_INS = 727
CH_D = 744
CH_IO = tuple(range(86, 94))

COUNT_LAYER, COUNT_HEAD, COUNT_LANE = 0, 5, 31
COUNT_QG, COUNT_KG = 24.0, 16.0          # score = -QG*KG/8 = -48 on out-of-class keys
STEP_W = 256.0                           # paired-step gate separation (units of gate)
STEP_OFF, STEP_ON = 105.0, 18.0          # |gate| beyond which silu is exactly -0 / identity
BLOCK_B = 2.0 ** 20                      # fine-bank block gate (> every far-ON gate 466*N_MAX)
PHASE_G = 512.0
D_BASE, D_BOOST = -12.0, 24.0
IN_VETO = 24.0

MODES = ("neural", "tool")
_NO_L0G0_VETO = False      # test switch only (build_hash.py v5h)
NEURAL_REQUEST_OPS = (isa.READ,)
TOOL_OPS = (isa.OPEN, isa.READ, isa.CLOS, isa.PRTF)


def io_ops(mode):
    return (isa.PRTF, isa.READ) if mode == "neural" else TOOL_OPS


def request_ops(mode):
    return NEURAL_REQUEST_OPS if mode == "neural" else TOOL_OPS


def silu(z: float) -> float:
    return z / (1.0 + math.exp(-z)) if z > -700 else 0.0


def nib(i: int, n: int) -> int:
    return (i >> (4 * n)) & 15


def x_of(i: int) -> float:
    """reference value of the counting head at input row i (BOS + rows 0..i attended)."""
    return 1.0 / (i + 2)


def bank_params(k: int):
    """step s_k = [i >= k] for k in 1..N_MAX-1: threshold between x(k-1) and x(k),
    gain so the nearest sample points are STEP_OFF / STEP_ON beyond the two gates."""
    hi, lo = x_of(k - 1), x_of(k)
    t = 0.5 * (hi + lo)
    half = 0.5 * (hi - lo)
    G = (STEP_W / 2 + STEP_OFF) / half
    return t, G


def _channel_free(model, c):
    if bool((model.model.embed_tokens.weight[:, c] != 0).any()):
        return False
    for lay in model.model.layers:
        a, f = lay.self_attn, lay.mlp
        for w in (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, f.gate_proj.weight, f.up_proj.weight):
            if bool((w[:, c] != 0).any()):
                return False
        for w in (a.o_proj.weight, f.down_proj.weight):
            if bool((w[c] != 0).any()):
                return False
    return True


def _band_rw(model, lo, n):
    """(layers reading, layers writing) the residual band [lo, lo+n)."""
    rd, wr = [], []
    for L, lay in enumerate(model.model.layers):
        a, f = lay.self_attn, lay.mlp
        if any(bool((w[:, lo:lo + n] != 0).any()) for w in (a.q_proj.weight, a.k_proj.weight,
                                                             a.v_proj.weight, f.gate_proj.weight,
                                                             f.up_proj.weight)):
            rd.append(L)
        if any(bool((w[lo:lo + n] != 0).any()) for w in (a.o_proj.weight, f.down_proj.weight)):
            wr.append(L)
    return rd, wr


class _Units:
    def __init__(self, vm):
        self.vm = vm
        self.next = {L: vm.ffn_units.get(L, 0) for L in range(24)}
        self.added = {}

    def alloc(self, L):
        u = self.next[L]
        mlp = self.vm.model.model.layers[L].mlp
        assert u < mlp.gate_proj.weight.shape[0], ("FFN full", L)
        assert not bool((mlp.gate_proj.weight[u] != 0).any()) and not bool((mlp.up_proj.weight[u] != 0).any()) \
            and not bool((mlp.down_proj.weight[:, u] != 0).any()), (L, u)
        self.next[L] = u + 1
        self.added[L] = self.added.get(L, 0) + 1
        return mlp, u

    def raw(self, L, gate: Dict[int, float], up: Dict[int, float], down: Dict[int, float]):
        mlp, u = self.alloc(L)
        for c, v in gate.items():
            mlp.gate_proj.weight[u, c] += v
        for c, v in up.items():
            mlp.up_proj.weight[u, c] += v
        for c, v in down.items():
            mlp.down_proj.weight[c, u] += v
        return u

    def unit(self, L, conds, up, writes, thr=None, A=40.0):
        """the base FFN.unit convention: gate = A*(sum c x - thr), out = silu(gate)*up / silu(A/2)."""
        if thr is None:
            thr = sum(1.0 for _, c in conds if c > 0) - 0.5
        one = self.vm.B.ONE[0]
        gate = {}
        for d, c in conds:
            gate[d] = gate.get(d, 0.0) + A * c
        gate[one] = gate.get(one, 0.0) - A * thr
        fire = silu(A * 0.5)
        return self.raw(L, gate, dict(up), {d: v / fire for d, v in writes})

    def commit(self):
        for L, n in self.next.items():
            self.vm.ffn_units[L] = n


@torch.no_grad()
def build_io(mode: str = "neural", device: Optional[str] = None, verbose: bool = False, version=None):
    assert mode in MODES, mode
    # base weights: EP.DEFAULT_VERSION unless given (version=5: the v5 candidate,
    # docs/REBUILD_05B_V5_UNBOUNDED.md; its prompts carry the anchor header, build_prompt_io(v5=True)).
    vm = (EP.build(version=5, v5_layout='v5f') if version == 5 else
          EP.build(version=EP.DEFAULT_VERSION if version is None else version))
    assert vm.version >= 2
    model, B = vm.model, vm.B
    E = model.model.embed_tokens.weight
    HD = EP.HD
    MID = lambda nm: B.MID[0] + EP.MID_NAMES.index(nm)
    one = B.ONE[0]
    U = _Units(vm)

    # ------------------------------------------------------------------ channels
    CH_IO = globals()['CH_IO']
    if not all(_channel_free(model, c) for c in CH_IO):
        # signed DIV/MOD (docs/SIGNED_DIVMOD.md) takes channels 86/87; v5 builds with it use the
        # first eight channels left free by the base (asserted below).  v2/v3/v4 I/O hashes unchanged.
        taken = {CH_IN_RECIP, CH_INB, CH_INS, CH_INMARK, CH_D}
        CH_IO = tuple([c for c in range(model.config.hidden_size) if c not in taken and _channel_free(model, c)][:8])
    for c in (CH_IN_RECIP, CH_INB, CH_INS, CH_INMARK, CH_D) + CH_IO:
        assert _channel_free(model, c), c
    # scratch for the nibble one-hots (48 lanes): ANIB (32) + BNIB[0:16]
    scratch = list(range(B.ANIB[0], B.ANIB[0] + 32)) + list(range(B.BNIB[0], B.BNIB[0] + 16))
    for lo, n in ((B.ANIB[0], 32), (B.BNIB[0], 32)):
        rd, wr = _band_rw(model, lo, n)
        assert min(rd) >= 22 and wr == [21], (lo, rd, wr)
    assert not bool((E[:, B.ANIB[0]:B.ANIB[0] + 32] != 0).any())
    assert not bool((E[:, B.BNIB[0]:B.BNIB[0] + 32] != 0).any())
    # ADRB / G_MEME: written on input rows at L1 / L0, so no reader may sit at L0..L1 and the
    # first reader must come after (L4 MBYTE, L10 compensation, L22 memcam).
    rd, _ = _band_rw(model, B.ADRB[0], 16)
    assert min(rd) >= 4, rd
    rd, _ = _band_rw(model, B.G_MEME[0], 1)
    assert min(rd) >= 1, rd

    # ------------------------------------------------------------------ tokens
    generic = E[VBASE + 310].clone()
    for t in NEW_IDS:
        assert torch.equal(E[t], generic), t
    for v in range(256):
        row = generic.clone()
        for j in range(8):
            row[B.BITB[0] + j] = 1.5 if (v >> j) & 1 else -1.5
        E[T_IB(v)] = row.clone()
        E[T_IB(v), CH_INB] = 1.0
        E[T_IS(v)] = row
        E[T_IS(v), CH_INS] = 1.0
    for t, val in ((T_IE, FLAG_IE), (T_IEOF, FLAG_EOF)):
        row = generic.clone()
        for j in range(8):
            row[B.BITB[0] + j] = 1.5 if (val >> j) & 1 else -1.5
        row[CH_INMARK] = 1.0
        E[t] = row
    for t, base in ((T_THINK_END, EP.T_MNP), (T_THINK_START, EP.T_BYTE(0)), (T_TOOL_CALL, EP.T_END)):
        row = E[base].clone()
        assert float(row[CH_D]) == 0.0
        row[CH_D] = 1.0
        E[t] = row

    # op aliasing: an I/O op's token also carries the NOP lane
    nop = B.OPB[0] + isa.NOP
    for o in io_ops(mode):
        assert float(E[EP.T_OP(o), nop]) == 0.0
        E[EP.T_OP(o), nop] = 1.0

    # ------------------------------------------------------------------ 1. counting head
    att = model.model.layers[COUNT_LAYER].self_attn
    h, g = COUNT_HEAD, COUNT_HEAD // 7
    assert not bool((att.q_proj.weight[h * HD:(h + 1) * HD] != 0).any())
    assert not bool((att.o_proj.weight[:, h * HD:(h + 1) * HD] != 0).any())
    for lane in (COUNT_LANE, COUNT_LANE + HD // 2):
        assert not bool((att.k_proj.weight[g * HD + lane] != 0).any())
        for hh in range(7 * g, 7 * g + 7):
            assert not bool((att.q_proj.weight[hh * HD + lane] != 0).any()), hh
    bos_lane = 8 + EP.MID_NAMES.index("BOS")
    vrow = att.v_proj.weight[g * HD + bos_lane]
    assert torch.count_nonzero(vrow) == 1 and float(vrow[MID("BOS")]) == 1.0
    att.q_proj.weight[h * HD + COUNT_LANE, one] = COUNT_QG
    kr = g * HD + COUNT_LANE
    att.k_proj.weight[kr, one] = -COUNT_KG
    for c in (CH_INB, CH_INS, CH_INMARK, MID("BOS")):
        att.k_proj.weight[kr, c] = COUNT_KG
    if getattr(vm, 'anchor_tokens', None):        # v5: the anchor tokens carry no ONE; exclude them
        att.k_proj.weight[kr, vm.anchor_tokens['flag_lane']] = -COUNT_KG
        # v5 mid-run input: L0 g0 keeps BOS and every input row cached for the counter at any
        # distance, so they lose their selector-bank key there (the FIXED heads of the group then
        # score them by the bounded class/park lanes only, never by a RoPE alias).
        Kg = att.k_proj.weight[g * HD:(g + 1) * HD]
        if not _NO_L0G0_VETO:                     # _NO_L0G0_VETO: reproduce v5h (04b4999c), the build before v5i
            for j in EP.SEL_PAIRS:
                for d in (j, j + HD // 2):
                    v = float(Kg[d, one])
                    if v != 0.0:
                        for c in (CH_INB, CH_INS, CH_INMARK, MID("BOS")):
                            assert float(Kg[d, c]) == 0.0
                            Kg[d, c] = -v
        vm.io_l0g0_selector_veto = not _NO_L0G0_VETO
    att.o_proj.weight[CH_IN_RECIP, h * HD + bos_lane] = 1.0

    # ------------------------------------------------------------------ 2. threshold banks
    # scratch: N0 (16 lanes) = one-hot of i & 15, N1 (16) = one-hot of (i >> 4) & 15,
    # N2 (16, values 0..3 used) = one-hot of i >> 8.
    lane = {(n, v): scratch[16 * n + v] for n in range(3) for v in range(16)}
    kinds = {CH_INB: 1.0, CH_INS: 1.0, CH_INMARK: 1.0}
    kind_conds = [(c, 1.0) for c in kinds]
    # L0: base (i = 0: every nibble 0) and G_MEME on every input row
    U.unit(0, kind_conds, [(one, 1.0)], [(lane[(n, 0)], 1.0) for n in range(3)], thr=0.5)
    U.unit(0, kind_conds, [(one, 1.0)], [(B.G_MEME[0], 1.0)], thr=0.5)

    def step_pair(L, k, extra_gate, up, writes):
        """s_k = [i >= k] as (silu(a) - silu(b)) / W: a,b = G(t - x) +- W/2 (+ extra_gate)."""
        t, G = bank_params(k)
        ga = {one: G * t + STEP_W / 2, CH_IN_RECIP: -G}
        gb = {one: G * t - STEP_W / 2, CH_IN_RECIP: -G}
        for c, v in extra_gate.items():
            ga[c] = ga.get(c, 0.0) + v
            gb[c] = gb.get(c, 0.0) + v
        ua = U.raw(L, ga, up, {c: w / STEP_W for c, w in writes.items()})
        ub = U.raw(L, gb, up, {c: -w / STEP_W for c, w in writes.items()})
        return (k, L, ua, ub, t, G)

    def tele(n, k):
        a, b = nib(k - 1, n), nib(k, n)
        return {} if a == b else {lane[(n, a)]: -1.0, lane[(n, b)]: 1.0}

    bank = []
    # L0 coarse bank: k = 16, 32, ..., N_MAX - 16 -> telescoped N1, N2
    for k in range(16, N_MAX, 16):
        w = {**tele(1, k), **tele(2, k)}
        bank.append(step_pair(0, k, {}, dict(kinds), w))
    # L1: sharpen N1 / N2 in place (lane <- lane - lane + step(lane)), so the fine bank's block
    # gate below sees 0/1 to ~1e-6 instead of the coarse bank's telescoping error.
    def sharp_pair(L, src, writes, up=None):
        """ON (src ~ 1): writes exactly (both gates on the identity branch); OFF (src ~ 0): ~0."""
        half = PHASE_G / 2
        U.raw(L, {src: PHASE_G, one: -0.25 * PHASE_G}, up or {one: 1.0}, {c: w / half for c, w in writes.items()})
        U.raw(L, {src: PHASE_G, one: -0.75 * PHASE_G}, up or {one: 1.0}, {c: -w / half for c, w in writes.items()})

    for n, vals in ((1, 16), (2, 4)):
        for v in range(vals):
            c = lane[(n, v)]
            sharp_pair(1, c, {c: 1.0})
            U.raw(1, {one: 32.0}, {c: 1.0}, {c: -1.0 / 32})
    # L2 fine bank: inside coarse block j (N1[j & 15] = N2[j >> 4] = 1) the steps k = 16j + r,
    # r = 1..15, telescope N0; every other block is gated off by -BLOCK_B per missing one-hot.
    for j in range(N_MAX // 16):
        blk = {lane[(1, j & 15)]: BLOCK_B, lane[(2, j >> 4)]: BLOCK_B, one: -2 * BLOCK_B}
        for r in range(1, 16):
            bank.append(step_pair(2, 16 * j + r, blk, {one: 1.0}, tele(0, 16 * j + r)))

    # ------------------------------------------------------------------ 3. phase stage (L3)
    adr = B.ADRB[0]
    for n, vals in ((0, 16), (1, 16), (2, 4)):
        for v in range(vals):
            ang = 2 * math.pi * v / 16
            sharp_pair(3, lane[(n, v)], {adr + 2 * n: math.cos(ang), adr + 2 * n + 1: math.sin(ang)})
    for flag, base in ((CH_INB, IN_BASE), (CH_INS, STDIN_BASE), (CH_INMARK, FLAG_BASE)):
        assert base & 0xFFF == 0
        w = {}
        for n in range(3, 8):
            ang = 2 * math.pi * nib(base, n) / 16
            w[adr + 2 * n] = math.cos(ang)
            w[adr + 2 * n + 1] = math.sin(ang)
        sharp_pair(3, flag, w)
    for c in scratch:                                   # clear the one-hots after their last read
        U.raw(3, {one: 32.0}, {c: 1.0}, {c: -1.0 / 32})

    # ------------------------------------------------------------------ 4. output byte route
    io = dict(mode=mode, bank_units=len(bank))
    if mode == "neural":
        L7 = model.model.layers[7].self_attn
        hq, gq = 0, 0
        for hh in range(7):
            assert not bool((L7.q_proj.weight[hh * HD:(hh + 1) * HD] != 0).any())
            assert not bool((L7.o_proj.weight[:, hh * HD:(hh + 1) * HD] != 0).any())
        assert not bool((L7.k_proj.weight[0:HD] != 0).any()) and not bool((L7.v_proj.weight[0:HD] != 0).any())
        Q = L7.q_proj.weight[hq * HD:(hq + 1) * HD]
        K = L7.k_proj.weight[gq * HD:(gq + 1) * HD]
        m25 = B.MSEL[0] + 25
        EP._sel_on_dim(Q, m25, 19.0)                   # AX byte 0 token is 19 behind row 25
        EP._sel_k(K)
        Q[EP.GATE_PAIR, one] += EP.G_GATE
        EP._kflag(K, EP.GATE_PAIR, B.ISBYTE[0], EP.G_GATE)
        Q[21, one] += 100.0                            # every other row parks on BOS / END
        Q[21, m25] -= 100.0
        K[21, MID("BOS")] += 100.0
        K[21, MID("END")] += 100.0
        for j in range(8):
            L7.v_proj.weight[gq * HD + j, B.BITB[0] + j] = 1.0
            L7.o_proj.weight[CH_IO[j], hq * HD + j] = 1.0
        prtf = B.OPB[0] + isa.PRTF
        for j in range(8):                             # A_BITS = bits(c) at row 25 of a PRTF frame
            U.unit(7, [(B.ROLE[0] + EP.ROLE_NAMES.index("MADDR"), 1.0), (prtf, 1.0)]
                   + [(B.BIDX[0] + r, -1.0) for r in range(4)],
                   [(CH_IO[j], 1.0 / 3.0), (one, 0.5)], [(B.A_BITS[0] + j, 1.0)], thr=1.5)
        io["char_head"] = (7, hq)

    # ------------------------------------------------------------------ 5. emission lane D
    U.unit(23, [(one, 1.0)], [(one, 1.0)], [(CH_D, D_BASE)], thr=0.5)
    # input-section tokens are never emitted: their kind lane gets -IN_VETO at the last FFN
    # (after the L0..L3 readers), so their logit is the matching BYTE's logit minus >= IN_VETO.
    for c in (CH_INB, CH_INS, CH_INMARK):
        rd, _ = _band_rw(model, c, 1)
        assert max(rd) <= 3, (c, rd)
    U.unit(23, [(one, 1.0)], [(one, 1.0)], [(CH_INB, -IN_VETO), (CH_INS, -IN_VETO), (CH_INMARK, -IN_VETO)], thr=0.5)
    boosts = []
    if mode == "neural":
        boosts += [(24, isa.PRTF), (26, isa.PRTF)]
    boosts += [(33, o) for o in request_ops(mode)]
    for off, o in boosts:
        U.unit(23, [(B.MSEL[0] + off, 1.0), (B.OPB[0] + o, 1.0)], [(one, 1.0)], [(CH_D, D_BOOST)])
    U.commit()
    io.update(boosts=boosts, added_units=dict(U.added))
    B.IO_CHANNELS = dict(in_recip=CH_IN_RECIP, inb=CH_INB, inmark=CH_INMARK, d=CH_D, io=CH_IO,
                         scratch=scratch)
    vm.io = io
    vm.io_bank = bank
    vm.io_mode = mode
    sr = getattr(vm, 'selector_reweight', None)
    if sr:      # v5 selector re-weighting: the wrapper's own FIXED heads get the same bank weights
        import math as _m
        w = sr['weights']
        for L, lay in enumerate(model.model.layers):
            Wq = lay.self_attn.q_proj.weight
            for h in range(Wq.shape[0] // HD):
                blk = Wq[h * HD:(h + 1) * HD]
                cols = torch.nonzero(blk[[0, 1, 2, 3, 32, 33, 34, 35]].abs().sum(0)).flatten().tolist()
                for c in cols:
                    amp = [_m.hypot(float(blk[j, c]), float(blk[j + 32, c])) for j in range(4)]
                    if amp[2] > 0 and abs(amp[0] / amp[2] - 1) < 1e-6:
                        for j in range(4):
                            blk[j, c] *= w[j]
                            blk[j + 32, c] *= w[j]
    if device:
        model.to(device)
    return vm


# ---------------------------------------------------------------------- prompt
def build_prompt_io(code: List[isa.Instr], input_tokens: List[int], v5: bool = False) -> List[int]:
    """[BOS] program [input section] [SEED] seed-frame.  ``input_tokens`` are T_IB/T_IE/T_IEOF.
    v5=True: the v5 prompt (BOS, 32 anchor tokens, program, ...)."""
    assert all(t in INPUT_IDS for t in input_tokens)
    assert len(input_tokens) <= N_MAX, "input section beyond the bank's N_MAX rows"
    if v5:
        from . import autonomous_qwen05b_v5_fixes as FX5
        base = FX5.build_prompt(EP, code)
    else:
        base = EP.build_prompt(code)
    cut = len(base) - EP.FRAME - 1                    # index of the first T_SEED
    assert base[cut] == EP.T_SEED
    return base[:cut] + list(input_tokens) + base[cut:]


def data_tokens(data: List[int]) -> List[int]:
    return [T_IB(b) for b in data]
