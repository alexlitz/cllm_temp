"""Step-row kernels for evaluator v10 (docs/FRAMES_DOOM_FAITHFUL.md §3.21).  *[draft -- AI-written, pending review]*

v7..v9 evaluate a chunk's step rows (the (END, 0) row of every frame) as a compacted "dense" chunk, one torch-driven
pass per sublayer: ~220 sublayers, each a separate launch (or several) over the residual in global memory, plus the
attention bookkeeping around every lookup -- ~1,000 kernel launches and the Python between them.  v10 replaces that
with FOUR generated kernels per chunk; in each, one thread carries one step row through a range of sublayers with the
residual in registers (lanes as scalar variables, so nvcc allocates registers by liveness):

  K1  sublayers [0, F]   (F = the fetch sublayer): embedding, marker lookup, the register gathers at 4, the fetch
      lookup (content cache) and every needed cell; the ROLE check (role lanes exactly ROLE_END_0, token in the step
      class's set) and the OPCODE-CLASS check (OPC lanes exactly a one-hot) -> class id per step row;
  K2  sublayers (F, Bm)  (Bm = the first memory head): class-specialised FFN; the step rows' entries of the heads they
      are support rows of in that range (the BYTEF head at 8);
  K3  sublayers [Bm, Be) (Be = the emission head): the memory lookups (two-level content cache + the chunk's own
      store entries) and the class-specialised step network; the step rows' emission-head entries;
  K4  sublayers [Be, end): the HALT gather and the last cells; the step row's unembedding (argmax).
The rows of K2..K4 are class-sorted (one opcode class per warp, as v9).  Between the kernels the byte rows' segments
(gen8, unchanged) run and the attention boundaries are merged by v8's code: the step rows' entries enter the merged
chunk entries exactly where v7's dense-row entries did.  Lanes that a later kernel reads are carried through global
memory (one column per step row).

WHICH cells and heads a step row of opcode class C evaluates: the intersection of two proven masks --
  * the (END, 0) row class of proofs/check_roles.py (needed cells AND heads: a head no needed cell reads is not looked
    up at all -- on step rows the BYTEF / emission / program-entry heads), and
  * the opcode class C of proofs/check_steps.py (a step cell after F that is provably +-0 on C or writes no lane live
    on C is not evaluated).
A cell is evaluated iff it is END-needed and (it is not a step cell after F, or C computes it).  Every lane a computed
cell reads with a non-zero weight is END-live (or END-zero) and, after F, C-live (or END-zero) -- ASSERTED while
generating -- so its value is v2's: every writer of such a lane that can be non-zero on the row is computed by both
closures.  An output to a lane that is not live for the row is not added.  Arithmetic: gen5 / gen8 / gen9's
expressions term for term (same literals, same order including zero-weight padding terms, --fmad=false),
k_lookup_rows_add7's lookup and certificate (constant-query heads), k_lookup_lsm's lookup and certificate (content
heads), k_unembed_argmax's scan restricted to the END class's proven unembedding candidates (gen7's quadratic readout).

Runtime premises (a failure sets the chunk's fail flag -> the whole chunk again in v7's safe mode): the role check,
every lookup certificate, the constant-query heads' q lanes finite, the support flag of every step-row entry exactly 1.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .core import Head
from .gen5 import _Map, _lit, _np

GENERIC = 255
NLS = 30                    # int64 per content cache in the LS table: 3 sources x 9 pointers + 3 group counts


def _pack_names(spec, li, which):
    us = [u for u in spec.sub[li] if not isinstance(u, Head)]
    return [u.name for u in us] if which == "all" else [u.name for u in us if not u.step]


def _kinds(g):
    H = int(g["H"])
    kind = np.zeros(H, np.int8)
    for k, key in ((1, "relu"), (2, "lin"), (3, "rnd"), (4, "sw")):
        idx = _np(g[key])
        if idx is not None and idx.size:
            kind[idx] = k
    swrow = np.zeros(H, np.int64)
    sw = _np(g["sw"])
    if sw is not None and sw.size:
        swrow[sw] = np.arange(sw.size)
    return kind, swrow


def unsupported(R):
    """why v10's generator cannot cover this build (None: it can): a mixed-precision plan (two-part sublayers) or a
    sink cell (the log-sink divide, fp64) -- such builds run v9's path unchanged"""
    if getattr(R.net, "plan", None) is not None:
        return "mixed-precision plan (two-part FFN sublayers)"
    for li, L in enumerate(R.L):
        if L is not None and L["kind"] == "ffn":
            for d, C, cast in L["parts"]:
                for which in ("all", "ns"):
                    g = d[which]
                    if g is not None and g.get("sinks4"):
                        return f"sink cell in sublayer {li}"
    return None


class Plan10:
    """the static structure of the v10 step kernels (from a V10Runner: v8's role classes, v9's opcode classes)"""

    def __init__(self, R):
        spec = R.net.spec
        self.R, self.spec = R, spec
        self.plan = getattr(R.net, "plan", None)
        assert self.plan is None, "v10: single-precision-part builds only (fp32 / fp64)"
        self.dt = np.float64 if spec.dtype == np.float64 else np.float32
        self.T = "double" if self.dt == np.float64 else "float"
        self.name = {i: n for n, i in spec.lanes.items()}            # global lane -> name
        self.Ag = np.nonzero(R._isA)[0]                               # A index -> global lane
        self.Bg = np.nonzero(~R._isA)[0]                              # B index -> global lane
        cm, F = R._cls10, R._opc[3]
        self.F = F
        self.classes = [dict(c) for c in cm]
        end = [c for c in R._v8cls if c["role_lane"] == spec.step_lane]
        assert len(end) == 1
        self.end = end[0]
        self.e_needed = set(self.end["needed"])
        self.e_live = set(self.end["live"])
        self.e_zero = set(self.end["zero_lanes"])
        self.step_ready = int(R._step_ready)
        # the OPC lanes: read by the opcode-class check; their only writer is the fetch head (check_steps.fetch_sublayer),
        # which the END class needs -- so they are held (and exact) on every step row
        self.x_live = {l for l in spec.lanes if l.startswith("OPC_")}
        heads = {}
        for li, L in enumerate(R.L):
            if L is not None and L["kind"] == "attn":
                for hd in L["heads"]:
                    heads[hd["h"].name] = (li, hd)
        self.heads = heads
        mem = sorted(li for n, (li, hd) in heads.items() if hd["h"].role == "memory")
        emit = sorted(li for n, (li, hd) in heads.items() if hd["h"].role == "emit")
        self.Bm, self.Be = mem[0], emit[-1]
        self.nsub = len(spec.sub)
        self.K = [(0, F + 1), (F + 1, self.Bm), (self.Bm, self.Be), (self.Be, self.nsub)]
        from .lsm import LSMCache
        self.look = {}                       # heads a step row looks up (END-needed)
        for n in self.e_needed:
            if n in heads:
                self.look[n] = heads[n]
        self.cq = {k: [] for k in range(4)}  # constant-query heads per kernel (lk10 descriptor slots)
        self.lsm = {k: {} for k in range(4)}  # content caches per kernel: id(cache) -> (block, cache)
        for n, (li, hd) in sorted(self.look.items(), key=lambda kv: (kv[1][0], kv[0])):
            k = self.kern_of(li)
            if "odesc5" in hd:
                assert k in (0, 3), f"{n}: a constant-query head the step rows need in kernel {k}"
                self.cq[k].append(n)
            else:
                assert hd["h"].support == "cam" and isinstance(hd["cache"], LSMCache), n
                assert (k == 0 and li == F) or k == 2, f"{n}: a content head in kernel {k}"
                c = hd["cache"]
                if id(c) not in self.lsm[k]:
                    self.lsm[k][id(c)] = (len(self.lsm[k]), c)
        # the step rows' own entries: every head the END class can be a support row of, except the marker (its
        # entries of every row come from v8's pre-pass); the entry is read at the head's sublayer input, so it is
        # written by the kernel holding the sublayer before it
        self.ent = []
        for n in self.end["support"]:
            li, hd = heads[n]
            if li == 0:
                continue
            assert hd["own"] and "odesc5" in hd, n
            self.ent.append((n, li, hd, self.kern_of(li - 1)))
        assert all(k in (1, 2) for _, _, _, k in self.ent), self.ent

    def kern_of(self, li):
        for k, (a, b) in enumerate(self.K):
            if a <= li < b:
                return k
        return len(self.K) - 1

    def gA(self, a):
        return int(self.Ag[int(a)])

    def g_home(self, home, idx):
        return int(self.Bg[int(idx)]) if int(home) else int(self.Ag[int(idx)])


class _Code:
    """the code of one class (c None: the class-independent K1) over registers x<lane>"""

    def __init__(self, P: Plan10, c):
        self.P, self.c = P, c
        self.decl = set()          # lanes declared so far (program order over the kernels)
        self.decl_k = {}           # kernel -> lanes first declared in that kernel's code
        self.written = {}          # kernel -> lanes assigned
        self.reads = {}            # kernel -> lanes referenced
        self.lines = {}            # kernel -> lines
        self.k = 0
        self.T = P.T
        gen = c is None or c["id"] == GENERIC
        self.c_live = None if gen else set(c["live"])
        self.c_comp = None if gen else set(c["computed"])

    def L(self, s):
        self.lines.setdefault(self.k, []).append(s)

    def ref(self, g):
        self.reads.setdefault(self.k, set()).add(g)

    def wrote(self, g):
        self.ref(g)
        self.written.setdefault(self.k, set()).add(g)

    def written_before(self, k):
        return set().union(*[self.written.get(j, set()) for j in range(k)]) if k else set()

    def live(self, lane, li):
        n = self.P.name[lane]
        if n in self.P.x_live or li <= self.P.step_ready:
            return True
        if n not in self.P.e_live:
            return False
        if li > self.P.F and self.c_live is not None and n not in self.c_live:
            return False
        return True

    def computed(self, name, step, li):
        if li <= self.P.step_ready:     # the front: every cell (the role check reads the network's own role lanes)
            return True
        if self.c is not None and self.c["name"] == os.environ.get("NS10_CTL_CLASS", "IMM") and os.environ.get("NS10_CTL_DROPCELL") == name:
            return False               # (negative control) one computed cell removed from one class (IMM)
        if name not in self.P.e_needed:
            return False
        if step and li > self.P.F and self.c_comp is not None and name not in self.c_comp:
            return False
        return True

    def gate(self):
        s = set(self.P.e_live)
        if self.c_live is not None:
            s &= self.c_live
        return s


def generate(P: Plan10, record=False):
    R, spec, T, dt = P.R, P.spec, P.T, P.dt
    lit = lambda v, d=dt: _lit(v, d)
    V = int(R.ETe.shape[1])
    el = [P.gA(x) for x in _np(R.elanes)]
    ekey = {g: k for k, g in enumerate(el)}
    xpos = P.gA(R._xpos) if R._xpos is not None else None
    pmod = int(R.pos_mod or 0)
    U = float(R.Udev)
    out = ["// generated by gen10.py -- do not edit", "#include <torch/extension.h>", "#include <cuda_runtime.h>",
           "#include <ATen/cuda/CUDAContext.h>", "#include <c10/cuda/CUDAGuard.h>", ""]
    consts = []
    toks = P.end["tokens"]
    nw = (V + 31) // 32
    bm = np.zeros(nw, np.uint32)
    for t in toks:
        if t < V:
            bm[t // 32] |= np.uint32(1 << (t % 32))
    consts.append(f"__constant__ uint32_t c_tok10[{nw}] = {{{', '.join(str(int(x)) for x in bm)}}};")
    oid = _np(R.out_ids).astype(np.int64)
    consts.append(f"__constant__ short c_oid10[{len(oid)}] = {{{', '.join(str(int(x)) for x in oid)}}};")
    lane_u, w_u, b_u = (_np(x) for x in R._U5)
    from .gen7 import _quadratic_group
    qg = _quadratic_group(lane_u, w_u, b_u, lane_u.shape[1], dt)
    if qg is not None:
        consts.append(f"__constant__ int c_posq10[{qg[2] - qg[1] + 1}] = {{{', '.join(str(int(j)) for j in qg[4])}}};")
    roles = sorted(l for l in spec.lanes if l.startswith("ROLE_"))
    opcl = sorted((l for l in spec.lanes if l.startswith("OPC_")), key=lambda l: int(l.split("_")[1]))
    fam = {}
    for c in P.classes:
        for o in c["ops"]:
            fam[o] = c["id"]
    camsets = set()

    # ------------------------------------------------------------------ emitters
    def init_expr(g):
        v = f"ETe[(int64_t){ekey[g]} * {V} + t]" if g in ekey else f"(({T})0)"
        return f"{v} + ({T})pm" if (xpos is not None and g == xpos) else v

    def declare(G, g):
        """first touch of lane g on the row: its initial value (embedding / position lane / 0)"""
        if g in G.decl:
            return
        G.decl.add(g)
        G.decl_k.setdefault(G.k, set()).add(g)
        G.L(f"{T} x{g} = {init_expr(g)};")

    def rd(G, g, w, what, li):
        """lane g read with weight w: the register (declared at first touch); a zero-weight padding term on a lane
        never touched reads the literal 0 (which can change only the sign of a zero, gen8)"""
        if float(w) != 0.0:
            n = P.name[g]
            ok = n in P.e_live or n in P.e_zero or n in P.x_live or li <= P.step_ready
            if ok and li > P.F and G.c_live is not None:
                ok = n in G.c_live or n in P.e_zero
            assert ok, f"class {G.c and G.c['name']}: {what} reads lane {n} (weight {w}) that is not live"
            declare(G, g)
            G.ref(g)
            return f"x{g}"
        if g in G.decl:
            G.ref(g)
            return f"x{g}"
        return f"(({T})0)"

    def add_to(G, g, e):
        declare(G, g)
        G.wrote(g)
        G.L(f"{{ const {T} o_ = {e}; x{g} = x{g} + o_; }}")

    def sumx(G, m, j, lg, li, what):
        """splin row j: ((w0*x0 + w1*x1) + ...) + b over global lanes lg(lane index)"""
        e = f"({lit(m.w[j, 0])} * {rd(G, lg(int(m.lane[j, 0])), m.w[j, 0], what, li)})"
        for p in range(1, m.P):
            e = f"({e} + ({lit(m.w[j, p])} * {rd(G, lg(int(m.lane[j, p])), m.w[j, p], what, li)}))"
        if m.b is not None:
            e = f"({e} + {lit(m.b[j])})"
        return e

    def ffn(G, li):
        L = R.L[li]
        parts = []
        for t, (d, C, cast) in enumerate(L["parts"]):
            assert cast is None
            which = "ns" if (li <= P.step_ready or d["all"] is None) else "all"
            g = d[which]
            if g is None:
                continue
            names = _pack_names(spec, li, which)
            assert len(names) == int(g["H"]), (li, t)
            assert not g["sinks4"], f"sublayer {li}: a sink cell (not generated by v10)"
            if which == "ns":
                lg = P.gA
            else:
                ih, ii = _np(g["g4"]["home"]), _np(g["g4"]["idx"])
                lg = lambda l, ih=ih, ii=ii: P.g_home(ih[l], ii[l])
            oh, oi = _np(g["out4"]["home"]), _np(g["out4"]["idx"])
            stepn = {u.name for u in spec.sub[li] if not isinstance(u, Head) and u.step}
            Win = _Map(g["Win4"])
            Wg = _Map(g["Wg4"]) if g["Wg4"] is not None else None
            kind, swrow = _kinds(g)
            comp = set()
            Cl = lit(C)
            for u in range(int(g["H"])):
                k = int(kind[u])
                if k == 0 or not G.computed(names[u], names[u] in stepn, li):
                    continue
                comp.add(u)
                h, p = f"h{li}_{t}_{u}", f"p{li}_{t}_{u}"
                G.L(f"const {T} {p} = {sumx(G, Win, u, lg, li, f'sublayer {li} unit {names[u]}')};")
                if k == 1:
                    G.L(f"const {T} {h} = ({p} < ({T})0) ? ({T})0 : {p};")
                elif k == 2:
                    G.L(f"const {T} {h} = {p};")
                elif k == 3:
                    G.L(f"const {T} a{li}_{t}_{u} = {p} + {Cl}; const {T} {h} = a{li}_{t}_{u} - {Cl};")
                else:
                    ge = sumx(G, Wg, int(swrow[u]), lg, li, f"sublayer {li} unit {names[u]} gate")
                    G.L(f"const {T} g{li}_{t}_{u} = {ge}; const {T} t{li}_{t}_{u} = ({T})1 + exp(-g{li}_{t}_{u}); "
                        f"const {T} s{li}_{t}_{u} = g{li}_{t}_{u} / t{li}_{t}_{u}; const {T} {h} = s{li}_{t}_{u} * {p};")
            parts.append((g, comp, oh, oi, t))
        for (g, comp, oh, oi, t) in parts:
            Wo = _Map(g["Wo"])
            for kk in range(int(Wo.lane.shape[0])):
                lane = P.g_home(oh[kk], oi[kk])
                if not G.live(lane, li):
                    continue
                terms = [(int(Wo.lane[kk, p]), float(Wo.w[kk, p])) for p in range(Wo.P)]
                if not any(w != 0.0 and u in comp for u, w in terms):
                    continue                    # every non-zero term reads a skipped (+-0) unit: the sum is +-0
                on = lambda u: f"h{li}_{t}_{u}" if u in comp else f"(({T})0)"
                e = f"({lit(Wo.w[kk, 0])} * {on(int(Wo.lane[kk, 0]))})"
                for p in range(1, Wo.P):
                    e = f"({e} + ({lit(Wo.w[kk, p])} * {on(int(Wo.lane[kk, p]))}))"
                add_to(G, lane, e)

    def head_out_lanes(hd):
        o4 = hd["out4"]
        oh, oi = _np(o4["home"]), _np(o4["idx"])
        return [P.g_home(oh[k], oi[k]) for k in range(len(oi))]

    def head_add(G, hd, oexpr, li, cond):
        """the head's output map O (k_lookup_rows_add7's / splin's arithmetic) and the residual adds under cond"""
        O = _Map(hd["O"])
        lanes = head_out_lanes(hd)
        ks = [k for k in range(int(O.lane.shape[0])) if G.live(lanes[k], li)]
        for k in ks:
            declare(G, lanes[k])
        if not ks:
            return
        G.L(f"if ({cond}) {{")
        for k in ks:
            e = f"({lit(O.w[k, 0])} * {oexpr(int(O.lane[k, 0]))})"
            for p in range(1, O.P):
                e = f"({e} + ({lit(O.w[k, p])} * {oexpr(int(O.lane[k, p]))}))"
            G.wrote(lanes[k])
            G.L(f"  x{lanes[k]} = x{lanes[k]} + {e};")
        G.L("}")

    def cq_head(G, n, li, slot):
        """constant-query head (lk10 ran for the warp at the kernel's start: s<slot>, e<slot>, w<slot>)"""
        hd = P.heads[n][1]
        qenc = int(hd["odesc5"][0][5])
        ql = P.g_home(qenc >> 40, qenc & ((1 << 40) - 1))
        if P.name[ql] in P.e_live or P.name[ql] in P.e_zero:
            qr = rd(G, ql, 1.0, f"{n} q lane", min(li, P.F))
        else:
            declare(G, ql)             # (not live: no writer can be non-zero on the row before li -- initial value)
            G.ref(ql)
            qr = f"x{ql}"
        G.L(f"if (!isfinite((double){qr})) atomicOr(fail, 1);")
        dv = int(hd["V4"].out)
        G.L(f"const {T}* ve{slot}_ = s{slot} > 0 ? (const {T}*)LD[{slot} * 6 + 3] + e{slot} * {dv} : nullptr;")
        head_add(G, hd, lambda j: f"(w{slot} * ve{slot}_[{j}])", li, f"s{slot} > 0")

    def lsm_head(G, n, li, blk):
        """content head: q (splin rows over the step gather), qa = q[cam_q] * qscale, k_lookup_lsm, O, masked add"""
        hd = P.heads[n][1]
        if not any(G.live(g, li) for g in head_out_lanes(hd)):
            # no output lane of the head is live on the row: nothing reads its value, so it is not looked up (the
            # class analysis bounds the row's live lanes; v2's lookup result would be added to dead lanes only)
            G.skipped = getattr(G, "skipped", 0) + 1
            return
        if os.environ.get("NS10_CTL_DROPHEAD") == n and G.c is not None and G.c["name"] == "LI":
            return                     # (negative control) a needed head wrongly pruned on the CTRL class
        Q = _Map(hd["Q4"])
        ih, ii = _np(hd["Qg"]["home"]), _np(hd["Qg"]["idx"])
        lg = lambda l: P.g_home(ih[l], ii[l])
        dk, dv = int(hd["K4"].out), int(hd["V4"].out)
        tg = n.replace("#", "_")
        G.L(f"{T} q{tg}[{dk}];")
        for j in range(dk):
            G.L(f"q{tg}[{j}] = {sumx(G, Q, j, lg, li, n + ' q')};")
        cq = [int(x) for x in hd["cam_q"]]
        G.L(f"{T} qa{tg}[{len(cq)}];")
        for j, d in enumerate(cq):
            G.L(f"qa{tg}[{j}] = q{tg}[{d}] * {lit(hd['qscale'])};")
        camd = tuple(int(x) for x in hd["cache"].cam_dims)
        camsets.add(camd)
        G.L(f"{T} o{tg}[{dv}]; const int s{tg} = lsm10<{T}, {dk}, {dv}, {len(cq)}>(LS + {blk * NLS}, q{tg}, qa{tg}, "
            f"c_camd_{'_'.join(map(str, camd))}, ri, {lit(hd['rho'])}, (int64_t){int(hd['cache'].dcap or 0)}, {lit(U)}, "
            f"o{tg}, fail, coll);")
        head_add(G, hd, lambda j: f"o{tg}[{j}]", li, f"s{tg} > 0")

    def entries(G, n, hd, li):
        """the step row's (K, V) of head n (its sublayer li's input) -> EK<i>[j * dk + r], EV<i>; flag exactly 1"""
        i = [x[0] for x in P.ent].index(n)
        for mname, arr in (("K4", "EK"), ("V4", "EV")):
            m = _Map(hd[mname])
            w = int(m.lane.shape[0])
            for r in range(w):
                e = sumx(G, m, r, P.gA, li, f"{n} {mname}")
                chk = f" if (v_ != ({T})1) atomicOr(fail, 1);" if (mname == "K4" and r == hd["h"].flag_dim) else ""
                G.L(f"{{ const {T} v_ = {e}; {arr}{i}[j * {w} + {r}] = v_;{chk} }}")

    def unembed(G):
        cand_t = set(P.end["unembed_candidates"])
        cj = [j for j in range(len(oid)) if int(oid[j]) in cand_t]
        assert cj
        Pp = lane_u.shape[1]
        li = P.nsub

        def ex(j):
            e = f"({lit(w_u[j, 0])} * {rd(G, P.gA(int(lane_u[j, 0])), w_u[j, 0], 'unembed', li)})"
            for p in range(1, Pp):
                e = f"({e} + ({lit(w_u[j, p])} * {rd(G, P.gA(int(lane_u[j, p])), w_u[j, p], 'unembed', li)}))"
            if b_u is not None:
                e = f"({e} + {lit(b_u[j])})"
            return e
        G.L("int bi;")
        if qg is not None and set(qg[4].tolist()) <= set(cj) and len(cj) > 1:
            ql, kmin, kmax, X0, posq = qg
            qs = set(int(x) for x in posq.tolist())
            rest = [j for j in cj if j not in qs]
            xq = rd(G, P.gA(int(ql)), 1.0, "unembed", li)
            R_ = "rint" if T == "double" else "rintf"
            A_ = "fabs" if T == "double" else "fabsf"
            G.L(f"if ({xq} == {R_}({xq}) && {A_}({xq}) <= ({T}){X0}) {{")
            G.L(f"  int ks = (int){xq}; ks = ks < {kmin} ? {kmin} : (ks > {kmax} ? {kmax} : ks);")
            G.L(f"  const {T} vq = (({T})(2 * ks) * {xq}) + ({T})(-(ks * ks));")
            G.L(f"  const int jq = c_posq10[ks - {kmin}];")
            if rest:
                G.L(f"  {T} best = {ex(rest[0])}; int bj = {rest[0]}; bool bnan = best != best;")
                for j in rest[1:]:
                    G.L(f"  if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bj = {j}; bnan = true; }} "
                        f"else if (v > best) {{ best = v; bj = {j}; }} }}")
                G.L("  if (!bnan && (vq > best || (vq == best && jq < bj))) bj = jq;")
            else:
                G.L("  int bj = jq;")
            G.L("  bi = c_oid10[bj];")
            G.L("} else {")
        else:
            G.L("{")
        G.L(f"  {T} best = {ex(cj[0])}; bi = {int(oid[cj[0]])}; bool bnan = best != best;")
        for j in cj[1:]:
            G.L(f"  if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bi = {int(oid[j])}; bnan = true; }} "
                f"else if (v > best) {{ best = v; bi = {int(oid[j])}; }} }}")
        G.L("}")
        G.L("pred[c] = (int16_t)bi;")

    def role_check(G):
        G.L("{ bool ok_ = true;")
        for l in roles:
            v = "1" if l == spec.step_lane else "0"
            G.L(f"  ok_ = ok_ && ({rd(G, spec.lanes[l], 1.0, 'role check', 0)} == ({T}){v});")
        G.L(f"  ok_ = ok_ && t >= 0 && t < {V} && ((c_tok10[t >> 5] >> (t & 31)) & 1u);")
        G.L("  if (!ok_) atomicOr(fail, 1); }")

    def opc_class(G):
        G.L("{ bool ok_ = true; int k_ = -1;")
        for l in opcl:
            G.L(f"  {{ const {T} v = {rd(G, spec.lanes[l], 1.0, 'opcode class', P.F)}; if (v == ({T})1) {{ if (k_ >= 0) "
                f"ok_ = false; k_ = {fam.get(l, GENERIC)}; }} else if (v != ({T})0) ok_ = false; }}")
        G.L(f"  cls[j] = (ok_ && k_ >= 0) ? (uint8_t)k_ : (uint8_t){GENERIC}; }}")

    ent_at = {li: (n, hd) for n, li, hd, k in P.ent}

    def body(G, kernels):
        for k in kernels:
            a, b = P.K[k]
            G.k = k
            for li in range(a, b):
                Lr = R.L[li]
                if Lr is not None and Lr["kind"] == "attn":
                    for hd in Lr["heads"]:
                        n = hd["h"].name
                        if n not in P.look:
                            continue
                        if "odesc5" in hd:
                            cq_head(G, n, li, P.cq[k].index(n))
                        else:
                            lsm_head(G, n, li, P.lsm[k][id(hd["cache"])][0])
                elif Lr is not None:
                    ffn(G, li)
                if k == 0 and li == P.step_ready:
                    role_check(G)
                if li + 1 in ent_at:
                    entries(G, *ent_at[li + 1], li + 1)
            if k == 0:
                opc_class(G)
        if 3 in kernels:
            G.k = 3
            unembed(G)

    G1 = _Code(P, None)
    body(G1, [0])
    allc = list(P.classes) + [dict(id=GENERIC, name="GENERIC", computed=None, live=None, ops=[])]
    Gs = []
    for c in allc:
        G = _Code(P, c)
        G.decl = set(G1.decl)
        G.written = {0: set(G1.written.get(0, set()))}
        body(G, [1, 2, 3])
        Gs.append(G)

    # carries: at kernel boundary k (between k-1 and k), the lanes written before k and referenced at or after k
    def carry(G, k):
        later = set().union(*[G.reads.get(j, set()) for j in range(k, 4)])
        return sorted(G.written_before(k) & later)
    cset = {1: sorted(set().union(*[set(carry(G, 1)) for G in Gs]))}
    for k in (2, 3):
        cset[k] = sorted(set().union(*[set(carry(G, k)) for G in Gs]))
    slots = {k: {g: i for i, g in enumerate(v)} for k, v in cset.items()}
    P.slots = slots
    P.ncarry = {k: len(v) for k, v in cset.items()}

    # ------------------------------------------------------------------ assemble
    common = (f"const int16_t* __restrict__ tok, const int64_t* __restrict__ pos, const int64_t* __restrict__ st, "
              f"const int64_t* __restrict__ ordl, int64_t NS, const {T}* __restrict__ ETe, const int64_t* __restrict__ LD, "
              f"const int64_t* __restrict__ LS, int32_t* __restrict__ fail, int32_t* __restrict__ coll, "
              f"uint8_t* __restrict__ cls, const {T}* __restrict__ CYa, {T}* __restrict__ CYb, int16_t* __restrict__ pred, "
              f"{T}* __restrict__ REC" + "".join(f", {T}* __restrict__ EK{i}, {T}* __restrict__ EV{i}" for i in range(len(P.ent))))
    pmline = f"int64_t pm = ri; {'if (' + str(pmod) + ' > 0) pm = pm % ' + str(pmod) + ';' if pmod else ''}"

    def prologue(k, kname):
        mb = int(os.environ.get("NS10_MINB" + str(k + 1), os.environ.get("NS10_MINB", "4" if k == 0 else "1")))
        lines = [f"__global__ void __launch_bounds__(128, {mb}) {kname}({common}) {{",
                 "  const int64_t i_ = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  const bool act = i_ < NS;",
                 "  const int64_t j = " + ("act ? i_ : NS - 1;" if k == 0 else "ordl[act ? i_ : NS - 1];"),
                 "  const int64_t c = st[j];", "  const int64_t t = tok[c];", "  const int64_t ri = pos[c];", "  " + pmline]
        for s, n in enumerate(P.cq[k]):
            hd = P.heads[n][1]
            lines.append(f"  int64_t e{s} = 0; {T} w{s} = ({T})0; const int s{s} = lk10(LD, {s}, act, ri, {lit(hd['rho'])}, "
                         f"(int64_t){int(hd['cache'].dcap or 0)}, {lit(U)}, &e{s}, &w{s});")
            lines.append(f"  if (s{s} < 0) atomicOr(fail, 1);")
        lines.append("  if (!act) return;")
        return lines

    def kernel_code(G, k, ind):
        """carried lanes in, re-initialised lanes (declared in an earlier kernel, never written), the code, carry out"""
        res = []
        mine = G.decl_k.get(k, set())
        refs = G.reads.get(k, set())
        cin = set(carry(G, k)) if k > 0 else set()
        wb = G.written_before(k)
        for g in sorted((refs - mine) | cin):
            if k > 0 and g in cin:
                res.append(f"{T} x{g} = CYa[(int64_t){slots[k][g]} * NS + j];")
            else:
                assert g not in wb, f"lane {P.name[g]} written before kernel {k} but not carried"
                res.append(f"{T} x{g} = {init_expr(g)};")
        res += G.lines.get(k, [])
        if k < 3:
            cout = carry(G, k + 1) if G.c is not None else cset[1]
            for g in cout:
                res.append(f"CYb[(int64_t){slots[k + 1][g]} * NS + j] = x{g};")
        else:
            cout = []
        if record:
            # every lane written in this kernel (a later kernel's store overwrites it); at the end, every gate lane
            # never written on the row: its initial value
            gate = (set(P.e_live) if G.c is None else G.gate())
            for g in sorted(G.written.get(k, set())):
                if P.name[g] in gate:
                    res.append(f"REC[(int64_t){g} * NS + j] = x{g};")
            if k == 3:
                wall = G.written_before(4)
                for n in sorted(gate):
                    g = spec.lanes[n]
                    if g not in wall:
                        res.append(f"REC[(int64_t){g} * NS + j] = {init_expr(g)};")
        return [ind + x for x in res]

    out += consts
    for cs in sorted(camsets):
        out.append(f"__constant__ int c_camd_{'_'.join(map(str, cs))}[{len(cs)}] = {{{', '.join(map(str, cs))}}};")
    out += [""] + _device_helpers(T)
    k1 = prologue(0, "k10_1") + kernel_code(G1, 0, "  ") + ["}", ""]
    out += k1
    for k in (1, 2, 3):
        kn = prologue(k, f"k10_{k + 1}") + ["  switch ((int)cls[j]) {"]
        for G in Gs:
            kn.append(f"  case {G.c['id']}: {{")
            kn += kernel_code(G, k, "    ")
            kn.append("    break; }")
        kn += ["  default: atomicOr(fail, 1); break;", "  }", "}", ""]
        out += kn
    ent_par = "".join(f", torch::Tensor EK{i}, torch::Tensor EV{i}" for i in range(len(P.ent)))
    ent_ptr = "".join(f", EK{i}.data_ptr<{T}>(), EV{i}.data_ptr<{T}>()" for i in range(len(P.ent)))
    out += [f"void run(int64_t k, torch::Tensor tok, torch::Tensor pos, torch::Tensor st, torch::Tensor ordl, torch::Tensor ETe, "
            f"torch::Tensor LD, torch::Tensor LS, torch::Tensor fail, torch::Tensor coll, torch::Tensor cls, torch::Tensor CYa, "
            f"torch::Tensor CYb, torch::Tensor pred, c10::optional<torch::Tensor> rec{ent_par}) {{",
            "  const c10::cuda::CUDAGuard guard(tok.device());", "  int64_t NS = st.size(0); if (NS == 0) return;",
            "  auto s = at::cuda::getCurrentCUDAStream();", f"  {T}* rec_ = rec.has_value() ? rec->data_ptr<{T}>() : nullptr;",
            "  dim3 b(128), g((unsigned)((NS + 127) / 128));",
            f"  const {T}* cya = CYa.numel() ? CYa.data_ptr<{T}>() : nullptr; {T}* cyb = CYb.numel() ? CYb.data_ptr<{T}>() : nullptr;",
            "#define ARGS10 tok.data_ptr<int16_t>(), pos.data_ptr<int64_t>(), st.data_ptr<int64_t>(), ordl.data_ptr<int64_t>(), NS, "
            f"ETe.data_ptr<{T}>(), LD.data_ptr<int64_t>(), LS.data_ptr<int64_t>(), fail.data_ptr<int32_t>(), coll.data_ptr<int32_t>(), "
            f"cls.data_ptr<uint8_t>(), cya, cyb, pred.data_ptr<int16_t>(), rec_{ent_ptr}",
            "  switch (k) {", "    case 1: k10_1<<<g, b, 0, s>>>(ARGS10); break;", "    case 2: k10_2<<<g, b, 0, s>>>(ARGS10); break;",
            "    case 3: k10_3<<<g, b, 0, s>>>(ARGS10); break;", "    case 4: k10_4<<<g, b, 0, s>>>(ARGS10); break;",
            "    default: TORCH_CHECK(false, \"gen10: no such kernel\");", "  }", "}", "",
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(\"run\", &run); }"]
    P.stats = dict(carry=P.ncarry, cq={k: len(v) for k, v in P.cq.items()},
                   lines=sum(len(x) for x in out), classes=len(allc))
    return "\n".join(out) + "\n"


def _device_helpers(T):
    return [
        "__device__ __forceinline__ int64_t latest_le10(const int64_t* __restrict__ pos, int64_t a, int64_t b, int64_t r) {",
        "    int64_t L = a, R = b;",
        "    while (L < R) { int64_t mid = L + (R - L) / 2; if (pos[mid] <= r) L = mid + 1; else R = mid; }",
        "    return L - 1;", "}",
        "// ns5.cu gfind: the index of hash h in the sorted group hashes gh[0, G), or -1",
        "__device__ __forceinline__ int64_t gfind10(const int64_t* __restrict__ gh, int64_t G, int64_t h) {",
        "    int64_t L = 0, R = G;",
        "    while (L < R) { int64_t mid = L + (R - L) / 2; if (gh[mid] < h) L = mid + 1; else R = mid; }",
        "    return (L < G && gh[L] == h) ? L : -1;", "}",
        "// gen8.lk8 = k_lookup_rows_add7's lookup of a constant-query head: 0 = no candidate, 1 = (e, w), -1 = failure",
        f"__device__ __forceinline__ int lk10(const int64_t* __restrict__ D, int g, bool need, int64_t ri, {T} rho, int64_t cap, "
        f"{T} U, int64_t* eo, {T}* wo) {{",
        "    const int64_t* d = D + g * 6;",
        "    const int64_t* spos = (const int64_t*)d[0];",
        f"    const {T}* es = (const {T}*)d[1];",
        "    const uint8_t* ec = (const uint8_t*)d[2];",
        "    int64_t n = d[4];",
        "    const int32_t* mx = (const int32_t*)d[5];",
        "    int64_t rmin = need ? ri : (int64_t)0x7fffffffffffffffLL;",
        "    for (int o = 16; o > 0; o >>= 1) { int64_t v = __shfl_xor_sync(0xffffffffu, rmin, o); rmin = v < rmin ? v : rmin; }",
        "    int64_t e0 = 0;",
        "    if ((threadIdx.x & 31) == 0 && rmin != (int64_t)0x7fffffffffffffffLL) e0 = latest_le10(spos, 0, n, rmin);",
        "    e0 = __shfl_sync(0xffffffffu, e0, 0);",
        "    // the latest entry <= ri: the same index as a binary search, found by counting the warp's 64-entry window",
        "    // [e0, e0 + 64) (positions sorted; every entry before e0 is <= rmin <= ri; index < 0 counts as <= ri,",
        "    // index >= n as > ri); a lane whose answer lies past the window searches the rest by bisection",
        "    const int ln = threadIdx.x & 31;",
        "    const int64_t a0 = e0 + ln, a1 = e0 + 32 + ln;",
        "    const int64_t q0 = a0 < 0 ? (int64_t)(-0x7fffffffffffffffLL - 1) : (a0 < n ? spos[a0] : (int64_t)0x7fffffffffffffffLL);",
        "    const int64_t q1 = a1 < 0 ? (int64_t)(-0x7fffffffffffffffLL - 1) : (a1 < n ? spos[a1] : (int64_t)0x7fffffffffffffffLL);",
        "    int cnt = 0;",
        "    for (int k = 0; k < 32; k++) cnt += (__shfl_sync(0xffffffffu, q0, k) <= ri);",
        "    for (int k = 0; k < 32; k++) cnt += (__shfl_sync(0xffffffffu, q1, k) <= ri);",
        "    if (!need) return 0;",
        "    int64_t e = e0 + cnt - 1;",
        "    if (cnt == 64) e = latest_le10(spos, e, n, ri);",
        "    if (e < 0) return 0;",
        f"    {T} s = es[e];",
        "    bool c = ec[e] != 0;",
        "    int64_t d0 = ri - spos[e];",
        "    if (cap > 0 && d0 > cap) d0 = cap;",
        f"    {T} l0 = s - rho * ({T})d0;",
        f"    {T} m = l0 > ({T})0 ? l0 : ({T})0;",
        "    if (c && e - 1 >= 0) {",
        "        int64_t d1 = ri - spos[e - 1];",
        "        if (cap > 0 && d1 > cap) d1 = cap;",
        "        if (mx[0] == 0) {",
        f"            {T} l1 = s - rho * ({T})d1;",
        f"            {T} tt = l1 - m;",
        "            c = tt <= -U;",
        "        } else c = false;",
        "    }",
        "    if (!c) return -1;",
        f"    {T} ee = exp(l0 - m);",
        f"    {T} den = exp(-m) + ee;",
        "    *eo = e;",
        "    *wo = ee / den;",
        "    return 1;", "}",
        "template <typename T> struct MantBits10;",
        "template <> struct MantBits10<float> { static constexpr int v = 24; };",
        "template <> struct MantBits10<double> { static constexpr int v = 53; };",
        "__device__ __forceinline__ float fma10(float a, float b, float c) { return __fmaf_rn(a, b, c); }",
        "__device__ __forceinline__ double fma10(double a, double b, double c) { return __fma_rn(a, b, c); }",
        "__device__ __forceinline__ int lsb10(float x) { int e; float m = frexpf(fabsf(x), &e); "
        "unsigned int mi = (unsigned int)ldexpf(m, 24); return e - 24 + (__ffs((int)mi) - 1); }",
        "__device__ __forceinline__ int lsb10(double x) { int e; double m = frexp(fabs(x), &e); "
        "unsigned long long mi = (unsigned long long)ldexp(m, 53); return e - 53 + (__ffsll((long long)mi) - 1); }",
        "// ns5.cu exact_dot",
        "template <typename T>",
        "__device__ __forceinline__ bool exact_dot10(const T* k, const T* q, int dk, T& s) {",
        "    bool ok = true; int emin = 1 << 20; double sabs = 0.0;",
        "    s = k[0] * q[0];",
        "    for (int j = 0; j < dk; j++) {",
        "        T p = k[j] * q[j];",
        "        if (j > 0) s = s + p;",
        "        if (!isfinite((double)p)) ok = false;",
        "        else if (p != (T)0) {",
        "            if (fma10(k[j], q[j], -p) != (T)0) ok = false;",
        "            int e = lsb10(p); emin = e < emin ? e : emin; sabs += fabs((double)p);",
        "        }",
        "    }",
        "    if (!ok) return false;",
        "    if (emin == (1 << 20)) return true;",
        "    return sabs * (1.0 + 1e-9) < ldexp(1.0, emin + MantBits10<T>::v);", "}",
        "// ns9.cu khash = gpu_frames._hash_cols of one row",
        "template <typename T>",
        "__device__ __forceinline__ long long khash10(const T* __restrict__ k, int dk) {",
        "    long long hh = 0x2545F4914F6CDD1DLL;",
        "    const unsigned long long M1 = (unsigned long long)(-7046029254386353131LL);",
        "    for (int j = 0; j < dk; j++) {",
        "        T v = k[j] + (T)0; long long b;",
        "        if (sizeof(T) == 8) b = __double_as_longlong((double)v); else b = (long long)__float_as_int((float)v);",
        "        hh = (long long)((unsigned long long)(hh ^ b) * M1); hh = hh ^ (hh >> 29);",
        "    }",
        "    return hh;", "}",
        "// ns5.cu k_lookup_lsm for one query.  S: sources C (chunk), D (delta), B (base), 9 pointers each [pos, K, V, gh,",
        "// gst, gen, kref, dmax, dead], then the three group counts.  0 = no candidate (masked add: nothing), 1 = o[]",
        "template <typename T, int DK, int DV, int NC>",
        "__device__ __forceinline__ int lsm10(const int64_t* __restrict__ S, const T* q, const T* qa, const int* camd, int64_t ri, T rho,",
        "                     int64_t cap, T U, T* o, int32_t* fail, int32_t* coll) {",
        "    const int64_t h = khash10<T>(qa, NC);",
        "    const int64_t* Cs = S; const int64_t* Ds = S + 9; const int64_t* Bs = S + 18;",
        "    const int64_t CG = S[27], DG = S[28], BG = S[29];",
        "    const int64_t* Cpos = (const int64_t*)Cs[0]; const T* CK = (const T*)Cs[1]; const T* CV = (const T*)Cs[2];",
        "    const int64_t* Cgh = (const int64_t*)Cs[3]; const int64_t* Cgst = (const int64_t*)Cs[4]; const int64_t* Cgen = (const int64_t*)Cs[5];",
        "    const T* Ckr = (const T*)Cs[6]; const T* Cdm = (const T*)Cs[7];",
        "    int64_t gc = CG ? gfind10(Cgh, CG, h) : -1;",
        "    int64_t gd = DG ? gfind10((const int64_t*)Ds[3], DG, h) : -1;",
        "    int64_t gb = -1;",
        "    if (gd < 0 && BG) { gb = gfind10((const int64_t*)Bs[3], BG, h); if (gb >= 0 && ((const uint8_t*)Bs[8])[gb]) gb = -1; }",
        "    const int64_t* Os = gd >= 0 ? Ds : Bs;",
        "    const int64_t go = gd >= 0 ? gd : gb;",
        "    const int64_t* Opos = (const int64_t*)Os[0]; const T* OK_ = (const T*)Os[1]; const T* OV = (const T*)Os[2];",
        "    const int64_t* Ogst = (const int64_t*)Os[4]; const int64_t* Ogen = (const int64_t*)Os[5];",
        "    const T* Okr = (const T*)Os[6]; const T* Odm = (const T*)Os[7];",
        "    int64_t ca = 0, cb = 0, oa = 0, ob = 0;",
        "    if (gc >= 0) { ca = Cgst[gc]; cb = Cgen[gc]; }",
        "    if (go >= 0) { oa = Ogst[go]; ob = Ogen[go]; }",
        "    int64_t ec = gc >= 0 ? latest_le10(Cpos, ca, cb, ri) : -1;",
        "    int64_t eo = go >= 0 ? latest_le10(Opos, oa, ob, ri) : -1;",
        "    bool hc = gc >= 0 && ec >= ca, ho = go >= 0 && eo >= oa;",
        "    if (!hc && !ho) return 0;",
        "    bool fromC = hc && (!ho || Cpos[ec] > Opos[eo]);",
        "    const T* ke; const T* ve; int64_t pe; int64_t p2 = -1; bool has2 = false;",
        "    if (fromC) {",
        "        ke = CK + ec * DK; ve = CV + ec * DV; pe = Cpos[ec];",
        "        if (ec - 1 >= ca) { p2 = Cpos[ec - 1]; has2 = true; }",
        "        if (ho && (!has2 || Opos[eo] > p2)) { p2 = Opos[eo]; has2 = true; }",
        "    } else {",
        "        ke = OK_ + eo * DK; ve = OV + eo * DV; pe = Opos[eo];",
        "        if (eo - 1 >= oa) { p2 = Opos[eo - 1]; has2 = true; }",
        "        if (hc && (!has2 || Cpos[ec] > p2)) { p2 = Cpos[ec]; has2 = true; }",
        "    }",
        "    for (int j = 0; j < NC; j++)",
        "        if (ke[camd[j]] != qa[j]) { atomicOr(coll, 1); break; }",
        "    T s;",
        "    bool c = exact_dot10<T>(ke, q, DK, s);",
        "    int64_t d0 = ri - pe;",
        "    if (cap > 0 && d0 > cap) d0 = cap;",
        "    T l0 = s - rho * (T)d0;",
        "    T m = l0 > (T)0 ? l0 : (T)0;",
        "    T ee = exp(l0 - m);",
        "    T den = exp(-m) + ee;",
        "    T w = ee / den;",
        "    for (int j = 0; j < DV; j++) o[j] = w * ve[j];",
        "    if (c && has2) {",
        "        bool mixed = false; const T* kr = nullptr;",
        "        if (gc >= 0) { const T* dm = Cdm + gc * DK; for (int j = 0; j < DK; j++) mixed = mixed || (dm[j] != (T)0); kr = Ckr + gc * DK; }",
        "        if (go >= 0) { const T* dm = Odm + go * DK; const T* ko = Okr + go * DK;",
        "            for (int j = 0; j < DK; j++) mixed = mixed || (dm[j] != (T)0) || (kr && kr[j] != ko[j]); }",
        "        if (!mixed) {",
        "            int64_t d1 = ri - p2;",
        "            if (cap > 0 && d1 > cap) d1 = cap;",
        "            T l1 = s - rho * (T)d1;",
        "            T tt = l1 - m;",
        "            c = tt <= -U;",
        "        } else c = false;",
        "    }",
        "    if (!c) atomicOr(fail, 1);",
        "    return 1;", "}", ""]


def build(P, record=False):
    from . import gpu_frames2 as G2
    src = generate(P, record=record)
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    d = os.path.join(os.path.expanduser(os.environ.get("RV_EXT_DIR", "~/.cache/torch_extensions/rv_ca")), "gen10_src")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"gen10_{h}.cu")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(src)
        os.replace(tmp, path)
    return G2.load_ext("rv_gen10", path), src
