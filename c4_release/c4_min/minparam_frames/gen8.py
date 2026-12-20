"""Role-specialised kernels for evaluator v8 (docs/FRAMES_DOOM_FAITHFUL.md §3.17).  *[draft -- AI-written,
pending review]*

proofs/check_roles.py derives, for each of the 34 non-step frame row classes (a frame role + its token set), the
cells that can be non-zero, the lanes that can be non-zero and the lanes some reader needs.  This module writes
straight-line CUDA that evaluates, per class, ONLY the needed cells into registers, with the generic kernels'
arithmetic term for term (gen5's unit / output expressions on the runner's own maps, k_lookup_rows_add7's lookup,
k_unembed_argmax's scan restricted to the class's proven unembedding candidates):

  * prepass  (every row): the marker head's key / value from the token (the embedding values, the position lane)
              -- the chunk's marker entries for every row;
  * front    (every row): sublayers [0, b1): embedding, marker lookup, every non-step cell of those sublayers;
              then the CLASS CHECK -- every role lane exactly the class's one-hot, the token in the class's set --
              class id per row (255: the row is evaluated by v7 instead); per class: its entries for the heads at
              b1 and the lanes later segments need (Y);
  * segment k (every row of a class with work there): sublayers [b_k, b_{k+1}): the needed heads' lookups at b_k,
              the needed FFN cells, the class's entries for the heads at b_{k+1}, Y; the last segment the
              unembedding argmax.
Boundaries b_k are the attention sublayers where a class needs a head or is a support row of a head: the chunk's
entries of a head (cache + chunk, every row of every path) must exist before any row looks it up.

Lane values: a lane provably 0 on the class is the literal 0; the class's own role lane the literal 1 (checked);
a lane no reader needs is not computed.  Every other lane is a register holding v2's value (induction over the
sublayers; the zero-sign of a +-0 term cannot reach the residual: no residual lane is ever -0, no cell kind turns
a signed zero into a non-zero value).  --fmad=false, no fast-math (gpu_frames2.load_ext).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .core import Head
from .gen5 import _Map, _lit, _np, _sum_expr

DENSE = 255


def _names_of_pack(spec, plan, li, tag):
    """unit names of sublayer li's non-step pack, in pack order (core.Compiled / mixed plan)"""
    L = spec.sub[li]
    if plan is None:
        return [u.name for u in L if not u.step]
    us = [u for u in L if (plan[u.name] == "fp32") == (tag == "p32")]
    return [u.name for u in us if not u.step]


class Plan8:
    """the static structure v8 needs, from the runner and the role analysis"""

    def __init__(self, R, classes):
        spec = R.net.spec
        self.R = R
        self.spec = spec
        self.plan = getattr(R.net, "plan", None)
        self.dt = np.float64 if spec.dtype == np.float64 else np.float32
        self.T = "double" if self.dt == np.float64 else "float"
        idx, isA = R._idx, R._isA
        self.A = {name: int(idx[i]) for name, i in spec.lanes.items() if isA[i]}
        self.name_of = {a: n for n, a in self.A.items()}
        self.classes = [c for c in classes if not c["step"]]
        own = {hd["h"].name for L in R.L if L is not None and L["kind"] == "attn" for hd in L["heads"] if hd["own"]}
        for k, c in enumerate(self.classes):
            c["id"] = k
            c["support"] = [n for n in c["support"] if n in own]   # (a shared cache's entries are its owner's)
        self.role_lanes = sorted(l for l in spec.lanes if l.startswith("ROLE_"))
        assert all(l in self.A for l in self.role_lanes)
        # heads / units per sublayer
        self.heads = {}
        for li, L in enumerate(R.L):
            if L is not None and L["kind"] == "attn":
                for hd in L["heads"]:
                    self.heads[hd["h"].name] = (li, hd)
        self.packs = {}            # li -> [(part index, d['ns'] g, C, cast, unit names)]
        for li, L in enumerate(R.L):
            if L is None or L["kind"] != "ffn":
                continue
            out = []
            for t, (d, C, cast) in enumerate(L["parts"]):
                g = d["ns"]
                if g is None:
                    continue
                tag = "p64" if (self.plan is not None and t == 0) else ("p32" if self.plan is not None else None)
                names = _names_of_pack(spec, self.plan, li, tag)
                assert len(names) == int(g["H"]), (li, t, len(names), int(g["H"]))
                assert not g["sinks4"], f"sublayer {li}: a non-step sink cell"
                out.append((t, g, C, cast, names))
            self.packs[li] = out
        # the step lane is final after sublayer step_ready; the front covers [0, b1)
        nsub = len(spec.sub)
        bset = set()
        for c in self.classes:
            nd = set(c["needed"])
            for li, L in enumerate(spec.sub):
                for h in L:
                    if isinstance(h, Head) and li >= 4 and (h.name in nd or h.name in c["support"]):
                        bset.add(li)
        self.bounds = sorted(bset)
        self.b1 = self.bounds[0]
        assert self.b1 > R._step_ready, (self.b1, R._step_ready)
        front_heads = [h for li in range(self.b1) for h in spec.sub[li] if isinstance(h, Head)]
        assert [h.name for h in front_heads] == ["marker#1"] or len(front_heads) == 1, front_heads
        self.marker = front_heads[0].name
        assert not any(isinstance(h, Head) and not h.step and li < self.b1 and h.name != self.marker
                       for li in range(self.b1) for h in spec.sub[li])
        self.segs = [(0, self.b1)] + [(b, self.bounds[i + 1] if i + 1 < len(self.bounds) else nsub)
                                      for i, b in enumerate(self.bounds)]
        # per class: the heads to look up at each boundary, the entries to write for each boundary
        self.look = {}             # boundary -> [head names] (union over classes)
        self.ent = {}              # boundary -> [(class id, head name)]
        for c in self.classes:
            nd = set(c["needed"])
            for b in self.bounds:
                for h in spec.sub[b]:
                    if not isinstance(h, Head):
                        continue
                    if h.name in nd:
                        self.look.setdefault(b, [])
                        if h.name not in self.look[b]:
                            self.look[b].append(h.name)
                    if h.name in c["support"]:
                        self.ent.setdefault(b, []).append((c["id"], h.name))
            for h in spec.sub[0]:
                if isinstance(h, Head):
                    assert h.name == self.marker
        for b, hs in self.look.items():
            for n in hs:
                hd = self.heads[n][1]
                assert "odesc5" in hd and not hd["step"], f"{n}: a needed head that is not a constant-query flag head"
        # entry slots per boundary: per class, its support heads' (K, V) consecutive
        self.eslots = {}           # boundary -> {(class, head): offset}, width
        for b, lst in self.ent.items():
            offs, w = {}, 0
            per = {}
            for cid, n in lst:
                hd = self.heads[n][1]
                k = int(hd["K4"].out) + int(hd["V4"].out)
                o = per.get(cid, 0)
                offs[(cid, n)] = o
                per[cid] = o + k
            self.eslots[b] = (offs, max(per.values()))
        # the segment of each class's unembedding: the last write of a lane it reads (>= 1)
        self.useg = {}
        for c in self.classes:
            w, _ = _ev_by_seg(self, c, unembed_seg=False)
            ks = [max(w[l]) for t in c["unembed_candidates"] for l, _ in spec.unembed[t][0] if l in w]
            nd = set(c["needed"])
            kn = [self.seg_of(li) for li, L in enumerate(spec.sub) for x in L if x.name in nd and li >= self.b1]
            self.useg[c["id"]] = max([1] + ks + kn)
        self.__dict__.pop("_evc", None)
        # lanes carried between segments (Y): per class, slot per lane
        self.yslots = {}
        self._carry()

    # ------------------------------------------------------------------ helpers
    def seg_of(self, li):
        for k, (a, b) in enumerate(self.segs):
            if a <= li < b:
                return k
        return len(self.segs) - 1



def _hdr(T):
    return ["// generated by gen8.py -- do not edit", "#include <torch/extension.h>", "#include <cuda_runtime.h>",
            "#include <ATen/cuda/CUDAContext.h>", "#include <c10/cuda/CUDAGuard.h>", "",
            "__device__ __forceinline__ int64_t latest_le8(const int64_t* __restrict__ pos, int64_t a, int64_t b, int64_t r) {",
            "    int64_t L = a, R = b;",
            "    while (L < R) { int64_t mid = L + (R - L) / 2; if (pos[mid] <= r) L = mid + 1; else R = mid; }",
            "    return L - 1;", "}",
            "// k_lookup_rows_add7's lookup for one (row, head): 0 = no candidate, 1 = (e, w), -1 = certificate failure",
            f"__device__ __forceinline__ int lk8(const int64_t* __restrict__ D, int g, int64_t ri, {T} rho, int64_t cap, "
            f"{T} U, int64_t* eo, {T}* wo) {{",
            "    const int64_t* d = D + g * 6;",
            "    const int64_t* spos = (const int64_t*)d[0];",
            f"    const {T}* es = (const {T}*)d[1];",
            "    const uint8_t* ec = (const uint8_t*)d[2];",
            "    int64_t n = d[4];",
            "    const int32_t* mx = (const int32_t*)d[5];",
            "    int64_t e = latest_le8(spos, 0, n, ri);",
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
            "    return 1;", "}", ""]


class _Gen:
    """per-class code emitter over registers r<A> (c None: the class-independent front)"""

    def __init__(self, P: Plan8, c, lines, ind):
        self.P, self.c, self.L, self.ind = P, c, lines, ind
        self.live = set(c["live"]) if c is not None else None
        self.zero = set(c["zero_lanes"]) if c is not None else None
        self.decl = set()
        self.T = P.T

    def const(self, a):
        """literal value of A lane a on the class (its role lane: 1; a proven-zero lane: 0), or None"""
        if self.c is None:
            return None
        n = self.P.name_of.get(a)
        if n == self.c["role_lane"]:
            return f"(({self.T})1)"
        if n in self.zero:
            return f"(({self.T})0)"
        return None

    def held(self, a):
        """the class holds lane a (a register)"""
        if self.c is None:
            return True
        return self.P.name_of.get(a) in self.live

    def ref(self, a):
        k = self.const(a)
        if k is not None:
            return k
        if self.held(a) and a in self.decl:
            return f"r{a}"
        return None


def _ref_or_zero(G, a, w, what):
    r = G.ref(a)
    if r is None:
        assert float(w) == 0.0, f"{what}: reads lane {G.P.name_of.get(a)} (weight {w}) that the class does not hold"
        return f"(({G.T})0)"
    return r


def generate(P: Plan8, record=False):
    R, spec, T, dt = P.R, P.spec, P.T, P.dt
    lit = lambda v, d=dt: _lit(v, d)
    out = _hdr(T)
    V = int(R.ETe.shape[1])
    el = [int(x) for x in _np(R.elanes)]
    ekey = {a: k for k, a in enumerate(el)}
    xpos = R._xpos
    pmod = int(R.pos_mod or 0)
    nsub = len(spec.sub)
    # ---- token sets: per class a bitmask over the vocabulary (constant memory)
    nw = (V + 31) // 32
    tok = np.zeros((len(P.classes), nw), np.uint32)
    for c in P.classes:
        for t in c["tokens"]:
            if t < V:
                tok[c["id"], t // 32] |= np.uint32(1 << (t % 32))
    out.append(f"__constant__ uint32_t c_tok8[{len(P.classes)}][{nw}] = {{"
               + ", ".join("{" + ", ".join(str(int(x)) for x in row) + "}" for row in tok) + "};")
    out.append("")

    def emb_load(G, a, lines, ind):
        """initial value of A lane a on this row: the embedding / position lane, else 0"""
        if a in G.decl:
            return
        G.decl.add(a)
        if a in ekey:
            v = f"ETe[(int64_t){ekey[a]} * {V} + t]"
        else:
            v = f"(({T})0)"
        if xpos is not None and a == int(xpos):
            pm = "pm"
            lines.append(f"{ind}{T} r{a} = {v} + ({T}){pm};")
        else:
            lines.append(f"{ind}{T} r{a} = {v};")

    def need(G, lanes_w, lines, ind):
        """lanes an expression reads (with weights): load the initial value of every held, undeclared lane"""
        for a, w in lanes_w:
            if G.const(a) is None and G.held(a) and a not in G.decl and (float(w) != 0.0 or G.c is None):
                emb_load(G, a, lines, ind)

    def head_lookup(G, hd, g, lines, ind):
        """one needed constant-query flag head: lookup + output map + residual adds (k_lookup_rows_add7)"""
        h = hd["h"]
        c0 = hd["cache"]
        O = _Map(hd["O"])
        oA = [int(x) for x in _np(hd["out4"]["outlA"])]
        dv = int(hd["V4"].out)
        U = float(R.Udev)
        for k in range(int(O.lane.shape[0])):          # (declared outside the lookup's block)
            if G.c is None or P.name_of[oA[k]] in G.live:
                emb_load(G, oA[k], lines, ind)
        lines.append(f"{ind}{{ int64_t e_; {T} w_; const int st_ = lk8(LD, {g}, ri, {lit(hd['rho'])}, "
                     f"(int64_t){int(c0.dcap or 0)}, {lit(U)}, &e_, &w_);")
        lines.append(f"{ind}  if (st_ < 0) atomicOr(fail, 1);")
        lines.append(f"{ind}  else if (st_ > 0) {{ const {T}* ve = (const {T}*)LD[{g} * 6 + 3] + e_ * {dv};")
        for k in range(int(O.lane.shape[0])):
            a = oA[k]
            nme = P.name_of[a]
            if G.c is not None and (nme not in G.live):
                continue
            e = f"({lit(O.w[k, 0])} * (w_ * ve[{int(O.lane[k, 0])}]))"
            for p in range(1, O.P):
                e = f"({e} + ({lit(O.w[k, p])} * (w_ * ve[{int(O.lane[k, p])}])))"
            lines.append(f"{ind}    r{a} = r{a} + {e};")
        lines.append(f"{ind}  }}")
        lines.append(f"{ind}}}")

    def ffn(G, li, lines, ind, only=None):
        """sublayer li's non-step parts: gen5's units (only the needed ones; others 0), then outputs of live lanes"""
        parts = P.packs.get(li, [])
        units = []
        for (t, g, C, cast, names) in parts:
            pdt = dt if cast is None else np.float32
            PT = "double" if pdt == np.float64 else "float"
            plit = lambda v, pdt=pdt: _lit(v, pdt)
            Win = _Map(g["Win4"])
            Wg = _Map(g["Wg4"]) if g["Wg4"] is not None else None
            H = int(g["H"])
            kind = np.zeros(H, np.int8)
            for kk, key in ((1, "relu"), (2, "lin"), (3, "rnd"), (4, "sw")):
                ix = _np(g[key])
                if ix is not None and ix.size:
                    kind[ix] = kk
            swrow = np.zeros(H, np.int64)
            sw = _np(g["sw"])
            if sw is not None and sw.size:
                swrow[sw] = np.arange(sw.size)
            inl = _np(g["inl4"]) if cast is not None else None

            def rf(l, w, u, inl=inl, cast=cast):
                a = int(inl[l]) if cast is not None else int(l)
                r = _ref_or_zero(G, a, w, f"sublayer {li} unit {names[u]}")
                return f"((float){r})" if cast is not None else r
            comp = set()
            for u in range(H):
                nm = names[u]
                if only is not None and nm not in only:
                    continue
                k = int(kind[u])
                if k == 0:
                    continue
                comp.add(u)
                rd = [(int(inl[l]) if cast is not None else int(l), w) for l, w in zip(Win.lane[u], Win.w[u])]
                if k == 4:
                    rd += [(int(inl[l]) if cast is not None else int(l), w) for l, w in zip(Wg.lane[swrow[u]], Wg.w[swrow[u]])]
                need(G, rd, lines, ind)
                e = f"({plit(Win.w[u, 0])} * {rf(Win.lane[u, 0], Win.w[u, 0], u)})"
                for p in range(1, Win.P):
                    e = f"({e} + ({plit(Win.w[u, p])} * {rf(Win.lane[u, p], Win.w[u, p], u)}))"
                if Win.b is not None:
                    e = f"({e} + {plit(Win.b[u])})"
                hn = f"h{li}_{t}_{u}"
                lines.append(f"{ind}const {PT} p{li}_{t}_{u} = {e};")
                pn = f"p{li}_{t}_{u}"
                if k == 1:
                    lines.append(f"{ind}const {PT} {hn} = ({pn} < ({PT})0) ? ({PT})0 : {pn};")
                elif k == 2:
                    lines.append(f"{ind}const {PT} {hn} = {pn};")
                elif k == 3:
                    Cl = plit(C)
                    lines.append(f"{ind}const {PT} a{li}_{t}_{u} = {pn} + {Cl}; const {PT} {hn} = a{li}_{t}_{u} - {Cl};")
                else:
                    ge = f"({plit(Wg.w[swrow[u], 0])} * {rf(Wg.lane[swrow[u], 0], Wg.w[swrow[u], 0], u)})"
                    for p in range(1, Wg.P):
                        ge = f"({ge} + ({plit(Wg.w[swrow[u], p])} * {rf(Wg.lane[swrow[u], p], Wg.w[swrow[u], p], u)}))"
                    if Wg.b is not None:
                        ge = f"({ge} + {plit(Wg.b[swrow[u]])})"
                    lines.append(f"{ind}const {PT} g{li}_{t}_{u} = {ge}; const {PT} t{li}_{t}_{u} = ({PT})1 + exp(-g{li}_{t}_{u}); "
                                 f"const {PT} {hn} = (g{li}_{t}_{u} / t{li}_{t}_{u}) * {pn};")
            units.append((t, g, pdt, PT, names, comp))
        for (t, g, pdt, PT, names, comp) in units:
            plit = lambda v, pdt=pdt: _lit(v, pdt)
            Wo = _Map(g["Wo"])
            oA = _np(g["out4"]["outlA"])
            for kk in range(int(Wo.lane.shape[0])):
                a = int(oA[kk])
                nme = P.name_of[a]
                if G.c is not None and nme not in G.live:
                    continue

                def hr(u, w, comp=comp, t=t):
                    if u in comp:
                        return f"h{li}_{t}_{u}"
                    if float(w) != 0.0 and G.c is not None:
                        st = G.c["status"].get(names[u])
                        assert st in ("zero", "dropped"), f"sublayer {li}: output {nme} reads unit {names[u]} ({st})"
                    return f"(({PT})0)"
                e = f"({plit(Wo.w[kk, 0])} * {hr(int(Wo.lane[kk, 0]), Wo.w[kk, 0])})"
                for p in range(1, Wo.P):
                    e = f"({e} + ({plit(Wo.w[kk, p])} * {hr(int(Wo.lane[kk, p]), Wo.w[kk, p])}))"
                emb_load(G, a, lines, ind)
                cv = "o" if PT == T else f"(({T})o)"
                lines.append(f"{ind}{{ const {PT} o = {e}; r{a} = r{a} + {cv}; }}")

    def entries(G, b, lines, ind):
        """the class's (K, V) for its support heads at boundary b -> EB (slot-major); flag must be exactly 1"""
        if b not in P.ent:
            return
        offs, width = P.eslots[b]
        for cid, n in P.ent[b]:
            if cid != G.c["id"]:
                continue
            hd = P.heads[n][1]
            o = offs[(cid, n)]
            j = 0
            for mname in ("K4", "V4"):
                m = _Map(hd[mname])
                for r in range(int(m.lane.shape[0])):
                    need(G, [(int(l), w) for l, w in zip(m.lane[r], m.w[r])], lines, ind)
                    e = f"({lit(m.w[r, 0])} * {_ref_or_zero(G, int(m.lane[r, 0]), m.w[r, 0], n)})"
                    for p in range(1, m.P):
                        e = f"({e} + ({lit(m.w[r, p])} * {_ref_or_zero(G, int(m.lane[r, p]), m.w[r, p], n)}))"
                    if m.b is not None:
                        e = f"({e} + {lit(m.b[r])})"
                    ix = "(int64_t){} * N + c" if b == P.b1 else "(int64_t){} * EBS[" + str(P.bounds.index(b)) + "] + rk[c]"
                    lines.append(f"{ind}{{ const {T} q_ = {e}; EB{b}[" + ix.format(o + j) + "] = q_;"
                                 + (f" if (q_ != ({T})1) atomicOr(fail, 1);" if (mname == "K4" and r == hd["h"].flag_dim) else "")
                                 + " }")
                    j += 1

    def unembed(G, lines, ind):
        lane, w, b = R._U5
        lane, w, b = _np(lane), _np(w), _np(b)
        oid = _np(R.out_ids).astype(np.int64)
        cand_t = set(G.c["unembed_candidates"])
        cj = [j for j in range(len(oid)) if int(oid[j]) in cand_t]
        assert cj
        Pp = lane.shape[1]
        for j in cj:
            need(G, [(int(l), x) for l, x in zip(lane[j], w[j])], lines, ind)

        def ex(j):
            e = f"({lit(w[j, 0])} * {_ref_or_zero(G, int(lane[j, 0]), w[j, 0], 'unembed')})"
            for p in range(1, Pp):
                e = f"({e} + ({lit(w[j, p])} * {_ref_or_zero(G, int(lane[j, p]), w[j, p], 'unembed')}))"
            if b is not None:
                e = f"({e} + {lit(b[j])})"
            return e
        from .gen7 import _quadratic_group
        q = _quadratic_group(lane, w, b, Pp, dt)
        lines.append(f"{ind}int bi;")
        if q is not None and set(q[4].tolist()) <= set(cj) and len(cj) > 1:
            ql, kmin, kmax, X0, posq = q
            qs = set(int(x) for x in posq.tolist())
            rest = [j for j in cj if j not in qs]
            xq = _ref_or_zero(G, int(ql), 1.0, "unembed")
            R_ = "rint" if T == "double" else "rintf"
            A_ = "fabs" if T == "double" else "fabsf"
            lines.append(f"{ind}if ({xq} == {R_}({xq}) && {A_}({xq}) <= ({T}){X0}) {{")
            lines.append(f"{ind}  int ks = (int){xq}; ks = ks < {kmin} ? {kmin} : (ks > {kmax} ? {kmax} : ks);")
            lines.append(f"{ind}  const {T} vq = (({T})(2 * ks) * {xq}) + ({T})(-(ks * ks));")
            lines.append(f"{ind}  const int jq = c_posq8[ks - {kmin}];")
            if rest:
                lines.append(f"{ind}  {T} best = {ex(rest[0])}; int bj = {rest[0]}; bool bnan = best != best;")
                for j in rest[1:]:
                    lines.append(f"{ind}  if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bj = {j}; bnan = true; }} "
                                 f"else if (v > best) {{ best = v; bj = {j}; }} }}")
                lines.append(f"{ind}  if (!bnan && (vq > best || (vq == best && jq < bj))) bj = jq;")
            else:
                lines.append(f"{ind}  int bj = jq;")
            lines.append(f"{ind}  bi = c_oid8[bj];")
            lines.append(f"{ind}}} else {{")
            ii = ind + "  "
        else:
            lines.append(f"{ind}{{")
            ii = ind + "  "
        lines.append(f"{ii}{T} best = {ex(cj[0])}; bi = {int(oid[cj[0]])}; bool bnan = best != best;")
        for j in cj[1:]:
            lines.append(f"{ii}if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bi = {int(oid[j])}; bnan = true; }} "
                         f"else if (v > best) {{ best = v; bi = {int(oid[j])}; }} }}")
        lines.append(f"{ind}}}")
        lines.append(f"{ind}pred[c] = (int16_t)bi;")

    # quadratic tables
    lane_u, w_u, b_u = (_np(x) for x in R._U5)
    from .gen7 import _quadratic_group
    q = _quadratic_group(lane_u, w_u, b_u, lane_u.shape[1], dt)
    if q is not None:
        out.append(f"__constant__ int c_posq8[{q[2] - q[1] + 1}] = {{{', '.join(str(int(j)) for j in q[4])}}};")
    oid = _np(R.out_ids).astype(np.int64)
    out.append(f"__constant__ short c_oid8[{len(oid)}] = {{{', '.join(str(int(x)) for x in oid)}}};")
    out.append("")
    rec_lanes = {}             # class id -> [(A lane, segment of its last write)]

    def rec_store(G, lines, ind, seg_k):
        if not record:
            return
        w, _ = _ev_by_seg(P, G.c)
        lastk = P.useg[G.c["id"]]
        for n in sorted(G.live):
            a = P.A[n]
            if G.const(a) is not None:
                continue
            if (w.get(n) and max(w[n]) == seg_k and a in G.decl) or (not w.get(n) and seg_k == lastk):
                need(G, [(a, 1.0)], lines, ind)
                lines.append(f"{ind}if (REC) REC[(int64_t){spec.lanes[n]} * N + c] = r{a};")

    # ---------------------------------------------------------------- prepass: marker entries
    mk_li, mk = P.heads[P.marker]
    G0 = _Gen(P, None, [], "")
    pre = [f"__global__ void pre8(const int16_t* __restrict__ tok, const int64_t* __restrict__ pos, int64_t N, "
           f"const {T}* __restrict__ ETe, {T}* __restrict__ KV, uint8_t* __restrict__ flg) {{",
           "  int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (c >= N) return;",
           "  const int64_t t = tok[c];",
           f"  int64_t pm = pos[c]; {'if (' + str(pmod) + ' > 0) pm = pm % ' + str(pmod) + ';' if pmod else ''}"]
    j = 0
    for mname in ("K4", "V4"):
        m = _Map(mk[mname])
        for r in range(int(m.lane.shape[0])):
            for p in range(m.P):
                emb_load(G0, int(m.lane[r, p]), pre, "  ")
            e = f"({lit(m.w[r, 0])} * r{int(m.lane[r, 0])})"
            for p in range(1, m.P):
                e = f"({e} + ({lit(m.w[r, p])} * r{int(m.lane[r, p])}))"
            if m.b is not None:
                e = f"({e} + {lit(m.b[r])})"
            pre.append(f"  {{ const {T} q_ = {e}; KV[(int64_t){j} * N + c] = q_;"
                       + (f" flg[c] = q_ != ({T})0; if (q_ != ({T})0 && q_ != ({T})1) flg[c] = 2;"
                          if (mname == "K4" and r == mk["h"].flag_dim) else "") + " }")
            j += 1
    pre.append("}")
    P.mk_kv = j
    out += pre + [""]

    # ---------------------------------------------------------------- front: sublayers [0, b1) + classify
    G = _Gen(P, None, [], "")
    fr = [f"__global__ void front8(const int16_t* __restrict__ tok, const int64_t* __restrict__ pos, int64_t N, "
          f"const {T}* __restrict__ ETe, const int64_t* __restrict__ LD, uint8_t* __restrict__ cls, "
          f"{T}* __restrict__ Y, int64_t NY, {B_ARGS(P, T)}, const int32_t* __restrict__ rk, const int64_t* __restrict__ EBS, "
          f"int32_t* __restrict__ fail, {T}* __restrict__ REC) {{",
          "  int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (c >= N) return;",
          "  const int64_t t = tok[c];", "  const int64_t ri = pos[c];",
          f"  int64_t pm = ri; {'if (' + str(pmod) + ' > 0) pm = pm % ' + str(pmod) + ';' if pmod else ''}"]
    for li in range(P.b1):
        L = R.L[li]
        if L is None:
            continue
        if L["kind"] == "attn":
            for hd in L["heads"]:
                if hd["step"]:
                    continue
                assert hd["h"].name == P.marker
                head_lookup(G, hd, 0, fr, "  ")
        else:
            ffn(G, li, fr, "  ")
    # classify
    roleA = {n: P.A[n] for n in P.role_lanes}
    for n, a in roleA.items():
        emb_load(G, a, fr, "  ")
    fr.append("  int k_ = -1; bool ok_ = true;")
    for c in P.classes:
        a = roleA[c["role_lane"]]
        fr.append(f"  if (r{a} == ({T})1) {{ if (k_ >= 0) ok_ = false; k_ = {c['id']}; }}")
    for n, a in roleA.items():
        fr.append(f"  if (!(r{a} == ({T})0 || r{a} == ({T})1)) ok_ = false;")
    step_a = roleA[spec.step_lane]
    fr.append(f"  if (r{step_a} != ({T})0) ok_ = false;")
    fr.append(f"  if (!ok_ || k_ < 0 || t >= {V} || !((c_tok8[k_][t >> 5] >> (t & 31)) & 1u)) {{ cls[c] = {DENSE}; return; }}")
    fr.append("  cls[c] = (uint8_t)k_;")
    front_decl = set(G.decl)
    fr.append("  switch (k_) {")
    for c in P.classes:
        Gc = _Gen(P, c, [], "")
        Gc.decl = set(front_decl)
        fr.append(f"  case {c['id']}: {{")
        entries(Gc, P.segs[1][0] if len(P.segs) > 1 else nsub, fr, "    ")
        for l, s in P.yslots[c["id"]].items():
            a = P.A[l]
            if a in Gc.decl and P.written_in(c, l, 0):
                fr.append(f"    Y[(int64_t){s} * NY + c] = r{a};")
        rec_store(Gc, fr, "    ", 0)
        fr.append("    break; }")
    fr.append("  default: break;")
    fr.append("  }")
    fr.append("}")
    out += fr + [""]

    # ---------------------------------------------------------------- segments
    kern = []
    for k in range(1, len(P.segs)):
        a0, a1 = P.segs[k]
        name = f"seg8_{k}"
        sg = [f"__global__ void {name}(const int16_t* __restrict__ tok, const int64_t* __restrict__ pos, int64_t N, "
              f"const {T}* __restrict__ ETe, const int64_t* __restrict__ LD, const uint8_t* __restrict__ cls, "
              f"{T}* __restrict__ Y, int64_t NY, {B_ARGS(P, T)}, const int32_t* __restrict__ rk, "
              f"const int64_t* __restrict__ EBS, int32_t* __restrict__ fail, int16_t* __restrict__ pred, "
              f"{T}* __restrict__ REC) {{",
              "  int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (c >= N) return;",
              "  const int k_ = cls[c];", f"  if (k_ == {DENSE}) return;",
              "  const int64_t t = tok[c];", "  const int64_t ri = pos[c];",
              f"  int64_t pm = ri; {'if (' + str(pmod) + ' > 0) pm = pm % ' + str(pmod) + ';' if pmod else ''}",
              "  switch (k_) {"]
        any_work = False
        for c in P.classes:
            Gc = _Gen(P, c, [], "")
            body = []
            # carried lanes
            for l, s in P.yslots[c["id"]].items():
                if P.read_in(c, l, k) and P.last_w_before(c, l, k):
                    a = P.A[l]
                    Gc.decl.add(a)
                    body.append(f"    {T} r{a} = Y[(int64_t){s} * NY + c];")
            nd = set(c["needed"])
            gi = {n: i for i, n in enumerate(P.look.get(a0, []))}
            for li in range(a0, a1):
                L = R.L[li]
                if L is None:
                    continue
                if L["kind"] == "attn":
                    for hd in L["heads"]:
                        if hd["h"].name in nd and li == a0:
                            head_lookup(Gc, hd, gi[hd["h"].name], body, "    ")
                        else:
                            assert hd["h"].name not in nd, (c["cls"], hd["h"].name, li)
                else:
                    ffn(Gc, li, body, "    ", only=nd)
            entries(Gc, a1, body, "    ") if a1 < nsub else None
            for l, s in P.yslots[c["id"]].items():
                a = P.A[l]
                if a in Gc.decl and P.written_in(c, l, k) and P.read_after(c, l, k):
                    body.append(f"    Y[(int64_t){s} * NY + c] = r{a};")
            rec_store(Gc, body, "    ", k)
            if k == P.useg[c["id"]]:
                unembed(Gc, body, "    ")
            if body:
                any_work = True
                sg.append(f"  case {c['id']}: {{")
                sg += body
                sg.append("    break; }")
        sg += ["  default: break;", "  }", "}"]
        if any_work:
            out += sg + [""]
            kern.append((name, k))
    P.kern = [k for _, k in kern]
    # ---------------------------------------------------------------- host side
    nb = len(P.bounds)
    host = ["", f"static const int NBND = {nb};",
            "void pre(torch::Tensor tok, torch::Tensor pos, torch::Tensor ETe, torch::Tensor KV, torch::Tensor flg) {",
            "  const c10::cuda::CUDAGuard guard(tok.device());", "  int64_t N = tok.size(0); if (N == 0) return;",
            "  dim3 b(256), g((unsigned)((N + 255) / 256));",
            f"  pre8<<<g, b, 0, at::cuda::getCurrentCUDAStream()>>>(tok.data_ptr<int16_t>(), pos.data_ptr<int64_t>(), N, "
            f"ETe.data_ptr<{T}>(), KV.data_ptr<{T}>(), flg.data_ptr<uint8_t>());", "}", "",
            "void run(int64_t k, torch::Tensor tok, torch::Tensor pos, torch::Tensor ETe, torch::Tensor LD, torch::Tensor cls, "
            "torch::Tensor Y, std::vector<torch::Tensor> EB, torch::Tensor rk, torch::Tensor ebs, torch::Tensor fail, "
            "torch::Tensor pred, "
            "c10::optional<torch::Tensor> rec) {",
            "  const c10::cuda::CUDAGuard guard(tok.device());", "  int64_t N = tok.size(0); if (N == 0) return;",
            "  auto st = at::cuda::getCurrentCUDAStream();",
            f"  TORCH_CHECK((int)EB.size() == NBND);",
            f"  {T}* rec_ = rec.has_value() ? rec->data_ptr<{T}>() : nullptr;",
            "  int64_t NY = Y.size(1);",
            "  dim3 b(128), g((unsigned)((N + 127) / 128));"]
    ebp = ", ".join(f"EB[{i}].numel() ? EB[{i}].data_ptr<{T}>() : nullptr" for i in range(nb))
    host.append("  switch (k) {")
    host.append(f"    case 0: front8<<<g, b, 0, st>>>(tok.data_ptr<int16_t>(), pos.data_ptr<int64_t>(), N, ETe.data_ptr<{T}>(), "
                f"LD.data_ptr<int64_t>(), cls.data_ptr<uint8_t>(), Y.data_ptr<{T}>(), NY, {ebp}, rk.data_ptr<int32_t>(), ebs.data_ptr<int64_t>(), fail.data_ptr<int32_t>(), rec_); return;")
    for name, k in kern:
        host.append(f"    case {k}: {name}<<<g, b, 0, st>>>(tok.data_ptr<int16_t>(), pos.data_ptr<int64_t>(), N, ETe.data_ptr<{T}>(), "
                    f"LD.data_ptr<int64_t>(), cls.data_ptr<uint8_t>(), Y.data_ptr<{T}>(), NY, {ebp}, rk.data_ptr<int32_t>(), ebs.data_ptr<int64_t>(), "
                    f"fail.data_ptr<int32_t>(), pred.data_ptr<int16_t>(), rec_); return;")
    host += ["    default: TORCH_CHECK(false, \"gen8: no such kernel\");", "  }", "}", "",
             "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(\"pre\", &pre); m.def(\"run\", &run); }"]
    out += host
    return "\n".join(out) + "\n"


def B_ARGS(P, T):
    return ", ".join(f"{T}* __restrict__ EB{b}" for b in P.bounds)


# ------------------------------------------------------------------ per-class lane timing (Plan8 helpers)
def _ev_by_seg(P, c, unembed_seg=True):
    key = ("evseg", c["id"], unembed_seg)
    got = P.__dict__.get("_evc", {}).get(key)
    if got is not None:
        return got
    spec = P.spec
    nd = set(c["needed"])
    w, r = {}, {}
    for li in range(P.b1):
        for x in spec.sub[li]:
            if isinstance(x, Head):
                if not x.step:
                    for od in x.o:
                        for l, _ in od:
                            w.setdefault(l, set()).add(0)
            elif not x.step:
                for l, _ in x.out:
                    w.setdefault(l, set()).add(0)
                for l, _ in x.w + x.gw:
                    r.setdefault(l, set()).add(0)
    for k in range(1, len(P.segs)):
        a0, a1 = P.segs[k]
        for li in range(a0, a1):
            for x in spec.sub[li]:
                if x.name not in nd:
                    continue
                if isinstance(x, Head):
                    for od in x.o:
                        for l, _ in od:
                            w.setdefault(l, set()).add(k)
                else:
                    for l, _ in x.w + x.gw:
                        r.setdefault(l, set()).add(k)
                    for l, _ in x.out:
                        w.setdefault(l, set()).add(k)
    # entries for the heads at boundary segs[k][1] are written at the end of segment k
    for k in range(len(P.segs)):
        b = P.segs[k][1]
        for x in spec.sub[b] if b < len(spec.sub) else ():
            if isinstance(x, Head) and x.name in c["support"]:
                for d in x.k:
                    for l, _ in d[0]:
                        r.setdefault(l, set()).add(k)
                for d in x.v:
                    for l, _ in d:
                        r.setdefault(l, set()).add(k)
    for t in c["unembed_candidates"]:
        for l, _ in spec.unembed[t][0]:
            r.setdefault(l, set()).add(P.useg[c["id"]] if unembed_seg else len(P.segs) - 1)
    P.__dict__.setdefault("_evc", {})[key] = (w, r)
    return w, r


def _written_in(P, c, l, k):
    w, _ = _ev_by_seg(P, c)
    return k in w.get(l, ())


def _read_in(P, c, l, k):
    _, r = _ev_by_seg(P, c)
    return k in r.get(l, ())


def _read_after(P, c, l, k):
    _, r = _ev_by_seg(P, c)
    return any(x > k for x in r.get(l, ()))


def _last_w_before(P, c, l, k):
    w, _ = _ev_by_seg(P, c)
    return any(x < k for x in w.get(l, ()))


def _last_seg(P, c, l):
    w, _ = _ev_by_seg(P, c)
    s = w.get(l)
    return max(s) if s else 0


def _front_w_live(P, c):
    return set()


def _carry2(P):
    """lanes written in one segment and read in a later one (per class)"""
    for c in P.classes:
        w, r = _ev_by_seg(P, c)
        live, zero = set(c["live"]), set(c["zero_lanes"])
        carry = set()
        for l, ws in w.items():
            if l in zero or l == c["role_lane"] or l not in live:
                continue
            if any(rk > min(ws) for rk in r.get(l, ())):
                carry.add(l)
        P.yslots[c["id"]] = {l: k for k, l in enumerate(sorted(carry))}
    P.ny = max([len(v) for v in P.yslots.values()] + [1])


Plan8.written_in = _written_in
Plan8.read_in = _read_in
Plan8.read_after = _read_after
Plan8.last_w_before = _last_w_before
Plan8.last_seg = _last_seg
Plan8.front_w_live = _front_w_live
Plan8._carry = _carry2


def build(P, record=False):
    from . import gpu_frames2 as G2
    src = generate(P, record=record)
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    d = os.path.join(os.path.expanduser(os.environ.get("RV_EXT_DIR", "~/.cache/torch_extensions/rv_ca")), "gen8_src")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"gen8_{h}.cu")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(src)
        os.replace(tmp, path)
    return G2.load_ext("rv_gen8", path), src
