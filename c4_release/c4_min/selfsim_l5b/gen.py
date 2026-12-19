"""gen.py -- emit the L5b program: the frame network's stored weights as table words plus
the named-forward interpreter (forward_template.c) and the soft-float library, in the c4 C
subset.  *[draft -- AI-written, pending review]*

    from c4_min.selfsim_l5b import gen
    src = gen.source("fp64", target_code, max_tokens=..., mode="c4")      # for compiler32
    src = gen.source("fp64", None, mode="native", backend="soft"|"hw")    # for gcc + harness

The weights are read from the COMPILED network (core.Compiled: the dense arrays the
shipped evaluator multiplies), so the table holds exactly the stored non-zero values, as
bit patterns (binary64: two words, binary32: one word).
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

# memory map (byte addresses)
SCR, GCELLS, TMP, SEL, LG, OUTV, DL, DV = 0x20000, 0x21000, 0x22000, 0x24000, 0x28000, 0x2C000, 0x2D000, 0x2E000
X, H = 0x30000, 0x38000
TAB = 0x100000
CACHE = 0x1000000
OUT = 0x0F00000
PROMPT = 0x0E00000

KIND = dict(relu=0, lin=1, round=2, swiglu=3, sink=4)
# mixed-precision plan (kind "mixpu"): the fp32 pack's residual copy (input lanes cast from X) and
# its unit outputs, binary32 (docs/SELFSIM_L5B.md §6)
X32, H32 = 0x34000, 0x3C000

MIXED_KINDS = ("mixpu",)


def get_net(kind):
    """(spec, compiled) of an L5b build. fp64/fp32 (bounded), fp64u/fp32u (unbounded), and
    mixpu = llmvm-mixed's unbounded frame build compiled under its dtype plan
    (mixed.compile_plan: the fp32-designated cells in float32, LLMVM_MIXED.md §5.5)."""
    from c4_min.minparam_frames import run as R
    if kind in MIXED_KINDS:
        from c4_min.minparam_frames import mixed as M
        key = ("mixed-plan", True, None)
        if key not in R._NETS:
            spec = M.build(unbounded=True, cam_dcap=None)
            R._NETS[key] = (spec, M.compile_plan(spec))
        return R._NETS[key]
    return R.get_net(kind[:4], unbounded=kind.endswith("u"))


def _bits(v, dt):
    if dt == np.float64:
        u = int(np.float64(v).view(np.uint64))
        lo, hi = u & 0xFFFFFFFF, u >> 32
        return [lo - (1 << 32) if lo >= 1 << 31 else lo, hi - (1 << 32) if hi >= 1 << 31 else hi]
    u = int(np.float32(v).view(np.uint32))
    return [u - (1 << 32) if u >= 1 << 31 else u]


class Tables:
    """Flatten core.Compiled into int words (layout: docs/SELFSIM_L5B.md §3)."""

    def __init__(self, kind: str, cape: int):
        self.kind = kind
        spec, comp = get_net(kind)
        self.spec, self.comp = spec, comp
        dt = spec.dtype
        self.dt = dt
        self.VW = 2 if dt == np.float64 else 1
        self.mixed = getattr(comp, "plan", None) is not None
        assert self.mixed == (kind in MIXED_KINDS)
        self.pool32_idx, self.pool32 = {}, []
        if self.mixed:
            self.wi32(0.0)
            self.wi32(1.0)
        self.D = comp.D
        assert self.D <= 2047
        self.pmask = -1
        if comp.pos_mod:
            assert comp.pos_mod & (comp.pos_mod - 1) == 0
            self.pmask = comp.pos_mod - 1
        self.pool_idx = {}
        self.pool = []
        self.wi(0.0)
        self.wi(1.0)
        T = []
        self.T = T
        # header slots filled at the end
        # embedding: offsets table
        emb = len(T)
        T.extend([0] * spec.vocab)
        for tok in range(spec.vocab):
            T[emb + tok] = len(T)
            row = comp.E[tok]
            nz = np.nonzero(row)[0]
            T.append(len(nz))
            for l in nz:
                T.append(self.term(l, row[l]))
        self.EMB = emb
        self.LAYERS = len(T)
        nsub = 0
        cache_off = 0
        self.head_cache = []
        self.max_dk = 0
        for li, (kind_, layer) in enumerate(comp.layers):
            if kind_ == "attn":
                heads = layer["heads"]
                if not heads:
                    continue
                nsub += 1
                T += [1, len(heads)]
                written = set()
                for hd in heads:
                    h = hd["h"]
                    # a cap >= 2^31 can never bind inside the program: positions and distances there
                    # are c4 ints (< 2^31), so it is stored as 0 (no cap); same values computed
                    dcap_t = int(h.dcap) if h.dcap < 1 << 31 else 0
                    start = len(T)
                    T.append(0)                                 # record length
                    dk, dv = hd["K"].shape[0], hd["V"].shape[0]
                    self.max_dk = max(self.max_dk, dk + 2 * len(h.cam_dims))
                    sup = 1 if h.support == "cam" else 0
                    assert h.support in ("flag", "cam")
                    cam_d = list(h.cam_dims) if sup else []
                    cam_q = list(h.cam_qdims) if sup else []
                    T += [1 if h.step else 0, sup, int(h.flag_dim), len(cam_d)] + cam_d + cam_q
                    T.append(self.wi(dt(h.cam_qscale)) if sup else 0)
                    rho = dt(h.rho)
                    T.append(self.wi(rho) if rho != 0 else -1)
                    T.append(int(800.0 / float(h.rho)) if h.rho > 0 else -1)
                    T += [dk, dv, cache_off, dcap_t]
                    es = 1 + self.VW * (dk + dv)
                    self.head_cache.append(cache_off)
                    cache_off += 1 + es * (cape + 1)
                    for j in range(dk):
                        self.dot(hd["K"][j], hd["kb"][j])
                    for j in range(dv):
                        self.dot(hd["V"][j], 0.0)
                    for j in range(dk):
                        self.dot(hd["Q"][j], hd["qb"][j])
                    O = hd["O"]
                    lanes = [l for l in range(self.D) if np.any(O[l] != 0)]
                    T.append(len(lanes))
                    for l in lanes:
                        assert l not in written, "two heads of one layer write one lane"
                        written.add(l)
                        nz = np.nonzero(O[l])[0]
                        T += [4 * self.VW * l, len(nz)] + [self.term(j, O[l, j]) for j in nz]
                    T[start] = len(T) - start
            elif self.mixed:
                if layer["p64"]["all"]["H"] + layer["p32"]["all"]["H"] == 0:
                    continue
                nsub += 1
                self.ffn_mixed(layer)
            else:
                P = layer["all"]
                if P["H"] == 0:
                    continue
                if "route" in layer:
                    raise NotImplementedError("MoE build")
                nsub += 1
                units = self.spec.sub[li]
                assert len(units) == P["H"]
                L0 = len(T)
                T += [2, 0, 0, 0, 0, 0]                 # offsets: unit list all / ns, out all / ns, end
                sinks = {i: (Ks, kbs) for i, Ks, kbs in P["sinks"]}
                gate_row = {int(i): r for r, i in enumerate(P["sw"])}
                B = 4 * self.VW
                recs = []
                for i, u in enumerate(units):
                    start = len(T)
                    recs.append(start - L0)
                    T += [KIND[u.kind], 1 if u.step else 0, 0]
                    if u.kind == "sink":
                        Ks, kbs = sinks[i]
                        T.append(len(kbs))
                        for j in range(len(kbs)):
                            self.dot(Ks[j], kbs[j])
                    else:
                        self.dot(P["Win"][i], P["b"][i])
                        if u.kind == "swiglu":
                            r = gate_row[i]
                            self.dot(P["Wg"][r], P["bg"][r])
                    T[start + 2] = len(T) - start
                for slot, keep in ((1, lambda u: True), (2, lambda u: not u.step)):
                    T[L0 + slot] = len(T) - L0
                    sel = [i for i, u in enumerate(units) if keep(u)]
                    T.append(len(sel))
                    for i in sel:
                        assert B * i < 16384 and recs[i] < 1 << 17
                        T.append((recs[i] << 14) | (B * i))
                W = P["Wout"]
                for slot, keep in ((3, lambda u: True), (4, lambda u: not u.step)):
                    T[L0 + slot] = len(T) - L0
                    lanes = [l for l in range(self.D) if any(W[l, i] != 0 and keep(units[i]) for i in range(len(units)))]
                    T.append(len(lanes))
                    for l in lanes:
                        nz = [int(i) for i in np.nonzero(W[l])[0] if keep(units[int(i)])]
                        T += [B * l, len(nz)] + [(B * i) | ((B * self.wi(W[l, i])) << 15) for i in nz]
                T[L0 + 5] = len(T) - L0
                assert 4 * self.VW * P["H"] < 16384 and 4 * self.VW * len(self.pool) < 1 << 16
        self.NSUB = nsub
        self.UNEMB = len(T)
        T.append(len(comp.out_ids))
        for j in range(len(comp.out_ids)):
            self.dot(comp.U[j], comp.ub[j])
        self.OUTIDS = len(T)
        T += [int(x) for x in comp.out_ids]
        self.ROUNDC = self.wi(dt(spec.round_c))
        self.POOL_OFF = len(T)
        for v in self.pool:
            T += _bits(v, dt)
        self.POOL32_OFF = len(T)
        if self.mixed:
            self.ROUNDC32 = self.wi32(np.float32(comp.C32))
            for v in self.pool32:
                T += _bits(v, np.float32)
        else:
            self.ROUNDC32 = 0
        self.cache_words = cache_off
        self.step_lane = spec.lanes["ROLE_END_0"]
        self.pos_lane = spec.lanes[spec.pos_lane] if spec.pos_lane else -1
        assert self.max_dk < 30

    def wi(self, v):
        v = self.dt(v)
        key = bytes(np.array([v], dtype=self.dt).view(np.uint8))
        if key not in self.pool_idx:
            self.pool_idx[key] = len(self.pool)
            self.pool.append(v)
        return self.pool_idx[key]

    def dot(self, row, bias):
        nz = np.nonzero(row)[0]
        self.T.append(len(nz))
        for l in nz:
            self.T.append(self.term(l, row[l]))
        self.T.append(4 * self.VW * self.wi(bias) + 1 if bias != 0 else 0)

    def term(self, l, v):
        B = 4 * self.VW
        assert B * int(l) < 16384
        w = ((B * self.wi(v)) << 14) | (B * int(l))
        assert 0 <= w < 1 << 31
        return w

    # ---- mixed-precision plan (kind mixpu): binary32 pool and records for the fp32 pack
    def wi32(self, v):
        v = np.float32(v)
        key = bytes(np.array([v], dtype=np.float32).view(np.uint8))
        if key not in self.pool32_idx:
            self.pool32_idx[key] = len(self.pool32)
            self.pool32.append(v)
        return self.pool32_idx[key]

    def dot32(self, row, bias):
        """dot record over X32 (lane byte offset 4 l) with binary32 pool values"""
        nz = np.nonzero(row)[0]
        self.T.append(len(nz))
        for l in nz:
            assert 4 * int(l) < 16384
            w = ((4 * self.wi32(row[l])) << 14) | (4 * int(l))
            assert 0 <= w < 1 << 31
            self.T.append(w)
        self.T.append(4 * self.wi32(bias) + 1 if bias != 0 else 0)

    def ffn_mixed(self, layer):
        """FFN sublayer under the plan.  Record (offsets relative to its start):
        [3, units64 all, units64 ns, out64 all, out64 ns, units32 all, units32 ns, out32 all,
         out32 ns, cast all, cast ns, end].  The fp32 pack reads X32 = (float) X on its input lanes
        (cast list), evaluates in binary32 and sums Wout32 h in binary32; then x = x + d64 (every
        out64 lane), then x = x + (double) d32 (every out32 lane) -- core.Runner's order."""
        T = self.T
        L0 = len(T)
        T += [3] + [0] * 11
        packs = (("p64", layer["cells"], 8), ("p32", layer["cells32"], 4))
        recs = {}
        for tag, units, B in packs:
            P = layer[tag]["all"]
            assert len(units) == P["H"]
            sinks = {i: (Ks, kbs) for i, Ks, kbs in P["sinks"]}
            assert tag == "p64" or not sinks, "sink cell in the fp32 pack"
            gate_row = {int(i): r for r, i in enumerate(P["sw"])}
            dot = self.dot if tag == "p64" else self.dot32
            rl = []
            for i, u in enumerate(units):
                start = len(T)
                rl.append(start - L0)
                T += [KIND[u.kind], 1 if u.step else 0, 0]
                if u.kind == "sink":
                    Ks, kbs = sinks[i]
                    T.append(len(kbs))
                    for j in range(len(kbs)):
                        self.dot(Ks[j], kbs[j])
                else:
                    dot(P["Win"][i], P["b"][i])
                    if u.kind == "swiglu":
                        r = gate_row[i]
                        dot(P["Wg"][r], P["bg"][r])
                T[start + 2] = len(T) - start
            recs[tag] = rl
        for k, (tag, units, B) in enumerate(packs):
            P = layer[tag]["all"]
            for slot, keep in ((1, lambda u: True), (2, lambda u: not u.step)):
                T[L0 + 4 * k + slot] = len(T) - L0
                sel = [i for i, u in enumerate(units) if keep(u)]
                T.append(len(sel))
                for i in sel:
                    assert B * i < 16384 and recs[tag][i] < 1 << 17
                    T.append((recs[tag][i] << 14) | (B * i))
            W = P["Wout"]
            wi = self.wi if tag == "p64" else self.wi32
            for slot, keep in ((3, lambda u: True), (4, lambda u: not u.step)):
                T[L0 + 4 * k + slot] = len(T) - L0
                lanes = [l for l in range(self.D) if any(W[l, i] != 0 and keep(units[i]) for i in range(len(units)))]
                T.append(len(lanes))
                for l in lanes:
                    nz = [int(i) for i in np.nonzero(W[l])[0] if keep(units[int(i)])]
                    T += [8 * l, len(nz)] + [(B * i) | ((B * wi(W[l, i])) << 15) for i in nz]
        P32 = layer["p32"]["all"]
        units32 = layer["cells32"]
        for slot, keep in ((9, lambda u: True), (10, lambda u: not u.step)):
            T[L0 + slot] = len(T) - L0
            sel = [i for i, u in enumerate(units32) if keep(u)]
            lanes = sorted({int(l) for i in sel for l in np.nonzero(P32["Win"][i])[0]} |
                           {int(l) for i in sel if units32[i].kind == "swiglu"
                            for l in np.nonzero(P32["Wg"][list(P32["sw"]).index(i)])[0]})
            T.append(len(lanes))
            T += lanes
        T[L0 + 11] = len(T) - L0
        assert 8 * len(self.pool) < 1 << 16 and 4 * len(self.pool32) < 1 << 16


OPS64 = dict(FADD="f64_add", FSUB="f64_sub", FMUL="f64_mul", FDIV="f64_div", FLT="f64_lt",
             FEQ="f64_eq", FISZ="f64_iszero", FFROMI="f64_from_int", FEXP="v_exp",
             FCPY="v_cpy", FZERO="v_zero", FNEG="v_neg", FGT="v_gt")
OPS32 = dict(FADD="v_add", FSUB="v_sub", FMUL="v_mul", FDIV="v_div", FLT="v_lt",
             FEQ="v_eq", FISZ="v_isz", FFROMI="v_fromi", FEXP="v_exp",
             FCPY="v_cpy", FZERO="v_zero", FNEG="v_neg", FGT="v_gt")

GLUE64 = """
int v_cpy(int *r, int *a) { r[0] = a[0]; r[1] = a[1]; return 0; }
int v_zero(int *r) { r[0] = 0; r[1] = 0; return 0; }
int v_neg(int *r, int *a) { r[0] = a[0]; r[1] = a[1] ^ (1 << 31); return 0; }
int v_exp(int *r, int *a) { return exp64(r, a, (int *)@SCR@); }
/* a > b for non-NaN values (IEEE order, -0 == +0): the argmax compare */
int v_gt(int *a, int *b) {
    int ha; int hb; int ma; int mb; int gt;
    ha = a[1]; hb = b[1]; ma = ha & 2147483647; mb = hb & 2147483647;
    if ((ma | a[0]) == 0) ha = 0;
    if ((mb | b[0]) == 0) hb = 0;
    if ((ha ^ hb) < 0) return hb < 0;
    if (ma == mb && a[0] == b[0]) return 0;
    gt = ma > mb || (ma == mb && ((a[0] ^ (int)0x80000000) > (b[0] ^ (int)0x80000000)));
    if (ha < 0) return !gt;
    return gt;
}
"""
GLUE32 = """
int v_add(int *r, int *a, int *b) {
    int x; int y; x = a[0]; y = b[0];
    if ((y & 2147483647) == 0) { if ((x & 2147483647) == 0) r[0] = x & y; else r[0] = x; return 0; }
    if ((x & 2147483647) == 0) { r[0] = y; return 0; }
    r[0] = f32_add(x, y); return 0;
}
int v_sub(int *r, int *a, int *b) { r[0] = f32_sub(a[0], b[0]); return 0; }
int v_mul(int *r, int *a, int *b) { r[0] = f32_mul(a[0], b[0]); return 0; }
int v_div(int *r, int *a, int *b) { r[0] = f32_div(a[0], b[0]); return 0; }
int v_lt(int *a, int *b) { return f32_lt(a[0], b[0]); }
int v_eq(int *a, int *b) { return f32_eq(a[0], b[0]); }
int v_isz(int *a) { return (a[0] & 2147483647) == 0; }
int v_fromi(int *r, int i) { r[0] = f32_from_int(i); return 0; }
int v_cpy(int *r, int *a) { r[0] = a[0]; return 0; }
int v_zero(int *r) { r[0] = 0; return 0; }
int v_neg(int *r, int *a) { r[0] = a[0] ^ (1 << 31); return 0; }
int v_exp(int *r, int *a) { r[0] = exp32(a[0], (int *)@SCR@); return 0; }
int v_gt(int *a, int *b) {
    int x; int y;
    x = a[0]; y = b[0];
    if ((x & 2147483647) == 0) x = 0;
    if ((y & 2147483647) == 0) y = 0;
    if ((x ^ y) < 0) return y < 0;
    if (x < 0) return (x & 2147483647) < (y & 2147483647);
    return x > y;
}
"""


OPS32W = {k: v.replace("v_", "w_") for k, v in OPS32.items()}

# the fp32 pack of a mixed-plan FFN sublayer (record layout: Tables.ffn_mixed)
FFNMIX = """
/* FFN sublayer under the mixed-precision plan (docs/SELFSIM_L5B.md §6): the fp32 pack's input
 * lanes cast to binary32 (X32), fp64 units read X, fp32 units read X32; then x = x + d64 on every
 * out64 lane and x = x + (double) d32 on every out32 lane (d32 summed in binary32). */
int ffnmix(int *t) {
    int *X; int *G; int *X32; int isstep; int *ut; int nu; int i; int w; int nl; int lane; int n; int first;
    int tb; int te; int *xp; int *wp; int zs; int *s; int Xb; int Pb; int P32b; int Hb; int H32b; int k;
    int *a; int *p; int *s2;
    X = ((int *)@X@); G = ((int *)@G@); X32 = ((int *)@X32@); s = ((int *)@TMP@) + 140; s2 = s + 2;
    a = s + 4; p = s + 5;
    Xb = @X@; Pb = @POOL@; P32b = @POOL32@; Hb = @H@; H32b = @H32@;
    isstep = !f64_iszero(X + 2 * G[0]);
    k = 1; if (isstep) k = 0;
    ut = t + t[9 + k]; n = ut[0]; i = 0;
    while (i < n) { lane = ut[1 + i]; X32[lane] = f64_to_f32(X + 2 * lane); i = i + 1; }
    ut = t + t[1 + k]; nu = ut[0]; i = 0;
    while (i < nu) { w = ut[1 + i]; unit(t + (w >> 14), (int *)(Hb + (w & 16383))); i = i + 1; }
    ut = t + t[5 + k]; nu = ut[0]; i = 0;
    while (i < nu) { w = ut[1 + i]; unit32(t + (w >> 14), (int *)(H32b + (w & 16383))); i = i + 1; }
    ut = t + t[3 + k]; nl = ut[0]; ut = ut + 1; i = 0;
    while (i < nl) {
        lane = ut[0]; n = ut[1]; first = 1;
        tb = (int)(ut + 2); te = tb + 4 * n;
        while (tb < te) {
            w = *(int *)tb; tb = tb + 4;
            xp = (int *)(Hb + (w & 16383)); wp = (int *)(Pb + (w >> 15));
            if ((((xp[1] & 2147483647) | xp[0]) == 0)) {
                zs = (xp[1] ^ wp[1]) & (int)0x80000000;
                if (first) { s[0] = 0; s[1] = zs; first = 0; }
                else if ((((s[1] & 2147483647) | s[0]) == 0)) s[1] = s[1] & zs;
            } else if (first) { f64_mul(s, wp, xp); first = 0; }
            else { f64_mul(s2, wp, xp); f64_add(s, s, s2); }
        }
        if (!first) { xp = (int *)(Xb + lane); f64_add(xp, xp, s); }
        ut = ut + 2 + n; i = i + 1;
    }
    ut = t + t[7 + k]; nl = ut[0]; ut = ut + 1; i = 0;
    while (i < nl) {
        lane = ut[0]; n = ut[1]; first = 1;
        tb = (int)(ut + 2); te = tb + 4 * n;
        while (tb < te) {
            w = *(int *)tb; tb = tb + 4;
            xp = (int *)(H32b + (w & 16383)); wp = (int *)(P32b + (w >> 15));
            if ((xp[0] & 2147483647) == 0) {
                zs = (xp[0] ^ wp[0]) & (int)0x80000000;
                if (first) { a[0] = zs; first = 0; }
                else if ((a[0] & 2147483647) == 0) a[0] = a[0] & zs;
            } else if (first) { w_mul(a, wp, xp); first = 0; }
            else { w_mul(p, wp, xp); w_add(a, a, p); }
        }
        if (!first) { f32_to_f64(s, a[0]); xp = (int *)(Xb + lane); f64_add(xp, xp, s); }
        ut = ut + 2 + n; i = i + 1;
    }
    return t[11];
}
"""


def _fp32_copy(fwd_text, ops_w):
    """dot32 / unit32: the template's dot and unit at one word per value over X32 / POOL32"""
    import re as _re
    a = fwd_text.index("/* dot record at t:")
    b = fwd_text.index("/* one attention head")
    c = fwd_text.index("/* one FFN unit;")
    d = fwd_text.index("/* one forward:")
    txt = fwd_text[a:b] + fwd_text[c:d]
    txt = _re.sub(r"\bdot\(", "dot32(", txt)
    txt = _re.sub(r"\bunit\(", "unit32(", txt)
    txt = txt.replace("@X@", "@X32@").replace("@POOL@", "@POOL32@").replace("@ROUNDC@", "@ROUNDC32@")
    txt = _re.sub(r"ZT\((\w+)\)", r"((\1[0] & 2147483647) == 0)", txt)
    txt = _re.sub(r"FZERO\((\w+)\);", r"{ \1[0] = 0; }", txt)
    txt = txt.replace("HW]", "0]").replace("VW", "1")
    txt = _re.sub(r"(?<![0-9])1 \* ", "", txt)
    txt = _re.sub(r" \* 1(?![0-9x])", "", txt)
    return _subst(txt, ops_w)


def _subst(text, mp):
    for k, v in mp.items():
        text = text.replace(k, v)
    return text


_TABLES = {}


def tables(kind, cape):
    key = (kind, cape)
    if key not in _TABLES:
        _TABLES[key] = Tables(kind, cape)
    return _TABLES[key]


def source(kind: str, prompt=None, max_tokens: int = 0, mode: str = "c4", backend: str = "soft",
           cape: int = 4096) -> str:
    """prompt: list of LOCAL token ids (c4 mode); the program feeds them, then decodes greedily
    until HALT or max_tokens emitted tokens, storing every emitted local id at OUT[i]; exit
    value = number of emitted tokens."""
    tb = tables(kind, cape)
    VW = tb.VW
    ops = OPS64 if VW == 2 else OPS32
    addr = {"@SCR@": str(SCR), "@G@": str(GCELLS), "@TMP@": str(TMP), "@SEL@": str(SEL),
            "@LG@": str(LG), "@OUTV@": str(OUTV), "@DL@": str(DL), "@DV@": str(DV), "@X@": str(X),
            "@H@": str(H), "@TAB@": str(TAB), "@CACHE@": str(CACHE),
            "@POOL@": str(TAB + 4 * tb.POOL_OFF), "@D@": str(tb.D), "@EMB@": str(tb.EMB),
            "@LAYERS@": str(tb.LAYERS), "@NSUB@": str(tb.NSUB), "@UNEMB@": str(tb.UNEMB),
            "@OUTIDS@": str(tb.OUTIDS), "@ROUNDC@": str(tb.ROUNDC), "@POSL@": str(tb.pos_lane), "@PMASK@": str(tb.pmask)}
    if tb.mixed:
        addr.update({"@X32@": str(X32), "@H32@": str(H32), "@POOL32@": str(TAB + 4 * tb.POOL32_OFF),
                     "@ROUNDC32@": str(tb.ROUNDC32)})
    if mode == "native":
        addr["@HOOK@"] = "hook(li);"
        addr["@HOOKF@"] = "hookf(best);"
    else:
        addr["@HOOK@"] = ""
        addr["@HOOKF@"] = ""
    parts = []
    if mode == "native" and backend == "hw":
        parts.append('#include "hwfloat.c"\n')
    else:
        parts.append((HERE / "softfloat.c").read_text())
    parts.append((HERE / "exp64.c").read_text())
    parts.append(_subst(GLUE64 if VW == 2 else GLUE32, addr))
    if tb.mixed:
        parts.append(_subst(GLUE32.replace("v_", "w_"), addr))
    if mode == "native":
        parts.append("int hook(int li);\nint hookf(int best);\n")
        parts.insert(0, "#define NAT_D %d\n#define NAT_VW %d\n#define NAT_MAP_END %d\n" % (
            tb.D, VW, CACHE + 4 * tb.cache_words + 4096))
    fwd = (HERE / "forward_template.c").read_text()
    import re as _re
    if tb.mixed:
        assert VW == 2
        mix = _fp32_copy(fwd, OPS32W) + FFNMIX
        cut = fwd.index("/* one forward:")
        fwd = fwd[:cut] + mix + "\n" + fwd[cut:]
        old = "        } else {                               /* FFN sublayer"
        assert fwd.count(old) == 1
        fwd = fwd.replace(old, "        } else if (kind == 3) { t = t + ffnmix(t); } else {    /* FFN sublayer")
    if VW == 2:
        fwd = _re.sub(r"ZT\((\w+)\)", r"(((\1[1] & 2147483647) | \1[0]) == 0)", fwd)
        fwd = _re.sub(r"FZERO\((\w+)\);", r"{ \1[0] = 0; \1[1] = 0; }", fwd)
    else:
        fwd = _re.sub(r"ZT\((\w+)\)", r"((\1[0] & 2147483647) == 0)", fwd)
        fwd = _re.sub(r"FZERO\((\w+)\);", r"{ \1[0] = 0; }", fwd)
    fwd = fwd.replace("HW]", "%d]" % (VW - 1))
    fwd = fwd.replace("VW", str(VW))
    if VW == 1:                                # compiler32 does not fold constants
        fwd = _re.sub(r"(?<![0-9])1 \* ", "", fwd)
        fwd = _re.sub(r" \* 1(?![0-9x])", "", fwd)
    fwd = _subst(fwd, ops)
    fwd = _subst(fwd, addr)
    parts.append(fwd)
    # table init: w16() appends 16 words at the cursor G[2] (16 IMM/PSH pairs per call)
    words = list(tb.T)
    while len(words) % 16:
        words.append(0)
    args = ", ".join("int a%d" % i for i in range(16))
    body = " ".join("p[%d] = a%d;" % (i, i) for i in range(16))
    init = ["int w16(%s) {" % args,
            "    int *G; int *p; G = (int *)%d; p = (int *)G[2];" % GCELLS,
            "    " + body,
            "    G[2] = (int)(p + 16); return 0;", "}", "",
            "int net_init() {", "    int *G; int *c; G = (int *)%d;" % GCELLS,
            "    G[0] = %d; G[2] = %d;" % (tb.step_lane, TAB)]
    for i in range(0, len(words), 16):
        init.append("    w16(%s);" % ", ".join(str(w) for w in words[i:i + 16]))
    init.append("    return 0;")
    init.append("}")
    init.append("")
    init.append("int reset_caches() {")
    init.append("    int *c; c = (int *)%d;" % CACHE)
    for off in tb.head_cache:
        init.append("    c[%d] = 0;" % off)
    init.append("    return 0;")
    init.append("}")
    parts.append("\n".join(init) + "\n")
    if mode == "c4":
        assert prompt is not None
        pw = list(prompt)
        lines = ["int main() {",
                 "    int *pr; int *out; int n; int i; int nxt; int pos; int halt;",
                 "    pr = (int *)%d; out = (int *)%d;" % (PROMPT, OUT),
                 "    net_init();", "    reset_caches();"]
        for i, t in enumerate(pw):
            lines.append("    pr[%d] = %d;" % (i, t))
        from c4_min.minparam_frames import codec as C
        lines += ["    n = %d; pos = 0; nxt = 0; halt = %d;" % (len(pw), C.L_HALT),
                  "    while (pos < n) { nxt = forward(pr[pos], pos); pos = pos + 1; }",
                  "    i = 0;",
                  "    while (i < %d) {" % max_tokens,
                  "        out[i] = nxt; i = i + 1;",
                  "        if (nxt == halt) return i;",
                  "        if (i < %d) { nxt = forward(nxt, pos); pos = pos + 1; }" % max_tokens,
                  "    }",
                  "    return i;", "}"]
        parts.append("\n".join(lines) + "\n")
    return "\n".join(parts)
