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
        from c4_min.minparam_frames import run as R
        self.kind = kind
        spec, comp = R.get_net(kind[:4], unbounded=kind.endswith("u"))
        self.spec, self.comp = spec, comp
        dt = spec.dtype
        self.dt = dt
        self.VW = 2 if dt == np.float64 else 1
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
    if mode == "native":
        parts.append("int hook(int li);\nint hookf(int best);\n")
        parts.insert(0, "#define NAT_D %d\n#define NAT_VW %d\n#define NAT_MAP_END %d\n" % (
            tb.D, VW, CACHE + 4 * tb.cache_words + 4096))
    fwd = (HERE / "forward_template.c").read_text()
    import re as _re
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
