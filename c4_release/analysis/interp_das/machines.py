#!/usr/bin/env python3
"""machines.py — explicit RESIDUAL-STREAM replicas of the min-flop ALU cells, the
substrate for Distributed Alignment Search (DAS) on known causal truth.

Why a new wiring (and what is NOT new):
  DAS needs a vector site h in R^d and a downstream continuation that reads ONLY h,
  so an interchange on a subspace of h is a well-defined intervention.  The staged
  graphs in analysis/interpretability2/harness.py are per-stage scalars, and the
  composed d=64 machine (analysis/interp_sae/minflop_machine.py) recomputes most
  op results from the integer operands in its readout (only DIV reads the
  residual), so neither supports subspace interchange directly.  Here every op is
  a stack of layers on one residual vector x (residual semantics: a layer READS a
  fixed set of coordinates and ADDS its outputs into fresh slots; nothing is ever
  overwritten).  The §-unit ARITHMETIC is the deployed construction verbatim
  (swiglu_add / swiglu_mul incl. the -SCALE half / zero_detect / the §653 sink /
  §555 magic floor or the C4_OPT_MAGIC_FOLD round / the int64 ±1 correction); the
  SLOT LAYOUT is ours (documented per builder) — same honesty caveat as
  minflop_machine.py.  Every machine is validated BYTE-EXACT (L-inf = 0) against
  the deployed cells/functions (validate()).

Ground truth this buys (exact, by construction):
  * READ SETS: each layer reads explicit coordinates, so the downstream rowspace
    of a site is the span of coordinates read by any later layer/readout and the
    nullspace is EXACTLY the never-read-again coordinates ("spent" slots).
  * DORMANT directions: fresh slots that a later layer will add into are exactly
    0 in-distribution at earlier sites but ARE read later (the residual adds) —
    Makelov et al.'s "dormant but causally connected" directions occur naturally.
  * Hidden (MLP) sites carry the §593 pos/neg SwiGLU pair; ker(W_down) and the
    dormant -SCALE half are exact.

Geometry: DAS rotations are not invariant to per-coordinate scaling, so each slot
carries a 'norm' coordinate scale (the composed min-flop convention: values/2^32,
bytes/255, bits & flags 0/1, the reciprocal raw/TINY) and a 'whole' geometry
(natural integer values, the fp64-whole runtime convention).  coords = natural*g.
"""
from __future__ import annotations

import os
import sys
from collections import OrderedDict

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

F = torch.nn.functional
DT = torch.float64
M32 = 0xFFFFFFFF
SCALE = 1.0e6
MG = 2.0 ** 52
NEG = -1e30
POW16 = 16.0 ** torch.arange(8, dtype=DT)
ZD_S, ZD_E = 1.0e4, 1.0e-3
ZD_K = ZD_S * ZD_E * (2.0 * torch.sigmoid(torch.tensor(ZD_S * ZD_E, dtype=DT)).item() - 1.0)
SAFE = 2.0 ** 62


def silu(z):
    return F.silu(z)


def ste_round(z):
    """hard round forward, identity gradient (the quantizer is the only path)."""
    return z + (torch.round(z) - z).detach()


def ste_step(z, T):
    """hard [z > 0] forward, sigmoid(z/T) gradient (threshold-read surrogate)."""
    s = torch.sigmoid(z / T)
    return s + ((z > 0).to(z.dtype) - s).detach()


def to_i64(x):
    return torch.round(torch.nan_to_num(x, nan=0.0, posinf=SAFE, neginf=-SAFE)
                       .clamp(-SAFE, SAFE)).to(torch.int64)


# =========================================================================== #
# Generic residual machine
# =========================================================================== #
class Layer:
    """A residual layer: reads coordinates of `reads` slots, ADDS into `writes`.
    fn(r: dict slot->(N,size) natural) -> dict slot->(N,size).
    MLP layers additionally expose a hidden site: hfn(r) -> h (N,H) and a linear
    W_down (sum write sizes x H) so writes = W_down h (exact nullspace)."""

    def __init__(self, name, reads, writes, fn=None, hfn=None, W_down=None,
                 unit_names=None, hscale=None):
        self.name, self.reads, self.writes = name, list(reads), list(writes)
        self.fn, self.hfn = fn, hfn
        self.W_down = W_down
        self.unit_names = unit_names
        self.hscale = hscale            # 'norm' coordinate scale of hidden units
        self.is_mlp = hfn is not None


class Machine:
    def __init__(self, name, slots, embed_fn, layers, out_slot, out_kind="u32",
                 meta=None):
        self.name = name
        self.slots = OrderedDict()
        off = 0
        gn = []
        for (nm, size, g) in slots:
            self.slots[nm] = slice(off, off + size)
            off += size
            gn.extend([float(g)] * size if np.isscalar(g) else list(g))
        self.D = off
        self.g_norm = torch.tensor(gn, dtype=DT)
        self.embed_fn = embed_fn
        self.layers = layers
        self.L = len(layers)
        self.out_slot = out_slot
        self.out_kind = out_kind
        self.meta = meta or {}
        for ly in layers:
            for s in ly.reads + ly.writes:
                assert s in self.slots, (name, ly.name, s)

    # ---- geometry ----
    def g(self, geometry):
        return self.g_norm if geometry == "norm" else torch.ones(self.D, dtype=DT)

    def gh(self, j, geometry):
        ly = self.layers[j]
        H = ly.W_down.shape[1]
        if geometry == "norm":
            return torch.as_tensor(ly.hscale, dtype=DT).expand(H).clone()
        return torch.ones(H, dtype=DT)

    def coord_names(self):
        names = []
        for nm, sl in self.slots.items():
            n = sl.stop - sl.start
            names += [nm] if n == 1 else [f"{nm}[{i}]" for i in range(n)]
        return names

    # ---- execution ----
    def _get(self, x, nm):
        return x[:, self.slots[nm]]

    def embed(self, a, b):
        N = a.shape[0]
        x = torch.zeros(N, self.D, dtype=DT)
        for nm, v in self.embed_fn(a, b).items():
            x[:, self.slots[nm]] = v.reshape(N, -1).to(DT)
        return x

    def _apply(self, j, x, h_override=None):
        ly = self.layers[j]
        r = {nm: self._get(x, nm) for nm in ly.reads}
        if ly.is_mlp:
            h = ly.hfn(r) if h_override is None else h_override
            w = h @ ly.W_down.T
            outs, off = {}, 0
            for nm in ly.writes:
                n = self.slots[nm].stop - self.slots[nm].start
                outs[nm] = w[:, off:off + n]
                off += n
        else:
            outs = ly.fn(r)
        add = torch.zeros_like(x)
        for nm, v in outs.items():
            add[:, self.slots[nm]] = v.reshape(x.shape[0], -1)
        return x + add

    def hidden(self, j, x):
        ly = self.layers[j]
        return ly.hfn({nm: self._get(x, nm) for nm in ly.reads})

    def trace(self, a, b):
        xs = [self.embed(a, b)]
        hs = {}
        for j in range(self.L):
            if self.layers[j].is_mlp:
                hs[j] = self.hidden(j, xs[-1])
            xs.append(self._apply(j, xs[-1]))
        return xs, hs

    def run_from(self, x, s):
        for j in range(s, self.L):
            x = self._apply(j, x)
        return x

    def run_from_hidden(self, x_before, j, h):
        x = self._apply(j, x_before, h_override=h)
        return self.run_from(x, j + 1)

    def readout(self, x):
        o = self._get(x, self.out_slot)[:, 0]
        if self.out_kind == "flag":
            return o, (o > 0.5).to(torch.int64)
        return o, to_i64(o) & M32

    def forward(self, a, b):
        xs, _ = self.trace(a, b)
        return self.readout(xs[-1])[1]

    # ---- exact causal structure ----
    def read_coords_after(self, s):
        """coordinates read by layers s..L-1 or by the readout."""
        idx = set(range(self.slots[self.out_slot].start, self.slots[self.out_slot].stop))
        for ly in self.layers[s:]:
            for nm in ly.reads:
                idx.update(range(self.slots[nm].start, self.slots[nm].stop))
        return sorted(idx)

    def written_by(self, s):
        """coordinates holding a value at residual site s (embed + layers < s)."""
        idx = set()
        # embed slots: those produced by embed_fn (probe with a dummy batch)
        for nm in self.embed_fn(torch.zeros(1, dtype=torch.int64) + 1,
                                torch.zeros(1, dtype=torch.int64) + 1).keys():
            idx.update(range(self.slots[nm].start, self.slots[nm].stop))
        for ly in self.layers[:s]:
            for nm in ly.writes:
                idx.update(range(self.slots[nm].start, self.slots[nm].stop))
        return sorted(idx)

    def site_structure(self, s):
        """exact per-coordinate role at residual site s:
        'live'    written AND read downstream,
        'spent'   written, never read again (exact nullspace, carries info),
        'future'  not yet written, read downstream (dormant-but-reachable),
        'unused'  not yet written, never read (null & constant)."""
        rd = set(self.read_coords_after(s))
        wr = set(self.written_by(s))
        role = []
        for i in range(self.D):
            if i in wr:
                role.append("live" if i in rd else "spent")
            else:
                role.append("future" if i in rd else "unused")
        return role

    def hidden_downstream_rows(self, j):
        """row matrix (in natural hidden coords) of everything downstream of the
        hidden site of MLP layer j: R = Sel(read_coords_after(j+1)) @ Wfull."""
        ly = self.layers[j]
        H = ly.W_down.shape[1]
        Wfull = torch.zeros(self.D, H, dtype=DT)
        off = 0
        for nm in ly.writes:
            sl = self.slots[nm]
            n = sl.stop - sl.start
            Wfull[sl] = ly.W_down[off:off + n]
            off += n
        rd = self.read_coords_after(j + 1)
        return Wfull[rd]


# =========================================================================== #
# helpers
# =========================================================================== #
def _bytes(xi, n=4):
    return torch.stack([((xi >> (8 * k)) & 0xFF) for k in range(n)], -1).to(DT)


def _bits(xi, n=32):
    sh = torch.arange(n, dtype=torch.int64)
    return ((xi.unsqueeze(-1) >> sh) & 1).to(DT)


def swiglu_add(x, y):
    return silu(SCALE * (x + y)) / SCALE


def _whole_ab(a, b):
    return {"a": a.to(DT).unsqueeze(-1), "b": b.to(DT).unsqueeze(-1)}


# =========================================================================== #
# ADD — §591 byte columns + §600 carry ripple (AddSubCell._column, harness add_staged)
# =========================================================================== #
def build_add_ripple():
    """slots: a_k,b_k bytes (/255) | cin | per column k: raw_k (/511), c_{k+1} (0/1),
    res_k (/255) | out (/2^32).  Layer A1.k reads (a_k, b_k, c_k) and writes
    (raw_k, c_{k+1}, res_k); A2 recombines res -> out (the c4 carry is the mask)."""
    slots = [("a_byte", 4, 1 / 255.), ("b_byte", 4, 1 / 255.), ("c0", 1, 1.0)]
    for k in range(4):
        slots += [(f"raw{k}", 1, 1 / 511.), (f"c{k + 1}", 1, 1.0), (f"res{k}", 1, 1 / 255.)]
    slots += [("out", 1, 2.0 ** -32)]

    def emb(a, b):
        ai, bi = a.to(torch.int64), b.to(torch.int64)
        return {"a_byte": _bytes(ai), "b_byte": _bytes(bi),
                "c0": torch.zeros(a.shape[0], 1, dtype=DT)}

    layers = []
    for k in range(4):
        def fn(r, k=k):
            ak = r["a_byte"][:, k:k + 1]; bk = r["b_byte"][:, k:k + 1]; c = r[f"c{k}"]
            raw = swiglu_add(swiglu_add(ak, bk), c)       # §591 direct add (deployed)
            cout = torch.floor(raw / 256.0)               # [raw>=256] carry (0-grad a.e.)
            res = raw - 256.0 * cout                      # raw mod 256
            return {f"raw{k}": raw, f"c{k + 1}": cout, f"res{k}": res}
        # NB: reads the whole byte slots but uses only column k; record exact reads
        layers.append(Layer(f"A1.{k}", ["a_byte", "b_byte", f"c{k}"],
                            [f"raw{k}", f"c{k + 1}", f"res{k}"], fn))
    def fn2(r):
        out = sum(r[f"res{k}"] * (256.0 ** k) for k in range(4))
        return {"out": out}
    layers.append(Layer("A2", [f"res{k}" for k in range(4)], ["out"], fn2))
    m = Machine("ADD_ripple", slots, emb, layers, "out", "u32")
    # exact per-column read refinement (byte slots are read column-by-column):
    m.col_reads = {k: k for k in range(4)}
    _refine_byte_reads(m)
    return m


def _refine_byte_reads(m):
    """A1.k reads only byte column k of a_byte/b_byte: override read_coords_after
    so the exact nullspace accounts for spent byte columns."""
    base = m.read_coords_after

    def rca(s):
        idx = set(range(m.slots[m.out_slot].start, m.slots[m.out_slot].stop))
        for j, ly in enumerate(m.layers[s:], start=s):
            for nm in ly.reads:
                sl = m.slots[nm]
                if nm in ("a_byte", "b_byte") and ly.name.startswith("A1."):
                    k = int(ly.name.split(".")[1])
                    idx.add(sl.start + k)
                else:
                    idx.update(range(sl.start, sl.stop))
        return sorted(idx)
    m.read_coords_after = rca


def build_add_whole():
    """fp64-whole runtime ADD (scrub.py add_repl): raw = a + b (whole value, exact
    < 2^53), out = raw mod 2^32 via floor.  NO byte columns, NO carries."""
    slots = [("a", 1, 2.0 ** -32), ("b", 1, 2.0 ** -32), ("raw", 1, 2.0 ** -32),
             ("out", 1, 2.0 ** -32)]
    layers = [
        Layer("W1", ["a", "b"], ["raw"], lambda r: {"raw": r["a"] + r["b"]}),
        Layer("W2", ["raw"], ["out"],
              lambda r: {"out": r["raw"] - 2.0 ** 32 * torch.floor(r["raw"] / 2.0 ** 32)}),
    ]
    return Machine("ADD_whole", slots, _whole_ab, layers, "out", "u32")


# =========================================================================== #
# MUL — §593 direct 16-bit half products (mul_direct_halves / harness mul_staged)
# =========================================================================== #
def _decomp_halves(r):
    a, b = r["a"], r["b"]
    ah = torch.floor(a / 65536.0); al = a - 65536.0 * ah
    bh = torch.floor(b / 65536.0); bl = b - 65536.0 * bh
    return {"al": al, "ah": ah, "bl": bl, "bh": bh}


def build_mul_half(lean=False):
    """slots: a,b (/2^32) | al,ah,bl,bh (/65535) | p_ll,p_lh,p_hl,p_hh (/2^32) |
    cross (/2^33) | low (/2^49) | out (/2^32).
    L1 is the §593 SwiGLU MLP: hidden units {ll,lh,hl,hh} x {pos[,neg]},
    pos = SiLU(+S x)·y/S, neg = SiLU(-S x)·y/S (the -SCALE half; absent if lean),
    W_down: p_c = pos_c + neg_c.  p_hh is computed (designed surround) but never
    read (place_hh is dead for the 32-bit word)."""
    chunks = [("ll", "al", "bl"), ("lh", "al", "bh"), ("hl", "ah", "bl"), ("hh", "ah", "bh")]
    halves = ["pos"] if lean else ["pos", "neg"]
    units = [f"{c}_{h}" for c, _, _ in chunks for h in halves]
    H = len(units)
    W_down = torch.zeros(4, H, dtype=DT)
    for i, u in enumerate(units):
        W_down[[c for c, _, _ in chunks].index(u.split("_")[0]), i] = 1.0

    def hfn(r):
        hs = []
        for c, x, y in chunks:
            xv, yv = r[x], r[y]
            hs.append(silu(SCALE * xv) * yv / SCALE)
            if not lean:
                hs.append(silu(-SCALE * xv) * yv / SCALE)
        return torch.cat(hs, -1)

    slots = [("a", 1, 2.0 ** -32), ("b", 1, 2.0 ** -32),
             ("al", 1, 1 / 65535.), ("ah", 1, 1 / 65535.), ("bl", 1, 1 / 65535.), ("bh", 1, 1 / 65535.),
             ("p_ll", 1, 2.0 ** -32), ("p_lh", 1, 2.0 ** -32), ("p_hl", 1, 2.0 ** -32), ("p_hh", 1, 2.0 ** -32),
             ("cross", 1, 2.0 ** -33), ("low", 1, 2.0 ** -49), ("out", 1, 2.0 ** -32)]
    layers = [
        Layer("L0", ["a", "b"], ["al", "ah", "bl", "bh"], _decomp_halves),
        Layer("L1", ["al", "ah", "bl", "bh"], ["p_ll", "p_lh", "p_hl", "p_hh"],
              hfn=hfn, W_down=W_down, unit_names=units, hscale=2.0 ** -32),
        Layer("L2", ["p_lh", "p_hl"], ["cross"], lambda r: {"cross": r["p_lh"] + r["p_hl"]}),
        Layer("L3", ["p_ll", "cross"], ["low"], lambda r: {"low": r["p_ll"] + 65536.0 * r["cross"]}),
        Layer("L4", ["low"], ["out"],
              lambda r: {"out": r["low"] - 2.0 ** 32 * torch.floor(r["low"] / 2.0 ** 32)}),
    ]
    return Machine("MUL_half" + ("_lean" if lean else "_orig"), slots, _whole_ab, layers,
                   "out", "u32", meta={"lean": lean})


def build_mul_school(lean=False):
    """V2 VARIANT: radix-256 byte-limb SCHOOLBOOK (the fp32-limb family MUL; exp8 H4).
    slots: a,b | a_k,b_k bytes (/255) | pp_ij all 16 byte partials (/65025, the
    i+j>=4 ones designed surround, never read) | col_k k=0..3 (/(4·65025)) |
    per column: byte_k (/255), carry_{k+1} (/1024) | out (/2^32)."""
    pairs = [(i, j) for i in range(4) for j in range(4)]
    halves = ["pos"] if lean else ["pos", "neg"]
    units = [f"pp{i}{j}_{h}" for (i, j) in pairs for h in halves]
    H = len(units)
    W_down = torch.zeros(16, H, dtype=DT)
    for u_i, u in enumerate(units):
        i, j = int(u[2]), int(u[3])
        W_down[pairs.index((i, j)), u_i] = 1.0

    def dec(r):
        ai, bi = to_i64(r["a"][:, 0]), to_i64(r["b"][:, 0])
        # floor-based byte decompose (natural grads; decomposition is upstream of all vars)
        a, b = r["a"], r["b"]
        out = {}
        for nm, v in (("ab", a), ("bb", b)):
            cols, rem = [], v
            for k in range(3, -1, -1):
                q = torch.floor(rem / (256.0 ** k)); cols.append(q); rem = rem - q * (256.0 ** k)
            out[nm] = torch.cat(cols[::-1], -1)
        return {"a_byte": out["ab"], "b_byte": out["bb"]}

    def hfn(r):
        hs = []
        for (i, j) in pairs:
            x, y = r["a_byte"][:, i:i + 1], r["b_byte"][:, j:j + 1]
            hs.append(silu(SCALE * x) * y / SCALE)
            if not lean:
                hs.append(silu(-SCALE * x) * y / SCALE)
        return torch.cat(hs, -1)

    slots = [("a", 1, 2.0 ** -32), ("b", 1, 2.0 ** -32),
             ("a_byte", 4, 1 / 255.), ("b_byte", 4, 1 / 255.),
             ("pp", 16, 1 / 65025.), ("col", 4, 1 / (4 * 65025.))]
    for k in range(4):
        slots += [(f"byte{k}", 1, 1 / 255.), (f"carry{k + 1}", 1, 1 / 1024.)]
    slots += [("out", 1, 2.0 ** -32)]

    def colfn(r):
        pp = r["pp"]
        cols = [sum(pp[:, pairs.index((i, k - i)):pairs.index((i, k - i)) + 1]
                    for i in range(k + 1)) for k in range(4)]
        return {"col": torch.cat(cols, -1)}

    layers = [Layer("S0", ["a", "b"], ["a_byte", "b_byte"], dec),
              Layer("S1", ["a_byte", "b_byte"], ["pp"], hfn=hfn, W_down=W_down,
                    unit_names=units, hscale=1 / 65025.),
              Layer("S2", ["pp"], ["col"], colfn)]
    for k in range(4):
        def cfn(r, k=k):
            t = r["col"][:, k:k + 1] + (r[f"carry{k}"] if k > 0 else 0.0)
            cy = torch.floor(t / 256.0)
            return {f"byte{k}": t - 256.0 * cy, f"carry{k + 1}": cy}
        rd = ["col"] + ([f"carry{k}"] if k > 0 else [])
        layers.append(Layer(f"S3.{k}", rd, [f"byte{k}", f"carry{k + 1}"], cfn))
    layers.append(Layer("S4", [f"byte{k}" for k in range(4)], ["out"],
                        lambda r: {"out": sum(r[f"byte{k}"] * 256.0 ** k for k in range(4))}))
    m = Machine("MUL_school" + ("_lean" if lean else "_orig"), slots, _whole_ab, layers,
                "out", "u32", meta={"lean": lean, "pairs": pairs})
    # exact read refinement: S2 reads only the pp_ij with i+j<=3; S3.k reads col_k only
    def rca(s):
        idx = set([m.slots["out"].start])
        for ly in m.layers[s:]:
            for nm in ly.reads:
                sl = m.slots[nm]
                if nm == "pp" and ly.name == "S2":
                    idx.update(sl.start + pairs.index((i, j)) for (i, j) in pairs if i + j <= 3)
                elif nm == "col" and ly.name.startswith("S3."):
                    idx.add(sl.start + int(ly.name.split(".")[1]))
                elif nm in ("a_byte", "b_byte") and ly.name == "S1":
                    idx.update(range(sl.start, sl.stop))
                else:
                    idx.update(range(sl.start, sl.stop))
        return sorted(idx)
    m.read_coords_after = rca
    return m


# =========================================================================== #
# DIV — §653 log-sink (divmod_logsink_batched), magic floor OR the C4_OPT_MAGIC_FOLD
# =========================================================================== #
def build_div(fold=False):
    """slots: a,b (/2^32) | nib_j of (b-1) (/15) | sink lanes w_j (attn weights,
    written, NEVER read: sum_j w_j = 1 - recip exactly) | recip (raw 1/b, TINY) |
    qf (/2^32) | q0 (/2^32) | hi = q0·b (/2^64) | dec,inc flags | q (/2^32) | out.
    fold=False: §555 MAGIC floor (C4_OPT_MAGIC_FOLD=0, the wave-1/2 + scrub design:
    q0 ~ floor, only the +1 'inc' correction can fire); fold=True: the optimizer's
    default-ON fold q0 = round(qf) (the -1 'dec' correction fires ~50%)."""
    slots = [("a", 1, 2.0 ** -32), ("b", 1, 2.0 ** -32), ("nib", 8, 1 / 15.),
             ("w", 8, 1.0), ("recip", 1, 1.0), ("qf", 1, 2.0 ** -32), ("q0", 1, 2.0 ** -32),
             ("hi", 1, 2.0 ** -64), ("dec", 1, 1.0), ("inc", 1, 1.0), ("q", 1, 2.0 ** -32),
             ("out", 1, 2.0 ** -32)]

    def d1(r):
        b = r["b"]
        m = b - 1.0
        m = torch.where(m < 0, m + 2.0 ** 32, m)            # (b-1) & M32
        cols, rem = [], m
        for j in range(7, -1, -1):
            q = torch.floor(rem / 16.0 ** j); cols.append(q); rem = rem - q * 16.0 ** j
        return {"nib": torch.cat(cols[::-1], -1)}

    def d2(r):
        d = r["nib"]
        logv = torch.where(d > 0, torch.log(POW16 * d.clamp(min=1e-300)), torch.full_like(d, NEG))
        mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
        e = torch.exp(logv - mx.unsqueeze(-1))
        denom = torch.exp(-mx) + e.sum(-1)
        return {"w": e / denom.unsqueeze(-1), "recip": (torch.exp(-mx) / denom).unsqueeze(-1)}

    def d3(r):
        return {"qf": r["a"] * r["recip"]}

    def d4(r):
        qf = r["qf"]
        if fold:
            q = ste_round(qf)
        else:
            q = (qf - 0.5) + (((qf - 0.5) + MG) - MG - (qf - 0.5)).detach()   # magic, STE
        return {"q0": ste_round(q)}

    def d5(r):
        q0, b = r["q0"], r["b"]
        hard = (to_i64(q0[:, 0]) * to_i64(b[:, 0])).to(DT).unsqueeze(-1)
        soft = q0 * b
        return {"hi": soft + (hard - soft).detach()}

    def d6(r):
        hi, a, b = r["hi"], r["a"], r["b"]
        T = 0.25 * b.abs().clamp(min=1.0)
        # exact int64 compares as in the deployed code, sigmoid surrogate grads
        hi_i = to_i64(hi[:, 0]); a_i = to_i64(a[:, 0]); b_i = to_i64(b[:, 0])
        dec_h = (hi_i > a_i).to(DT).unsqueeze(-1)
        inc_h = ((hi_i + b_i) <= a_i).to(DT).unsqueeze(-1)
        ds = torch.sigmoid((hi - a - 0.5) / T); is_ = torch.sigmoid((a - hi - b + 0.5) / T)
        return {"dec": ds + (dec_h - ds).detach(), "inc": is_ + (inc_h - is_).detach()}

    def d7(r):
        q = ste_round(r["q0"]) - ste_step(r["dec"] - 0.5, 0.1) + ste_step(r["inc"] - 0.5, 0.1)
        return {"q": q}

    def d8(r):
        return {"out": torch.where(r["b"] == 0, torch.zeros_like(r["q"]), r["q"])}

    layers = [Layer("D1", ["b"], ["nib"], d1),
              Layer("D2", ["nib"], ["w", "recip"], d2),
              Layer("D3", ["a", "recip"], ["qf"], d3),
              Layer("D4", ["qf"], ["q0"], d4),
              Layer("D5", ["q0", "b"], ["hi"], d5),
              Layer("D6", ["hi", "a", "b"], ["dec", "inc"], d6),
              Layer("D7", ["q0", "dec", "inc"], ["q"], d7),
              Layer("D8", ["q", "b"], ["out"], d8)]
    return Machine("DIV_" + ("fold" if fold else "magic"), slots, _whole_ab, layers,
                   "out", "u32", meta={"fold": fold})


# =========================================================================== #
# XOR — §593 bit explosion (BitExplodeBitwiseCell / harness bitwise_staged)
# =========================================================================== #
def build_xor(lean=False, nbits=32):
    """slots: a,b (/2^32) | abits,bbits (0/1) | prod_i (0/1) | rbits_i (0/1) | out.
    B1 is the §593 per-bit SwiGLU MLP (pos_i [+ neg_i]; W_down: prod_i = pos_i+neg_i)."""
    halves = ["pos"] if lean else ["pos", "neg"]
    units = [f"bit{i}_{h}" for i in range(nbits) for h in halves]
    H = len(units)
    W_down = torch.zeros(nbits, H, dtype=DT)
    for u_i, u in enumerate(units):
        W_down[int(u[3:].split("_")[0]), u_i] = 1.0

    def b0(r):
        out = {}
        for nm, v in (("abits", r["a"]), ("bbits", r["b"])):
            bits, rem = [], v
            for i in range(nbits - 1, -1, -1):
                q = torch.floor(rem / 2.0 ** i); bits.append(q); rem = rem - q * 2.0 ** i
            out[nm] = torch.cat(bits[::-1], -1)
        return out

    def hfn(r):
        A, B = r["abits"], r["bbits"]
        pos = silu(SCALE * A) * B / SCALE
        if lean:
            return pos
        neg = silu(-SCALE * A) * B / SCALE
        return torch.stack([pos, neg], -1).reshape(A.shape[0], -1)

    pw = 2.0 ** torch.arange(nbits, dtype=DT)
    slots = [("a", 1, 2.0 ** -32), ("b", 1, 2.0 ** -32), ("abits", nbits, 1.0),
             ("bbits", nbits, 1.0), ("prod", nbits, 1.0), ("rbits", nbits, 1.0),
             ("out", 1, 2.0 ** -32)]
    layers = [Layer("B0", ["a", "b"], ["abits", "bbits"], b0),
              Layer("B1", ["abits", "bbits"], ["prod"], hfn=hfn, W_down=W_down,
                    unit_names=units, hscale=1.0),
              Layer("B2", ["abits", "bbits", "prod"], ["rbits"],
                    lambda r: {"rbits": r["abits"] + r["bbits"] - 2.0 * r["prod"]}),
              Layer("B3", ["rbits"], ["out"],
                    lambda r: {"out": (r["rbits"] * pw).sum(-1, keepdim=True)})]
    return Machine("XOR" + ("_lean" if lean else "_orig"), slots, _whole_ab, layers,
                   "out", "u32", meta={"lean": lean, "nbits": nbits})


# =========================================================================== #
# CMP EQ — §574 zero detector (CmpCell / harness cmp_staged)
# =========================================================================== #
def build_cmp_eq():
    """slots: a,b (/2^32) | da,db signed (/2^31) | delta (/2^32) | eqz | lt (sign
    read, written, unread by the EQ readout) | out (EQ flag).
    C2 is the §574 MLP: zd1..3 = SiLU(S·d + S·ε), SiLU(S·d), SiLU(S·d − S·ε),
    W_down = (+1, −2, +1)/k -> eqz.  C3 commits [eqz > 0.5]."""
    W_down = torch.tensor([[1.0 / ZD_K, -2.0 / ZD_K, 1.0 / ZD_K]], dtype=DT)

    def c0(r):
        a, b = r["a"], r["b"]
        return {"da": torch.where(a >= 2.0 ** 31, a - 2.0 ** 32, a),
                "db": torch.where(b >= 2.0 ** 31, b - 2.0 ** 32, b)}

    def hfn(r):
        d = r["delta"]
        return torch.cat([silu(ZD_S * d + ZD_S * ZD_E), silu(ZD_S * d), silu(ZD_S * d - ZD_S * ZD_E)], -1)

    slots = [("a", 1, 2.0 ** -32), ("b", 1, 2.0 ** -32), ("da", 1, 2.0 ** -31), ("db", 1, 2.0 ** -31),
             ("delta", 1, 2.0 ** -32), ("eqz", 1, 1.0), ("lt", 1, 1.0), ("out", 1, 1.0)]
    layers = [Layer("C0", ["a", "b"], ["da", "db"], c0),
              Layer("C1", ["da", "db"], ["delta", "lt"],
                    lambda r: {"delta": r["da"] - r["db"],
                               "lt": ((r["da"] - r["db"]) < 0).to(DT)}),
              Layer("C2", ["delta"], ["eqz"], hfn=hfn, W_down=W_down,
                    unit_names=["zd1", "zd2", "zd3"], hscale=1.0 / (ZD_S * 2.0 ** 32)),
              Layer("C3", ["eqz"], ["out"], lambda r: {"out": ste_step(r["eqz"] - 0.5, 0.1)})]
    return Machine("CMP_EQ", slots, _whole_ab, layers, "out", "flag")


# =========================================================================== #
# VALIDATION — byte-exact vs the DEPLOYED cells/functions (and the wave-2 harness)
# =========================================================================== #
def _with_env(flags, fn):
    old = {k: os.environ.get(k) for k in flags}
    try:
        for k, v in flags.items():
            os.environ[k] = v
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def validate(n=4096, seed=7):
    from examples.clever_fp64_blogspec_alu import AddSubCell, BitExplodeBitwiseCell, CmpCell
    from examples.clever_fp64_whole_runtime import divmod_logsink_batched, mul_direct_halves
    sys.path.insert(0, os.path.join(_REPO, "analysis", "interpretability2"))
    import harness as H2
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    b = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    # adversarial lanes: small divisors, near-multiples, pow2, byte boundaries, equal pairs
    sb = torch.from_numpy(rng.integers(1, 4097, n, dtype=np.int64))
    k = torch.from_numpy(rng.integers(0, 1 << 20, n, dtype=np.int64))
    sa = (k * sb + torch.from_numpy(rng.integers(-1, 2, n, dtype=np.int64))).clamp(0, M32)
    pw2 = torch.tensor([1 << i for i in range(32)], dtype=torch.int64)
    bb = torch.tensor([(1 << (8 * j)) + d for j in range(1, 4) for d in (-1, 0, 1)], dtype=torch.int64)
    A = torch.cat([a, sa, a[:32], a[:9], b[:64]])
    B = torch.cat([b, sb, pw2, bb, b[:64]])                      # last 64: equal pairs
    B = torch.where(B == 0, torch.ones_like(B), B)
    Af, Bf = A.to(DT), B.to(DT)
    res = {}

    m = build_add_ripple()
    res["ADD_ripple"] = int((m.forward(A, B) - AddSubCell()(A.to(DT), B.to(DT), "+")).abs().max())
    res["ADD_ripple_vs_harness"] = int((m.forward(A, B) - H2.add_staged(Af, Bf)["out"]).abs().max())
    m = build_add_whole()
    res["ADD_whole"] = int((m.forward(A, B) - ((A + B) & M32)).abs().max())

    for lean in (False, True):
        flag = {"C4_OPT_MUL_LEAN": "1" if lean else "0"}
        ref = _with_env(flag, lambda: mul_direct_halves(Af, Bf, M32)).round().to(torch.int64)
        m = build_mul_half(lean)
        res[m.name] = int((m.forward(A, B) - ref).abs().max())
        ms = build_mul_school(lean)
        res[ms.name] = int((ms.forward(A, B) - ((A * B) & M32)).abs().max())
        refx = _with_env(flag, lambda: BitExplodeBitwiseCell("XOR")(Af, Bf))
        mx = build_xor(lean)
        res[mx.name] = int((mx.forward(A, B) - refx).abs().max())
        res[mx.name + "_vs_harness"] = int((mx.forward(A, B) - H2.bitwise_staged(Af, Bf, "XOR")["out"]).abs().max())
    res["MUL_half_orig_vs_harness"] = int((build_mul_half(False).forward(A, B) - H2.mul_staged(Af, Bf)["out"]).abs().max())

    for fold in (False, True):
        flag = {"C4_OPT_MAGIC_FOLD": "1" if fold else "0"}
        q, _ = _with_env(flag, lambda: divmod_logsink_batched(Af, Bf))
        m = build_div(fold)
        res[m.name] = int((m.forward(A, B) - q.round().to(torch.int64)).abs().max())
        res[m.name + "_vs_truediv"] = int((m.forward(A, B) - (A // B)).abs().max())
    m = build_cmp_eq()
    res["CMP_EQ"] = int((m.forward(A, B) - CmpCell()(Af, Bf, "EQ")).abs().max())
    res["CMP_EQ_vs_harness"] = int((m.forward(A, B) - H2.cmp_staged(Af, Bf, "EQ")["out"]).abs().max())
    res["n_cases"] = int(A.shape[0])
    return res


if __name__ == "__main__":
    torch.set_num_threads(12)
    r = validate()
    for k, v in r.items():
        print(f"{k:32s} {v}")
