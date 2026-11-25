#!/usr/bin/env python3
r"""unitwise05b.py — train the 0.5B v4 construction UNIT BY UNIT from random weights.

*[draft — AI-written, pending review]*

Rung 2 of TRAIN_BYTEEXACT_FROM_RANDOM.md trained the whole 0.5B end to end and stopped at
0/77.  This is the unit-wise alternative: every FFN unit (one SwiGLU hidden neuron: its
gate row, up row and down column, restricted to the construction's sparsity) is trained
from w = sinh(u), u ~ N(0, 1) on its OWN local data, then snapped to the construction's
value codebook, checked, refit (CEGIS), and finally all trained units are composed into
one model that is gated like any other build.

Local data ("domain") of a unit = every distinct value of its READ lanes (the union of
its gate and up columns) observed at the MLP input of its layer, collected by a
teacher-forced pass of the canonical v4 weights (3528187f, the lean CSR runner) over the
DOMAIN programs.  The domain programs are disjoint from every gate program: random ALU /
straight-line / loop programs (rung2_data generators, own RNG stream) plus the 1,096
corpus minus the corpus-88 sample.  The gate programs (corpus-88, the 34-program divmod
gate, the 28-program no-divide gate) are never used for training.

Exactness criterion of a unit (its local checker): on every point of its domain the fp32
contribution d_c * silu(g . x) * (u . x) of the trained unit equals the canonical unit's
contribution BIT FOR BIT on every lane c it writes (dot products summed in one fixed
order for both).  Bit-equal contributions on the reachable inputs make the composed
model's forward identical to the canonical forward on those inputs (the down-proj sums
the same addends) — the composed gate then tests whether the observed domain covered the
inputs the gate programs reach.

Stages:  collect   -> ~/c4_runs/train_followups/u05b/domain_L{L}.npz
         train     -> per layer, results/u05b/layer{L}.json + trained values
         compose   -> a sparse npz in the package format (new sha), never the package
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
HERE = Path(__file__).resolve().parent
C4R = HERE.parents[1]
sys.path.insert(0, str(C4R))
sys.path.insert(0, str(C4R / "tests"))
sys.path.insert(0, str(C4R / "c4_min" / "train_from_random"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = Path(os.environ.get("U05B_OUT", str(Path.home() / "c4_runs" / "train_followups" / "u05b")))
RES = HERE / "results" / "u05b"
V4_NPZ = Path(os.environ.get("V4_NPZ", str(Path.home() / "c4_runs" / "v4_divide" / "v3v4b.sparse.npz")))
V4_SHA = "3528187f2ef599ed274b83c3bb29d62e9541846d2547d28eb2d19ce73574a2f1"
D, NL, FF = 896, 24, 4864
CAP = 4096          # max distinct read-vectors kept per read-set group (first-seen order)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------- #
# the canonical FFN units, from the sparse export                              #
# --------------------------------------------------------------------------- #
def load_npz(path=V4_NPZ):
    z = np.load(path)
    info = json.loads(bytes(z["meta"]).decode())
    return z, info


def coo(z, info, key):
    m = info["tensors"][key]
    idx = z[f"i{m['slot']}"]
    ncol = m["shape"][1]
    return idx // ncol, idx % ncol, z[f"v{m['slot']}"].astype(np.float32)


def layer_units(z, info, L):
    """Per unit u: gate (cols, vals), up (cols, vals), down (rows, vals).  Units = hidden
    rows with a non-zero gate, up and down entry (the others never contribute)."""
    p = f"model.layers.{L}.mlp."
    gr, gc, gv = coo(z, info, p + "gate_proj.weight")
    ur, uc, uv = coo(z, info, p + "up_proj.weight")
    dr, dc, dv = coo(z, info, p + "down_proj.weight")
    units = np.intersect1d(np.intersect1d(np.unique(gr), np.unique(ur)), np.unique(dc))
    out = {}
    for name, (r, c, v) in (("g", (gr, gc, gv)), ("u", (ur, uc, uv))):
        o = np.argsort(r, kind="stable")
        r, c, v = r[o], c[o], v[o]
        st = np.searchsorted(r, units); en = np.searchsorted(r, units, side="right")
        out[name] = [(c[a:b], v[a:b]) for a, b in zip(st, en)]
    o = np.argsort(dc, kind="stable")
    dr2, dc2, dv2 = dr[o], dc[o], dv[o]
    st = np.searchsorted(dc2, units); en = np.searchsorted(dc2, units, side="right")
    out["d"] = [(dr2[a:b], dv2[a:b]) for a, b in zip(st, en)]
    return units, out


def read_groups(W):
    """Group units by their read-column set (union of gate and up columns)."""
    groups = {}
    for i, ((gc, _), (uc, _)) in enumerate(zip(W["g"], W["u"])):
        cols = tuple(sorted(set(gc.tolist()) | set(uc.tolist())))
        groups.setdefault(cols, []).append(i)
    return groups


# --------------------------------------------------------------------------- #
# domain programs (disjoint from every gate program)                           #
# --------------------------------------------------------------------------- #
def domain_programs(n_random=300, n_corpus=160, seed=7, max_tokens=2500):
    from c4_min import fast_qwen05b as FQ
    A, V = FQ.load_A()
    # rung2_data.py imports the v2 worktree; its generators (alu_prog / straight_prog /
    # loop_prog) are re-implemented here on this tree's ISA, own RNG stream
    isa = A.isa
    ALU = ["ADD", "SUB", "MUL", "DIV", "MOD", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT",
           "LE", "GE", "SHL", "SHR"]
    rng = np.random.default_rng(seed)

    def u32():
        k = rng.integers(0, 4)
        return int([rng.integers(0, 1 << 32), rng.integers(0, 256), rng.integers(0, 1 << 16),
                    (1 << 32) - rng.integers(1, 256)][k])

    def alu_prog():
        op = ALU[rng.integers(len(ALU))]
        a, b = u32(), u32()
        if op in ("SHL", "SHR"):
            b = int(rng.integers(0, 40))
        return isa.assemble([("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)])

    def straight_prog():
        ins = [("IMM", u32())]
        for _ in range(rng.integers(1, 8)):
            k = rng.integers(0, 6)
            if k <= 2:
                op = ALU[rng.integers(len(ALU))]
                b = u32() if op not in ("SHL", "SHR") else int(rng.integers(0, 40))
                ins += [("PSH", 0), ("IMM", b), (op, 0)]
            elif k == 3:
                addr = 0x10000 + 4 * int(rng.integers(0, 64))
                ins += [("IMM", addr), ("PSH", 0), ("IMM", u32()), ("SI", 0), ("IMM", addr), ("LI", 0)]
            elif k == 4:
                ins += [("ENT", int(rng.integers(0, 4))),
                        ("LEA", int(rng.integers(-4, 4)) & 0xFFFFFFFF), ("ADJ", int(rng.integers(0, 4)))]
            else:
                ins += [("NOP", 0)]
        ins.append(("HALT", 0))
        return isa.assemble(ins)

    def loop_prog(n):
        step = int(rng.integers(1, 4))
        return isa.assemble([("IMM", n * step), ("PSH", 0), ("IMM", step), ("SUB", 0),
                             ("BNZ", 1), ("HALT", 0)])

    progs = []
    while len(progs) < n_random:
        r = rng.random()
        code = alu_prog() if r < 0.45 else (straight_prog() if r < 0.95 else
                                           loop_prog(int(rng.integers(5, 40))))
        progs.append(("rand", code))
    # 1,096 corpus minus the corpus-88 sample (the gate)
    g88 = {str(e["id"]) for e in FQ.entries_for(V, "corpus88", A)}
    gate_codes = {repr(list(e["code"])) for e in FQ.entries_for(V, "corpus88", A)}
    cor = [e for e in FQ.entries_for(V, "corpus1096", A) if str(e["id"]) not in g88]
    crng = np.random.default_rng(seed + 1)
    crng.shuffle(cor)
    nc = 0
    for e in cor:
        if nc >= n_corpus:
            break
        if repr(list(e["code"])) in gate_codes:
            continue
        progs.append((f"c{e['id']}", e["code"]))
        nc += 1
    seqs = []
    for name, code in progs:
        prompt, expected, ref = FQ.draft(A, V, code, 4000)
        if ref["status"] != "halted":
            continue
        s = list(map(int, prompt)) + list(map(int, expected))
        if len(s) > max_tokens:
            continue
        seqs.append((name, s))
    return seqs, A, V


# --------------------------------------------------------------------------- #
# collect: teacher-forced pass, MLP inputs per layer, dedup per read group     #
# --------------------------------------------------------------------------- #
class Recorder:
    def __init__(self, groups_per_layer):
        self.G = groups_per_layer                      # L -> list of (cols tuple)
        self.rows = {L: [None] * len(g) for L, g in groups_per_layer.items()}
        self.keys = {L: [None] * len(g) for L, g in groups_per_layer.items()}
        self.seen = {L: [0] * len(g) for L, g in groups_per_layer.items()}

    def add(self, L, h):
        h = h.numpy()
        for gi, cols in enumerate(self.G[L]):
            x = np.ascontiguousarray(h[:, list(cols)])
            self.seen[L][gi] += x.shape[0]
            cur = self.rows[L][gi]
            if cur is not None and cur.shape[0] >= CAP:
                continue
            allx = x if cur is None else np.concatenate([cur, x])
            v = allx.view(np.dtype((np.void, allx.dtype.itemsize * allx.shape[1])))[:, 0]
            _, first = np.unique(v, return_index=True)
            first.sort()
            self.rows[L][gi] = allx[first[:CAP]]


def collect(args):
    from c4_min import fast_qwen05b as FQ
    z, info = load_npz()
    assert info["state_dict_sha256"] == V4_SHA, info["state_dict_sha256"]
    groups = {}
    for L in range(NL):
        units, W = layer_units(z, info, L)
        groups[L] = list(read_groups(W))
    rec = Recorder(groups)
    vm = FQ.LeanVM(npz=V4_NPZ, device="cpu", linear="csr")
    seqs, A, V = domain_programs(args.n_random, args.n_corpus)
    log(f"domain programs: {len(seqs)}, tokens {sum(len(s) for _, s in seqs)}")
    orig_rms = vm.rms
    state = {"L": None}

    # hook: the MLP input is rms(x, ln2) — wrap rms and identify the ln2 call by weight
    ln2 = {id(ly["ln2"]): L for L, ly in enumerate(vm.layers)}

    def rms(x, w):
        h = orig_rms(x, w)
        L = ln2.get(id(w))
        if L is not None:
            rec.add(L, h)
        return h
    vm.rms = rms
    t0 = time.time()
    for i, (name, s) in enumerate(seqs):
        vm.reset(1, cap=len(s) + 8)
        vm.forward([s[:-1]])
        if i % 20 == 0:
            log(f"  {i}/{len(seqs)} {name} len {len(s)} ({time.time()-t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for L in range(NL):
        arrs = {}
        for gi, cols in enumerate(groups[L]):
            arrs[f"c{gi}"] = np.asarray(cols, dtype=np.int64)
            arrs[f"x{gi}"] = rec.rows[L][gi] if rec.rows[L][gi] is not None else np.zeros((0, len(cols)), np.float32)
        np.savez_compressed(OUT / f"domain_L{L}.npz", **arrs)
        sz = [rec.rows[L][gi].shape[0] for gi in range(len(groups[L]))]
        stats[L] = dict(groups=len(groups[L]), domain_rows_total=int(sum(sz)),
                        groups_at_cap=int(sum(s >= CAP for s in sz)), max_rows=int(max(sz)))
        log(f"L{L}: {stats[L]}")
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(dict(programs=[n for n, _ in seqs], tokens=sum(len(s) for _, s in seqs),
                   cap=CAP, layers=stats, npz_sha=info["state_dict_sha256"],
                   seconds=time.time() - t0), open(RES / "collect.json", "w"), indent=1)


def augment(args):
    """CEGIS from a proof counterexample: run the canonical teacher on the given programs
    (OP:a:b -> IMM a; PSH; IMM b; OP; HALT) and append every new distinct read vector to
    every read group's domain (the cap does not apply to counterexample rows)."""
    from c4_min import fast_qwen05b as FQ
    z, info = load_npz()
    assert info["state_dict_sha256"] == V4_SHA
    A, V = FQ.load_A()
    vm = FQ.LeanVM(npz=V4_NPZ, device="cpu", linear="csr")
    seqs = []
    for spec in args.progs.split(","):
        op, a, b = spec.split(":")
        code = A.isa.assemble([("IMM", int(a)), ("PSH", 0), ("IMM", int(b)), (op, 0), ("HALT", 0)])
        prompt, expected, ref = FQ.draft(A, V, code, 100)
        seqs.append((spec, list(map(int, prompt)) + list(map(int, expected))))
    hs = {L: [] for L in range(NL)}
    ln2 = {id(ly["ln2"]): L for L, ly in enumerate(vm.layers)}
    orig = vm.rms

    def rms(x, w):
        h = orig(x, w)
        L = ln2.get(id(w))
        if L is not None:
            hs[L].append(h.numpy().copy())
        return h
    vm.rms = rms
    for name, s in seqs:
        vm.reset(1, cap=len(s) + 8)
        vm.forward([s[:-1]])
    added = {}
    for L in range(NL):
        dz = dict(np.load(OUT / f"domain_L{L}.npz"))
        H = np.concatenate(hs[L])
        n_add = 0
        for k in [k for k in dz if k.startswith("c")]:
            gi = k[1:]
            cols = dz[k]
            x = np.ascontiguousarray(H[:, cols])
            cur = dz[f"x{gi}"]
            allx = np.concatenate([cur, x])
            v = allx.view(np.dtype((np.void, allx.dtype.itemsize * allx.shape[1])))[:, 0]
            _, first = np.unique(v, return_index=True)
            first.sort()
            new = allx[first]
            n_add += new.shape[0] - cur.shape[0]
            dz[f"x{gi}"] = new
        np.savez_compressed(OUT / f"domain_L{L}.npz", **dz)
        added[L] = int(n_add)
    log(f"augment {args.progs}: rows added per layer {added}")
    RES.mkdir(parents=True, exist_ok=True)
    rec = json.load(open(RES / "augment.json")) if (RES / "augment.json").exists() else []
    rec.append(dict(progs=args.progs, rows_added=added))
    json.dump(rec, open(RES / "augment.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["collect", "augment"], required=True)
    ap.add_argument("--progs", default="")
    ap.add_argument("--n-random", type=int, default=300)
    ap.add_argument("--n-corpus", type=int, default=160)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    {"collect": collect, "augment": augment}[args.stage](args)
