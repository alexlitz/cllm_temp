#!/usr/bin/env python3
"""[fix/spec-verifier-soundness] Copy of analysis/proof_ca_verify/shim/shim_bulkload.py
(branch proof/complete-all-verify).  Change: extract() also accepts the FIXED method
head, which resets the lane first (core.pages.clear(); cells.clear(); self._key[b][:] = []),
and then records resets_state=True: the lemmas below are about the state right after
that reset, which is the fresh state, so for the fixed code the bulkload claim holds on
ANY CAM (the --resume / seed paths included), not only a fresh one.  The --part resume
here is the pre-fix counterexample, kept as is (expected REFUTED on pre-fix copies only;
see soundness_regress/shim_resume.py for the fixed-code regression).

Base case of the shim invariant for the two ways a serial Doom run starts
(Target 3, docs/PROOF_CA_VERIFY.md).

--part bulkload  (expected PROVEN)
    ByteCoherentCAM.bulk_load_pages, AST-extracted from each bytecam version (the loop
    bounds, the window start ``lo``, the ``last`` initialisation/update, the optional
    ``c &= MASK``), evaluated over Z3 integers.  On a FRESH CAM (no cells, no pages):
      L0  structure: the page bytes are all set (loop 1) before any cell is computed
          (loop 2); each computed cell is ``core._compose(c)``; the key index is then
          ``sorted(cells.keys())`` and _dirty = False; nothing else writes cells/pages.
      L1  first nonzero byte x of a page: every window containing x (vendored: c >= 0,
          c <= 2^32-4; fixed: (x-j) mod 2^32, j<4) is one of the loop's cells.
      L2  later nonzero byte x with previous nonzero y (same page, y < x, last = y):
          every window containing x is a loop cell or a window containing y.
      => by induction over the nonzero bytes of a page in increasing order, every cell
         whose window holds a nonzero byte exists and equals _compose(c); every other
         window is all-zero (view 0).  With ``_compose(c) == LE(bytes, c)`` (symbolic
         execution of the real _compose, shim_symexec engine) this is INV + KEYS.
      The boot path (``make``: a fresh CAM + io_write_bytes(DATA_BASE, data)) is the
      empty base state + one write_bytes store: shim_symexec.py.

--part resume  (expected REFUTED: a recorded counterexample, latent)
    run_machine_bc.main(--resume) calls build() -- which already stores the data image
    through io_write_bytes -- and then load_checkpoint -> bulk_load_pages on that
    NON-fresh CAM.  Cells of data-image windows that are all-zero in the checkpoint are
    never rebuilt: the machine then reads the stale data word.  machine_state_digest
    hashes pages only, so the post-resume digest assert cannot see it.  Run on the
    real classes (both bytecam versions) with a 1-byte counterexample, and measured on
    the real Doom data image + the 41.5M-step checkpoint the window verifier starts
    from (stale cells counted).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import pickle
import sys

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C4R = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(C4R, ".."))
VENDOR_BC = os.path.join(C4R, "analysis", "speculation_all", "doom", "vendor", "bytecam.py")
FIXED_BC = os.path.join(C4R, "c4_min", "doom_minparam", "bytecam.py")
MASK = 0xFFFFFFFF
PAGE_BITS = 16
PAGE = 1 << PAGE_BITS


# --------------------------------------------------------------------------- #
# AST extraction
# --------------------------------------------------------------------------- #
def _find(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
    raise SystemExit(f"{name} not found")


def _is_items_loop(s):
    return (isinstance(s, ast.For) and isinstance(s.iter, ast.Call)
            and ast.unparse(s.iter) == "pages.items()")


def extract(path):
    src = open(path).read()
    fn = _find(ast.parse(src), "bulk_load_pages")
    outer = fn.body[-1]
    assert isinstance(outer, ast.For) and ast.unparse(outer.iter) == "range(self.B)", \
        ast.unparse(outer.iter)
    body = outer.body
    loops = [i for i, s in enumerate(body) if _is_items_loop(s)]
    assert len(loops) == 2, loops
    l1, l2 = body[loops[0]], body[loops[1]]
    # L0: loop 1 sets only pages; loop 2 only cells; then key index + dirty flag
    assert [ast.unparse(s) for s in l1.body] == ["core.pages[k] = bytearray(blob)"], \
        [ast.unparse(s) for s in l1.body]
    tail = [ast.unparse(s) for s in body[loops[1] + 1:]]
    assert tail == ["self._key[b][:] = sorted(cells.keys())", "self._dirty[b] = False"], tail
    head = [ast.unparse(s) for s in body[:loops[0]]]
    resets = head == ["core = self.core[b]", "cells = self._map[b]", "core.pages.clear()",
                      "cells.clear()", "self._key[b][:] = []"]
    assert resets or head == ["core = self.core[b]", "cells = self._map[b]"], head
    st = l2.body
    assert ast.unparse(st[0]) == "base = k << PAGE_BITS", ast.unparse(st[0])
    assert isinstance(st[1], ast.Assign) and ast.unparse(st[1].targets[0]) == "last"
    last_init = st[1].value
    loop_o = st[2]
    assert len(st) == 3 and isinstance(loop_o, ast.For) and \
        ast.unparse(loop_o.target) == "o" and ast.unparse(loop_o.iter) == "range(PAGE)"
    assert len(loop_o.body) == 1 and isinstance(loop_o.body[0], ast.If) and \
        ast.unparse(loop_o.body[0].test) == "blob[o]" and not loop_o.body[0].orelse
    ib = loop_o.body[0].body
    assert len(ib) == 3 and ast.unparse(ib[0].targets[0]) == "lo"
    lo_expr = ib[0].value
    inner = ib[1]
    assert isinstance(inner, ast.For) and ast.unparse(inner.target) == "c"
    assert isinstance(inner.iter, ast.Call) and ast.unparse(inner.iter.func) == "range" \
        and len(inner.iter.args) == 2
    r_lo, r_hi = inner.iter.args
    ibody = [ast.unparse(s) for s in inner.body]
    masked = ibody[0] == "c &= MASK"
    assert ibody[masked:] == ["cells[c] = core._compose(c)"], ibody
    assert ast.unparse(ib[2].targets[0]) == "last"
    last_upd = ib[2].value
    # nothing else in the method writes cells / core.pages / _key / _dirty
    writes = [ast.unparse(t) for n in ast.walk(fn) for t in
              (n.targets if isinstance(n, ast.Assign) else
               [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else [])]
    allowed = {"core", "cells", "core.pages[k]", "base", "last", "lo", "c", "cells[c]",
               "self._key[b][:]", "self._dirty[b]"}
    assert set(writes) <= allowed, set(writes) - allowed
    return dict(sha=hashlib.sha256(src.encode()).hexdigest(), resets_state=resets,
                last_init=last_init,
                lo=lo_expr, r_lo=r_lo, r_hi=r_hi, masked=masked, last_upd=last_upd,
                text={k: ast.unparse(v) for k, v in dict(last_init=last_init, lo=lo_expr,
                      r_lo=r_lo, r_hi=r_hi, last_upd=last_upd).items()})


def zev(node, env):
    """evaluate an extracted expression over Z3 Ints (the operators that occur)."""
    if isinstance(node, ast.Constant):
        return z3.IntVal(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -zev(node.operand, env)
    if isinstance(node, ast.BinOp):
        a, b = zev(node.left, env), zev(node.right, env)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.LShift):
            assert z3.is_int_value(z3.simplify(b))
            return a * (2 ** z3.simplify(b).as_long())
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "max":
        xs = [zev(x, env) for x in node.args]
        m = xs[0]
        for x in xs[1:]:
            m = z3.If(x > m, x, m)
        return m
    raise SystemExit(f"unsupported expression {ast.unparse(node)}")


def prove(cs, name, out):
    s = z3.Solver()
    s.add(*cs)
    r = str(s.check())
    out[name] = r
    print(f"  {name}: {r}", flush=True)
    return r == "unsat"


def bulk_lemmas(tag, ex, out):
    k, o, y, j, jp = z3.Ints("k o y j jp")
    env = dict(k=k, o=o, PAGE_BITS=z3.IntVal(PAGE_BITS), MASK=z3.IntVal(MASK))
    base = k * PAGE
    env["base"] = base
    x = base + o
    dom = [k >= 0, k < (1 << 16), o >= 0, o < PAGE, j >= 0, j <= 3]
    key = (lambda c: c % (1 << 32)) if ex["masked"] else (lambda c: c)
    ok = True
    # last update is the nonzero byte's own address
    ok &= prove(dom + [zev(ex["last_upd"], env) != x], f"{tag} L0 last := base+o", out)
    # window cells of x the method must build
    if ex["masked"]:
        want = [True]                                  # full domain: every (x-j) mod 2^32
        c_of = key(x - j)
    else:
        want = [x - j >= 0, x - j <= (1 << 32) - 4]    # no-wrap domain D
        c_of = x - j

    def covered_by_loop(last):
        e = dict(env, last=last)
        lo = zev(ex["lo"], e)
        assert ast.unparse(ex["r_lo"]) == "lo"
        hi = zev(ex["r_hi"], e)                        # exclusive
        # witness c' = x - j  (the loop variable), then key(c') must be the window
        return z3.And(lo <= x - j, x - j < hi, key(x - j) == c_of)

    e0 = dict(env)
    last0 = zev(ex["last_init"], e0)
    ok &= prove(dom + want + [z3.Not(covered_by_loop(last0))],
                f"{tag} L1 first nonzero byte of a page builds every window holding it", out)
    yprev = [y >= base, y < x]
    in_want_y = z3.Or(*[z3.And(c_of == key(y - t), *([y - t >= 0] if not ex["masked"] else []))
                        for t in range(4)])
    ok &= prove(dom + want + yprev + [z3.Not(z3.Or(covered_by_loop(y), in_want_y))],
                f"{tag} L2 later nonzero byte: loop cells + windows of the previous byte", out)
    return ok


def compose_lemma(tag, path, domain, out):
    import shim_symexec as S
    mod, _ = S.load_bytecam(path, tag + "_c")
    S.ST = S.State()
    c = z3.Const("cc", S.BV)
    S.E.pass_ = 2
    S.E.start_run([], [z3.ULE(c, MASK)] + ([z3.ULE(c, (1 << 32) - 4)] if domain == "nowrap" else []))
    S.RELEVANT.clear()
    bc = mod.ByteCells(cells=S.SymCells(), on_new_key=S.on_new_key)
    bc.pages = S.SymPages()
    # every path of _compose
    work, res = [[]], []
    while work:
        f = work.pop()
        S.ST = S.State()
        S.E.start_run(f, [z3.ULE(c, MASK)] + ([z3.ULE(c, (1 << 32) - 4)] if domain == "nowrap" else []))
        try:
            v = bc._compose(S.SymInt(c))
        except S.Dead:
            continue
        for d in range(len(f), len(S.E.vec)):
            t, both = S.E.vec[d]
            if both and t:
                work.append([q for q, _ in S.E.vec[:d]] + [False])
        s = z3.Solver()
        byte_ok = [z3.ULT(S.sel(S.ST.M, (c + q) & MASK), 256) for q in range(4)]
        s.add(*S.E.pc, *byte_ok, S.T(v) != z3.ZeroExt(32, S.LE(S.ST.M, c)))
        res.append(str(s.check()))
    r = "unsat" if res and all(x == "unsat" for x in res) else "sat/unknown"
    out[f"{tag} _compose(c) == LE(bytes c..c+3) ({domain}, {len(res)} paths)"] = r
    print(f"  {tag} _compose == LE ({domain}): {r} over {len(res)} paths", flush=True)
    return r == "unsat"


def part_bulkload():
    out, ok = {}, True
    for tag, path, dom in (("vendored", VENDOR_BC, "nowrap"), ("fixed", FIXED_BC, "full")):
        ex = extract(path)
        out[f"{tag} extracted"] = dict(sha=ex["sha"], masked=ex["masked"],
                                       resets_state=ex["resets_state"], **ex["text"])
        resets_all = out.setdefault("_resets", [])
        resets_all.append((tag, ex["resets_state"]))
        print(tag, ex["text"], "masked" if ex["masked"] else "", flush=True)
        ok &= bulk_lemmas(tag, ex, out)
        ok &= compose_lemma(tag, path, dom, out)
        # negative control: the window start raised by one must leave a window unbuilt
        mut = dict(ex, lo=ast.parse(ast.unparse(ex["lo"]).replace("o - 3", "o - 2"),
                                    mode="eval").body)
        o2 = {}
        bulk_lemmas(tag + " MUTANT(o-2)", mut, o2)
        out.update(o2)
        ok &= any(v == "sat" for v in o2.values())
    json.dump(out, open(os.path.join(HERE, "results_shim_bulkload.json"), "w"), indent=1)
    if ok:
        rs = out["_resets"]
        print(f"PROOF_RESULT: PROVEN bulk_load_pages (AST-extracted, both bytecam versions; "
              f"resets lane state first: {rs} -> the claim holds on ANY CAM for those) on a "
              "FRESH (or reset) CAM builds exactly a cell == LE(bytes) for every window holding a nonzero "
              "byte (vendored: windows c in [0,2^32-4]; fixed: every window mod 2^32), key "
              "index = sorted cells, dirty False; _compose == LE by symbolic execution")
        return 0
    print("PROOF_RESULT: REFUTED see results_shim_bulkload.json")
    return 1


# --------------------------------------------------------------------------- #
def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def part_resume(real=True):
    import torch
    sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
    out = {}
    stale_any = False
    for tag, path in (("vendored", VENDOR_BC), ("fixed", FIXED_BC)):
        bc = _load(path, f"bytecam_{tag}")
        CAM, _VM = bc.make_machine_classes()

        def read(cam, q):
            return int(cam.read(torch.tensor([float(q)], dtype=torch.float64))[0].item())

        # (1) minimal: data byte 7 at DATA_BASE, checkpoint has that byte 0, another nonzero
        cam = CAM(1, "cpu", torch.float64)
        cam.io_write_bytes(0x10000, b"\x07")                    # build(): data image
        page = bytearray(PAGE)
        page[0x10] = 1
        cam.bulk_load_pages({1: bytes(page)})                   # load_checkpoint()
        got, flat = read(cam, 0x10000), cam.core[0]._compose(0x10000)
        snap_ok = cam.core[0].snapshot_nonzero() == {1: bytes(page)}
        out[f"{tag} minimal"] = dict(read_0x10000=got, LE_bytes=flat,
                                     page_snapshot_equals_checkpoint=snap_ok)
        print(f"  {tag}: resume cex read(0x10000)={got} LE(bytes)={flat} "
              f"snapshot==checkpoint {snap_ok}", flush=True)
        stale_any |= got != flat
        # (2) the real Doom data image + the window verifier's 41.5M checkpoint
        if real:
            sys.path.insert(0, os.path.join(C4R, "analysis", "speculation_all", "doom", "vendor"))
            pkl = ("/home/alexlitz/Documents/misc/c4_release/c4_release/c4_min/"
                   "doom_nameeq_work/_doom_bytecode.pkl")
            ckp = "/home/alexlitz/c4_runs/speculation_doom/start.ckpt"
            if os.path.exists(pkl) and os.path.exists(ckp):
                data = pickle.load(open(pkl, "rb"))["data"]
                ck = pickle.load(open(ckp, "rb"))
                cam = CAM(1, "cpu", torch.float64)
                cam.io_write_bytes(0x10000, bytes(data))
                cam.bulk_load_pages(ck["pages"])
                core = cam.core[0]
                stale = [c for c, v in cam._map[0].items() if v != core._compose(c)]
                snap_ok = core.snapshot_nonzero() == {k: bytes(v) for k, v in ck["pages"].items()}
                out[f"{tag} doom data + start.ckpt (41.5M)"] = dict(
                    data_bytes=len(data), ckpt_pages=len(ck["pages"]), stale_cells=len(stale),
                    first_stale=[hex(c) for c in sorted(stale)[:8]],
                    page_snapshot_equals_checkpoint=snap_ok)
                print(f"  {tag}: real data+ckpt: {len(stale)} stale cells "
                      f"{[hex(c) for c in sorted(stale)[:4]]}; snapshot==ckpt {snap_ok}",
                      flush=True)
    json.dump(out, open(os.path.join(HERE, "results_shim_resume.json"), "w"), indent=1)
    if stale_any:
        print("PROOF_RESULT: REFUTED (expected) bulk_load_pages on the non-fresh CAM of the "
              "--resume path (build() stores the data image first) keeps stale cells: "
              f"{json.dumps(out)}")
        return 1
    print("PROOF_RESULT: INCONCLUSIVE no stale cell produced (unexpected)")
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["bulkload", "resume"])
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args()
    return part_bulkload() if a.part == "bulkload" else part_resume(not a.no_real)


if __name__ == "__main__":
    raise SystemExit(main())
