#!/usr/bin/env python3
"""C3 (seam memory) soundness, split into two machine-checked parts.

Part A (the real tier2_core._lookup code object on symbolic torch, symbolic T, Q, B):
  A1  a table row t with ok[t,b] and a[t,b] == q[r,b]          ->  hit[r,b]
  A2  no such row                                               ->  not hit[r,b]
  A3  t0 = the LAST such row                                    ->  val[r,b] == v[t0,b]
Part B (the loop-body core of tier2_core.seam_memory_equal, AST-extracted from the real
source, fail-closed, with every _lookup call replaced by a STUB whose only properties
are A1 + "hit -> the value is v at the last matching row" -- i.e. exactly what Part A
proves of the real _lookup, so the replacement is sound):
  if the core accepts lane b then, for every address q >= 0,
     F_b(q) = latest active log value at q, else latest base value at q, else 0
  equals
     G_b(q) = latest next-table value at q, else 0.
Six cases {log hit, base-only hit, no hit} x {next hit, none}.
Not covered: the padding trim before the core (rows packed at the front by
SegmentPack.finalize; the trim keeps the selected lanes' maximal real row count).
"""
import ast
import hashlib
import inspect
import json
import os
import sys
import textwrap
import time
import types

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPEC = os.path.join(ROOT, "analysis", "specdecode")
sys.path.insert(0, SPEC)
sys.path.insert(0, HERE)
import symtorch as st  # noqa: E402

SLICE_STMTS = {"ix = sel_idx[c0:c0 + step]",
               "la_, lv_, lk_ = (la[:, ix], lv[:, ix], lact[:, ix])",
               "ba_, bv_, na_, nv_ = (ba[:, ix], bv[:, ix], na[:, ix], nv[:, ix])"}
TMO = int(os.environ.get("C3_TIMEOUT_MS", "600000"))


def check(name, facts, goal, sizes_for_vacuity):
    s = z3.Solver()
    s.set("timeout", TMO)
    s.add(*facts)
    s.add(z3.Not(goal))
    t0 = time.time()
    r = str(s.check())
    v = z3.Solver()
    v.set("timeout", 120000)
    v.add(*facts, *sizes_for_vacuity)
    vac = str(v.check())
    row = dict(obligation=name, result=r, premises_sat_at_small_size=vac,
               s=round(time.time() - t0, 2))
    print(json.dumps(row), flush=True)
    return row


def part_a():
    import tier2_core as T2
    g = dict(T2.__dict__)
    g["torch"] = st
    lk = T2._lookup
    LK = types.FunctionType(lk.__code__, g, lk.__name__, lk.__defaults__, lk.__closure__)
    st.AXIOMS.clear(), st.ARGMAX3.clear()
    st.SKOLEM = False
    Tz, Qz, Bz = z3.Ints("T Q B")
    st.PATH[:] = [Tz >= 1, Qz >= 1, Bz >= 1]
    Td, Qd, Bd = st.Dim(Tz), st.Dim(Qz), st.Dim(Bz)
    I, Bo = z3.IntSort(), z3.BoolSort()
    A, V = z3.Function("ta", I, I, I), z3.Function("tv", I, I, I)
    OK, Qf = z3.Function("tok", I, I, Bo), z3.Function("q", I, I, I)
    val, hit = LK(st.T((Td, Bd), lambda t, b: A(t, b), "int"),
                  st.T((Td, Bd), lambda t, b: V(t, b), "int"),
                  st.T((Td, Bd), lambda t, b: OK(t, b), "bool"),
                  st.T((Qd, Bd), lambda r, b: Qf(r, b), "int"))
    r0, b0, t0, x = z3.Ints("r0 b0 t0 x")
    m = lambda t: z3.And(OK(t, b0), A(t, b0) == Qf(r0, b0))  # noqa: E731
    base = st.PATH + [r0 >= 0, r0 < Qz, b0 >= 0, b0 < Bz] + st.AXIOMS
    hints = []
    for AM, f, n, Q, B in st.ARGMAX3:
        a = AM(r0, b0)
        hints += [a >= 0, a < st.E(n)]
        for t in (st.E(n) - 1 - t0,):
            hints += [z3.Implies(z3.And(t >= 0, t < st.E(n)), f(r0, t, b0) <= f(r0, a, b0)),
                      z3.Implies(z3.And(t >= 0, t < a), f(r0, t, b0) < f(r0, a, b0))]
        hints.append(z3.Implies(z3.And(st.E(n) - 1 - a > t0, st.E(n) - 1 - a < Tz),
                                z3.Not(m(st.E(n) - 1 - a))))
    small = [Tz == 2, Qz == 1, Bz == 1]
    res = [check("A1 match -> hit", base + [t0 >= 0, t0 < Tz, m(t0)], hit.fn(r0, b0), small),
           check("A2 no match -> no hit",
                 base + [z3.ForAll([x], z3.Implies(z3.And(x >= 0, x < Tz), z3.Not(m(x))))],
                 z3.Not(hit.fn(r0, b0)), small),
           check("A3 last match -> its value", base + hints + [
               t0 >= 0, t0 < Tz, m(t0),
               z3.ForAll([x], z3.Implies(z3.And(x > t0, x < Tz), z3.Not(m(x))))],
               val.fn(r0, b0) == V(t0, b0), small)]
    return res


def extract_core():
    import tier2_core as T2
    src = textwrap.dedent(inspect.getsource(T2.seam_memory_equal))
    fn = ast.parse(src).body[0]
    loops = [n for n in fn.body if isinstance(n, ast.For)]
    assert len(loops) == 1, "expected one chunk loop"
    core, result, seen = [], None, set()
    for stmt in loops[0].body:
        u = ast.unparse(stmt)
        if u in SLICE_STMTS:
            seen.add(u)
            continue
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "out[ix]":
            result = ast.unparse(stmt.value)
            continue
        if not isinstance(stmt, ast.Assign):
            raise SystemExit(f"fail-closed: unexpected statement {u}")
        core.append(u)
    assert result == "e1 & e2 & e3", result
    assert seen == SLICE_STMTS, seen
    return core, result, hashlib.sha256(src.encode()).hexdigest()[:16]


STUBS = []


def lookup_stub(tab_a, tab_v, tab_ok, q):
    """Spec of _lookup (proved of the real code in Part A): fresh hit/value functions
    with  match -> hit  and  hit -> value = tab_v at the LAST matching row L."""
    I, Bo = z3.IntSort(), z3.BoolSort()
    k = len(STUBS)
    H = z3.Function(f"hit{k}", I, I, Bo)
    Vv = z3.Function(f"val{k}", I, I, I)
    L = z3.Function(f"last{k}", I, I, I)
    Tn, Qn, Bn = st.E(tab_a.shape[0]), st.E(q.shape[0]), st.E(q.shape[1])
    r, b, t = z3.Ints(f"r{k} b{k} t{k}")
    mt = lambda rr, tt, bb: z3.And(tab_ok.fn(tt, bb), tab_a.fn(tt, bb) == q.fn(rr, bb))  # noqa: E731
    rng = z3.And(r >= 0, r < Qn, b >= 0, b < Bn)
    st.AXIOMS.append(z3.ForAll([r, b, t], z3.Implies(z3.And(rng, t >= 0, t < Tn, mt(r, t, b)),
                                                      H(r, b))))
    st.AXIOMS.append(z3.ForAll([r, b], z3.Implies(z3.And(rng, H(r, b)), z3.And(
        L(r, b) >= 0, L(r, b) < Tn, mt(r, L(r, b), b), Vv(r, b) == tab_v.fn(L(r, b), b),
        z3.ForAll([t], z3.Implies(z3.And(t > L(r, b), t < Tn), z3.Not(mt(r, t, b))))))))
    STUBS.append((H, Vv, L, mt, Tn, Qn, tab_v.fn))
    return (st.T(q.shape, lambda rr, bb: Vv(rr, bb), "int"),
            st.T(q.shape, lambda rr, bb: H(rr, bb), "bool"))


def part_b(mutant=False):
    core, result, sh = extract_core()
    if mutant:                      # negative control: drop e3 (next-table addresses)
        result = "e1 & e2"
    import tier2_core as T2
    st.AXIOMS.clear(), st.ALLS.clear(), st.ANYS.clear()
    STUBS.clear()
    st.SKOLEM = False
    Kz, Mz, Nz, Bz = z3.Ints("K M N B")
    K, M, N, B = (st.Dim(x) for x in (Kz, Mz, Nz, Bz))
    st.PATH[:] = [Kz >= 1, Mz >= 1, Nz >= 1, Bz >= 1]
    I, Bo = z3.IntSort(), z3.BoolSort()
    F = {nm: z3.Function(nm, I, I, Bo if nm == "lk" else I)
         for nm in ("la", "lv", "lk", "ba", "bv", "na", "nv")}
    shp = dict(la=(K, B), lv=(K, B), lk=(K, B), ba=(M, B), bv=(M, B), na=(N, B), nv=(N, B))
    ns = dict(T2.__dict__)
    ns["torch"] = st
    ns["_lookup"] = lookup_stub
    for nm, f in F.items():
        ns[nm + "_"] = st.T(shp[nm], (lambda f: lambda *ix: f(*ix))(f),
                            "bool" if nm == "lk" else "int")
    for line in core:
        exec(compile(line, "<seam core>", "exec"), ns)
    acc = eval(result, ns)
    la, lv, lk, ba, bv, na, nv = (F[k] for k in ("la", "lv", "lk", "ba", "bv", "na", "nv"))
    b0, q0, i0, m0, n0, x = z3.Ints("b0 q0 i0 m0 n0 x")
    lm = lambda i: z3.And(lk(i, b0), la(i, b0) == q0)          # noqa: E731
    bm = lambda m: ba(m, b0) == q0                             # noqa: E731
    nm_ = lambda n: na(n, b0) == q0                            # noqa: E731
    base = st.PATH + [b0 >= 0, b0 < Bz, q0 >= 0, acc.fn(b0)] + st.AXIOMS
    FC = {
        "log_hit": ([i0 >= 0, i0 < Kz, lm(i0),
                     z3.ForAll([x], z3.Implies(z3.And(x > i0, x < Kz), z3.Not(lm(x))))],
                    lv(i0, b0)),
        "base_hit": ([z3.ForAll([x], z3.Implies(z3.And(x >= 0, x < Kz), z3.Not(lm(x)))),
                      m0 >= 0, m0 < Mz, bm(m0),
                      z3.ForAll([x], z3.Implies(z3.And(x > m0, x < Mz), z3.Not(bm(x))))],
                     bv(m0, b0)),
        "no_hit": ([z3.ForAll([x], z3.Implies(z3.And(x >= 0, x < Kz), z3.Not(lm(x)))),
                    z3.ForAll([x], z3.Implies(z3.And(x >= 0, x < Mz), z3.Not(bm(x))))],
                   z3.IntVal(0)),
    }
    GC = {
        "next_hit": ([n0 >= 0, n0 < Nz, nm_(n0),
                      z3.ForAll([x], z3.Implies(z3.And(x > n0, x < Nz), z3.Not(nm_(x))))],
                     nv(n0, b0)),
        "next_none": ([z3.ForAll([x], z3.Implies(z3.And(x >= 0, x < Nz), z3.Not(nm_(x))))],
                      z3.IntVal(0)),
    }
    rows = [i0, m0, n0]
    hints = []
    for f, n in st.ALLS:      # valid instances "all_i f(i) -> f(r)" at the witness rows
        iv = z3.FreshInt("alli")
        allx = z3.ForAll([iv], z3.Implies(z3.And(iv >= 0, iv < st.E(n)), f(iv, b0)))
        for r in rows:
            hints.append(z3.Implies(z3.And(allx, r >= 0, r < st.E(n)), f(r, b0)))
    for H, Vv, L, mt, Tn, Qn, tv in STUBS:         # stub-axiom instances at the witness rows
        for r in rows:
            Lr = L(r, b0)
            rr = z3.And(r >= 0, r < Qn)
            hints.append(z3.Implies(z3.And(rr, H(r, b0)), z3.And(
                Lr >= 0, Lr < Tn, mt(r, Lr, b0), Vv(r, b0) == tv(Lr, b0))))
            for t in rows:
                hints.append(z3.Implies(z3.And(rr, t >= 0, t < Tn, mt(r, t, b0)), H(r, b0)))
                hints.append(z3.Implies(z3.And(rr, H(r, b0), t > Lr, t < Tn),
                                        z3.Not(mt(r, t, b0))))
    terms = rows + [L(r, b0) for (_H, _V, L, _m, _T, _Q, _t) in STUBS for r in rows]
    res = []
    small = [Kz == 2, Mz == 2, Nz == 2, Bz == 1]
    for fk, (fp, fv) in FC.items():
        for gk, (gp, gv) in GC.items():
            if mutant and (fk, gk) != ("no_hit", "next_hit"):
                continue
            inst = [z3.substitute_vars(p.body(), t) for p in fp + gp if z3.is_quantifier(p)
                    for t in terms]                 # instances of THIS case's premises
            res.append(check(f"B {fk}/{gk}: accept -> F(q) == G(q)",
                             base + hints + fp + gp + inst, fv == gv, small))
    return res, sh, core


def main():
    t0 = time.time()
    ra = part_a()
    rb, sh, core = part_b()
    res = ra + rb
    neg, _, _ = part_b(mutant=True)
    print("negative control (core without e3):", neg[0]["result"], flush=True)
    ok = all(r["result"] == "unsat" and r["premises_sat_at_small_size"] == "sat" for r in res) \
        and neg[0]["result"] == "sat"
    json.dump(dict(seam_memory_equal_sha16=sh, core=core, obligations=res,
                   negative_control_without_e3=neg, wall_s=time.time() - t0),
              open(os.path.join(HERE, "results_c3_sym2.json"), "w"), indent=1)
    if ok:
        print(f"PROOF_RESULT: PROVEN C3: real _lookup (symbolic T,Q,B) = last-matching-row lookup "
              f"(A1-A3), and the AST-extracted seam_memory_equal core (sha {sh}) with that "
              f"lookup: for all K,M,N,B>=1, acceptance of lane b implies lane memory == next "
              f"checkpoint memory at every address q>=0 (6 cases); premises satisfiable; a core "
              f"without e3 is refuted (negative control)")
        return 0
    bad = [r for r in res if r["result"] != "unsat" or r["premises_sat_at_small_size"] != "sat"]
    print(f"PROOF_RESULT: INCONCLUSIVE {bad}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
