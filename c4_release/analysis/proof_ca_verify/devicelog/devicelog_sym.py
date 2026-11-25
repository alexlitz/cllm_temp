#!/usr/bin/env python3
"""Per-lane memory of the tier-2 lanes, for UNBOUNDED segment length and lane count.

Code under proof (executed, not retyped): the method code objects of
  analysis/specdecode/tier2_core.py   DeviceLog      (llmvm-fp64 lanes)
  analysis/specdecode/tier2_fp32.py   HalfDeviceLog  (llmvm-fp32 lanes)
re-bound to a symbolic torch subset (symtorch.py) so that every tensor is a Z3 term with
SYMBOLIC sizes K (log rows = steps per segment), B (lanes), M (base-table rows).

Claims, each proved with Z3 for all K >= 1, B >= 1, M >= 1 (case split M = 1 / M >= 2,
which the code's max(1, M) branches on), all lanes b, all row contents:
  R  reset(baddr, bval): every log row inactive, wcount = 0, base = the given tables.
  W  write(a, v, act) with wcount = j (any j >= 0): row j of every lane b becomes
     (a[b], v[b], act[b] > 0.5); every other row and the base are unchanged; wcount = j+1.
     (j >= K: no row changes -- the write is dropped.)  Hence by induction on the number
     of writes n <= K: rows i < n hold write i of THAT lane, rows >= n are inactive.
  I  the invariant "rows i >= j inactive, rows i < j = history" is preserved by write.
  L  read(q) at lane b, when rows >= j are inactive (0 <= j <= K):
       = val[i0, b]  for the LATEST active row i0 < j with addr[i0, b] == q[b];
       else bval[m0, b] for the last base row m0 with baddr[m0, b] == q[b];  else 0.
     Every term mentions lane b's column only: no cross-lane read.
For fp32 the address is the opaque key _key(hi, lo) (the same function on stored rows and
queries) and the value is the (hi, lo) pair.
Assumption (torch, documented): argmax returns the index of the FIRST maximal value.
Not covered here: the id(q)-keyed read memo (memo_ids.py) and the machine datapath.
"""
import hashlib
import json
import os
import sys
import time
import types

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SPEC = os.path.join(ROOT, "analysis", "specdecode")
sys.path.insert(0, SPEC)
sys.path.insert(0, HERE)
import symtorch as st  # noqa: E402

I, Rl, Bo = z3.IntSort(), z3.RealSort(), z3.BoolSort()


def rebind(cls, extra=None):
    """A copy of ``cls`` whose methods are the SAME code objects with ``torch`` (and the
    given module constants) bound to symtorch."""
    ns = {}
    for name, obj in cls.__dict__.items():
        f = obj.__func__ if isinstance(obj, staticmethod) else obj
        if isinstance(f, types.FunctionType):
            g = dict(f.__globals__)
            g["torch"] = st
            g.update(extra or {})
            nf = types.FunctionType(f.__code__, g, f.__name__, f.__defaults__, f.__closure__)
            ns[name] = staticmethod(nf) if isinstance(obj, staticmethod) else nf
    return type("Sym" + cls.__name__, (object,), ns)


def prove(name, axioms, goal, timeout_ms=600000, hints=()):
    s = z3.Solver()
    s.add(*hints)
    s.set("timeout", timeout_ms)
    s.add(*axioms)
    s.add(*st.AXIOMS)
    s.add(z3.Not(goal))
    t0 = time.time()
    r = s.check()
    out = dict(obligation=name, result=str(r), s=round(time.time() - t0, 2))
    if r == z3.sat:
        out["model"] = str(s.model())[:2000]
    # non-vacuity: the premises (+ axioms, hints) alone are satisfiable
    v = z3.Solver()
    v.set("timeout", 120000)
    v.add(*hints)
    v.add(*axioms)
    v.add(*st.AXIOMS)
    out["premises_sat"] = str(v.check())
    if out["premises_sat"] != "sat":
        out["result"] = "vacuous?" + out["premises_sat"]
    print(json.dumps(out), flush=True)
    return out


def hint_terms(b0, i0, m0, lm, bm, Kz, Mz):
    """Quantifier instances (sound: instances of the argmax axioms and of the premises'
    own universals) at the flipped indices of i0 / m0 and at each argmax's row."""
    h = st.argmax_instances(b0, lambda n, a: [n - 1 - i0, n - 1 - m0])
    for AM, _f, n, _B in st.ARGMAX:
        a = AM(b0)
        h.append(z3.Or(z3.Not(z3.And(st.E(n) - 1 - a >= 0, st.E(n) - 1 - a < Kz)), z3.Or(
            lm(st.E(n) - 1 - a), z3.Not(lm(st.E(n) - 1 - a)))))
    return h


def tab(name, shape, kind):
    srt = {"real": Rl, "int": I, "bool": Bo}[kind]
    f = z3.Function(name, *([I] * len(shape)), srt)
    return st.T(shape, lambda *ix: f(*ix), kind), f


def mutant_devicelog():
    """Negative control: DeviceLog with the flip removed (reads the EARLIEST match)."""
    import inspect
    import textwrap
    import tier2_core
    src = textwrap.dedent(inspect.getsource(tier2_core.DeviceLog))
    assert "match.flip(0)" in src
    src = src.replace("match.flip(0)", "match")
    g = dict(tier2_core.__dict__)
    g["torch"] = st
    exec(compile(src, "<mutant DeviceLog>", "exec"), g)
    return g["DeviceLog"]


def run_fp64(case, cls=None):
    import tier2_core
    DL = rebind(tier2_core.DeviceLog) if cls is None else cls
    Kz, Bz, Mz, j = z3.Ints("K B M j")
    K, B, Mm = st.Dim(Kz), st.Dim(Bz), st.Dim(Mz)
    base = [Kz >= 1, Bz >= 1, Mz >= 1, (Mz == 1) if case == "M1" else (Mz >= 2)]
    st.PATH[:] = base
    st.AXIOMS.clear()
    st.ARGMAX.clear()
    res = []
    i, b, m = z3.Ints("i b m")
    inK = z3.And(i >= 0, i < Kz)
    inB = z3.And(b >= 0, b < Bz)
    inM = z3.And(m >= 0, m < Mz)
    # ---- R: __init__ + reset
    dl = DL(B, K, Mm, "cpu", st.float64)
    BA_t, BA = tab("BA", (Mm, B), "real")
    BV_t, BV = tab("BV", (Mm, B), "real")
    dl.reset(BA_t, BV_t)
    goal = z3.And(dl.wcount.fn() == 0,
                  z3.ForAll([i, b], z3.Implies(z3.And(inK, inB), z3.Not(dl.act.fn(i, b)))),
                  z3.ForAll([m, b], z3.Implies(z3.And(inM, inB), z3.And(
                      dl.baddr.fn(m, b) == BA(m, b), dl.bval.fn(m, b) == BV(m, b)))))
    res.append(prove(f"fp64[{case}] R reset", base, goal))
    # ---- W: one write from an arbitrary state with wcount = j
    st.AXIOMS.clear()
    st.ARGMAX.clear()
    dl = DL(B, K, Mm, "cpu", st.float64)
    A0_t, A0 = tab("A0", (K, B), "real")
    V0_t, V0 = tab("V0", (K, B), "real")
    C0_t, C0 = tab("C0", (K, B), "bool")
    dl.addr, dl.val, dl.act = A0_t, V0_t, C0_t
    dl.baddr, dl.bval = tab("BA", (dl.M, B), "real")[0], tab("BV", (dl.M, B), "real")[0]
    BAf, BVf = dl.baddr.fn, dl.bval.fn
    dl.wcount = st.T((), lambda: j, "int")
    WA_t, WA = tab("WA", (B,), "real")
    WV_t, WV = tab("WV", (B,), "real")
    WC_t, WC = tab("WACT", (B,), "real")
    dl.write(WA_t, WV_t, WC_t)
    goal = z3.And(dl.wcount.fn() == j + 1, z3.ForAll([i, b], z3.Implies(z3.And(inK, inB), z3.And(
        dl.addr.fn(i, b) == z3.If(i == j, WA(b), A0(i, b)),
        dl.val.fn(i, b) == z3.If(i == j, WV(b), V0(i, b)),
        dl.act.fn(i, b) == z3.If(i == j, WC(b) > 0.5, C0(i, b))))),
        z3.ForAll([m, b], z3.Implies(z3.And(inM, inB), z3.And(
            dl.baddr.fn(m, b) == BAf(m, b), dl.bval.fn(m, b) == BVf(m, b)))))
    res.append(prove(f"fp64[{case}] W write frame (any j)", base + [j >= 0], goal))
    # ---- I: invariant preservation with an explicit history
    HA, HV = z3.Function("HA", I, I, Rl), z3.Function("HV", I, I, Rl)
    HC = z3.Function("HC", I, I, Bo)
    inv = lambda A, V, C, jj: z3.ForAll([i, b], z3.Implies(z3.And(inK, inB), z3.And(  # noqa: E731
        z3.Implies(i < jj, z3.And(A(i, b) == HA(i, b), V(i, b) == HV(i, b), C(i, b) == HC(i, b))),
        z3.Implies(i >= jj, z3.Not(C(i, b))))))
    hist = z3.ForAll([b], z3.Implies(inB, z3.And(WA(b) == HA(j, b), WV(b) == HV(j, b),
                                                  (WC(b) > 0.5) == HC(j, b))))
    res.append(prove(f"fp64[{case}] I invariant preserved (0<=j<K)",
                     base + [j >= 0, j < Kz, inv(A0, V0, C0, j), hist],
                     inv(dl.addr.fn, dl.val.fn, dl.act.fn, j + 1)))
    # ---- L: read spec under "rows >= j inactive"
    st.AXIOMS.clear()
    st.ARGMAX.clear()
    dl = DL(B, K, Mm, "cpu", st.float64)
    A_t, A = tab("A", (K, B), "real")
    V_t, V = tab("V", (K, B), "real")
    C_t, C = tab("C", (K, B), "bool")
    dl.addr, dl.val, dl.act = A_t, V_t, C_t
    BA_t, BA = tab("BA", (dl.M, B), "real")
    BV_t, BV = tab("BV", (dl.M, B), "real")
    dl.baddr, dl.bval = BA_t, BV_t
    dl.wcount = st.T((), lambda: j, "int")
    Q_t, Q = tab("Q", (B,), "real")
    dl.begin_step()
    out = dl.read(Q_t)
    b0, i0, m0, i1, m1 = z3.Ints("b0 i0 m0 i1 m1")
    r = out.fn(b0)
    pre = base + [j >= 0, j <= Kz, b0 >= 0, b0 < Bz,
                  z3.ForAll([i, b], z3.Implies(z3.And(inK, inB, i >= j), z3.Not(C(i, b))))]
    lm = lambda ii: z3.And(C(ii, b0), A(ii, b0) == Q(b0))  # noqa: E731
    Mtop = st.E(dl.M)
    hints = hint_terms(b0, i0, m0, lm, lambda mm: BA(mm, b0) == Q(b0), Kz, Mtop)
    res.append(prove(f"fp64[{case}] L1 read = latest active log row of lane b", pre + [
        i0 >= 0, i0 < j, lm(i0),
        z3.ForAll([i1], z3.Implies(z3.And(i1 > i0, i1 < Kz), z3.Not(lm(i1))))],
        r == V(i0, b0), hints=hints))
    nolog = z3.ForAll([i1], z3.Implies(z3.And(i1 >= 0, i1 < Kz), z3.Not(lm(i1))))
    res.append(prove(f"fp64[{case}] L2 no log hit -> last base row of lane b", pre + [
        nolog, m0 >= 0, m0 < Mtop, BA(m0, b0) == Q(b0),
        z3.ForAll([m1], z3.Implies(z3.And(m1 > m0, m1 < Mtop), BA(m1, b0) != Q(b0)))],
        r == BV(m0, b0), hints=hints))
    res.append(prove(f"fp64[{case}] L3 no hit -> 0", pre + [
        nolog, z3.ForAll([m1], z3.Implies(z3.And(m1 >= 0, m1 < Mtop), BA(m1, b0) != Q(b0)))],
        r == 0))
    return res


def run_fp32(case):
    import tier2_fp32
    DL = rebind(tier2_fp32.HalfDeviceLog, {"FP": st.float32})
    Kz, Bz, Mz, j = z3.Ints("K B M j")
    K, B, Mm = st.Dim(Kz), st.Dim(Bz), st.Dim(Mz)
    base = [Kz >= 1, Bz >= 1, Mz >= 1, (Mz == 1) if case == "M1" else (Mz >= 2)]
    st.PATH[:] = base
    st.AXIOMS.clear()
    st.ARGMAX.clear()
    res = []
    i, b, m = z3.Ints("i b m")
    inK, inB, inM = z3.And(i >= 0, i < Kz), z3.And(b >= 0, b < Bz), z3.And(m >= 0, m < Mz)
    dl = DL(B, K, Mm, "cpu")
    BA_t, BA = tab("BA", (Mm, B), "int")
    BH_t, BH = tab("BH", (Mm, B), "real")
    BL_t, BL = tab("BL", (Mm, B), "real")
    dl.reset(BA_t, BH_t, BL_t)
    goal = z3.And(dl.wcount.fn() == 0,
                  z3.ForAll([i, b], z3.Implies(z3.And(inK, inB), z3.Not(dl.act.fn(i, b)))),
                  z3.ForAll([m, b], z3.Implies(z3.And(inM, inB), z3.And(
                      dl.baddr.fn(m, b) == BA(m, b), dl.bvhi.fn(m, b) == BH(m, b),
                      dl.bvlo.fn(m, b) == BL(m, b)))))
    res.append(prove(f"fp32[{case}] R reset", base, goal))
    st.AXIOMS.clear()
    st.ARGMAX.clear()
    dl = DL(B, K, Mm, "cpu")
    old = {}
    for nm, kd in (("addr", "int"), ("ahi", "real"), ("alo", "real"), ("vhi", "real"),
                   ("vlo", "real"), ("act", "bool")):
        t_, f_ = tab("O_" + nm, (K, B), kd)
        setattr(dl, nm, t_)
        old[nm] = f_
    dl.wcount = st.T((), lambda: j, "int")
    w = {}
    for nm in ("ahi", "alo", "vhi", "vlo", "act"):
        w[nm] = tab("W_" + nm, (B,), "real")
    dl.write(w["ahi"][0], w["alo"][0], w["vhi"][0], w["vlo"][0], w["act"][0])
    keyw = dl._key(w["ahi"][0], w["alo"][0]).fn          # the same code path as read's key
    conj = [dl.addr.fn(i, b) == z3.If(i == j, keyw(b), old["addr"](i, b)),
            dl.act.fn(i, b) == z3.If(i == j, w["act"][1](b) > 0.5, old["act"](i, b))]
    for nm in ("ahi", "alo", "vhi", "vlo"):
        conj.append(getattr(dl, nm).fn(i, b) == z3.If(i == j, w[nm][1](b), old[nm](i, b)))
    goal = z3.And(dl.wcount.fn() == j + 1,
                  z3.ForAll([i, b], z3.Implies(z3.And(inK, inB), z3.And(*conj))))
    res.append(prove(f"fp32[{case}] W write frame (any j)", base + [j >= 0], goal))
    st.AXIOMS.clear()
    st.ARGMAX.clear()
    dl = DL(B, K, Mm, "cpu")
    A_t, A = tab("A", (K, B), "int")
    VH_t, VH = tab("VH", (K, B), "real")
    VL_t, VL = tab("VL", (K, B), "real")
    C_t, C = tab("C", (K, B), "bool")
    dl.addr, dl.vhi, dl.vlo, dl.act = A_t, VH_t, VL_t, C_t
    BA_t, BA = tab("BA", (dl.M, B), "int")
    BH_t, BH = tab("BH", (dl.M, B), "real")
    BL_t, BL = tab("BL", (dl.M, B), "real")
    dl.baddr, dl.bvhi, dl.bvlo = BA_t, BH_t, BL_t
    dl.wcount = st.T((), lambda: j, "int")
    QH_t, QH = tab("QH", (B,), "real")
    QL_t, QL = tab("QL", (B,), "real")
    dl.begin_step()
    oh, ol = dl.read(QH_t, QL_t)
    qk = dl._key(QH_t, QL_t).fn
    b0, i0, m0, i1, m1 = z3.Ints("b0 i0 m0 i1 m1")
    pre = base + [j >= 0, j <= Kz, b0 >= 0, b0 < Bz,
                  z3.ForAll([i, b], z3.Implies(z3.And(inK, inB, i >= j), z3.Not(C(i, b))))]
    lm = lambda ii: z3.And(C(ii, b0), A(ii, b0) == qk(b0))  # noqa: E731
    Mtop = st.E(dl.M)
    hints = hint_terms(b0, i0, m0, lm, lambda mm: BA(mm, b0) == qk(b0), Kz, Mtop)
    res.append(prove(f"fp32[{case}] L1 read = latest active log row of lane b", pre + [
        i0 >= 0, i0 < j, lm(i0),
        z3.ForAll([i1], z3.Implies(z3.And(i1 > i0, i1 < Kz), z3.Not(lm(i1))))],
        z3.And(oh.fn(b0) == VH(i0, b0), ol.fn(b0) == VL(i0, b0)), hints=hints))
    nolog = z3.ForAll([i1], z3.Implies(z3.And(i1 >= 0, i1 < Kz), z3.Not(lm(i1))))
    res.append(prove(f"fp32[{case}] L2 no log hit -> last base row of lane b", pre + [
        nolog, m0 >= 0, m0 < Mtop, BA(m0, b0) == qk(b0),
        z3.ForAll([m1], z3.Implies(z3.And(m1 > m0, m1 < Mtop), BA(m1, b0) != qk(b0)))],
        z3.And(oh.fn(b0) == BH(m0, b0), ol.fn(b0) == BL(m0, b0)), hints=hints))
    res.append(prove(f"fp32[{case}] L3 no hit -> 0", pre + [
        nolog, z3.ForAll([m1], z3.Implies(z3.And(m1 >= 0, m1 < Mtop), BA(m1, b0) != qk(b0)))],
        z3.And(oh.fn(b0) == 0, ol.fn(b0) == 0)))
    return res


def main():
    t0 = time.time()
    src = {f: hashlib.sha256(open(os.path.join(SPEC, f), "rb").read()).hexdigest()[:16]
           for f in ("tier2_core.py", "tier2_fp32.py")}
    res = []
    for case in ("M1", "M2plus"):
        res += run_fp64(case)
        res += run_fp32(case)
    neg = [r for r in run_fp64("M2plus", cls=mutant_devicelog()) if " L1 " in r["obligation"]]
    neg_ok = bool(neg) and neg[0]["result"] == "sat"
    print("negative control (no flip -> earliest match) L1:", neg[0]["result"] if neg else None)
    ok = all(r["result"] == "unsat" for r in res) and neg_ok
    json.dump(dict(source_sha256_16=src, obligations=res, negative_control_L1=neg,
                   wall_s=time.time() - t0),
              open(os.path.join(HERE, "results_devicelog_sym.json"), "w"), indent=1)
    if ok:
        print(f"PROOF_RESULT: PROVEN tier-2 lane memory (DeviceLog fp64, HalfDeviceLog fp32; real "
              f"method code objects {src} run on symbolic torch): for all K,B,M>=1, every lane b "
              f"reads exactly 'latest active own write, else own base row, else 0' over its own "
              f"column (no cross-lane read); reset/write frame + invariant -> unbounded write "
              f"sequences; {len(res)} Z3 obligations unsat, premises sat; mutant (no flip) refuted")
        return 0
    bad = [r["obligation"] + ":" + r["result"] for r in res if r["result"] != "unsat"]
    kind = "REFUTED" if any(r["result"] == "sat" for r in res) else "INCONCLUSIVE"
    print(f"PROOF_RESULT: {kind} {bad}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
