#!/usr/bin/env python3
"""[fix/spec-verifier-soundness] Copy of analysis/proof_ca_verify/e1m1/host_equiv.py
(branch proof/complete-all-verify) re-targeted at the FIXED LiteHost: its seam state
is now an 8-tuple (+ hx, the incremental bytes.fromhex state of the current line) and it
RAISES where common.Host raises.  Changes vs the original: A4 expects the new state /
reads; E no longer EXCLUDES Host-raising sequences -- it requires LiteHost to raise at
the same event (and agree on every state before it); alpha gains hx, computed from the
Host's current line with bytes.fromhex itself (independent of fromhex_step); new part
F checks fromhex_step against bytes.fromhex on every string of length <= 6 over a
character-class alphabet, fed whole, byte by byte, and in two pieces.

E1M1 interactive seam state: LiteHost (e1m1_verify.py, lanes + draft) vs the serial
host rules (c4_min/doom_indefinite/common.py Host / _make_io), on the REAL source.

Parts (each prints PASS/FAIL; the final PROOF_RESULT needs all):
 A1 AST  LiteHost.read_stdin == Host.read_stdin after deleting Host's
         ``if self.on_read: ...`` statement (a run_loop logging callback).
 A2 AST  e1m1 InteractiveIO.dispatch == common._make_io InteractiveIO.dispatch, except
         that the after_output call passes ``self.stdout`` (LiteHost takes the buffer).
 A3 AST  the executor's stdout is write-only and every write is followed by
         after_output: in DoomIO.dispatch every ``self.stdout`` is the receiver of
         .extend/.append inside ``if op == PRTF`` / ``if op == PUTCHAR``; DoomIO.dispatch
         never calls super() (CompilerABINeuralIO is not reached); DoomIOBC.dispatch
         and both InteractiveIO.dispatch never touch ``self.stdout`` except to pass it to
         after_output; _format does not name stdout; the I/O layer uses only
         ``_host.read_stdin`` / ``_host.after_output``.  Hence Host's stdout drain is not
         program-visible and no stdout byte escapes after_output.
 A4 AST  information flow of LiteHost: read_stdin reads/writes only {pending, owed,
         stdin_reads}; after_output reads only {tail, seen, prefix, line_len, frames,
         owed, loop_script} and uses the buffer only as ``buf[self.seen:]`` / ``len(buf)``;
         state() is the 7-tuple (pending, owed, frames, stdin_reads, line_len, prefix,
         tail + buf[seen:]); __init__ restores exactly those 7 and sets seen = 0.
         => every LiteHost transition and READ result is a function of
            (state(buf), the call's input) and loop_script.
 A5 AST  loop_script: every LiteHost(...) / Host(...) / C.build(...) call in e1m1_verify,
         common and run_loop leaves loop_script at its default True.
 E  EXH  (real methods; only the two frame-rule constants rewritten in the AST:
         100000 -> T and 64 -> P, rewrite count asserted) every event sequence of
         length <= N over {read n (n = 0..3), output d (d any 1..2-byte string over
         {'a', 'z', '\\n'}), SEAM (lane restart: LiteHost(L.state(buf)) on a fresh
         buffer)}, for (T, P) in CONFIGS: after every event
            alpha(Host, buf) == LiteHost.state(lbuf)   and every READ result equal,
         alpha = (pending, owed, frames, stdin_reads, scanned - line_start,
                  buf[line_start:scanned][:P], buf[scanned:]).
         Sequences in which the serial Host RAISES (bytes.fromhex on a frame-shaped
         line that is not even-length hex) are outside the claim; they are counted, and
         up to the raise the two agree (checked).
"""
import argparse
import ast
import copy
import inspect
import itertools
import json
import os
import sys
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.dirname(CR)
DOOM = os.path.join(CR, "analysis", "speculation_all", "doom")
DI = os.path.join(CR, "c4_min", "doom_indefinite")
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
for p in (DOOM, os.path.join(DOOM, "vendor"), DI):
    sys.path.insert(0, p)

import common as C          # noqa: E402
import e1m1_verify as E     # noqa: E402


def fdef(cls, name):
    src = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    return ast.parse(src).body[0]


def dump(n):
    return ast.dump(n, annotate_fields=True, include_attributes=False)


# --------------------------------------------------------------------------- A1
def a1():
    h = fdef(C.Host, "read_stdin")
    lt = fdef(E.LiteHost, "read_stdin")
    hb = [s for s in h.body if not (isinstance(s, ast.If) and "on_read" in dump(s.test))]
    removed = len(h.body) - len(hb)
    ok = removed == 1 and [dump(s) for s in hb] == [dump(s) for s in lt.body] \
        and dump(h.args) == dump(lt.args)
    return ok, dict(removed_statements=removed)


# --------------------------------------------------------------------------- A2
def io_classes():
    import run_machine_bc as RB
    import run_machine as RM
    common_io = C._make_io(RB._make_io_bc(RM.DoomIO))
    src = textwrap.dedent(inspect.getsource(E.E1LaneVerifier.__init__))
    tree = ast.parse(src)
    e1 = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "InteractiveIO"][0]
    e1d = [n for n in e1.body if isinstance(n, ast.FunctionDef) and n.name == "dispatch"][0]
    return common_io, e1d, RB, RM


def a2():
    common_io, e1d, _RB, _RM = io_classes()
    cd = fdef(common_io, "dispatch")

    class Norm(ast.NodeTransformer):
        n = 0

        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "after_output"
                    and len(node.args) == 1 and dump(node.args[0]) == dump(
                        ast.parse("self.stdout", mode="eval").body)):
                Norm.n += 1
                node.args = []
            return node
    e1n = Norm().visit(copy.deepcopy(e1d))
    ok = Norm.n == 1 and dump(e1n) == dump(cd)
    return ok, dict(after_output_args_normalised=Norm.n)


# --------------------------------------------------------------------------- A3
def a3():
    common_io, e1d, RB, RM = io_classes()
    info = {}
    dio = fdef(RM.DoomIO, "dispatch")
    parents = {}
    for p in ast.walk(dio):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    is_stdout = lambda n: (isinstance(n, ast.Attribute) and n.attr == "stdout"  # noqa: E731
                           and isinstance(n.value, ast.Name) and n.value.id == "self")
    uses = [n for n in ast.walk(dio) if is_stdout(n)]
    good = 0
    for u in uses:
        call = parents.get(parents.get(u))
        meth = parents.get(u)
        if not (isinstance(meth, ast.Attribute) and meth.attr in ("extend", "append")
                and isinstance(call, ast.Call)):
            continue
        q = u
        guard = None
        while q in parents:
            q = parents[q]
            if isinstance(q, ast.If):
                guard = ast.unparse(q.test)
                break
        if guard in ("op == PRTF", "op == PUTCHAR"):
            good += 1
    info["DoomIO_stdout_uses"] = len(uses)
    info["DoomIO_stdout_writes_guarded"] = good
    no_super = not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and isinstance(n.func.value, ast.Call)
                       and getattr(n.func.value.func, "id", "") == "super"
                       for n in ast.walk(dio))
    last_raise = isinstance(dio.body[-1], ast.Raise)
    bc = fdef(type(common_io).__mro__[1] if False else common_io.__mro__[1], "dispatch")
    bc_stdout = sum(1 for n in ast.walk(bc) if is_stdout(n))
    cd = fdef(common_io, "dispatch")

    def only_after_output(fn):
        par = {}
        for p in ast.walk(fn):
            for c in ast.iter_child_nodes(p):
                par[c] = p
        for n in ast.walk(fn):
            if is_stdout(n):
                call = par.get(n)
                if not (isinstance(call, ast.Call) and n in call.args
                        and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "after_output"):
                    return False
        return True
    host_attrs = set()
    for fn in (cd, e1d):
        for n in ast.walk(fn):
            if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)
                    and n.value.attr == "_host"):
                host_attrs.add(n.attr)
    # the PRTF/PUTCHAR after_output guard in InteractiveIO
    guard_ok = all(any(isinstance(s, ast.If) and ast.unparse(s.test) ==
                       "op == PUTCHAR or op == PRTF" and "after_output" in ast.unparse(s)
                       for s in fn.body) for fn in (cd, e1d))
    fmt = textwrap.dedent(inspect.getsource(RM._format))
    info.update(DoomIO_no_super=no_super, DoomIO_ends_with_raise=last_raise,
                DoomIOBC_stdout_refs=bc_stdout,
                InteractiveIO_stdout_only_passed_to_after_output=[only_after_output(cd),
                                                                    only_after_output(e1d)],
                host_attrs_used_by_io=sorted(host_attrs), after_output_guard=guard_ok,
                format_mentions_stdout="stdout" in fmt)
    ok = (len(uses) == good == 2 and no_super and last_raise and bc_stdout == 0
          and only_after_output(cd) and only_after_output(e1d)
          and host_attrs == {"read_stdin", "after_output"} and guard_ok
          and "stdout" not in fmt)
    return ok, info


# --------------------------------------------------------------------------- A4
def a4():
    cls = ast.parse(textwrap.dedent(inspect.getsource(E.LiteHost))).body[0]
    fns = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}

    def rw(fn):
        r, w = set(), set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                (w if isinstance(n.ctx, ast.Store) else r).add(n.attr)
        # augmented / del targets count as both
        for n in ast.walk(fn):
            if isinstance(n, (ast.AugAssign,)):
                t = n.target
                if isinstance(t, ast.Attribute):
                    r.add(t.attr); w.add(t.attr)
            if isinstance(n, ast.Delete):
                for t in n.targets:
                    for a in ast.walk(t):
                        if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name):
                            r.add(a.attr); w.add(a.attr)
        return r, w
    out = {}
    r, w = rw(fns["read_stdin"])
    out["read_stdin"] = dict(reads=sorted(r), writes=sorted(w))
    ok_rs = r <= {"pending", "owed", "stdin_reads"} and w <= {"pending", "owed", "stdin_reads"}
    ao = fns["after_output"]
    r, w = rw(ao)
    out["after_output"] = dict(reads=sorted(r), writes=sorted(w))
    ok_ao = r <= {"tail", "seen", "prefix", "line_len", "frames", "owed", "loop_script", "hx"}
    buf = ao.args.args[1].arg
    buf_uses = [ast.unparse(p) for p in ast.walk(ao)
                for c in ast.iter_child_nodes(p)
                if isinstance(c, ast.Name) and c.id == buf and not isinstance(p, ast.arguments)]
    out["after_output"]["buffer_uses"] = buf_uses
    ok_buf = sorted(set(buf_uses)) == sorted({f"{buf}[self.seen:]", f"len({buf})"})
    # first two statements: data = tail + buf[seen:]; seen = len(buf); tail = b''
    body = ao.body[1:] if (isinstance(ao.body[0], ast.Expr) and isinstance(
        getattr(ao.body[0], "value", None), ast.Constant)) else ao.body
    first = [ast.unparse(s) for s in body[:3]]
    out["after_output"]["prelude"] = first
    ok_pre = first == [f"data = self.tail + bytes({buf}[self.seen:])", f"self.seen = len({buf})",
                       "self.tail = b''"]
    # the loop never writes seen/tail again
    ok_loop = not ({"seen", "tail"} & rw(ast.Module(body=body[3:], type_ignores=[]))[1])
    st = fns["state"]
    ret = [ast.unparse(s) for s in st.body]
    out["state"] = ret
    ok_st = ret == [f"return (bytes(self.pending), bytes(self.owed), int(self.frames), "
                    f"int(self.stdin_reads), int(self.line_len), bytes(self.prefix), "
                    f"self.tail + bytes({st.args.args[1].arg}[self.seen:]), int(self.hx))"]
    ini = [ast.unparse(s) for s in fns["__init__"].body]
    out["__init__"] = ini
    ok_in = ini[-4:] == ["p, o, self.frames, self.stdin_reads, self.line_len, pre, tail, self.hx = st",
                        "self.pending, self.owed = (bytearray(p), bytearray(o))",
                        "self.prefix, self.tail = (bytearray(pre), bytes(tail))",
                        "self.seen = 0"] and ini[0] == "self.loop_script = loop_script"
    # no other method may touch state
    extra = set(fns) - {"__init__", "read_stdin", "after_output", "state"}
    ok = ok_rs and ok_ao and ok_buf and ok_pre and ok_loop and ok_st and ok_in and not extra
    out.update(ok_parts=dict(read_stdin=ok_rs, after_output_reads=ok_ao, buffer=ok_buf,
                             prelude=ok_pre, loop=ok_loop, state=ok_st, init=ok_in,
                             no_extra_methods=not extra))
    return ok, out


# --------------------------------------------------------------------------- A5
def a5():
    files = {"e1m1_verify": os.path.join(DOOM, "e1m1_verify.py"),
             "common": os.path.join(DI, "common.py"),
             "run_loop": os.path.join(DI, "run_loop.py")}
    calls = []
    for k, f in files.items():
        for n in ast.walk(ast.parse(open(f).read())):
            if isinstance(n, ast.Call):
                nm = ast.unparse(n.func)
                if nm in ("LiteHost", "Host", "C.build", "build", "E.LiteHost"):
                    calls.append((k, ast.unparse(n)))
    bad = [c for c in calls if "loop_script" in c[1] and not c[1].endswith("loop_script)")
           and "self.loop_script" not in c[1]]
    # loop_script may only be FORWARDED (Host(..., loop_script) in build / InteractiveRef)
    fwd = [c for c in calls if "loop_script" in c[1]]
    ok = not bad and all(c[0] == "common" for c in fwd)
    return ok, dict(calls=calls)


# --------------------------------------------------------------------------- E
def rewritten(cls, name, mod_globals, T, P, expect):
    fn = fdef(cls, name)
    cnt = {100000: 0, 64: 0}

    class Rw(ast.NodeTransformer):
        def visit_Constant(self, node):
            if type(node.value) is int and node.value in cnt:
                cnt[node.value] += 1
                return ast.copy_location(ast.Constant({100000: T, 64: P}[node.value]), node)
            return node
    fn = Rw().visit(fn)
    assert cnt == expect, (cls.__name__, cnt, expect)
    ast.fix_missing_locations(fn)
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), f"<{cls.__name__}.{name}>", "exec"),
         mod_globals, ns)
    return ns[name]


def make_classes(T, P):
    H = type("HostTP", (C.Host,), {"after_output": rewritten(
        C.Host, "after_output", vars(C), T, P, {100000: 1, 64: 1})})
    L = type("LiteTP", (E.LiteHost,), {"after_output": rewritten(
        E.LiteHost, "after_output", vars(E), T, P, {100000: 1, 64: 3})})
    return H, L


def _valid_hex(b):
    try:
        bytes.fromhex(b.decode("ascii"))
        return True
    except ValueError:
        return False


def hx_ref(cur):
    """0 / 1 / 2 from bytes.fromhex itself: valid now / valid after one more digit /
    no extension is valid (fromhex errors are prefix-closed)."""
    return 0 if _valid_hex(cur) else 1 if _valid_hex(cur + b"0") else 2


def alpha(h, buf, P):
    cur = bytes(buf[h.line_start:h.scanned])
    return (bytes(h.pending), bytes(h.owed), int(h.frames), int(h.stdin_reads), len(cur),
            cur[:P], bytes(buf[h.scanned:]), hx_ref(cur))


def exh(T, P, N, negative=False):
    H, L = make_classes(T, P)
    if negative:                       # mutant: the seam forgets the owed input batch
        L0 = L

        def _init(self, st=None, loop_script=True):
            L0.__init__(self, st, loop_script)
            if st is not None:
                self.owed = bytearray()
        L = type("LiteMutant", (L0,), {"__init__": _init})
    outs = [bytes(s) for k in (1, 2) for s in itertools.product(b"az\n", repeat=k)]
    events = [("R", n) for n in range(4)] + [("O", d) for d in outs] + [("SEAM", None)]
    st = dict(nodes=0, raised_sequences=0, raised_both=0, max_frames=0, seams=0)
    bad = []
    buf0 = bytearray()
    h0 = H(buf0)
    l0 = L()
    assert alpha(h0, buf0, P) == l0.state(bytearray()), "initial states differ"

    def rec(h, buf, l, lbuf, depth, path):
        if bad:
            return
        st["nodes"] += 1
        if depth == N:
            return
        for ev in events:
            h2, buf2 = copy.deepcopy((h, buf))           # keeps h2.stdout is buf2
            l2, lbuf2 = copy.deepcopy((l, lbuf))
            kind, x = ev
            if kind == "R":
                if h2.read_stdin(x) != l2.read_stdin(x):
                    bad.append(("read", path + [ev]))
                    return
            elif kind == "O":
                buf2.extend(x)
                try:
                    h2.after_output()
                    h_raised = False
                except ValueError:
                    h_raised = True
                lbuf2.extend(x)
                try:
                    l2.after_output(lbuf2)
                    l_raised = False
                except ValueError:
                    l_raised = True
                if h_raised or l_raised:
                    st["raised_sequences"] += 1
                    if h_raised != l_raised:
                        bad.append(("raise", path + [ev], h_raised, l_raised))
                        return
                    st["raised_both"] += 1
                    continue                      # serial run aborted here: branch ends
            else:
                st["seams"] += 1
                l2 = L(l2.state(lbuf2))
                lbuf2 = bytearray()
            if alpha(h2, buf2, P) != l2.state(lbuf2):
                bad.append(("state", path + [ev], alpha(h2, buf2, P), l2.state(lbuf2)))
                return
            st["max_frames"] = max(st["max_frames"], h2.frames)
            rec(h2, buf2, l2, lbuf2, depth + 1, path + [ev])
    rec(h0, buf0, l0, bytearray(), 0, [])
    return not bad, dict(T=T, P=P, N=N, events=len(events), **st, counterexample=bad[:1])


# --------------------------------------------------------------------------- F
def part_f(maxlen=6):
    """fromhex_step == bytes.fromhex (via hx_ref) on every string of length <= maxlen over
    one representative per character class (lower/upper hex digit, each fromhex
    whitespace, other ASCII, non-ASCII), fed whole, byte by byte, and split in two at
    every point."""
    alpha_ = [b"0", b"a", b"F", b" ", b"\t", b"\x0b", b"\r", b"g", b"\x1f", b"\xff"]
    n = bad = 0
    first = None
    for L in range(maxlen + 1):
        for t in itertools.product(alpha_, repeat=L):
            s_ = b"".join(t)
            want = hx_ref(s_)
            got = [E.fromhex_step(0, s_)]
            h = 0
            for c in s_:
                h = E.fromhex_step(h, bytes([c]))
            got.append(h)
            for k in range(L + 1):
                got.append(E.fromhex_step(E.fromhex_step(0, s_[:k]), s_[k:]))
            n += 1
            if any(g != want for g in got):
                bad += 1
                first = first or (s_, want, got)
    return bad == 0, dict(strings=n, mismatches=bad, first=repr(first))


CONFIGS = [(1, 1), (2, 1), (3, 2), (4, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=5)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--negative", action="store_true",
                    help="negative control: a LiteHost whose seam drops 'owed' must be caught")
    ap.add_argument("--json", default=os.path.join(HERE, "results_host_equiv.json"))
    a = ap.parse_args()
    t0 = time.time()
    res = {}
    ok_all = True
    for name, f in (("A1", a1), ("A2", a2), ("A3", a3), ("A4", a4), ("A5", a5), ("F", part_f)):
        ok, info = f()
        res[name] = dict(ok=ok, **info)
        ok_all &= ok
        print(name, "PASS" if ok else "FAIL", json.dumps(info)[:600], flush=True)
    cfgs = CONFIGS if a.configs == "all" else [tuple(map(int, c.split(","))) for c in
                                               a.configs.split(";")]
    res["E"] = []
    for T, P in cfgs:
        t1 = time.time()
        ok, info = exh(T, P, a.N, a.negative)
        info["wall_s"] = round(time.time() - t1, 1)
        res["E"].append(dict(ok=ok, **info))
        ok_all &= ok
        print("E", "PASS" if ok else "FAIL", json.dumps(info, default=str), flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(a.json, "w"), indent=1, default=str)
    if a.negative:
        caught = all(not e["ok"] for e in res["E"])
        print(f"PROOF_RESULT: {'PROVEN' if caught else 'REFUTED'} negative control: mutant seam "
              f"(owed dropped) {'caught' if caught else 'NOT caught'} in every config")
        return 0 if caught else 1
    if ok_all:
        print(f"PROOF_RESULT: PROVEN E1M1 host seam state: A1-A5 AST checks on the real source "
              f"(read_stdin identical modulo on_read; dispatch identical modulo after_output arg; "
              f"stdout write-only, every write followed by after_output; LiteHost transitions "
              f"factor through state(); loop_script default everywhere) + EXH over all event "
              f"sequences <= {a.N} (17 events incl. SEAM) for (T,P) in {cfgs}: "
              f"alpha(Host) == LiteHost.state (incl. fromhex state) and READ results equal "
              f"after every event, and LiteHost raises exactly where Host raises; F: "
              f"fromhex_step == bytes.fromhex on all strings <= 6 over the class alphabet")
        return 0
    print("PROOF_RESULT: REFUTED see " + a.json)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
