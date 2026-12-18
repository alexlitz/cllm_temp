"""Run a framed min-param machine: program + seed as prompt tokens, then the plain
greedy loop, one forward per token.  The host only feeds ids and takes argmax
(inside Runner.feed); it never computes machine state."""
from __future__ import annotations

import time
from typing import List, Optional

from . import codec as C
from .core import Runner

_NETS = {}


def get_net(kind: str = "fp64", unbounded: bool = False, cam_dcap=None):
    key = (kind, unbounded, cam_dcap)
    if key not in _NETS:
        if kind == "fp64":
            from . import fp64 as M
        elif kind == "fp32":
            from . import fp32 as M
        elif kind == "mixed":
            from . import mixed as M
        else:
            raise KeyError(kind)
        spec = M.build(unbounded=unbounded, cam_dcap=cam_dcap) if unbounded else M.build()
        _NETS[key] = (spec, spec.compile())
    return _NETS[key]


def generate(code, kind: str = "fp64", mode: str = "fast", max_tokens: int = 10 ** 7,
             record: bool = False, net=None, evict: bool = False, start_pos: int = 0):
    spec, comp = net if net is not None else get_net(kind)
    run = Runner(comp, mode=mode, step_lane="ROLE_END_0", record=record, evict=evict,
                 start_pos=start_pos)
    prompt = C.build_prompt(code)
    t0 = time.perf_counter()
    nxt = None
    for t in prompt:
        nxt = run.feed(t - C.VBASE)
    t1 = time.perf_counter()
    emitted: List[int] = []
    while len(emitted) < max_tokens:
        tok = C.VBASE + nxt
        emitted.append(tok)
        if tok == C.T(C.L_HALT):
            break
        nxt = run.feed(nxt)
    t2 = time.perf_counter()
    return dict(emitted=emitted, prompt_tokens=len(prompt), prefill_s=t1 - t0,
                decode_s=t2 - t1, forwards=run.n, runner=run)


def reference_tokens(code, max_steps: int = 100000):
    """0.5B reference stream: validate_autonomous_corpus88.reference + frame_tokens."""
    from c4_min import validate_autonomous_corpus88 as V
    ref = V.reference(code, max_steps, C.SP_INIT)
    exp = [t for st in ref["trace"] for t in C.frame_tokens(st)]
    if ref["status"] == "halted":
        exp.append(C.T(C.L_HALT))
    return ref, exp


def compare(actual, expected):
    bad = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
    if bad is None and len(actual) != len(expected):
        bad = min(len(actual), len(expected))
    return dict(exact=bad is None, n_actual=len(actual), n_expected=len(expected),
                first_bad=None if bad is None else dict(
                    index=bad, step=bad // 35, offset=bad % 35,
                    actual=actual[bad] if bad < len(actual) else None,
                    expected=expected[bad] if bad < len(expected) else None))


def check(code, kind="fp64", mode="fast", max_steps=100000, net=None):
    ref, exp = reference_tokens(code, max_steps)
    g = generate(code, kind, mode, max_tokens=len(exp) + 35, net=net)
    cmp = compare(g["emitted"], exp)
    cmp.update(steps=ref["steps"], status=ref["status"], exit=ref["exit"],
               prompt_tokens=g["prompt_tokens"], forwards=g["forwards"],
               prefill_s=g["prefill_s"], decode_s=g["decode_s"])
    return cmp


def step_only_lanes(spec):
    """Lanes written only by step-scoped cells (the fast evaluator leaves them 0 on
    non-step rows; dense computes values there that no later computation uses)."""
    from .core import Head
    w_any, w_step = set(), set()
    for L in spec.sub:
        for c in L:
            outs = [l for od in c.o for l, _ in od] if isinstance(c, Head) else [l for l, _ in c.out]
            for l in outs:
                (w_step if c.step else w_any).add(l)
    return w_step - w_any


def residuals_equal(spec, rd, rf):
    """Fast == dense: every lane on step rows; every non-step-only lane on all rows;
    bitwise (np.array_equal on float bits)."""
    import numpy as np
    so = step_only_lanes(spec)
    keep = np.array([l not in so for l in spec.lanes], dtype=bool)
    si = spec.lanes[spec.step_lane]
    n = min(len(rd.residuals), len(rf.residuals))
    bad = None
    for i in range(n):
        a, b = rd.residuals[i], rf.residuals[i]
        if a[si] != 0:
            same = np.array_equal(a.view(np.uint8), b.view(np.uint8))
        else:
            same = np.array_equal(a[keep].view(np.uint8), b[keep].view(np.uint8))
        if not same:
            bad = i
            break
    return dict(equal=bad is None and len(rd.residuals) == len(rf.residuals), rows=n,
                first_bad_row=bad, step_only_lanes=len(so))


def speculate(code, draft, kind="fp64", chunk=36, max_tokens=10 ** 7, net=None, evict=False):
    """Greedy draft->verify on the frame stream (the 0.5B rule, docs/SPECULATION_ALL_MODELS
    section 2.1): feed [e_last, d_n .. d_{n+S-2}] through the causal network; accept the
    leading draft tokens the network itself predicts, then append the network's own next
    token; roll the cache back to the accepted prefix.  Every emitted token is an argmax
    of the network at its position, so the output equals plain decoding for ANY draft.
    This evaluator runs the chunk rows one after another (no batching): it shows the rule
    applies to frames; it is not faster than plain decoding here."""
    spec, comp = net if net is not None else get_net(kind)
    run = Runner(comp, mode="fast", step_lane="ROLE_END_0", evict=evict, evict_log=evict)
    prompt = C.build_prompt(code)
    for t in prompt[:-1]:
        run.feed(t - C.VBASE)
    last = prompt[-1] - C.VBASE            # model input not yet in the cache
    emitted, rounds, accepted_draft = [], 0, 0
    while len(emitted) < max_tokens:
        base = run.n
        d = [x - C.VBASE for x in draft[len(emitted):len(emitted) + chunk - 1]]
        preds = []
        for tok in [last] + d:
            preds.append(run.feed(tok))
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        accepted_draft += j
        run.truncate(base + j + 1)        # keep rows for [last] + d[:j]
        run.commit(run.n)                 # nothing before this point is rolled back again
        rounds += 1
        stop = False
        for t in new:
            emitted.append(C.VBASE + t)
            if C.VBASE + t == C.T(C.L_HALT) or len(emitted) >= max_tokens:
                stop = True
                break
        if stop:
            break
        last = new[-1]
    return dict(emitted=emitted, rounds=rounds, accepted_draft=accepted_draft, forwards=run.n)
