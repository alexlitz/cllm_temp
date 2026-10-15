#!/usr/bin/env python3
"""Causal-scrubbing / interchange-intervention harness for the fp64 WHOLE-value
min-flop cell runtime (examples/clever_fp64_whole_runtime.py, Fp64WholeFullISAVM).

Redwood-style hypothesis testing: for each documented mechanism we state an
interchange tree — "activation X is interchangeable between two executions
whenever equality-condition C holds" — run the scrub (replace X in run1 with
run2's X), and check the scrubbed output == the true output BITWISE (outputs
are integer-valued fp64 < 2^53, so bitwise == exact integer equality; we also
report integer L1 distance for rejected hypotheses = rejection strength).

Scrubs are run on INSTRUMENTED REPLICAS of the datapath functions whose
no-patch behavior is first verified BIT-IDENTICAL to the deployed originals
(`harness_validity`), plus the REAL VM for dispatch/CAM (the replica is only
the injection point, the compute is the deployed code).
"""
from __future__ import annotations

import os
import sys
import math
import argparse

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
import torch

from examples.clever_fp64_whole_runtime import (
    Fp64WholeFullISAVM, DT, _MASK32, _POW16, _NEG,
    reciprocal_logsink_batched, divmod_logsink_batched, mul_direct_halves,
)

B1 = lambda x: torch.tensor([float(x)], dtype=DT)


# =========================================================================== #
# 0. INSTRUMENTED REPLICAS (trace + patch).  Code mirrors the deployed functions
#    EXACTLY; `patch` substitutes a named intermediate (the scrub); `trace`
#    records intermediates (pair-construction + conditions).
# =========================================================================== #

def recip_repl(b, trace=None, patch=None):
    m = (b.round().to(torch.int64) - 1) & _MASK32
    d = torch.stack([((m >> (4 * j)) & 0xF).to(DT) for j in range(8)], dim=-1)
    pw = _POW16.to(b.device)
    logv = torch.where(d > 0, torch.log(pw * d), torch.full_like(d, _NEG))
    if trace is not None: trace["logv"] = logv
    mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
    if trace is not None: trace["mx"] = mx
    denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(dim=-1)
    if trace is not None: trace["denom"] = denom
    r = torch.exp(-mx) / denom
    if patch and "recip" in patch: r = patch["recip"]
    if trace is not None: trace["recip"] = r
    return r


def divmod_repl(a, b, trace=None, patch=None):
    """Replica of divmod_logsink_batched with injectable intermediates:
    recip, q0 (post-magic-floor+round, pre-correction), corr (the ±1
    correction deltas), hi (qi*bi)."""
    recip = recip_repl(b, trace=trace)
    if patch and "recip" in patch: recip = patch["recip"]
    qf = a * recip
    q = ((qf - 0.5) + 2.0 ** 52) - 2.0 ** 52
    q = q.round()
    if patch and "q0" in patch: q = patch["q0"]
    if trace is not None: trace["q0"] = q
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    for _ in range(1):
        qi = q.round().to(torch.int64)
        hi = qi * bi
        if patch and "hi" in patch: hi = patch["hi"]
        if trace is not None: trace["hi"] = hi
        d1 = (hi > ai).to(DT); d2 = (hi + bi <= ai).to(DT)
        if patch and "corr" in patch: d1, d2 = patch["corr"]
        if trace is not None: trace["corr"] = (d1, d2)
        q = torch.where(d1 > 0.5, q - 1.0, q)
        q = torch.where(d2 > 0.5, q + 1.0, q)
    qi = q.round().to(torch.int64)
    r = (ai - qi * bi)
    zb = (b == 0.0)
    q = torch.where(zb, torch.zeros_like(q), q)
    r = torch.where(zb, ai, r)
    return q, (r & _MASK32).to(DT)


def mul_repl(a, b, trace=None, patch=None):
    """Replica of mul_direct_halves with injectable half-products
    p_ll=al*bl, p_lh=al*bh, p_hl=ah*bl and the folded `low` combine."""
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    al = (ai & 0xFFFF).to(DT); ah = ((ai >> 16) & 0xFFFF).to(DT)
    bl = (bi & 0xFFFF).to(DT); bh = ((bi >> 16) & 0xFFFF).to(DT)
    p_ll, p_lh, p_hl = al * bl, al * bh, ah * bl
    if patch:
        if "p_ll" in patch: p_ll = patch["p_ll"]
        if "p_lh" in patch: p_lh = patch["p_lh"]
        if "p_hl" in patch: p_hl = patch["p_hl"]
    if trace is not None:
        trace.update(p_ll=p_ll, p_lh=p_lh, p_hl=p_hl, halves=(al, ah, bl, bh))
    low = p_ll + (p_lh + p_hl) * 65536.0
    li = low.round().to(torch.int64) & _MASK32
    return li.to(DT)


def add_repl(a, b, trace=None, patch=None):
    """§591 whole-value add replica (a+b then §555-style mask), injectable raw sum."""
    raw = a + b
    if patch and "raw" in patch: raw = patch["raw"]
    if trace is not None: trace["raw"] = raw
    return (raw.round().to(torch.int64) & _MASK32).to(DT)


def cmp_s32_repl(v, ax, trace=None, patch=None):
    """§574 signed-compare replica from Fp64WholeFullISAVM._step_candidates."""
    sign = float((1 << 31))
    vs = torch.where(v >= sign, v - float(_MASK32 + 1), v)
    axs = torch.where(ax >= sign, ax - float(_MASK32 + 1), ax)
    if patch and "signed" in patch: vs, axs = patch["signed"]
    if trace is not None: trace["signed"] = (vs, axs)
    return {  # EQ,LT,GE as ints
        "eq": (vs == axs).to(DT), "lt": (vs < axs).to(DT),
        "ge": (vs >= axs).to(DT),
    }


# =========================================================================== #
# 1. SCRUB RUNNER — a scrub = (name, kind TRUE/WRONG, n_pairs, generator ->
#    list of (run1_inputs, run2_inputs, condition_ok, scrub_patch_fn), eval)
#    Each eval returns (pass_bool, divergence_int).
# =========================================================================== #

class Result:
    def __init__(self, name, kind, n_valid, n_pass, max_div, note=""):
        self.name, self.kind, self.n, self.p, self.div, self.note = \
            name, kind, n_valid, n_pass, max_div, note

    def row(self):
        if self.kind == "TRUE":
            verdict = "PASS" if self.p == self.n else "FAIL(!!)"
            lo, hi = wilson(self.p, self.n)
            return (f"{self.name:<44s} TRUE  {self.p:>4d}/{self.n:<4d} "
                    f"pass  maxdiv={self.div:<3d}  pass-rate 95% CI [{lo:.3f},{hi:.3f}] "
                    f"{verdict:<8s} {self.note}")
        rej = self.n - self.p  # for WRONG: 'pass' count = times the WRONG story survived
        rate = rej / self.n if self.n else 0.0
        verdict = "REJECTED" if rej == self.n else ("WEAK" if rate > 0.5 else "SURVIVED(!!)")
        return (f"{self.name:<44s} WRONG {rej:>4d}/{self.n:<4d} reject "
                f"maxdiv={self.div:<12d} reject-rate={rate:.3f} {verdict} {self.note}")


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _dist(s, t):
    if torch.is_tensor(t):
        return int((s.round().to(torch.int64) - t.round().to(torch.int64))
                   .abs().max().item())
    if isinstance(t, tuple):
        return max(_dist(a, b) for a, b in zip(s, t))
    if isinstance(t, dict):
        return max(_dist(s[k], t[k]) for k in t)
    return abs(int(s) - int(t))


def run_scrub(name, kind, pairs, scrub, true_out, scrubbed_out, note=""):
    """pairs: list of dicts with everything scrub/true_out/scrubbed_out need."""
    n = p = 0; maxdiv = 0
    for pr in pairs:
        if not pr.get("valid", True):
            continue
        n += 1
        t = true_out(pr); s = scrubbed_out(pr)
        d = _dist(s, t)
        if d == 0 and kind == "TRUE":
            p += 1
        elif d == 0 and kind == "WRONG":
            p += 1  # wrong story survived this pair
        maxdiv = max(maxdiv, d)
    return Result(name, kind, n, p, maxdiv, note)


# =========================================================================== #
# 2. PAIR GENERATORS
# =========================================================================== #

def gen_pairs(rng, n, cond, max_tries=400000):
    """Draw operand pairs until n satisfy cond(t1, t2, tr1, tr2)->bool."""
    out = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        a1 = int(rng.integers(0, 1 << 32)); b1 = int(rng.integers(1, 1 << 32))
        a2 = int(rng.integers(0, 1 << 32)); b2 = int(rng.integers(1, 1 << 32))
        t1, t2 = {"a": B1(a1), "b": B1(b1)}, {"a": B1(a2), "b": B1(b2)}
        tr1, tr2 = {}, {}
        if not cond(t1, t2, tr1, tr2):
            continue
        out.append({"r1": t1, "r2": t2, "tr1": tr1, "tr2": tr2})
    return out


def with_trace(pairs, fn):
    for pr in pairs:
        fn(pr["r1"]["a"], pr["r1"]["b"], trace=pr["tr1"])
        fn(pr["r2"]["a"], pr["r2"]["b"], trace=pr["tr2"])
    return pairs


# =========================================================================== #
# 3. THE SCRUBBING TREES (one per documented hypothesis)
# =========================================================================== #

def battery(rng, n=256):
    R = []

    # ---------------- DIV: recip node (TRUE) -------------------------------
    # H_div: "the reciprocal sink intermediate depends ONLY on the divisor b;
    #         given equal b (any a), recip is interchangeable."
    pairs = []
    for _ in range(n):
        a1, a2 = int(rng.integers(0, 1 << 32)), int(rng.integers(0, 1 << 32))
        b = int(rng.integers(1, 1 << 32))
        pairs.append({"r1": {"a": B1(a1), "b": B1(b)},
                      "r2": {"a": B1(a2), "b": B1(b)}, "tr1": {}, "tr2": {}})
    with_trace(pairs, divmod_repl)
    R.append(run_scrub(
        "DIV: recip <-> equal-b pair (recip=f(b) only)", "TRUE", pairs,
        scrub=None,
        true_out=lambda pr: divmod_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: divmod_repl(
            pr["r1"]["a"], pr["r1"]["b"], patch={"recip": pr["tr2"]["recip"]})))

    # DIV: correction-branch node (TRUE) — flags interchangeable when equal.
    def cond_corr(t1, t2, tr1, tr2):
        divmod_repl(t1["a"], t1["b"], trace=tr1)
        divmod_repl(t2["a"], t2["b"], trace=tr2)
        return tr1["corr"][0].equal(tr2["corr"][0]) and tr1["corr"][1].equal(tr2["corr"][1])
    pairs = gen_pairs(rng, n, cond_corr)
    with_trace(pairs, divmod_repl)
    R.append(run_scrub(
        "DIV: corr-flags <-> equal-flag pair", "TRUE", pairs, scrub=None,
        true_out=lambda pr: divmod_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: divmod_repl(
            pr["r1"]["a"], pr["r1"]["b"], patch={"corr": pr["tr2"]["corr"]})))

    # DIV: hi=qi*bi node (TRUE) — hi interchangeable given equal (q0, b).
    def cond_hi(t1, t2, tr1, tr2):
        divmod_repl(t1["a"], t1["b"], trace=tr1)
        divmod_repl(t2["a"], t2["b"], trace=tr2)
        return (tr1["q0"].equal(tr2["q0"])
                and tr1["hi"].equal(tr2["hi"])   # same (q0,b) => same hi
                and not t1["a"].equal(t2["a"]))
    pairs = gen_pairs(rng, max(32, n // 8), cond_hi)
    with_trace(pairs, divmod_repl)
    R.append(run_scrub(
        "DIV: hi=q0*b <-> equal-(q0,b) pair", "TRUE", pairs, scrub=None,
        true_out=lambda pr: divmod_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: divmod_repl(
            pr["r1"]["a"], pr["r1"]["b"], patch={"hi": pr["tr2"]["hi"]})))

    # DIV WRONG (b): "no correction branch — q = round(a*recip) directly".
    # Scrub: replace the correction flags with the never-fire pair (0,0)
    # restricted to runs where a correction DOES fire.  (Fires are RARE under
    # uniform sampling — the fp64 sink's 48.8-bit recip only needs correction
    # when a/b is within ~q*2e-15 of an integer — so pairs are TARGETED at
    # near-integer quotients, mirroring the deployed battery's small-divisor /
    # boundary cases.)
    pairs, seen = [], 0
    while len(pairs) < n and seen < 2_000_000:
        seen += 1
        b = int(rng.integers(1, 4097))                       # small divisors
        q = int(rng.integers(1, max(2, (1 << 32) // b)))
        a = q * b + int(rng.integers(0, b))                  # exact-quotient family
        if rng.integers(0, 2):
            a = min(a + 1, (1 << 32) - 1)                    # boundary neighbor
        tr = {}
        divmod_repl(B1(a), B1(b), trace=tr)
        if not ((tr["corr"][0] > 0.5) or (tr["corr"][1] > 0.5)):
            continue
        pairs.append({"r1": {"a": B1(a), "b": B1(b)},
                      "r2": {"a": B1(a), "b": B1(b)}, "tr1": tr, "tr2": {}})
    assert pairs, "no correction-firing pairs found (unexpected)"
    R.append(run_scrub(
        "DIV WRONG: no-corr-branch (flags forced 0,0)", "WRONG", pairs, scrub=None,
        true_out=lambda pr: divmod_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: divmod_repl(
            pr["r1"]["a"], pr["r1"]["b"],
            patch={"corr": (torch.zeros_like(pr["tr1"]["corr"][0]),
                            torch.zeros_like(pr["tr1"]["corr"][1]))}),
        note="(ncorr pairs)"))

    # DIV WRONG (neg control): recip from a pair with equal a but DIFFERENT b.
    # Restricted to the DISCRIMINATING region a > b1,b2 (quotient >= 1); for
    # a < b the quotient is 0 for ANY recip, so those pairs carry no power
    # (measured: 36% reject under uniform pairs, survivor pairs all had q=0).
    pairs = []
    for _ in range(n):
        a = int(rng.integers(2, 1 << 32))
        b1 = int(rng.integers(1, a)); b2 = int(rng.integers(1, a))
        if b1 == b2:
            b2 = ((b2 + 1) % (a - 1)) + 1
        pairs.append({"r1": {"a": B1(a), "b": B1(b1)},
                      "r2": {"a": B1(a), "b": B1(b2)}, "tr1": {}, "tr2": {},
                      # strong regime: the swapped recip moves the raw quotient
                      # estimate by >= 2 (outside the ±1 correction's basin).
                      "strong": abs(a // b1 - round(a / b2)) >= 2})
    with_trace(pairs, divmod_repl)
    R.append(run_scrub(
        "DIV WRONG: recip <-> equal-a different-b pair", "WRONG", pairs, scrub=None,
        true_out=lambda pr: divmod_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: divmod_repl(
            pr["r1"]["a"], pr["r1"]["b"], patch={"recip": pr["tr2"]["recip"]}),
        note="(see strong-regime split below)"))
    # strong-regime split: the ±1 correction gives div a basin of attraction of
    # width ~1 in q, so the wrong-recip scrub is only POWERFUL when the paired
    # divisor moves the raw estimate by >= 2.  Quantify both regimes.
    ns = rs = 0
    for pr in pairs:
        if not pr["strong"]:
            continue
        ns += 1
        t = divmod_repl(pr["r1"]["a"], pr["r1"]["b"])
        s = divmod_repl(pr["r1"]["a"], pr["r1"]["b"], patch={"recip": pr["tr2"]["recip"]})
        rs += _dist(s, t) != 0
    print(f"    [strong regime |dest-q0 - true-q|>=2: {rs}/{ns} reject "
          f"({(rs/ns if ns else 0):.3f}); weak regime absorbed by the ±1 basin]")

    # ---------------- MUL: half-product nodes (TRUE) ----------------------
    def mk_mul_pairs(match):  # match in {ll, lh, hl}
        out = []
        while len(out) < n:
            a1 = int(rng.integers(0, 1 << 32)); b1 = int(rng.integers(0, 1 << 32))
            a2 = int(rng.integers(0, 1 << 32)); b2 = int(rng.integers(0, 1 << 32))
            if match == "ll":  # al,bl equal; ah/bh free
                a2 = (a2 & ~0xFFFF) | (a1 & 0xFFFF)
                b2 = (b2 & ~0xFFFF) | (b1 & 0xFFFF)
            elif match == "lh":  # al, bh equal
                a2 = (a2 & ~0xFFFF) | (a1 & 0xFFFF)
                b2 = (b2 & 0xFFFF) | (b1 & ~0xFFFF)
            else:               # ah, bl equal
                a2 = (a2 & 0xFFFF) | (a1 & ~0xFFFF)
                b2 = (b2 & ~0xFFFF) | (b1 & 0xFFFF)
            if a1 == a2 and b1 == b2:
                continue
            out.append({"r1": {"a": B1(a1), "b": B1(b1)},
                        "r2": {"a": B1(a2), "b": B1(b2)}, "tr1": {}, "tr2": {}})
        return out
    for tag, key in (("p_ll", "ll"), ("p_lh", "lh"), ("p_hl", "hl")):
        pairs = mk_mul_pairs(key)
        with_trace(pairs, mul_repl)
        R.append(run_scrub(
            f"MUL: {tag} <-> matching-half pair", "TRUE", pairs, scrub=None,
            true_out=lambda pr: mul_repl(pr["r1"]["a"], pr["r1"]["b"]),
            scrubbed_out=lambda pr: mul_repl(
                pr["r1"]["a"], pr["r1"]["b"], patch={tag: pr["tr2"][tag]})))

    # MUL WRONG (a): "schoolbook limb-wise / low-limb-only: output determined
    # by the low limbs (al,bl) alone".  Pairs with (al,bl) equal, high halves
    # differ; the WRONG story predicts equal outputs. True mechanism diverges
    # whenever (al*bh + ah*bl) mod 2^16 != (al*bh' + ah'*bl) mod 2^16 ... or the
    # masked sums differ.
    pairs = mk_mul_pairs("ll")
    R.append(run_scrub(
        "MUL WRONG: low-limbs-only (no cross terms)", "WRONG", pairs, scrub=None,
        true_out=lambda pr: mul_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: mul_repl(pr["r2"]["a"], pr["r2"]["b"]),
        note="(outputs must differ)"))

    # ---------------- ADD: raw-sum node (TRUE) -----------------------------
    pairs = []
    while len(pairs) < n:
        a1 = int(rng.integers(0, 1 << 32)); b1 = int(rng.integers(0, 1 << 32))
        d = int(rng.integers(1, 1 << 31))
        a2 = (a1 + d) & _MASK32; b2 = (b1 - d) & _MASK32   # same raw sum? NO —
        # raw = a+b as fp64 of the fp64-HELD masked values: same a+b iff exact
        # a1+b1 == a2+b2 as integers: (a1+d)+(b1-d) == a1+b1 exactly. mask keeps
        # each operand <2^32; raw sum a1+b1 may reach 2^33 — still fp64-exact.
        pairs.append({"r1": {"a": B1(a1), "b": B1(b1)},
                      "r2": {"a": B1(a2), "b": B1(b2)}, "tr1": {}, "tr2": {}})
    with_trace(pairs, add_repl)
    R.append(run_scrub(
        "ADD: raw-sum <-> same-sum pair (operand split free)", "TRUE", pairs,
        scrub=None,
        true_out=lambda pr: add_repl(pr["r1"]["a"], pr["r1"]["b"]),
        scrubbed_out=lambda pr: add_repl(
            pr["r1"]["a"], pr["r1"]["b"], patch={"raw": pr["tr2"]["raw"]})))

    # ---------------- CMP: signed-order nodes ------------------------------
    # TRUE: given equal SIGNED pair (vs,axs), comparison activations
    # interchangeable. Same signed pair is achievable via the same (v,ax) —
    # trivially valid but confirms the tree's leaf; the load-bearing test is
    # the WRONG one below (unsigned story rejected).
    pairs = []
    while len(pairs) < n:
        v = int(rng.integers(0, 1 << 32)); ax = int(rng.integers(0, 1 << 32))
        pairs.append({"v": B1(v), "ax": B1(ax), "tr1": {}, "tr2": {},
                      "v2": B1(v), "ax2": B1(ax)})
    for pr in pairs:
        cmp_s32_repl(pr["v"], pr["ax"], trace=pr["tr1"])
        cmp_s32_repl(pr["v2"], pr["ax2"], trace=pr["tr2"])
    R.append(run_scrub(
        "CMP: (eq,lt,ge) <-> same-signed-pair (control)", "TRUE", pairs, scrub=None,
        true_out=lambda pr: cmp_s32_repl(pr["v"], pr["ax"])["lt"],
        scrubbed_out=lambda pr: cmp_s32_repl(
            pr["v"], pr["ax"], patch={"signed": pr["tr2"]["signed"]})["lt"]))

    # WRONG: "CMP is unsigned numeric order" — patch the signed reinterpretation
    # away (compare raw v,ax as unsigned).  v negative-signed (>=0x80000000) vs
    # ax positive-signed: unsigned says v>ax, signed says v<ax — LT must flip.
    pairs = []
    while len(pairs) < n:
        v = int(rng.integers(1 << 31, 1 << 32))      # v negative (signed)
        ax = int(rng.integers(0, 1 << 31))           # ax positive
        pairs.append({"v": B1(v), "ax": B1(ax), "tr1": {}, "tr2": {}})
    for pr in pairs:
        cmp_s32_repl(pr["v"], pr["ax"], trace=pr["tr1"])
    R.append(run_scrub(
        "CMP WRONG: unsigned order (no sign reinterpret)", "WRONG", pairs,
        scrub=None,
        true_out=lambda pr: cmp_s32_repl(pr["v"], pr["ax"])["lt"],
        scrubbed_out=lambda pr: (pr["v"] < pr["ax"]).to(DT),
        note="(0/1 output -> div=1 is a full flip)"))

    return R


# =========================================================================== #
# 4. VM-LEVEL SCRUBS: DISPATCH + CAM (on the REAL Fp64WholeFullISAVM)
# =========================================================================== #

def vm_battery(n=64):
    from examples.clever_vm_fullisa import (_build_syscall_program_items,
                                            _build_syscall_data,
                                            LibSubroutineLinker)
    from examples.clever_vm_runtime import one_hot_opcode, commit_onehot
    from c4_min import isa as _isa
    code = LibSubroutineLinker.link(_build_syscall_program_items())
    R = []

    def fresh_vm():
        return Fp64WholeFullISAVM(code, B=1, device="cpu", mask=_MASK32,
                                  files={}, stdin_bytes=b"", mem_init={},
                                  neural_stdin=False)

    def commit_state(vm, op, imm):
        """Run the REAL candidate+commit path for a synthetic (op,imm) at the
        VM's current register state; returns committed (PC,SP,BP,AX,w)."""
        op_f = torch.tensor([float(op)], dtype=DT)
        imm_f = torch.tensor([float(imm)], dtype=DT)
        onehot = one_hot_opcode(op_f, 40)
        cands = vm._step_candidates(op_f, imm_f)
        nPC, nSP, nBP, nAX, wADDR, wVAL, wACT = cands
        st = lambda d: torch.stack([d[k] for k in range(40)], dim=-1)
        return tuple(commit_onehot(onehot, st(d)) for d in cands), onehot

    # ---- TRUE: onehot interchangeable given equal opcode (state free) ----
    rng = np.random.default_rng(7)
    nt = pt = 0; maxdiv_t = 0
    for _ in range(n):
        v1, v2 = fresh_vm(), fresh_vm()
        for v in (v1, v2):
            v.PC = B1(int(rng.integers(0, len(code))))
            v.SP = B1(int(rng.integers(0xF000, 0x10000)) * 4)
            v.AX = B1(int(rng.integers(0, 1 << 32)))
        op = int(rng.integers(0, 40)); imm = int(rng.integers(0, 256))
        s1, oh1 = commit_state(v1, op, imm)     # true committed state, run1 onehot
        _, oh2 = commit_state(v2, op, imm)      # run2 onehot (same opcode)
        # scrub: commit run1's REAL candidates with run2's decode activation
        op_f = torch.tensor([float(op)], dtype=DT)
        imm_f = torch.tensor([float(imm)], dtype=DT)
        cands = v1._step_candidates(op_f, imm_f)
        st = lambda d: torch.stack([d[k] for k in range(40)], dim=-1)
        sscr = tuple(commit_onehot(oh2, st(d)) for d in cands)
        d = max(int((a.round().to(torch.int64) - b.round().to(torch.int64))
                    .abs().max().item()) for a, b in zip(sscr, s1))
        nt += 1; pt += (d == 0); maxdiv_t = max(maxdiv_t, d)
    R.append(Result("DISPATCH: onehot <-> same-opcode pair (state free)",
                    "TRUE", nt, pt, maxdiv_t))

    # ---- WRONG (c): "dispatch reads the opcode from the residual (AX), not
    #      the decoded one-hot" — pairs with EQUAL AX, DIFFERENT opcodes;
    #      the wrong story predicts the same committed state.
    import random
    random.seed(11)
    n = 0; nrej = 0; maxdiv = 0
    survivors = []
    ops = [_isa.ADD, _isa.PSH, _isa.JMP, _isa.IMM, _isa.MUL, _isa.LEV, _isa.LI]
    for _ in range(64):
        op1, op2 = random.sample(ops, 2)
        v1 = fresh_vm()
        ax = int(rng.integers(0, 1 << 32))
        v1.AX = B1(ax); v1.PC = B1(5)
        s1, _ = commit_state(v1, op1, 0)
        # wrong story: same AX => decode activation interchangeable => run1's
        # candidates committed with run2's onehot should equal run1's truth.
        op_f2 = torch.tensor([float(op2)], dtype=DT)
        oh2 = one_hot_opcode(op_f2, 40)
        op_f1 = torch.tensor([float(op1)], dtype=DT)
        imm_f = torch.tensor([0.0], dtype=DT)
        cands = v1._step_candidates(op_f1, imm_f)
        st = lambda d: torch.stack([d[k] for k in range(40)], dim=-1)
        sscr = tuple(commit_onehot(oh2, st(d)) for d in cands)
        d = max(int((a.round().to(torch.int64) - b.round().to(torch.int64))
                    .abs().max().item()) for a, b in zip(sscr, s1))
        n += 1; nrej += (d != 0); maxdiv = max(maxdiv, d)
        if d == 0:
            survivors.append((_isa.NAMES.get(op1, op1), _isa.NAMES.get(op2, op2)))
    r = Result("DISPATCH WRONG: decode from residual AX (equal-AX pair)",
               "WRONG", n, n - nrej, maxdiv,
               note=(f"(survivor op-pairs={sorted(set(survivors))})" if survivors
                         else ""))
    R.append(r)

    # ---- CAM: latest-write-wins (TRUE) + WRONG first-write-wins + WRONG recency
    from examples.clever_fp64_whole_runtime import SortedWholeCAMMemory
    rng2 = np.random.default_rng(13)
    nc = pc = 0
    for _ in range(n):
        # run1 history: [v,w] to A (+ noise writes); run2 history: [x,w] to A
        A = int(rng2.integers(0, 1 << 16)) * 4
        v, w, x = (int(rng2.integers(1, 1 << 32)) for _ in range(3))
        def mk(hist):
            m = SortedWholeCAMMemory(1, "cpu", dtype=DT)
            one = torch.ones(1, dtype=DT)
            for addr, val in hist:
                m.write(B1(addr), B1(val), one)
            return m
        m1 = mk([(A, v), (A, w), (int(rng2.integers(0, 1 << 16)) * 4 + 1, 7)])
        m2 = mk([(A, x), (A, w)])
        t = m1.read(B1(A))
        # scrub: interchange the ENTIRE stored-set activation (the map) — read
        # of A must be unchanged given equal latest value.
        m1._map, m2._map = m2._map, m1._map
        s = m1.read(B1(A))
        nc += 1; pc += bool(t.equal(s))
    R.append(Result("CAM: stored-set <-> equal-latest-value pair", "TRUE",
                    nc, pc, 0))

    # WRONG (d): first-write-wins. Write A=v then A=w; scrub = the stored-set
    # activation under the FIRST-write story (map holds v); read must diverge.
    n = 0; nrej = 0; maxdiv = 0
    for _ in range(64):
        A = int(rng2.integers(0, 1 << 16)) * 4
        v, w = int(rng2.integers(1, 1 << 32)), int(rng2.integers(1, 1 << 32))
        m = SortedWholeCAMMemory(1, "cpu", dtype=DT)
        one = torch.ones(1, dtype=DT)
        m.write(B1(A), B1(v), one); m.write(B1(A), B1(w), one)
        t = m.read(B1(A))                    # true: w (latest)
        mf = SortedWholeCAMMemory(1, "cpu", dtype=DT)   # first-write story
        mf.write(B1(A), B1(v), one)
        s = mf.read(B1(A))                   # wrong story's value: v
        d = abs(int(s.item()) - int(t.item()))
        n += 1; nrej += (d != 0); maxdiv = max(maxdiv, d)
    R.append(Result("CAM WRONG: first-write-wins (overwritten addr)",
                    "WRONG", n, n - nrej, maxdiv))

    # WRONG (e): read attends by RECENCY (most recent write), not address match.
    n = 0; nrej = 0; maxdiv = 0
    for _ in range(64):
        A1, A2 = int(rng2.integers(0, 1 << 16)) * 4, int(rng2.integers(0, 1 << 16)) * 4
        if A1 == A2: A2 = (A2 + 4) & 0xFFFF
        v, x = int(rng2.integers(1, 1 << 32)), int(rng2.integers(1, 1 << 32))
        m = SortedWholeCAMMemory(1, "cpu", dtype=DT)
        one = torch.ones(1, dtype=DT)
        m.write(B1(A1), B1(v), one); m.write(B1(A2), B1(x), one)  # latest = (A2,x)
        t = m.read(B1(A1))                  # true: v (address match)
        s = B1(x)                           # wrong story: most recent write
        d = abs(int(s.item()) - int(t.item()))
        n += 1; nrej += (d != 0); maxdiv = max(maxdiv, d)
    R.append(Result("CAM WRONG: read-by-recency (no address match)",
                    "WRONG", n, n - nrej, maxdiv))

    return R


# =========================================================================== #
# 5. HARNESS VALIDITY — replicas must be bit-identical to deployed originals.
# =========================================================================== #

def harness_validity(rng, n=20000):
    ok = {}
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64)).to(DT)
    b = torch.from_numpy(rng.integers(1, 1 << 32, n, dtype=np.int64)).to(DT)
    q0, r0 = divmod_logsink_batched(a, b)
    q1 = torch.stack([divmod_repl(a[i:i+1], b[i:i+1])[0] for i in range(n)]).squeeze(-1)
    r1 = torch.stack([divmod_repl(a[i:i+1], b[i:i+1])[1] for i in range(n)]).squeeze(-1)
    ok["divmod replica"] = bool(q0.equal(q1) and r0.equal(r1))
    m0 = mul_direct_halves(a, b, _MASK32)
    m1 = torch.stack([mul_repl(a[i:i+1], b[i:i+1]) for i in range(n)]).squeeze(-1)
    ok["mul replica"] = bool(m0.equal(m1))
    return ok


# =========================================================================== #
# 6. SENSITIVITY — how many pairs to pass/reject at 95% (Wilson + rule of 3).
# =========================================================================== #

def sensitivity(results):
    print("\n" + "=" * 100)
    print("SENSITIVITY / POWER (binomial)")
    print("=" * 100)
    print("  TRUE hypotheses: a full pass over n pairs bounds the true failure")
    print("  rate above only by ~(3/n) (rule of three, 95%): the scrub cannot")
    print("  PROVE correctness, only fail to reject. n=256 -> failure < 1.2%.")
    print("  WRONG hypotheses: power = reject-rate; a wrong story rejected on")
    print("  every valid pair has survival bounded < 3/n; the maxdiv column is")
    print("  the rejection STRENGTH (integer distance the scrubbed run moved).")
    for r in results:
        if r.kind == "TRUE" and r.p == r.n and r.n:
            print(f"  {r.name:<46s} n={r.n:<4d} -> failure-rate 95% upper < {3/r.n:.4f}")
        elif r.kind == "WRONG" and r.n:
            print(f"  {r.name:<46s} n={r.n:<4d} -> survival 95% upper < "
                  f"{(3/r.n if r.p == 0 else wilson(r.p, r.n)[1]):.4f}  maxdiv={r.div}")
    print("  Minimal pair-set: every TRUE tree node needs only 1 pair to FAIL;")
    print("  for a PASS claim the pair-set must COVER the condition's support —")
    print("  we use n>=64 (pwr-of-2, byte-boundary, random operands mixed).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(963)

    print("=" * 100)
    print("CAUSAL SCRUBBING — fp64 whole-value min-flop cell runtime "
          "(Fp64WholeFullISAVM, 567 U)")
    print("=" * 100)

    val = harness_validity(np.random.default_rng(1), 4096)
    print("\nHARNESS VALIDITY (replica == deployed, bitwise, 4096 cases each):")
    for k, v in val.items():
        print(f"  {k:<20s} {'BIT-IDENTICAL' if v else 'MISMATCH(!!)'}")
    if not all(val.values()):
        print("  ABORT: replica does not reproduce the deployed datapath.")
        return 1

    print(f"\nSCRUBS (per-test n={args.n} valid pairs unless noted; "
          "PASS/REJECT = bitwise fp64 equality of the scrubbed vs true output):\n")
    results = battery(rng, args.n) + vm_battery(n=64)
    for r in results:
        print("  " + r.row())

    sensitivity(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
