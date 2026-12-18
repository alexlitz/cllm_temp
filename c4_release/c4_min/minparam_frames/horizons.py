"""horizons.py -- every position/distance horizon of the frame networks, derived and tested.
*[draft -- AI-written, pending review]*  docs/HORIZONS.md

Subcommands
  heads   For every build and every attention-head family, the single-matching-entry weight
          w(d) = softmax1 weight of one support row at distance d, computed with the CPU
          evaluator's own float operations (logit = fl(s - rho*fl(min(d, dcap))), s = T/2).
          Reports, by exact search over d in [0, 2^63): the last d with w == 1, the d with
          w == 1/2 (if any) and the first d with w == 0.  DERIVED from the real constants.
  run     Teacher-forced run of one program on one build (core.Runner, fast evaluator) with
            --start S      the row index of the first token (late start),
            --gap G        G extra rows inserted between the program/input prompt and SEED
                           (every prompt row -- code entries, input rows -- is then >= G rows
                           older than any execution row: "code / input read after G rows"),
            --age D --age-after-step k
                           after the END row of step k every cached memory-head entry is
                           aged by D rows (row r_i -> r_i - D): a word written before step k
                           is read at distance >= D ("word read after D rows"),
          and compares every next-token argmax with the reference stream.  --residual-ref also
          runs the same program at start 0 without gap/age and compares every residual lane
          except the position lanes (P, PM, PIN, NEGX) row by row, bit for bit.
  sweep   run over a list of (build, program, start, gap, age) cases -> one JSON (resumable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT.parent / "hf_release/c4-vm-minflop", ROOT / "tests"):
    sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

DOOM = dict(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
DOOM_B = dict(io="tool", signed_divmod=True, unbounded=False, fetch24=True, ext_io=True)

# name -> (module, build kwargs, moe)
BUILDS = {}
for _k in ("fp64", "fp32", "mixed"):
    BUILDS[f"{_k}-b"] = (_k, dict(), False)
    BUILDS[f"{_k}-u"] = (_k, dict(unbounded=True), False)
    BUILDS[f"{_k}-neural-b"] = (_k, dict(io="neural"), False)
    BUILDS[f"{_k}-neural-u"] = (_k, dict(io="neural", unbounded=True), False)
    BUILDS[f"{_k}-tool-u"] = (_k, dict(io="tool", unbounded=True), False)
    BUILDS[f"{_k}-doom"] = (_k, DOOM, False)
    BUILDS[f"{_k}-doom-b"] = (_k, DOOM_B, False)
    BUILDS[f"{_k}-doom-moe"] = (_k, DOOM, True)
_CACHE = {}


def get(name):
    if name not in _CACHE:
        kind, kw, moe = BUILDS[name]
        import importlib
        M = importlib.import_module(f"c4_min.minparam_frames.{kind}")
        spec = M.build(**kw)
        if moe:
            from c4_min.minparam_frames.moe import moe_spec
            spec = moe_spec(spec)
        _CACHE[name] = (spec, spec.compile())
    return _CACHE[name]


# ----------------------------------------------------------------------------- heads --
def _weight(dt, s, rho, cap, d):
    dd = min(d, cap) if cap else d
    l = dt(s) - dt(rho) * np.array([dd], dtype=np.int64).astype(dt)[0]
    m = max(dt(0.0), l)
    e = np.exp(l - m)
    return float(e / (np.exp(-m) + e))


def _first(pred, lo=0, hi=2 ** 63 - 1):
    """smallest d in [lo, hi] with pred(d) (pred monotone false->true); None if none"""
    if not pred(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def head_table(name):
    from c4_min.minparam_frames.evict import support_score
    spec, _ = get(name)
    dt = spec.dtype
    fams = {}
    for L in spec.sub[0::2]:
        for h in L:
            key = (h.role, support_score(h), float(h.rho), int(getattr(h, "dcap", 0) or 0))
            fams[key] = fams.get(key, 0) + 1
    rows = []
    with np.errstate(over="ignore", under="ignore"):
        for (role, s, rho, cap), n in sorted(fams.items()):
            r = dict(role=role, heads=n, T=2 * s, rho=rho, dcap=cap or None)
            if rho == 0:
                r.update(exact_max="no distance term", half=None, zero_from=None)
            else:
                notone = _first(lambda d: _weight(dt, s, rho, cap, d) != 1.0)
                r["exact_max"] = None if notone is None else notone - 1      # None: exact at every d
                lt = _first(lambda d: _weight(dt, s, rho, cap, d) <= 0.5)
                r["half"] = lt if lt is not None and _weight(dt, s, rho, cap, lt) == 0.5 else None
                r["zero_from"] = _first(lambda d: _weight(dt, s, rho, cap, d) == 0.0)
            rows.append(r)
    return dict(build=name, fingerprint=spec.fingerprint()[:8], dtype=np.dtype(dt).name,
                pos_mod=spec.pos_mod, heads=rows)


# ------------------------------------------------------------------------------- run --
def programs():
    from c4_min import isa
    I = isa.Instr
    return {
        # SI stores 42 at 300 (step 3), LI reads mem[300] at step 5 (memory head, not stack top)
        "addsi": [I(isa.IMM, 300), I(isa.PSH, 0), I(isa.IMM, 42), I(isa.SI, 0), I(isa.IMM, 300),
                  I(isa.LI, 0), I(isa.HALT, 0)],
        # two writes to one word (42, then 43), then a read: with both entries aged past the
        # memory cap the full cache (no eviction) has two equal-logit entries
        "rewrite": [I(isa.IMM, 300), I(isa.PSH, 0), I(isa.IMM, 42), I(isa.SI, 0), I(isa.IMM, 300),
                    I(isa.PSH, 0), I(isa.IMM, 43), I(isa.SI, 0), I(isa.IMM, 300), I(isa.LI, 0),
                    I(isa.HALT, 0)],
        # loop: 40 iterations of a counter kept in memory word 0x20000 (LI/SI every iteration),
        # plus a word written once at the start (0x20004 = 7) and read at the end
        "loop": _loop_prog(),
    }


_C88 = {}


def get_prog(name):
    """a built-in program (programs()) or "c88:<k>": the k-th corpus88 program (None if the
    frame adapter does not support it)"""
    if name.startswith("c88:"):
        if not _C88:
            from c4_min.minparam_frames.validate_corpus import programs as VP
            for k, (pid, desc, exp, code, reasons) in enumerate(VP("88")):
                _C88[k] = None if reasons else code
        return _C88[int(name[4:])]
    return programs()[name]


def _loop_prog():
    from c4_min import isa
    I = isa.Instr
    A, B = 0x20000, 0x20004
    p = [I(isa.IMM, B), I(isa.PSH, 0), I(isa.IMM, 7), I(isa.SI, 0),       # 0..3  mem[B] = 7
         I(isa.IMM, A), I(isa.PSH, 0), I(isa.IMM, 40), I(isa.SI, 0)]       # 4..7  mem[A] = 40
    top = len(p)                                                           # 8
    p += [I(isa.IMM, A), I(isa.PSH, 0), I(isa.IMM, A), I(isa.LI, 0),       # 8..11 push A; AX = mem[A]
          I(isa.PSH, 0), I(isa.IMM, 1), I(isa.SUB, 0), I(isa.SI, 0),       # 12..15 mem[A] = AX - 1
          I(isa.BNZ, top),                                                 # 16 loop while != 0
          I(isa.IMM, B), I(isa.LI, 0), I(isa.HALT, 0)]                     # 17..19 AX = mem[B]
    return p


def _reference(code, signed, fetch24):
    from c4_min.minparam_frames import codec as C, run as R
    from c4_min import validate_autonomous_corpus88 as V
    old = V.SIGNED_DIVMOD
    V.SIGNED_DIVMOD = bool(signed)          # the build's DIV/MOD semantics (Doom builds: signed)
    try:
        ref, exp = R.reference_tokens(code)
    finally:
        V.SIGNED_DIVMOD = old
    return ref, [t - C.VBASE for t in exp], [t - C.VBASE for t in C.build_prompt(code, fetch24=fetch24)]


POS_LANES = ("P", "PM", "PIN", "NEGX")


def run_case(build, code, start=0, gap=0, age=0, age_after_step=None, evict=True, mode="fast",
             want_hashes=False):
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.core import Runner
    spec, comp = get(build)
    kw = BUILDS[build][1]
    # I/O builds run the plain frame protocol here (programs without I/O: no input section)
    ref, exp, prompt = _reference(code, kw.get("signed_divmod", False), kw.get("fetch24", False))
    F = C.FRAME
    run = Runner(comp, mode=mode, step_lane="ROLE_END_0", evict=evict and mode == "fast", start_pos=start)
    mask = np.ones(len(comp.spec.lanes) if hasattr(comp, "spec") else len(spec.lanes), bool)
    for l in POS_LANES:
        if l in spec.lanes:
            mask[spec.lanes[l]] = False
    hashes = []
    seed_at = prompt.index(C.L_SEED)
    nxt = None
    for i, t in enumerate(prompt):
        if i == seed_at and gap:
            run.start += gap                    # rows seed_at.. are G rows later
        nxt = run.feed(t)
        if want_hashes:
            hashes.append(hashlib.sha1(run.last_x[mask].tobytes()).hexdigest())
    bad = None
    ends = 0
    for i in range(len(exp)):
        if nxt != exp[i]:
            bad = dict(index=i, step=i // F, offset=i % F, got=int(nxt), expected=int(exp[i]))
            break
        if exp[i] == C.L_HALT:
            break
        nxt = run.feed(exp[i])
        if want_hashes:
            hashes.append(hashlib.sha1(run.last_x[mask].tobytes()).hexdigest())
        if exp[i] == C.L_END:
            if age and ends == age_after_step:
                _age_memory(run, comp, age)
            ends += 1
    return dict(exact=bad is None, first_bad=bad, tokens=len(exp), rows=run.n,
                last_row=run.start + run.n - 1, hashes=hashes if want_hashes else None)


def _age_memory(run, comp, D):
    for li, lc in enumerate(run.cache):
        if lc is None:
            continue
        for hi, c in enumerate(lc):
            if comp.layers[li][1]["heads"][hi]["h"].role != "memory":
                continue
            if "ents" in c:
                for b in [c["ents"]] + list(c["cam"].values()):
                    b[:] = [(e[0] - D,) + tuple(e[1:]) for e in b]
            else:                               # dense cache
                raise ValueError("ageing is implemented on the fast cache")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("heads")
    a1.add_argument("--builds", nargs="*", default=None)
    a1.add_argument("--out", type=Path)
    a2 = sub.add_parser("run")
    a2.add_argument("--build", required=True)
    a2.add_argument("--prog", default="addsi")
    a2.add_argument("--start", type=lambda s: int(eval(s)), default=0)
    a2.add_argument("--gap", type=lambda s: int(eval(s)), default=0)
    a2.add_argument("--age", type=lambda s: int(eval(s)), default=0)
    a2.add_argument("--age-after-step", type=int, default=3)
    a2.add_argument("--no-evict", action="store_true")
    a2.add_argument("--residual-ref", action="store_true")
    a3 = sub.add_parser("sweep")
    a3.add_argument("--cases", type=Path, required=True, help="JSON list of case dicts")
    a3.add_argument("--out", type=Path, required=True)
    a3.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.cmd == "heads":
        names = a.builds or [n for n in BUILDS if not n.endswith("-moe")]
        res = []
        for n in names:
            t = head_table(n)
            res.append(t)
            print(json.dumps(t), flush=True)
        if a.out:
            a.out.write_text(json.dumps(res, indent=1))
    elif a.cmd == "run":
        progs = programs()
        r = run_case(a.build, progs[a.prog], a.start, a.gap, a.age, a.age_after_step,
                     evict=not a.no_evict, want_hashes=a.residual_ref)
        if a.residual_ref:
            r0 = run_case(a.build, progs[a.prog], 0, 0, 0, None, evict=not a.no_evict, want_hashes=True)
            n = min(len(r["hashes"]), len(r0["hashes"]))
            diff = next((i for i in range(n) if r["hashes"][i] != r0["hashes"][i]), None)
            r["residual_equal_to_start0"] = diff is None and len(r["hashes"]) == len(r0["hashes"])
            r["first_residual_diff_row"] = diff
        r.pop("hashes", None)
        print(json.dumps(dict(build=a.build, prog=a.prog, start=a.start, gap=a.gap, age=a.age,
                              evict=not a.no_evict, **r)))
    else:
        sweep(a.cases, a.out, a.shard)


_REF = {}


def sweep(cases_path, out, shard="0/1"):
    cases = json.loads(cases_path.read_text())
    si, sn = map(int, shard.split("/"))
    cases = [x for i, x in enumerate(cases) if i % sn == si]
    done = json.loads(out.read_text()) if out.exists() else {}
    progs = programs()
    for c in cases:
        key = json.dumps(c, sort_keys=True)
        if key in done:
            continue
        t0 = time.time()
        try:
            r = run_case(c["build"], get_prog(c["prog"]), int(c.get("start", 0)), int(c.get("gap", 0)),
                         int(c.get("age", 0)), c.get("age_after_step", 3), evict=c.get("evict", True),
                         want_hashes=c.get("residual_ref", False))
            if c.get("residual_ref"):
                rk = (c["build"], c["prog"], c.get("evict", True))
                if rk not in _REF:
                    _REF[rk] = run_case(c["build"], get_prog(c["prog"]), 0, 0, 0, None,
                                        evict=c.get("evict", True), want_hashes=True)
                r0 = _REF[rk]
                n = min(len(r["hashes"]), len(r0["hashes"]))
                diff = next((i for i in range(n) if r["hashes"][i] != r0["hashes"][i]), None)
                r["residual_equal_to_start0"] = diff is None and len(r["hashes"]) == len(r0["hashes"])
                r["first_residual_diff_row"] = diff
            r.pop("hashes", None)
        except Exception as e:  # noqa
            r = dict(exact=False, error=repr(e)[:300])
        r["fingerprint"] = get(c["build"])[0].fingerprint()[:8]
        r["seconds"] = round(time.time() - t0, 1)
        done[key] = dict(case=c, **r)
        print(json.dumps(done[key]), flush=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(done, indent=1))
        tmp.rename(out)


if __name__ == "__main__":
    main()
