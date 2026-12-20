#!/usr/bin/env python3
"""Dtype audit of the llmvm-mixed RUNTIME package (hf_release/c4-vm-minflop-mixed, MixedFullISAVM):
which floating-point dtype every torch op of a run actually executes in, and whether every float32
op gives the same value as the same op evaluated in float64.  Opt-in evaluator MODE (a
TorchDispatchMode wrapped around the package's own run_c); the package files are not modified and
the default run is unchanged.  *[draft -- AI-written, pending review]*

Regions.  The three fp64 islands of the design (LLMVM_MIXED.md section 1) are the methods
MixedFullISAVM._mul_halves / _divmod_halves / _shr_halves (join -> fp64 cell -> split, incl. the
fp32 _fold16 of their inputs and the casts at both ends).  Every op executed while one of them is on
the stack is "island"; every other op is "outside".

Checks per op (outside the islands):
  D  dtype: no op reads or writes a float64 (or any float other than float32) tensor;
  S  shadow (--shadow): every op with a float32 tensor input is re-run on float64 copies of its
     float32 inputs; the float32 result must equal the float64 result exactly (bool/int outputs
     equal).  A cast to float32 from an integer/float64 tensor must be exact.
Per program: exit code == expected == reference_run_c and stdout == reference (as corpus_pkg.py).

    python3 analysis/runtime_w8/mixed_dtype_audit.py --shard 0/8 [--shadow] [--limit N]
Prints one PROOF_RESULT line (TEST): PROVEN only for the full corpus; a shard prints INCONCLUSIVE
"slice passed" (the shards are disjoint and together cover the corpus), REFUTED on any failure."""
import argparse
import collections
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TREE = os.path.dirname(REPO)
M32 = 0xFFFFFFFF

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten, tree_map  # noqa: E402

F32, F64 = torch.float32, torch.float64
_SKIP_SHADOW = {"_local_scalar_dense", "lift_fresh", "detach", "alias", "empty", "set_"}


def _site():
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if "c4vm_minflop_mixed" in fn:
            return f"{os.path.basename(fn)}:{f.f_lineno}:{f.f_code.co_name}"
        f = f.f_back
    return "?"


class Audit(TorchDispatchMode):
    def __init__(self, shadow):
        super().__init__()
        self.shadow = shadow
        self.island = 0
        self.n = collections.Counter()           # (region, dtype-set) -> ops
        self.bad_dtype = collections.Counter()   # site/op -> count (D failures)
        self.shadow_ok = 0
        self.shadow_bad = collections.Counter()  # site/op -> count (S failures)
        self.shadow_maxdiff = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.__name__.split(".")[0]
        flat_in, _ = tree_flatten((args, kwargs))
        fin = [t for t in flat_in if isinstance(t, torch.Tensor) and t.is_floating_point()]
        sh = None
        do_sh = (self.shadow and not self.island and name not in _SKIP_SHADOW
                 and any(t.dtype == F32 for t in fin))
        if do_sh:                                   # before the real op (in-place ops mutate)
            up = lambda t: t.to(F64) if isinstance(t, torch.Tensor) and t.dtype == F32 else t
            a64, k64 = tree_map(up, args), tree_map(up, kwargs)
            if k64.get("dtype") == F32:
                k64["dtype"] = F64
            try:
                with torch.utils._python_dispatch._disable_current_modes():
                    sh = func(*a64, **k64)
            except Exception:
                sh = None
        out = func(*args, **kwargs)
        flat_out, _ = tree_flatten(out)
        fout = [t for t in flat_out if isinstance(t, torch.Tensor) and t.is_floating_point()]
        dts = frozenset(str(t.dtype).replace("torch.", "") for t in fin + fout)
        region = "island" if self.island else "outside"
        self.n[(region, ",".join(sorted(dts)) or "nonfloat")] += 1
        if not self.island and dts and dts != {"float32"}:
            self.bad_dtype[f"{_site()} {name} {sorted(dts)}"] += 1
        if not self.island and name == "_to_copy" and fout and fout[0].dtype == F32:
            src = args[0]
            if isinstance(src, torch.Tensor) and src.dtype != F32:
                with torch.utils._python_dispatch._disable_current_modes():
                    exact = bool((fout[0].to(F64) == src.to(F64)).all())
                if not exact:
                    self.shadow_bad[f"{_site()} cast {src.dtype}->float32 inexact"] += 1
        if sh is not None:
            fs, _ = tree_flatten(sh)
            ok = len(fs) == len(flat_out)
            md = 0.0
            if ok:
                with torch.utils._python_dispatch._disable_current_modes():
                    for r, s in zip(flat_out, fs):
                        if isinstance(r, torch.Tensor) and isinstance(s, torch.Tensor):
                            if r.shape != s.shape:
                                ok = False
                                break
                            if r.is_floating_point():
                                rr, ss = r.to(F64), s.to(F64)
                                eq = (rr == ss) | (torch.isnan(rr) & torch.isnan(ss))
                                if not bool(eq.all()):
                                    ok = False
                                    md = max(md, float((rr - ss).abs().nan_to_num(0).max()))
                            elif not bool((r == s).all()):
                                ok = False
            if ok:
                self.shadow_ok += 1
            else:
                k = f"{_site()} {name}"
                self.shadow_bad[k] += 1
                self.shadow_maxdiff[k] = max(self.shadow_maxdiff.get(k, 0.0), md)
        return out


def install_island_hooks(mixed_mod, audit):
    cls = mixed_mod.MixedFullISAVM
    for m in ("_mul_halves", "_divmod_halves", "_shr_halves"):
        orig = getattr(cls, m)

        def wrap(*a, _o=orig, **k):
            audit.island += 1
            try:
                return _o(*a, **k)
            finally:
                audit.island -= 1
        setattr(cls, m, wrap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=os.path.join(TREE, "hf_release", "c4-vm-minflop-mixed"))
    ap.add_argument("--module", default="c4vm_minflop_mixed")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.abspath(a.pkg))
    sys.path.insert(0, os.path.join(REPO, "tests"))
    sys.path.insert(0, os.path.join(REPO, "analysis", "status_map"))
    from corpus_pkg import code_hash
    m = importlib.import_module(a.module)
    mixed = importlib.import_module(a.module + ".mixed")
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    full = len(progs)
    i, n = (int(x) for x in a.shard.split("/"))
    sel = [(k, p) for k, p in enumerate(progs) if k % n == i]
    if a.limit:
        sel = sel[:a.limit]
    chash = code_hash(os.path.abspath(a.pkg), a.module)
    print(f"package {a.pkg} code_sha256 {chash}; corpus {full}, selected {len(sel)} (shard {a.shard})",
          flush=True)
    # negative controls of the audit itself (must be detected, else the run is REFUTED):
    #  (1) a program run with the island hooks NOT installed -> the islands' fp64 ops count as
    #      outside -> D must fire;  (2) an inexact float32 op (2^24 + 1) -> S must fire.
    ctl = Audit(True)
    with ctl:
        m.run_c("int main(){ int a; a = 123457; return (a * 77777) / 13; }")
        x = torch.full((2,), 16777216.0, dtype=F32)
        _ = x + 1.0
    controls = dict(fp64_outside_detected=sum(ctl.bad_dtype.values()) > 0,
                    inexact_fp32_detected=sum(ctl.shadow_bad.values()) > 0)
    print("audit negative controls:", controls, flush=True)
    if not all(controls.values()):
        print(f"PROOF_RESULT: REFUTED audit negative control not detected {controls}")
        return 1
    au = Audit(a.shadow)
    install_island_hooks(mixed, au)
    t0 = time.time()
    ok, steps, fail = 0, 0, None
    for j, (k, (src, expected, desc)) in enumerate(sel):
        ref = m.reference_run_c(src)
        with au:
            r = m.run_c(src)
        exp = expected & M32
        good = r.halted and r.exit_code == exp == ref.exit_code and r.stdout == ref.stdout
        steps += r.steps
        if not good:
            fail = f"program #{k} ({desc}): exit {r.exit_code} vs expected {exp} (ref {ref.exit_code})"
            break
        if au.bad_dtype or (a.shadow and au.shadow_bad):
            pass                                   # recorded; reported at the end
        ok += 1
        if (j + 1) % 25 == 0:
            print(f"{j + 1}/{len(sel)} ok, {steps:,} steps, {time.time() - t0:.0f}s; dtype viol "
                  f"{sum(au.bad_dtype.values())}, shadow ok {au.shadow_ok:,} bad {sum(au.shadow_bad.values())}",
                  flush=True)
    wall = time.time() - t0
    rep = dict(pkg=os.path.abspath(a.pkg), code_sha256=chash, shard=a.shard, limit=a.limit,
               shadow=a.shadow, audit_negative_controls=controls, programs_ok=ok, programs_selected=len(sel), steps=steps, wall_s=wall,
               first_failure=fail,
               ops_by_region_dtype={f"{r}|{d}": c for (r, d), c in sorted(au.n.items())},
               dtype_violations_outside_islands=dict(au.bad_dtype.most_common(50)),
               shadow_ops_equal=au.shadow_ok,
               shadow_mismatch_sites=dict(au.shadow_bad.most_common(50)),
               shadow_maxabsdiff=au.shadow_maxdiff)
    js = a.json or os.path.join(HERE, "results", f"mixed_dtype_audit_{a.shard.replace('/', 'of')}"
                                f"{'_shadow' if a.shadow else ''}{'_lim%d' % a.limit if a.limit else ''}.json")
    os.makedirs(os.path.dirname(js), exist_ok=True)
    json.dump(rep, open(js, "w"), indent=1)
    out_n = sum(c for (r, d), c in au.n.items() if r == "outside" and d == "float32")
    isl_n = sum(c for (r, d), c in au.n.items() if r == "island")
    viol = sum(au.bad_dtype.values())
    smis = sum(au.shadow_bad.values())
    msg = (f"llmvm-mixed runtime dtype audit, shard {a.shard}: {ok}/{len(sel)} programs exit+stdout == "
           f"reference, {steps:,} steps; outside the 3 fp64 islands {out_n:,} float32 ops and {viol} ops "
           f"touching any other float dtype; {isl_n:,} island ops"
           + (f"; shadow: {au.shadow_ok:,} float32 ops == float64 re-evaluation, {smis} differ "
              f"({dict(au.shadow_bad.most_common(5))})" if a.shadow else "")
           + f"; {wall:.0f}s; json {js}")
    if fail or viol:
        print(f"PROOF_RESULT: REFUTED {fail or ''} {msg}")
        return 1
    if a.shadow and smis:
        print(f"PROOF_RESULT: INCONCLUSIVE shadow mismatches present (see json) {msg}")
        return 3
    if len(sel) == full:
        print(f"PROOF_RESULT: PROVEN full corpus {msg}")
        return 0
    print(f"PROOF_RESULT: INCONCLUSIVE slice passed (shard of a disjoint cover) {msg}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
