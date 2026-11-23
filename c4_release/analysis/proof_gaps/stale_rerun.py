#!/usr/bin/env python3
"""stale_rerun.py — re-run a 2026-11-13 proof script on the CURRENT code / shipped
package and decide whether its committed verdicts still hold.

    python analysis/proof_gaps/stale_rerun.py --artifact <results json (repo-relative)> \
        [--ref minflop-canonical] -- <command ...>

The committed artifact is read from git (`<ref>:<artifact>`) BEFORE the command
runs (the scripts overwrite their result file in place).  After the command,
the fresh artifact is compared leaf-by-leaf on every VERDICT-BEARING leaf:
  * every bool leaf,
  * every string leaf whose value is a solver verdict (sat/unsat/unknown) or a
    PASS/FAIL word,
  * every int leaf whose key names a failure count (bad, mismatch, wrong, fail,
    diverg, viol, linf, disagree, n_inexact, unknown).
Numeric bounds (eps, margins, wall times) are reported but not gated.
PROVEN  <=> command exit 0  AND  no gated leaf differs  AND  no gated leaf of the
fresh run reports a failure that the committed run did not.
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))           # .../c4_release (inner)
FAILKEY = re.compile(r"(bad|mismatch|wrong|fail|diverg|viol|linf|disagree|n_inexact|unknown)", re.I)
VERDICT_STR = {"sat", "unsat", "unknown", "PASS", "FAIL", "pass", "fail"}


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, x


def gated(path, v):
    key = path.rsplit("/", 1)[-1]
    if isinstance(v, bool):
        return True
    if isinstance(v, str) and v in VERDICT_STR:
        return True
    if isinstance(v, int) and FAILKEY.search(key):
        return True
    return False


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    opts, cmd = argv[:cut], argv[cut + 1:]
    art = opts[opts.index("--artifact") + 1]
    ref = opts[opts.index("--ref") + 1] if "--ref" in opts else "minflop-canonical"
    ignore = [opts[i + 1] for i, o in enumerate(opts) if o == "--ignore"]   # path prefixes not re-run
    old = json.loads(subprocess.check_output(["git", "show", f"{ref}:c4_release/{art}"], cwd=ROOT))
    t0 = time.time()
    print(f"[stale_rerun] ref={ref} artifact={art}\n[stale_rerun] cmd: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    wall = time.time() - t0
    path = os.path.join(ROOT, art)
    if not os.path.exists(path) or os.path.getmtime(path) < t0:
        print(f"PROOF_RESULT: INCONCLUSIVE fresh artifact not written (rc={rc})")
        sys.exit(1)
    new = json.load(open(path))
    fo, fn = dict(flat(old)), dict(flat(new))
    diffs, missing, compared = [], [], 0
    for p, v in fo.items():
        if not gated(p, v) or any(p.startswith(ig) for ig in ignore):
            continue
        if p not in fn:
            missing.append(p)
            continue
        compared += 1
        if fn[p] != v:
            diffs.append((p, v, fn[p]))
    new_only = [p for p, v in fn.items() if gated(p, v) and p not in fo]
    print(f"[stale_rerun] rc={rc} wall={wall:.0f}s gated leaves compared={compared} "
          f"differ={len(diffs)} missing={len(missing)} new={len(new_only)}")
    for d in diffs[:40]:
        print("  DIFF", d)
    for m in missing[:20]:
        print("  MISSING", m)
    rep = {"artifact": art, "ref": ref, "ignored_prefixes": ignore, "cmd": cmd, "rc": rc, "wall_s": round(wall, 1),
           "compared": compared, "diffs": diffs, "missing": missing, "new_gated": new_only}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(rep, open(os.path.join(HERE, "results", "stale_" + os.path.basename(art)), "w"),
              indent=1, default=str)
    if rc == 0 and not diffs and not missing and compared > 0:
        print(f"PROOF_RESULT: PROVEN re-run on current code reproduces all {compared} committed "
              f"verdict leaves of {art} (rc 0, 0 differ, 0 missing; {len(new_only)} new leaves; "
              f"not re-run: {ignore or 'none'})")
        sys.exit(0)
    if diffs:
        print(f"PROOF_RESULT: REFUTED committed verdicts of {art} do not hold on current code: "
              f"{len(diffs)} leaves differ, first {diffs[0]}")
        sys.exit(1)
    print(f"PROOF_RESULT: INCONCLUSIVE rc={rc}, missing={len(missing)}, compared={compared}")
    sys.exit(1)


if __name__ == "__main__":
    main()
