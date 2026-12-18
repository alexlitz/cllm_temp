"""Gate for chunked-verify speculation on the framed machines.  *[draft — AI-written, pending review]*

Every emitted token of the speculative run is compared with the reference stream (which the
plain decoder of the same build fingerprint was gated equal to, MINPARAM_35BYTE_FRAMES.md
sections 4 and 10) and, with --plain, with a plain one-token-per-forward decode run here
(tokens and every residual lane of every row).

    python -m c4_min.minparam_frames.spec_gate --corpus 88 --kind fp64 --drafts honest empty corrupt shift --plain --out x.json
    python -m c4_min.minparam_frames.spec_gate --corpus 1096 --kind fp32 --io neural --shard 0/8 --out y.json
    python -m c4_min.minparam_frames.spec_gate --ioset asm print --kind fp64 --io neural --drafts honest io_tamper --out z.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.spec_gate", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "c4_release/tests"))

import numpy as np  # noqa: E402

from c4_min.minparam_frames import codec as C, run as R, spec_run as S  # noqa: E402
from c4_min.minparam_frames.core import Runner  # noqa: E402


def sha(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def first_diff(a, b):
    bad = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if bad is None and len(a) != len(b):
        bad = min(len(a), len(b))
    return bad


def residual_check(net, code, spec_runner):
    """Plain fast decode with residual recording; compare with the batched runner's residuals
    (np.array_equal per row: value-identical on every lane)."""
    g = R.generate(code, net=net, mode="fast", record=True)
    ra, rb = g["runner"].residuals, spec_runner.residuals
    bad = None
    for i in range(min(len(ra), len(rb))):
        if not np.array_equal(ra[i], rb[i]):
            bad = i
            break
    return g, dict(rows_plain=len(ra), rows_spec=len(rb),
                   equal=bad is None and len(ra) == len(rb), first_bad_row=bad)


def corpus_main(a, net, report):
    from c4_min.minparam_frames import validate_corpus as VC
    si, sn = map(int, a.shard.split("/"))
    for k, (pid, desc, expected, code, reasons) in enumerate(VC.programs(a.corpus)):
        if k % sn != si or (a.only and pid not in a.only):
            continue
        if str(pid) in report["programs"]:
            continue
        row = dict(id=pid, desc=desc)
        if code is None or reasons:
            row.update(verdict="unsupported", reasons=reasons)
        else:
            ref, exp = R.reference_tokens(code, a.max_steps)
            if ref["status"] != "halted":
                row.update(verdict="reference_" + ref["status"])
            else:
                ok = ref["exit"] == (expected & 0xFFFFFFFF)
                row.update(steps=ref["steps"], tokens=len(exp), drafts={})
                for dk in a.drafts:
                    st = {}
                    g = S.generate(code, net=net, drafter=S.TokenDrafter(exp, dk), chunk=a.chunk,
                                   record=a.plain and dk == "honest", stats=st)
                    bad = first_diff(g["emitted"], exp)
                    row["drafts"][dk] = dict(exact=bad is None, first_bad=bad, seconds=round(g["seconds"], 3),
                                             rounds=st["rounds"], accepted=st["accepted_draft"],
                                             fed_rows=st["fed_rows"], stream_sha256=sha(g["emitted"]))
                    ok = ok and bad is None
                    if a.plain and dk == "honest":
                        gp, eq = residual_check(net, code, g["runner"])
                        row["plain"] = dict(tokens_equal=gp["emitted"] == g["emitted"],
                                            plain_equals_reference=gp["emitted"] == exp,
                                            residuals=eq, decode_s=round(gp["decode_s"], 3),
                                            prefill_s=round(gp["prefill_s"], 3))
                        ok = ok and gp["emitted"] == g["emitted"] and eq["equal"]
                    del g
                row["verdict"] = "pass" if ok else "fail"
        report["programs"][str(pid)] = row
        print(pid, desc, row["verdict"], row.get("steps"),
              {d: (v["exact"], v["seconds"]) for d, v in row.get("drafts", {}).items()},
              row.get("plain", {}).get("residuals", {}).get("equal"), flush=True)
        _save(report, a.out)


def ioset_main(a, report):
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_gate as G
    from c4_min import io05b_run as RR
    from c4_min.minparam_frames.io_gate import FrameEngine
    for c in G.cases(a.io, a.ioset):
        if a.names and c["name"] not in a.names:
            continue
        for dk in a.drafts:
            key = f"{c['name']}:{dk}"
            if key in report["programs"]:
                continue
            mk = (lambda: RR.ToolRunner(files=c["runner"][0], stdin=c["runner"][1])) if c["runner"] else (lambda: None)
            ref_runner = mk()
            ref = RR.reference(c["code"], a.io, c["input"], stdin_blocks=c["blocks"], tool_runner=ref_runner)
            exp = ref["tokens"]
            eng = S.SpecFrameEngine(a.kind, a.io, S.TokenDrafter(exp, dk), chunk=a.chunk)
            run_runner = mk()
            t0 = time.time()
            run = RR.run_io(eng, c["code"], a.io, c["input"], stdin_blocks=c["blocks"], tool_runner=run_runner,
                            max_tokens=len(exp) + 70, compact_tokens=10 ** 9, window=10 ** 9)
            secs = time.time() - t0
            got = run["emitted"]
            bad = first_diff(got, exp)
            ref_out = bytes(ref["stdout"]) if a.io == "neural" else bytes(ref_runner.stdout)
            run_out = run["stdout"] if a.io == "neural" else bytes(run_runner.stdout)
            row = dict(name=c["name"], set=c["set"], draft=dk, tokens=len(exp), emitted=len(got),
                       exact=bad is None, first_bad=bad, stdout_equals_reference=run_out == ref_out,
                       requests_equal=[e["appended"] for e in run["events"]] == [len(x[1]) for x in ref["appended"]],
                       tool_log_equal=(run_runner.log == ref_runner.log) if run_runner else None,
                       replay_inconsistent=run["replay_inconsistent"][:5], prefills=run["prefills"],
                       termination=run["termination"], seconds=round(secs, 2), stats=eng.stats,
                       stream_sha256=sha(got))
            ok = (row["exact"] and row["stdout_equals_reference"] and row["requests_equal"]
                  and not row["replay_inconsistent"] and row["tool_log_equal"] in (None, True))
            if a.plain and dk == a.drafts[0]:
                pe = FrameEngine(a.kind, a.io)
                pr_runner = mk()
                t1 = time.time()
                prun = RR.run_io(pe, c["code"], a.io, c["input"], stdin_blocks=c["blocks"], tool_runner=pr_runner,
                                 max_tokens=len(exp) + 70, compact_tokens=10 ** 9, window=10 ** 9)
                row["plain"] = dict(tokens_equal=prun["emitted"] == got, seconds=round(time.time() - t1, 2),
                                    forwards=pe.forwards)
                ok = ok and prun["emitted"] == got
            row["pass"] = bool(ok)
            report["programs"][key] = row
            print(json.dumps({k: v for k, v in row.items() if k != "stats"}), flush=True)
            _save(report, a.out)


def _save(report, out):
    rows = list(report["programs"].values())
    report["passed"] = sum(1 for r in rows if r.get("verdict") == "pass" or r.get("pass"))
    report["failed"] = sum(1 for r in rows if r.get("verdict") == "fail" or r.get("pass") is False
                           or str(r.get("verdict", "")).startswith("reference_"))
    report["unsupported"] = sum(1 for r in rows if r.get("verdict") == "unsupported")
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.rename(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["88", "1096"])
    ap.add_argument("--ioset", nargs="*")
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--kind", choices=["fp64", "fp32", "mixed"], default="fp64")
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--drafts", nargs="+", default=["honest"])
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--chunk", type=int, default=35 * 32)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.io:
        from c4_min.minparam_frames import io_gate as IG
        net = IG.get_io_net(a.kind, a.io)
    else:
        net = R.get_net(a.kind)
    report = dict(corpus=a.corpus, ioset=a.ioset, kind=a.kind, io=a.io, drafts=a.drafts, plain=a.plain,
                  shard=a.shard, chunk=a.chunk, fingerprint=net[0].fingerprint(), programs={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if prev.get("fingerprint") == report["fingerprint"] and prev.get("drafts") == a.drafts:
            report["programs"] = prev.get("programs", {})
    t0 = time.time()
    if a.corpus:
        corpus_main(a, net, report)
    else:
        ioset_main(a, report)
    report["seconds"] = round(time.time() - t0, 1)
    _save(report, a.out)
    what = f"corpus{a.corpus} shard {a.shard}" if a.corpus else f"io sets {'/'.join(a.ioset)}"
    line = (f"{a.kind}{' io-' + a.io if a.io else ''} frames, chunked-verify speculation, {what}, drafts "
            f"{'/'.join(a.drafts)}{' + plain decode & residuals' if a.plain else ''}: {report['passed']} pass, "
            f"{report['failed']} fail, {report['unsupported']} unsupported; build {report['fingerprint'][:8]}")
    ok = report["failed"] == 0 and report["passed"] > 0
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
