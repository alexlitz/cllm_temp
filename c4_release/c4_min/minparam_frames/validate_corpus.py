"""Corpus gate for the framed min-param machines: every emitted token vs the 0.5B's
reference frame stream (validate_autonomous_corpus88.reference + frame_tokens),
same adapter as the 0.5B corpus runs (standalone-noargs-empty-data).

    python -m c4_min.minparam_frames.validate_corpus --corpus 88 --kind fp64 --out x.json
    python -m c4_min.minparam_frames.validate_corpus --corpus 1096 --shard 0/8 ...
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
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
for k, v in [("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1")]:
    os.environ.setdefault(k, v)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "c4_release/tests"))


def programs(corpus: str):
    from c4_min import validate_autonomous_corpus88 as V
    if corpus == "88":
        samples = json.loads(V.SAMPLE.read_text())
        assert len(samples) == 88
        for p in samples:
            try:
                code, packaged, mem_init, row = V.compile_case(p)
                reasons = []
                if row["main_parameters"] != 0 or row["data_bytes"]:
                    reasons.append("adapter")
                if row["io_instructions"]:
                    reasons.append("io")
                yield p["id"], p["desc"], p["expected"] & 0xFFFFFFFF, code, reasons
            except Exception as e:  # noqa
                yield p["id"], p["desc"], p["expected"], None, [f"compile:{e}"]
    else:
        from c4_min import run_corpus1096 as RC
        from test_suite_1000 import generate_test_programs
        progs = generate_test_programs()
        assert len(progs) == 1096
        for idx, (src, expected, desc) in enumerate(progs):
            try:
                code, mp, dl = RC.compile_case(src)
                yield 100000 + idx, desc, expected & 0xFFFFFFFF, code, RC.classify(code, mp, dl)
            except Exception as e:  # noqa
                yield 100000 + idx, desc, expected, None, [f"compile:{e}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["88", "1096"], default="88")
    ap.add_argument("--kind", choices=["fp64", "fp32", "mixed"], default="fp64")
    ap.add_argument("--mode", choices=["fast", "dense", "both"], default="fast")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"],
                    help="run the I/O build (byte memory + I/O protocol) instead of the base build")
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--unbounded", action="store_true", help="the unbounded build")
    ap.add_argument("--evict", action="store_true", help="KV eviction on (fast evaluator)")
    ap.add_argument("--start-pos", type=int, default=0, help="row index of the first token")
    ap.add_argument("--cam-dcap", type=int, default=None, help="memory distance cap (test builds)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    si, sn = map(int, args.shard.split("/"))
    from c4_min.minparam_frames import run as R
    t0 = time.time()
    if args.io:
        from c4_min.minparam_frames import io_gate as IG
        net = IG.get_io_net(args.kind, args.io)
    else:
        net = R.get_net(args.kind, args.unbounded, args.cam_dcap)
    census = net[0].census()
    build_s = time.time() - t0
    report = dict(corpus=args.corpus, kind=args.kind, mode=args.mode, shard=args.shard, io=args.io,
                  unbounded=args.unbounded, evict=args.evict, start_pos=args.start_pos,
                  cam_dcap=args.cam_dcap,
                  census={k: v for k, v in census.items() if k not in ("groups", "stored_groups")},
                  build_s=build_s, fingerprint=net[0].fingerprint(), programs={})
    if args.out.exists():
        prev = json.loads(args.out.read_text())
        if (prev.get("kind") == args.kind and prev.get("mode") == args.mode
                and prev.get("fingerprint") == report["fingerprint"]
                and prev.get("evict") == args.evict and prev.get("start_pos") == args.start_pos):
            report["programs"] = prev.get("programs", {})
    n = 0
    for k, (pid, desc, expected, code, reasons) in enumerate(programs(args.corpus)):
        if k % sn != si or (args.only and pid not in args.only):
            continue
        if str(pid) in report["programs"]:
            continue
        row = dict(id=pid, desc=desc, expected_exit=expected)
        if code is None or reasons:
            row.update(verdict="unsupported", reasons=reasons)
        else:
            ref, exp = R.reference_tokens(code, args.max_steps)
            if ref["status"] != "halted":
                row.update(verdict="reference_" + ref["status"])
            else:
                both = args.mode == "both"
                g = R.generate(code, args.kind, "dense" if both else args.mode,
                               max_tokens=len(exp) + 35, net=net, record=both,
                               evict=args.evict and not both, start_pos=args.start_pos)
                cmp = R.compare(g["emitted"], exp)
                ok = cmp["exact"] and ref["exit"] == expected
                if both:
                    gf = R.generate(code, args.kind, "fast", max_tokens=len(exp) + 35, net=net,
                                    record=True, evict=args.evict, start_pos=args.start_pos)
                    eq = R.residuals_equal(net[0], g["runner"], gf["runner"])
                    row["fast_equal"] = eq
                    row["fast_decode_s"] = round(gf["decode_s"], 3)
                    ok = ok and gf["emitted"] == g["emitted"] and eq["equal"]
                row.update(verdict="pass" if ok else "token_mismatch", steps=ref["steps"],
                           checked_tokens=len(g["emitted"]), expected_tokens=len(exp),
                           prompt_tokens=g["prompt_tokens"], forwards=g["forwards"],
                           prefill_s=round(g["prefill_s"], 3), decode_s=round(g["decode_s"], 3),
                           first_bad=cmp["first_bad"],
                           cache=(gf if both else g)["runner"].cache_stats()
                           if args.mode != "dense" else None,
                           stream_sha256=hashlib.sha256(json.dumps(g["emitted"]).encode()).hexdigest())
        report["programs"][str(pid)] = row
        n += 1
        print(pid, desc, row["verdict"], row.get("steps"), row.get("decode_s"), flush=True)
        if n % 5 == 0:
            _save(report, args.out)
    _save(report, args.out)
    rows = list(report["programs"].values())
    from collections import Counter
    c = Counter(r["verdict"] for r in rows)
    print("SUMMARY", dict(c), "tokens", sum(r.get("checked_tokens", 0) for r in rows),
          "steps", sum(r.get("steps", 0) for r in rows if r["verdict"] == "pass"))
    return 0 if all(r["verdict"] in ("pass", "unsupported") for r in rows) else 1


def _save(report, out):
    rows = list(report["programs"].values())
    from collections import Counter
    report["summary"] = dict(Counter(r["verdict"] for r in rows))
    report["checked_tokens"] = sum(r.get("checked_tokens", 0) for r in rows)
    report["decode_s"] = sum(r.get("decode_s", 0) for r in rows)
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.rename(out)


if __name__ == "__main__":
    raise SystemExit(main())
