"""Corpus gate for the C4-C ONNX runtime (native gcc build of c4onnx.c, or the c4 reference VM).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

For each corpus program: the runtime reads the canonical step graph (.onnx, sparse initializers)
and the program's bytecode, builds the prompt itself, and decodes greedily, one graph run per token.
Pass = every emitted token equals the reference stream (run.reference_tokens), including HALT.
Optionally (--ort) the same graph is decoded greedily in onnxruntime (all rows kept) and compared.

    python -m c4_min.onnx_c4.gate --kind fp32 --variant doom --every 40 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.gate", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from c4_min.onnx_c4 import build as B  # noqa: E402


def ort_greedy(sess, prompt, n_max, nh):
    """Greedy decode in onnxruntime on the streaming graph, keeping every row (one token per run)."""
    dt = np.float64 if "double" in sess.get_inputs()[3].type else np.float32
    ins = {i.name: i for i in sess.get_inputs()}
    pp = [np.zeros((0,), np.int64) for _ in range(nh)]
    pk = [np.zeros((0, ins[f"pk{i}"].shape[1]), dt) for i in range(nh)]
    pv = [np.zeros((0, ins[f"pv{i}"].shape[1]), dt) for i in range(nh)]
    outs = ["next"] + [f"{t}{i}" for i in range(nh) for t in ("ko", "vo")]
    seq, got, pos = list(prompt), [], 0
    while True:
        tok = seq[pos]
        feed = {"tokens": np.array([tok], np.int64), "positions": np.array([pos], np.int64)}
        for i in range(nh):
            feed[f"pp{i}"], feed[f"pk{i}"], feed[f"pv{i}"] = pp[i], pk[i], pv[i]
        r = sess.run(outs, feed)
        for i in range(nh):
            pp[i] = np.append(pp[i], pos)
            pk[i] = np.concatenate([pk[i], r[1 + 2 * i]])
            pv[i] = np.concatenate([pv[i], r[2 + 2 * i]])
        pos += 1
        if pos >= len(prompt):
            nxt = int(r[0][0])
            got.append(nxt)
            if nxt == 307 or len(got) >= n_max:
                return got
            seq.append(nxt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    ap.add_argument("--variant", default="doom", choices=["doom", "base"])
    ap.add_argument("--corpus", default="1096")
    ap.add_argument("--every", type=int, default=40)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ids", default="", help="comma-separated program ids (overrides every/shard)")
    ap.add_argument("--max-tokens", type=int, default=100000, help="skip longer reference streams")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--ort", action="store_true")
    ap.add_argument("--select", action="store_true", help="row selection: support rows minus (D)")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR, validate_corpus as VC
    if a.model is None:
        a.model = Path(f"/tmp/c4onnx_{a.kind}_{a.variant}.onnx")
    t0 = time.time()
    spec, net, info = B.export_model(a.kind, a.variant, a.model)
    info["export_s"] = round(time.time() - t0, 1)
    onnx_bytes = a.model.read_bytes()
    exe = B.build_native()
    sess = None
    if a.ort:
        from c4_min.minparam_frames.onnx_export import session
        sess = session(a.model)
    nh = sum(len(L["heads"]) for k, L in net.layers if k == "attn")
    fetch24 = a.variant == "doom"
    flags = B.F_TOKENS | (B.F_FETCH24 if fetch24 else 0) | (B.F_SELECT if a.select else 0)
    meta = B.head_meta(net)
    rep = dict(kind=a.kind, variant=a.variant, export=info, exe=str(exe), select=a.select, corpus=a.corpus,
               every=a.every, shard=a.shard, rows={})
    if a.out.exists():
        old = json.loads(a.out.read_text())
        if old.get("export", {}).get("sparse_bytes") == info["sparse_bytes"] and old.get("exe") == str(exe) and old.get("select") == a.select:
            rep["rows"] = old.get("rows", {})
    ids = set(int(x) for x in a.ids.split(",") if x)
    si, sn = map(int, a.shard.split("/"))
    for k, (pid, desc, exp, code, reasons) in enumerate(VC.programs(a.corpus)):
        if ids:
            if pid not in ids:
                continue
        elif k % a.every or (k // a.every) % sn != si:
            continue
        if code is None or reasons or str(pid) in rep["rows"]:
            continue
        ref, want = RR.reference_tokens(code)
        if ref["status"] != "halted":
            continue
        want = [t - C.VBASE for t in want]
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=fetch24)]
        if len(want) > a.max_tokens:
            rep["rows"][str(pid)] = dict(verdict="skipped_long", tokens=len(want))
            continue
        t1 = time.time()
        rc, out, err = B.run_native(exe, B.payload(onnx_bytes, code, flags, len(want) + 35),
                                    timeout=a.timeout)
        toks, end = B.parse_tokens(out)
        row = dict(tokens=len(want), prompt=len(prompt), s=round(time.time() - t1, 2), rc=rc)
        if toks is None:
            row.update(verdict="runtime_error", stdout=out[-300:], stderr=err[-300:])
        else:
            bad = next((i for i, (g, w) in enumerate(zip(toks, want)) if g != w), None)
            if bad is None and len(toks) != len(want):
                bad = min(len(toks), len(want))
            row.update(verdict="pass" if bad is None else "token_mismatch", first_bad=bad,
                       runtime_prompt=int(end["prompt"]) if end else None)
            if end and int(end["prompt"]) != len(prompt):
                row["verdict"] = "prompt_mismatch"
        if sess is not None:
            t2 = time.time()
            og = ort_greedy(sess, prompt, len(want) + 35, nh)
            row["ort_equal_ref"] = og == want
            row["ort_equal_c4"] = og == toks
            row["ort_s"] = round(time.time() - t2, 2)
        rep["rows"][str(pid)] = row
        print(pid, row, flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    rows = rep["rows"].values()
    n_pass = sum(r["verdict"] == "pass" for r in rows)
    n_fail = sum(r["verdict"] not in ("pass", "skipped_long") for r in rows)
    n_skip = sum(r["verdict"] == "skipped_long" for r in rows)
    toks = sum(r["tokens"] for r in rows if r["verdict"] == "pass")
    rep.update(passed=n_pass, failed=n_fail, skipped_long=n_skip, tokens_checked=toks)
    a.out.write_text(json.dumps(rep, indent=1))
    line = (f"C4-C ONNX runtime (native gcc -m32) {a.kind} {a.variant} {info['fingerprint'][:8]}: corpus "
            f"{a.corpus} every {a.every} shard {a.shard}: {n_pass}/{n_pass + n_fail} programs every emitted "
            f"token == reference ({toks} tokens; {n_skip} skipped > {a.max_tokens})")
    print(("PROOF_RESULT: PROVEN " if n_fail == 0 and n_pass else "PROOF_RESULT: REFUTED ") + line)
    return 0 if n_fail == 0 and n_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
