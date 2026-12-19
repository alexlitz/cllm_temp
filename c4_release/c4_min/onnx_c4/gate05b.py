"""Corpus gate for the C4-C ONNX runtime on llmvm-qwen2.5-0.5b (native gcc -m32 build of c4onnx.c).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §9, docs/ONNX_05B.md §4.

The runtime reads the 0.5B step graph (export_qwen05b.py: .onnx with sparse initializers and the
c4onnx.qwen05b metadata) and the program's bytecode, builds the v5 prompt itself, decodes greedily (one
graph run per token) and applies the v5 eviction policy itself.  Pass = every emitted token equals the
reference VM's serialised trace (validate_autonomous_longrun.expected_tokens), including HALT, and the
runtime's prompt length equals the Python prompt builder's.

    python -m c4_min.onnx_c4.gate05b --model M.onnx --npz V.sparse.npz --every 40 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.gate05b", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'), ('OMP_NUM_THREADS', '1')]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from c4_min.onnx_c4 import build as B  # noqa: E402


def load(npz):
    os.environ['LLMVM_05B_NPZ'] = str(npz)
    from c4_min import fast_qwen05b as FQ
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    meta = json.loads(open(str(npz) + '.json').read()) if os.path.exists(str(npz) + '.json') else {}
    return FQ, LRV, FX5, A, V, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True, help="export_qwen05b.py graph")
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--every", type=int, default=40)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n over the selected entries")
    ap.add_argument("--ids", default="", help="comma-separated corpus ids (overrides every/offset)")
    ap.add_argument("--specs", default="", help="comma-separated run_v2_program_gate specs (base:si_li, ...)")
    ap.add_argument("--max-tokens", type=int, default=10 ** 9, help="skip longer reference streams")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--timeout", type=int, default=86400)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    FQ, LRV, FX5, A, V, meta = load(a.npz)
    from c4_min import run_v2_program_gate as G
    import numpy as np
    sha = json.loads(bytes(np.load(a.npz)['meta']).decode())['state_dict_sha256']
    onnx_bytes = a.model.read_bytes()
    exe = B.build_native()
    jobs = [(s, G.program(s, A, V)) for s in a.specs.split(",") if s]
    ids = set(int(x) for x in a.ids.split(",") if x)
    if ids or not jobs:
        ents = FQ.entries_for(V, 'corpus1096', A)
        ents = [e for e in ents if e['id'] in ids] if ids else ents[a.offset::a.every]
        si, sn = map(int, a.shard.split("/"))
        ents = [e for k, e in enumerate(ents) if k % sn == si]
        jobs += [(f"corpus1096:{e['id']}", e['code']) for e in ents]
    rep = dict(model=str(a.model), model_bytes=len(onnx_bytes), weights_sha256=sha, exe=str(exe),
               runtime="c4onnx.c (C4 C, soft binary32) native gcc -m32 -O2 -fwrapv", every=a.every, offset=a.offset,
               shard=a.shard, rows={})
    if a.out.exists():
        old = json.loads(a.out.read_text())
        if old.get("exe") == str(exe) and old.get("model_bytes") == len(onnx_bytes):
            rep["rows"] = {k: v for k, v in old.get("rows", {}).items() if v.get("verdict") == "pass"}
    for spec, code in jobs:
        if spec in rep["rows"]:
            continue
        trace = A.ref_steps(code, max_steps=a.max_steps)
        halted = bool(trace and trace[-1]['halt'])
        want = LRV.expected_tokens(A, trace, halted)
        prompt = FX5.build_prompt(A, code, anchor_base=FX5.anchor_base_for(meta))
        if not halted:
            rep["rows"][spec] = dict(verdict="reference_not_halted", tokens=len(want))
            continue
        if len(want) > a.max_tokens:
            rep["rows"][spec] = dict(verdict="skipped_long", tokens=len(want))
            continue
        t1 = time.time()
        flags = B.F_TOKENS | B.F_EXIT
        rc, out, err = B.run_native(exe, B.payload(onnx_bytes, code, flags, len(want) + 35), timeout=a.timeout)
        toks, end = B.parse_tokens(out)
        dt = time.time() - t1
        row = dict(tokens=len(want), prompt=len(prompt), s=round(dt, 2), tok_s=round(len(want) / max(dt, 1e-9), 2), rc=rc)
        for ln in out.splitlines():
            if ln.startswith("Q5 "):
                row.update({kv.split("=")[0]: int(kv.split("=")[1]) for kv in ln.split()[1:]})
        if toks is None:
            row.update(verdict="runtime_error", stdout=out[-300:], stderr=err[-300:])
        else:
            bad = next((i for i, (g, w) in enumerate(zip(toks, want)) if g != w), None)
            if bad is None and len(toks) != len(want):
                bad = min(len(toks), len(want))
            row.update(verdict="pass" if bad is None else "token_mismatch", first_bad=bad,
                       runtime_prompt=int(end["prompt"]) if end else None)
            if bad is not None and bad < len(toks) and bad < len(want):
                row.update(got=toks[bad], want=want[bad])
            if end and int(end["prompt"]) != len(prompt):
                row["verdict"] = "prompt_mismatch"
        rep["rows"][spec] = row
        print(spec, json.dumps(row), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    rows = rep["rows"].values()
    n_pass = sum(r["verdict"] == "pass" for r in rows)
    n_fail = sum(r["verdict"] not in ("pass", "skipped_long", "reference_not_halted") for r in rows)
    n_skip = sum(r["verdict"] == "skipped_long" for r in rows)
    toks = sum(r["tokens"] for r in rows if r["verdict"] == "pass")
    rep.update(passed=n_pass, failed=n_fail, skipped_long=n_skip, tokens_checked=toks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    line = (f"C4-C ONNX runtime (native gcc -m32) on llmvm-qwen2.5-0.5b {sha[:8]}: corpus1096 every {a.every} offset "
            f"{a.offset} shard {a.shard} ids {a.ids or '-'} specs {a.specs or '-'}: {n_pass}/{n_pass + n_fail} programs every "
            f"emitted token == reference ({toks} tokens; {n_skip} skipped > {a.max_tokens})")
    print(("PROOF_RESULT: PROVEN " if n_fail == 0 and n_pass else "PROOF_RESULT: REFUTED ") + line)
    return 0 if n_fail == 0 and n_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
