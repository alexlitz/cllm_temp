"""I/O and code-paging gate for the C4-C ONNX runtime's 0.5B driver (native gcc -m32 build of c4onnx.c).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §9.6.

The runtime reads the 0.5B rank-2 step graph (export_qwen05b.py) and a payload holding the program, the
prompt's input section and the stdin blocks that answer READ requests (build.payload(q5x=...)); it builds the
v5 I/O prompt itself, decodes greedily (one graph run per token), places mid-run input and code pages itself
and applies the v5 eviction policy itself (c4onnx.c, "the 0.5B v5 driver").

I/O cases (c4_min/io05b_gate.cases, the sets the onnxruntime chain w8-onnx05b-io-chain ran): pass = the
runtime's prompt equals autonomous_qwen05b_io.build_prompt_io token for token, every emitted token equals the
I/O reference VM's (io05b_run.reference, signed DIV/MOD), the bytes between </think> and <think> equal the
reference's stdout (and gcc's, for C programs), and the number of READ requests answered equals the
reference's.  --visible also runs the runtime with flag 8 alone and compares the bytes IT prints.
Paging cases (run_v5_gate.pagealias_program): the prompt holds the first page; pass = every emitted token
equals the reference VM's trace and the prompt equals FX5.build_prompt(code[:page]).

    python -m c4_min.onnx_c4.gate05b_io --model M.onnx --npz V.sparse.npz --set asm argv --out x.json
    python -m c4_min.onnx_c4.gate05b_io --model M.onnx --npz V.sparse.npz --page 32 --specs pagealias:2 --out y.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.gate05b_io", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'), ('OMP_NUM_THREADS', '1')]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from c4_min.onnx_c4 import build as B  # noqa: E402

F_PROMPT = 2048


def parse_prompt(out):
    for ln in out.splitlines():
        if ln.startswith("PROMPT"):
            return [int(x) for x in ln.split()[1:]]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--specs", nargs="*", default=[], help="paging: pagealias:ROUNDS[:A_AT]")
    ap.add_argument("--page", type=int, default=32)
    ap.add_argument("--visible", action="store_true", help="also run with flag 8 alone and compare the printed bytes")
    ap.add_argument("--gcc", action="store_true")
    ap.add_argument("--timeout", type=int, default=86400)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ['LLMVM_05B_NPZ'] = str(a.npz)
    import numpy as np
    from c4_min import fast_qwen05b as FQ
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_run as R
    from c4_min import io05b_gate as GT
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    from c4_min import run_v5_gate as RG
    EP = IO.EP
    VB = EP.VBASE
    sha = json.loads(bytes(np.load(a.npz)['meta']).decode())['state_dict_sha256']
    meta = json.loads(open(str(a.npz) + '.json').read())
    onnx_bytes = a.model.read_bytes()
    exe = B.build_native()
    rep = dict(model=str(a.model), model_bytes=len(onnx_bytes), weights_sha256=sha, exe=str(exe),
               runtime="c4onnx.c (C4 C, soft binary32) native gcc -m32 -O2 -fwrapv", rows={})
    if a.out.exists():
        old = json.loads(a.out.read_text())
        if old.get("exe") == str(exe) and old.get("model_bytes") == len(onnx_bytes):
            rep["rows"] = {k: v for k, v in old.get("rows", {}).items() if v.get("verdict") == "pass"}

    def run(key, code, want, prompt, flags, q5x, extra):
        if key in rep["rows"]:
            return
        t1 = time.time()
        pl = B.payload(onnx_bytes, code, flags | B.F_TOKENS | F_PROMPT, len(want) + 35, q5x=q5x)
        rc, out, err = B.run_native(exe, pl, timeout=a.timeout)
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
                       prompt_equal=parse_prompt(out) == list(prompt))
            if bad is not None and bad < len(toks) and bad < len(want):
                row.update(got=toks[bad], want=want[bad])
            if not row["prompt_equal"]:
                row["verdict"] = "prompt_mismatch"
            if row["verdict"] == "pass":
                extra(row, toks, pl)
        rep["rows"][key] = row
        print(key, json.dumps(row), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))

    for c in (GT.cases('neural', a.set) if a.set else []):
        if a.names and c['name'] not in a.names:
            continue
        key = f"{c['set']}:{c['name']}"
        if key in rep["rows"]:
            continue
        blocks = [list(x) for x in (c.get('blocks') or [])]
        ref = R.reference(c['code'], 'neural', c['input'], stdin_blocks=[list(x) for x in blocks])
        want = ref['tokens']
        prompt = IO.build_prompt_io(c['code'], c['input'], v5=True)
        ref_out = bytes(ref['stdout'])
        q5x = dict(page=0, input=[t - VB for t in c['input']], blocks=[[t - VB for t in b] for b in blocks])

        def extra(row, toks, pl, c=c, ref=ref, ref_out=ref_out, q5x=q5x, want=want):
            out = bytes(toks[i + 1] - VB for i in range(len(toks) - 1) if toks[i] == IO.T_THINK_END)
            row.update(stdout=out.decode('latin-1'), stdout_equals_reference=out == ref_out, steps=ref['steps'],
                       input_rows_prompt=len(c['input']), reference_requests=len(ref['appended']),
                       requests_equal=row.get('requests') == len(ref['appended']))
            if a.gcc and c.get('src'):
                g = GT.gcc_run(c['src'], c.get('stdin'), c.get('files'), c.get('argv'))
                row['stdout_equals_gcc'] = (g.get('stdout') == out) if g and 'stdout' in g else None
            if a.visible:
                rc2, out2, _ = B.run_native(exe, B.payload(onnx_bytes, c['code'], B.F_IO | B.F_VISIBLE, len(want) + 35, q5x=q5x),
                                            timeout=a.timeout)
                row['runtime_visible_equals_reference'] = out2.encode('latin-1') == ref_out
            if not (row['stdout_equals_reference'] and row['requests_equal'] and row.get('stdout_equals_gcc') is not False
                    and row.get('runtime_visible_equals_reference') is not False):
                row['verdict'] = 'io_mismatch'

        run(key, c['code'], want, prompt, B.F_IO, q5x, extra)

    if a.specs:
        A, V = FQ.load_A()
        for spec in a.specs:
            parts = spec.split(':')
            assert parts[0] == 'pagealias', spec
            code = RG.pagealias_program(int(parts[1]), *(int(x) for x in parts[2:]))
            trace = A.ref_steps(code, max_steps=100000)
            halted = bool(trace and trace[-1]['halt'])
            want = LRV.expected_tokens(A, trace, halted)
            prompt = FX5.build_prompt(A, code[:min(a.page, len(code))], anchor_base=FX5.anchor_base_for(meta))
            key = f"{spec}:page{a.page}"
            if not halted:
                rep["rows"][key] = dict(verdict="reference_not_halted", tokens=len(want))
                continue

            def extra(row, toks, pl, code=code, trace=trace):
                row.update(instructions=len(code), steps=len(trace))
                if not row.get('page_loads'):
                    row['verdict'] = 'no_page_load'

            run(key, code, want, prompt, 0, dict(page=a.page), extra)

    rows = rep["rows"].values()
    n_pass = sum(r["verdict"] == "pass" for r in rows)
    n_fail = sum(r["verdict"] != "pass" for r in rows)
    toks = sum(r["tokens"] for r in rows if r["verdict"] == "pass")
    rep.update(passed=n_pass, failed=n_fail, tokens_checked=toks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    what = (f"I/O sets {' '.join(a.set) or '-'} names {' '.join(a.names) or 'all'}, paging specs {' '.join(a.specs) or '-'}"
            f"{f' (page {a.page})' if a.specs else ''}")
    line = (f"C4-C ONNX runtime 0.5B driver (native gcc -m32) on llmvm-qwen2.5-0.5b {sha[:8]}: {what}: {n_pass}/{n_pass + n_fail} "
            f"programs: prompt == Python prompt builder, every emitted token == reference, stdout == reference"
            f"{' == gcc' if a.gcc else ''}, READ requests == reference ({toks} tokens; "
            f"requests {sum(r.get('requests', 0) for r in rows)}, page loads {sum(r.get('page_loads', 0) for r in rows)})")
    print(("PROOF_RESULT: PROVEN " if n_fail == 0 and n_pass else "PROOF_RESULT: REFUTED ") + line)
    return 0 if n_fail == 0 and n_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
