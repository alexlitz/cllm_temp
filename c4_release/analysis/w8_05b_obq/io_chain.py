"""0.5B ONNX I/O gates, run ONE AT A TIME (one onnxruntime session alive at any moment; measured peak RSS 3.23 GB
for one run with the 256-row prefill pieces).  *[draft — AI-written, pending review]*

Steps (build, mode, sets, expected programs); each step is one run_v5_io_gate --onnx process; a step whose result
file already passes is skipped (resume).  Graphs: ~/c4_runs/w8_05b_obq/onnx/<build>/model.onnx (export --sparse
--pos-mask, shared, never re-exported here).  Prints one PROOF_RESULT line: PROVEN only if every step passes.

    python analysis/w8_05b_obq/io_chain.py [--only BUILD]
"""
import argparse
import json
import os
import subprocess
import sys

H = os.path.expanduser('~')
PY = '/home/alexlitz/.pyenv/versions/3.12.6/bin/python3'
R = f'{H}/c4_runs/w8_05b_obq'
BUILDS = {
    'v5i': (f'{H}/c4_runs/v5_unbounded/v5i_io_neural.sparse.npz', 'neural'),
    'v5imulcmp': (f'{H}/c4_runs/v5_mul/v5i_mulcmp.sparse.npz', 'neural'),
    'v5itool': (f'{H}/c4_runs/v5c_input/builds/v5i_io_tool.sparse.npz', 'tool'),
}
STEPS = {'neural': [('asmargv', ['asm', 'argv'], 6), ('print', ['print'], 6), ('stdin', ['stdin'], 6)],
         'tool': [('tool', ['asm', 'tool'], 5)]}


def passes(path, n):
    try:
        d = json.load(open(path))
    except Exception:
        return False
    rows = [r for r in d['rows'] if 'skipped' not in r]
    return (d['skipped'] == 0 and len(rows) == n and all(r['exact'] and r['stdout_equals_reference'] for r in rows)
            and all(r.get('tool_calls_equal') is not False for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=list(BUILDS))
    a = ap.parse_args()
    summary, ok_all = [], True
    for name in a.only:
        npz, mode = BUILDS[name]
        for tag, sets, n in STEPS[mode]:
            out = f'{R}/gates/chain_{name}_{tag}.json'
            if not passes(out, n):
                cmd = [PY, '-m', 'c4_min.run_v5_io_gate', '--npz', npz, '--onnx', f'{R}/onnx/{name}/model.onnx',
                       '--mode', mode, '--set', *sets, '--spec', '--appends', '--gcc', '--threads', '2', '--output', out]
                if mode == 'tool':
                    cmd.append('--relative')
                subprocess.run(cmd, env={**os.environ, 'LLMVM_SIGNED_DIVMOD': '1'})
            ok = passes(out, n)
            ok_all &= ok
            d = json.load(open(out)) if os.path.exists(out) else {'rows': []}
            rows = [r for r in d['rows'] if 'skipped' not in r]
            summary.append(f"{name}/{tag} {sum(r['exact'] for r in rows)}/{n} exact "
                           f"({sum(r['tokens'] for r in rows)} tokens){'' if ok else ' FAIL'}")
            print(summary[-1], flush=True)
    print(('PROOF_RESULT: PROVEN ' if ok_all else 'PROOF_RESULT: REFUTED ') +
          '0.5B ONNX (sparse initializers, position-causal mask) in onnxruntime, I/O gates, every emitted token == I/O '
          'reference and stdout == reference: ' + '; '.join(summary))
    return 0 if ok_all else 1


if __name__ == '__main__':
    raise SystemExit(main())
