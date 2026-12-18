"""Verdict line for a run_v5_io_gate result file (wave 8, 0.5B ONNX I/O builds).
*[draft — AI-written, pending review]*

PASS (printed as PROOF_RESULT: PROVEN, a TEST job) only if: nothing skipped, the expected number of programs ran,
every emitted token == the I/O reference, stdout == reference, and (tool mode) the tool-call log == the reference's.

  python analysis/w8_05b_obq/io_verdict.py RESULT.json N_EXPECTED
"""
import json
import sys

d = json.load(open(sys.argv[1]))
n = int(sys.argv[2])
rows = [r for r in d['rows'] if 'skipped' not in r]
ok = (d['skipped'] == 0 and len(rows) == n and all(r['exact'] for r in rows)
      and all(r['stdout_equals_reference'] for r in rows)
      and all(r.get('tool_calls_equal') is not False for r in rows))
toks = sum(r['tokens'] for r in rows)
gcc = [r['name'] for r in rows if r.get('stdout_equals_gcc') is False]
summary = (f"{d.get('weights_sha256', '')[:8]} onnx={d.get('onnx')} mode={d['mode']} "
           f"{sum(r['exact'] for r in rows)}/{n} exact, stdout==ref {sum(r['stdout_equals_reference'] for r in rows)}/{n}, "
           f"{toks} tokens; names {[r['name'] for r in rows]}; gcc mismatches {gcc}")
print('PROOF_RESULT:', 'PROVEN' if ok else 'REFUTED', summary)
sys.exit(0 if ok else 1)
