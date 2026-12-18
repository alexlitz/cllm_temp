"""Verdict line for a c4_min.run_onnx05b_gate output (that runner prints no PROOF_RESULT line).
*[draft — AI-written, pending review]*  PASS iff >= 1 program, every program halted and exact
(every emitted token == reference), and (with --expect N) exactly N programs were run."""
import json, sys
d = json.load(open(sys.argv[1]))
expect = int(sys.argv[2]) if len(sys.argv) > 2 else None
rows = d["rows"]
bad = [r for r in rows if not (r["exact"] and r["status"] == "halted")]
ok = rows and not bad and (expect is None or len(rows) == expect)
s = d["sample"]
msg = (f"ONNX 0.5B {d['weights_sha256'][:8]} v{d['version']} evict={d['evict']} onnxruntime ({d['runtime']}): "
       f"set={s['set']} every={s['every']} offset={s['offset']} max_tokens={s['max_tokens']} specs={[r['spec'] for r in rows] if len(rows) <= 3 else len(rows)}: "
       f"{d['exact']}/{len(rows)} programs every emitted token == reference, {d['tokens']} tokens")
if bad:
    r = bad[0]
    msg += f"; first failure {r['spec']} status={r['status']} first_bad_token={r['first_bad_token']} got={r['got']} want={r['want']}"
print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + msg)
sys.exit(0 if ok else 1)
