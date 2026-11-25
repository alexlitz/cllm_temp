#!/usr/bin/env python3
"""Deliberately wrong drafts through the Doom verifier (doom_verify.py).  Each must be
rejected at exactly the predicted window step with the predicted check; the honest
draft over the same window must be accepted in full.  Also C0: a tampered checkpoint
must be refused before any step is accepted."""
import json, os, pickle, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
MACHINE = "fp32" if "--machine=fp32" in sys.argv or "fp32" in sys.argv[1:] else "fp64"
OUT = os.environ.get("NEG_OUT", os.path.join(HERE, "results" if MACHINE == "fp64"
                                             else "results_fp32"))   # NEG_OUT: rerun elsewhere
MARG = ["--machine", MACHINE]
os.makedirs(OUT, exist_ok=True)
CK = "/home/alexlitz/c4_runs/speculation_doom/start.ckpt"
N, K, B = 300_000, 200, 256
cases = [  # (tamper, expected accepted prefix, expected check)
    ("", N, None),
    ("reg@123457", 123457, "C1_step_regs"),           # wrong AX in one step
    ("seedreg@300", 300 * K - 1, "C1_step_regs"),     # wrong register at a seam
    ("mem@150000", 150000 + K, "C3_seam_mem"),        # wrong value of a stored byte
    ("memnew@150000", 150000 + K, "C3_seam_mem"),     # a byte the draft never stored
]
rows = []
for tamper, want, check in cases:
    js = os.path.join(OUT, f"neg_{tamper.replace('@', '_') or 'honest'}.json")
    cmd = [sys.executable, os.path.join(HERE, "doom_verify.py"), "--steps", str(N),
           "--B", str(B), "--K", str(K), "--workers", "2", "--json", js] + MARG
    if tamper:
        cmd += ["--tamper", tamper]
    subprocess.run(cmd, check=True, capture_output=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    r = json.load(open(js))
    got_check = (r["first_failure"] or {}).get("check")
    ok = r["accepted_steps"] == want and got_check == check
    rows.append(dict(tamper=tamper or "honest", accepted=r["accepted_steps"], expected=want,
                     first_failed_check=got_check, expected_check=check, ok=ok))
    print(rows[-1], flush=True)
# I/O cases, on a window that contains PRTF / READ / LSEEK (draft-derived start
# checkpoint at 61,470,000: its C0 tie is to the draft, which does not matter for a
# REJECTION test; the first PRTF is at window step 5277)
CKIO = "/home/alexlitz/c4_runs/speculation_doom/draft_61470000.ckpt"
NIO = 60_000
io_cases = [
    ("", NIO, None),
    ("out@5277", 5400, "C3_seam_io"),          # the draft claims a wrong printed byte
    ("reg@5277", 5277, "C1_step_regs"),        # wrong AX after the PRTF
    ("fdoff@100", 100 * K, "C3_seam_io"),      # wrong file offset at a seam
]
for tamper, want, check in io_cases:
    js = os.path.join(OUT, f"neg_io_{tamper.replace('@', '_') or 'honest'}.json")
    cmd = [sys.executable, os.path.join(HERE, "doom_verify.py"), "--ckpt", CKIO,
           "--steps", str(NIO), "--B", str(B), "--K", str(K), "--workers", "1", "--json", js] + MARG
    if tamper:
        cmd += ["--tamper", tamper]
    subprocess.run(cmd, check=True, capture_output=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    r = json.load(open(js))
    got_check = (r["first_failure"] or {}).get("check")
    ok = r["accepted_steps"] == want and got_check == check
    rows.append(dict(tamper="IO " + (tamper or "honest"), accepted=r["accepted_steps"],
                     expected=want, first_failed_check=got_check, expected_check=check,
                     io_steps=r["io_steps_executed_by_lanes"], ok=ok))
    print(rows[-1], flush=True)
# C0: tampered checkpoint (one register changed, recorded digest kept)
ck = pickle.load(open(CK, "rb"))
ck["regs"] = (ck["regs"][0], ck["regs"][1] ^ 1) + tuple(ck["regs"][2:])
bad = "/tmp/doom_c0_tampered.ckpt"
pickle.dump(ck, open(bad, "wb"))
p = subprocess.run([sys.executable, os.path.join(HERE, "doom_verify.py"), "--ckpt", bad,
                    "--steps", "1000", "--workers", "1", "--json", "/tmp/c0.json"] + MARG,
                   capture_output=True, text=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
c0 = dict(tamper="checkpoint AX^1, digest kept", refused=("C0 REJECT" in (p.stdout + p.stderr)),
          exit_code=p.returncode, ok=("C0 REJECT" in (p.stdout + p.stderr)) and p.returncode != 0)
rows.append(c0)
print(c0)
allok = all(r["ok"] for r in rows)
json.dump(dict(machine=MACHINE, window=dict(checkpoint=CK, steps=N, K=K, B=B), rows=rows,
               all_ok=allok),
          open(os.path.join(OUT, "negative_controls.json"), "w"), indent=1)
print("PROOF_RESULT:", "PROVEN" if allok else "REFUTED",
      f"Doom verifier ({MACHINE}): honest accepted in full (2 windows); 7 wrong drafts (4 compute, "
      "3 I/O) rejected at the predicted step/check; tampered checkpoint refused" if allok else rows)
sys.exit(0 if allok else 1)
