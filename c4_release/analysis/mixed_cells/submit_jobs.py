#!/usr/bin/env python3
"""Submit the mixcells-* proof-queue jobs (LLMVM_MIXED.md §5.6, HORIZONS.md §2.4).
*[draft -- AI-written, pending review]*   usage: submit_jobs.py [--dry]"""
import json
import os
import sys
from pathlib import Path

Q = Path.home() / "c4_runs/proof_queue/pending"
CWD = str(Path(__file__).resolve().parents[2])
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
P = "c4_min/minparam_frames/proofs/"
FP = {"neural": "610c8e98", "tool": "9583209d"}
OPS = ["LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI", "SI", "PSH", "OR", "XOR", "AND",
       "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR", "ADD", "SUB", "MUL", "HALT", "NOP", "LC", "SC",
       "PRTF", "READ", "OPEN", "CLOS"]
AUTHOR = "mixcells-agent (branch proof/mixed-cells-inbuild-inventory)"
jobs = []


def J(id_, claim, method, domain, cmd, timeout, threads=2, mem=4):
    jobs.append(dict(id=id_, target=id_.rsplit("-", 1)[0], claim=claim, method=method, domain=domain,
                     cwd=CWD, cmd=cmd, threads=threads, timeout_s=timeout, mem_gb=mem, author=AUTHOR))


J("mixcells-doom-outside",
  "mixed Doom variant 1b63ba67: every fp32-designated cell outside the next-frame step-core slice (153: "
  "query-address + io-flag, memory-key, emission-gate cells) is float-exact under the dtype plan (fp32 at "
  "mant 24 any summation order, round range 2^22; fp64 at 53), no round ties, gates integral; negative "
  "controls (fp32 cells at 11 bits) refuted", "Z3",
  "S: all 43 opcodes x every 32-bit register/imm/memory-read input; K: P,PIN<2^22, 0/1 flags, one-hot "
  "roles, address bytes; G: 0/1 flags, one-hot roles",
  f"{PY} {P}check_mixed_outside.py --doom --negative --timeout 1800", 14400)
J("mixcells-doom-recip",
  "mixed Doom variant 1b63ba67, its own reciprocal cells (fp64 in the plan): Q0 in floor(a/b)+{-1,0,1} for "
  "all a,b<2^32 (b=0 -> 0), any summation order", "other", "all a, b < 2^32 (rigorous error bound)",
  f"{PY} {P}check_recip.py --kind mixed --doom", 1200, 1, 3)
for io in ("neural", "tool"):
    fp = FP[io]
    J(f"mixcells-iw-{io}-outside",
      f"mixed {io} unbounded in_wrap {fp}: every fp32 cell outside the next-frame slice (153) float-exact "
      f"under the dtype plan; negative controls refuted", "Z3",
      "S: all 36 opcodes x every 32-bit input; K; G (as mixcells-doom-outside)",
      f"{PY} {P}check_mixed_outside.py --io {io} --in-wrap --negative --timeout 1800", 14400)
    J(f"mixcells-iw-{io}-recip",
      f"mixed {io} unbounded in_wrap {fp}: its reciprocal cells give Q0 in floor(a/b)+{{-1,0,1}} for all "
      f"a,b<2^32 (b=0 -> 0), any summation order", "other", "all a,b<2^32",
      f"{PY} {P}check_recip.py --kind mixed --io {io} --unbounded --in-wrap", 1200, 1, 3)
    for cfg, flag, txt in (("plan", "", "under the mixed dtype plan (fp32 cells at mant 24 any order, fp64 at 53)"),
                           ("allfp64", " --no-plan", "with every cell at fp64 (mant 53)")):
        base = f"{PY} {P}check_alu.py --kind mixed --io {io} --unbounded --in-wrap{flag} --timeout 7200"
        J(f"mixcells-iw-{io}-stepcore-{cfg}-nodivmod",
          f"mixed {io} unbounded in_wrap build {fp}, {txt}: the 34 opcodes other than DIV, MOD (incl. I/O "
          f"ops) give next frame == reference step for all 32-bit inputs, float-exact; key/byte cells; "
          f"negative controls refuted (DIV, MOD: the -divmod part)", "Z3",
          "all 32-bit register/imm/memory-read inputs, 34 opcodes",
          base + " --ops " + ",".join(OPS) + " --negative", 28800, 2, 6)
        J(f"mixcells-iw-{io}-stepcore-{cfg}-divmod",
          f"mixed {io} unbounded in_wrap build {fp}, {txt}: DIV, MOD (unsigned build) next frame == "
          f"reference for all 32-bit inputs, float-exact, given check_recip (mixcells-iw-{io}-recip)", "Z3",
          "all 32-bit inputs, DIV and MOD", base + " --ops DIV,MOD", 14400, 2, 6)

for j in jobs:
    print(j["id"], "|", j["cmd"])
    if "--dry" not in sys.argv:
        tmp = Q / f".{j['id']}.tmp"
        tmp.write_text(json.dumps(j, indent=1))
        os.rename(tmp, Q / f"{j['id']}.json")
