#!/usr/bin/env python3
"""submit_jobs32.py — queue jobs for one trained fp32 theta.  *[draft — AI-written, pending review]*

    python submit_jobs32.py results/rung1fp32_masked_seed0.json [--dry] [--corpus]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
CLAIMS = {
    "dec": "argmax of the trained fp32 decode head == op for all 40 opcodes",
    "cam": "trained CAM match cell == full 8-nibble match on all 256 patterns; wv*v == v for every half v < 2^16",
    "half": "trained half base: fold16/hnorm == (x mod 2^16, floor(x/2^16) mod 2^16) for every integer x in [-2^20,2^20) and every 2^k, k<=31",
    "add": "trained byte column exact (fp32) on all 131,072 (a,b,c); ripple/radix/sub identity (Z3)",
    "mul": "trained gate == a*b (fp32) on all 65,536 byte pairs; carry decode exact for every column sum < 2^19; radix 256; schoolbook low word (Z3)",
    "bit": "trained per-bit cell exact on every bit position x lane x background {0,0xFFFF}^2, 3 ops; lanes in {0,1}; ladder 2^k",
    "cmp": "trained half eq/lt/gt exact on every delta in [-65535,65535]; sign threshold on every hi half; combos; Z3: composition gives the 6 signed 32-bit predicates and ULT for all v,x",
    "shift": "trained pow2h exact for every count in [0,64); Z3: SHR recipe == arithmetic shift for all v, n",
    "div": "trained shl1 exact on every (lo,bit) and (hi,carry); qinc exact on every even half; (with cmp/add lemmas: every restoring-division primitive equals the shipped one)",
}


def jobs(theta, corpus):
    tag = os.path.basename(theta).replace(".json", "").replace("rung1fp32_", "").replace("_", "-")
    th = os.path.abspath(theta)
    base = dict(cwd=HERE, threads=2, mem_gb=3, author="train-followups fp32 rung1 (w7)")
    out = []
    for u, claim in CLAIMS.items():
        out.append(dict(base, id=f"tfu-fp32-{tag}-unit-{u}", target="trained fp32 limb twin", claim=claim,
                        method="EXH+Z3" if u in ("add", "mul", "cmp", "shift") else "EXH",
                        domain="full unit domain as stated", timeout_s=1800,
                        cmd=f"python3 check_units32.py --theta {th} --unit {u}"))
    out.append(dict(base, id=f"tfu-fp32-{tag}-heldout", target="trained fp32 limb twin",
                    claim="20,000 fresh random single steps (seed 5000) equal to the shipped fp32 step",
                    method="TEST", domain="sampled states (BATTERY)", timeout_s=3600,
                    cmd=f"python3 heldout32.py --theta {th} --n 20000 --seed 5000"))
    if corpus:
        for i in range(8):
            out.append(dict(base, id=f"tfu-fp32-{tag}-corpus-s{i}of8", target="trained fp32 limb twin",
                            claim=f"corpus 1096 shard {i}/8: every program, every step (PC,AX,SP,BP halves, halt) equal to the shipped fp32 machine, exit == expected, stdout equal",
                            method="TEST", domain=f"programs i % 8 == {i}", timeout_s=7200, threads=1,
                            cmd=f"python3 gate_corpus32.py --theta {th} --shard {i}/8 --json results/gate32_{tag}_s{i}.json"))
    return out


if __name__ == "__main__":
    js = jobs(sys.argv[1], "--corpus" in sys.argv)
    for j in js:
        if "--dry" in sys.argv:
            print(j["id"], j["cmd"]); continue
        tmp = os.path.join(Q, "." + j["id"] + ".tmp")
        json.dump(j, open(tmp, "w"), indent=1)
        os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print(len(js), "jobs")
