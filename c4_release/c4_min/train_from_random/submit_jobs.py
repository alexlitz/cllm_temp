#!/usr/bin/env python3
"""submit_jobs.py — write the proof/test queue jobs for one trained theta.
*[draft — AI-written, pending review]*

    python submit_jobs.py results/rung1_masked_seed0.json [--dry]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")


def jobs(theta):
    tag = os.path.basename(theta).replace(".json", "").replace("rung1_", "").replace("_", "-")
    th = os.path.abspath(theta)
    base = dict(cwd=HERE, threads=2, mem_gb=3, author="train-from-random (w3)")
    out = []
    small = {"dec": "argmax of trained decode == op for all 40 opcodes",
             "cam": "trained CAM match cell == full 8-nibble match on all 256 patterns; value read == 1",
             "add": "trained byte-column cell exact on all 131,072 (a,b,c); ripple/radix/sub identity (Z3)",
             "mul": "silu(wu*a)==wu*a exact for all 65,536 halves; gate weights powers of two, product 1; wH == 2^16",
             "bit": "trained per-bit cell exact on every lane x background, all 3 ops; lanes in {0,1}; w2 == 2",
             "shift": "twin.shift2 with trained base == SHL/SHR spec for every v < 2^32, every count (Z3 via code)"}
    for u, claim in small.items():
        out.append(dict(base, id=f"tfr-{tag}-unit-{u}", target="trained fp64 twin", claim=claim,
                        method="EXH" if u not in ("shift",) else "Z3",
                        domain="full unit domain", timeout_s=1800,
                        cmd=f"python3 check_units_trained.py --theta {th} --unit {u}"))
    for i in range(8):
        out.append(dict(base, id=f"tfr-{tag}-cmp-s{i}of8", target="trained fp64 twin",
                        claim=f"trained eq/lt/gt decisions exact on every integer delta in shard {i}/8 of "
                              f"[-(2^32-1), 2^32-1]" + ("; fold over all v < 2^32; combos" if i == 0 else ""),
                        method="EXH", domain=f"delta shard {i}/8", timeout_s=5400,
                        cmd=f"python3 check_units_trained.py --theta {th} --unit cmp --shard {i} --nshard 8"))
    for i in range(16):
        out.append(dict(base, id=f"tfr-{tag}-div-s{i}of16", target="trained fp64 twin",
                        claim=f"trained log-sink reciprocal: |r d - 1| bound for every divisor in shard {i}/16 of "
                              f"[1,2^32) gives 1/2 + 2^32 D < 1; with the Z3 +-1 correction lemma => DIV/MOD exact "
                              f"for every dividend", method="EXH+Z3", domain=f"divisor shard {i}/16",
                        timeout_s=5400,
                        cmd=f"python3 check_units_trained.py --theta {th} --unit div --shard {i} --nshard 16"))
    out.append(dict(base, id=f"tfr-{tag}-step", target="trained fp64 twin",
                    claim="composed-step theorem (proof_step.py) on the trained twin, opcodes 0..29, 38, 39 x "
                          "control, modulo the T-* unit lemmas", method="Z3", domain="all states in I_fp64",
                    timeout_s=3600, cmd=f"python3 proof_step_trained.py --theta {th}"))
    for i in range(4 if "--corpus" in sys.argv else 0):
        out.append(dict(base, id=f"tfr-{tag}-corpus-s{i}of4", target="trained fp64 twin",
                        claim=f"corpus 1096 shard {i}/4: every program, every step (PC,AX,SP,BP,halt) equal to the "
                              f"shipped fp64 machine, exit == expected, stdout equal", method="TEST",
                        domain=f"programs i % 4 == {i}", timeout_s=5400,
                        cmd=f"python3 gate_corpus.py --theta {th} --shard {i}/4 "
                            f"--json results/gate_{tag}_s{i}.json"))
    return out


if __name__ == "__main__":
    js = jobs(sys.argv[1])
    for j in js:
        if "--dry" in sys.argv:
            print(j["id"], j["cmd"])
            continue
        tmp = os.path.join(Q, "." + j["id"] + ".tmp")
        json.dump(j, open(tmp, "w"), indent=1)
        os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print(len(js), "jobs")
