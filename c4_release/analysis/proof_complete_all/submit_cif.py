"""Submit the CIF certification jobs to the proof queue (ids ca-cif-*).  Run once."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
Q = Path.home() / "c4_runs/proof_queue/pending"
FAM = ("F = every fp32 execution of the stock Qwen2 forward on the stored v2 weights 8306321d satisfying A1-A8 "
       "(any summation order/tree/split-K, FMA or not, sparse or dense kernels, KV cache or recompute, any chunking, "
       "masked-padding lanes, CUDA-graph replay; A3-A6 elementwise accuracy as checked by ca-cif-impl-*)")


def sub(jid, claim, cmd, timeout, domain):
    j = dict(id=jid, target="complete-all: 0.5B order invariance (CIF)", method="other", claim=claim,
             domain=domain, cwd=str(HERE), cmd=cmd, threads=2, timeout_s=timeout, mem_gb=6,
             author="proof/complete-all")
    t = Q / (jid + ".json.tmp")
    t.write_text(json.dumps(j, indent=1))
    os.rename(t, Q / (jid + ".json"))
    print("submitted", jid, timeout)


def main():
    import cif_run
    claim = ("every token of the reference trace of every program in {sel} is emitted by EVERY execution in " + FAM
             + " of the greedy loop on that program's prompt (certified interval forward: target lower bound > all "
               "other upper bounds at every prediction position, induction over positions)")
    sub("ca-cif-battery", claim.format(sel="the package battery (11 programs)"),
        "python3 cif_run.py --set battery", 7200, "battery, all 11 programs, all prediction positions")
    for i in range(4):
        sub(f"ca-cif-divgate-{i}of4", claim.format(sel=f"the 34-program divmod gate (validate_divmod_integrated.cases), shard {i}/4 of the length-sorted list"),
            f"python3 cif_run.py --set divgate --shard {i}/4", 10800, f"divgate shard {i}/4")
    for i in range(8):
        sub(f"ca-cif-divmod-{i}of8", claim.format(sel=f"the DIV/MOD edge grid (a,b in {{0,1,7,0xFF,0x100,0x7FFFFFFF,0x80000000,0xFFFFFFFF}}, IMM a;PSH;IMM b;DIV|MOD;HALT), shard {i}/8"),
            f"python3 cif_run.py --set divmod --shard {i}/8", 10800, f"divmod grid shard {i}/8")
    P = cif_run.programs("corpus88")
    short = [p for p in P if len(p["ids"]) <= 5000]
    long_ = sorted([p for p in P if len(p["ids"]) > 5000], key=lambda p: len(p["ids"]))
    for i in range(8):
        sub(f"ca-cif-c88-short-{i}of8", claim.format(sel=f"corpus88 programs with prompt+trace <= 5000 tokens ({len(short)} programs), shard {i}/8 of the length-sorted list"),
            f"python3 cif_run.py --set corpus88 --max-tokens 5000 --shard {i}/8", 21600, f"corpus88 <=5000 tokens shard {i}/8")
    for p in long_:
        T = len(p["ids"])
        sub(f"ca-cif-c88-long-{p['id']}", claim.format(sel=f"corpus88 program {p['id']} ({p['desc']}, {T} tokens)"),
            f"python3 cif_run.py --set corpus88 --ids {p['id']}", int(min(86400, 3600 + T * 2.5)), f"corpus88 program {p['id']}")
    sub("ca-cif-v1-negative-control", "soundness control: on v1 weights (5bccf8bb, git 33b9847f) the certifier REJECTS every position "
        "of divgate program div_small3 where the COO summation order is known to flip the token (111,112,113; 05bstep-coo-locate)",
        "python3 cif_run.py --set divgate --ids div_small3 --weights-ref 33b9847f --expect-fail div_small3:111,112,113 --out results/cif_v1_negctl.json",
        3600, "v1 div_small3")


if __name__ == "__main__":
    main()
