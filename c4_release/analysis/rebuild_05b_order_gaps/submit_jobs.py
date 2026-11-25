"""Write the order-gaps proof / test jobs into ~/c4_runs/proof_queue/pending (temp name + rename).

  python submit_jobs.py proofs|cif|cpu  [--npz NPZ] [--fixes mul,...] [--tag og]
"""
import argparse, json, os
from pathlib import Path
Q = Path.home() / "c4_runs/proof_queue/pending"
WT = Path(__file__).resolve().parents[3]
C4 = WT / "c4_release"
HERE = C4 / "analysis/rebuild_05b_order_gaps"
V4D = C4 / "analysis/rebuild_05b_v4_divide"
ap = argparse.ArgumentParser(); ap.add_argument("which"); ap.add_argument("--npz", required=True)
ap.add_argument("--fixes", default="mul"); ap.add_argument("--tag", default="og"); ap.add_argument("--suffix", default="")
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
NPZ = Path(a.npz).expanduser().resolve()
SHA = json.loads(Path(str(NPZ) + ".json").read_text())["sha256"]
AUTH = "rebuild/05b-order-gaps"
jobs = []


def job(id_, claim, method, domain, cwd, cmd, threads=2, timeout=3600, mem=4, **kw):
    jobs.append(dict(id=f"{a.tag}-{id_}{a.suffix}", target="0.5B order-certification gaps (v4 + opt-in fixes)",
                     claim=claim + f" [weights {SHA[:8]}, build(version=4, fixes={a.fixes})]", method=method, domain=domain,
                     cwd=str(cwd), cmd=cmd, threads=threads, timeout_s=timeout, mem_gb=mem, author=AUTH, **kw))


env = f"PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2"
if a.which == "proofs":
    job("npz-provenance", f"{NPZ.name} is array-for-array the sparse export of a fresh build(version=4, fixes=({a.fixes})) "
        f"from this tree (state-dict sha {SHA})", "other", "whole artifact", HERE,
        f"{env} PYTHONPATH={C4} python3 npz_provenance.py {NPZ} --fixes {a.fixes}", mem=6, timeout=2400)
    job("mul-order-free", "every MUL accumulator (L8 enable, 528 L10 products, L11-L18 digit/carry banks) is exact in every fp32 "
        "summation order incl. FMA, and the digit/carry recurrence gives a*b mod 2^32, for ALL 32-bit a, b (inventory read from "
        "the weights; exhaustive over column values; Z3 composition); cond. G' (exact +-1.5 operand bits), N, NI'",
        "EXH+Z3", "all a, b in [0,2^32) (all column states t in [0, max_c])", HERE, f"{env} python3 mul_order_free.py {NPZ}", timeout=2400)
    job("tf-mul-orders", "teacher-forced MUL battery (225 edge pairs + 256 random, + a MUL/SHL/SHR chain): argmax == reference at "
        "every position under CSR, COO and reversed-COO summation orders", "TEST", "482 programs x 3 orders", HERE,
        f"{env} python3 tf_check.py {NPZ} --set mul --n 256 --orders csr,coo,coo_rev", timeout=14400, mem=5)
if a.which == "cif":
    for i in range(4):
        job(f"cif-divgate-{i}of4", f"CIF certification of the 34-program divide gate, shard {i}/4: every fp32 execution in F(A1-A8) "
            f"emits the reference trace (incl. lemma UNI)", "other", f"divgate shard {i}/4", V4D,
            f"{env} python3 on_weights.py {NPZ} cif_run.py --set divgate --shard {i}/4 --out {HERE}/results/cif_divgate_{i}of4_{a.tag}.json",
            timeout=14400, mem=6)
    for i in range(8):
        job(f"cif-divmod-{i}of8", f"CIF certification of the DIV/MOD edge grid (128 programs), shard {i}/8", "other",
            f"divmod shard {i}/8", V4D,
            f"{env} python3 on_weights.py {NPZ} cif_run.py --set divmod --shard {i}/8 --out {HERE}/results/cif_divmod_{i}of8_{a.tag}.json",
            timeout=14400, mem=6)
    for i in range(8):
        job(f"cif-c88-short-{i}of8", f"CIF certification of corpus88 programs with prompt+trace <= 5000 tokens, shard {i}/8 of the "
            f"length-sorted list", "other", f"corpus88 <=5000 tokens shard {i}/8", V4D,
            f"{env} python3 on_weights.py {NPZ} cif_run.py --set corpus88 --max-tokens 5000 --shard {i}/8 --out {HERE}/results/cif_c88_short_{i}of8_{a.tag}.json",
            timeout=36000, mem=6)
Q.mkdir(parents=True, exist_ok=True)
for j in jobs:
    if a.dry:
        print(json.dumps(j)[:300]); continue
    tmp = Q / f".{j['id']}.json.tmp"
    tmp.write_text(json.dumps(j, indent=1))
    tmp.rename(Q / f"{j['id']}.json")
    print("queued", j["id"])
