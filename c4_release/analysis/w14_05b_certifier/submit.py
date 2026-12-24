"""Queue jobs of wave14-05b-certifier (streamed certified interval forward, proof_complete_all/cif_stream.py).

  python submit.py GROUP [--dry]
GROUP:
  compare   TEST: streamed vs whole-stream certifier, per-position margins (7621d7b1 divide gate + memory set +
            short corpus88 programs; 78075c1e corpus88 376/700/675 = programs with uncertified positions)
  c88       one job per corpus88 program (88) on v5i+mul+cmp 7621d7b1, streamed
  divgate   the 34-program divide gate and the 11-program memory set on 7621d7b1, streamed
  c88_v5c   the nine corpus88 programs over 5,033 tokens on v5c+mul 78075c1e (never run there: memory)
Jobs run in the frozen worktree WT (a detached checkout of the branch commit).
"""
import json
import os
import sys
from pathlib import Path

Q = Path.home() / "c4_runs/proof_queue/pending"
WT = os.environ.get("W14_WT", "/home/alexlitz/c4_wt/w14-05b-certifier-q") + "/c4_release"
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
R = "/home/alexlitz/c4_runs/v5_mul"
O = "/home/alexlitz/c4_runs/w14_cert"
N, C = f"{R}/v5i_mulcmp.sparse.npz", f"{R}/v5c_mul.sparse.npz"
SHA = {N: "7621d7b1", C: "78075c1e"}
TAG = {N: "v5ic", C: "v5c"}
SIGNED = {N: 1, C: 0}
SEG = int(os.environ.get("SEG", "256"))
ENV = "PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2"
jobs = []


def job(id_, claim, method, domain, cmd, timeout, mem=4):
    jobs.append(dict(id=id_, target="0.5B certifier coverage (wave14-05b-certifier)", claim=claim, method=method, domain=domain,
                     cwd=f"{WT}/analysis/rebuild_05b_v5_mul", cmd=f"{ENV} {cmd}", threads=2, timeout_s=int(timeout), mem_gb=mem,
                     author="wave14-05b-certifier"))


def run(npz, args, out, seg=SEG):
    return (f"LLMVM_SIGNED_DIVMOD={SIGNED[npz]} {PY} cif_v5_run.py {npz} {args} --rdo queue:{TAG[npz]} --stream {seg} "
            f"--ckpt-dir {O}/ckpt --out {O}/{out}")


def what(npz):
    return (f"bounded KV (v5 eviction replayed on the reference stream), lemma RDO (readout bound from the PROVEN queue jobs "
            f"v5mul-{TAG[npz]}-readout-*, exact-max tier), streamed in segments of {SEG} rows, weights {SHA[npz]}")


grp = sys.argv[1]
progs = json.load(open(f"{O}/corpus88_programs_v5ic.json"))
if grp == "compare":
    sets = [("w14-cifs-compare-ic-divgate-s64", N, "--set divgate", "the 34-program divide gate", 7200, 64),
            ("w14-cifs-compare-ic-mem-s64", N, "--set mem", "the 11-program memory set + chained", 7200, 64),
            ("w14-cifs-compare-ic-c88a-s64", N, "--set corpus88 --ids 0 376 700 675 425 1", "corpus88 programs 0 376 700 675 425 1", 7200, 64),
            ("w14-cifs-compare-ic-c88b-s256", N, "--set corpus88 --ids 975 525", "corpus88 programs 975 525", 10800, 256),
            ("w14-cifs-compare-c-c88fail-s64", C, "--set corpus88 --ids 376 700 675", "corpus88 programs 376 700 675 (uncertified positions on 78075c1e)", 7200, 64)]
    for id_, npz, args, dom, to, seg in sets:
        job(id_, f"TEST: the streamed certifier (cif_stream.py, segments of {seg} rows) and the whole-stream certifier (cif05b.certify) give the "
            f"same uncertified position sets and per-position margins equal to 1e-6 relative on {dom}, weights {SHA[npz]}",
            "TEST", dom, run(npz, args, f"compare/{id_}.json", seg) + " --compare", to, 6)
if grp in ("c88", "c88_v5c"):
    npz = N if grp == "c88" else C
    sel = progs if grp == "c88" else [p for p in progs if p["tokens"] > 5033]
    only = set(os.environ.get("IDS", "").split())
    for p in sel:
        if only and p["id"] not in only:
            continue
        suf = "" if grp == "c88" else "-v5c"
        job(f"w14-cifs-c88-{p['id']}{suf}", f"CIF certification of corpus88 program {p['id']} ({p['desc']}, {p['tokens']} tokens): every emitted "
            f"token certified for every execution in F (A1-A8; exact-max softmax on the two readout heads), {what(npz)}",
            "other", f"corpus88 program {p['id']}", run(npz, f"--set corpus88 --ids {p['id']}", f"c88{suf}/{p['id']}.json"),
            max(1200, int(0.6 * p["tokens"]) + 600), 4)
if grp == "divgate":
    job("w14-cifs-divgate", f"CIF certification of the 34-program divide gate: every emitted token certified, {what(N)}", "other", "divgate",
        run(N, "--set divgate", "divgate.json"), 5400, 4)
    job("w14-cifs-mem", f"CIF certification of the memory set (short dup-gap store/load programs + chained): every emitted token certified, {what(N)}",
        "other", "mem set", run(N, "--set mem", "mem.json"), 5400, 4)
dry = "--dry" in sys.argv
for j in jobs:
    if dry:
        print(json.dumps(j)[:400]); continue
    tmp = Q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j, indent=1)); tmp.rename(Q / f"{j['id']}.json")
    print("submitted", j["id"])
