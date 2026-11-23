"""TEST jobs for the 2026-11-23 status map, submitted to ~/c4_runs/proof_queue (method TEST).
Re-runs each package's backing gate against the CURRENT canonical packages.

    python3 jobs.py            # list
    python3 jobs.py --submit   # write pending/<id>.json for jobs not yet pending/running/done

Timeouts are cost estimates measured on 2026-11-23 under load ~200 on 64 cores
(see STATUS_MAP_2026_11_23.md footnotes for the per-item basis).
"""
import json
import os
import sys

Q = os.path.expanduser("~/c4_runs/proof_queue")
WT = "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees"
R = f"{WT}/status-map/c4_release"                       # this worktree's c4_release
FP64 = f"{WT}/status-map/hf_release/c4-vm-minflop"      # llmvm-fp64 package (minflop-canonical)
FP32 = f"{WT}/pkg-fp32/hf_release/c4-vm-minflop-fp32"   # llmvm-fp32 package (release/llmvm-fp32 @218b8934)
Q05 = f"{WT}/pkg-05b/hf_release/llmvm-qwen2.5-0.5b"     # llmvm-qwen2.5-0.5b (release/llmvm-qwen05b @3b550cc2)
WRAP = f"bash {R}/analysis/status_map/wrap.sh"
PY = "env PYTHONHASHSEED=0 python3"


def job(jid, target, claim, cwd, cmd, timeout_s, threads=2, mem_gb=4, gpu=False):
    d = dict(id=f"test-{jid}", target=target, claim=claim, method="TEST",
             domain="as stated in claim (re-run of the package gate)", cwd=cwd, cmd=cmd,
             threads=threads, timeout_s=timeout_s, mem_gb=mem_gb,
             author="claude-opus-5.5 status/test-everything")
    if gpu:
        d["gpu"] = True
    return d


JOBS = [
    # ---- llmvm-fp64
    job("fp64-corpus88", "llmvm-fp64", "fp64 package tests/test_corpus.py: 88-program sample exit+stdout == reference",
        FP64, f"{WRAP} fp64-corpus88 {PY} -m pytest -q -p no:cacheprovider tests/test_corpus.py", 1200),
    job("fp64-corpus1096", "llmvm-fp64", "fp64 package: full 1,096 corpus exit+stdout == reference (package log claim)",
        R, f"{PY} analysis/status_map/corpus_pkg.py --pkg {FP64} --module c4vm_minflop", 2400),
    job("fp64-selfhost-ifelse", "llmvm-fp64", "fp64 on-machine cc of an if/else program: bytecode == host, runs to 10",
        R, f"{PY} analysis/status_map/selfhost_pkg.py --pkg {FP64} --module c4vm_minflop --src ifelse", 2400),
    job("fp64-selfhost-loop", "llmvm-fp64", "fp64 on-machine cc of a while-loop program: bytecode == host, runs to 45",
        R, f"{PY} analysis/status_map/selfhost_pkg.py --pkg {FP64} --module c4vm_minflop --src loop", 2400),
    job("fp64-selfemu-depth2", "llmvm-fp64", "fp64 package tests/test_selfemu.py stages A-E (depth-2 machine, ALU battery, depth-3 reference)",
        FP64, f"{WRAP} fp64-selfemu-depth2 {PY} -m pytest -q -p no:cacheprovider tests/test_selfemu.py", 7200),
    job("fp64-selfemu-depth3-machine", "llmvm-fp64", "fp64 depth-3 self-emulation ON the machine exits 15 (1,437,850 steps)",
        FP64, f"{WRAP} fp64-depth3-machine {PY} tests/test_selfemu.py --depth3-machine", 14400),
] + [
    job(f"fp64-ownforward-{p}", "llmvm-fp64", f"fp64 own-forward gate '{p}': emulator-on-machine trace + write log == real machine",
        R, f"{WRAP} fp64-ownforward-{p} {PY} -m c4_min.ownforward.gen_emulator --only {p}", t)
    for p, t in [("straightline", 3600), ("branch", 3600), ("cmpmix", 5400), ("callchain", 7200),
                 ("loopsum", 21600), ("array", 43200), ("divide", 43200)]
] + [
    # ---- llmvm-fp32
    job("fp32-corpus88", "llmvm-fp32", "fp32 package tests/test_corpus.py: 88-program sample exit+stdout == reference",
        FP32, f"{WRAP} fp32-corpus88 {PY} -m pytest -q -p no:cacheprovider tests/test_corpus.py", 3600),
    job("fp32-corpus1096", "llmvm-fp32", "fp32 package: full 1,096 corpus exit+stdout == reference (package log claim)",
        R, f"{PY} analysis/status_map/corpus_pkg.py --pkg {FP32} --module c4vm_minflop_fp32", 10800),
    job("fp32-selfhost-oneliner", "llmvm-fp32", "fp32 package tests/test_selfhost.py: on-machine cc bytecode == host, exit 42",
        FP32, f"{WRAP} fp32-selfhost {PY} -m pytest -q -p no:cacheprovider tests/test_selfhost.py", 3600),
    job("fp32-selfhost-ifelse", "llmvm-fp32", "fp32 on-machine cc of an if/else program: bytecode == host mod 2^32, runs to 10",
        R, f"{PY} analysis/status_map/selfhost_pkg.py --pkg {FP32} --module c4vm_minflop_fp32 --src ifelse", 10800),
    job("fp32-selfemu-depth2", "llmvm-fp32", "fp32 package tests/test_selfemu.py stages A-D incl. machine self-emulation (depth 2)",
        FP32, f"{WRAP} fp32-selfemu-depth2 {PY} -m pytest -q -p no:cacheprovider tests/test_selfemu.py", 21600),
    job("fp32-doom-100k", "llmvm-fp32", "fp32 machine vs translated-ABI replica: 100,000 Doom-prefix steps PC/AX/SP/BP/halt/stdout exact",
        R, f"{WRAP} fp32-doom-100k {PY} c4_min/doom_minparam/run_machine_fp32.py --steps 100000 --report /tmp/status_map_fp32_doom_100000.json", 21600),
    # ---- census (fp64 + fp32 counts in the matrix)
    job("minparam-census", "llmvm-fp64+fp32", "census reproduces fp64 21/217/444 and fp32 26/332/2,418 (distinct/stored/unrolled)",
        R, f"{PY} examples/fp64_vs_fp32_census_and_pythia_fit.py > /tmp/status_map_census.log 2>&1; cat /tmp/status_map_census.log; "
           "if grep -q 'distinct   21 | looped   217 | unrolled   444' /tmp/status_map_census.log && "
           "grep -q 'distinct   26 | looped   332 | unrolled  2418' /tmp/status_map_census.log; "
           "then echo 'PROOF_RESULT: PROVEN census fp64 21/217/444, fp32 26/332/2418'; "
           "else echo 'PROOF_RESULT: REFUTED census numbers differ from the matrix'; exit 1; fi", 900),
    # ---- llmvm-qwen2.5-0.5b
    job("q05b-smoke", "llmvm-qwen2.5-0.5b", "0.5B package tests/test_smoke.py (shape+hash, IMM/HALT, 6*7, guards) on CPU",
        Q05, f"{WRAP} q05b-smoke {PY} -m pytest -q -p no:cacheprovider tests/test_smoke.py", 5400, mem_gb=6),
    job("q05b-battery-gpu", "llmvm-qwen2.5-0.5b", "0.5B package build battery (test_slow::test_battery, 11 programs incl DIV/MOD) every frame exact",
        R, f"{PY} analysis/status_map/q05b_pkg_gate.py --pkg {Q05} --gate battery --device cuda --min-free-gb 4", 7200, mem_gb=6, gpu=True),
    job("q05b-corpus88-gpu", "llmvm-qwen2.5-0.5b", "0.5B package 88-program corpus sample (test_slow::test_corpus_sample) every frame + exit exact, 0 skips",
        R, f"{PY} analysis/status_map/q05b_pkg_gate.py --pkg {Q05} --gate corpus88 --device cuda --min-free-gb 4", 21600, mem_gb=6, gpu=True),
]


def main():
    have = set()
    for sub in ("pending", "running", "done"):
        have |= {f[:-5] for f in os.listdir(f"{Q}/{sub}") if f.endswith(".json")}
    for j in JOBS:
        st = "exists" if j["id"] in have else "new"
        print(f"{j['id']:36s} {j['timeout_s']:6d}s {'GPU' if j.get('gpu') else 'cpu'} {st}")
        if "--submit" in sys.argv and st == "new":
            tmp = f"{Q}/pending/.{j['id']}.tmp"
            json.dump(j, open(tmp, "w"), indent=1)
            os.rename(tmp, f"{Q}/pending/{j['id']}.json")


if __name__ == "__main__":
    main()
