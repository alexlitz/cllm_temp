#!/usr/bin/env python3
"""Write the svfix-* queue jobs (temp name + rename).  cwd = this checkout's c4_release."""
import json
import os
import sys

Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
CWD = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
D = "analysis/speculation_all/soundness_regress"
E1 = "OMP_NUM_THREADS=1 PYTHONHASHSEED=0 "
E2 = "OMP_NUM_THREADS=2 PYTHONHASHSEED=0 "
REJ = ("TEST (regression of the proof agent's counterexample, now expected REJECTED by the "
       "fixed code; control shows the pre-fix code accepts it): ")
J = []


def job(id_, method, claim, domain, cmd, timeout_s, mem_gb=3, threads=1):
    J.append(dict(id=id_, target="spec-verifier-soundness", claim=claim, method=method,
                  domain=domain, cwd=CWD, cmd=cmd, threads=threads, timeout_s=timeout_s,
                  mem_gb=mem_gb, author="fix/spec-verifier-soundness"))


# ---- the five counterexamples (+ io_hybrid stdout) as regression jobs
job("svfix-cex-pipe-label", "TEST", REJ + "pipelined_tier2 chunk-label replay (ca-verify-pipe-label-cex) "
    "is rejected by the fixed Packer in serial/python/native modes; honest draft accepted in full",
    "one loop program, K=16 B=4, fp64 CPU", E2 + f"python3 {D}/label_replay.py", 1200, 5, 2)
job("svfix-cex-io-stdout", "TEST", REJ + "io_hybrid.run_io returns only accepted I/O output "
    "(ca-verify-io-stdout-cex)", "one printf loop program, fp64 CPU",
    E2 + f"python3 {D}/io_stdout.py", 1200, 4, 2)
job("svfix-cex-shortround", "TEST", REJ + "doom_verify.verify_round short-round store leak "
    "(ca-verify-e1m1-shortround-cex) is rejected (C3); honest short rounds accepted == serial",
    "7-instruction program, K=8, B=2, rounds n=11 and n=2", E1 + f"python3 {D}/short_round.py", 600)
job("svfix-cex-fdext", "TEST", REJ + "fd seam state (absolute fd path) is complete for OPEN path "
    "forms x, ./x, sub/x, sub/../x, ../y, absolute, symlink (ca-verify-e1m1-fdext-cex)",
    "7 path forms x 2 verifiers, temp dir", E1 + f"python3 {D}/fd_ext.py", 300, 2)
job("svfix-cex-fromhex", "TEST", REJ + "LiteHost raises where common.Host raises on frame-shaped "
    "non-hex lines; lanes reject that step with C4_io_abort (ca-verify-e1m1-fromhex-cex)",
    "8 lines x 6 feed splits; 4-instruction lane program", E1 + f"python3 {D}/fromhex.py", 600, 3)
job("svfix-cex-shim-resume", "TEST", REJ + "bytecam bulk_load_pages on a non-fresh CAM leaves "
    "the state of a fresh load (ca-verify-shim-resume-cex)",
    "minimal cex, 200 random dirty CAMs, real Doom data + 41.5M ckpt; fp64+fp32 shims, both copies",
    E1 + f"python3 {D}/shim_resume.py", 1200, 4)
# ---- the proof agent's soundness checks, re-run against the fixed code
job("svfix-shim-bulkload", "Z3", "bytecam bulk_load_pages (AST-extracted from both FIXED copies, "
    "which reset the lane first) builds exactly cell == LE(bytes) for every window holding a "
    "nonzero byte, key index sorted, dirty False -- from ANY prior CAM state (reset head "
    "AST-checked); _compose == LE by symbolic execution",
    "all pages / bytes (Z3, symbolic); vendored copy windows [0,2^32-4], c4_min copy mod 2^32",
    f"python3 {D}/shim_bulkload.py --part bulkload", 1800, 3)
job("svfix-pipe-exh", "EXH", "Real code path pipelined_tier2.Packer (fixed: own chunk counter) "
    "+ Verifier + tier2_core.SegmentPack/verify_pack with real fp64 lanes vs stock serial step() "
    "B=1: for every one of the 2^14 drafts of the 14-lie family of ca-verify-pipe-exh, every "
    "accepted row equals the serial row and the honest draft is accepted in full",
    "exactly the 2^14 drafts of that family; loop program K=2 B=3 two chunks",
    E2 + f"python3 {D}/pipeline_exh.py --shard 0/1", 3600, 4, 2)
for T, P in [(1, 1), (2, 1), (3, 2), (4, 2)]:
    job(f"svfix-hostequiv-T{T}P{P}", "EXH",
        "E1M1 host seam state, FIXED LiteHost (8-tuple state incl. fromhex state): A1-A5 AST "
        "checks of ca-verify-e1m1-hostequiv (A4 updated to the 8-tuple) + F: fromhex_step == "
        "bytes.fromhex on every string <= 6 over the 10-class alphabet (whole, bytewise, every "
        "2-split) + E: every event sequence <= 6 over {read n<=3, output any 1..2-byte string "
        f"over {{a,z,newline}}, SEAM}} with frame constants (T,P)=({T},{P}): alpha(Host) == "
        "LiteHost.state incl. hx and READ results equal after every event, and LiteHost raises "
        "exactly where Host raises (no exclusions)",
        f"AST of the real classes; F all strings <= 6; E all sequences <= 6 (17 events), T={T} P={P}",
        E1 + f"python3 {D}/host_equiv.py --N 6 --configs {T},{P} "
             f"--json {D}/results_host_equiv_T{T}P{P}.json", 7200, 2)
job("svfix-hostequiv-neg", "TEST", "negative control: a LiteHost mutant whose seam drops `owed` "
    "is caught by the fixed host_equiv EXH (N=5) in every (T,P) config",
    "N=5, configs (1,1),(2,1),(3,2),(4,2)",
    E1 + f"python3 {D}/host_equiv.py --N 5 --negative --json {D}/results_host_equiv_neg.json", 3600, 2)
job("svfix-pipe-adv-fp64", "TEST", "pipelined adversarial gate (adversarial_pipelined.py A0-A6, "
    "P7-P9 python + native, IO0-IO2) passes on fp64 with the fixed Packer and io_hybrid",
    "the gate's fixed draft set", E2 + "python3 analysis/speculation_all/adversarial_pipelined.py "
    "--machine fp64", 3600, 5, 2)
job("svfix-pipe-adv-fp32", "TEST", "same gate on fp32", "the gate's fixed draft set",
    E2 + "python3 analysis/speculation_all/adversarial_pipelined.py --machine fp32", 7200, 5, 2)
# ---- headline re-runs with the fixed verifiers
job("svfix-rerun-doom-boot-halt", "TEST", "Doom boot->HALT (fp64, one doom_verify --boot run, "
    "3 verifier workers) under the FIXED verifier: all 97,552,051 steps accepted, HALT verified, "
    "stdout sha / title-frame sha / lane I/O count == the recorded run",
    "translated steps 0..HALT (every step verified by the lanes)",
    E1 + f"python3 {D}/rerun_headline.py doom-boot --workers 3", 3 * 3600, 5, 4)
job("svfix-rerun-e1m1-12frames", "TEST", "E1M1 12 frames from boot (fp64, e1m1_verify, 3 "
    "workers) under the FIXED verifier: every step accepted, 12/12 frames == committed c4vm32 "
    "hashes, same accepted steps / lane I/O / frame hashes as the recorded run",
    "boot..frame 12 (434,534,400 drafted steps)",
    E1 + f"python3 {D}/rerun_headline.py e1m1 --workers 3", 6 * 3600, 5, 4)
job("svfix-rerun-e1m1-neg", "TEST", "E1M1 negative controls (honest, inbyte@3000, drain@4000, "
    "sdiv@0) under the FIXED verifier: same accepted prefix and failing check as recorded",
    "1M-step windows from boot", E1 + f"python3 {D}/rerun_headline.py e1m1-neg", 1800, 4, 3)
job("svfix-rerun-doom-neg", "TEST", "Doom negative controls (doom/negative_controls.py: honest + "
    "4 compute + 3 I/O wrong drafts + tampered checkpoint) under the FIXED verifier",
    "the 300K window at 41.5M and the 60K I/O window at 61.47M",
    "NEG_OUT=analysis/speculation_all/doom/results/fixed_verifiers " + E1 +
    "python3 analysis/speculation_all/doom/negative_controls.py", 3600, 4, 3)
for m in ("fp64", "fp32"):
    job(f"svfix-rerun-corpus-{m}", "TEST", f"{m} 1,096 corpus under the sound rule (CPU B=512 "
        f"K=64, 4 workers): 1096/1096 programs, 84,908/84,908 steps, 1096/1096 exits",
        "tests/test_suite_1000.py corpus", E2 + f"python3 analysis/speculation_all/pipelined_tier2.py "
        f"corpus --machine {m} --device cpu --B 512 --K 64 --workers 3 --threads 1 "
        f"--tag cpu_b512_w3_fixedverif", 3600, 5, 4)
    job(f"svfix-rerun-selfhost-{m}", "TEST", f"{m} self-host (oneliner/ifelse/loop) through the "
        f"FIXED io_hybrid (accepted-only stdout): bytecode == host compiler, compiled exits "
        f"correct, 3/3", "3 self-host programs", E2 + f"python3 analysis/speculation_all/io_hybrid.py "
        f"selfhost --machine {m} --device cpu --B 256 --K 64 --tag cpu_b256_k64_fixedverif",
        3600, 5, 2)
    job(f"svfix-rerun-selfemu-{m}", "TEST", f"{m} self-emulation depth 2/3 + 5 ALU programs "
        f"(native pipeline, fixed Packer, CPU B=256 K=250): exits 15/expected, accepted == recorded",
        "7 self-emulation programs", E1 + f"python3 {D}/rerun_headline.py selfemu --machine {m}",
        3 * 3600 if m == "fp32" else 3600, 5, 4)
job("svfix-rerun-long-fp64", "TEST", "fp64 loop300k + mulmod, CPU B=512 K=250, serial-chunks AND "
    "python-pipelined modes (the modes the Packer label fix changes): accepted == recorded",
    "2,044,000-step windows", E1 + f"python3 {D}/rerun_headline.py long", 3600, 5, 4)

if __name__ == "__main__":
    only = set(sys.argv[1:])
    for j in J:
        if only and j["id"] not in only:
            continue
        tmp = os.path.join(Q, "." + j["id"] + ".tmp")
        json.dump(j, open(tmp, "w"), indent=1)
        os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
        print("submitted", j["id"])
