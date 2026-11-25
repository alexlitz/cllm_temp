#!/usr/bin/env python3
"""Write the ca-verify-e1m1-* queue jobs (temp name + rename)."""
import json
import os

Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
CWD = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
D = "analysis/proof_ca_verify/e1m1"
ENV = "OMP_NUM_THREADS=1 PYTHONHASHSEED=0 "
HE_CLAIM = ("E1M1 host seam state on the real source: A1 LiteHost.read_stdin == Host.read_stdin "
            "modulo the on_read logging callback (AST); A2 e1m1 InteractiveIO.dispatch == "
            "common._make_io dispatch modulo the after_output(self.stdout) argument (AST); A3 "
            "executor stdout is write-only (PRTF/PUTCHAR only) and every write is followed by "
            "after_output, so the Host drain is not program-visible (AST); A4 LiteHost transitions "
            "and READ results factor through state() (AST information flow); A5 loop_script is "
            "the default True at every call site (AST); E exhaustive: for every event sequence of "
            "length <= 6 over {{read n<=3, output any 1..2-byte string over {{a,z,newline}}, SEAM = "
            "LiteHost(L.state(buf)) on a fresh buffer}} with the frame constants AST-rewritten to "
            "(T,P)={cfg}, alpha(Host)==LiteHost.state and every READ result equal after every event "
            "(sequences where the serial Host raises in bytes.fromhex excluded and counted)")
jobs = []
for T, P in [(1, 1), (2, 1), (3, 2), (4, 2)]:
    jobs.append(dict(id=f"ca-verify-e1m1-hostequiv-T{T}P{P}", method="EXH",
                     claim=HE_CLAIM.format(cfg=f"({T},{P})"),
                     domain=f"AST of the real classes; all event sequences <= 6 (17 events), T={T} P={P}",
                     cmd=ENV + f"python3 {D}/host_equiv.py --N 6 --configs {T},{P} "
                         f"--json {D}/results_host_equiv_T{T}P{P}.json",
                     timeout_s=7200, mem_gb=2))
jobs.append(dict(id="ca-verify-e1m1-hostequiv-neg", method="TEST",
                 claim="negative control: a LiteHost mutant whose seam drops `owed` is caught by "
                       "the host_equiv EXH (N=5) in every (T,P) config",
                 domain="N=5, configs (1,1),(2,1),(3,2),(4,2)",
                 cmd=ENV + f"python3 {D}/host_equiv.py --N 5 --negative --json {D}/results_host_equiv_neg.json",
                 timeout_s=3600, mem_gb=2))
jobs.append(dict(id="ca-verify-e1m1-lean-seam", method="LEAN",
                 claim="Lean core: seam_sound (any F, G, abs with G(abs s)=abs(F s), obsL(abs s)="
                       "obsS s; any K, m, p<=K, any draft: C0 + C1 + C23 => every accepted claim "
                       "1<=t<=mK+p equals the serial observation) and seam_needed",
                 domain="all types, all K, m, p, all drafts (unbounded)",
                 cmd=f"bash {D}/check_lean.sh", timeout_s=600, mem_gb=2))
jobs.append(dict(id="ca-verify-e1m1-shortround-cex", method="other",
                 claim="EXPECTED REFUTED: doom_verify.LaneVerifier.verify_round (used by "
                       "e1m1_verify) accepts only serial states for an arbitrary draft incl. a "
                       "draft-chosen round length",
                 domain="7-instruction program, K=8, B=2, two rounds (n=11, n=2)",
                 cmd=ENV + f"python3 {D}/short_round_cex.py", timeout_s=600, mem_gb=3))
jobs.append(dict(id="ca-verify-e1m1-fdext-cex", method="other",
                 claim="EXPECTED REFUTED: the fd seam ext (fd, basename, offset) + WAD_DIR re-open "
                       "is complete state for every OPEN path; plus a BATTERY probe of the paths "
                       "the E1M1 image opens",
                 domain="temp dir x / sub/x; E1M1 reference first ~60 s",
                 cmd=ENV + f"python3 {D}/fd_ext_cex.py --seconds 60", timeout_s=600, mem_gb=3))
jobs.append(dict(id="ca-verify-e1m1-fromhex-cex", method="other",
                 claim="EXPECTED REFUTED: LiteHost.after_output agrees with Host.after_output on "
                       "every output stream (fails on frame-shaped non-hex lines: Host raises)",
                 domain="3 concrete lines, real constants",
                 cmd=f"python3 {D}/fromhex_cex.py", timeout_s=300, mem_gb=1))
for j in jobs:
    j.update(target="e1m1-seam", cwd=CWD, threads=1, author="ca-verify (e1m1 fork)")
    j.setdefault("mem_gb", 2)
    tmp = os.path.join(Q, "." + j["id"] + ".tmp")
    json.dump(j, open(tmp, "w"), indent=1)
    os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print("queued", j["id"])
