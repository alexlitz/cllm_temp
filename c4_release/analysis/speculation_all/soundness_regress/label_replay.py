#!/usr/bin/env python3
"""[fix/spec-verifier-soundness] REGRESSION form of analysis/proof_ca_verify/pipeline/
label_replay_cex.py (branch proof/complete-all-verify): same attack, same code; the
verdict is now PROVEN iff the FIXED pipelined_tier2.py of this tree (Packer counts
chunks itself) rejects the replay in all three modes, accepts the honest draft in
full (== serial, halted_verified), and the shipped e825890a code still accepts the
replay (control: the test discriminates).  TEST verdict, one fixed attack.

Counterexample: the pipelined sound tier-2 verifier trusts the DRAFT's chunk label.

Code under test: analysis/speculation_all/pipelined_tier2.py as shipped at revision
e825890a (loaded verbatim from git, not retyped).  ``Packer.pack`` reads the chunk
index ``c = raw["c"]`` from the draft's message and uses it to choose between

    c == 0  ->  C0  (the chunk's first checkpoint must equal the BOOT state)
    c >  0  ->  C0' (the chunk's first checkpoint must equal the previous tail).

A draft that re-sends chunk 0 (label c=0) in position 1 therefore passes C0 instead
of C0', and the verifier counts SB*K "new" accepted steps that are a replay of steps
1..SB*K.  The accepted stream (what Verifier.accepted counts / the draft rows it
accepts) is no longer the serial stream, and in the serial-chunks mode the run even
ends "halted_verified" with accepted = N + SB*K > N = the serial run's length.

Modes:
  serial   = run_stream's pipeline=False branch (Packer + Verifier in one process)
  python   = run_stream(pipeline=True): draft process -> packer process -> verifier
  native   = run_stream(pipeline="native"): the main process decides C0' from its OWN
             counter -> the same relabel is rejected (control)
Also re-run with the FIXED pipelined_tier2.py of this branch (Packer counts chunks
itself): serial and python modes must stop at the replayed chunk.

Expected verdict: REFUTED (a true defect of the shipped harness).
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # c4_release/
SPECALL = os.path.join(ROOT, "analysis", "speculation_all")
sys.path.insert(0, os.path.join(ROOT, "analysis", "specdecode"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "proof_fastpath"))
sys.path.insert(0, SPECALL)
REV = "e825890a"
REL = "c4_release/analysis/speculation_all/pipelined_tier2.py"
M = 0xFFFFFFFF


def load_rev(rev):
    src = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:{REL}"], check=True,
                         capture_output=True, text=True).stdout
    d = tempfile.mkdtemp(prefix="pt2_")
    p = os.path.join(d, "pipelined_tier2_shipped.py")
    open(p, "w").write(src)
    spec = importlib.util.spec_from_file_location("pipelined_tier2_shipped", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pipelined_tier2_shipped"] = mod
    spec.loader.exec_module(mod)
    mod.HERE = SPECALL                      # its native_draft import path
    return mod


def main():
    import torch
    torch.set_num_threads(2)
    sys.argv = [sys.argv[0], "--machine", "fp64"]
    import spec_adversarial as SA
    api, T = SA.api, SA.T
    shipped = load_rev(REV)
    import pipelined_tier2 as fixed
    SRC = ("int g; int main() { int i; int s; g = 7; s = 0; i = 0; while (i < 40) "
           "{ s = s + g; i = i + 1; } return s; }")
    instrs, mem = api.compile_c(SRC)
    mem = dict(mem or {})
    code = [(int(i.op), int(i.imm)) for i in instrs]
    K, B = 16, 4
    SB = B - 1
    SBK = SB * K
    honest = list(shipped.draft_chunks(code, mem, K, SB, 0, api.STACK_TOP))
    N = sum(len(r["states"]) if r["last"] else SBK for r in honest)
    serial, serial_halted = SA.stock_trace(instrs, mem, N)
    replay = [copy.deepcopy(honest[0])] + [copy.deepcopy(r) for r in honest]
    for j, r in enumerate(replay):
        r["c"] = 0 if j <= 1 else j - 1      # the lie: position 1 carries label 0 again
    claimed = []
    for r in replay:
        st = [tuple(int(v) for v in s) for s in r["states"]]
        claimed.extend(st if r["last"] else st[:SBK])

    def first_diff(acc):
        return next((i for i in range(min(acc, len(claimed), len(serial)))
                     if claimed[i] != serial[i]), None)

    out = dict(program=SRC, K=K, B=B, SBK=SBK, serial_steps=N, serial_halted=serial_halted,
               honest_chunks=len(honest), replay_chunks=len(replay))

    def serial_mode(mod):
        P = mod.Packer(code, K, SB, (0, api.STACK_TOP, dict(mem)))
        V = mod.Verifier("fp64", instrs, B, K, 64, "cpu", "eager")
        for raw in replay:
            V.verify(P.pack(copy.deepcopy(raw)))
            if V.stopped is not None and V.stopped["why"] != "halted_verified":
                break
        return dict(accepted=V.accepted, stopped=V.stopped,
                    final_state=getattr(V, "final_state", None))

    def piped(mod, mode):
        tam = (lambda c, raw: copy.deepcopy(replay[c]) if c < len(replay) else raw)
        if mode == "native":
            import numpy as np
            def tam(c, a):                          # noqa: E306  relabel chunk 1 as 0
                if c == 1:
                    a["c"] = 0
                return a
        r = mod.run_stream("fp64", instrs, code, mem, api.STACK_TOP, B, K, "cpu", "eager",
                           mode, tamper=tam, verbose=False, packers=2)
        return dict(accepted=r["accepted"], stopped=r["stopped"])

    res = {}
    P0 = fixed.Packer(code, K, SB, (0, api.STACK_TOP, dict(mem)))
    V0 = fixed.Verifier("fp64", instrs, B, K, 64, "cpu", "eager")
    for raw in honest:
        V0.verify(P0.pack(copy.deepcopy(raw)))
    honest_ok = (V0.accepted == N and V0.stopped is not None
                 and V0.stopped["why"] == "halted_verified")
    rh = fixed.run_stream("fp64", instrs, code, mem, api.STACK_TOP, B, K, "cpu", "eager",
                          "native", verbose=False, packers=2)
    rp = fixed.run_stream("fp64", instrs, code, mem, api.STACK_TOP, B, K, "cpu", "eager",
                          True, verbose=False)
    honest_ok &= all(r_["accepted"] == N and r_["stopped"]["why"] == "halted_verified"
                     for r_ in (rh, rp))
    res["fixed_honest"] = dict(serial=V0.accepted, native=rh["accepted"], python=rp["accepted"],
                               N=N, ok=honest_ok)
    print("fixed honest", res["fixed_honest"], flush=True)
    for name, mod in (("shipped", shipped), ("fixed", fixed)):
        s = serial_mode(mod)
        p = piped(mod, True)
        n = piped(mod, "native")
        for k, v in (("serial", s), ("python", p), ("native", n)):
            acc = v["accepted"]
            if k == "native":     # native tamper only relabels; the stream is honest
                bad = acc > N
            else:
                bad = acc > N or first_diff(acc) is not None
            v.update(accepted_stream_first_diff=None if k == "native" else first_diff(acc),
                     ACCEPTS_NON_SERIAL_STREAM=bool(bad))
            res[f"{name}_{k}"] = v
            print(name, k, json.dumps(v), flush=True)
    out["runs"] = res
    json.dump(out, open(os.path.join(HERE, "results_label_replay.json"), "w"), indent=1,
              default=str)
    shipped_bad = [k for k in ("serial", "python") if res[f"shipped_{k}"]["ACCEPTS_NON_SERIAL_STREAM"]]
    fixed_ok = not any(res[f"fixed_{k}"]["ACCEPTS_NON_SERIAL_STREAM"] for k in ("serial", "python", "native"))
    native_ok = not res["shipped_native"]["ACCEPTS_NON_SERIAL_STREAM"]
    if fixed_ok and honest_ok and shipped_bad:
        f_ = {k: (res[f"fixed_{k}"]["accepted"], (res[f"fixed_{k}"]["stopped"] or {}).get("why"))
              for k in ("serial", "python", "native")}
        print(f"PROOF_RESULT: PROVEN chunk-label replay rejected by the fixed Packer in all "
              f"modes (accepted, stop) {f_}; honest draft accepted {N}/{N} halted_verified in "
              f"serial/python/native; control: pipelined_tier2.py@{REV} accepts it in "
              f"{shipped_bad}")
        return 0
    print(f"PROOF_RESULT: REFUTED fixed_ok={fixed_ok} honest_ok={honest_ok} "
          f"shipped_bad={shipped_bad} native_ok={native_ok}")
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
