#!/usr/bin/env python3
"""Re-run a headline speculation result with the FIXED verifiers and compare it with the
recorded (pre-fix) result.  Prints one PROOF_RESULT line (TEST semantics: PROVEN = the
result still stands under the fixed verifier).

  doom-boot   doom_verify.py --boot to HALT     vs doom/results/boot_to_halt_cpu_w4.json
  e1m1        e1m1_verify.py --frames 12        vs doom/results/e1m1_boot_12frames_w7.json
  e1m1-neg    the four E1M1 negative controls   vs doom/results/e1m1_neg_*.json
  selfemu     pipelined_tier2.py selfemu native vs results/<m>_selfemu_cpu_b256_native.json
  long        pipelined_tier2.py long --both    vs results/fp64_long_cpu_b512_k250.json
              (serial-chunks + python-pipelined modes: the modes the Packer label fix touches)

Outputs go to <results dir>/fixed_verifiers/ (the recorded files are not overwritten).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
DOOM = os.path.join(SA, "doom")
ODOOM = os.path.join(DOOM, "results", "fixed_verifiers")
OSA = os.path.join(SA, "results", "fixed_verifiers")
ENV = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="0")


def run(cmd, env=ENV, cwd=None):
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env, cwd=cwd)
    return p.returncode


def keys(d, ks):
    return {k: d.get(k) for k in ks}


def doom_boot(a):
    os.makedirs(ODOOM, exist_ok=True)
    js = os.path.join(ODOOM, f"boot_to_halt_cpu_w{a.workers}.json")
    run([sys.executable, os.path.join(DOOM, "doom_verify.py"), "--boot", "--steps", "200000000",
         "--B", "256", "--K", "200", "--workers", str(a.workers), "--json", js])
    new = json.load(open(js))
    old = json.load(open(os.path.join(DOOM, "results", "boot_to_halt_cpu_w4.json")))
    ks = ("accepted_steps", "all_accepted", "halt_verified", "stdout_sha256",
          "title_frame_line_sha256_with_newline", "verified_stdout_equals_reference_stdout",
          "io_steps_executed_by_lanes")
    same = all(new.get(k) == old.get(k) for k in ks) and new["halt_verified"]
    msg = (f"Doom boot->HALT under the fixed verifier: {keys(new, ks)}; wall {new['wall_s']:.0f} s "
           f"({new['accepted_steps_per_s']:.0f} acc steps/s, {a.workers} verifier workers); "
           f"recorded: {old['accepted_steps']} steps, {old['wall_s']:.0f} s w4")
    return same, msg


def e1m1(a):
    os.makedirs(ODOOM, exist_ok=True)
    js = os.path.join(ODOOM, f"e1m1_boot_12frames_w{a.workers}.json")
    run([sys.executable, os.path.join(DOOM, "e1m1_verify.py"), "--frames", "12",
         "--B", "256", "--K", "200", "--workers", str(a.workers), "--json", js])
    new = json.load(open(js))
    old = json.load(open(os.path.join(DOOM, "results", "e1m1_boot_12frames_w7.json")))
    ks = ("accepted_steps", "all_accepted", "frames_verified", "frames_equal_committed",
          "verified_stdout_equals_draft", "io_steps_executed_by_lanes")
    sh_new = [f["sha256"] for f in new["frames"]]
    sh_old = [f["sha256"] for f in old["frames"]]
    same = (all(new.get(k) == old.get(k) for k in ks) and new["all_accepted"]
            and new["frames_equal_committed"] == 12 and sh_new == sh_old)
    msg = (f"E1M1 12 frames under the fixed verifier: {keys(new, ks)}, frame hashes == recorded "
           f"{sh_new == sh_old}; wall {new['wall_s']:.0f} s ({a.workers} workers); recorded "
           f"{old['accepted_steps']} steps, {old['wall_s']:.0f} s w7")
    return same, msg


def e1m1_neg(a):
    os.makedirs(ODOOM, exist_ok=True)
    rows, ok = [], True
    for tamper in ("", "inbyte@3000", "drain@4000", "sdiv@0"):
        name = "e1m1_neg_" + (tamper.replace("@", "_") or "honest")
        js = os.path.join(ODOOM, name + ".json")
        cmd = [sys.executable, os.path.join(DOOM, "e1m1_verify.py"), "--steps", "1000000",
               "--B", "256", "--K", "200", "--workers", "2", "--json", js]
        if tamper:
            cmd += ["--tamper", tamper]
        run(cmd)
        new, old = json.load(open(js)), json.load(open(os.path.join(DOOM, "results", name + ".json")))
        chk = lambda d: (d["accepted_steps"], (d["first_failure"] or {}).get("check"))  # noqa: E731
        good = chk(new) == chk(old)
        ok &= good
        rows.append((tamper or "honest", chk(new), chk(old), good))
    return ok, f"E1M1 negative controls (new vs recorded accepted/check): {rows}"


def selfemu(a):
    os.makedirs(OSA, exist_ok=True)
    tag = "cpu_b256_native_fixedverif"
    run([sys.executable, os.path.join(SA, "pipelined_tier2.py"), "selfemu", "--machine", a.machine,
         "--device", "cpu", "--B", "256", "--K", "250", "--native", "--packers", "2",
         "--threads", "2", "--M0", "8192", "--tag", tag],
        env=dict(ENV, OMP_NUM_THREADS="2"))
    src = os.path.join(SA, "results", f"{a.machine}_selfemu_{tag}.json")
    dst = os.path.join(OSA, f"{a.machine}_selfemu_{tag}.json")
    os.replace(src, dst)
    new = {r["program"]: r for r in json.load(open(dst))}
    old = {r["program"]: r for r in json.load(open(os.path.join(
        SA, "results", f"{a.machine}_selfemu_cpu_b256_native.json")))}
    rows = {p: (new[p]["accepted"], new[p]["exit_ok"], round(new[p]["wall_s"], 1)) for p in new}
    ok = set(new) == set(old) and all(new[p]["exit_ok"] and new[p]["accepted"] == old[p]["accepted"]
                                      for p in new)
    return ok, f"{a.machine} self-emulation (native, CPU B=256 K=250) fixed verifier: {rows}"


def long_(a):
    os.makedirs(OSA, exist_ok=True)
    tag = "cpu_b512_k250_fixedverif"
    run([sys.executable, os.path.join(SA, "pipelined_tier2.py"), "long", "--machine", "fp64",
         "--device", "cpu", "--B", "512", "--K", "250", "--both", "--max-total", "2000000",
         "--only", "loop300k", "mulmod",
         "--threads", "2", "--tag", tag], env=dict(ENV, OMP_NUM_THREADS="2"))
    src = os.path.join(SA, "results", f"fp64_long_{tag}.json")
    dst = os.path.join(OSA, f"fp64_long_{tag}.json")
    os.replace(src, dst)
    new = [r for r in json.load(open(dst)) if r.get("kind") == "sound_tier2_chunked"]
    old = [r for r in json.load(open(os.path.join(SA, "results", "fp64_long_cpu_b512_k250.json")))
           if r.get("kind") == "sound_tier2_chunked"]
    kn = [(r["program"], r["pipelined"], r["accepted"], r["stopped"]) for r in new]
    ko = [(r["program"], r["pipelined"], r["accepted"], r["stopped"]) for r in old]
    rates = [(r["program"], r["pipelined"], round(r["accepted_per_s_e2e"])) for r in new]
    return kn == ko, f"fp64 long CPU serial+python modes, fixed Packer: {kn} (rates {rates}); recorded {ko}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["doom-boot", "e1m1", "e1m1-neg", "selfemu", "long"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--machine", default="fp64")
    a = ap.parse_args()
    ok, msg = {"doom-boot": doom_boot, "e1m1": e1m1, "e1m1-neg": e1m1_neg, "selfemu": selfemu,
               "long": long_}[a.what](a)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
