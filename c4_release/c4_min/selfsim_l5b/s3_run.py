"""s3_run.py -- S3 on the reference VM: the L5b c4 program (frame ABI) for a target runs on the
streaming C reference VM (refvm.c); its OUT memory (the emulated network's emitted tokens) must
equal the real network's stream for the target.  refvm is first checked against the Python
reference (validate_autonomous_corpus88.reference + frame_tokens) on a prefix.
*[draft -- AI-written, pending review]*

    python s3_run.py --kind fp64 --target imm2 --out results/s3_fp64_imm2.json
"""
import argparse, hashlib, json, struct, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s3_compile as S
from c4_min.minparam_frames import codec as C, run as R
from c4_min.selfsim_l5b import gen

REFVM = "/tmp/refvm"


def write_code(code, path):
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(code)))
        for ins in code:
            f.write(struct.pack("<iI", int(ins.op), int(ins.imm) & 0xFFFFFFFF))


def refvm_check(code, path, steps):
    """refvm token stream == Python reference stream on the first `steps` steps."""
    ref, exp = R.reference_tokens(code, max_steps=steps)
    h = 1469598103934665603
    for t in exp[:35 * ref["steps"]]:
        h ^= t - C.VBASE
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    out = subprocess.run([REFVM, path, str(steps), "hash", str(steps)], capture_output=True, text=True).stdout
    got = [l for l in out.splitlines() if l.startswith("H ")][0].split()
    return dict(steps=ref["steps"], equal=int(got[2], 16) == h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--target", default="imm2")
    ap.add_argument("--check-steps", type=int, default=300000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    b = S.build(a.kind, a.target)
    path = f"/tmp/l5b_{a.kind}_{a.target}.bin"
    write_code(b["code"], path)
    chk = refvm_check(b["code"], path, a.check_steps)
    t0 = time.time()
    out = subprocess.run([REFVM, path, "100000000000", "mem", str(gen.OUT), str(len(b["expected"]))],
                         capture_output=True, text=True).stdout.splitlines()
    wall = time.time() - t0
    st = out[0].split()
    steps, status, exitv = int(st[1]), st[3], int(st[5])
    emitted = [int(x) for x in out[1].split()[1:]][:exitv]
    rec = dict(kind=a.kind, target=a.target, target_program=S.TARGETS[a.target],
               target_steps=b["ref"]["steps"], inner_prompt_tokens=len(b["prompt"]),
               inner_emitted_expected=len(b["expected"]), outer_instructions=len(b["code"]),
               outer_prompt_tokens=len(C.build_prompt(b["code"])),
               refvm_vs_python_reference=chk, outer_steps=steps, outer_status=status,
               outer_exit=exitv, outer_tokens=35 * steps + 1,
               inner_forwards=len(b["prompt"]) + len(b["expected"]) - 1,
               emulated_equal=(emitted == b["expected"]), refvm_wall_s=round(wall, 2))
    rec["outer_steps_per_inner_token"] = round(steps / rec["inner_forwards"], 1)
    rec["source_sha256"] = hashlib.sha256(b["src"].encode()).hexdigest()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
