"""Round 13 merge check: the fp32 kernels' generated source text is unchanged.  *[draft -- AI-written, pending review]*

gen11.py was made type-generic (float64 residual, sink cells, float32 parts of a mixed plan).  For the fp32 build the
generated source of every production and gate module must be the text round 12's gen11.py generates: then every fp32
proof and gate record of rounds 9-12 that was established on that text still covers it (the P / M / T and input-row
modules are loaded by the hash of their source).  This script generates each module's source twice from the SAME
runner -- with the working tree's gen11.py and with gen11.py of the base commit (git show BASE:...) -- and compares the
strings.  No compilation.

    python analysis/doom_netspeed/r13/src_identity.py --base ce8a9c65c --dev cuda:0 --out x.json
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="ce8a9c65c")
    ap.add_argument("--base-file", type=Path, default=None, help="gen11.py of the base commit (a frozen copy has no git)")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    os.environ["NS12_PRELOAD"] = "0"          # (no module is built or loaded here)
    from c4_min.minparam_frames import gen11 as NEW
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.gpu_frames14 import V14Runner
    if a.base_file is not None:
        src = a.base_file.read_text()
    else:
        src = subprocess.run(["git", "show", f"{a.base}:c4_release/c4_min/minparam_frames/gen11.py"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    tmp = Path(os.environ.get("TMPDIR", "/dev/shm")) / f"gen11_base_{os.getpid()}.py"
    tmp.write_text(src)
    try:
        sp = importlib.util.spec_from_file_location("c4_min.minparam_frames.gen11_base", tmp)
        OLD = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = OLD
        sp.loader.exec_module(OLD)
    finally:
        tmp.unlink()
    spec, net = get("fp32", "doom")
    G = V14Runner(net, dev=a.dev, evict=True, check=False)
    assert G._p11 is not None and G._v12on
    rows = {}
    cases = [("v11 P/M/T", dict()), ("v11 P/M/T record", dict(record=True)),
             ("v12 P/M/T", dict(mem12=True)), ("v12 P/M/T record", dict(mem12=True, record=True)),
             ("v14 P/M/T tok,fcarry", dict(mem12=True, opt=("fcarry", "tok"))),
             ("v14 P/M/T tok,fcarry record", dict(mem12=True, opt=("fcarry", "tok"), record=True)),
             ("v14 input rows", dict(mem12=True, in14=True)), ("v14 input rows record", dict(mem12=True, in14=True, record=True)),
             ("control: IMM cell removed", dict(mem12=True, opt=("fcarry", "tok"), record=True, ctl=None))]
    P0 = G._p11
    imm = next(m for m in P0.classes10 if m["name"] == "IMM")
    cases[-1][1]["ctl"] = dict(dropcell=("step:IMM", sorted(P0.MT_step[imm["id"]]["incM"])[0]))
    ok = True
    for name, kw in cases:
        pn, po = NEW.Plan11(G), OLD.Plan11(G)
        sn, so = NEW.generate(pn, **kw), OLD.generate(po, **kw)
        same = sn == so
        ok = ok and same
        rows[name] = dict(same=same, sha256=hashlib.sha256(sn.encode()).hexdigest()[:16], bytes=len(sn),
                          base_sha256=hashlib.sha256(so.encode()).hexdigest()[:16])
        print(name, rows[name], flush=True)
    rec = dict(base=a.base, base_gen11_sha256=hashlib.sha256(src.encode()).hexdigest(), fingerprint=spec.fingerprint()[:16], rows=rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1))
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ")
          + f"fp32 {spec.fingerprint()[:8]}: the generated source of {len(rows)} modules (v11 / v12 / v14 P-M-T with and "
          f"without the record build, the input-row kernel, one control build) is byte-identical between the working "
          f"tree's gen11.py and gen11.py of {a.base}: " + ", ".join(f"{k} {v['sha256']}" for k, v in rows.items() if v["same"])
          + ("" if ok else "; DIFFERENT: " + ", ".join(k for k, v in rows.items() if not v["same"])))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
