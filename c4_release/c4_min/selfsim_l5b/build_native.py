"""Build the native (gcc) binaries of the generated L5b source: soft and hw backends."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from c4_min.selfsim_l5b import gen

def build(kind, backend, cape=4096, outdir="/tmp/l5b_build"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    src = gen.source(kind, mode="native", backend=backend, cape=cape)
    p = Path(outdir) / f"gen_{kind}_{backend}.c"
    p.write_text(src)
    exe = Path(outdir) / f"l5b_{kind}_{backend}"
    cmd = ["gcc", "-O2", "-fwrapv", "-ffp-contract=off", "-fno-strict-aliasing", "-static-libgcc",
           "-Wno-int-to-pointer-cast", "-Wno-pointer-to-int-cast", f"-I{HERE}", f"-DGEN=\"{p}\"", "-o", str(exe),
           str(HERE / "harness_native.c"), "-lm"]
    subprocess.run(cmd, check=True)
    return exe

if __name__ == "__main__":
    kind = sys.argv[1]; cape = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    for b in ("soft", "hw"):
        print(build(kind, b, cape))
