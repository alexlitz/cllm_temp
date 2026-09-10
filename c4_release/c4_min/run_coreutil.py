#!/usr/bin/env python3
r"""run_coreutil.py — compile a c4-subset coreutil, run it on the GENUINE vanilla
Qwen2ForCausalLM transformer, and compare its decoded stdout BYTE-EXACT to
``gcc -m32 -std=c90``.

Usage:
  python -m c4_min.run_coreutil --util rev --argv "rev" --stdin "abc\ndef\n"
  python -m c4_min.run_coreutil --util rev --ref-only          # no GPU, pipeline check
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time, json

HERE = os.path.dirname(__file__)
UTIL_DIR = os.path.join(HERE, "..", "examples", "coreutils")


def gcc_run(cpath: str, argv, stdin: bytes) -> bytes:
    exe = cpath[:-2] + ".gccbin"
    r = subprocess.run(["gcc", "-m32", "-std=c90", "-w", cpath, "-o", exe],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("gcc compile failed:\n" + r.stderr.decode())
    env = dict(os.environ); env["LD_PRELOAD"] = ""
    p = subprocess.run([exe] + list(argv[1:]), input=stdin,
                       capture_output=True, env=env)
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", required=True)
    ap.add_argument("--argv", default=None, help="space-joined argv (argv[0]=util name)")
    ap.add_argument("--stdin", default="", help="stdin text (\\n escapes honoured)")
    ap.add_argument("--stdin-file", default=None)
    ap.add_argument("--ref-only", action="store_true", help="skip GPU; c4-VM reference only")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="bitwise")
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    cpath = os.path.join(UTIL_DIR, a.util + ".c")
    src = open(cpath).read()
    argv = (a.argv.split(" ") if a.argv else [a.util])
    argv_b = [s.encode() for s in argv]
    if a.stdin_file:
        stdin = open(a.stdin_file, "rb").read()
    else:
        stdin = a.stdin.encode().decode("unicode_escape").encode("latin-1")

    from c4_min import coreutil_driver as D
    # gcc reference output
    gcc_out = gcc_run(cpath, argv, stdin)

    alu = None
    subset = None
    model_desc = "reference-only (no transformer)"
    if not a.ref_only:
        from c4_min import qwen_vanilla_vm as VV
        subset_map = {"base": VV.SUBSET_BASE, "cmp": VV.SUBSET_MEM_CMP,
                      "bitwise": VV.SUBSET_BITWISE}
        subset = subset_map[a.subset]
        t0 = time.time()
        alu = D.TransformerALU(device=a.device, subset=subset, code_size=64)
        build_s = time.time() - t0
        from transformers.models.qwen2 import Qwen2ForCausalLM
        model_desc = (f"Qwen2ForCausalLM isinstance={isinstance(alu.vm.model, Qwen2ForCausalLM)} "
                      f"n_layers={alu.vm.n_layers} hidden={alu.vm.hidden_size} (build {build_s:.1f}s)")

    m = D.compile_c4(src, argv=argv_b, stdin=stdin)
    t0 = time.time()
    r = D.run_on_transformer(m, alu, max_steps=a.max_steps, verbose=a.verbose,
                             reference_only=a.ref_only)
    wall = time.time() - t0

    tx_out = r.stdout
    match = (tx_out == gcc_out)
    per_op = (r.fwd_time / r.n_tx_ops * 1e3) if r.n_tx_ops else 0.0
    print(f"\n=== {a.util} ===")
    print(f"model:        {model_desc}")
    print(f"stdin:        {stdin[:60]!r}{'...' if len(stdin)>60 else ''} ({len(stdin)} bytes)")
    print(f"gcc  stdout:  {gcc_out[:80]!r}{'...' if len(gcc_out)>80 else ''} ({len(gcc_out)} bytes)")
    print(f"vm   stdout:  {tx_out[:80]!r}{'...' if len(tx_out)>80 else ''} ({len(tx_out)} bytes)")
    print(f"BYTE-EXACT vs gcc: {match}")
    print(f"c4-ops total: {r.n_ops}   transformer-computed ops: {r.n_tx_ops}   "
          f"genuine Qwen forwards: {r.n_forwards}")
    if not a.ref_only:
        print(f"per-tx-op forward latency: {per_op:.1f} ms   "
              f"total genuine-forward wall: {r.fwd_time:.1f} s   total run wall: {wall:.1f} s")
        print(f"transformer AX/PC byte-exact vs reference on all tx ops: {r.byte_exact}")
        if not r.byte_exact:
            for mm in r.mismatches[:8]:
                print("   MISMATCH", mm)
    if a.json:
        json.dump({"util": a.util, "byte_exact_vs_gcc": match, "n_ops": r.n_ops,
                   "n_tx_ops": r.n_tx_ops, "n_forwards": r.n_forwards,
                   "fwd_time_s": r.fwd_time, "wall_s": wall, "per_tx_op_ms": per_op,
                   "tx_ax_pc_exact": r.byte_exact, "is_qwen": r.is_qwen,
                   "gcc_len": len(gcc_out), "vm_len": len(tx_out),
                   "ref_only": a.ref_only, "subset": a.subset}, open(a.json, "w"), indent=1)
    return 0 if match and (a.ref_only or r.byte_exact) else 1


if __name__ == "__main__":
    sys.exit(main())
