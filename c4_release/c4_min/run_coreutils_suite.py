#!/usr/bin/env python3
r"""run_coreutils_suite.py — run ALL 10 coreutils on the GENUINE vanilla
Qwen2ForCausalLM transformer and report byte-exact vs gcc + timing for each.

Builds ONE genuine model (bitwise subset covers base+cmp+bitwise) and reuses it
across utils (<=1 model load). Each util runs on a tiny representative input so
each autoregressive verify is tractable.
"""
from __future__ import annotations
import os, time, json, subprocess, sys

from c4_min import coreutil_driver as D

HERE = os.path.dirname(__file__)
UTIL_DIR = os.path.join(HERE, "..", "examples", "coreutils")

# tiny representative inputs (tens of bytes) per util.
CASES = [
    ("rev",    ["rev"],                  b"abc\ndef\n"),
    ("head",   ["head", "-n", "2"],      b"l1\nl2\nl3\nl4\n"),
    ("tail",   ["tail", "-n", "2"],      b"l1\nl2\nl3\nl4\n"),
    ("tr",     ["tr", "abc", "xyz"],     b"cab\n"),
    ("cut",    ["cut", "-f", "2", "-d", ":"], b"a:b:c\n"),
    ("seq",    ["seq", "1", "5"],        b""),
    ("tee",    ["tee"],                  b"hi!\n"),
    ("od",     ["od"],                   b"Hi"),
    ("base64", ["base64"],               b"Cat"),
    ("sort",   ["sort"],                 b"pear\nfig\nkiwi\n"),
]


def gcc_run(util, argv, stdin):
    cpath = os.path.join(UTIL_DIR, util + ".c")
    exe = os.path.join("/media/data/tmp_coreutils", util + ".gccbin")
    r = subprocess.run(["gcc", "-m32", "-std=c90", "-w", cpath, "-o", exe],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(util + " gcc fail: " + r.stderr.decode())
    env = dict(os.environ); env["LD_PRELOAD"] = ""
    p = subprocess.run([exe] + argv[1:], input=stdin, capture_output=True, env=env)
    return p.stdout


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    from c4_min import qwen_vanilla_vm as VV
    from transformers.models.qwen2 import Qwen2ForCausalLM
    t0 = time.time()
    alu = D.TransformerALU(device=dev, subset=VV.SUBSET_BITWISE, code_size=64)
    build_s = time.time() - t0
    is_qwen = isinstance(alu.vm.model, Qwen2ForCausalLM)
    print(f"[model] Qwen2ForCausalLM isinstance={is_qwen} n_layers={alu.vm.n_layers} "
          f"hidden={alu.vm.hidden_size} subset=bitwise build={build_s:.1f}s device={dev}")

    results = {}
    for util, argv, stdin in CASES:
        src = open(os.path.join(UTIL_DIR, util + ".c")).read()
        gcc_out = gcc_run(util, argv, stdin)
        m = D.compile_c4(src, argv=[a.encode() for a in argv], stdin=stdin)
        f0 = alu.fwd_time; nf0 = alu.n_forwards
        t0 = time.time()
        r = D.run_on_transformer(m, alu, reference_only=False, batched=True, batch_size=256)
        wall = time.time() - t0
        match = (r.stdout == gcc_out)
        fwd = alu.fwd_time - f0
        nfwd = alu.n_forwards - nf0
        per_op = (fwd / r.n_tx_ops * 1e3) if r.n_tx_ops else 0.0
        results[util] = {
            "byte_exact_vs_gcc": match, "tx_ax_pc_exact": r.byte_exact,
            "n_ops": r.n_ops, "n_tx_ops": r.n_tx_ops, "n_forwards": nfwd,
            "fwd_time_s": round(fwd, 2), "wall_s": round(wall, 2),
            "per_tx_op_ms": round(per_op, 1), "is_qwen": is_qwen,
            "gcc_len": len(gcc_out), "vm_len": len(r.stdout),
        }
        tag = "PASS" if (match and r.byte_exact) else "FAIL"
        print(f"  [{tag}] {util:7s} exact_vs_gcc={match} tx_exact={r.byte_exact} "
              f"ops={r.n_ops} tx_ops={r.n_tx_ops} fwds={nfwd} "
              f"fwd={fwd:.1f}s per_tx_op={per_op:.1f}ms wall={wall:.1f}s")
        if not (match and r.byte_exact):
            print(f"       gcc={gcc_out[:60]!r}\n       vm ={r.stdout[:60]!r}")
            for mm in r.mismatches[:4]:
                print("       MISMATCH", mm)

    n_pass = sum(1 for v in results.values() if v["byte_exact_vs_gcc"] and v["tx_ax_pc_exact"])
    print(f"\n[SUMMARY] {n_pass}/10 utils byte-exact on the GENUINE Qwen2ForCausalLM "
          f"(isinstance={is_qwen})")
    json.dump({"model": {"is_qwen": is_qwen, "n_layers": alu.vm.n_layers,
                         "hidden": alu.vm.hidden_size, "subset": "bitwise",
                         "build_s": build_s, "device": dev},
               "results": results, "n_pass": n_pass},
              open("/media/data/tmp_coreutils/suite.json", "w"), indent=1)


if __name__ == "__main__":
    main()
