"""Queue jobs of wave14 item 2 (the 0.5B C4-C driver's I/O input section and code paging; the C4-C bundler on
the reference c4 VM).  *[draft — AI-written, pending review]*
    python analysis/w14_05b_driver/submit.py GROUP [--dry]
GROUP: io_small | io_print | io_stdin | paging | regress | bundler_identity | bundler_refvm | refvm_probe"""
import json
import os
import sys
from pathlib import Path

Q = Path.home() / "c4_runs/proof_queue/pending"
WT = os.environ.get("W14_WT", "/home/alexlitz/c4_wt/w14-05b-driver-q/c4_release")
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
R = "/home/alexlitz/c4_runs/w14_cert/driver"
M = "/home/alexlitz/c4_runs/w8_05b_obq/c4form/v5imulcmp/model.onnx"
N = "/home/alexlitz/c4_runs/v5_mul/v5i_mulcmp.sparse.npz"
ENV = "PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LLMVM_SIGNED_DIVMOD=1"
TGT = "llmvm-qwen2.5-0.5b v5i+mul+cmp 7621d7b1, C4-C ONNX runtime (wave14-05b-certifier)"
jobs = []


def job(id_, claim, domain, cmd, timeout, mem=4, method="TEST"):
    jobs.append(dict(id=id_, target=TGT, claim=claim, method=method, domain=domain, cwd=WT,
                     cmd=f"{ENV} C4ONNX_BUILD=/tmp/w14drv_{id_} {cmd}", threads=1, timeout_s=timeout, mem_gb=mem,
                     author="wave14-05b-certifier (item 2)"))


def io(id_, sets, names, timeout, extra=""):
    nm = f" --names {' '.join(names)}" if names else ""
    job(id_, f"TEST: the C4-C runtime's 0.5B driver (native gcc -m32; it builds the v5 I/O prompt, places mid-run input and evicts itself) "
        f"on I/O set(s) {' '.join(sets)}{nm}: prompt == build_prompt_io, every emitted token == the I/O reference VM (signed DIV/MOD), "
        f"stdout == reference == gcc, READ requests == reference, weights 7621d7b1 (rank-2 graph)",
        f"io05b {' '.join(sets)}{nm}",
        f"{PY} -m c4_min.onnx_c4.gate05b_io --model {M} --npz {N} --set {' '.join(sets)}{nm} --gcc {extra} --out {R}/gates/{id_}.json", timeout)


grp = sys.argv[1]
if grp == "io_small":
    io("w14-c4onnx05b-io-asm-argv", ["asm", "argv"], [], 3600, "--visible")
if grp == "io_print":
    for nm, to in (("hello", 3600), ("print_strings", 5400), ("print_chars", 5400), ("print_loop_sum", 5400),
                   ("print_ints", 9000), ("print_widths", 14400)):
        io(f"w14-c4onnx05b-io-print-{nm}", ["print"], [nm], to)
if grp == "io_stdin":
    for nm, to in (("echo", 3600), ("read_buffer", 5400), ("upper", 5400), ("count_lines", 5400), ("sum_numbers", 5400),
                   ("interactive", 5400)):
        io(f"w14-c4onnx05b-io-stdin-{nm}", ["stdin"], [nm], to)
if grp == "paging":
    specs = "pagealias:2 pagealias:6 pagealias:3:128 pagealias:4:20000"
    job("w14-c4onnx05b-paging", "TEST: the C4-C runtime's 0.5B driver with code paging (page 32; the prompt holds the first page, pages are fed "
        "at their natural slots on demand) on the 65,605-instruction paging regression programs " + specs + ": prompt == "
        "FX5.build_prompt(code[:32]), every emitted token == the reference VM, at least one page load each, weights 7621d7b1",
        specs, f"{PY} -m c4_min.onnx_c4.gate05b_io --model {M} --npz {N} --page 32 --specs {specs} --out {R}/gates/w14-c4onnx05b-paging.json", 3600)
if grp == "regress":
    # (the first submission passed --specs together with --every: gate05b then runs the specs only, 2/2;
    #  the corpus sample is its own job)
    job("w14-c4onnx05b-regress-specs", "TEST: regression of the non-I/O path after the wave-14 driver change: gate05b base:func, base:si_li, "
        "every emitted token == reference, weights 7621d7b1", "2 base specs",
        f"{PY} -m c4_min.onnx_c4.gate05b --model {M} --npz {N} --specs base:func,base:si_li --out {R}/gates/regress_05b_specs.json", 900, 5)
    job("w14-c4onnx05b-regress-every100-r2", "TEST: regression of the non-I/O path after the wave-14 driver change: gate05b every 100th corpus "
        "program (11), every emitted token == reference, weights 7621d7b1", "corpus1096 every 100",
        f"{PY} -m c4_min.onnx_c4.gate05b --model {M} --npz {N} --every 100 --out {R}/gates/regress_05b_every100_r2.json", 900, 5)
    for kind in ("fp32", "fp64"):
        job(f"w14-c4onnx-regress-{kind}-every100", f"TEST: regression of the frame-network path of c4onnx.c after the wave-14 change: {kind} Doom "
            "variant, every 100th corpus program, row selection, every emitted token == reference", f"{kind} doom, corpus every 100",
            f"{PY} -m c4_min.onnx_c4.gate --kind {kind} --every 100 --select --max-tokens 100000 --model /tmp/w14drv_reg_{kind}.onnx "
            f"--out {R}/gates/regress_{kind}_every100.json", 3600, 5)
if grp == "bundler_identity":
    for k in range(4):
        job(f"w14-c4bundler05b-identity-{k}of4", "TEST: the wave-14 c4bundler.c (buffered output, no payload copy; native gcc -m32) writes the same "
            f"bytes as bundler.py for every test_suite_1000 program of shard {k}/4, 0.5B graph 7621d7b1", f"test_suite_1000 shard {k}/4",
            f"{PY} analysis/w14_05b_driver/bundler_identity.py --q05b-model {M} --npz {N} --shard {k}/4 --out {R}/gates/bundler_identity_05b_{k}of4.json", 7200)
    for kind in ("fp32", "fp64", "mixed-plan"):
        job(f"w14-c4bundler-identity-{kind}", f"TEST: the wave-14 c4bundler.c writes the same bytes as bundler.py for every test_suite_1000 "
            f"program, {kind} Doom-variant frame graph", "test_suite_1000, all programs",
            f"{PY} analysis/w14_05b_driver/bundler_identity.py --kind {kind} --variant doom --out {R}/gates/bundler_identity_{kind}.json", 3600, 5)
if grp == "bundler_refvm":
    job("w14-c4bundler05b-refvm-100000", "TEST: c4bundler.c as compiler32 bytecode on the package reference c4 VM (loader above_data; VM and file "
        "runner unchanged) bundles the whole 0.5B graph 7621d7b1 + program 100000: output == bundler.py byte for byte (== the native build)",
        "program 100000, whole container",
        f"{PY} analysis/w14_05b_driver/bundler_refvm.py --model {M} --npz {N} --idx 0 --out {R}/gates/bundler05b_refvm_100000.json", 5400, 6)
if grp == "refvm_probe":
    job("w14-c4onnx05b-refvm-probe512", "TEST: c4onnx.c (wave 14) as compiler32 bytecode on the reference c4 VM, 0.5B graph 7621d7b1, debug flag 512 "
        "(prompt + one graph run + a hash of every node output + next token): stdout == the native gcc build, for corpus program 100000 and "
        "for the I/O case asm:request (input section in the prompt)", "2 payloads, one graph run each",
        f"{PY} analysis/w14_05b_driver/refvm_probe512.py --model {M} --npz {N} --out {R}/gates/refvm_probe512.json", 5400, 4)
dry = "--dry" in sys.argv
for j in jobs:
    if dry:
        print(json.dumps(j)[:400]); continue
    tmp = Q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j, indent=1)); tmp.rename(Q / f"{j['id']}.json")
    print("submitted", j["id"])
