#!/usr/bin/env python3
"""Compiler-correctness gate for src/c4opt.py: the 1,096-program corpus, compiled by the
package compiler (hf_release/c4-vm-minflop compiler32, the corpus' compiler), run on the
reference VM (c4vm_minflop.abi.ref_trace_compiler_abi) with and without the optimizer.  Every
program must give identical stdout, exit code and halt status.  Also records the sha256 of the
DEFAULT listings (optimizer off) so it can be compared with the canonical branch.
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

    python analysis/doom_steps_opt/corpus_gate.py --level 2 --out results/corpus_gate_l2.json
    python analysis/doom_steps_opt/corpus_gate.py --level 2 --negctl bad_ident --out ...
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "hf_release" / "c4-vm-minflop"))
sys.path.insert(0, str(REPO / "tests"))

MAX_STEPS = 3_000_000
ARGS = {}


def run_words(words, data, isa, abi):
    ops = [int(w) & 0xFF for w in words]
    imms = [int(w) >> 8 for w in words]
    code = abi.tag_syscalls(ops, imms, len(ops))
    mem_init = {abi.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    argv_mem, argv_arr_ptr, argc = abi._argv_data([b"a.out"], None)
    mem_init.update(argv_mem)
    pro = [isa.Instr(int(isa.IMM), argc & abi._MASK32), isa.Instr(int(isa.PSH), 0),
           isa.Instr(int(isa.IMM), argv_arr_ptr & abi._MASK32), isa.Instr(int(isa.PSH), 0)]
    reloc = [isa.Instr(i.op, (int(i.imm) + len(pro)) & abi._MASK32) if i.op in abi._BRANCH_OPS else i
             for i in code]
    try:
        regs, _m, runner = abi.ref_trace_compiler_abi(pro + reloc, MAX_STEPS, b"", mem_init,
                                                     sp_init=abi.STACK_TOP)
        return dict(stdout=hashlib.sha256(bytes(runner.stdout)).hexdigest()[:16],
                    exit=regs["ax"] & 0xFFFFFFFF, steps=regs.get("steps", -1), err=None)
    except Exception as e:  # noqa
        return dict(stdout=None, exit=None, steps=None, err=f"{type(e).__name__}: {e}"[:200])


def one(args):
    idx, src, expected = args
    from c4vm_minflop import compiler32 as C, abi, isa
    import importlib.util
    spec = importlib.util.spec_from_file_location("c4opt", REPO / "src" / "c4opt.py")
    O = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(O)
    try:
        words, data = C.compile_c(src, link_stdlib=True)
    except Exception as e:  # noqa
        return dict(i=idx, compile_err=str(e)[:200])
    lst = hashlib.sha256(repr([int(w) for w in words]).encode() + bytes(int(b) & 255 for b in data)).hexdigest()
    base = run_words(words, data, isa, abi)
    ow, _m, st = O.optimize_words(words, level=ARGS["level"], disable=ARGS["disable"], return_map=True,
                                  adj_unit=getattr(C, "WORD", 4),
                                  **({"negctl": ARGS["negctl"]} if ARGS["negctl"] else {}))
    opt = run_words(ow, data, isa, abi)
    same = (base["stdout"], base["exit"], base["err"]) == (opt["stdout"], opt["exit"], opt["err"])
    return dict(i=idx, listing=lst, n=len(words), n_opt=len(ow), base=base, opt=opt, same=same,
                expected_ok=(None if expected is None else
                             (base["exit"] == (expected & 0xFFFFFFFF)) if base["err"] is None else False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--disable", default="")
    ap.add_argument("--negctl", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--suite", choices=["1096", "torture"], default="1096")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ARGS.update(level=a.level, disable=tuple(x for x in a.disable.split(",") if x), negctl=a.negctl)
    if a.suite == "1096":
        from test_suite_1000 import generate_test_programs
        progs = generate_test_programs()
        assert len(progs) == 1096
        jobs = [(i, s, e) for i, (s, e, _d) in enumerate(progs)]
    else:
        sys.path.insert(0, str(HERE))
        from c4opt_torture import PROGRAMS
        jobs = [(name, s, None) for name, s in PROGRAMS]
    if a.limit:
        jobs = jobs[:a.limit]
    t0 = time.time()
    with Pool(a.workers) as P:
        res = list(P.imap(one, jobs, chunksize=4))
    ok = [r for r in res if "compile_err" not in r]
    diff = [r["i"] for r in ok if not r["same"]]
    sb = sum(r["base"]["steps"] or 0 for r in ok if r["base"]["err"] is None)
    so = sum(r["opt"]["steps"] or 0 for r in ok if r["opt"]["err"] is None and r["base"]["err"] is None)
    listing_all = hashlib.sha256("".join(r.get("listing", "ERR") for r in res).encode()).hexdigest()
    summ = dict(level=a.level, exits={r["i"]: r["base"]["exit"] for r in ok} if a.suite != "1096" else None, disable=a.disable, negctl=a.negctl, programs=len(res),
                compiled=len(ok), identical=sum(r["same"] for r in ok), differ=len(diff), differ_ids=diff[:50],
                base_errors=sum(r["base"]["err"] is not None for r in ok),
                base_expected_ok=sum(bool(r["expected_ok"]) for r in ok), suite=a.suite,
                instr_base=sum(r["n"] for r in ok), instr_opt=sum(r["n_opt"] for r in ok),
                steps_base=sb, steps_opt=so, default_listings_sha256=listing_all,
                wall_s=round(time.time() - t0, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(summary=summ, per_program=res), indent=0))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
