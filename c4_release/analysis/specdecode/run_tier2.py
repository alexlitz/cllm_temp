#!/usr/bin/env python3
"""Drivers for the tier-2 spec-decode core (tier2_core.py).

    selftest   capture-safe ALU copy == shipped methods (bit-exact, random + edges);
               draft == STOCK shipped machine (B=1, its own CAM) per step on a sample
    bench      long-program battery, B/K sweep, eager | graph
    corpus     the full 1,096-program corpus in ONE code image, per-program verdicts

    CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python analysis/specdecode/run_tier2.py \
        bench --device cuda:0 --mode graph --B 4096 --K 250
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tier2_core as T  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))

LONG = [
    ("loop300k", "int main() { int s; int i; s = 0; i = 0; "
     "while (i < 300000) { s = s + i; i = i + 1; } return s & 255; }"),
    ("nested", "int main() { int s; int i; int j; s = 0; i = 0; "
     "while (i < 300) { j = 0; while (j < 300) { s = s + i * j; j = j + 1; } "
     "i = i + 1; } return s & 255; }"),
    ("mulmod", "int main() { int x; int i; x = 1; i = 0; "
     "while (i < 150000) { x = (x * 31 + 7) % 1021; i = i + 1; } return x & 255; }"),
    ("shiftmix", "int main() { int x; int i; x = 12345; i = 0; "
     "while (i < 100000) { x = ((x << 3) ^ (x >> 5) ^ i) & 1048575; i = i + 1; } "
     "return x & 255; }"),
]


def pkg(kind):
    p = T.PKG64 if kind == "fp64" else T.PKG32
    if p not in sys.path:
        sys.path.insert(0, p)
    if kind == "fp64":
        import c4vm_minflop.api as api
    else:
        import c4vm_minflop_fp32.api as api
    return api


def compile_prog(kind, src):
    api = pkg(kind)
    instrs, mem = api.compile_c(src)
    code = [(int(i.op), int(i.imm)) for i in instrs]
    return instrs, code, dict(mem or {})


def adapter_for(kind, instrs, B, K, M, device):
    if kind == "fp64":
        return T.Fp64Adapter(instrs, B, K, M, device)
    import tier2_fp32
    return tier2_fp32.Fp32Adapter(instrs, B, K, M, device)


# ------------------------------------------------------------------ selftest
def selftest(args):
    pkg("fp64")
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32, DT
    from c4vm_minflop.api import _install_compiler_abi, STACK_TOP
    from c4vm_minflop import isa
    res = {}
    # (1) capture-safe copy vs shipped methods, bit-exact
    instrs, code, mem = compile_prog("fp64", LONG[3][1])
    n = 200_000
    g = torch.Generator().manual_seed(963)
    a = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64).to(DT)
    b = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64).to(DT)
    edges = torch.tensor([0, 1, 2, 3, 7, 255, 256, 65535, 65536, 0x7FFFFFFF,
                          0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=DT)
    ea, eb = torch.meshgrid(edges, edges, indexing="ij")
    a = torch.cat([a, ea.reshape(-1)])
    b = torch.cat([b, eb.reshape(-1)])
    b[:4096] = torch.arange(4096, dtype=DT)                 # small divisors incl 0
    sh = torch.cat([torch.arange(0, 70, dtype=DT).repeat(n // 70 + 1)[:n],
                    eb.reshape(-1)])
    N = a.shape[0]
    ship = Fp64WholeFullISAVM(instrs, B=N, device="cpu", mask=_MASK32, files={})
    mine = T.make_fp64(instrs, N, "cpu")
    for fam, x, y in (("divmod", a, b), ("shift", a, sh)):
        f_s = getattr(ship, f"_{fam}_candidates")(x, y)
        f_m = getattr(mine, f"_{fam}_candidates")(x, y)
        for op in f_s:
            eq = bool(torch.equal(f_s[op], f_m[op]))
            res[f"copy_eq_{fam}_{isa.NAMES[op]}"] = {"cases": N, "bit_identical": eq}
            print(f"capture-safe copy {fam}/{isa.NAMES[op]}: {N} cases, "
                  f"bit-identical={eq}", flush=True)
    # (2) draft vs the STOCK shipped machine at B=1 (its own SortedWholeCAM), per step
    small = [
        "int main() { int s; int i; s = 0; i = 0; while (i < 200) { s = s + i * 3; "
        "i = i + 1; } return s & 255; }",
        "int f(int a, int b) { if (b == 0) { return a; } return f(b, a % b); } "
        "int main() { return f(1071, 462); }",
        "int main() { int x; int i; x = 77; i = 0; while (i < 150) { "
        "x = ((x << 3) ^ (x >> 2) ^ (x / 3) ^ (0 - i)) & 65535; i = i + 1; } return x & 255; }",
        "int g; int h(int n) { if (n < 2) { return n; } return h(n - 1) + h(n - 2); } "
        "int main() { g = h(10); return g; }",
    ]
    tot = bad = 0
    for src in small:
        instrs, code, mem = compile_prog("fp64", src)
        dr = T.machine_draft(code, mem, K=1 << 30, sp0=STACK_TOP)
        vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=_MASK32, files={},
                                mem_init=mem, neural_stdin=True)
        _install_compiler_abi(vm)
        z = lambda v: torch.full((1,), float(v), dtype=DT)  # noqa: E731
        vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP); vm.AX = z(0)
        first = None
        for t in range(dr.nsteps):
            vm.io._cur_sp = int(vm.SP[0].round().item())
            vm.step()
            got = tuple(int(getattr(vm, r)[0].round().item()) & T.MASK
                        for r in ("PC", "AX", "SP", "BP"))
            tot += 1
            if got != tuple(int(v) for v in dr.states[t]):
                bad += 1
                if first is None:
                    first = (t, got, tuple(int(v) for v in dr.states[t]))
        print(f"draft vs STOCK machine: {dr.nsteps} steps, halted={dr.halted}, "
              f"first_div={first}", flush=True)
    res["draft_vs_stock_machine"] = {"steps": tot, "mismatches": bad}
    json.dump(res, open(os.path.join(HERE, "results_tier2_selftest.json"), "w"), indent=1)
    print("SELFTEST", "PASS" if bad == 0 and all(
        v.get("bit_identical", True) for v in res.values()) else "FAIL")


# --------------------------------------------------------------------- bench
def bench(args):
    kind = args.machine
    api = pkg(kind)
    out = []
    for name, src in LONG:
        if args.only and name not in args.only:
            continue
        instrs, code, mem = compile_prog(kind, src)
        for K in args.K:
            t0 = time.perf_counter()
            dr = T.machine_draft(code, mem, K=K, sp0=api.STACK_TOP)
            t_draft = time.perf_counter() - t0
            assert dr.halted and not dr.io, (name, dr.halted, dr.io)
            t0 = time.perf_counter()
            pack = T.SegmentPack(K)
            pack.add_program(dr, 0, boot=(0, api.STACK_TOP, mem), code=code)
            pack.finalize()
            t_pack = time.perf_counter() - t0 - pack.t_host_checks
            for B in args.B:
              for rule in rules_of(args):
                ad = adapter_for(kind, instrs, B, K, pack.M, args.device)
                lanes = T.Tier2Lanes(ad, mode=args.mode)
                tm = {}
                rep = {}
                cont = T.gpu_contention() if args.device != "cpu" else {}
                acc, div, seg_ok, _ = T.verify_pack(pack, lanes, timing=tm,
                                                    max_rounds=args.max_rounds,
                                                    unsafe_register_only=(rule != "sound"),
                                                    report=rep)
                frac = acc / max(1, dr.nsteps)
                # verify wall: seed + lane run + compare (C1/C3/C6 on device) + the
                # host-side draft checks (C0/C2/C4/C5/C7; 0 for the unsafe rule).  The
                # host checks ran over the WHOLE draft; with --max-rounds only the
                # verified fraction of segments is charged (they are linear per segment).
                seg_frac = min(1.0, tm["rounds"] * B / max(1, pack.S))
                tm["host_checks"] *= seg_frac
                wall_v = tm["seed"] + tm["run"] + tm["compare"] + tm["host_checks"]
                wall_e2e = wall_v + (t_draft + t_pack) * frac
                rec = dict(machine=kind, program=name, B=B, K=K, mode=args.mode,
                           acceptance_rule=rule, t_host_checks_s=tm["host_checks"],
                           failures_by_check=rep.get("failures_by_check"),
                           graph_captured=lanes.graph is not None,
                           capture_error=lanes.capture_error, device=args.device,
                           program_steps=dr.nsteps, accepted=acc, divergences=div,
                           t_draft_s=t_draft, t_pack_s=t_pack, t_seed_s=tm["seed"],
                           t_run_s=tm["run"], t_compare_s=tm["compare"],
                           rounds=tm["rounds"],
                           accepted_per_s_verify=acc / wall_v if wall_v else 0,
                           accepted_per_s_e2e=acc / wall_e2e if wall_e2e else 0,
                           ms_per_machine_step=1e3 * tm["run"] / max(1, tm["rounds"] * K),
                           contention=cont)
                out.append(rec)
                print(f"{kind} {name:9s} {rule:22s} B={B:6d} K={K:4d} {args.mode:5s}"
                      f"{'' if rec['graph_captured'] or args.mode == 'eager' else '(CAPTURE FAILED)'}"
                      f": {acc:9d} acc {div} div | e2e {rec['accepted_per_s_e2e']:11.0f}/s "
                      f"verify {rec['accepted_per_s_verify']:11.0f}/s | "
                      f"{rec['ms_per_machine_step']:.3f} ms/step | draft {t_draft:.1f}s "
                      f"pack {t_pack:.1f}s seed {tm['seed']:.1f}s run {tm['run']:.1f}s "
                      f"cmp {tm['compare']:.1f}s host-checks {tm['host_checks']:.2f}s",
                      flush=True)
                if lanes.capture_error:
                    print("   capture error:", lanes.capture_error, flush=True)
                del lanes, ad
                if args.device != "cpu":
                    torch.cuda.empty_cache()
    tag = args.tag or f"{kind}_{args.mode}_{args.device.replace(':', '_')}"
    path = os.path.join(HERE, f"results_tier2_bench_{tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


# -------------------------------------------------------------------- corpus
def corpus(args):
    kind = args.machine
    api = pkg(kind)
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    K = args.K[0]
    BR = {2, 3, 4, 5}                                   # JMP JSR BZ BNZ
    mega_code, mega_instrs = [], []
    recs = []
    pack = T.SegmentPack(K)
    t0 = time.perf_counter()
    Instr = None
    for pi, (src, expected, desc) in enumerate(progs):
        rec = dict(idx=pi, desc=desc, expected=int(expected) & T.MASK)
        try:
            instrs, code, mem = compile_prog(kind, src)
        except Exception as e:
            rec.update(status="compile_error", error=str(e)[:120])
            recs.append(rec)
            continue
        if Instr is None:
            Instr = type(instrs[0])
        base = len(mega_code)
        rel = [(op, (imm + base) if op in BR else imm) for op, imm in code]
        dr = T.machine_draft(rel, mem, K=K, pc0=base, sp0=api.STACK_TOP,
                             max_steps=args.max_steps, base=base)
        mega_code.extend(rel)
        rec.update(base=base, n_instr=len(code), steps=dr.nsteps, halted=dr.halted,
                   io=dr.io, draft_exit=int(dr.ax),
                   draft_exit_ok=(int(dr.ax) == rec["expected"]))
        if dr.io or not dr.halted:
            rec["status"] = "draft_io" if dr.io else "draft_not_halted"
        else:
            rec["status"] = "packed"
            pack.add_program(dr, pi, boot=(base, api.STACK_TOP, mem), code=rel,
                             code_base=base)
        recs.append(rec)
    mega_instrs = [Instr(op, imm & T.MASK if op in BR else imm) for op, imm in mega_code]
    pack.finalize()
    t_draft = time.perf_counter() - t0
    packed = [r for r in recs if r["status"] == "packed"]
    total_steps = sum(r["steps"] for r in packed)
    print(f"corpus: {len(progs)} programs, {len(packed)} packed, "
          f"{len(mega_code)} instrs in one image, {total_steps} steps, "
          f"{pack.S} segments (K={K}), base-mem M={pack.M}; draft+pack {t_draft:.1f}s",
          flush=True)
    B = args.B[0]
    rule = rules_of(args)[0]
    unsafe = rule != "sound"
    ad = adapter_for(kind, mega_instrs, B, K, pack.M, args.device)
    lanes = T.Tier2Lanes(ad, mode=args.mode)
    tm = {}
    rep = {}
    cont = T.gpu_contention() if args.device != "cpu" else {}
    mc = {} if args.memcheck else None
    acc, div, seg_ok, seg_first = T.verify_pack(pack, lanes, timing=tm, memcheck=mc,
                                                unsafe_register_only=unsafe, report=rep)
    by = {}
    if unsafe:
        for s, (owner, lo) in enumerate(pack.owner):
            d = by.setdefault(owner, dict(ok=True, first=None, why=None))
            if not seg_ok[s]:
                d["ok"] = False
                f = lo + int(seg_first[s])
                d["first"] = f if d["first"] is None else min(d["first"], f)
    else:
        for p in rep["programs"]:
            by[p["owner"]] = dict(ok=p["complete_and_halted"],
                                  first=(None if p["accepted_prefix"] == p["steps"]
                                         else p["accepted_prefix"]),
                                  why=p["first_failed_check"])
    for r in recs:
        if r["status"] == "packed":
            d = by.get(r["idx"], dict(ok=True, first=None, why=None))
            r["accepted"] = bool(d["ok"])
            r["first_divergence_step"] = d["first"]
            r["first_failed_check"] = d["why"]
            r["status"] = "accepted" if d["ok"] else "diverged"
    wall_v = tm["seed"] + tm["run"] + tm["compare"] + tm["host_checks"]
    n_acc = sum(1 for r in recs if r["status"] == "accepted")
    summary = dict(
        machine=kind, device=args.device, mode=args.mode, B=B, K=K,
        acceptance_rule=rule, failures_by_check=rep.get("failures_by_check"),
        t_host_checks_s=tm["host_checks"],
        graph_captured=lanes.graph is not None, capture_error=lanes.capture_error,
        programs=len(progs), packed=len(packed), programs_accepted=n_acc,
        programs_diverged=sum(1 for r in recs if r["status"] == "diverged"),
        programs_other={s: sum(1 for r in recs if r["status"] == s)
                        for s in ("compile_error", "draft_io", "draft_not_halted")},
        draft_exit_ok=sum(1 for r in recs if r.get("draft_exit_ok")),
        total_steps=total_steps, accepted_steps=acc, divergent_steps=div,
        segments=pack.S, t_draft_pack_s=t_draft,
        memcheck=(None if mc is None else dict(
            segments_checked=mc.get('segments', 0), cells_compared=mc.get('cells', 0),
            bad_segments=len(mc.get('bad_segments', [])),
            criterion='lane memory after each segment (seeded base + the lane write-log) '
                      '== the draft memory at the next checkpoint / program end')), t_seed_s=tm["seed"],
        t_run_s=tm["run"], t_compare_s=tm["compare"],
        accepted_per_s_verify=acc / wall_v if wall_v else 0,
        accepted_per_s_e2e=acc / (wall_v + t_draft), contention=cont,
        trace_criterion=("SOUND C0-C7: boot, per-step (pc,AX,SP,BP), seam registers + "
                         "seam memory tied to the previous lane, lane-executable ops inside "
                         "the program, verified halt, canonical lane state; PC in "
                         "mega-image coordinates (base-relocated)" if not unsafe else
                         "UNSAFE register-only: per-step (pc,AX,SP,BP) vs the draft; seams, "
                         "boot, halt and I/O trusted from the draft"))
    print(json.dumps({k: v for k, v in summary.items() if k != "contention"}, indent=1))
    tag = args.tag or f"{kind}_{args.mode}_{args.device.replace(':', '_')}"
    path = os.path.join(HERE, f"results_tier2_corpus_{tag}.json")
    json.dump(dict(summary=summary, programs=recs), open(path, "w"), indent=1)
    print("wrote", path)
    if args.gate:
        ok = (not unsafe and n_acc == len(progs) == len(packed) and acc == total_steps
              and summary["draft_exit_ok"] == len(progs) and div == 0)
        print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} [{kind} {args.device} "
              f"{args.mode} B={B} K={K}] honest drafts under the DEFAULT sound rule (C0-C7): "
              f"{n_acc}/{len(progs)} programs accepted complete+halted, {acc}/{total_steps} "
              f"steps accepted, {div} rejected, draft exit == corpus expected on "
              f"{summary['draft_exit_ok']}/{len(progs)}; failures_by_check "
              f"{summary['failures_by_check']}; verify {summary['accepted_per_s_verify']:.0f} "
              f"acc-steps/s")
        return 0 if ok else 1


# -------------------------------------------------------------- corpus_stock
def corpus_stock(args):
    """The SHIPPED machine itself (stock step(), its own CAM memory, B=1) vs the
    draft, per step, over the full 1,096 corpus — the per-step state trace of the
    shipped runtime (not the tier-2 memory)."""
    kind = args.machine
    api = pkg(kind)
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    if kind == "fp64":
        from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM as VM, _MASK32, DT

        def boot(instrs, mem):
            vm = VM(instrs, B=1, device="cpu", mask=_MASK32, files={}, mem_init=mem,
                    neural_stdin=True)
            api._install_compiler_abi(vm)
            z = lambda v: torch.full((1,), float(v), dtype=DT)  # noqa: E731
            vm.PC = z(0); vm.SP = z(api.STACK_TOP); vm.BP = z(api.STACK_TOP); vm.AX = z(0)
            return vm

        def state(vm):
            return tuple(int(getattr(vm, r)[0].round().item()) & T.MASK
                         for r in ("PC", "AX", "SP", "BP"))

        def cur_sp(vm):
            return int(vm.SP[0].round().item())
    else:
        from c4vm_minflop_fp32.fp32_limb import (Fp32LimbFullISAVM as VM, _MASK32,
                                                 _split32, _join32_int)

        def boot(instrs, mem):
            vm = VM(instrs, B=1, device="cpu", mask=_MASK32, files={}, mem_init=mem,
                    neural_stdin=True)
            api._install_compiler_abi(vm)
            vm.PChi, vm.PClo = _split32(0, 1, vm.device)
            vm.SPhi, vm.SPlo = _split32(api.STACK_TOP, 1, vm.device)
            vm.BPhi, vm.BPlo = _split32(api.STACK_TOP, 1, vm.device)
            vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)
            return vm

        def state(vm):
            return tuple(_join32_int(getattr(vm, r + "hi"), getattr(vm, r + "lo")) & T.MASK
                         for r in ("PC", "AX", "SP", "BP"))

        def cur_sp(vm):
            return _join32_int(vm.SPhi, vm.SPlo)
    recs = []
    tot = ok_steps = 0
    t0 = time.perf_counter()
    lo, hi = args.slice if args.slice else (0, len(progs))
    for pi in range(lo, min(hi, len(progs))):
        src, expected, desc = progs[pi]
        instrs, code, mem = compile_prog(kind, src)
        dr = T.machine_draft(code, mem, K=1 << 30, sp0=api.STACK_TOP,
                             max_steps=args.max_steps)
        vm = boot(instrs, mem)
        first = None
        for t in range(dr.nsteps):
            vm.io._cur_sp = cur_sp(vm)
            vm.step()
            if state(vm) != tuple(int(v) for v in dr.states[t]):
                first = t
                break
        done = dr.nsteps if first is None else first
        tot += dr.nsteps
        ok_steps += done
        recs.append(dict(idx=pi, desc=desc, steps=dr.nsteps, halted=dr.halted, io=dr.io,
                         machine_halted=bool(vm.halted[0]), first_divergence_step=first,
                         exit=state(vm)[1], expected=int(expected) & T.MASK,
                         accepted=(first is None and dr.halted and bool(vm.halted[0])
                                   and state(vm)[1] == (int(expected) & T.MASK))))
        if (pi - lo) % 100 == 99:
            print(f"  {pi + 1 - lo} programs, {tot} steps, "
                  f"{sum(r['accepted'] for r in recs)} accepted, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    summary = dict(machine=kind, runtime="STOCK shipped step() + its own CAM, B=1, cpu",
                   programs=len(recs), programs_accepted=sum(r["accepted"] for r in recs),
                   total_steps=tot, matched_steps=ok_steps, wall_s=wall,
                   steps_per_s=tot / wall if wall else 0,
                   criterion="per-step (pc,AX,SP,BP) vs the draft, plus final AX == "
                             "corpus expected and both halted")
    print(json.dumps(summary, indent=1))
    tag = args.tag or f"{kind}_stock"
    path = os.path.join(HERE, f"results_tier2_corpus_{tag}.json")
    json.dump(dict(summary=summary, programs=recs), open(path, "w"), indent=1)
    print("wrote", path)


def rules_of(args):
    """The acceptance rule(s) to run.  Default: the sound rule only."""
    if args.unsafe_register_only_acceptance:
        return ["UNSAFE_register_only"]
    if args.measure_unsafe_baseline:
        return ["sound", "UNSAFE_register_only"]
    return ["sound"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "bench", "corpus", "corpus_stock"])
    ap.add_argument("--slice", type=int, nargs=2, default=None)
    ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="eager", choices=["eager", "graph"])
    ap.add_argument("--B", type=int, nargs="+", default=[256])
    ap.add_argument("--K", type=int, nargs="+", default=[250])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-rounds", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--memcheck", action="store_true")
    ap.add_argument("--gate", action="store_true",
                    help="corpus: print a PROOF_RESULT line (queue TEST job) and exit 1 on fail")
    ap.add_argument("--unsafe-register-only-acceptance", action="store_true",
                    help="UNSOUND: accept on per-step registers only, trusting the draft's "
                         "checkpoints, halt claim and I/O (the pre-2026-11-23 rule)")
    ap.add_argument("--measure-unsafe-baseline", action="store_true",
                    help="bench: after each sound run, also time the UNSOUND register-only "
                         "rule on the same pack (throughput comparison only)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    return {"selftest": selftest, "bench": bench, "corpus": corpus,
            "corpus_stock": corpus_stock}[args.cmd](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
