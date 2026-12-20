#!/usr/bin/env python3
"""L5b with a RUNTIME PACKAGE as the outer machine.  *[draft -- AI-written, pending review]*

The outer machine is a runtime package (state-vector step(); llmvm-fp64 = hf_release/c4-vm-minflop,
llmvm-fp32 = hf_release/c4-vm-minflop-fp32, llmvm-mixed = hf_release/c4-vm-minflop-mixed).  It runs
the L5b c4 program of c4_min/selfsim_l5b (gen.py: soft-float binary64/binary32 in c4 C, the named
sequential forward over the stored weights of the SAME model's 35-byte-token frame form; the exact
program and compile of SELFSIM_L5B.md S3/S4: compiler32 + tag_syscalls, no data segment, start at
PC 0).  Every outer step is checked by the package's own sound speculate-and-verify lanes
(analysis/speculation_all/doom/doom_verify.py LaneVerifier / LaneVerifierFp32: the lanes call the
package's step code; checks C0-C6, full-memory seams); the draft is the plain-bytes reference
(bytecam.FlatM3, untrusted).  At the verified HALT the emulated network's tokens are read from the
VERIFIED memory (boot memory (+) every accepted segment delta) at OUT and compared with the real
network's stream for the target.

    python3 analysis/runtime_w8/l5b_runtime.py --outer fp64 --kind fp64u --target imm2 --workers 3
    python3 analysis/runtime_w8/l5b_runtime.py --outer fp32 --kind fp32u --target imm2 --workers 3
    --max-steps N  stops after N outer steps (rate measurement; then INCONCLUSIVE + derived cost)
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TREE = os.path.dirname(REPO)
DOOM = os.path.join(REPO, "analysis", "speculation_all", "doom")
MASK = 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", choices=["fp64", "fp32", "mixed"], required=True)
    ap.add_argument("--kind", default=None, help="inner frame build: fp64 | fp64u | fp32u (default: same model)")
    ap.add_argument("--target", default="imm2")
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=10 ** 12)
    ap.add_argument("--json", default=None)
    ap.add_argument("--ckpt-dir", default=None, help="opt-in resume (analysis/runtime_w8/ckpt.py): checkpoint "
                    "the VERIFIED state every --ck-every s at a quiescent point; a rerun with the same dir resumes")
    ap.add_argument("--ck-every", type=float, default=1800.0)
    a, _rest = ap.parse_known_args()      # tolerate the --machine token added below
    a.kind = a.kind or ("fp64u" if a.outer == "fp64" else "fp32u")
    machine = "fp64" if a.outer == "fp64" else "fp32"
    if a.outer == "fp64":
        os.environ["C4_FP64_PKG"] = os.path.join(TREE, "hf_release", "c4-vm-minflop")
    elif a.outer == "fp32":
        os.environ["LLMVM_FP32_PACKAGE"] = os.path.join(TREE, "hf_release", "c4-vm-minflop-fp32")
        os.environ.pop("LLMVM_RUNTIME", None)
    else:
        os.environ["LLMVM_RUNTIME"] = "mixed"
        os.environ["LLMVM_MIXED_PACKAGE"] = os.path.join(TREE, "hf_release", "c4-vm-minflop-mixed")
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.argv += ["--machine", machine]          # doom_verify.MACHINE is read from argv at import
    t_all = time.perf_counter()

    # ---- the program (same generator and compile as SELFSIM_L5B S3/S4) -----------------------
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(TREE, "hf_release", "c4-vm-minflop"))
    sys.path.insert(0, os.path.join(REPO, "tests"))
    sys.path.insert(0, os.path.join(REPO, "c4_min", "selfsim_l5b"))
    import s3_compile as S3
    from c4_min.selfsim_l5b import gen
    t0 = time.perf_counter()
    b = S3.build(a.kind, a.target)
    code = b["code"]
    tcode = [(int(i.op), int(i.imm) & MASK) for i in code]
    prog_sha = hashlib.sha256(json.dumps(tcode).encode()).hexdigest()
    expected = [int(t) for t in b["expected"]]
    src_sha = hashlib.sha256(b["src"].encode()).hexdigest()
    print(f"program: kind {a.kind} target {a.target}: {len(tcode):,} instructions (sha {prog_sha[:16]}), "
          f"source sha {hashlib.sha256(b['src'].encode()).hexdigest()[:16]}, inner prompt {len(b['prompt'])}, expected inner tokens {len(expected)}; "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    del b

    sys.path.insert(0, DOOM)
    import doom_verify as DV
    import doom_draft as D
    assert DV.MACHINE == machine
    import run_machine_bc as RB
    data = b""
    RB.use_machine(machine)
    vm0, ref0 = RB.build(tcode, data, mem="shim")
    dg_m, dg_r = RB.machine_state_digest(vm0), RB.ref_state_digest(ref0)
    if dg_m != dg_r:
        print(f"PROOF_RESULT: REFUTED C0 machine boot digest {dg_m[:16]} != reference {dg_r[:16]}")
        return 1
    ck = dict(regs=tuple(int(x) for x in RB.ADAPTER.regs(vm0)), halted=False,
              pages={k: bytes(v) for k, v in vm0.mem.core[0].snapshot_nonzero().items()},
              stdout=bytes(vm0.io.stdout), next_fd=int(vm0.io._next_fd), fds={}, tsteps_abs=0, digest=dg_m)
    lane_cls = None
    if machine == "fp32":
        import run_machine_fp32 as RF
        lane_cls = RF.FL.Fp32LimbFullISAVM.__name__
    pk = DV.package_info(machine)
    del vm0, ref0
    print(f"C0: boot digest {dg_m[:16]} (machine == reference); package {pk}", flush=True)

    import multiprocessing as mp
    import ckpt as CK
    DM = D.make_draft_class()
    dr = D.seed_draft(DM, tcode, data, ck)
    ext0 = ((), int(ck["next_fd"]))
    ck_path = os.path.join(os.path.abspath(a.ckpt_dir), f"l5b_{a.outer}_{a.kind}_{a.target}.ckpt") if a.ckpt_dir else None
    rc, rc_sha = CK.load(ck_path) if ck_path else (None, None)
    r0, prev = 0, dict(acc=0, wall=0.0, draft_s=0.0, resumes=[], done=0)
    start = tuple(int(x) for x in ck["regs"])
    if ck_path:
        os.makedirs(os.path.dirname(ck_path), exist_ok=True)
    if rc is not None:
        assert rc["args"] == [a.outer, a.kind, a.target, a.B, a.K, prog_sha, dg_m], "checkpoint of another run"
        CK.restore_draft(dr, rc["draft"])
        ck = dict(ck, pages=rc["pages"])
        start, ext0, r0, prev = tuple(rc["start"]), rc["ext0"], rc["r"], rc["prev"]
        prev["resumes"] = prev["resumes"] + [dict(at_steps=prev["done"], ckpt_sha256=rc_sha)]
        print(f"RESUME from {ck_path} (sha {rc_sha[:16]}): {prev['done']:,} verified steps, round {r0}", flush=True)
    ctx = mp.get_context("fork")
    q_out = ctx.Queue()
    qs = [ctx.Queue(maxsize=16) for _ in range(a.workers)]
    procs = [ctx.Process(target=DV.worker, args=(w, a.workers, tcode, a.B, a.K, ck["pages"], qs[w], q_out,
                                                 machine)) for w in range(a.workers)]
    for p in procs:
        p.start()
    mpages = {k: bytearray(v) for k, v in ck["pages"].items()}
    res, r, done, t_draft, halted = {}, r0, prev["done"], 0.0, False
    t_w0 = time.time()
    t_last_ck = t_w0
    while done < a.max_steps and not halted:
        t0 = time.perf_counter()
        _s, states, segs, end_ext, _io = D.run_round(dr, tcode, None, a.B, a.K, a.max_steps - done)
        t_draft += time.perf_counter() - t0
        halted = dr.halted
        if len(states) == 0:
            break
        w = r % a.workers
        for j in range(a.workers):
            qs[j].put((r, start, ext0, states if j == w else None, segs, end_ext))
        DV.apply_deltas(mpages, [g["delta"] for g in segs])
        start = tuple(int(x) for x in states[-1])
        ext0 = end_ext
        done += len(states)
        r += 1
        while True:
            try:
                m = q_out.get_nowait()
            except Exception:
                break
            res[m["round"]] = m
        if r % 50 == 0:
            nv = sum(m["prefix"] for m in res.values())
            bad = [m["round"] for m in res.values() if m["why"] is not None or m["prefix"] < m["n"]]
            print(f"  drafted {done:,} / rounds {r}; verified rounds {len(res)} ({nv:,} accepted); "
                  f"failing {bad[:3]}; {time.time() - t_w0:.0f}s", flush=True)
            if bad:
                print("EARLY STOP: a round failed", flush=True)
                break
        if ck_path and not halted and time.time() - t_last_ck > a.ck_every:
            while any(i not in res for i in range(r0, r)):          # quiescent: every round verified
                res_m = q_out.get()
                res[res_m["round"]] = res_m
            bad = [m["round"] for m in res.values() if m["why"] is not None or m["prefix"] < m["n"]]
            if bad:
                print("EARLY STOP: a round failed", flush=True)
                break
            acc_c = prev["acc"] + sum(res[i]["prefix"] for i in range(r0, r))
            assert acc_c == done
            sha_c = CK.save(ck_path, dict(args=[a.outer, a.kind, a.target, a.B, a.K, prog_sha, dg_m],
                                          draft=CK.draft_state(dr), pages={k: bytes(v) for k, v in mpages.items()},
                                          start=start, ext0=ext0, r=r,
                                          prev=dict(acc=acc_c, done=done, resumes=prev["resumes"],
                                                    wall=prev["wall"] + time.time() - t_w0,
                                                    draft_s=prev["draft_s"] + t_draft)))
            t_last_ck = time.time()
            print(f"CHECKPOINT {ck_path} sha {sha_c[:16]}: {done:,} verified steps, round {r}", flush=True)
    for q in qs:
        q.put(None)
    wd = []
    while len(wd) < a.workers:
        m = q_out.get()
        if "worker_done" in m:
            wd.append(m)
        else:
            res[m["round"]] = m
    for p in procs:
        p.join()
    wall = time.perf_counter() - t_all
    acc, first_fail = prev["acc"], None
    for i in range(r0, r):
        m = res[i]
        acc += m["prefix"]
        if m["why"] is not None or m["prefix"] < m["n"]:
            first_fail = dict(round=i, step=acc, **(m["why"] or {}))
            break
    complete = first_fail is None and acc == done
    halt_ok = bool(complete and halted)
    # emitted inner tokens: read from the VERIFIED memory at OUT (exit code = count)
    def word(addr):
        v = 0
        for k in range(4):
            q = addr + k
            p = mpages.get(q >> DV.PAGE_BITS)
            v |= (p[q & DV.PMASK] if p is not None else 0) << (8 * k)
        return v
    n_out = int(start[1]) if halt_ok else 0
    emitted = [word(gen.OUT + 4 * i) for i in range(min(n_out, 1 << 16))]
    inner_ok = halt_ok and emitted == expected
    wall_w = time.time() - t_w0 + prev["wall"]
    rate = acc / max(wall_w, 1e-9)
    rep = dict(what="L5b, outer = runtime package under its sound verifier; inner = the L5b c4 program "
                    "(named sequential forward over the frame-form weights)",
               outer=a.outer, machine=machine, lane_vm_class=lane_cls, package=pk, inner_kind=a.kind,
               target=a.target, program_instructions=len(tcode), program_sha256=prog_sha, source_sha256=src_sha,
               B=a.B, K=a.K, workers=a.workers, rounds=r, steps_drafted=done, accepted_steps=acc,
               all_accepted=complete, first_failure=first_fail, draft_halted=halted, halt_verified=halt_ok,
               exit_count=n_out, inner_expected=len(expected), inner_emitted=len(emitted),
               inner_equal=inner_ok, inner_first_diff=next((i for i, (x, y) in enumerate(zip(emitted, expected))
                                                            if x != y), None),
               wall_s=wall, verify_loop_wall_s=wall_w, accepted_steps_per_s=rate, draft_s=t_draft,
               verify_cpu_s=[x["verify_s_total"] for x in wd],
               worker_peak_rss_mib=[x["peak_rss_mib"] for x in wd], max_steps=a.max_steps, resumes=prev["resumes"],
               host=DV.host_state())
    js = a.json or os.path.join(HERE, "results", f"l5b_{a.outer}_{a.kind}_{a.target}"
                                f"{'' if a.max_steps >= 10 ** 12 else '_rate'}.json")
    os.makedirs(os.path.dirname(js), exist_ok=True)
    json.dump(rep, open(js, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "host"}, indent=1), flush=True)
    msg = (f"L5b outer={a.outer} ({lane_cls or 'Fp64 package'}) inner={a.kind} target={a.target}: "
           f"{acc:,} outer steps accepted of {done:,} drafted (all_accepted {complete}), HALT verified "
           f"{halt_ok}; inner tokens {len(emitted)}/{len(expected)} == real stream {inner_ok}; "
           f"{wall_w:.0f}s, {rate:,.0f} accepted steps/s, {a.workers} workers; json {js}")
    if first_fail:
        print(f"PROOF_RESULT: REFUTED {msg} first failure {first_fail}")
        return 1
    if halted:
        print(f"PROOF_RESULT: {'PROVEN' if inner_ok else 'REFUTED'} {msg}")
        return 0 if inner_ok else 1
    print(f"PROOF_RESULT: INCONCLUSIVE stopped at --max-steps (rate run) {msg}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
