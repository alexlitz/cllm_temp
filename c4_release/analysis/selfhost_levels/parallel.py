#!/usr/bin/env python3
"""Parallel SEGMENTS for the self-compile (L2 / L3b): the long pure-compute middle of the
run is cut into P contiguous segments verified by P processes at once, each with
chain_verify.ChainVerifier (same sound rule), chained by exact state equality.

Plan (UNTRUSTED draft, tier2_core.machine_draft + a non-neural draft-side executor):
  boot -> ... the R READ steps ... -> t0 (state after the last I/O before the first PRTF)
  -> T compute steps -> the first PRTF -> ... -> HALT.
  L = floor(T / P / K) * K;  D_p = the draft's state at t0 + p*L  (p = 1..P-1).

Verify (TRUSTED; every segment its own process):
  seg 0      : from boot (neural stdin, the shipped executor), stops exactly L compute
               steps after its R-th I/O step  -> end state E_0 (a verified tail checkpoint);
  seg p      : from D_p, I/O forbidden, stops after exactly L steps     -> E_p;
  seg P-1    : from D_{P-1}, executor state set to (stdin fully consumed, R syscalls done,
               stdout empty), runs to a verified HALT; its accepted stdout is the listing.
  Chain checks (main process, after all segments): E_{p} == D_{p+1} exactly (registers and
  every non-zero memory cell), and seg 0's executor really ended with stdin consumed to the
  assumed position, the assumed syscall count, R I/O steps accepted and empty stdout.
Each segment's accepted prefix equals the serial machine from its start (Theorem S per
piece, as chain_verify); the chain checks make every start equal the serial state, so the
concatenation equals the serial run from boot (induction over segments).

    python3 analysis/selfhost_levels/parallel.py --machine fp32 --P 4 --B 256 --K 512 \
        [--compiler <levels l2 json> --key c1]     # default: the seed C0
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MASK = 0xFFFFFFFF


def _setup(machine, compiler_file, key, src_name=None):
    import levels as L
    api, C = L.pkg(machine)
    if compiler_file:
        d = json.load(open(compiler_file))
        cw, cd = d[key]["code"], d[key]["data"]
    else:
        sp = json.load(open(api._SP_PATH))
        cw, cd = sp["code"], sp["data"]
    code_i, mem = api._load_words([int(w) for w in cw], [int(b) for b in cd], ["cc"])
    code = [(int(i.op), int(i.imm)) for i in code_i]
    if src_name:
        src = api.link_stdlib(L.SRCS[src_name][0])
    else:
        src = api.link_stdlib(open(api._SP_PATH.replace("system_prompt.json", "system_prompt.c")).read())
    return L, api, C, cw, cd, code_i, code, mem, src


def _draft_steps(T, code, regs, mem, n, chunk=1 << 20):
    """Advance the (untrusted) draft by up to n steps, stopping at I/O / HALT; memory-light
    (chunks of 1M steps).  Returns (regs, mem, steps_done, io, halted)."""
    done = 0
    while done < n:
        dr = T.machine_draft(code, mem, 1 << 40, pc0=regs[0], sp0=regs[2], ax0=regs[1],
                             bp0=regs[3], max_steps=min(chunk, n - done))
        done += dr.nsteps
        if dr.nsteps:
            regs = tuple(int(v) for v in dr.states[-1])
        mem = dr.final_mem
        if dr.io or dr.halted:
            return regs, mem, done, dr.io, dr.halted
        if dr.nsteps == 0:
            break
    return regs, mem, done, False, False


def plan(machine, code, mem0, sp0, stdin, K, P, last_frac=1.0):
    import chain_verify as CV
    T, H = CV.T, CV.H
    ex = H.make_io(machine, stdin, neural=False)            # draft-side (untrusted) executor
    regs, mem = (0, 0, sp0, sp0), dict(mem0)
    n_io, t0, steps = 0, None, 0
    while True:                     # phase A: up to the first PRTF
        regs, mem, d, io, halted = _draft_steps(T, code, regs, mem, 1 << 40)
        steps += d
        if not io:
            raise RuntimeError("draft halted before any PRTF")
        if code[regs[0]][0] == 33:                           # PRTF
            Tn = d
            break
        regs, w = H.io_step(ex, code, regs, mem)
        mem = dict(mem)
        mem.update(w)
        n_io += 1
        steps += 1
        t0 = (regs, CV.nz(mem), steps)
    Lseg = int(Tn / (P - 1 + last_frac) / K) * K
    bounds = []
    regs, mem = t0[0], dict(t0[1])
    for p in range(1, P):
        regs, mem, d, io, halted = _draft_steps(T, code, regs, mem, Lseg)
        assert d == Lseg and not io and not halted
        bounds.append((regs, CV.nz(mem)))
    st = ex.runner.stdin
    return dict(n_io=n_io, t0_step=t0[2], T=Tn, L=Lseg, bounds=bounds,
                stdin_pos=int(st.pos), fid=int(ex._fid))


def _worker(args):
    (idx, P, machine, compiler_file, key, B, K, threads, start, pl, logpath, src_name,
     ckdir, ck_every) = args
    done_path = os.path.join(ckdir, f"seg{idx}.done.pkl") if ckdir else None
    if done_path and os.path.exists(done_path):
        import pickle
        with open(done_path, "rb") as f:
            out = pickle.load(f)
        with open(logpath, "a") as lf:
            lf.write(f"[seg {idx}] already done (loaded {done_path})\n")
        return out
    import torch
    torch.set_num_threads(threads)
    L, api, C, cw, cd, code_i, code, mem, src = _setup(machine, compiler_file, key, src_name)
    import chain_verify as CV
    logf = open(logpath, "a", buffering=1)
    cv = CV.ChainVerifier(machine, code_i, code, B, K, "cpu", "eager",
                          log=lambda s: logf.write(f"[seg {idx}] {s}\n"))
    stdin = src.encode()
    kw = {}
    if idx == 0:
        kw = dict(stop_since_io=pl["L"], stop_after_ios=pl["n_io"])
    elif idx < P - 1:
        kw = dict(start=start, forbid_io=True, stop_since_io=pl["L"], stop_after_ios=0)
    else:
        def ex_setup(ex):
            ex.runner.stdin.pos = pl["stdin_pos"]
            ex._fid = pl["fid"]
        kw = dict(start=start, ex_setup=ex_setup)
    if ckdir:
        kw.update(checkpoint=os.path.join(ckdir, f"seg{idx}.ck.pkl"), checkpoint_every=ck_every)
    res, so = cv.run(mem, api.STACK_TOP, stdin, progress_every=300.0, **kw)
    ex = cv.ex
    out = dict(idx=idx, res=res, stdout=so.decode("latin-1"),
               final_regs=list(cv.final_state[0]), final_mem=sorted(cv.final_state[1].items()),
               ex_stdin_pos=int(ex.runner.stdin.pos), ex_fid=int(ex._fid),
               ex_stdout_len=len(ex.stdout))
    logf.write(f"[seg {idx}] done {json.dumps(res)[:400]}\n")
    if done_path:
        import pickle
        with open(done_path + ".tmp", "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(done_path + ".tmp", done_path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="fp32", choices=["fp64", "fp32"])
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--compiler", default=None)
    ap.add_argument("--key", default="c1")
    ap.add_argument("--tag", default="par")
    ap.add_argument("--last-frac", type=float, default=1.0,
                    help="share of a compute segment given to the last segment (it also runs the PRTF phase)")
    ap.add_argument("--src", default=None, help="test only: compile a levels.SRCS program instead")
    ap.add_argument("--workers", type=int, default=None,
                    help="processes verifying segments at once (default P); the last segment "
                         "(printf phase, the longest) is started first")
    ap.add_argument("--B-last", type=int, default=None, help="lane budget of the last segment")
    ap.add_argument("--ckdir", default=None,
                    help="checkpoint dir: the plan, each finished segment and each running "
                         "segment's accepted state are saved there; a rerun with the same "
                         "arguments resumes (finished segments are loaded, running ones resume)")
    ap.add_argument("--ck-every", type=float, default=900.0)
    a = ap.parse_args()
    t_all = time.time()
    L, api, C, cw, cd, code_i, code, mem, src = _setup(a.machine, a.compiler, a.key, a.src)
    t0 = time.time()
    plan_path = os.path.join(a.ckdir, "plan.pkl") if a.ckdir else None
    if a.ckdir:
        os.makedirs(a.ckdir, exist_ok=True)
    import pickle
    if plan_path and os.path.exists(plan_path):
        with open(plan_path, "rb") as f:
            pl = pickle.load(f)
        assert pl["_args"] == [a.machine, a.compiler, a.key, a.K, a.P, a.last_frac, a.src], \
            "checkpoint dir belongs to a different run"
        print("plan loaded from", plan_path, flush=True)
    else:
        pl = plan(a.machine, code, mem, api.STACK_TOP, src.encode(), a.K, a.P, a.last_frac)
        pl["_t_start"] = t_all
        pl["_args"] = [a.machine, a.compiler, a.key, a.K, a.P, a.last_frac, a.src]
        if plan_path:
            with open(plan_path + ".tmp", "wb") as f:
                pickle.dump(pl, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(plan_path + ".tmp", plan_path)
    t_plan = time.time() - t0
    print(json.dumps({k: v for k, v in pl.items() if k not in ("bounds", "_args", "_t_start")}),
          f"plan {t_plan:.0f}s", flush=True)
    os.makedirs(L.RESULTS, exist_ok=True)
    logpath = os.path.join(L.RESULTS, f"{a.machine}_parallel_{a.tag}.log")
    starts = [None] + pl["bounds"]
    jobs = [(i, a.P, a.machine, a.compiler, a.key,
             (a.B_last or a.B) if i == a.P - 1 else a.B, a.K, a.threads, starts[i], pl,
             logpath, a.src, a.ckdir, a.ck_every)
            for i in range(a.P)]
    jobs = [jobs[-1]] + jobs[:-1]                 # longest (last, printf phase) first
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers or a.P, maxtasksperchild=1) as pool:
        outs = pool.map(_worker, jobs, chunksize=1)
    outs.sort(key=lambda o: o["idx"])
    # ---- chain checks
    chain = []
    ok = True
    for i, o in enumerate(outs):
        why = (o["res"]["stopped"] or {}).get("why")
        want = "halted_verified" if i == a.P - 1 else "target_reached"
        good = why == want
        if i < a.P - 1:
            nr, nm = pl["bounds"][i]
            good &= (tuple(o["final_regs"]) == tuple(nr)
                     and dict((int(k), int(v)) for k, v in o["final_mem"]) == nm)
        if i == 0:
            good &= (o["res"]["io_steps_accepted"] == pl["n_io"] and o["ex_stdin_pos"] == pl["stdin_pos"]
                     and o["ex_fid"] == pl["fid"] and o["ex_stdout_len"] == 0)
        chain.append(dict(seg=i, stopped=o["res"]["stopped"], accepted=o["res"]["accepted"],
                          wall_s=o["res"]["wall_s"], ok=bool(good)))
        ok &= bool(good)
    accepted = sum(o["res"]["accepted"] for o in outs)
    so = outs[-1]["stdout"].encode("latin-1")
    words, data, well = L.parse_listing(so)
    hw, hd = C.compile_c(src, link_stdlib=False)
    mw, md = [int(w) & MASK for w in words], [int(b) & 0xFF for b in data]
    hw, hd = [int(w) & MASK for w in hw], [int(b) & 0xFF for b in (hd or [])]
    comp_eq = (mw == [int(w) & MASK for w in cw]) and (md == [int(b) & 0xFF for b in cd])
    wall = time.time() - t_all
    rec = dict(level="L2" if not a.compiler else f"L3b({a.key})", machine=a.machine, P=a.P,
               B=a.B, B_last=a.B_last or a.B, K=a.K, workers=a.workers or a.P,
               plan={k: v for k, v in pl.items() if k not in ("bounds", "_args", "_t_start")},
               resumed=[o["res"].get("resumed_from") for o in outs],
               seg_wall_sum_s=sum(o["res"]["wall_s"] for o in outs),
               max_seg_wall_s=max(o["res"]["wall_s"] for o in outs),
               elapsed_since_first_start_s=time.time() - pl.get("_t_start", t_all),
               chain=chain, chain_ok=ok, accepted=accepted, words=len(mw), data=len(md),
               code_equal_host=mw == hw, data_equal_host=md == hd,
               output_equals_running_compiler=comp_eq, listing_well_formed=well,
               sha_machine=L.sha(mw, md), sha_host=L.sha(hw, hd), wall_s=wall,
               accepted_per_s=accepted / wall, compiler_file=a.compiler, key=a.key)
    name = "l2par" if not a.compiler else f"l3bpar_{a.key}"
    L.save(argparse.Namespace(machine=a.machine, tag=a.tag), name,
           dict(record=rec, c1=dict(code=mw, data=md)) if not a.compiler else
           dict(record=rec, c2=dict(code=mw, data=md)))
    good = ok and rec["code_equal_host"] and rec["data_equal_host"]
    print(f"PROOF_RESULT: {'PROVEN' if good else 'REFUTED'} {rec['level']} {a.machine} runtime "
          f"(P={a.P} chained segments): {accepted:,} steps verified ({pl['n_io']} READ + PRTF I/O), "
          f"chain {ok}; output {len(mw)} words / {len(md)} data == host compiler32 "
          f"(code {rec['code_equal_host']}, data {rec['data_equal_host']}); == the compiler that ran "
          f"{comp_eq}; {wall:.0f}s, {accepted / wall:,.0f} steps/s")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
