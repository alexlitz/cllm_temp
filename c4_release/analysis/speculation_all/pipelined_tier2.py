#!/usr/bin/env python3
"""Pipelined SOUND tier-2 speculate-and-verify for llmvm-fp64 / llmvm-fp32.

Three stages run concurrently (separate OS processes for the first two):

  DRAFT   (untrusted; process 1)   ``tier2_core.machine_draft`` resumed chunk by chunk.
          Chunk c = SB*K + 1 steps from the start state ``cps[SB]`` of chunk c-1:
          SB full segments plus a ONE-STEP tail segment whose seed is the next chunk's
          start.  It emits raw (states, checkpoints, halted, io) only.
  PACK    (trusted checking code; process 2)   ``SegmentPack.add_program`` + ``finalize``
          = the host half of the sound rule: C0 boot (chunk 0), C2 seam registers, C4
          lane-executable op inside the program, C5 halt, C6 canonical checkpoints, C7
          shape.  For chunk c > 0, C0 is REPLACED by C0': the chunk's first checkpoint
          (registers + non-zero memory) must equal chunk c-1's tail checkpoint exactly.
  VERIFY  (trusted; main process)   ``tier2_core.verify_pack`` default rule on the lanes
          (C1 per-step registers, C3 seam memory, C6 lane state), one round of B = SB+1
          lanes per chunk, eager or CUDA-graph.

Why it is sound (the argument of docs/PROOF_FASTPATH_SOUNDNESS.md S2, applied per
chunk): within a chunk, C0'/C0 + C1 + C2 + C3 make the accepted prefix equal the
serial prefix FROM THE CHUNK'S START STATE.  The chunk's start state is chunk c-1's
tail checkpoint, which chunk c-1 already tied to its lane-computed state by C2
(registers) and C3 (memory) at the seam into the tail segment; C0' ties chunk c's
seed to that same checkpoint.  Induction over chunks gives: the accepted global prefix
equals the serial machine from boot.  A chunk whose accepted prefix is short stops
acceptance (everything after it is 'unverified', never accepted).  The draft process
can lie arbitrarily; it only ever proposes.

    PYTHONHASHSEED=0 python analysis/speculation_all/pipelined_tier2.py long \
        --machine fp64 --device cpu --B 256 --K 250 --only loop300k [--no-pipeline]
    ... corpus --machine fp64 --device cuda:0 --mode graph --B 4096 --K 64
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.join(os.path.dirname(HERE), "specdecode")
sys.path.insert(0, SPEC)
import tier2_core as T  # noqa: E402

RESULTS = os.path.join(HERE, "results")
MASK = T.MASK


def nz(m):
    return {int(k) & MASK: int(v) & MASK for k, v in m.items() if int(v) & MASK}


# --------------------------------------------------------------------------- #
# stage 1: the (untrusted) draft
# --------------------------------------------------------------------------- #
def draft_chunks(code, mem0, K, SB, pc0, sp0, base=0, max_total=50_000_000,
                 draft_fn=None, tamper=None):
    """Yields raw chunk drafts.  ``draft_fn`` defaults to tier2_core.machine_draft;
    ``tamper(c, dr)`` (adversarial tests) may modify a chunk before it is emitted."""
    draft_fn = draft_fn or T.machine_draft
    pc, ax, sp, bp, mem = pc0, 0, sp0, sp0, dict(mem0 or {})
    done, c = 0, 0
    while done < max_total:
        dr = draft_fn(code, mem, K, pc0=pc, sp0=sp, base=base, ax0=ax, bp0=bp,
                      max_steps=SB * K + 1)
        last = dr.halted or dr.io or dr.nsteps < SB * K + 1
        raw = dict(c=c, states=dr.states, cps=dr.cps, halted=dr.halted, io=dr.io,
                   nsteps=dr.nsteps, final_mem=dr.final_mem, last=last, ax=dr.ax)
        if tamper is not None:
            raw = tamper(c, raw)
        yield raw
        if last:
            return
        pc, ax, sp, bp, mem = dr.cps[SB]
        done += SB * K
        c += 1


def _draft_proc(q_out, code, mem0, K, SB, pc0, sp0, base, max_total, tamper):
    busy = 0.0
    t0 = time.perf_counter()
    for raw in draft_chunks(code, mem0, K, SB, pc0, sp0, base, max_total, tamper=tamper):
        busy += time.perf_counter() - t0
        q_out.put(raw)
        t0 = time.perf_counter()
    q_out.put(dict(end=True, draft_busy_s=busy))


# --------------------------------------------------------------------------- #
# stage 2: the trusted packer (host half of the sound rule + C0')
# --------------------------------------------------------------------------- #
class Packer:
    def __init__(self, code, K, SB, boot, code_base=0):
        self.code, self.K, self.SB, self.boot, self.base = code, K, SB, boot, code_base
        self.prev_tail = None           # chunk c-1's tail checkpoint (regs + nz memory)
        self.prev_full = True           # chunk c-1 had its full SB*K+1 shape
        self.t = 0.0

    def pack(self, raw):
        t0 = time.perf_counter()
        dr = T.DraftResult()
        dr.states, dr.cps, dr.halted, dr.io = raw["states"], raw["cps"], raw["halted"], raw["io"]
        dr.nsteps, dr.final_mem, dr.ax = raw["nsteps"], raw["final_mem"], raw["ax"]
        c = raw["c"]
        pack = T.SegmentPack(self.K)
        boot = self.boot if c == 0 else (int(dr.cps[0][0]) if dr.cps else -1,
                                         self.boot[1], self.boot[2])
        pack.add_program(dr, c, boot=boot, code=self.code, code_base=self.base)
        if c > 0:
            ok = bool(dr.cps) and self.prev_tail is not None and self.prev_full
            if ok:
                r0 = tuple(int(v) for v in dr.cps[0][:4])
                ok = (all(0 <= v <= MASK for v in r0) and r0 == self.prev_tail[0]
                      and nz(dr.cps[0][4]) == self.prev_tail[1])
            pack.progs[0]["boot_ok"] = ok           # C0' replaces C0
        full = (dr.nsteps == self.SB * self.K + 1 and len(dr.cps) >= self.SB + 1)
        self.prev_full = full
        self.prev_tail = ((tuple(int(v) for v in dr.cps[self.SB][:4]), nz(dr.cps[self.SB][4]))
                          if full else None)
        pack.finalize()
        pack.mems_in = None                          # not shipped (memcheck unused)
        pack.mem_after = None
        pack.chunk = c
        pack.chunk_steps = dr.nsteps
        pack.last = raw["last"]
        pack.full = full
        self.t += time.perf_counter() - t0
        return pack


def _pack_proc(q_in, q_out, code, K, SB, boot, code_base):
    P = Packer(code, K, SB, boot, code_base)
    while True:
        raw = q_in.get()
        if raw.get("end"):
            q_out.put(dict(end=True, draft_busy_s=raw["draft_busy_s"], pack_busy_s=P.t))
            return
        q_out.put(P.pack(raw))           # P.t counts packing only, not queue waits


# --------------------------------------------------------------------------- #
# stage 3: verify
# --------------------------------------------------------------------------- #
def pad_pack(pack, M):
    """Pad the per-segment memory tables to the lanes' static M (empty rows)."""
    if pack.M == M:
        return pack
    assert pack.M < M
    S = pack.S
    for name, fill in (("baddr_np", -2.0), ("bval_np", 0.0), ("baddr_i", -2), ("bval_i", 0),
                       ("naddr_i", -2), ("nval_i", 0)):
        x = getattr(pack, name)
        y = np.full((S, M), fill, dtype=x.dtype)
        y[:, :x.shape[1]] = x
        setattr(pack, name, y)
    pack.M = M
    return pack


class Verifier:
    def __init__(self, machine, instrs, B, K, M, device, mode):
        import run_tier2 as RT
        self.RT, self.machine, self.instrs = RT, machine, instrs
        self.B, self.K, self.device, self.mode = B, K, device, mode
        self.M = 0
        self._build(M)
        self.accepted = 0
        self.stopped = None
        self.t = dict(seed=0.0, run=0.0, compare=0.0, host_checks=0.0, verify_wall=0.0,
                      wait=0.0)
        self.chunks = 0
        self.fails = {}

    def _build(self, M):
        import torch
        self.lanes = None
        if self.device != "cpu":
            torch.cuda.empty_cache()
        self.M = M
        ad = self.RT.adapter_for(self.machine, self.instrs, self.B, self.K, M, self.device)
        self.lanes = T.Tier2Lanes(ad, mode=self.mode)
        self.builds = getattr(self, "builds", 0) + 1

    def verify(self, pack):
        """Returns the number of newly accepted steps; sets self.stopped on failure."""
        t0 = time.perf_counter()
        if pack.M > self.M:
            self._build(max(pack.M, 2 * self.M))
        pad_pack(pack, self.M)
        tm, rep = {}, {}
        T.verify_pack(pack, self.lanes, timing=tm, report=rep)
        p = rep["programs"][0]
        n, SBK = pack.chunk_steps, (self.B - 1) * self.K
        self.chunks += 1
        for k in ("seed", "run", "compare"):
            self.t[k] += tm[k]
        self.t["host_checks"] += pack.t_host_checks
        if p["first_failed_check"]:
            self.fails[p["first_failed_check"]] = self.fails.get(p["first_failed_check"], 0) + 1
        if pack.last:
            new = p["accepted_prefix"]
            if not p["complete_and_halted"]:
                self.stopped = dict(chunk=pack.chunk, why=p["first_failed_check"] or
                                    ("io_boundary" if p["accepted_prefix"] == n else "not_halted"),
                                    chunk_prefix=p["accepted_prefix"], chunk_steps=n)
            else:
                self.stopped = dict(chunk=pack.chunk, why="halted_verified")
                s_ = pack.S - 1                     # the verified (C1) last state
                self.final_state = [int(v) for v in pack.want_np[s_, pack.lens_np[s_] - 1]]
        elif p["accepted_prefix"] == n and pack.full:
            new = SBK
        else:
            new = min(p["accepted_prefix"], SBK)
            self.stopped = dict(chunk=pack.chunk, why=p["first_failed_check"] or "shape",
                                chunk_prefix=p["accepted_prefix"], chunk_steps=n)
        self.accepted += new
        self.t["verify_wall"] += time.perf_counter() - t0
        return new


def host_state():
    out = dict(loadavg=list(os.getloadavg()))
    try:
        import subprocess
        g = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=10).stdout.strip().splitlines()
        out["gpus"] = g
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, timeout=10).stdout.strip().splitlines()
        out["gpu_compute_procs"] = len([a for a in apps if a.strip()])
    except Exception as e:                                     # pragma: no cover
        out["gpus"] = str(e)[:80]
    return out


def run_stream(machine, instrs, code, mem0, boot_sp, B, K, device, mode, pipeline,
               M0=64, max_total=50_000_000, tamper=None, code_base=0, pc0=0, verbose=True):
    """Speculate-and-verify ONE program from boot.  Returns a result dict."""
    SB = B - 1
    boot = (pc0, boot_sp, dict(mem0 or {}))
    t_start = time.perf_counter()
    if pipeline:
        ctx = mp.get_context("fork")
        q1, q2 = ctx.Queue(maxsize=3), ctx.Queue(maxsize=3)
        pd = ctx.Process(target=_draft_proc, args=(q1, code, mem0, K, SB, pc0, boot_sp,
                                                   code_base, max_total, tamper), daemon=True)
        pp = ctx.Process(target=_pack_proc, args=(q1, q2, code, K, SB, boot, code_base),
                         daemon=True)
        pd.start(); pp.start()
    V = Verifier(machine, instrs, B, K, M0, device, mode)       # after fork (no CUDA in kids)
    t_ready = time.perf_counter()
    info = {}
    if pipeline:
        while True:
            tw = time.perf_counter()
            pack = q2.get()
            V.t["wait"] += time.perf_counter() - tw
            if isinstance(pack, dict):
                info.update(pack)
                break
            if V.stopped is None:
                V.verify(pack)
            if verbose and V.chunks % 20 == 1:
                print(f"  chunk {pack.chunk}: accepted {V.accepted}", flush=True)
        pd.join(); pp.join()
    else:
        P = Packer(code, K, SB, boot, code_base)
        td = 0.0
        t0 = time.perf_counter()
        for raw in draft_chunks(code, mem0, K, SB, pc0, boot_sp, code_base, max_total,
                                tamper=tamper):
            td += time.perf_counter() - t0
            pack = P.pack(raw)
            V.verify(pack)
            if V.stopped is not None and V.stopped["why"] != "halted_verified":
                break
            t0 = time.perf_counter()
        info.update(draft_busy_s=td, pack_busy_s=P.t)
    wall = time.perf_counter() - t_start
    return dict(machine=machine, device=device, mode=mode, B=B, K=K, pipelined=pipeline,
                accepted=V.accepted, stopped=V.stopped, chunks=V.chunks,
                final_state_pc_ax_sp_bp=getattr(V, "final_state", None),
                failures_by_check=V.fails, wall_s=wall, setup_s=t_ready - t_start,
                accepted_per_s_e2e=V.accepted / wall if wall else 0,
                accepted_per_s_after_setup=V.accepted / (wall - (t_ready - t_start)),
                t_verify_s=V.t["verify_wall"], t_wait_for_pack_s=V.t["wait"],
                t_seed_s=V.t["seed"], t_run_s=V.t["run"], t_compare_s=V.t["compare"],
                t_host_checks_s=V.t["host_checks"], lane_builds=V.builds, M=V.M,
                graph_captured=V.lanes.graph is not None, **info)


# --------------------------------------------------------------------------- #
# plain baseline: the shipped step(), B=1
# --------------------------------------------------------------------------- #
def plain_rate(machine, instrs, mem, nsteps, seconds=60.0):
    import torch
    import run_tier2 as RT
    api = RT.pkg(machine)
    if machine == "fp64":
        from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32, DT
        vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=_MASK32, files={},
                                mem_init=mem, neural_stdin=True)
        api._install_compiler_abi(vm)
        z = lambda v: torch.full((1,), float(v), dtype=DT)  # noqa: E731
        vm.PC = z(0); vm.SP = z(api.STACK_TOP); vm.BP = z(api.STACK_TOP); vm.AX = z(0)
        cur_sp = lambda: int(vm.SP[0].round().item())  # noqa: E731
    else:
        from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM, _MASK32, _split32, _join32_int
        vm = Fp32LimbFullISAVM(instrs, B=1, device="cpu", mask=_MASK32, files={},
                               mem_init=mem, neural_stdin=True)
        api._install_compiler_abi(vm)
        vm.PChi, vm.PClo = _split32(0, 1, vm.device)
        vm.SPhi, vm.SPlo = _split32(api.STACK_TOP, 1, vm.device)
        vm.BPhi, vm.BPlo = _split32(api.STACK_TOP, 1, vm.device)
        vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)
        cur_sp = lambda: _join32_int(vm.SPhi, vm.SPlo)  # noqa: E731
    t0 = time.perf_counter()
    n = 0
    while n < nsteps and time.perf_counter() - t0 < seconds and not bool(vm.halted[0]):
        vm.io._cur_sp = cur_sp()
        vm.step()
        n += 1
    dt = time.perf_counter() - t0
    return dict(steps=n, seconds=dt, steps_per_s=n / dt)


# --------------------------------------------------------------------------- #
def cmd_long(a):
    import torch
    import run_tier2 as RT
    torch.set_num_threads(a.threads)
    api = RT.pkg(a.machine)
    out = []
    for name, src in RT.LONG + EXTRA:
        if a.only and name not in a.only:
            continue
        instrs, code, mem = RT.compile_prog(a.machine, src)
        if a.plain_seconds:
            hs = host_state()
            pr = plain_rate(a.machine, instrs, mem, 10 ** 9, a.plain_seconds)
            rec = dict(kind="plain_stock_step_B1", machine=a.machine, program=name,
                       device="cpu", threads=a.threads, **pr, host=hs)
            print(json.dumps(rec), flush=True)
            out.append(rec)
        for B in a.B:
            for pipe in ([False, True] if a.both else [not a.no_pipeline]):
                hs = host_state()
                r = run_stream(a.machine, instrs, code, mem, api.STACK_TOP, B, a.K, a.device,
                               a.mode, pipe, max_total=a.max_total, verbose=a.verbose)
                r.update(kind="sound_tier2_chunked", program=name, threads=a.threads,
                         host_start=hs, host_end=host_state())
                print(json.dumps({k: v for k, v in r.items() if not k.startswith("host")}),
                      flush=True)
                out.append(r)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{a.machine}_long_{a.tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


EXTRA = []

SELFEMU_TEST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))),
                            "hf_release", "c4-vm-minflop", "tests")


def selfemu_sources():
    """Depth-2 / depth-3 self-emulation programs of the fp64 package's
    tests/test_selfemu.py (the emulator interpreting SRC; the emulator interpreting
    the emulator interpreting SRC).  Expected exit: 15."""
    sys.path.insert(0, SELFEMU_TEST)
    import test_selfemu as TSE
    d2 = TSE.interpreter_source()
    d3, _top = TSE.depth3_source()
    alu = [(f"d2_{n}", TSE.interpreter_source_for(src), exp) for n, src, exp in TSE.ALU_PROGRAMS]
    return [("selfemu_depth2", d2, TSE.EXPECT), ("selfemu_depth3", d3, TSE.EXPECT)] + alu


def cmd_selfemu(a):
    import torch
    import run_tier2 as RT
    torch.set_num_threads(a.threads)
    api = RT.pkg(a.machine)
    out = []
    for name, src, exp in selfemu_sources():
        if a.only and name not in a.only:
            continue
        instrs, code, mem = RT.compile_prog(a.machine, src)
        for B in a.B:
            hs = host_state()
            r = run_stream(a.machine, instrs, code, mem, api.STACK_TOP, B, a.K, a.device,
                           a.mode, not a.no_pipeline, max_total=a.max_total, verbose=a.verbose,
                           M0=a.M0)
            fs = r["final_state_pc_ax_sp_bp"]
            r.update(kind="selfemu_sound_tier2", program=name, expected_exit=exp,
                     exit_ok=bool(fs is not None and fs[1] == exp and
                                  r["stopped"]["why"] == "halted_verified"),
                     threads=a.threads, host_start=hs, host_end=host_state())
            print(json.dumps({k: v for k, v in r.items() if not k.startswith("host")}),
                  flush=True)
            out.append(r)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{a.machine}_selfemu_{a.tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["long", "selfemu"])
    ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="eager", choices=["eager", "graph"])
    ap.add_argument("--B", type=int, nargs="+", default=[256])
    ap.add_argument("--K", type=int, default=250)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-pipeline", action="store_true")
    ap.add_argument("--both", action="store_true", help="run non-pipelined then pipelined")
    ap.add_argument("--plain-seconds", type=float, default=0)
    ap.add_argument("--max-total", type=int, default=50_000_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fast-c3", action="store_true",
                    help="C3 seam-memory check by sorting (analysis/speculation_all/fast_c3.py)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--M0", type=int, default=64, help="initial lane memory-table rows")
    a = ap.parse_args()
    if a.fast_c3:
        import fast_c3
        fast_c3.install()
    {"long": cmd_long, "selfemu": cmd_selfemu}[a.cmd](a)


if __name__ == "__main__":
    main()
