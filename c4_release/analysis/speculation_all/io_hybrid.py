#!/usr/bin/env python3
"""Sound tier-2 speculate-and-verify for programs WITH I/O (self-host: the on-machine
compiler reads its source from stdin and printf's the bytecode).

I/O ops (OPEN/READ/CLOS/PRTF) are not lane-executable (check C4), so a run is cut into
compute STRETCHES separated by I/O steps:

  DRAFT (untrusted)  ``tier2_core.machine_draft`` for each stretch, plus a draft-side
         emulation of each I/O step (the package's CompilerABINeuralIO with a
         non-neural stdin, on the draft's own memory) to obtain the next stretch's start.
  VERIFY (trusted)
    * every stretch is a "program" of one SegmentPack, verified by ``verify_pack``
      (C1 per-step registers, C2/C3 seams, C4 lane ops, C6 canonical, C5 halt for the
      final stretch);
    * C3-END: the last segment of every stretch that ends at an I/O op gets a seam
      check against the draft's memory AT the I/O op (lane memory = seed + the lane's
      write log == draft memory), so the I/O step's input memory is lane-computed;
      its input registers are the stretch's last state, which C1 verified;
    * the I/O step itself is executed by the SHIPPED boundary layer
      (``CompilerABINeuralIO.dispatch`` of the package, neural stdin, one persistent
      instance so stdin cursor / stdout / file ids evolve in program order) followed by
      the shipped step's commit (AX <- result, SP <- after the ABI's no-op pops,
      PC + 1, BP unchanged).  Memory accesses go through a shim with the shipped
      ``_CAMemShim`` semantics (latest write wins, 0 if absent; byte stores masked).
      The op and imm are fetched from the code, not from the draft;
    * C0'': stretch j+1's first checkpoint (registers + non-zero memory) must equal the
      executor's post-I/O state exactly.  Stretch 0 uses the normal C0 (boot).
  Accepted = stretches and I/O steps in program order up to the first failure.
  stdout = the executor's stdout (never the draft's).

Induction: stretch 0 starts at boot (C0); a fully verified stretch ends in the serial
pre-I/O state (Theorem S + C3-END + C1 on the last step); the executor applies the
serial I/O step; C0'' ties the next stretch to its output.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
sys.path.insert(0, HERE)
import tier2_core as T  # noqa: E402
import pipelined_tier2 as P  # noqa: E402

MASK = T.MASK
IO = set(T.IO_OPS)


class DictShim:
    """``FullISACleverVM._CAMemShim`` semantics over a base dict + a write overlay."""

    def __init__(self, base):
        self.base, self.w = base, {}

    def _read(self, a):
        a &= MASK
        return self.w[a] if a in self.w else self.base.get(a, 0)

    def load_int(self, addr, nbytes):
        return self._read(addr) & (0xFF if nbytes == 1 else MASK)

    def store_int(self, addr, val, nbytes):
        self.w[addr & MASK] = val & (0xFF if nbytes == 1 else MASK)


def make_io(machine, stdin, neural):
    import run_tier2 as RT
    RT.pkg(machine)
    if machine == "fp64":
        from c4vm_minflop.vm_fullisa import NeuralIO
        from c4vm_minflop.abi import CompilerABINeuralIO
        io = NeuralIO(files={}, stdin_bytes=stdin, neural_stdin=neural)
    else:
        from c4vm_minflop_fp32.vm_fullisa import NeuralIO
        from c4vm_minflop_fp32.abi import CompilerABINeuralIO
        import torch
        io = NeuralIO(files={}, stdin_bytes=stdin, neural_stdin=neural,
                      read_compute_dtype=torch.float32)
    new = CompilerABINeuralIO.__new__(CompilerABINeuralIO)
    new.__dict__.update(io.__dict__)
    return new


def io_step(io, code, regs, mem):
    """The shipped step's I/O branch: fetch at PC, dispatch, commit.  Returns
    (post_regs, writes) or raises if PC is not at an I/O op."""
    pc, ax, sp, bp = regs
    if not (0 <= pc < len(code)):
        raise ValueError("pc out of code")
    op, imm = code[pc]
    if op not in IO:
        raise ValueError(f"op {op} at pc {pc} is not an I/O op")
    shim = DictShim(mem)
    spl = [sp]

    def pop():
        v = shim.load_int(spl[0], 4)
        spl[0] += 4
        return v
    io._cur_sp = sp
    new_ax = io.dispatch(op, ax & MASK, imm & MASK, shim, pop)
    return (pc + 1, new_ax & MASK, spl[0], bp), shim.w


def draft_run(machine, code, mem0, K, sp0, stdin, max_steps):
    """Untrusted draft of the whole run: list of stretches (DraftResult) and the draft's
    I/O transitions."""
    io = make_io(machine, stdin, neural=False)
    pc, ax, sp, bp, mem = 0, 0, sp0, sp0, dict(mem0 or {})
    stretches = []
    total = 0
    while total < max_steps:
        dr = T.machine_draft(code, mem, K, pc0=pc, sp0=sp, ax0=ax, bp0=bp,
                             max_steps=max_steps - total)
        stretches.append(dr)
        total += dr.nsteps
        if not dr.io:
            break
        if dr.nsteps:
            pc, ax, sp, bp = (int(v) for v in dr.states[-1])
        else:
            pc, ax, sp, bp = dr.cps[0][:4]
        mem = dr.final_mem
        (pc, ax, sp, bp), w = io_step(io, code, (pc, ax, sp, bp), mem)
        mem = dict(mem)
        mem.update(w)
        total += 1
    return stretches, bytes(io.stdout)


def table(m):
    ks = np.fromiter((int(k) & MASK for k in m.keys()), dtype=np.int64, count=len(m))
    vs = np.fromiter((int(v) & MASK for v in m.values()), dtype=np.int64, count=len(m))
    return ks, vs


def run_io(machine, instrs, code, mem0, sp0, stdin, B, K, device, mode, max_steps=50_000_000,
           tamper=None):
    """Returns (result dict, executor stdout)."""
    t0 = time.perf_counter()
    stretches, draft_stdout = draft_run(machine, code, mem0, K, sp0, stdin, max_steps)
    if tamper is not None:
        stretches = tamper(stretches)
    t_draft = time.perf_counter() - t0
    # ---- trusted: executor chain + pack
    t1 = time.perf_counter()
    ex = make_io(machine, stdin, neural=True)
    pack = T.SegmentPack(K)
    meta = []
    boot = (0, sp0, dict(mem0 or {}))
    post = None                            # executor post-state of the previous I/O
    t_exec = 0.0
    for j, dr in enumerate(stretches):
        n = dr.nsteps
        seg_lo = len(pack.regs)
        if n:
            pack.add_program(dr, j, boot=boot if j == 0 else (int(dr.cps[0][0]), sp0, {}),
                             code=code)
            p = pack.progs[-1]
        else:
            p = dict(boot_ok=False)
        if j == 0:
            c0 = n == 0 or p["boot_ok"]
            if n == 0:
                c0 = (tuple(dr.cps[0][:4]) == (0, 0, sp0, sp0)
                      and P.nz(dr.cps[0][4]) == P.nz(boot[2]))
        else:
            c0 = (post is not None and bool(dr.cps)
                  and tuple(int(v) for v in dr.cps[0][:4]) == post[0]
                  and P.nz(dr.cps[0][4]) == post[1])
        if n:
            p["boot_ok"] = c0
        rec = dict(stretch=j, steps=n, seg_lo=seg_lo, seg_hi=len(pack.regs), c0=c0,
                   ends_in_io=bool(dr.io), halted=bool(dr.halted), io_ok=None)
        post = None
        if dr.io:
            pre = (tuple(int(v) for v in dr.states[-1]) if n else
                   tuple(int(v) for v in dr.cps[0][:4]))
            te = time.perf_counter()
            try:
                regs, w = io_step(ex, code, pre, dr.final_mem)
                newm = P.nz(dr.final_mem)
                for a, v in w.items():
                    if v & MASK:
                        newm[a] = v & MASK
                    else:
                        newm.pop(a, None)
                post = (tuple(int(v) for v in regs), newm)
                rec["io_ok"] = True
                rec["io_op"] = int(code[pre[0]][0])
                rec["stdout_after"] = len(ex.stdout)       # executor stdout after this I/O
            except Exception as e:        # not at an I/O op etc.: stop here
                rec["io_ok"] = False
                rec["io_error"] = str(e)[:120]
            t_exec += time.perf_counter() - te
            rec["final_mem"] = dr.final_mem
        meta.append(rec)
    pack.finalize()
    # C3-END: the last segment of each I/O-ending stretch is checked against the draft
    # memory at the I/O op
    need = max([pack.M] + [len(r["final_mem"]) for r in meta if r["ends_in_io"]])
    P.pad_pack(pack, need)
    for r in meta:
        if r["ends_in_io"] and r["steps"]:
            s = r["seg_hi"] - 1
            ks, vs = table(r["final_mem"])
            pack.naddr_i[s, :] = -2
            pack.nval_i[s, :] = 0
            pack.naddr_i[s, :len(ks)] = ks
            pack.nval_i[s, :len(vs)] = vs
            pack.interior_np[s] = True
        r.pop("final_mem", None)
    t_pack = time.perf_counter() - t1 - t_exec
    # ---- verify the stretches as lanes
    import run_tier2 as RT
    t2 = time.perf_counter()
    ad = RT.adapter_for(machine, instrs, B, K, pack.M, device)
    lanes = T.Tier2Lanes(ad, mode=mode)
    t_lanes = time.perf_counter() - t2
    tm, rep = {}, {}
    t3 = time.perf_counter()
    acc_raw, _rej, seg_ok, seg_first = T.verify_pack(pack, lanes, timing=tm, report=rep)
    t_verify = time.perf_counter() - t3
    progs = {p["owner"]: p for p in rep["programs"]}
    # ---- acceptance in program order
    accepted, io_steps, stop = 0, 0, None
    ok_len = 0                  # stdout produced by ACCEPTED I/O steps only (the executor
    #                             ran every draft I/O step while packing, before acceptance)
    for r in meta:
        j, n = r["stretch"], r["steps"]
        if not r["c0"]:
            stop = dict(stretch=j, why="C0_boot" if j == 0 else "C0pp_post_io_state")
            break
        if n:
            p = progs[j]
            if p["accepted_prefix"] < n:
                accepted += p["accepted_prefix"]
                stop = dict(stretch=j, why=p["first_failed_check"])
                break
        accepted += n
        if r["halted"]:
            if n and not progs[j]["complete_and_halted"]:
                stop = dict(stretch=j, why="C5_halt")
            else:
                stop = dict(stretch=j, why="halted_verified")
            break
        if not r["ends_in_io"]:
            stop = dict(stretch=j, why="draft_ended_unhalted")
            break
        if n and not seg_ok[r["seg_hi"] - 1]:
            stop = dict(stretch=j, why="C3_end_memory_at_io")
            break
        if not r["io_ok"]:
            stop = dict(stretch=j, why="io_not_executable")
            break
        # the I/O step is counted once the NEXT stretch's start (the draft's claim) equals
        # the executor's output (C0''); a mismatch stops acceptance before this I/O step
        nxt = meta[r["stretch"] + 1] if r["stretch"] + 1 < len(meta) else None
        if nxt is None or not nxt["c0"]:
            stop = dict(stretch=j + 1, why="C0pp_post_io_state")
            break
        accepted += 1
        io_steps += 1
        ok_len = r["stdout_after"]
    wall = time.perf_counter() - t0
    res = dict(machine=machine, device=device, mode=mode, B=B, K=K, stretches=len(meta),
               io_steps_accepted=io_steps, accepted=accepted, stopped=stop,
               draft_steps=sum(r["steps"] for r in meta) + sum(1 for r in meta if r["ends_in_io"]),
               failures_by_check=rep.get("failures_by_check"), segments=pack.S, M=pack.M,
               t_draft_s=t_draft, t_pack_s=t_pack, t_executor_s=t_exec, t_lanes_build_s=t_lanes,
               t_verify_s=t_verify, t_run_s=tm["run"], wall_s=wall,
               accepted_per_s_e2e=accepted / wall, graph_captured=lanes.graph is not None,
               stdout_executor_equals_draft=(bytes(ex.stdout) == draft_stdout),
               stdout_unaccepted_bytes_dropped=len(ex.stdout) - ok_len)
    # only the output of accepted I/O steps is returned (proof_ca_verify/pipeline/io_stdout_cex.py)
    return res, bytes(ex.stdout[:ok_len])


SRCS = {   # analysis/status_map/selfhost_pkg.py
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}


def cmd_selfhost(a):
    """The self-host gate (tests/test_selfhost.py / analysis/status_map/selfhost_pkg.py)
    under sound speculation: the on-machine compiler compiles SRC (stdin), its printed
    bytecode must equal the host compiler's word for word mod 2^32, and the compiled
    program (also run under sound speculation) must exit with the expected value."""
    import importlib
    import torch
    import run_tier2 as RT
    torch.set_num_threads(a.threads)
    api = RT.pkg(a.machine)
    mod = "c4vm_minflop" if a.machine == "fp64" else "c4vm_minflop_fp32"
    C = importlib.import_module(mod + ".compiler32")
    out = []
    for name in a.only or list(SRCS):
        src, want = SRCS[name]
        hs = P.host_state()
        t0 = time.perf_counter()
        sp_json = json.load(open(api._SP_PATH))
        code_i, mem = api._load_words(sp_json["code"], sp_json["data"], ["cc"])
        code = [(int(i.op), int(i.imm)) for i in code_i]
        stdin = api.link_stdlib(src).encode() + b"\0"
        r1, so = run_io(a.machine, code_i, code, mem, api.STACK_TOP, stdin, a.B, a.K,
                        a.device, a.mode)
        nums = [int(t) for t in so.split()]
        ncode = nums[0] if nums else 0
        words = nums[1:1 + ncode]
        ndata = nums[1 + ncode] if len(nums) > 1 + ncode else 0
        data = nums[2 + ncode:2 + ncode + ndata]
        raw, _ = C.compile_c(api.link_stdlib(src), link_stdlib=False)
        same = [int(w) & MASK for w in words] == [int(w) & MASK for w in raw]
        code2_i, mem2 = api._load_words([int(w) for w in words], [int(b) for b in data], None)
        code2 = [(int(i.op), int(i.imm)) for i in code2_i]
        r2, so2 = run_io(a.machine, code2_i, code2, mem2, api.STACK_TOP, b"", a.B, a.K,
                         a.device, a.mode)
        exit_ok = False
        if r2["stopped"] and r2["stopped"]["why"] == "halted_verified":
            # the verified final AX: re-derive from the accepted draft (C1-verified)
            stretches, _ = draft_run(a.machine, code2, mem2, a.K, api.STACK_TOP, b"", 10 ** 7)
            exit_ok = int(stretches[-1].states[-1][1]) == want
        wall = time.perf_counter() - t0
        rec = dict(kind="selfhost_sound_tier2_io_hybrid", machine=a.machine, src=name,
                   compile_run=r1, bytecode_equals_host=same, words=len(words),
                   compiled_program_run=r2, compiled_exit_ok=exit_ok, expected_exit=want,
                   gate_pass=bool(same and exit_ok and r1["stopped"]["why"] == "halted_verified"),
                   wall_s=wall, host_start=hs, host_end=P.host_state())
        print(json.dumps({k: v for k, v in rec.items() if not k.startswith("host")}), flush=True)
        out.append(rec)
    os.makedirs(P.RESULTS, exist_ok=True)
    path = os.path.join(P.RESULTS, f"{a.machine}_selfhost_{a.tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)
    ok = all(r["gate_pass"] for r in out)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} self-host under sound speculation "
          f"[{a.machine} {a.device} {a.mode} B={a.B} K={a.K}]: " +
          "; ".join(f"{r['src']}: {r['compile_run']['accepted']}/{r['compile_run']['draft_steps']} "
                    f"steps accepted ({r['compile_run']['io_steps_accepted']} I/O), bytecode==host "
                    f"{r['bytecode_equals_host']}, exit ok {r['compiled_exit_ok']}" for r in out))
    return 0 if ok else 1


def plain_selfhost(machine, src, seconds):
    """The plain shipped runtime (B=1 step(), stdin through the shipped neural READ) on the
    self-host compile of ``src``, for at most ``seconds``: steps/s and whether it halted."""
    import torch
    import run_tier2 as RT
    api = RT.pkg(machine)
    sp_json = json.load(open(api._SP_PATH))
    code_i, mem = api._load_words(sp_json["code"], sp_json["data"], ["cc"])
    stdin = api.link_stdlib(src).encode() + b"\0"
    if machine == "fp64":
        from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM as VM
        from c4vm_minflop.api import _install_compiler_abi
        vm = VM(code_i, B=1, device="cpu", mask=MASK, files={}, stdin_bytes=stdin,
                mem_init=mem, neural_stdin=True)
        _install_compiler_abi(vm)
        z = lambda v: torch.full((1,), float(v), dtype=vm.dtype)  # noqa: E731
        vm.PC = z(0); vm.SP = z(api.STACK_TOP); vm.BP = z(api.STACK_TOP); vm.AX = z(0)
        cur = lambda: int(vm.SP[0].round().item())  # noqa: E731
    else:
        from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM as VM, _split32, _join32_int
        from c4vm_minflop_fp32.api import _install_compiler_abi
        vm = VM(code_i, B=1, device="cpu", mask=MASK, files={}, stdin_bytes=stdin,
                mem_init=mem, neural_stdin=True)
        _install_compiler_abi(vm)
        vm.PChi, vm.PClo = _split32(0, 1, vm.device)
        vm.SPhi, vm.SPlo = _split32(api.STACK_TOP, 1, vm.device)
        vm.BPhi, vm.BPlo = _split32(api.STACK_TOP, 1, vm.device)
        vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)
        cur = lambda: _join32_int(vm.SPhi, vm.SPlo)  # noqa: E731
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds and not bool(vm.halted[0]):
        vm.io._cur_sp = cur()
        vm.step()
        n += 1
    dt = time.perf_counter() - t0
    return dict(kind="plain_stock_step_B1_selfhost", machine=machine, steps=n, seconds=dt,
                steps_per_s=n / dt, halted=bool(vm.halted[0]), stdout=bytes(vm.io.stdout).decode(),
                host=P.host_state())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selfhost", "plain"])
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="eager", choices=["eager", "graph"])
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fast-c3", action="store_true",
                    help="C3 seam-memory check by sorting (analysis/speculation_all/fast_c3.py)")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    if a.fast_c3:
        import fast_c3
        fast_c3.install()
    if a.cmd == "plain":
        import torch
        torch.set_num_threads(a.threads)
        r = plain_selfhost(a.machine, SRCS[(a.only or ["oneliner"])[0]][0], a.seconds)
        print(json.dumps(r))
        os.makedirs(P.RESULTS, exist_ok=True)
        json.dump(r, open(os.path.join(P.RESULTS, f"{a.machine}_selfhost_plain_{a.tag}.json"), "w"),
                  indent=1)
        return 0
    return {"selfhost": cmd_selfhost}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
