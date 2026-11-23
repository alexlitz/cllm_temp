#!/usr/bin/env python3
"""run_machine_bc.py — the SHIPPED fp64 min-param machine on the translated Doom
bytecode with the BYTE-COHERENT CAM VIEW SHIM installed (bytecam.py), lockstep
against an INDEPENDENT plain-bytes reference (bytecam.FlatM3).

What is compared, every translated step: (PC, AX, SP, BP) and the halt flag.
Every ``--mem-check-every`` steps and at the end: the machine's byte ground
truth == the reference's bytes over ALL memory, stdout bytes equal; at the end
the shim's cell invariant (every CAM cell == its composed bytes).

``--mem slot`` runs the UNSHIMMED package machine against the value-per-slot
replica instead (the pre-shim configuration), with the same event tracking, so
the two memory models can be run over the same window.

``--seed-doom-step N`` is a CHECKPOINT START: the reference alone executes the
first N doom instructions (pure python), the machine is then seeded with that
reference state (registers, memory bytes, stdout, fd counter) and lockstep
verification runs from there.  The machine did NOT execute the skipped prefix;
results from a seeded run must say so.

Events tracked on the reference (and therefore, by lockstep equality, on the
machine): every file READ, and the return of the function frame that performed
the first READ (= W_AddFile returning: "the WAD parse completed").

Run from a directory containing doom1.wad:
    PYTHONHASHSEED=0 python run_machine_bc.py --steps 2000
    PYTHONHASHSEED=0 python run_machine_bc.py --seed-doom-step 8140000 \
        --max-wall 3000 --json out.json
"""
import argparse
import hashlib
import json
import os
import pickle
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from translate import translate_doom, READ, FSTAT, LEV  # noqa: E402
import bytecam  # noqa: E402
import run_machine as RM  # noqa: E402  (sets sys.path to the shipped package,
#                                        widens the I/O gate, DoomIO)
import m3_translate_check as M3M  # noqa: E402

import torch  # noqa: E402
from c4vm_minflop import isa as CIS  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402

MASK = 0xFFFFFFFF
DATA_BASE = 0x10000
ORACLE_STACK = 0x10000000          # the native oracle's stack top

# The package's step() logs each I/O syscall by name (isa.NAMES[op]); doom's
# GETCHAR/PUTCHAR (64/65) have no entry there, so the first PUTCHAR raised a
# KeyError AFTER its effect was committed.  Name them (driver-side, log-only).
CIS.NAMES.setdefault(64, "GETCHAR")
CIS.NAMES.setdefault(65, "PUTCHAR")


class DoomIOBC(RM.DoomIO):
    """DoomIO whose memory-writing services use the shim's explicit-width
    boundary stores (READ = byte stores, fstat = one word store)."""

    def dispatch(self, op, ax, imm, mem_shim, pop):
        argc = int(imm or 0)
        sp = int(self._cur_sp)

        def arg(i):
            return mem_shim.load_int(sp + 8 * (argc - 1 - i), 4) & MASK

        if op == READ:
            fd, buf, n = arg(0), arg(1), (arg(2) if argc > 2 else ax & MASK)
            f = self._doom_fds.get(fd)
            if f is None:
                return MASK
            chunk = f.read(n)
            self._vm.mem.io_write_bytes(buf, chunk)
            return len(chunk)
        if op == FSTAT:
            fd, stbuf = arg(0), arg(1)
            f = self._doom_fds.get(fd)
            if f is None:
                return MASK
            pos = f.tell()
            f.seek(0, 2)
            size = f.tell()
            f.seek(pos)
            self._vm.mem.io_write_word(stbuf, size)
            return 0
        return super().dispatch(op, ax, imm, mem_shim, pop)


def build(tcode, data, mem="shim", stack_base=ORACLE_STACK):
    """(machine, reference) for the translated stream ``tcode``."""
    instrs = [CIS.Instr(int(op), int(imm) & MASK) for op, imm in tcode]
    if mem == "shim":
        ByteCoherentCAM, ShimmedFp64VM = bytecam.make_machine_classes()
        vm = ShimmedFp64VM(instrs, B=1, device="cpu", mask=MASK, files={},
                           stdin_bytes=b"", mem_init=None, neural_stdin=True)
        vm.mem = ByteCoherentCAM(1, vm.device, vm.dtype)
        vm.mem.io_write_bytes(DATA_BASE, bytes(data))
        io_cls = DoomIOBC
        _S2, _F2, FlatM3 = bytecam.make_replicas()
        ref = FlatM3(tcode, bytes(data), stack_top=stack_base)
    else:
        mem_init = {DATA_BASE + i: int(b) & 0xFF
                    for i, b in enumerate(bytes(data))}
        vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=MASK, files={},
                                stdin_bytes=b"", mem_init=mem_init,
                                neural_stdin=True)
        io_cls = RM.DoomIO
        ref = M3M.MachineABIReplica(tcode, bytes(data), stack_top=stack_base)
    old = vm.io
    new = io_cls.__new__(io_cls)
    new.__dict__.update(old.__dict__)
    new._doom_fds = {}
    new._next_fd = 3
    new._vm = vm
    vm.io = new
    _set_regs(vm, 0, 0, stack_base, stack_base)
    return vm, ref


def _set_regs(vm, pc, ax, sp, bp):
    z = lambda v: torch.full((1,), float(v), dtype=vm.dtype,  # noqa: E731
                             device=vm.device)
    vm.PC = z(pc)
    vm.AX = z(ax)
    vm.SP = z(sp)
    vm.BP = z(bp)


def _ref_pages(ref):
    return ref.flat.snapshot_nonzero()


def mem_equal(vm, ref, mem):
    """Full-memory equality machine vs reference -> (equal, detail)."""
    if mem == "slot-vs-flat":
        return True, "memory NOT compared (different representations)"
    if mem == "shim":
        a = vm.mem.core[0].snapshot_nonzero()
        b = _ref_pages(ref)
        if a == b:
            return True, f"{len(a)} nonzero 64K pages byte-equal"
        bad = sorted(set(a) ^ set(b)) or [k for k in a if a[k] != b[k]]
        return False, f"page {bad[0]:#x} differs"
    a = {k: v for k, v in vm.mem._map[0].items() if v}
    b = {k: v for k, v in ref.mem.items() if v}
    return a == b, f"{len(a)} nonzero cells"


def _digest(regs, pages, stdout, next_fd, fds):
    h = hashlib.sha256()
    h.update(repr(tuple(int(x) for x in regs)).encode())
    for k in sorted(pages):
        h.update(k.to_bytes(4, "little"))
        h.update(pages[k])
    h.update(b"|stdout|" + bytes(stdout))
    h.update(repr((int(next_fd), sorted(fds.items()))).encode())
    return h.hexdigest()


def ref_state_digest(ref):
    """sha256 of the COMPLETE reference state (registers, every nonzero memory
    page, stdout, fd counter, open files + offsets) — plain-bytes refs only."""
    fds = {fd: (os.path.basename(f.name), f.tell()) for fd, f in ref.files.items()}
    return _digest((ref.pc, ref.ax & MASK, ref.sp, ref.bp, int(ref.halted)),
                   ref.flat.snapshot_nonzero(), ref.stdout, ref.next_fd, fds)


def machine_state_digest(vm):
    """The same digest computed from the MACHINE's own state (shim memory)."""
    fds = {fd: (os.path.basename(f.name), f.tell())
           for fd, f in vm.io._doom_fds.items()}
    regs = (int(vm.PC[0].round().item()), int(vm.AX[0].round().item()) & MASK,
            int(vm.SP[0].round().item()), int(vm.BP[0].round().item()),
            int(bool(vm.halted[0])))
    return _digest(regs, vm.mem.core[0].snapshot_nonzero(), bytes(vm.io.stdout),
                   vm.io._next_fd, fds)


def seed_from_reference(vm, ref, mem):
    """Checkpoint start: copy the reference state into the machine."""
    # open files: the machine's I/O boundary gets its OWN handle on the same
    # path at the same offset (the reference keeps its handle)
    for fd, f in ref.files.items():
        g = open(f.name, "rb")
        g.seek(f.tell())
        vm.io._doom_fds[fd] = g
    _set_regs(vm, ref.pc, ref.ax & MASK, ref.sp, ref.bp)
    if mem == "shim":
        vm.mem.bulk_load_pages(_ref_pages(ref))
    else:
        vm.mem._map[0].clear()
        vm.mem._map[0].update(ref.mem)
        vm.mem._dirty[0] = True
    vm.io._next_fd = ref.next_fd
    vm.io.stdout[:] = bytes(ref.stdout) if isinstance(vm.io.stdout, bytearray) \
        else list(ref.stdout)


def lockstep(vm, ref, tcode, src, *, mem, max_steps, max_wall, mem_check_every,
             log_every, json_path, meta, doom_steps0=0, tsteps0=0,
             stop_doom_step=0):
    """Run machine + reference in lockstep; returns the result dict."""
    res = dict(meta)
    res.update(ok=False, translated_steps_verified=0, doom_steps_verified=0,
               reads=[], parse_complete=None, divergence=None,
               mem_checks=0, mem_checks_equal=0)
    t0 = time.time()
    doom_steps = doom_steps0
    parse_bp = None
    n = 0
    last_mem = "none"

    def flush():
        res.update(translated_steps_verified=n,
                   doom_steps_verified=doom_steps - doom_steps0,
                   translated_step_abs=tsteps0 + n, doom_step_abs=doom_steps,
                   wall_s=round(time.time() - t0, 1),
                   verified_steps_per_s=round(n / max(1e-9, time.time() - t0), 1),
                   peak_rss_mib=round(resource.getrusage(
                       resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                   last_mem_check=last_mem)
        if json_path:
            tmp = json_path + ".tmp"
            json.dump(res, open(tmp, "w"), indent=1)
            os.replace(tmp, json_path)

    ntc = len(tcode)
    while n < max_steps:
        if bool(vm.halted[0]) or ref.halted:
            break
        if stop_doom_step and doom_steps >= stop_doom_step \
                and ref.pc < ntc and src[ref.pc] is not None:
            res["stopped"] = "doom-step boundary"
            break
        if max_wall and (n & 0x3FF) == 0 and time.time() - t0 > max_wall:
            res["stopped"] = "wall budget"
            break
        pc0 = ref.pc
        op0 = tcode[pc0][0]
        bp0 = ref.bp
        vm.io._cur_sp = int(vm.SP[0].round().item())
        vm.step()
        ref.step(None)
        n += 1
        if src[pc0] is not None:
            doom_steps += 1
        st_m = (int(vm.PC[0].round().item()),
                int(vm.AX[0].round().item()) & MASK,
                int(vm.SP[0].round().item()), int(vm.BP[0].round().item()),
                bool(vm.halted[0]))
        st_r = (ref.pc, ref.ax & MASK, ref.sp, ref.bp, bool(ref.halted))
        if st_m[:4] != st_r[:4] or (st_m[4] != st_r[4]):
            res["divergence"] = dict(
                translated_step=tsteps0 + n - 1, doom_src=src[pc0],
                op=list(tcode[pc0]), machine=list(st_m), reference=list(st_r))
            print(f"DIVERGENCE at translated step {tsteps0 + n - 1} "
                  f"(doom src {src[pc0]}, op {tcode[pc0]}):\n  machine  {st_m}\n"
                  f"  reference {st_r}", flush=True)
            n -= 1
            flush()
            return res
        if op0 == READ:
            if parse_bp is None:
                parse_bp = bp0
            res["reads"].append(dict(translated_step=tsteps0 + n - 1,
                                     doom_step=doom_steps, ret=st_r[1]))
            print(f"  READ #{len(res['reads'])} at translated step "
                  f"{tsteps0 + n - 1} (doom step {doom_steps}): {st_r[1]} bytes, "
                  f"machine AX == reference AX", flush=True)
        elif op0 == LEV and parse_bp is not None and bp0 == parse_bp \
                and res["parse_complete"] is None:
            res["parse_complete"] = dict(translated_step=tsteps0 + n - 1,
                                         doom_step=doom_steps)
            print(f"  PARSE COMPLETE: the frame that issued the first READ "
                  f"returned at translated step {tsteps0 + n - 1} "
                  f"(doom step {doom_steps})", flush=True)
            flush()
        if mem_check_every and n % mem_check_every == 0:
            eq, det = mem_equal(vm, ref, mem)
            so = bytes(vm.io.stdout) == bytes(ref.stdout)
            res["mem_checks"] += 1
            res["mem_checks_equal"] += int(eq and so)
            last_mem = f"step {tsteps0 + n}: mem {'==' if eq else '!='} ({det}); " \
                       f"stdout {'==' if so else '!='}"
            if not (eq and so):
                res["divergence"] = dict(translated_step=tsteps0 + n,
                                         kind="memory/stdout", detail=last_mem)
                print("MEMORY/STDOUT DIVERGENCE " + last_mem, flush=True)
                flush()
                return res
        if log_every and n % log_every == 0:
            r = n / max(1e-9, time.time() - t0)
            print(f"  step {tsteps0 + n} (doom {doom_steps}): {r:,.0f} verified "
                  f"steps/s; {last_mem}", flush=True)
            flush()

    eq, det = mem_equal(vm, ref, mem)
    so_m, so_r = bytes(vm.io.stdout), bytes(ref.stdout)
    res["final_memory_equal"] = eq
    res["final_memory_detail"] = det
    res["stdout_equal"] = so_m == so_r
    res["stdout_bytes"] = len(so_m)
    res["stdout_sha256"] = hashlib.sha256(so_m).hexdigest()[:16]
    res["halted"] = [bool(vm.halted[0]), bool(ref.halted)]
    if mem == "shim":
        core = vm.mem.core[0]
        res["cells"] = core.check_invariant()
        res["cell_invariant"] = "holds"
        res["shim_word_stores"] = core.n_word_stores
        res["shim_byte_stores"] = core.n_byte_stores
        res["shim_cell_refreshes"] = core.n_cell_refreshes
    res["ok"] = bool(eq and so_m == so_r and res["divergence"] is None)
    if mem == "shim":
        res["end_state_sha256_reference"] = ref_state_digest(ref)
        res["end_state_sha256_machine"] = machine_state_digest(vm)
        res["ok"] = bool(res["ok"] and res["end_state_sha256_reference"]
                         == res["end_state_sha256_machine"])
    flush()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000,
                    help="max translated (machine) steps to verify")
    ap.add_argument("--mem", choices=("shim", "slot"), default="shim")
    ap.add_argument("--compare-flat", action="store_true",
                    help="with --mem slot: NEGATIVE CONTROL — seed the unshimmed "
                         "machine from the value-per-slot replica but compare "
                         "its registers against the plain-bytes reference")
    ap.add_argument("--seed-doom-step", type=int, default=0)
    ap.add_argument("--stop-doom-step", type=int, default=0,
                    help="stop at this doom-step boundary (same boundary rule "
                         "as --seed-doom-step, so segments chain exactly)")
    ap.add_argument("--stack-base", type=lambda s: int(s, 0), default=ORACLE_STACK)
    ap.add_argument("--max-wall", type=float, default=0.0)
    ap.add_argument("--mem-check-every", type=int, default=100000)
    ap.add_argument("--log-every", type=int, default=20000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                    "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    args = ap.parse_args()
    torch.set_num_threads(1)

    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    tcode, src = translate_doom(code, argc_at)
    vm, ref = build(tcode, data, mem=args.mem, stack_base=args.stack_base)

    doom0 = t0steps = 0
    if args.seed_doom_step:
        ts = time.time()
        while doom0 < args.seed_doom_step or src[ref.pc] is None:
            if src[ref.pc] is not None:
                doom0 += 1
            ref.step(None)
            t0steps += 1
        seed_from_reference(vm, ref, args.mem)
        if args.compare_flat:
            assert args.mem == "slot"
            _S2, _F2, FlatM3 = bytecam.make_replicas()
            flat = FlatM3(tcode, bytes(data), stack_top=args.stack_base)
            for _ in range(t0steps):
                flat.step(None)
            assert (flat.pc, flat.ax, flat.sp, flat.bp) == \
                (ref.pc, ref.ax, ref.sp, ref.bp), "references disagree at seed"
            ref = flat
        print(f"CHECKPOINT START: reference alone ran {doom0} doom steps "
              f"({t0steps} translated) in {time.time() - ts:.0f}s; machine seeded "
              f"from it (pc={ref.pc} sp={ref.sp:#x} bp={ref.bp:#x}, "
              f"stdout {len(ref.stdout)}B)", flush=True)

    seed_sha = (ref_state_digest(ref)
                if args.mem == "shim" and not args.compare_flat else None)
    if seed_sha is not None:
        assert machine_state_digest(vm) == seed_sha, \
            "machine start state != reference start state"
    meta = dict(
        seed_state_sha256_reference=seed_sha,
        stop_doom_step=args.stop_doom_step,
        machine="hf_release/c4-vm-minflop Fp64WholeFullISAVM (B=1, CPU, fp64)",
        memory=("byte-coherent CAM view shim (DRIVER-SIDE, bytecam.py)"
                if args.mem == "shim" else "package value-per-slot CAM (unshimmed)"),
        reference=("bytecam.FlatM3 (plain bytes)" if args.mem == "shim"
                   else "m3 MachineABIReplica (value-per-slot)"),
        compared_each_step="PC, AX, SP, BP, halt",
        stack_base=hex(args.stack_base), torch_threads=torch.get_num_threads(),
        checkpoint_start=bool(args.seed_doom_step),
        seed_doom_step=doom0, seed_translated_step=t0steps,
        translated_instructions=len(tcode), doom_instructions=len(code),
        start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if args.compare_flat:
        meta["reference"] = "bytecam.FlatM3 (plain bytes) — NEGATIVE CONTROL"
    res = lockstep(vm, ref, tcode, src,
                   mem=("slot-vs-flat" if args.compare_flat else args.mem),
                   max_steps=args.steps,
                   max_wall=args.max_wall, mem_check_every=args.mem_check_every,
                   log_every=args.log_every, json_path=args.json, meta=meta,
                   doom_steps0=doom0, tsteps0=t0steps,
                   stop_doom_step=args.stop_doom_step)
    print(json.dumps({k: v for k, v in res.items() if k != "reads"}, indent=1))
    print(("OK" if res["ok"] else "FAIL") + f": {res['translated_steps_verified']} "
          f"translated steps verified ({res['doom_steps_verified']} doom), "
          f"{res.get('verified_steps_per_s')} steps/s")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
