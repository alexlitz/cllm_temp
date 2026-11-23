#!/usr/bin/env python3
"""run_loop.py — a min-param MACHINE on the looping Doom image, in lockstep with
the plain-bytes reference, with memory size and RSS recorded against step count.

  --machine fp64      shipped hf_release/c4-vm-minflop + byte-coherent CAM shim
  --machine fp32      shipped c4-vm-minflop-fp32 + the same shim
  --machine bytecell  fp64 machine + designed byte-row memory cell (no shim)

Start: ``--seed-ckpt FILE`` (a reference checkpoint written by ref_frames.py; a
CHECKPOINT START — the machine did not execute the prefix) or from step 0.
Stop: ``--stop-doom-step N`` (segment boundary), ``--frames K`` (after K frame
newlines), ``--steps``, or ``--max-wall`` seconds.

Compared at EVERY translated step: PC, AX, SP, BP, halt.  Every
``--mem-check-every`` steps and at the end: all memory bytes, the stdout buffer
and the host state (pending input, frames, drained-stream hash).  Each frame
the machine prints is hashed from the MACHINE's stdout and compared with the
reference's frame and with the committed c4vm32 reference json.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import common as C

sys.path.insert(0, C.DM)
from translate_signed import translate_doom_signed as translate_doom  # noqa: E402
import ref_frames as RF  # noqa: E402


def digest(regs, halted, pages, stdout, next_fd, fds, host):
    h = hashlib.sha256()
    h.update(repr((tuple(int(x) for x in regs), bool(halted))).encode())
    for k in sorted(pages):
        h.update(k.to_bytes(4, "little"))
        h.update(pages[k])
    h.update(b"|stdout|" + bytes(stdout))
    h.update(repr((int(next_fd), sorted(fds.items()))).encode())
    h.update(host.digest_bytes())
    return h.hexdigest()


def ref_digest(ref):
    fds = {fd: (os.path.basename(f.name), f.tell()) for fd, f in ref.files.items()}
    return digest((ref.pc, ref.ax & C.MASK, ref.sp, ref.bp), ref.halted,
                  ref.flat.snapshot_nonzero(), ref.stdout, ref.next_fd, fds, ref.host)


def machine_digest(vm, adapter):
    fds = {fd: (os.path.basename(f.name), f.tell())
           for fd, f in vm.io._doom_fds.items()}
    return digest(adapter.regs(vm), bool(vm.halted[0]),
                  vm.mem.core[0].snapshot_nonzero(), vm.io.stdout,
                  vm.io._next_fd, fds, vm.io._host)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", choices=("fp64", "fp32", "bytecell"), default="fp64")
    ap.add_argument("--seed-ckpt", default=None)
    ap.add_argument("--seed-doom-step", type=int, default=0,
                    help="after loading --seed-ckpt, let the reference alone "
                         "run on to this doom step before seeding the machine")
    ap.add_argument("--stop-doom-step", type=int, default=0)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10 ** 12)
    ap.add_argument("--max-wall", type=float, default=0)
    ap.add_argument("--mem-check-every", type=int, default=100000)
    ap.add_argument("--sample-every", type=int, default=20000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--img", default=C.IMG)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    os.chdir(C.WAD_DIR)
    code, data, argc_at, hdr = C.load_c4img(a.img)
    tcode, src = translate_doom(code, argc_at)
    vm, ref, adapter = C.build(tcode, data, a.machine, hdr["stack_top"])
    want = {f["frame"]: f["sha256"] for f in json.load(open(C.REF_JSON))["frames"]}

    t = doom = 0
    ts = time.time()
    if a.seed_ckpt:
        t, doom = RF.load_ref_checkpoint(ref, pickle.load(open(a.seed_ckpt, "rb")))
    while doom < a.seed_doom_step or (a.seed_doom_step and src[ref.pc] is None):
        if src[ref.pc] is not None:
            doom += 1
        ref.step(None)
        t += 1
    seeded = bool(a.seed_ckpt or a.seed_doom_step)
    if seeded:
        import run_machine_bc as RMB
        RMB.seed_from_reference(vm, ref, "shim")
        vm.io._host.load_state(ref.host.state())
    seed_sha = ref_digest(ref)
    assert machine_digest(vm, adapter) == seed_sha, "machine start != reference start"
    t_seed, doom_seed = t, doom
    print(f"START {a.machine}: translated step {t:,} (doom {doom:,}), frames so far "
          f"{ref.host.frames}, checkpoint_start={seeded}, prefix {time.time()-ts:.0f}s, "
          f"seed digest {seed_sha[:16]}", flush=True)

    res = dict(
        machine=adapter.name + {"fp64": " + byte-coherent CAM shim (driver-side)",
                                "fp32": " + byte-coherent CAM shim (driver-side)",
                                "bytecell": " with bytecell.ByteRowMemory (designed "
                                            "byte cell variant), no shim"}[a.machine],
        image=hdr, reference="plain-bytes machine-ABI reference (bytecam.FlatM3 + "
        "interactive host rules)", compared_each_step="PC, AX, SP, BP, halt",
        checkpoint_start=seeded, seed_translated_step=t_seed, seed_doom_step=doom_seed,
        seed_frames_done=ref.host.frames, seed_state_sha256=seed_sha,
        stop_doom_step=a.stop_doom_step, torch_threads=1, pid=os.getpid(),
        start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ok=False, divergence=None, frames=[], stdin_reads=[], samples=[],
        mem_checks=0, mem_checks_equal=0)
    mframes = []
    vm.io._host.on_frame = lambda k, sha: mframes.append((k, sha))
    rframes = []
    ref.host.on_frame = lambda k, sha: rframes.append((k, sha))
    ev = dict(n=0)
    ref.host.on_read = lambda n: res["stdin_reads"].append(
        dict(translated_step=t_seed + ev["n"], nbytes=n,
             frames_done=ref.host.frames))
    t0 = time.time()
    n = 0
    ntc = len(tcode)
    regs = adapter.regs

    def sample():
        res["samples"].append(dict(
            translated_step=t_seed + n, doom_step=doom, wall_s=round(time.time() - t0, 1),
            memory_rows=C.memory_cells(vm, a.machine), rss_mib=round(C.rss_mib(), 1),
            stdout_buffer_bytes=len(vm.io.stdout),
            ref_touched_pages=len(ref.flat.pages), frames=vm.io._host.frames))

    def full_check():
        eq = vm.mem.core[0].snapshot_nonzero() == ref.flat.snapshot_nonzero()
        so = bytes(vm.io.stdout) == bytes(ref.stdout)
        hs = vm.io._host.digest_bytes() == ref.host.digest_bytes()
        res["mem_checks"] += 1
        res["mem_checks_equal"] += int(eq and so and hs)
        return eq and so and hs, f"memory {'==' if eq else '!='}, stdout " \
            f"{'==' if so else '!='}, host {'==' if hs else '!='}"

    def flush(final=False):
        res.update(translated_steps_verified=n, doom_steps_verified=doom - doom_seed,
                   translated_step_abs=t_seed + n, doom_step_abs=doom,
                   wall_s=round(time.time() - t0, 1),
                   verified_steps_per_s=round(n / max(1e-9, time.time() - t0), 1),
                   updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if a.json:
            json.dump(res, open(a.json + ".tmp", "w"), indent=1)
            os.replace(a.json + ".tmp", a.json)

    sample()
    while n < a.steps:
        if bool(vm.halted[0]) or ref.halted:
            res["stopped"] = "halt"
            break
        if a.stop_doom_step and doom >= a.stop_doom_step and src[ref.pc] is not None:
            res["stopped"] = "doom-step boundary"
            break
        if a.frames and len(mframes) >= a.frames:
            res["stopped"] = "frame count"
            break
        if a.max_wall and (n & 0x3FF) == 0 and time.time() - t0 > a.max_wall:
            res["stopped"] = "wall budget"
            break
        pc0 = ref.pc
        ev["n"] = n
        vm.io._cur_sp = regs(vm)[2]
        vm.step()
        ref.step(None)
        n += 1
        if src[pc0] is not None:
            doom += 1
        st_m = regs(vm) + (bool(vm.halted[0]),)
        st_r = (ref.pc, ref.ax & C.MASK, ref.sp, ref.bp, bool(ref.halted))
        if st_m != st_r:
            res["divergence"] = dict(translated_step=t_seed + n - 1, op=list(tcode[pc0]),
                                     machine=list(st_m), reference=list(st_r))
            print("DIVERGENCE", res["divergence"], flush=True)
            n -= 1
            break
        if len(mframes) + len(rframes) > 2 * len(res["frames"]):
            if len(mframes) != len(rframes):
                res["divergence"] = dict(translated_step=t_seed + n - 1,
                                         kind="frame event on one side only")
                break
            k, sha = mframes[-1]
            row = dict(frame=k, translated_step_newline=t_seed + n - 1,
                       doom_step=doom, machine_sha256=sha,
                       reference_sha256=rframes[-1][1],
                       committed_c4vm32_sha256=want.get(k),
                       machine_equals_reference=sha == rframes[-1][1],
                       machine_equals_committed=(sha == want[k]) if k in want else None,
                       wall_s=round(time.time() - t0, 1))
            res["frames"].append(row)
            print("FRAME", row, flush=True)
            sample()
            if not row["machine_equals_reference"]:
                res["divergence"] = dict(kind="frame sha", frame=k)
                break
            flush()
        if n % a.sample_every == 0:
            sample()
        if n % a.mem_check_every == 0:
            ok, det = full_check()
            print(f"  step {t_seed + n:,} (doom {doom:,}): "
                  f"{n / (time.time() - t0):,.0f} verified steps/s; {det}; rows "
                  f"{res['samples'][-1]['memory_rows']:,} rss "
                  f"{res['samples'][-1]['rss_mib']} MiB", flush=True)
            if not ok:
                res["divergence"] = dict(translated_step=t_seed + n, kind=det)
                break
            flush()
    sample()
    ok, det = full_check()
    res["final_check"] = det
    res["halted"] = [bool(vm.halted[0]), bool(ref.halted)]
    res["end_state_sha256_reference"] = ref_digest(ref)
    res["end_state_sha256_machine"] = machine_digest(vm, adapter)
    res["end_frames_done"] = vm.io._host.frames
    res["drained_stdout_bytes"] = vm.io._host.drained
    res["peak_rss_mib"] = round(__import__("resource").getrusage(0).ru_maxrss / 1024, 1)
    res["ok"] = bool(ok and res["divergence"] is None and
                     res["end_state_sha256_reference"] == res["end_state_sha256_machine"])
    flush()
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("samples", "stdin_reads", "image")}, indent=1))
    print(("OK" if res["ok"] else "FAIL") + f": {n:,} translated steps verified "
          f"({res['verified_steps_per_s']} steps/s), stopped: {res.get('stopped')}")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
