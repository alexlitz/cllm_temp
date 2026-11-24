#!/usr/bin/env python3
"""gate_compaction.py — is collapsing the memory write-log state-preserving?

The machines' memory is, as designed, an append-only (address, value) log read
by "latest matching row wins, 0 if none" (``vm_runtime.DirectCAMMemory`` keeps
that log literally: one entry per step).  The SHIPPED runtimes do not keep the
log: ``SortedWholeCAMMemory`` (fp64) and ``HalfLimbCAMMemory`` (fp32) keep one
row per address ever written.  This gate runs the real machine on the looping
Doom image and, at EVERY memory read the machine performs, evaluates three
stores and requires the same word from all of them:

  A. the full append-only log (every store since step 0, never pruned), read by
     scanning for the last row whose address equals the query;
  B. the shipped runtime's collapsed table (what the machine actually used);
  C. a log that is COMPACTED every ``--compact-every`` appended rows: only the
     last row per address is kept, and rows whose value is 0 are dropped (an
     absent address reads 0), then appending continues.

It records the row counts of A, B and C against step count.  The machine here
is the unmodified package class with its own memory (no shim), running the
first ``--steps`` translated steps of the image; no reference VM is involved —
the comparison is between memory representations inside one execution.

    PYTHONHASHSEED=0 python gate_compaction.py --machine fp64 --steps 60000 \
        --json results/gate_compaction_fp64.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import common as C

sys.path.insert(0, C.DM)
from translate_signed import translate_doom_signed  # noqa: E402

M = C.MASK


class Audit:
    def __init__(self, initial, compact_every):
        self.cap = 1 << 16
        self.a = np.zeros(self.cap, dtype=np.int64)       # A: full log
        self.v = np.zeros(self.cap, dtype=np.int64)
        self.n = 0
        self.ca = []                                      # C: compacted log
        self.cv = []
        self.compact_every = compact_every
        self.since = 0
        self.compactions = 0
        self.reads = self.mism = 0
        self.rows_dropped = 0
        for k, val in initial:
            self.append(k, val)

    def append(self, addr, val):
        if self.n == self.cap:
            self.cap *= 2
            self.a = np.resize(self.a, self.cap)
            self.v = np.resize(self.v, self.cap)
        self.a[self.n] = addr
        self.v[self.n] = val
        self.n += 1
        self.ca.append(addr)
        self.cv.append(val)
        self.since += 1
        if self.since >= self.compact_every:
            self.compact()

    def compact(self):
        last = {}
        for i, k in enumerate(self.ca):
            last[k] = i
        keep = sorted(i for k, i in last.items() if self.cv[i] != 0)
        self.rows_dropped += len(self.ca) - len(keep)
        self.ca = [self.ca[i] for i in keep]
        self.cv = [self.cv[i] for i in keep]
        self.since = 0
        self.compactions += 1

    def check(self, addr, got):
        self.reads += 1
        hit = np.flatnonzero(self.a[:self.n] == addr)
        full = int(self.v[hit[-1]]) if hit.size else 0
        comp = 0
        for i in range(len(self.ca) - 1, -1, -1):
            if self.ca[i] == addr:
                comp = self.cv[i]
                break
        if not (full == got == comp):
            self.mism += 1
            if self.mism <= 3:
                print(f"MISMATCH addr {addr:#x}: full-log {full:#x} runtime {got:#x} "
                      f"compacted {comp:#x}", flush=True)


def wrap_fp64(vm, compact_every):
    mem = vm.mem
    aud = Audit(sorted(mem._map[0].items()), compact_every)
    w0, r0 = mem.write, mem.read

    def write(addr, val, active):
        if bool(active[0] > 0.5):
            aud.append(int(addr[0].round().item()) & M, int(val[0].round().item()) & M)
        return w0(addr, val, active)

    def read(q):
        out = r0(q)
        aud.check(int(q[0].round().item()) & M, int(out[0].round().item()) & M)
        return out
    mem.write, mem.read = write, read
    return aud, (lambda: len(mem._map[0]))


def wrap_fp32(vm, compact_every):
    mem = vm.mem
    init = [(k, (int(h) << 16) | int(l)) for k, h, l in
            zip(mem._srt_key[0], mem._srt_vhi[0], mem._srt_vlo[0])]
    aud = Audit(init, compact_every)
    w0, r0 = mem.write, mem.read

    def j(hi, lo):
        return ((int(hi[0].round().item()) << 16) | (int(lo[0].round().item()) & 0xFFFF)) & M

    def write(ahi, alo, vhi, vlo, active):
        if bool(active[0] > 0.5):
            aud.append(j(ahi, alo), j(vhi, vlo))
        return w0(ahi, alo, vhi, vlo, active)

    def read(qhi, qlo):
        ohi, olo = r0(qhi, qlo)
        aud.check(j(qhi, qlo), j(ohi, olo))
        return ohi, olo
    mem.write, mem.read = write, read
    return aud, (lambda: len(mem._srt_key[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", choices=("fp64", "fp32"), default="fp64")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--compact-every", type=int, default=2000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    import run_machine_bc as RMB
    os.chdir(C.WAD_DIR)
    code, data, argc_at, hdr = C.load_c4img()
    tcode, _src = translate_doom_signed(code, argc_at)
    adapter = RMB.use_machine(a.machine)
    instrs = [adapter.CIS.Instr(int(op), int(imm) & M) for op, imm in tcode]
    vm, io_cls = adapter.make(instrs, data, "slot")          # UNSHIMMED package machine
    old = vm.io
    new = io_cls.__new__(io_cls)
    new.__dict__.update(old.__dict__)
    new._doom_fds = {}
    new._next_fd = 3
    vm.io = new
    adapter.set_regs(vm, 0, 0, hdr["stack_top"], hdr["stack_top"])
    aud, table_rows = (wrap_fp64 if a.machine == "fp64" else wrap_fp32)(vm, a.compact_every)
    initial_rows = aud.n
    curve = []
    t0 = time.time()
    n = 0
    every = max(1, a.steps // 20)
    while n < a.steps and not bool(vm.halted[0]):
        vm.io._cur_sp = adapter.regs(vm)[2]
        vm.step()
        n += 1
        if n % every == 0:
            curve.append(dict(step=n, full_log_rows=aud.n, runtime_table_rows=table_rows(),
                              compacted_log_rows=len(aud.ca), reads_checked=aud.reads))
            print(curve[-1], flush=True)
    res = dict(machine=adapter.name + " (own memory, no shim)", image_sha256=hdr["sha256"],
               steps=n, initial_data_rows=initial_rows, stores=aud.n - initial_rows,
               reads_checked=aud.reads, mismatches=aud.mism,
               compact_every_rows=a.compact_every, compactions=aud.compactions,
               rows_dropped_by_compaction=aud.rows_dropped,
               final=dict(full_log_rows=aud.n, runtime_table_rows=table_rows(),
                          compacted_log_rows=len(aud.ca)),
               curve=curve, wall_s=round(time.time() - t0, 1),
               ok=bool(aud.mism == 0 and aud.reads > 0 and aud.compactions > 0))
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
