"""Native frame-protocol reference (frref.c) behind the doom_frames.Ref / doom_run.RefStream
interfaces.  *[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md

The C side executes every non-request instruction and writes the frame tokens; requests stop the
C loop and are run by the SAME Python tool objects as the Python reference (DoomTool /
E1M1Tool), on a Mem-compatible view of the C memory.  state()/load() use Ref.state()'s format,
so checkpoints are interchangeable with the Python reference.  Gated against doom_frames.Ref
(token stream sha256 over a long prefix; full title stdout) -- see `python -m ... frref --gate`.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

from . import codec as C
from . import doom_frames as D

HERE = Path(__file__).resolve().parent
SRC = HERE / "frref.c"
F = C.FRAME
ST_FULL, ST_REQ, ST_HALT, ST_ERR = 0, 1, 2, 3
ERRS = {1: "Doom code touches the reserved I/O region", 2: "shift count >= 32", 3: "pc out of code",
        4: "unsupported opcode", 5: "putchar buffer full"}


class St(ct.Structure):
    _fields_ = [("pc", ct.c_uint32), ("ax", ct.c_uint32), ("sp", ct.c_uint32), ("bp", ct.c_uint32),
                ("steps", ct.c_int64), ("n_input", ct.c_int64),
                ("halted", ct.c_int32), ("guard", ct.c_int32),
                ("guard_lo", ct.c_uint32), ("cur_addr", ct.c_uint32),
                ("stub_start", ct.c_int64),
                ("mem", ct.c_void_p), ("dirty", ct.c_void_p),
                ("op", ct.c_void_p), ("imm", ct.c_void_p), ("n_code", ct.c_int64),
                ("outb", ct.c_void_p), ("outb_n", ct.c_int64), ("outb_cap", ct.c_int64),
                ("err", ct.c_int32), ("err_pc", ct.c_int32),
                ("L_REG", ct.c_int32 * 5), ("L_MST", ct.c_int32), ("L_MNP", ct.c_int32),
                ("L_END", ct.c_int32), ("L_THEND", ct.c_int32), ("L_THSTART", ct.c_int32),
                ("L_TOOL", ct.c_int32), ("L_HALT", ct.c_int32)]


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        h = hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
        d = Path(os.environ.get("FRREF_CACHE", Path.home() / ".cache" / "c4_frref"))
        d.mkdir(parents=True, exist_ok=True)
        so = d / f"frref_{h}.so"
        if not so.exists():
            tmp = so.with_suffix(".tmp.so")
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-static-libgcc", "-o", str(tmp), str(SRC)])
            os.replace(tmp, so)
        L = ct.CDLL(str(so))
        L.frref_map.restype = ct.c_void_p
        L.frref_unmap.argtypes = [ct.c_void_p]
        L.frref_clear.argtypes = [ct.c_void_p]
        L.frref_run.argtypes = [ct.POINTER(St), ct.c_void_p, ct.c_int64, ct.POINTER(ct.c_int64)]
        L.frref_run.restype = ct.c_int
        L.frref_finish_req.argtypes = [ct.POINTER(St), ct.c_void_p]
        L.frref_mark.argtypes = [ct.POINTER(St), ct.c_uint32, ct.c_uint32]
        _LIB = L
    return _LIB


class FlatMem:
    """doom_frames.Mem's interface over the C memory (what the tools and the lanes use)."""

    def __init__(self, fr: "FastRef"):
        self.fr = fr

    @property
    def m(self):
        return self.fr.memv

    def rb(self, a):
        return int(self.m[a & D.M32])

    def wb(self, a, b):
        a &= D.M32
        self.m[a] = b & 255
        self.fr.dirty[a >> 16] = 1

    def rw(self, a):
        a &= D.M32
        if a <= 0xFFFFFFFC:
            return int.from_bytes(self.m[a:a + 4].tobytes(), "little")
        return self.rb(a) | (self.rb(a + 1) << 8) | (self.rb(a + 2) << 16) | (self.rb(a + 3) << 24)

    def ww(self, a, v):
        for j in range(4):
            self.wb(a + j, v >> (8 * j))

    def write(self, a, data: bytes):
        a &= D.M32
        if not data:
            return
        assert a + len(data) <= 1 << 32
        self.m[a:a + len(data)] = np.frombuffer(bytes(data), np.uint8)
        lib().frref_mark(ct.byref(self.fr.s), a, len(data))

    def cstr(self, a, limit=1 << 16):
        a &= D.M32
        seg = self.m[a:min(a + limit, 1 << 32)]
        z = np.nonzero(seg == 0)[0]
        return seg[:z[0] if len(z) else len(seg)].tobytes()

    @property
    def pages(self):
        return {int(k): bytearray(self.m[k << 16:(k + 1) << 16].tobytes())
                for k in np.nonzero(self.fr.dirty)[0]}

    @pages.setter
    def pages(self, pages):
        self.fr._clear()
        for k, p in pages.items():
            self.m[k << 16:(k + 1) << 16] = np.frombuffer(bytes(p), np.uint8)
            self.fr.dirty[k] = 1


class FastRef:
    """doom_frames.Ref in C (same constructor arguments as doom_frames.make_ref's result)."""

    def __init__(self, prog, tool: D.DoomTool, guard=True, putchar_cap=1 << 24):
        L = lib()
        self.prog = prog
        self.code = prog["code"]
        self.ops = np.ascontiguousarray([i.op for i in self.code], np.int32)
        self.imms = np.ascontiguousarray([i.imm for i in self.code], np.int64)
        p = L.frref_map()
        assert p, "mmap failed"
        self._map = p
        self.memv = np.ctypeslib.as_array(ct.cast(p, ct.POINTER(ct.c_uint8)), shape=((1 << 32) + 8,))
        self.dirty = np.zeros(65536, np.uint8)
        self.outb = np.zeros(putchar_cap, np.uint8)
        s = self.s = St()
        s.mem, s.dirty = p, self.dirty.ctypes.data
        s.op, s.imm, s.n_code = self.ops.ctypes.data, self.imms.ctypes.data, len(self.code)
        s.outb, s.outb_cap = self.outb.ctypes.data, putchar_cap
        s.guard = int(guard)
        s.guard_lo = min(0x00C00000, prog.get("cur", D.CUR_ADDR))
        s.cur_addr = prog.get("cur", D.CUR_ADDR)
        s.stub_start = min(prog["stubs"].values())
        for j, r in enumerate(("PC", "AX", "SP", "BP", "STK")):
            s.L_REG[j] = C.L_REG[r]
        s.L_MST, s.L_MNP, s.L_END = C.L_MST, C.L_MNP, C.L_END
        s.L_THEND, s.L_THSTART, s.L_TOOL, s.L_HALT = C.L_THEND, C.L_THSTART, C.L_TOOL, C.L_HALT
        self.mem = FlatMem(self)
        self.tool = tool
        tool.slot = prog.get("slot", 8)
        self.n_req = 0
        self._clear()
        self.mem.write(C.IN_BASE, bytes(prog["data"]))
        s.n_input = len(prog["data"])
        s.pc = s.ax = 0
        s.sp = s.bp = D.STACK_TOP
        s.halted = 0
        s.steps = 0

    def __del__(self):
        try:
            lib().frref_unmap(self._map)
        except Exception:
            pass

    def _clear(self):
        lib().frref_clear(self._map)
        self.dirty[:] = 0

    # ---- Ref-compatible attributes
    pc = property(lambda self: self.s.pc)
    ax = property(lambda self: self.s.ax)
    sp = property(lambda self: self.s.sp)
    bp = property(lambda self: self.s.bp)
    steps = property(lambda self: self.s.steps)
    n_input = property(lambda self: self.s.n_input)
    halted = property(lambda self: bool(self.s.halted))

    @property
    def stdout(self):
        return self.tool.stdout

    def drain(self):
        n = self.s.outb_n
        if n:
            self.tool.stdout += self.outb[:n].tobytes()
            self.s.outb_n = 0

    def state(self):
        self.drain()
        s = self.s
        # Mem.pages only holds pages that were written; the Python Ref data rows are written
        # byte-wise for non-zero bytes only, so an all-zero written page is still a page there
        # only if something wrote it -- the digest/loaders ignore all-zero pages either way.
        return dict(pc=s.pc, ax=s.ax, sp=s.sp, bp=s.bp, halted=bool(s.halted), steps=s.steps,
                    n_input=s.n_input, n_req=self.n_req,
                    pages={k: bytes(p) for k, p in self.mem.pages.items()},
                    tool=self.tool.state())

    def load(self, st):
        s = self.s
        s.pc, s.ax, s.sp, s.bp = st["pc"], st["ax"], st["sp"], st["bp"]
        s.halted, s.steps, s.n_input = int(st["halted"]), st["steps"], st["n_input"]
        self.n_req = st["n_req"]
        self.mem.pages = st["pages"]
        self.tool.load(st["tool"])
        s.outb_n = 0

    def _req(self, out):
        """run the request at pc (tool on this memory), deliver, write the request frame."""
        self.drain()
        s = self.s
        op, imm = self.code[s.pc]
        add = self.tool.handle(op, imm, s.sp, self.mem)
        cur = s.cur_addr
        if C.STDIN_BASE + s.n_input + len(add) > cur >= C.STDIN_BASE + s.n_input:
            raise AssertionError("delivered input rows reach the stubs' cursor word")
        self.mem.write(C.STDIN_BASE + s.n_input, add)
        s.n_input += len(add)
        self.n_req += 1
        lib().frref_finish_req(ct.byref(s), out.ctypes.data)
        return add

    def run(self, max_frames, out=None):
        """up to max_frames steps -> (tokens np.uint16, events [(token index of TOOL_CALL in the
        returned array, delivered bytes)], halted).  Stops after a request frame."""
        if out is None or len(out) < 35 * max_frames + 1:
            out = np.empty(35 * max_frames + 1, np.uint16)
        n = ct.c_int64(0)
        st = lib().frref_run(ct.byref(self.s), out.ctypes.data, max_frames, ct.byref(n))
        k = n.value
        evs = []
        if st == ST_ERR:
            self.drain()
            raise AssertionError(f"frref: {ERRS.get(self.s.err)} at pc {self.s.err_pc} (step {self.s.steps})")
        if st == ST_REQ and k // 35 < max_frames:
            add = self._req(out[k:k + 35])
            k += 35
            evs.append((k - 1, add))
        self.drain()
        return out[:k], evs, st == ST_HALT

    def step(self):
        """doom_frames.Ref.step() semantics (one frame + event), for seeding code."""
        out = np.empty(36, np.uint16)
        if self.s.halted:
            raise AssertionError("halted")
        before = self.s.outb_n
        toks, evs, halted = self.run(1, out)
        f = [int(x) for x in toks[:35]]
        ev = None
        if evs:
            ev = ("req", evs[0][1])
        elif f[25] == C.L_THEND:
            ev = ("out", f[26])
        if halted:
            ev = ("halt",)
        return f, ev


class FastStream:
    """doom_run.RefStream over FastRef: token index -> local id, events {TOOL_CALL index: bytes}."""

    def __init__(self, ref: FastRef, block=1 << 16):
        self.ref = ref
        self.buf = np.zeros(0, np.uint16)
        self.base = 0
        self.done = False
        self.events = {}
        self.block = block
        self._out = np.empty(35 * block + 1, np.uint16)

    def ensure(self, upto):
        parts = []
        have = self.base + len(self.buf)
        while not self.done and have < upto:
            want = max(1, min(self.block, (upto - have + 34) // 35))
            toks, evs, halted = self.ref.run(want, self._out)
            for i, add in evs:
                self.events[have + i] = add
            parts.append(toks.copy())
            have += len(toks)
            if halted:
                self.done = True
        if parts:
            self.buf = np.concatenate([self.buf] + parts)

    def tok(self, pos):
        self.ensure(pos + 1)
        k = pos - self.base
        return int(self.buf[k]) if 0 <= k < len(self.buf) else None

    def __call__(self, pos, n):
        self.ensure(pos + n)
        k = pos - self.base
        return self.buf[k:k + n]

    def drop(self, upto):
        k = upto - self.base
        if k > 1 << 16:
            self.buf = self.buf[k:].copy()
            self.base = upto
            for p in [p for p in self.events if p < upto - F]:
                del self.events[p]

    def state(self):
        return dict(ref=self.ref.state(), buf=self.buf.copy(), base=self.base, done=self.done,
                    events=dict(self.events))

    def load(self, st):
        self.ref.load(st["ref"])
        self.buf = np.asarray(st["buf"], np.uint16)
        self.base, self.done = st["base"], st["done"]
        self.events = dict(st["events"])


def make_fast_ref(prog, tool):
    return FastRef(prog, tool)


def gate_title(steps=20_000_000, log=print):
    """FastRef == doom_frames.Ref, token for token (sha256 of the stream) over the first `steps`
    steps of the title program, then FastRef alone to HALT: stdout == c4vm32's."""
    import json
    import time
    from .doom_run import RefStream
    prog = D.load_program()
    wad = D.read_wad()
    out = {}
    t = time.time()
    a = RefStream(D.make_ref(prog, wad))
    h1 = hashlib.sha256()
    n, blk = 0, 35 * 100_000
    while n < 35 * steps:
        x = a(n, blk)
        h1.update(np.asarray(x, np.uint16).tobytes())
        n += len(x)
        a.drop(n)
    out["python_s"] = round(time.time() - t, 1)
    t = time.time()
    fr = FastRef(prog, D.DoomTool(wad))
    b = FastStream(fr)
    h2 = hashlib.sha256()
    m = 0
    while m < n:
        x = b(m, min(blk, n - m))
        h2.update(x.tobytes())
        m += len(x)
        b.drop(m)
    out["fast_s"] = round(time.time() - t, 1)
    out.update(tokens=n, python_sha=h1.hexdigest(), fast_sha=h2.hexdigest(), equal=h1.digest() == h2.digest(),
               python_state_digest=a.ref.mem.digest(), fast_state_digest=_digest(fr),
               regs_equal=(a.ref.pc, a.ref.ax, a.ref.sp, a.ref.bp, a.ref.steps, a.ref.n_input) ==
               (fr.pc, fr.ax, fr.sp, fr.bp, fr.steps, fr.n_input))
    log(json.dumps(out))
    t = time.time()
    while not b.done:
        x = b(m, blk)
        m += len(x)
        b.drop(m)
    so = bytes(fr.stdout)
    out.update(halt_steps=fr.steps, halt_tokens=m, stdout_sha256=hashlib.sha256(so).hexdigest(),
               title_line_sha256=D.title_line_sha(so), to_halt_s=round(time.time() - t, 1))
    out["stdout_matches_c4vm32"] = out["stdout_sha256"].startswith(D.TITLE_STDOUT_SHA16)
    out["title_matches"] = (out["title_line_sha256"] or "").startswith(D.TITLE_LINE_SHA8)
    log(json.dumps(out))
    return out


def _digest(fr):
    m = D.Mem()
    m.pages = fr.mem.pages
    return m.digest()


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = gate_title(a.steps)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
