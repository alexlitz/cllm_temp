"""The fast draft (round 8, opt-in NS_DRAFT_FAST=1): fast pass + parallel expanders (fastdraft.c, gen_fastpass.py).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.21

Drop-in for draft_proc.DraftProc (same parent interface, same chunks, same requests, same tokens):

  * the FAST PASS (one thread of the drafter process) runs the frame program on the reference's flat memory with no
    per-step output -- the generated block-compiled mirror (gen_fastpass.py) plus frref.c's stepper for the steps the
    mirror leaves -- and publishes ROUNDS (start registers + the round's store log) every NS_FD_ROUND steps and at every
    request; requests run the same tool objects on the same memory (PRTF through a native printf when it can, else the
    python one);
  * EXPANDERS (NS_FD_WORKERS threads, C) each keep their own copy of the memory: the owner of round r re-runs it from
    its checkpoint and writes its per-step output straight into the chunk's shared-memory slot; every other expander
    replays r's store log;
  * output: NS_FD_MODE=tokens -- the 35 frame tokens (the slot is DraftProc's: [prev, full[0..t]]);
    NS_FD_MODE=records -- 32-byte records (fastdraft.c `Rec`) that the GPU expands to the same tokens (cuda/fdx.cu),
    used by fast_verify4.

The draft stays untrusted: every token the network is fed is compared with its prediction (fast_verify3 on the host,
fast_verify4 on the device), and every request answer is recomputed by the host's own tool.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import multiprocessing as mp
import os
import queue
import subprocess
import time
from pathlib import Path

import numpy as np

from . import codec as C
from . import doom_frames as D

F = C.FRAME
HERE = Path(__file__).resolve().parent
SRC = HERE / "fastdraft.c"
REC = 32
IDS = np.asarray([C.L_REG[r] for r in C.REGS] + [C.L_MST, C.L_MNP, C.L_END, C.L_THEND, C.L_THSTART, C.L_TOOL,
                                                     C.L_HALT], np.int32)
FD_FULL, FD_REQ, FD_HALT, FD_ERR = 0, 1, 2, 3
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        h = hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
        d = Path(os.environ.get("FRREF_CACHE", Path.home() / ".cache" / "c4_frref"))
        d.mkdir(parents=True, exist_ok=True)
        so = d / f"fastdraft_{h}.so"
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}.tmp.so")
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-static-libgcc", "-o", str(tmp), str(SRC),
                                   "-lpthread"])
            os.replace(tmp, so)
        L = ct.CDLL(str(so))
        P, I64, I32 = ct.c_void_p, ct.c_int64, ct.c_int32
        L.fd_create.restype = P
        L.fd_create.argtypes = [P, P, ct.c_int, I64, ct.c_int, I64, P, ct.c_int]
        L.fd_run.argtypes = [P, I64]
        L.fd_run.restype = ct.c_int
        L.fd_req_done.argtypes = [P, ct.c_uint32, ct.c_uint32]
        L.fd_req_flush.argtypes = [P]                 # (wave 15) live keys: the round before a waiting request
        L.fd_set_dest.argtypes = [P, P, I64, I32]
        L.fd_rounds.argtypes = [P]
        L.fd_rounds.restype = I64
        L.fd_wait.argtypes = [P, I64, I64]
        L.fd_wait.restype = ct.c_int
        L.fd_sync.argtypes = [P]
        L.fd_set_rmir.argtypes = [P, P]
        L.fd_poll.argtypes = [P, I64, I64]
        L.fd_poll.restype = ct.c_int
        L.fd_stats.argtypes = [P, P]
        L.fd_stats.restype = ct.c_int
        L.fd_destroy.argtypes = [P]
        L.fd_expand.argtypes = [P, P, I64, P]
        L.fd_expand.restype = I64
        L.fd_printf.argtypes = [P, P, ct.c_int, P, I64]
        L.fd_printf.restype = I64
        L.fd_argv.argtypes = [P, ct.c_uint32, ct.c_int, ct.c_int, P]
        L.fd_argv_pg.argtypes = [P, ct.c_uint32, ct.c_int, ct.c_int, P]
        L.fd_printf_pg.argtypes = [P, P, ct.c_int, P, I64, P]
        L.fd_printf_pg.restype = I64
        L.fd_dec_pages.argtypes = [P, I64, I64, P, I64, I32, P]
        L.fd_dec_pages.restype = I64
        L.fd_dec_apply.argtypes = [P, I64, I64, P, I32, P]
        L.fd_dec_apply2.argtypes = [P, I64, I64, P, I64, I32, P, P]
        L.fd_dec_apply2.restype = I64
        L.fd_hash_blocks.argtypes = [P, P, I64, I64, I64, I64, I64, P, P, P, P]
        L.fd_hash_blocks.restype = I64
        L.fd_hash_pieces.argtypes = [P, P, I64, I64, I64, I64, P, P, P, P, P]
        L.fd_hash_pieces.restype = I64
        L.fd_reset.argtypes = [P, P, P]
        L.fd_reset.restype = I64
        L.fd_dec_scan.argtypes = [P, I64, I64, P]
        L.fd_dec_scan.restype = I64
        L.fd_dec_apply_st.argtypes = [P, I64, I64, P, I64, I32, P, P]
        L.fd_dec_apply_st.restype = I64
        L.fd_expand_range.argtypes = [P, P, I64, I64, I64, P]
        L.fd_expand_range.restype = I64
        L.fd_dec_put.argtypes = [P, I64, P]
        L.fd_dec_put.restype = I64
        _LIB = L
    return _LIB


def expand_host(rec: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """records (n, 8) uint32 -> uint16 tokens (35 n, + HALT if the last record says so): fastdraft.c fd_expand"""
    rec = np.ascontiguousarray(rec, np.uint32)
    n = rec.shape[0]
    if out is None:
        out = np.empty(35 * n + 1, np.uint16)
    k = lib().fd_expand(IDS.ctypes.data, rec.ctypes.data, n, out.ctypes.data)
    return out[:k]


# ------------------------------------------------------------------ native printf for the drafter's tool
class NativePrintf:
    """wraps a DoomTool so that PRTF runs fastdraft.c fd_printf on the flat memory (falls back to python for a
    format it does not handle exactly).  NS_FD_PRINTF_CHECK=1: every call also runs the python printf and compares."""

    def __init__(self, tool, memv):
        self.tool, self.memv = tool, memv
        self.orig = tool.handle
        self.buf = np.empty(1 << 22, np.uint8)
        self.argv = np.empty(1 << 16, np.uint32)
        self.check = os.environ.get("NS_FD_PRINTF_CHECK") == "1"
        self.n_native = self.n_python = self.n_checked = 0
        tool.handle = self.handle

    def handle(self, op, argc, sp, mem):
        if op != D.PRTF:
            return self.orig(op, argc, sp, mem)
        t = self.tool
        if argc < 1 or argc > len(self.argv):
            return self.orig(op, argc, sp, mem)
        argv = self.argv[:argc]
        lib().fd_argv(self.memv.ctypes.data, sp & D.M32, t.slot, argc, argv.ctypes.data)
        k = lib().fd_printf(self.memv.ctypes.data, argv.ctypes.data, argc, self.buf.ctypes.data, len(self.buf))
        if k < 0:
            self.n_python += 1
            return self.orig(op, argc, sp, mem)
        out = self.buf[:k].tobytes()
        if self.check:
            ref = D.printf(mem, [int(x) for x in argv])
            if ref != out:
                raise AssertionError(f"native printf differs from doom_frames.printf: {out[:80]!r} vs {ref[:80]!r}")
            self.n_checked += 1
        self.n_native += 1
        t.n_calls += 1
        t.stdout += out
        return (len(out) & D.M32).to_bytes(4, "little")


# ------------------------------------------------------------------ the fast pass + expanders over a FastRef
_MIR = {}


def _mirror_so(prog, log=None):
    """gen_fastpass.build(prog), memoised per program object (round 10: a spare drafter process resolves it early)"""
    got = _MIR.get(id(prog))
    if got is not None and got[0] is prog:
        return got[1]
    from .gen_fastpass import build
    so = build(prog, log=log)
    _MIR.clear()
    _MIR[id(prog)] = (prog, so)
    return so


class FastDraft:
    def __init__(self, fr, nw=None, round_steps=None, mirror=None, log=None):
        from .frref import St
        self.fr = fr
        self.L = lib()
        nw = int(nw or os.environ.get("NS_FD_WORKERS", "8"))
        round_steps = int(round_steps or os.environ.get("NS_FD_ROUND", "16384"))
        mirror = mirror if mirror is not None else os.environ.get("NS_FD_MIRROR", "1") == "1"
        self.mir_so = None
        mp_ = None
        if mirror:
            self.mir_so = _mirror_so(fr.prog, log=log)
            self._mlib = ct.CDLL(self.mir_so)
            mp_ = ct.cast(self._mlib.fd_mir_run, ct.c_void_p).value
        pin = int(os.environ.get("NS_FD_PIN", "-1"))
        self.r_cap = 1 << 14
        self.ctx = self.L.fd_create(ct.addressof(fr.s), IDS.ctypes.data, nw, round_steps,
                                    int(os.environ.get("NS_FD_LOGBITS", "23")), self.r_cap, mp_, pin)
        assert self.ctx, "fd_create failed"
        self.rec_mirror = False
        if mirror and os.environ.get("NS_FD_REC_MIRROR", "1") == "1" and hasattr(self._mlib, "fd_rec_run"):
            self.L.fd_set_rmir(self.ctx, ct.cast(self._mlib.fd_rec_run, ct.c_void_p).value)
            self.rec_mirror = True
        self.nw = nw
        self.round_steps = round_steps
        if os.environ.get("NS_FD_PRINTF", "1") == "1":
            self.np_ = NativePrintf(fr.tool, fr.memv)
        else:
            self.np_ = None
        self.req_s = 0.0
        self.n_req = 0
        self.view = None                           # (opt-in) live_play.DraftView

    def close(self):
        if self.ctx:
            self.L.fd_destroy(self.ctx)
            self.ctx = None

    def stats(self):
        out = np.zeros(8 + 4 * 64, np.int64)
        nw = self.L.fd_stats(self.ctx, out.ctypes.data)
        w = out[8:8 + 4 * nw].reshape(nw, 4)
        return dict(fast_s=round(out[0] / 1e9, 4), fast_steps=int(out[1]), mir_steps=int(out[2]),
                    stepper_steps=int(out[3]), fast_wait_s=round(out[4] / 1e9, 4), log_entries=int(out[5]),
                    rounds=int(out[6]), worker_mem_mb=round(out[7] / 2 ** 20, 1),
                    workers_busy_s=[round(x / 1e9, 3) for x in w[:, 0]],
                    workers_wait_s=[round(x / 1e9, 3) for x in w[:, 1]],
                    workers_apply_s=[round(x / 1e9, 3) for x in w[:, 2]],
                    workers_steps=[int(x) for x in w[:, 3]],
                    req_s=round(self.req_s, 4), requests=self.n_req,
                    printf_native=getattr(self.np_, "n_native", 0), printf_python=getattr(self.np_, "n_python", 0),
                    printf_checked=getattr(self.np_, "n_checked", 0))

    def request(self):
        """FastRef._req without the frame (fastdraft writes it): the tool on this memory, the delivered bytes"""
        t0 = time.perf_counter()
        fr = self.fr
        fr.drain()
        s = fr.s
        op, imm = fr.code[s.pc]
        if op == D.READ and self.view is not None:
            self.view.look(fr.tool)
        add = fr.tool.handle(op, imm, s.sp, fr.mem)
        cur = s.cur_addr
        if C.STDIN_BASE + s.n_input + len(add) > cur >= C.STDIN_BASE + s.n_input:
            raise AssertionError("delivered input rows reach the stubs' cursor word")
        a = C.STDIN_BASE + s.n_input
        fr.mem.write(a, add)
        s.n_input += len(add)
        fr.n_req += 1
        self.L.fd_req_done(self.ctx, a, len(add))
        self.req_s += time.perf_counter() - t0
        self.n_req += 1
        return op, bytes(add)

    def run_chunk(self, dest, mode, ck, n, cross, max_merge, max_cross, crossall=False, fstop=None, tamper_read=None):
        """one chunk of ck tokens (ck % 35 == 0) from stream index n: the fast pass publishes its rounds (output at
        dest).  -> (t, events {index: bytes}, dreqs [(s_, bytes)], halted, (r0, r1))"""
        fr = self.fr
        assert ck % F == 0 and n % F == 0, (ck, n)
        cap = ck // F
        step0 = fr.s.steps
        self.L.fd_set_dest(self.ctx, dest, step0, mode)
        r0 = self.L.fd_rounds(self.ctx)
        events, dreqs = {}, []
        t, halted = None, False
        while True:
            got = fr.s.steps - step0
            st = self.L.fd_run(self.ctx, cap - got)
            got = fr.s.steps - step0
            if st == FD_FULL:
                t = F * got - 1
                break
            if st == FD_HALT:
                fr.drain()
                t = F * got                       # (the HALT token after the EXIT frame)
                halted = True
                break
            if st == FD_ERR:
                fr.drain()
                from .frref import ERRS
                raise AssertionError(f"fast draft: {ERRS.get(fr.s.err)} at pc {fr.s.err_pc} (step {fr.s.steps})")
            try:
                op, add = self.request()
            except Exception as bp:            # (wave 15) live keys: the READ's batch is not committed yet.  The chunk
                from .doom_e1m1 import BatchPending
                if not isinstance(bp, BatchPending):
                    raise
                self.L.fd_req_flush(self.ctx)  # ends BEFORE the request (the steps so far are published; the fast pass
                fr.drain()                     # waits at the request and the worker process services its messages meanwhile);
                return F * got - 1, events, dreqs, False, (r0, self.L.fd_rounds(self.ctx)), bp.k
            if tamper_read is not None and op == D.READ and len(add) > 4:
                self.n_read = getattr(self, "n_read", 0) + 1
                if self.n_read == tamper_read:      # (round 11, negative control) a wrong draft answer to a READ
                    add = bytes(add[:-1]) + bytes([add[-1] ^ 1])
            s_ = F * (got + 1) - 1
            events[n + s_] = add
            # (round 11, crossall) any small tool answer rides inside the chunk, except the request at which the draft
            # tool reaches frame count fstop (the run's last frame: the chunk ends there, the loop stops exactly there)
            xo = op == D.PRTF or (crossall and (fstop is None or len(getattr(fr.tool, "frames", ())) < fstop))
            if fstop is not None and os.getenv("NS_GATE_FRAME") == "1" and len(fr.tool.frames) >= fstop:
                xo = False
            if s_ < ck - 1 and cross and xo and len(add) <= max_merge and len(dreqs) < max_cross:
                dreqs.append((s_, add))
                if got + 1 >= cap:
                    t = ck - 1
                    break
                continue
            t = s_
            break
        fr.drain()
        return t, events, dreqs, halted, (r0, self.L.fd_rounds(self.ctx)), None

    def poll(self, r0, r1):
        return bool(self.L.fd_poll(self.ctx, r0, r1))

    def wait(self, r0, r1):
        if self.L.fd_wait(self.ctx, r0, r1) != 0:
            raise AssertionError("fast draft: an expander's round disagreed with the fast pass")


# ------------------------------------------------------------------ the drafter process (DraftProc's interface)
def _cpu_set(spec):
    """'16-23,48' -> {16, ..., 23, 48}"""
    cpus = set()
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        if lo:
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _pin_draft(spec=None):
    """(round 12) the drafter process (and the expander threads it starts) on its own cores: NS14_DRAFT_CPUS='48-55'"""
    spec = os.environ.get("NS14_DRAFT_CPUS", "") if spec is None else spec
    if not spec:
        return
    try:
        os.sched_setaffinity(0, _cpu_set(spec))
    except OSError:
        pass


def _child_spare(prog_bytes, tool_args, inq, outq):
    """(round 10, start-up) a drafter process started BEFORE its segment is known: the program, the tool and the
    reference stepper built and the mirror library loaded; then it waits for its segment ("go": the stream state and
    configuration) and continues exactly as _child_fast (fr.load(state) on the stepper built here).
    (round 14) The set-up -- unpickling the program, the tool and its WAD, the reference stepper, dlopen of the 56-111 MB
    mirror library: 1-3 s of one core -- runs on the cores the process inherits (the worker's own taskset), NOT on the
    drafter's: a spare is started at the beginning of every segment for the NEXT one, and on the drafter's cores (the SMT
    siblings of the hash threads, round 12's placement) its set-up competes with the running segment's fast pass, its
    expanders and its hash.  NS14_SPARE_CPUS='draft' restores that (the set-up on NS14_DRAFT_CPUS), a CPU list pins the
    set-up there.  When the spare becomes the drafter, _child_fast pins the process to the drafter's cores before its
    expander threads start, as before.  Affinity only: nothing computed differs.
    NS14_SPARE_CPUS: 'draft' (DEFAULT for now = round-12 behaviour, the set-up on NS14_DRAFT_CPUS) | 'worker' (the inherited
    affinity) | a CPU list."""
    import pickle
    import traceback
    sp = os.environ.get("NS14_SPARE_CPUS", "draft")
    if sp != "worker":
        _pin_draft(os.environ.get("NS14_DRAFT_CPUS", "") if sp == "draft" else sp)
    set_thp()                                          # (round 14) NS14_THP: a spawned child does not inherit the prctl
    try:
        import ctypes
        from .frref import FastRef
        from . import e1m1_faithful as EF
        prog = pickle.loads(prog_bytes)
        keys, planar = tool_args
        tool = EF.make_tool(keys, planar, EF.E.read_wad())
        fr = FastRef(prog, tool)
        if os.environ.get("NS_FD_MIRROR", "1") == "1":
            ctypes.CDLL(_mirror_so(prog))
        lib()
        outq.put(("spare",))
        m = inq.get()
        if m[0] != "go":
            return
        _, payload, shm_name, nslot, cap, rcap = m
    except BaseException:                                              # noqa: BLE001
        outq.put(("err", traceback.format_exc()))
        return
    _child_fast(payload, shm_name, nslot, cap, rcap, inq, outq, pre=(prog, tool, fr))


def _child_fast(payload, shm_name, nslot, cap, rcap, inq, outq, pre=None):
    import pickle
    _pin_draft()
    set_thp()                                          # (round 14) NS14_THP: a spawned child does not inherit the prctl
    from multiprocessing import resource_tracker, shared_memory
    shm = None
    try:
        from .frref import FastRef
        shm = shared_memory.SharedMemory(name=shm_name)
        _unregister_own(shm._name)          # (round 14) not the parent's registration: see _unregister_own
        t_ = time.perf_counter()
        logs = []
        prog, (keys, planar), st, block, cfg = pickle.loads(payload)
        logs.append(f"unpickle {(time.perf_counter() - t_) * 1e3:.0f}ms")
        if pre is not None:
            prog, tool, fr = pre
        else:
            if isinstance(prog, bytes):
                prog = pickle.loads(prog)
            from . import e1m1_faithful as EF
            tool = EF.make_tool(keys, planar, EF.E.read_wad())
            fr = FastRef(prog, tool)
        if os.environ.get("NS15_LIVE_CTL_BATCH") and hasattr(fr.tool.script, "available"):
            # (wave 15, negative control of the live-keys path) the drafter's copy of one committed batch is altered
            fr.tool.script.tamper = int(os.environ["NS15_LIVE_CTL_BATCH"])
            logs.append(f"CONTROL: drafter batch {fr.tool.script.tamper} tampered")
        t_ = time.perf_counter()
        fr.load(st["ref"])
        logs.append(f"load {(time.perf_counter() - t_) * 1e3:.0f}ms")
        assert len(st["buf"]) - (cfg["n"] - st["base"]) == 0, "fast draft: a stream with pre-generated tokens"
        mode = 1 if cfg["mode"] == "records" else 0
        t_ = time.perf_counter()
        fd = FastDraft(fr, log=logs.append)
        if os.environ.get("LLMVM_EARLY_VIEW") == "1" and hasattr(fr.tool.script, "available"):
            from .live_play import DraftView
            assert fr.tool.fresh, "LLMVM_EARLY_VIEW needs LLMVM_FRESH_INPUT=1"
            fd.view = DraftView(fr.tool.script.path.parent, fr.tool.files["doom1.wad"])
        logs.append(f"fastdraft_init {(time.perf_counter() - t_) * 1e3:.0f}ms")
        outq.put(("ready", logs))
        base = np.frombuffer(shm.buf, np.uint8, count=1).ctypes.data
        tok = [np.frombuffer(shm.buf, np.uint16, count=cap, offset=k * cap * 2) for k in range(nslot)]
        recoff = nslot * cap * 2
        recs = [np.frombuffer(shm.buf, np.uint32, count=rcap * 8, offset=recoff + k * rcap * REC).reshape(rcap, 8)
                for k in range(nslot)] if mode else None

        def segment(cfg):
          """(round 15) one segment of the stream; returns when the parent has every chunk of it ("end" posted)"""
          free = list(range(nslot))
          n, prev = cfg["n"], cfg["prev"]
          chunk, stop_at, cross = cfg["chunk"], cfg["stop_at"], cfg["cross"]
          max_merge, max_cross, td = cfg["max_merge"], cfg["max_cross"], cfg["tamper"]
          fstop = None if cfg.get("fstop_rel") is None else len(getattr(fr.tool, "frames", ())) + cfg["fstop_rel"]
          gated = os.getenv("NS_GATE_FRAME") == "1"
          if gated:
              # (integration) the two ways a drafter waits for input are exclusive: the live-keys script (wave 15, waits
              # at the READ for a committed batch) is not replaced silently by the frame gate
              assert not hasattr(fr.tool.script, "available"), "NS_GATE_FRAME=1 and a live key script: pick one"
              # Only batch zero is present initially. The verified host releases later batches.
              from .frame_gate import GatedBatches
              fr.tool.script = GatedBatches() if fr.tool.fresh else lambda k: b""
          ack = [len(fr.tool.frames)] if gated else [0]
          pend = []                                  # chunks whose rounds are being expanded, in order
          outst = {}                                 # slot -> (n, t, prev, nrec, ev) for state()
          ended = False
          t_wait = [0.0]
          ahead = int(os.environ.get("NS_FD_AHEAD", "3"))

          def post(p):
              k, n_, t, ev, dreqs, halted, rr, prev_ = p[:8]
              tw = time.perf_counter()
              fd.wait(*rr)
              t_wait[0] += time.perf_counter() - tw
              nrec = (t + 1) // F
              if mode == 0:
                  b = tok[k]
                  b[0] = prev_
                  if td is not None and n_ <= td <= n_ + t:
                      b[1 + td - n_] ^= 1
                  tail = b[max(1, t + 2 - 2 * F):t + 2].copy()
              else:
                  r = recs[k]
                  if td is not None and n_ <= td <= n_ + t:
                      s, o = divmod(td - n_, F)        # a byte token of a register / address / value field
                      assert (o < 25 and o % 5) or 26 <= o <= 33, "records tamper: pick a byte token"
                      fld, byte = ((o - 1) // 5, (o - 1) % 5) if o < 25 else ((5 if o < 30 else 6), (o - 26) % 4)
                      r[s, fld] ^= np.uint32(1 << (8 * byte))
                  tail = expand_host(r[max(0, nrec - 2):nrec])[-2 * F:]
              outst[k] = (n_, t, prev_, nrec, ev)
              outq.put(("item", n_, t, k, ev, dreqs, dict(prev=int(prev_), nrec=nrec, halted=halted,
                                                           tail=np.asarray(tail, np.uint16), nfr=p[8])))

          def state():
              for p in pend:
                  fd.wait(*p[6])
              fd.L.fd_sync(fd.ctx)
              ks = sorted(outst, key=lambda k: outst[k][0])
              parts, ev = [], {}
              for k in ks:
                  n_, t, prev_, nrec, e = outst[k]
                  if mode == 0:
                      parts.append(tok[k][1:t + 2].copy())
                  else:
                      parts.append(expand_host(recs[k][:nrec])[:t + 1])
                  ev.update(e)
              for p in pend:
                  k, n_, t, e = p[0], p[1], p[2], p[3]
                  if mode == 0:
                      b = tok[k].copy()
                      b[0] = p[7]
                      parts.append(b[1:t + 2])
                  else:
                      parts.append(expand_host(recs[k][:(t + 1) // F + (1 if p[5] else 0)])[:t + 1])
                  ev.update(e)
              base_ = outst[ks[0]][0] if ks else (pend[0][1] if pend else n)
              buf = np.concatenate(parts).astype(np.uint16) if parts else np.zeros(0, np.uint16)
              return dict(ref=fr.state(), buf=buf, base=base_, done=ended, events=ev)

          def service(block):
              while True:
                  try:
                      m = inq.get() if block else inq.get_nowait()
                  except queue.Empty:
                      return True
                  if m[0] == "frame_ack":
                      assert m[1] == ack[0]+1
                      if fr.tool.fresh:
                          fr.tool.script.supply(m[1], m[2])
                      else:
                          fr.tool.pending.extend(m[2])
                      ack[0] = m[1]
                      block = False
                  elif m[0] == "free":
                      free.append(m[1])
                      outst.pop(m[1], None)
                      block = False
                  elif m[0] == "state":
                      outq.put(("state", state()))
                  elif m[0] == "stats":
                      s = fd.stats()
                      s["post_wait_s"] = round(t_wait[0], 4)
                      s["wait_batch_s"] = round(getattr(fd, "wait_batch_s", 0.0), 4)   # (wave 15) waits for committed input
                      s["wait_batch_n"] = getattr(fd, "wait_batch_n", 0)
                      outq.put(("stats", s))
                  elif m[0] == "stop":
                      return m
                  elif m[0] == "reset":
                      # (round 15) the parent ended this segment on its side (the last segment stops by frame count while the
                      # drafter is ahead): every published round is still expanded, then the segment is abandoned
                      fd.L.fd_sync(fd.ctx)            # every expander has consumed every published round (a wait by round index
                                         # would never end once a long run published more rounds than the ring holds)
                      return m

          while True:
              m_ = service(False)                 # True: nothing pending; False was "stop" (never returned now); a tuple: a message
              if isinstance(m_, tuple):
                  return m_
              if ended:
                  while pend:
                      post(pend.pop(0))
                  outq.put(("end",))
                  break
              ck = chunk if stop_at is None else min(chunk, stop_at - n)
              if ck <= 0:
                  ended = True
                  continue
              if not free:
                  if pend:
                      post(pend.pop(0))
                      continue
                  m_ = service(True)
                  if isinstance(m_, tuple):
                      return m_
                  continue
              k = free.pop()
              if mode == 0:
                  dest = base + k * cap * 2 + 2
              else:
                  dest = base + recoff + k * rcap * REC
              if gated:
                  fstop = len(fr.tool.frames) + 1
              t, ev, dreqs, halted, rr, pend_k = fd.run_chunk(dest, mode, ck, n, cross, max_merge, max_cross,
                                                              cfg.get("crossall", False), fstop, cfg.get("tamper_read"))
              if pend_k is not None and t < 0:        # (wave 15) nothing before the waiting request: the slot is free again
                  free.append(k)
              # nfr: the draft tool's frame count after this chunk's requests (round 11: the loop keeps the request that
              # completes its last frame on the host's drain path, so a run stops exactly where it did)
              if t >= 0:
                  pend.append((k, n, t, ev, dreqs, halted, rr, prev, len(getattr(fr.tool, "frames", ()))))
              # Fresh input waits just BEFORE the READ. The retried READ still ends
              # its own chunk so the host checks its answer and records the step.
              # The original gate waits only AFTER the READ.
              if gated and (pend_k is not None or len(fr.tool.frames) >= fstop):
                  while pend:
                      post(pend.pop(0))
                  if pend_k is not None:
                      assert fr.tool.fresh and pend_k == fstop
                      outq.put(("frame_wait", pend_k))
                  else:
                      assert len(fr.tool.frames) == fstop
                  while ack[0] < fstop:
                      msg = service(True)
                      if isinstance(msg, tuple):
                          return msg
              # post every chunk that is complete (in order) without blocking; block only beyond NS_FD_AHEAD chunks
              while pend and (fd.poll(*pend[0][6]) or len(pend) > ahead):
                  post(pend.pop(0))
              if halted:
                  ended = True
                  continue
              if t >= 0:                             # (wave 15) a chunk ended before a waiting request carries no request
                  prev = C.L_TOOL if ev.get(n + t) is not None else C.L_END
                  n += t + 1
              if pend_k is None or gated:             # frame_wait has already supplied the batch
                  continue
              # (wave 15, live keys) the chunk is posted (above) and now the fast pass waits for the commit OUTSIDE the
              # tool: the parent's messages are serviced here (a free slot, a stop, the reset of a rollback); the trusted
              # orchestrator releases the wait with idle batches when the session ends
              script = fr.tool.script
              t0_ = time.perf_counter()
              if fr.tool.fresh and not script.available(pend_k):   # the commit waits for the acceptance of everything drafted so far:
                  while pend:                                      # hand it all over and tell the verifier that nothing follows
                      post(pend.pop(0))
                  outq.put(("flush",))
              while not script.available(pend_k):
                  m_ = service(False)
                  if isinstance(m_, tuple):
                      return m_
                  while pend and (fd.poll(*pend[0][6]) or len(pend) > ahead):   # the chunk before the request goes out
                      post(pend.pop(0))                                          # as soon as its rounds are expanded
                  time.sleep(0.0005)
              fd.wait_batch_s = getattr(fd, "wait_batch_s", 0.0) + time.perf_counter() - t0_
              fd.wait_batch_n = getattr(fd, "wait_batch_n", 0) + 1
          while True:
              m = inq.get()
              if m[0] == "stop":
                  return None
              if m[0] == "reset":
                  return m
              if m[0] == "state":
                  outq.put(("state", state()))
              elif m[0] == "stats":
                  st_ = fd.stats()
                  st_["post_wait_s"] = round(t_wait[0], 4)
                  outq.put(("stats", st_))

        while True:
            m = segment(cfg)
            if m is None or m[0] == "stop":
                return
            _, payload, shm_name_, nslot_, cap_, rcap_ = m
            _, tool_args2, st, block, cfg = pickle.loads(payload)
            assert shm_name_ == shm.name and nslot_ == nslot and rcap_ == rcap and cap_ == cap, \
                f"drafter reset: another block: name {shm_name_} vs {shm._name}, nslot {nslot_} vs {nslot}, rcap {rcap_} vs {rcap}, cap {cap_} vs {cap}, child {os.getpid()}"
            old = fr.dirty.copy()                  # every page the copies may hold (before load clears the bitmap)
            fr.load(st["ref"])
            assert len(st["buf"]) - (cfg["n"] - st["base"]) == 0, "fast draft: a stream with pre-generated tokens"
            if fd.L.fd_reset(fd.ctx, ct.addressof(fr.s), old.ctypes.data) != 0:
                raise AssertionError("fd_reset: a round is still being expanded")
            fd.req_s, fd.n_req = 0.0, 0
            logs.clear()
            outq.put(("reset", logs))
    except BaseException:                          # noqa: BLE001
        import traceback
        import sys as _sys
        traceback.print_exc(file=_sys.stderr)         # (round 15) also to the worker's stderr: the kept drafter's parent may not read outq
        outq.put(("err", traceback.format_exc()))
    finally:
        try:
            fd.close()
        except Exception:                          # noqa: BLE001
            pass
        # Drop the exported array views before closing the child's mapping.
        tok = recs = None
        if shm is not None:
            shm.close()


_PROG_PICKLES = {}


def prime_slot_pool(chunk, dev=None, nslot=None):
    """(round 14) create and page-lock a worker's drafter block NOW (a persistent worker's warm-up): the registration
    (~90 ms for 150 MB of 4 KB pages) blocks every other CUDA call of the process while it runs, so inside a segment it
    delayed the main thread's seed-phase device copies by that much; with the block pooled here, FastDraftProc's __init__
    takes it and starts no registration.  -> (size, registered: bool)"""
    import torch
    from multiprocessing import shared_memory
    from .draft_proc import REGISTERED
    nslot = int(nslot or 10)                   # the loop's depth 3 + ring 4 + 3 (fast_verify3.PipelinedVerifier2)
    rcap = chunk // F + 4
    size = (nslot * rcap * REC + 4095) // 4096 * 4096
    key = (size, None if dev is None else str(dev))
    if _SLOT_POOL.get(key):
        return key[0], _SLOT_POOL[key][0][1] is not None
    shm = shared_memory.SharedMemory(create=True, size=size)
    reg = None
    if os.environ.get("NS_DRAFT_PIN", "1") == "1":
        d = torch.device(dev) if dev is not None else torch.device("cuda", torch.cuda.current_device())
        addr = np.frombuffer(shm.buf, np.uint8, count=1).ctypes.data
        with torch.cuda.device(d):
            rc = torch.cuda.cudart().cudaHostRegister(addr, size, 1)
        if rc == 0:
            reg = (addr, addr + size)
            REGISTERED.append(reg)
    _SLOT_POOL[key] = [(shm, reg)]
    return size, reg is not None


def unlink_slot_pool(dev=None):
    """(round 14) a worker's exit: close, page-unlock and unlink every pooled drafter block it created.  Before this the
    blocks were never unlinked: 127 of them (147 MB each, 19 GB of /dev/shm) had accumulated over four days and filled the
    tmpfs; the resource tracker did not remove them at the worker's exit.  -> the number of blocks removed"""
    import torch
    from .draft_proc import REGISTERED
    n = 0
    for key in list(_SLOT_POOL):
        if dev is not None and key[1] != str(dev):
            continue
        for shm, reg in _SLOT_POOL.pop(key):
            try:
                if reg is not None:
                    try:
                        REGISTERED.remove(reg)
                    except ValueError:
                        pass
                    d = torch.device(key[1]) if key[1] else torch.device("cuda", torch.cuda.current_device())
                    with torch.cuda.device(d):
                        torch.cuda.cudart().cudaHostUnregister(reg[0])
            except Exception:                              # noqa: BLE001
                pass
            try:
                shm.buf.release()
            except Exception:                              # noqa: BLE001
                pass
            try:
                shm.close()
            except Exception:                              # noqa: BLE001
                pass
            try:
                shm.unlink()
                n += 1
            except Exception:                              # noqa: BLE001
                pass
    return n


def _unregister_own(name):
    """a drafter process that attached to a block: 3.12 does not register an attached block, and a spawned child shares its
    parent's resource tracker -- `resource_tracker.unregister` here could only remove the PARENT's registration (the one the
    tracker unlinks at the parent's exit).  Only unregister if this process started its own tracker (never, for a spawned
    child)."""
    from multiprocessing import resource_tracker
    if resource_tracker._resource_tracker._pid is not None:
        try:
            resource_tracker.unregister(name, "shared_memory")
        except Exception:                                  # noqa: BLE001
            pass


def set_thp(mode=None):
    """(round 14, measurement knob NS14_THP=off|on|force) transparent huge pages for THIS process and the mappings made
    after: 'off' -> prctl(PR_SET_THP_DISABLE) (no anonymous huge page for this process; set again in a spawned child, which
    does not inherit it across exec); 'force' -> nothing disabled (and fd_create's big mappings get MADV_HUGEPAGE);
    'on' or unset -> the system default (THP [always]).  -> the mode or None"""
    mode = os.environ.get("NS14_THP", "on") if mode is None else mode
    if mode == "off":
        import ctypes
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl(41, 1, 0, 0, 0)                  # PR_SET_THP_DISABLE
        except Exception:                                  # noqa: BLE001
            pass
    return mode
_SPARE = []                 # (round 10) [(prog, tool_args, process, inq, outq)]: one pre-started drafter process
_LIVE_DRAFT = {}            # (round 15, NS15_LIVE_DRAFT=1) {(id(prog), tool_args, dev): a drafter kept after its segment}


def close_live_drafts():
    """(round 15) a worker's exit: stop every drafter it kept for its next segment -> the number stopped"""
    n = 0
    for key in list(_LIVE_DRAFT):
        d = _LIVE_DRAFT.pop(key)
        try:
            d["inq"].put(("stop",))
            d["p"].join(timeout=10)
        except Exception:                                  # noqa: BLE001
            pass
        if d["p"].is_alive():
            d["p"].terminate()
        n += 1
    return n
_SLOT_POOL = {}             # (round 14) (size, dev) -> [(SharedMemory, reg)]: a worker's drafter blocks, kept mapped and page-locked



def _prog_bytes(prog):
    import pickle
    pb = _PROG_PICKLES.get(id(prog))
    if pb is None or pb[0] is not prog:
        # (round 10, start-up) the program pickled once per process (a persistent worker's segments share it)
        pb = (prog, pickle.dumps(prog, protocol=pickle.HIGHEST_PROTOCOL))
        _PROG_PICKLES.clear()
        _PROG_PICKLES[id(prog)] = pb
    return pb[1]


def prespawn(prog, tool_args):
    """start a spare drafter process for the next segment of this program (no state yet; see _child_spare)"""
    if os.environ.get("NS_FD_SPARE", "1") != "1":
        return
    for x in _SPARE:
        if x[0] is prog and x[1] == tool_args and x[2].is_alive():
            return
    ctx = mp.get_context("spawn")
    inq, outq = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=_child_spare, args=(_prog_bytes(prog), tool_args, inq, outq), daemon=True)
    p.start()
    _SPARE.append((prog, tool_args, p, inq, outq))


def _take_spare(prog, tool_args):
    for i, x in enumerate(_SPARE):
        if x[0] is prog and x[1] == tool_args:
            del _SPARE[i]
            if x[2].is_alive():
                return x
            return None
    return None


class FastDraftProc:
    """draft_proc.DraftProc's parent interface: get() -> (n, t, exp, inp, ev, dreqs, slot) | None; release; state;
    close.  In records mode get() returns (n, t, recs (nrec, 8) uint32 view of the page-locked slot, info, ev, dreqs,
    slot) with info = dict(prev, nrec, halted, tail) instead of the token views."""

    def __init__(self, stream, cfg, nslot, tool_args, dev=None, mode=None):
        import pickle
        from multiprocessing import shared_memory
        from .draft_proc import REGISTERED
        ctx = mp.get_context("spawn")
        t_init = time.perf_counter()
        cfg = dict(cfg)
        self.mode = mode or os.environ.get("NS_FD_MODE", "tokens")
        cfg["mode"] = self.mode
        self.cap = cfg["chunk"] + 2 + 2 * 35 + 2
        self.rcap = cfg["chunk"] // F + 4
        self.nslot = nslot
        tok_bytes = nslot * self.cap * 2 if self.mode == "tokens" else 0
        if self.mode == "records":
            # (records mode: the token slots exist only as a fallback layout of size 0)
            self.cap_tok = 0
        size = tok_bytes + (nslot * self.rcap * REC if self.mode == "records" else 0)
        size = (size + 4095) // 4096 * 4096
        self.size = size
        self.pooled = os.environ.get("NS14_SLOT_POOL", "1") == "1"        # (round 14) the block outlives the drafter
        self._slot_key = (size, None if dev is None else str(dev))
        self.shm = self.mm = self.reg = None
        self.live = None
        self._live_key = (id(stream.ref.prog), tuple(tool_args), None if dev is None else str(dev))
        if os.environ.get("NS15_LIVE_DRAFT", "0") == "1":
            d = _LIVE_DRAFT.get(self._live_key)
            if d is not None and d["p"].is_alive() and d["size"] == size:
                # (round 15) the previous segment's drafter, kept with its process, its block and its memory: reset in place
                self.live = d
                self.pooled = False
                self.shm, self.reg, self.dev, self._slot_key = d["shm"], d["reg"], d["dev"], d["_slot_key"]
                self.mm = self.shm.buf
        if self.live is not None:
            pass
        elif self.pooled and _SLOT_POOL.get(self._slot_key):
            # (round 14) this worker's block from an earlier segment: still mapped and page-locked (creating 150 MB of tmpfs
            # and page-locking 38K pages costs 0.15-0.25 s per segment otherwise); the new drafter attaches to it by name
            self.shm, self.reg = _SLOT_POOL[self._slot_key].pop()
            self.mm = self.shm.buf
            import torch
            self.dev = torch.device(dev) if dev is not None else torch.device("cuda", torch.cuda.current_device())
        else:
            self.shm = shared_memory.SharedMemory(create=True, size=size)
            self.mm = self.shm.buf
            if os.environ.get("NS_DRAFT_PIN", "1") == "1":
                import torch
                addr = np.frombuffer(self.mm, np.uint8, count=1).ctypes.data
                self.dev = torch.device(dev) if dev is not None else torch.device("cuda", torch.cuda.current_device())
                with torch.cuda.device(self.dev):
                    rc = torch.cuda.cudart().cudaHostRegister(addr, size, 1)
                if rc == 0:
                    self.reg = (addr, addr + size)
                    REGISTERED.append(self.reg)
        cap_eff = self.cap if self.mode == "tokens" else 0
        self.bufs = [np.frombuffer(self.mm, np.uint16, count=cap_eff, offset=k * cap_eff * 2) for k in range(nslot)]
        self.recoff = tok_bytes
        self.recs = [np.frombuffer(self.mm, np.uint32, count=self.rcap * 8, offset=self.recoff + k * self.rcap * REC)
                     .reshape(self.rcap, 8) for k in range(nslot)] if self.mode == "records" else None
        t_slot = time.perf_counter() - t_init
        prog = stream.ref.prog
        sp = None
        t_ = time.perf_counter()
        if self.live is not None:
            _, _, self.p, self.inq, self.outq = self.live["p"], None, self.live["p"], self.live["inq"], self.live["outq"]
            payload = pickle.dumps((None, tool_args, stream.state(), stream.block, cfg), protocol=pickle.HIGHEST_PROTOCOL)
            t1 = time.perf_counter()
            self.inq.put(("reset", payload, self.shm.name, nslot, self.cap if self.mode == "tokens" else 0, self.rcap))
            t2 = time.perf_counter()
            self.spare = False
        else:
            sp = _take_spare(prog, tuple(tool_args))
            self.spare = sp is not None
        if self.live is not None:
            pass
        elif sp is not None:
            # (round 10) a pre-started process: the same state and configuration sent to it, it continues as below
            _, _, self.p, self.inq, self.outq = sp
            m0 = self.outq.get()
            if m0[0] == "err":
                raise RuntimeError("fast drafter process (spare): " + m0[1])
            payload = pickle.dumps((None, tool_args, stream.state(), stream.block, cfg), protocol=pickle.HIGHEST_PROTOCOL)
            t1 = time.perf_counter()
            self.inq.put(("go", payload, self.shm.name, nslot, self.cap if self.mode == "tokens" else 0, self.rcap))
            t2 = time.perf_counter()
        else:
            self.inq, self.outq = ctx.Queue(), ctx.Queue()
            payload = pickle.dumps((_prog_bytes(prog), tool_args, stream.state(), stream.block, cfg),
                                   protocol=pickle.HIGHEST_PROTOCOL)
            t1 = time.perf_counter()
            self.p = ctx.Process(target=_child_fast, args=(payload, self.shm.name, nslot,
                                                           self.cap if self.mode == "tokens" else 0, self.rcap,
                                                           self.inq, self.outq), daemon=True)
            self.p.start()
            t2 = time.perf_counter()
        self._pending_state = []
        self._stash = []
        m = self.outq.get()
        if self.live is not None:
            # (round 15) the previous segment's leftovers (items posted after the parent stopped on its frame count, "end")
            while m[0] not in ("reset", "err"):
                m = self.outq.get()
        t3 = time.perf_counter()
        if m[0] == "err":
            raise RuntimeError("fast drafter process: " + m[1])
        assert m[0] == ("reset" if self.live is not None else "ready")
        # (round 14) the start-up's own timing, for the log: the slot, the payload, the send, the wait for the child
        self.build_log = list(m[1]) + [f"slot {t_slot * 1e3:.0f}ms", f"pickle {(t1 - t_) * 1e3:.0f}ms ({len(payload)} B)",
                                       f"go {(t2 - t1) * 1e3:.0f}ms", f"ready wait {(t3 - t2) * 1e3:.0f}ms"]

    def _get(self):
        """outq.get() that notices a dead child (no hang if the drafter process died)"""
        while True:
            try:
                return self.outq.get(timeout=1.0)
            except queue.Empty:
                if not self.p.is_alive():
                    raise RuntimeError(f"fast drafter process died (exit code {self.p.exitcode})")

    def _recv(self):
        while True:
            m = self._stash.pop(0) if self._stash else self._get()
            if m[0] in ("state", "stats"):
                self._pending_state.append(m)
                continue
            return m

    def get(self):
        m = self._recv()
        if m[0] == "end":
            return None
        if m[0] == "err":
            raise RuntimeError("fast drafter process: " + m[1])
        if m[0] == "flush":
            return "flush"
        if m[0] == "frame_wait":
            return m
        _, n, t, k, ev, dreqs, info = m
        if self.mode == "records":
            return (n, t, self.recs[k][:info["nrec"]], info, ev, dreqs, k)
        b = self.bufs[k]
        return (n, t, b[1:t + 2], b[0:t + 1], ev, dreqs, k)

    def release(self, k):
        self.inq.put(("free", k))

    def _ask(self, what):
        self.inq.put((what,))
        while True:
            for i, m in enumerate(self._pending_state):
                if m[0] == what:
                    return self._pending_state.pop(i)[1]
            m = self._get()
            if m[0] in ("state", "stats"):
                self._pending_state.append(m)
            elif m[0] == "err":
                raise RuntimeError("fast drafter process: " + m[1])
            else:
                self._stash.append(m)

    def state(self):
        return self._ask("state")

    def stats(self):
        return self._ask("stats")

    def close(self, only_dev=False):
        """only_dev (round 11): the registered slots were only ever copied to self.dev -- synchronise that device only
        (synchronising every device initialises a context on a GPU this process never used)"""
        if self.p is not None and self.p.is_alive() and os.environ.get("NS15_LIVE_DRAFT", "0") == "1" \
                and os.environ.get("NS15_LIVE_STOP", "0") != "1":
            # (round 15) the drafter stays for the next segment: its process, its expander threads, its memory copies, its block
            _LIVE_DRAFT[self._live_key] = dict(p=self.p, inq=self.inq, outq=self.outq, shm=self.shm, reg=self.reg, dev=self.dev,
                                               size=self.size, _slot_key=self._slot_key)
            self.bufs = None
            self.recs = None
            self.mm = None
            self.shm = None
            self.reg = None
            return
        try:
            self.inq.put(("stop",))
            self.p.join(timeout=10)
        finally:
            if self.p.is_alive():
                self.p.terminate()
            self.bufs = None
            self.recs = None
            if self.pooled and self.shm is not None:
                # (round 14, NS14_SLOT_POOL=1) the drafter has exited (joined above): the block stays mapped and page-locked
                # for this worker's next segment, whose drafter attaches to it by name (the child unregisters it from its own
                # resource tracker, as below; this process's tracker unlinks it at exit)
                _SLOT_POOL.setdefault(self._slot_key, []).append((self.shm, self.reg))
                self.shm = None
                self.reg = None
                return
            if self.reg is not None:
                import torch
                from .draft_proc import REGISTERED
                for i in ([self.dev] if only_dev else range(torch.cuda.device_count())):
                    torch.cuda.synchronize(i)
                REGISTERED.remove(self.reg)
                with torch.cuda.device(self.dev):
                    torch.cuda.cudart().cudaHostUnregister(self.reg[0])
                self.reg = None
            self.mm = None
            try:
                self.shm.close()
            except BufferError:
                pass
            self.shm.unlink()
