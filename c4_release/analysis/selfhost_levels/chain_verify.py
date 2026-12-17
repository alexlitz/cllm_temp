#!/usr/bin/env python3
"""Windowed sound speculate-and-verify for LONG runs with I/O and a large memory
(the self-compile: ~21M steps, ~70K live memory cells, thousands of PRTF steps).

``analysis/speculation_all/io_hybrid.run_io`` drafts the whole run up front and keeps
one full memory checkpoint per segment, which does not fit for the self-compile
(SPECULATION_ALL_MODELS.md section 3.5: "large-memory programs ... are out of reach of
this core").  This driver applies THE SAME acceptance rule window by window, so memory
is bounded by one window:

  trusted state S_w (registers + memory) at the start of window w; S_0 = boot.
  DRAFT (untrusted): pieces drafted one after another from S_w until the window's B lane
      budget is used:
        * a compute piece (``tier2_core.machine_draft``): ends at an I/O op, at HALT, or
          after (b-1)*K+1 steps when b lanes are left (b-1 full segments + a one-step
          TAIL segment whose seed checkpoint is the piece's end state);
        * an I/O step, when the piece start PC holds an I/O op.
  VERIFY (trusted), one ``tier2_core.SegmentPack`` + ``verify_pack`` (default sound rule:
      C1 per-step registers, C2/C3 seams, C4 lane-executable ops, C5 halt, C6 canonical,
      C7 shape) per window, with:
        * C0' for every compute piece: its first checkpoint (registers + non-zero memory)
          == the piece's trusted start (S_w, the previous piece's verified tail
          checkpoint, or the trusted I/O executor's post-state);
        * C3-END: a piece that ends at an I/O op gets a seam check of its last segment
          against the draft's memory at the I/O op (as io_hybrid);
        * the I/O step is executed by the SHIPPED boundary layer (io_hybrid.io_step:
          the package's ``CompilerABINeuralIO.dispatch``, neural stdin, one persistent
          instance) on the verified pre-I/O state.
  Accepted = pieces in program order up to the first failure; the run STOPS at the first
  failure (an honest draft never fails; a failure is reported, never skipped).
  S_{w+1} = the end state of the window's last piece (a tail checkpoint tied by C2/C3 to
  the lane-computed state of the segment before it, or the executor post-state).

Induction over pieces and windows gives: the accepted prefix equals the serial shipped
machine from boot (Theorem S of PROOF_FASTPATH_SOUNDNESS per piece; C0' / C3-END /
executor chain between pieces; the same argument as io_hybrid and pipelined_tier2).
stdout = the executor's stdout of accepted I/O steps only.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANA = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ANA, "specdecode"))
sys.path.insert(0, os.path.join(ANA, "speculation_all"))
import tier2_core as T  # noqa: E402
import pipelined_tier2 as P  # noqa: E402
import io_hybrid as H  # noqa: E402
import fast_c3  # noqa: E402
sys.path.insert(0, HERE)
import sorted_mem  # noqa: E402

MASK = T.MASK
IO = set(T.IO_OPS)


_QBLOCK = 512


def bound_neural_read(machine):
    """The shipped neural stdin read (``IOPositionBuffer._read_run_rope_sink``) runs ONE
    un-cached ``blogspec_model.Attn`` forward over the whole input buffer, which
    materialises the [S, S] score matrix: for the self-compile's 40 KB source that is a
    12.8 GB allocation (measured: it fails).  This wraps ``Attn.forward`` so that an
    un-cached call with S > _QBLOCK rows is evaluated block by block through the SAME
    module's own cached path (``past_kv`` + absolute ``q_positions``, documented in
    blogspec_model as identical to the un-cached forward: same scores, same |q-k|
    positional term, causal mask by position).  Each query row's output depends only on
    its own row and the keys at positions <= it, so the blocks give the same rows.  The
    read is additionally checked byte for byte against the buffer slice (see
    ``read_check``); a difference raises."""
    mod = "c4vm_minflop" if machine == "fp64" else "c4vm_minflop_fp32"
    import importlib
    import torch
    BM = importlib.import_module(mod + ".blogspec_model")
    NP = importlib.import_module(mod + ".nibble_io_position")
    cls = BM.Attn
    if not getattr(cls, "_blocked", False):
        orig = cls.forward

        def forward(self, x, *args, **kw):
            past_kv = kw.get("past_kv", args[0] if args else None)
            if (past_kv is None and kw.get("q_positions") is None and not kw.get("use_cache")
                    and not args and x.shape[0] == 1 and x.shape[1] > _QBLOCK):
                S = x.shape[1]
                outs, cache = [], None
                for lo in range(0, S, _QBLOCK):
                    hi = min(S, lo + _QBLOCK)
                    o, cache = orig(self, x[:, lo:hi], past_kv=cache,
                                    q_positions=torch.arange(lo, hi), use_cache=True)
                    outs.append(o)
                return torch.cat(outs, dim=1)
            return orig(self, x, *args, **kw)
        cls.forward = forward
        cls._blocked = True
    buf = NP.IOPositionBuffer
    if not getattr(buf, "_checked", False):
        orig_r = buf.read_run_neural

        def read_check(self, start, n, attn_mode=None, compute_dtype=None):
            vals = orig_r(self, start, n, attn_mode=attn_mode, compute_dtype=compute_dtype)
            sl = list(self._bytes[start:start + int(n)])
            ref = sl + [0] * (int(n) - len(sl))
            if [int(v) for v in vals] != ref:
                raise AssertionError(f"neural read at {start} (+{n}) != buffer slice")
            return vals
        buf.read_run_neural = read_check
        buf._checked = True


def nz(m):
    return {int(k) & MASK: int(v) & MASK for k, v in m.items() if int(v) & MASK}


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return -1.0


class ChainVerifier:
    def __init__(self, machine, instrs, code, B, K, device="cpu", mode="eager", M0=4096,
                 log=None, sorted_reads=True):
        import run_tier2 as RT
        self.sorted_mem = sorted_reads
        self.RT = RT
        self.machine, self.instrs, self.code = machine, instrs, code
        self.B, self.K, self.device, self.mode = B, K, device, mode
        self.M = M0
        self.lanes = None
        self.log = log or (lambda s: print(s, flush=True))
        fast_c3.install()

    def _lanes(self, need):
        if self.lanes is None or need > self.M:
            while self.M < need:
                self.M *= 2
            self.lanes = None
            ad = self.RT.adapter_for(self.machine, self.instrs, self.B, self.K, self.M,
                                     self.device)
            if self.sorted_mem:
                sorted_mem.install(ad)
            self.lanes = T.Tier2Lanes(ad, mode=self.mode)
        return self.lanes

    def run(self, mem0, sp0, stdin, max_steps=60_000_000, progress_every=60.0, tamper=None,
            start=None, ex_setup=None, stop_since_io=None, stop_after_ios=0, forbid_io=False,
            checkpoint=None, checkpoint_every=900.0):
        """Default: from boot.  For a parallel SEGMENT (parallel.py): ``start`` = (regs, mem)
        replaces boot (the caller ties it to the previous segment's verified end state);
        ``ex_setup(ex)`` sets the executor's state; ``stop_since_io``: stop exactly when
        that many compute steps were accepted after the ``stop_after_ios``-th I/O step (a
        multiple of K: the end state is then a verified tail checkpoint); ``forbid_io``:
        an I/O op stops the run ("io_forbidden").

        ``checkpoint``: a file path.  At the end of a window with no stop (every piece of it
        accepted), at most every ``checkpoint_every`` seconds, the ACCEPTED state is written
        there atomically (registers, non-zero memory, counters, the executor's stdout /
        syscall id / stdin position).  If the file exists when ``run`` starts, the run
        resumes from it instead of boot / ``start``.  Resuming is the same as starting a
        chained segment at a verified state: the saved state is the end state of an accepted
        window, i.e. the serial machine's state after ``accepted`` steps, so the induction
        continues unchanged (the executor's mutable state is restored with it)."""
        code, K, B = self.code, self.K, self.B
        bound_neural_read(self.machine)
        ex = H.make_io(self.machine, stdin, neural=True)      # trusted executor
        if ex_setup is not None:
            ex_setup(ex)
        self.ex = ex
        regs = (0, 0, sp0, sp0)                                # (pc, ax, sp, bp)
        mem = nz(mem0 or {})
        if start is not None:
            regs, mem = tuple(int(v) for v in start[0]), nz(start[1])
        if stop_since_io is not None:
            assert stop_since_io % K == 0, "stop_since_io must be a multiple of K"
        since_io = 0
        accepted = io_acc = 0
        ok_stdout = 0
        windows = 0
        t0 = time.perf_counter()
        prior_wall = 0.0
        self.resumed_from = None
        if checkpoint and os.path.exists(checkpoint):
            import pickle
            with open(checkpoint, "rb") as f:
                ck = pickle.load(f)
            regs, mem = tuple(ck["regs"]), dict(ck["mem"])
            accepted, io_acc, since_io = ck["accepted"], ck["io_acc"], ck["since_io"]
            windows, prior_wall = ck["windows"], ck["wall"]
            ex.runner.stdout[:] = ck["stdout"]
            ok_stdout = len(ex.runner.stdout)
            ex._fid = ck["fid"]
            ex.runner.stdin.pos = ck["stdin_pos"]
            self.resumed_from = dict(accepted=accepted, windows=windows, wall=prior_wall)
            self.log(f"[chain {self.machine}] RESUMED from {checkpoint}: accepted {accepted:,} "
                     f"({io_acc:,} I/O), window {windows}, prior wall {prior_wall:.0f}s")
        t_ck = time.perf_counter()

        def save_ck():
            import pickle
            ck = dict(regs=list(regs), mem=mem, accepted=accepted, io_acc=io_acc,
                      since_io=since_io, windows=windows,
                      wall=prior_wall + time.perf_counter() - t0,
                      stdout=bytes(ex.runner.stdout), fid=int(ex._fid),
                      stdin_pos=int(ex.runner.stdin.pos))
            tmp = checkpoint + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, checkpoint)
        t_last = t0
        tm = dict(draft=0.0, pack=0.0, verify=0.0, io=0.0)
        stop = None
        max_M = 0
        while stop is None and accepted < max_steps:
            windows += 1
            # ---------------- draft the window (untrusted) + trusted I/O executor
            td = time.perf_counter()
            pieces = []
            lanes_left = B
            cur_regs, cur_mem = regs, mem
            d_since, d_ios = since_io, io_acc
            while lanes_left >= 1:
                pc = cur_regs[0]
                if 0 <= pc < len(code) and code[pc][0] in IO:
                    if forbid_io:
                        pieces.append(dict(kind="forbidden_io", pre=(cur_regs, cur_mem)))
                        break
                    d_since, d_ios = 0, d_ios + 1
                    pieces.append(dict(kind="io", pre=(cur_regs, cur_mem)))
                    ti = time.perf_counter()
                    try:
                        post_regs, w = H.io_step(ex, code, cur_regs, cur_mem)
                        newm = dict(cur_mem)
                        for a, v in w.items():
                            if v & MASK:
                                newm[a] = v & MASK
                            else:
                                newm.pop(a, None)
                        pieces[-1].update(io_ok=True, post=(tuple(int(v) for v in post_regs), newm),
                                          stdout_after=len(ex.stdout))
                        cur_regs, cur_mem = pieces[-1]["post"]
                    except Exception as e:  # noqa: BLE001
                        pieces[-1].update(io_ok=False, io_error=str(e)[:160])
                        tm["io"] += time.perf_counter() - ti
                        break
                    tm["io"] += time.perf_counter() - ti
                    continue
                if lanes_left < 2:
                    break
                cap = (lanes_left - 1) * K + 1
                if stop_since_io is not None and d_ios >= stop_after_ios:
                    rem = stop_since_io - d_since
                    if rem <= 0:
                        break
                    assert rem % K == 0, (rem, K)
                    cap = min(cap, rem + 1)
                pc0, ax0, sp_, bp0 = cur_regs
                dr = T.machine_draft(code, cur_mem, K, pc0=pc0, sp0=sp_, ax0=ax0, bp0=bp0,
                                     max_steps=cap)
                if tamper is not None:
                    dr = tamper(windows, len(pieces), dr)
                n = dr.nsteps
                if n == 0:            # out-of-code PC (not an I/O op): nothing to verify
                    pieces.append(dict(kind="stuck", pre=(cur_regs, cur_mem)))
                    break
                segs = (n + K - 1) // K
                split = (not dr.io) and (not dr.halted) and n == cap
                pc_ = dict(kind="compute", start=(cur_regs, cur_mem), dr=dr, n=n, segs=segs,
                           split=split)
                pieces.append(pc_)
                lanes_left -= segs
                if dr.halted:
                    break
                if split:
                    c = dr.cps[-1]
                    cur_regs = tuple(int(v) & MASK for v in c[:4])
                    cur_mem = nz(c[4])
                    d_since += n - 1
                    break                      # the window is full
                if dr.io:
                    cur_regs = tuple(int(v) for v in dr.states[-1])
                    cur_mem = nz(dr.final_mem)
                    continue
                break                          # draft ended without io/halt/split (budget)
            tm["draft"] += time.perf_counter() - td
            # ---------------- pack (trusted host checks)
            tp = time.perf_counter()
            pack = T.SegmentPack(K)
            meta = []
            for j, p in enumerate(pieces):
                if p["kind"] != "compute":
                    continue
                dr = p["dr"]
                seg_lo = len(pack.regs)
                pack.add_program(dr, j, boot=(int(dr.cps[0][0]), sp0, {}), code=code)
                pr = pack.progs[-1]
                sregs, smem = p["start"]
                c0 = (bool(dr.cps) and tuple(int(v) for v in dr.cps[0][:4]) == tuple(sregs)
                      and nz(dr.cps[0][4]) == smem)
                pr["boot_ok"] = c0                      # C0' (replaces the boot check)
                p.update(seg_lo=seg_lo, seg_hi=len(pack.regs), c0=c0)
                meta.append(p)
            if not meta and not pieces:
                stop = dict(why="empty_window")
                break
            if meta:
                pack.finalize()
                need = max([pack.M] + [len(p["dr"].final_mem) for p in meta if p["dr"].io])
                lanes = self._lanes(need)
                P.pad_pack(pack, self.M)
                for p in meta:
                    if p["dr"].io:                       # C3-END
                        s = p["seg_hi"] - 1
                        ks, vs = H.table(p["dr"].final_mem)
                        pack.naddr_i[s, :] = -2
                        pack.nval_i[s, :] = 0
                        pack.naddr_i[s, :len(ks)] = ks
                        pack.nval_i[s, :len(vs)] = vs
                        pack.interior_np[s] = True
                max_M = max(max_M, pack.M)
            tm["pack"] += time.perf_counter() - tp
            # ---------------- verify (trusted lanes)
            tv = time.perf_counter()
            progs, seg_ok = {}, None
            if meta:
                rep = {}
                _a, _r, seg_ok, _f = T.verify_pack(pack, lanes, report=rep)
                progs = {q["owner"]: q for q in rep["programs"]}
            tm["verify"] += time.perf_counter() - tv
            # ---------------- acceptance in program order
            for j, p in enumerate(pieces):
                if p["kind"] == "forbidden_io":
                    stop = dict(window=windows, piece=j, why="io_forbidden")
                    break
                if p["kind"] == "stuck":
                    stop = dict(window=windows, piece=j, why="pc_out_of_code")
                    break
                if p["kind"] == "io":
                    if not p["io_ok"]:
                        stop = dict(window=windows, piece=j, why="io_not_executable",
                                    err=p.get("io_error"))
                        break
                    accepted += 1
                    io_acc += 1
                    since_io = 0
                    ok_stdout = p["stdout_after"]
                    regs, mem = p["post"]
                    continue
                dr, n = p["dr"], p["n"]
                q = progs[j]
                if not p["c0"]:
                    stop = dict(window=windows, piece=j, why="C0prime_start_state")
                    break
                if q["accepted_prefix"] < n:
                    accepted += q["accepted_prefix"]
                    stop = dict(window=windows, piece=j, why=q["first_failed_check"],
                                at=q["accepted_prefix"])
                    break
                if dr.halted:
                    if not q["complete_and_halted"]:
                        stop = dict(window=windows, piece=j, why="C5_halt")
                    else:
                        accepted += n
                        regs = tuple(int(v) for v in dr.states[-1])
                        stop = dict(window=windows, piece=j, why="halted_verified")
                    break
                if p["split"]:
                    accepted += n - 1                  # the tail step is redone next window
                    since_io += n - 1
                    c = dr.cps[-1]
                    regs = tuple(int(v) & MASK for v in c[:4])
                    mem = nz(c[4])
                    if (stop_since_io is not None and io_acc >= stop_after_ios
                            and since_io == stop_since_io):
                        stop = dict(window=windows, piece=j, why="target_reached")
                        break
                    continue
                if dr.io:
                    if not seg_ok[p["seg_hi"] - 1]:
                        accepted += n - 1
                        stop = dict(window=windows, piece=j, why="C3_end_memory_at_io")
                        break
                    accepted += n
                    since_io += n
                    regs = tuple(int(v) for v in dr.states[-1])
                    mem = nz(dr.final_mem)
                    continue
                accepted += n
                stop = dict(window=windows, piece=j, why="draft_ended_unhalted")
                break
            now = time.perf_counter()
            if checkpoint and stop is None and now - t_ck > checkpoint_every:
                assert len(ex.runner.stdout) == ok_stdout
                save_ck()
                t_ck = time.perf_counter()
            if now - t_last > progress_every:
                t_last = now
                el = now - t0 + prior_wall
                self.log(f"[chain {self.machine}] w{windows} accepted {accepted:,} "
                         f"({io_acc:,} I/O) {el:.0f}s {accepted / el:,.0f} steps/s M={self.M} "
                         f"rss={rss_gb():.2f}GB draft={tm['draft']:.0f} pack={tm['pack']:.0f} "
                         f"verify={tm['verify']:.0f} io={tm['io']:.0f}")
        wall = time.perf_counter() - t0 + prior_wall
        self.final_state = (tuple(regs), mem)
        res = dict(machine=self.machine, device=self.device, mode=self.mode, B=B, K=K,
                   accepted=accepted, io_steps_accepted=io_acc, windows=windows,
                   stopped=stop, final_regs=list(regs), wall_s=wall,
                   accepted_per_s=accepted / wall if wall else 0.0, lanes_M=self.M,
                   max_pack_M=max_M, timing=tm, rss_gb=rss_gb(),
                   resumed_from=self.resumed_from)
        return res, bytes(ex.stdout[:ok_stdout])
