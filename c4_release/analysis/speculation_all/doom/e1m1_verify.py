#!/usr/bin/env python3
"""Sound speculate-and-verify of the LOOPING E1M1 Doom image on the shipped fp64 machine,
from boot, every translated step verified.

Same verifier as doom_verify.py (lanes call the package's ``CleverVM.step``; I/O ops run
per lane through the serial run's own boundary code; byte-coherent memory per lane;
checks C0-C6 with full-memory seam equality), plus what the looping image needs:

* the SIGNED-DIVIDE translated stream (c4_min/doom_indefinite/translate_signed.py): the
  machine's DIV/MOD are unsigned, Doom's are signed; the translation brackets every
  DIV/MOD with magnitude/sign code that runs ON the machine (no host arithmetic);
* the interactive HOST rules of c4_min/doom_indefinite/common.py (fd-0 input feed: the
  batch for frame k is appended after the first fd-0 read that follows frame k-1's
  newline; frame detection on the executor's own stdout) as EXTERNAL STATE that is part
  of every segment seam: (pending input, owed input, frames, reads, the current line's
  length / first 64 bytes, unscanned stdout).  The draft proposes it per segment; each
  lane starts from the proposed seam state and must END in exactly the next segment's
  proposed state (C3_seam_io), so by induction from the boot state (C0) every READ a lane
  executes returns the bytes the serial machine's host would give it.

``LiteHost`` keeps only the part of ``common.Host`` that can influence the program (the
READ results); frame hashing and the stdout drain are bookkeeping on the output stream,
done here on the VERIFIED stdout (the concatenation of the lanes' own emitted bytes,
which C3_seam_io ties to the draft per segment): every frame line is hashed as
common.Host does (sha256 of the 64,000 decoded pixel bytes) and compared with the
committed c4vm32 reference hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "vendor"))
DI = os.path.join(REPO, "c4_min", "doom_indefinite")
sys.path.insert(0, DI)

import doom_verify as DV          # noqa: E402
import doom_draft as D            # noqa: E402
import common as C                # noqa: E402  (doom_indefinite/common.py)

MASK = 0xFFFFFFFF
READ, PRTF, PUTCHAR = C.READ, C.PRTF, C.PUTCHAR
HEX = frozenset(b"0123456789abcdef")
_HEXDIG = b"0123456789abcdefABCDEF"
_FROMHEX_WS = frozenset(b"\t\n\x0b\x0c\r ")      # what bytes.fromhex skips between pairs


def fromhex_step(hx, seg):
    """Incremental validity of ``bytes.fromhex(line.decode("ascii"))`` over a line fed in
    pieces.  hx: 0 = expecting the first digit of a pair (whitespace allowed), 1 =
    expecting the second digit, 2 = already invalid (fromhex / the ascii decode raises).
    The line is valid iff the final state is 0.  (Grammar measured on CPython: ASCII
    whitespace 9-13 and 32 only between pairs; any other byte, incl. non-ASCII, raises.)"""
    if hx == 2 or not seg:
        return hx
    if not seg.translate(None, _HEXDIG):              # pure hex digits: parity only
        return (hx + len(seg)) & 1
    for c in seg:
        if c in _HEXDIG:
            hx ^= 1
        elif c in _FROMHEX_WS and hx == 0:
            continue
        else:
            return 2
    return hx


# --------------------------------------------------------------------------- #
# host rules (the program-visible part of common.Host)
# --------------------------------------------------------------------------- #
class LiteHost:
    def __init__(self, st=None, loop_script=True):
        self.loop_script = loop_script
        if st is None:
            st = (C.batch_for_frame(0, loop_script), b"", 0, 0, 0, b"", b"", 0)
        if len(st) == 7:            # pre-fix seam state (no fromhex state): only exact if
            if st[4] != len(st[5]):  # the whole current line is still in the prefix
                raise ValueError("7-tuple LiteHost state without fromhex state mid-line")
            st = tuple(st) + (fromhex_step(0, bytes(st[5])),)
        (p, o, self.frames, self.stdin_reads, self.line_len, pre, tail, self.hx) = st
        self.pending, self.owed = bytearray(p), bytearray(o)
        self.prefix, self.tail = bytearray(pre), bytes(tail)
        self.seen = 0                      # index into the executor's stdout buffer

    def read_stdin(self, n):               # == common.Host.read_stdin
        chunk = bytes(self.pending[:n])
        del self.pending[:len(chunk)]
        self.pending += self.owed
        del self.owed[:]
        self.stdin_reads += 1
        return chunk

    def after_output(self, buf):           # == common.Host.after_output (frame events)
        """Frame events of common.Host.after_output, including its failure: Host decodes a
        frame-shaped line with ``bytes.fromhex(line.decode("ascii"))`` and RAISES on a
        line that is not valid hex (the serial run aborts); this raises the same
        ValueError (proof job ca-verify-e1m1-fromhex-cex; regression
        analysis/speculation_all/soundness_regress/fromhex.py).  ``hx`` (the incremental
        fromhex state of the current line) is part of the seam state."""
        data = self.tail + bytes(buf[self.seen:])
        self.seen = len(buf)
        self.tail = b""
        i = 0
        while True:
            nl = data.find(b"\n", i)
            seg = data[i:] if nl < 0 else data[i:nl]
            if len(self.prefix) < 64:
                self.prefix += seg[:64 - len(self.prefix)]
            self.line_len += len(seg)
            self.hx = fromhex_step(self.hx, seg)
            if nl < 0:
                return
            if self.line_len >= 100000 and all(c in HEX for c in self.prefix[:64]):
                if self.hx != 0:
                    raise ValueError("frame-shaped line is not valid hex: the serial "
                                     "common.Host.after_output raises (bytes.fromhex)")
                self.frames += 1
                self.owed += C.batch_for_frame(self.frames, self.loop_script)
            self.line_len = 0
            self.prefix = bytearray()
            self.hx = 0
            i = nl + 1

    def state(self, buf):
        return (bytes(self.pending), bytes(self.owed), int(self.frames),
                int(self.stdin_reads), int(self.line_len), bytes(self.prefix),
                self.tail + bytes(buf[self.seen:]), int(self.hx))


# --------------------------------------------------------------------------- #
# draft (untrusted): the interactive plain-bytes reference + byte-delta recorder
# --------------------------------------------------------------------------- #
def make_draft(tcode, data, stack_top):
    Ref = C.make_reference_class()

    class DraftE1(Ref):
        def __init__(self):
            self.delta = {}
            super().__init__(tcode, data, stack_top)
            self.host = LiteHost()
            self.next_fd = getattr(self, "next_fd", 3)

        def ww(self, a, v):
            a &= MASK
            v &= MASK
            d = self.delta
            d[a] = v & 0xFF
            d[(a + 1) & MASK] = (v >> 8) & 0xFF
            d[(a + 2) & MASK] = (v >> 16) & 0xFF
            d[(a + 3) & MASK] = (v >> 24) & 0xFF
            self.flat.ww(a, v)

        def wb(self, a, b):
            self.delta[a & MASK] = b & 0xFF
            self.flat.wb(a, b)

        def syscall(self, op, argv):
            if op == READ and argv[0] == 0:
                chunk = self.host.read_stdin(argv[2])
                for i, b in enumerate(chunk):
                    self.wb(argv[1] + i, b)
                return len(chunk)
            r = super(Ref, self).syscall(op, argv)        # FlatM3's syscall
            if op == PUTCHAR or op == PRTF:
                self.host.after_output(self.stdout)
            return r

    return DraftE1()


def draft_ext(dr):
    return (tuple(sorted((int(fd), DV.fd_path(f), int(f.tell()))
                         for fd, f in dr.files.items())), int(dr.next_fd),
            dr.host.state(dr.stdout))


# --------------------------------------------------------------------------- #
# lanes: doom_verify.LaneVerifier with the interactive I/O class and host seam state
# --------------------------------------------------------------------------- #
def make_e1_class(base):
  class E1LaneVerifier(base):
      def __init__(self, tcode, B, K):
          super().__init__(tcode, B, K)
          base = self.IOcls

          class InteractiveIO(base):                       # == common._make_io
              def dispatch(self, op, ax, imm, mem_shim, pop):
                  if op == READ:
                      argc = int(imm or 0)
                      sp = int(self._cur_sp)

                      def arg(i):
                          return mem_shim.load_int(sp + 8 * (argc - 1 - i), 4) & MASK
                      if arg(0) == 0:
                          chunk = self._host.read_stdin(arg(2))
                          self._vm.mem.io_write_bytes(arg(1), chunk)
                          return len(chunk)
                  r = super().dispatch(op, ax, imm, mem_shim, pop)
                  if op == PUTCHAR or op == PRTF:
                      self._host.after_output(self.stdout)
                  return r
          self.IOcls = InteractiveIO

      def _lane_io(self, b, ext):
          fds, next_fd, host = ext
          io, shim = super()._lane_io(b, (fds, next_fd))
          io._host = LiteHost(host)
          return io, shim

      def verify_round(self, pages, start, ext0, states, segs, end_ext):
          # lanes without I/O keep their seed ext; _io_ext needs the host for lanes with I/O
          return super().verify_round(pages, start, ext0, states, segs, end_ext)

      @staticmethod
      def _io_ext(io):
          fds = tuple(sorted((int(fd), DV.fd_path(f), int(f.tell()))
                             for fd, f in io._doom_fds.items()))
          return (fds, int(io._next_fd), io._host.state(io.stdout))
  return E1LaneVerifier


E1LaneVerifier = make_e1_class(DV.LaneVerifierFp32 if DV.MACHINE == "fp32" else DV.LaneVerifier)


def worker(wid, tcode, B, K, pages0, wad_dir, q_in, q_out, machine="fp64"):
    os.environ["OMP_NUM_THREADS"] = "1"
    DV.WAD_DIR = wad_dir
    base = DV.LaneVerifierFp32 if machine == "fp32" else DV.LaneVerifier
    lv = make_e1_class(base)(tcode, B, K)
    pages = {k: bytearray(v) for k, v in pages0.items()}
    t_ver = 0.0
    while True:
        msg = q_in.get()
        if msg is None:
            break
        r, start, ext0, states, segs, end_ext = msg
        if states is not None:
            t0 = time.perf_counter()
            res = lv.verify_round(pages, start, ext0, states, segs, end_ext)
            t_ver += time.perf_counter() - t0
            res.update(round=r, worker=wid, verify_s=time.perf_counter() - t0,
                       t_done=time.time())
            q_out.put(res)
        DV.apply_deltas(pages, [g["delta"] for g in segs])
    q_out.put(dict(worker_done=wid, verify_s_total=t_ver,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))


def frame_hashes(stream):
    """common.Host's frame rule on a byte stream -> [(frame index, sha256(pixels),
    byte offset of the newline)]."""
    out, start, k = [], 0, 0
    while True:
        nl = stream.find(b"\n", start)
        if nl < 0:
            return out
        line = stream[start:nl]
        if len(line) >= 100000 and all(c in HEX for c in line[:64]):
            out.append((k, hashlib.sha256(bytes.fromhex(line.decode("ascii"))).hexdigest(), nl))
            k += 1
        start = nl + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10 ** 10)
    ap.add_argument("--frames", type=int, default=0, help="stop after the draft's frame N")
    ap.add_argument("--max-draft-wall", type=float, default=0.0,
                    help="stop DRAFTING after this many seconds (rounds already drafted are "
                         "still verified); the report counts only whole verified frames")
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tamper", default="",
                    help="inbyte@SEG (wrong pending input at a seam) | drain@SEG (wrong "
                         "frame count at a seam) | sdiv@STEP (wrong AX after the first "
                         "DIV/MOD at or after STEP) | reg@STEP | mem@STEP")
    ap.add_argument("--machine", choices=("fp64", "fp32"), default="fp64")
    ap.add_argument("--json", required=True)
    ap.add_argument("--ckpt-dir", default=None,
                    help="opt-in resume: write a checkpoint of the VERIFIED state every --ck-every s at a "
                         "quiescent point (all drafted rounds verified); a rerun with the same dir resumes")
    ap.add_argument("--ck-every", type=float, default=1800.0)
    a = ap.parse_args()
    assert a.machine == DV.MACHINE
    a.json = os.path.abspath(a.json)
    from translate_signed import translate_doom_signed
    import run_loop as RL
    t_all = time.perf_counter()
    h0 = DV.host_state()
    code, data, argc_at, hdr = C.load_c4img(C.IMG)
    # signed-DIV/MOD machine (LLMVM_SIGNED_DIVMOD=1 + C4_FP64_PKG = llmvm-fp64 version 3):
    # DIV/MOD run natively, the stream carries no signed-divide bridge (docs/SIGNED_DIVMOD.md)
    SDM = C.SIGNED_DIVMOD
    tcode, _src = translate_doom_signed(code, argc_at, bridge=not SDM)
    print(f"signed_divmod={SDM} bridge={not SDM} package={os.environ.get('C4_FP64_PKG', 'default')}",
          flush=True)
    os.chdir(C.WAD_DIR)
    # ---- C0: the boot state, built here by the serial runner's own constructor -------
    vm0, ref0, adapter = C.build(tcode, data, a.machine, hdr["stack_top"])
    dg_m, dg_r = RL.machine_digest(vm0, adapter), RL.ref_digest(ref0)
    if dg_m != dg_r:
        raise SystemExit(f"C0 REJECT: machine boot {dg_m[:16]} != reference boot {dg_r[:16]}")
    pages0 = {k: bytes(v) for k, v in vm0.mem.core[0].snapshot_nonzero().items()}
    regs0 = tuple(int(x) for x in adapter.regs(vm0))
    hs = vm0.io._host
    assert (bytes(hs.pending), bytes(hs.owed), hs.frames, hs.stdin_reads) == \
        (C.batch_for_frame(0), b"", 0, 0)
    ext_boot = ((), int(vm0.io._next_fd), LiteHost().state(b""))
    assert len(vm0.io.stdout) == 0 and not vm0.io._doom_fds
    del vm0, ref0
    print(f"C0: boot digest {dg_m[:16]} (machine == reference); image {hdr['sha256'][:16]}; "
          f"{len(tcode)} translated instructions", flush=True)
    want = C.ref_frames()        # C4_DOOM_REF_JSON (opt-in) or the committed image's reference

    dr = make_draft(tcode, data, hdr["stack_top"])
    D.ext_state = draft_ext                         # run_round records our seam state
    assert draft_ext(dr) == ext_boot, (draft_ext(dr), ext_boot)

    # ---- opt-in resume (analysis/runtime_w8/ckpt.py): the lanes start from the checkpoint's
    # verified state (pages, regs, seam state) exactly as they start from the boot state
    sys.path.insert(0, os.path.join(REPO, "analysis", "runtime_w8"))
    import ckpt as CK
    ck_path = os.path.join(os.path.abspath(a.ckpt_dir), "e1m1_verify.ckpt") if a.ckpt_dir else None
    ck, ck_sha = (CK.load(ck_path) if ck_path else (None, None))
    r0 = 0
    prev = dict(acc=0, io_steps=0, stream=b"", frames=[], wall=0.0, draft_s=0.0, resumes=[])
    mpages = None
    if ck_path:
        os.makedirs(os.path.dirname(ck_path), exist_ok=True)
        mpages = {k: bytearray(v) for k, v in pages0.items()}
    if ck is not None:
        assert ck["args"] == [a.machine, a.B, a.K, hdr["sha256"], C.REF_JSON, os.environ.get("C4_DOOM_KEYS")], \
            "checkpoint belongs to a different run"
        assert ck["boot_digest"] == dg_m
        CK.restore_draft(dr, ck["draft"])
        pages0 = ck["pages"]
        mpages = {k: bytearray(v) for k, v in pages0.items()}
        regs0, ext_boot = tuple(ck["start"]), ck["ext0"]
        r0 = ck["r"]
        prev = ck["prev"]
        prev["resumes"] = prev["resumes"] + [dict(at_steps=ck["done"], ckpt_sha256=ck_sha)]
        print(f"RESUME from {ck_path} (sha {ck_sha[:16]}): {ck['done']:,} verified steps, round {r0}, "
              f"draft frames {dr.host.frames}", flush=True)
    ctx = mp.get_context("fork")
    q_out = ctx.Queue()
    qs = [ctx.Queue(maxsize=16) for _ in range(a.workers)]
    procs = [ctx.Process(target=worker, args=(w, tcode, a.B, a.K, pages0, C.WAD_DIR, qs[w], q_out, a.machine))
             for w in range(a.workers)]
    for p in procs:
        p.start()
    tamper = a.tamper.split("@") if a.tamper else None
    tdone = False
    t_draft = 0.0
    r = r0
    done = ck["done"] if ck is not None else 0
    start, ext0 = regs0, ext_boot
    t_last_ck = time.time()
    res, wd = {}, []
    round_meta = []
    t_wall0 = time.time()
    t0_epoch = prev.get("t0_epoch", t_wall0)          # wall-clock origin of the whole (resumed) run

    def frames_of(stream, round_done_t):
        """frames of the verified stream; timings are wall-clock from the run's first start (frames
        verified before a resume keep the timings recorded at the checkpoint)."""
        out = []
        old = prev["frames"]
        prev_t = t0_epoch
        for k, sha, nl in frame_hashes(bytes(stream)):
            if k < len(old):
                out.append(old[k])
                prev_t = t0_epoch + old[k]["verified_by_wall_s"]
                continue
            t_v = next(t for (blen, t, _acc) in round_done_t if blen > nl)
            step_at = next(_acc for (blen, t, _acc) in round_done_t if blen > nl)
            out.append(dict(frame=k, sha256=sha, committed_c4vm32_sha256=want.get(k),
                            equals_committed=(sha == want[k]) if k in want else None,
                            verified_by_wall_s=round(t_v - t0_epoch, 1),
                            wall_since_previous_frame_s=round(t_v - prev_t, 1),
                            verified_steps_at_round_end=step_at))
            prev_t = t_v
        return out

    def drain_results(block=False):
        while True:
            try:
                m = q_out.get(block=block, timeout=1 if block else None) if block else q_out.get_nowait()
            except Exception:
                return
            if "worker_done" in m:
                wd.append(m)
            else:
                res[m["round"]] = m
            block = False

    while done < a.steps:
        if a.frames and dr.host.frames >= a.frames:
            break
        if a.max_draft_wall and time.time() - t_wall0 > a.max_draft_wall:
            print(f"draft wall budget {a.max_draft_wall:.0f}s reached at {done:,} steps, "
                  f"draft frames {dr.host.frames}", flush=True)
            break
        t0 = time.perf_counter()
        _s, states, segs, end_ext, _io = D.run_round(dr, tcode, None, a.B, a.K, a.steps - done)
        t_draft += time.perf_counter() - t0
        if len(states) == 0:
            break
        if tamper and not tdone:
            kind, at = tamper[0], int(tamper[1])
            lo, hi = done, done + len(states)
            if kind in ("inbyte", "drain") and lo < at * a.K < hi:
                g = segs[at - lo // a.K]
                fds, nfd, h = g["ext"]
                h = list(h)
                if kind == "inbyte":
                    p = bytearray(h[0]) or bytearray(b"\x00")
                    p[0] ^= 0x01
                    h[0] = bytes(p)
                else:
                    h[2] += 1
                g["ext"] = (fds, nfd, tuple(h))
                tdone = True
            if kind == "sdiv" and hi > at:
                pre_pc = np.concatenate([[start[0]], states[:-1, 0]])
                for t in range(max(0, at - lo), len(states)):
                    if tcode[int(pre_pc[t])][0] in (28, 29):
                        states[t, 1] ^= 0x1
                        print(f"TAMPER sdiv: window step {lo + t} (op {tcode[int(pre_pc[t])][0]})",
                              flush=True)
                        tdone = True
                        break
            if kind == "reg" and lo <= at < hi:
                states[at - lo, 1] ^= 0x100
                tdone = True
            if kind == "mem" and lo <= at < hi:
                g = segs[(at - lo) // a.K]
                if g["delta"]:
                    k0 = next(iter(g["delta"]))
                    g["delta"][k0] = (g["delta"][k0] + 1) & 0xFF
                    tdone = True
        w = r % a.workers
        for j in range(a.workers):
            qs[j].put((r, start, ext0, states if j == w else None, segs, end_ext))
        round_meta.append(dict(round=r, steps=len(states), draft_frames=dr.host.frames,
                               t_drafted=time.time()))
        start = tuple(int(x) for x in states[-1])
        ext0 = end_ext
        done += len(states)
        r += 1
        if mpages is not None:
            DV.apply_deltas(mpages, [g["delta"] for g in segs])
        drain_results()
        bad = [m for m in res.values() if m["why"] is not None or m["prefix"] < m["n"]]
        if bad and not a.tamper:
            print(f"EARLY STOP: round {bad[0]['round']} failed: {bad[0]['why']}", flush=True)
            break
        if r % 50 == 0:
            print(f"  drafted {done:,} steps, {r} rounds, draft frames {dr.host.frames}, "
                  f"verified rounds {len(res)}, {time.time() - t_wall0:.0f}s", flush=True)
        if ck_path and time.time() - t_last_ck > a.ck_every and not a.tamper:
            while any(i not in res for i in range(r0, r)):     # quiescent: every round verified
                drain_results(block=True)
            bad = [m for m in res.values() if m["why"] is not None or m["prefix"] < m["n"]]
            if bad:
                print(f"EARLY STOP: round {bad[0]['round']} failed: {bad[0]['why']}", flush=True)
                break
            acc_c = prev["acc"] + sum(res[i]["prefix"] for i in range(r0, r))
            assert acc_c == done
            stream_c = bytes(prev["stream"]) + b"".join(res[i]["stdout"] for i in range(r0, r))
            rdt, a_c, s_l, t_c = [], prev["acc"], len(prev["stream"]), t_wall0
            for i in range(r0, r):
                a_c += res[i]["prefix"]
                s_l += len(res[i]["stdout"])
                t_c = max(t_c, res[i]["t_done"])
                rdt.append((s_l, t_c, a_c))
            frames_c = frames_of(stream_c, rdt)
            sha_c = CK.save(ck_path, dict(
                args=[a.machine, a.B, a.K, hdr["sha256"], C.REF_JSON, os.environ.get("C4_DOOM_KEYS")],
                boot_digest=dg_m, draft=CK.draft_state(dr), pages={k: bytes(v) for k, v in mpages.items()},
                start=start, ext0=ext0, r=r, done=done,
                prev=dict(acc=acc_c, io_steps=prev["io_steps"] + sum(res[i]["io_steps"] for i in range(r0, r)),
                          stream=stream_c, frames=frames_c, t0_epoch=t0_epoch, wall=prev["wall"] + time.perf_counter() - t_all,
                          draft_s=prev["draft_s"] + t_draft, resumes=prev["resumes"])))
            t_last_ck = time.time()
            print(f"CHECKPOINT {ck_path} sha {sha_c[:16]}: {done:,} verified steps, round {r}, "
                  f"draft frames {dr.host.frames}", flush=True)
    for q in qs:
        q.put(None)
    while len(wd) < a.workers:
        drain_results(block=True)
    for p in procs:
        p.join()
    wall = time.perf_counter() - t_all + prev["wall"]
    t_draft += prev["draft_s"]
    acc, first_fail, io_steps = prev["acc"], None, prev["io_steps"]
    stream = bytearray(prev["stream"])
    round_done_t = [(len(stream), t_wall0, acc)] if stream else []
    t_ok = t_wall0
    for i in range(r0, r):
        m = res[i]
        acc += m["prefix"]
        io_steps += m["io_steps"]
        stream += m["stdout"]
        t_ok = max(t_ok, m["t_done"])                 # rounds 0..i all verified by then
        round_done_t.append((len(stream), t_ok, acc))
        if m["why"] is not None or m["prefix"] < m["n"]:
            first_fail = dict(round=i, window_step=acc, **(m["why"] or {}))
            break
    complete = first_fail is None and acc == done
    frames = frames_of(stream, round_done_t)
    rep = dict(
        what=f"sound speculate-and-verify of the LOOPING E1M1 image ({os.path.basename(C.IMG)}) "
             f"on the shipped {a.machine} machine from boot: signed-divide translated stream; lanes "
             "call the package's own step code; I/O per lane through the serial boundary code + the "
             "interactive host rules as checked seam state",
        machine=a.machine, package=DV.package_info(a.machine),
        verifier_git_head=DV._git_head(),
        resumes=prev["resumes"], checkpoint_dir=a.ckpt_dir,
        signed_divmod=SDM, bridge=not SDM, fp64_package=os.environ.get('C4_FP64_PKG', 'default'),
        image=hdr, image_path=C.IMG, ref_json=C.REF_JSON, boot_digest=dg_m, translated_instructions=len(tcode), B=a.B, K=a.K,
        workers=a.workers, rounds=r, tamper=a.tamper or None,
        steps_drafted=done, accepted_steps=acc, all_accepted=complete,
        first_failure=first_fail, io_steps_executed_by_lanes=io_steps,
        verified_stdout_bytes=len(stream), draft_stdout_bytes=len(dr.stdout),
        verified_stdout_equals_draft=bytes(stream) == bytes(dr.stdout),
        frames_verified=len(frames),
        frames_equal_committed=sum(1 for f in frames if f["equals_committed"]),
        frames_with_committed_reference=sum(1 for f in frames if f["equals_committed"] is not None),
        frames=frames, wall_s=wall, draft_s=t_draft,
        accepted_steps_per_s=acc / wall, draft_steps_per_s=done / max(t_draft, 1e-9),
        verify_cpu_s=[w["verify_s_total"] for w in wd],
        worker_peak_rss_mib=[w["peak_rss_mib"] for w in wd],
        main_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        host_start=h0, host_end=DV.host_state())
    print(json.dumps({k: v for k, v in rep.items()
                      if k not in ("host_start", "host_end", "image")}, indent=1), flush=True)
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump(rep, open(a.json, "w"), indent=1)
    if a.tamper:
        print("NEGATIVE CONTROL", "REJECTED" if not complete else "ACCEPTED (BAD)",
              first_fail)


if __name__ == "__main__":
    main()
