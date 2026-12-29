"""The Doom verify loop with the fast draft's RECORDS (round 8, opt-in NS_LOOP=4; needs NS_DRAFT_PROC=1).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.21

fast_verify3.PipelinedVerifier2 (loop v3), with the draft in fastdraft's records mode:

  * the drafter process (fastdraft.FastDraftProc, mode "records": fast pass + parallel expanders) writes 32 bytes per VM
    step into page-locked shared-memory slots; the main thread uploads a chunk's records (32 instead of 70 bytes per
    step over PCIe) and ONE device kernel (cuda/fdx.cu `expand`) writes the chunk's tokens D = [prev, tokens...]: the
    network is teacher-forced on D[0:t+1] and its predictions are compared with D[1:t+2] ON THE DEVICE (`mismatch`:
    the first differing index, atomicMin); 8 bytes come back per chunk instead of the predictions;
  * the host thread checks that index (a difference FAILS the run at that stream index, as loop v3 does; the token
    values are fetched for the record), then decodes the accepted step's memory writes from the RECORDS (fastdraft.c
    fd_dec_*: the same rule as hostdec.c -- opcode of the previous row's pc decides SC's byte store -- on the fields
    the device turned into the accepted tokens; rec -> tokens is injective on them), runs every request with the
    host's own tool on that memory and compares its answer with the draft's (as v3), and hashes the token stream
    (expanded on the host from the same records: the same bytes, the same chained sha256 as v3's).
    NS_FD_HOSTDEC=tokens: the decode is v3's own (hostdec.c on the host-expanded tokens) -- the full-decode mode.

Why the reported frames and stdout come from accepted tokens: every token the network was fed and every prediction it
made were compared on the device (pred[i] == D[i+1] for every i of the chunk); D is expand(records) computed by the
device; so the records' fields ARE the accepted tokens' fields.  The host's memory is the fold of those writes plus
the tool's own deliveries, and frames / stdout are what the host's tool computes from that memory.  The draft's
tool answers are used only as the input rows already fed (merged chunks, as v3); each is recomputed by the host and a
difference fails the run.
"""
from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np
import torch

from . import codec as C
from . import doom_frames as D
from .fast_verify3 import PipelinedVerifier2, host_frames_native

F = C.FRAME
_FDX = None


def fdx():
    global _FDX
    if _FDX is None:
        from .gpu_frames2 import load_ext
        _FDX = load_ext("fd_fdx", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "fdx.cu"))
    return _FDX


IDS = None


def ids():
    global IDS
    if IDS is None:
        from .fastdraft import IDS as I
        IDS = [int(x) for x in I]
    return IDS


def page_table(host):
    """(pages dict, uint64[65536] pointers, kept arrays) over the host's memory pages; rebuilt if the dict object was
    replaced, extended with pages others added (Mem.wb, host_frames_*: pages are only ever ADDED, never replaced)"""
    pages = host.mem.pages
    pt = getattr(host, "_fd_pt", None)
    if pt is None or pt[0] is not pages:
        pt = host._fd_pt = (pages, np.zeros(65536, np.uint64), {})
    _, ptrs, keep = pt
    if len(keep) != len(pages):
        for key, p in pages.items():
            if key not in keep:
                a = np.frombuffer(p, np.uint8)
                keep[key] = a
                ptrs[key] = a.ctypes.data
    return pt


class HostPrintf:
    """the host tool's PRTF through fastdraft.c fd_printf_pg on the host's own memory pages (trusted host code, the
    same formatting as doom_frames.printf for the conversions it handles; anything else: the python printf).
    NS_FD_PRINTF_CHECK=1: every call is also formatted by doom_frames.printf and compared (a difference raises)."""

    def __init__(self, host):
        from .fastdraft import lib
        self.host, self.L = host, lib()
        self.tool = host.tool
        self.orig = self.tool.handle
        self.buf = np.empty(1 << 22, np.uint8)
        self.fmt = np.empty(1 << 16, np.uint8)
        self.argv = np.empty(1 << 16, np.uint32)
        self.check = os.environ.get("NS_FD_PRINTF_CHECK") == "1"
        self.n_native = self.n_python = self.n_checked = 0
        self.tool.handle = self.handle

    def handle(self, op, argc, sp, mem):
        if op != D.PRTF or mem is not self.host.mem or argc < 1 or argc > len(self.argv):
            return self.orig(op, argc, sp, mem)
        t = self.tool
        _, ptrs, _ = page_table(self.host)
        argv = self.argv[:argc]
        self.L.fd_argv_pg(ptrs.ctypes.data, sp & D.M32, t.slot, argc, argv.ctypes.data)
        k = self.L.fd_printf_pg(ptrs.ctypes.data, argv.ctypes.data, argc, self.buf.ctypes.data, len(self.buf),
                                self.fmt.ctypes.data)
        if k < 0:
            self.n_python += 1
            return self.orig(op, argc, sp, mem)
        out = self.buf[:k].tobytes()
        if self.check:
            ref = D.printf(mem, [mem.rw(sp + t.slot * (argc - 1 - j)) for j in range(argc)])
            if ref != out:
                raise AssertionError("host native printf differs from doom_frames.printf")
            self.n_checked += 1
        self.n_native += 1
        t.n_calls += 1
        t.stdout += out
        return (len(out) & D.M32).to_bytes(4, "little")

    def restore(self):
        self.tool.handle = self.orig


def host_records(host, recs):
    """host_frames_native on records: the same memory writes (stream order), stdout bytes, request and prev_pc"""
    from .fastdraft import lib
    assert not host.frame, "records mode: a partial frame on the host"
    recs = np.ascontiguousarray(recs, np.uint32)
    k = recs.shape[0]
    if k == 0:
        return None
    ops = getattr(host, "_ops32", None)
    if ops is None:
        ops = host._ops32 = np.ascontiguousarray([c.op for c in host.code], np.int32)
    L = lib()
    pages = host.mem.pages
    _, ptrs, keep = page_table(host)
    put = getattr(host, "_fd_put", None)
    if put is None or len(put) < k:
        put = host._fd_put = np.empty(max(k, 1 << 18), np.uint8)
    while True:
        m = L.fd_dec_apply2(recs.ctypes.data, k, int(host.prev_pc), ops.ctypes.data, len(ops), D.SC, ptrs.ctypes.data,
                            put.ctypes.data)
        if m == -1:
            raise IndexError("record decode: an opcode index out of range")
        if m >= 0:
            break
        key = -2 - m                             # a page not in the table: the dict's (added by others) or a new one
        p = pages.get(key)
        if p is None:
            p = pages[key] = bytearray(65536)
        a = np.frombuffer(p, np.uint8)
        keep[key] = a
        ptrs[key] = a.ctypes.data
    if m:
        host.stdout.extend(put[:m].tobytes())
    req = None
    if recs[-1, 7] & 4:
        pc = int(recs[-2, 0]) if k >= 2 else int(host.prev_pc)
        req = ("req", host.code[pc].op, host.code[pc].imm, int(recs[-1, 2]))
    host.prev_pc = int(recs[-1, 0])
    return req


def host_records_st(host, recs, st, a, b):
    """(round 12) host_records(host, recs[a:b]) from the scanned entries `st` (uint32 (m, 5), fastdraft.c fd_dec_scan over
    the whole chunk, record order): the same memory writes in the same order, the same stdout bytes, request and
    prev_pc.  Only the entries of records [a, b) and the range's last two records are read."""
    from .fastdraft import lib
    assert not host.frame, "records mode: a partial frame on the host"
    k = b - a
    if k <= 0:
        return None
    ops = getattr(host, "_ops32", None)
    if ops is None:
        ops = host._ops32 = np.ascontiguousarray([c.op for c in host.code], np.int32)
    L = lib()
    pages = host.mem.pages
    _, ptrs, keep = page_table(host)
    lo, hi = (int(x) for x in np.searchsorted(st[:, 0], [a, b]))
    sub = np.ascontiguousarray(st[lo:hi])
    m_ = hi - lo
    put = getattr(host, "_fd_put", None)
    if put is None or len(put) < m_:
        put = host._fd_put = np.empty(max(m_, 1 << 18), np.uint8)
    while True:
        m = L.fd_dec_apply_st(sub.ctypes.data, m_, int(host.prev_pc), ops.ctypes.data, len(ops), D.SC, ptrs.ctypes.data,
                              put.ctypes.data)
        if m == -1:
            raise IndexError("record decode: an opcode index out of range")
        if m >= 0:
            break
        key = -2 - m
        pg = pages.get(key)
        if pg is None:
            pg = pages[key] = bytearray(65536)
        arr = np.frombuffer(pg, np.uint8)
        keep[key] = arr
        ptrs[key] = arr.ctypes.data
    if m:
        host.stdout.extend(put[:m].tobytes())
    req = None
    if recs[b - 1, 7] & 4:
        pc = int(recs[b - 2, 0]) if k >= 2 else int(host.prev_pc)
        req = ("req", host.code[pc].op, host.code[pc].imm, int(recs[b - 1, 2]))
    host.prev_pc = int(recs[b - 1, 0])
    return req


def _cpu_list(spec):
    """'16-23,48' -> {16, ..., 23, 48} (empty: no pinning)"""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def hash_records(V, recs, ntok):
    """V._hash_fast(tokens) for the ntok tokens the records expand to, without the whole token array: each 2*HBLOCK-byte
    block is expanded (fastdraft.c fd_expand_range) into a thread's cache-sized buffer and hashed there (a pool of
    NS_HASH_THREADS threads; ctypes and hashlib release the interpreter lock); the chain is folded in block order.
    The same bytes, the same chained sha256 values as _hash_fast."""
    import hashlib
    import threading
    from .doom_gpu import HBLOCK
    from .fastdraft import IDS, lib
    L = lib()
    recs = np.ascontiguousarray(recs, np.uint32)
    rp, nrec, BT = recs.ctypes.data, recs.shape[0], HBLOCK
    o = 0
    if V.hb:
        take = min((2 * BT - len(V.hb)) // 2, ntok)
        buf = np.empty(take, np.uint16)
        L.fd_expand_range(IDS.ctypes.data, rp, nrec, 0, take, buf.ctypes.data)
        V.hb += buf.tobytes()
        o = take
        if len(V.hb) < 2 * BT:
            return
        V.S["H"] = hashlib.sha256(bytes.fromhex(V.S["H"]) + hashlib.sha256(V.hb).digest()).hexdigest()
        V.hb = bytearray()
    nb = (ntok - o) // BT
    if nb:
        tl = getattr(V, "_fd_tls", None)
        if tl is None:
            tl = V._fd_tls = threading.local()

        def dig(j):
            b = getattr(tl, "buf", None)
            if b is None:
                b = tl.buf = np.empty(BT, np.uint16)
            L.fd_expand_range(IDS.ctypes.data, rp, nrec, o + j * BT, o + (j + 1) * BT, b.ctypes.data)
            return hashlib.sha256(memoryview(b).cast("B")).digest()
        PC = int(os.environ.get("NS14_HASH_PIECE", "0"))      # (round 14) tokens per piece (a divisor of BT), 0 = one 2 MB buffer
        if PC > 0 and BT % PC == 0:
            def dig(j, o=o):                                   # the same bytes in the same order -> the same digest (SHA-256 is a
                b = getattr(tl, "pbuf", None)                  # stream hash); the thread's buffer is PC tokens instead of BT
                if b is None:
                    b = tl.pbuf = np.empty(PC, np.uint16)
                h = hashlib.sha256()
                mv_ = memoryview(b).cast("B")
                t0_ = o + j * BT
                for q in range(0, BT, PC):
                    L.fd_expand_range(IDS.ctypes.data, rp, nrec, t0_ + q, t0_ + q + PC, b.ctypes.data)
                    h.update(mv_)
                return h.digest()
        nt = int(os.environ.get("NS_HASH_THREADS", "0"))
        if nt > 1 and nb > 1:
            pool = getattr(V, "_hpool", None)
            if pool is None:
                from concurrent.futures import ThreadPoolExecutor
                cpus = _cpu_list(os.environ.get("NS14_HASH_CPUS", ""))
                if cpus:           # (round 12) the hash threads on their own cores (not the worker's / drafter's)
                    pool = V._hpool = ThreadPoolExecutor(nt, initializer=lambda: os.sched_setaffinity(0, cpus))
                else:
                    pool = V._hpool = ThreadPoolExecutor(nt)
            ds = list(pool.map(dig, range(nb)))
        else:
            ds = [dig(j) for j in range(nb)]
        H = bytes.fromhex(V.S["H"])
        for d in ds:
            H = hashlib.sha256(H + d).digest()
        V.S["H"] = H.hex()
        o += nb * BT
    if o < ntok:
        buf = np.empty(ntok - o, np.uint16)
        L.fd_expand_range(IDS.ctypes.data, rp, nrec, o, ntok, buf.ctypes.data)
        V.hb += buf.tobytes()


_SHA = []


def native_sha256():
    """OpenSSL's SHA256 for fastdraft.c, or None (no libcrypto, or a digest of the test inputs differs from hashlib.sha256's):
    (sha, lc, init, update, final) = the addresses of SHA256(data, len, out) (fd_hash_blocks; used with NS14_HASH_NATIVE=1)
    and of SHA256_Init / SHA256_Update / SHA256_Final (fd_hash_pieces; used with NS14_HASH_PIECE > 0, round 14).  The
    pieces path is validated through fd_hash_pieces itself on synthetic records (one to three pieces, a block not starting
    at a record) against hashlib's digest of the same tokens."""
    if _SHA:
        return _SHA[0]
    fn = None
    try:
        import ctypes as ct
        import ctypes.util
        import hashlib
        lc = ct.CDLL(ctypes.util.find_library("crypto"))
        f, fi, fu, ff = lc.SHA256, lc.SHA256_Init, lc.SHA256_Update, lc.SHA256_Final
        f.restype = ct.c_void_p
        f.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
        fi.restype = ct.c_int
        fi.argtypes = [ct.c_void_p]
        fu.restype = ct.c_int
        fu.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        ff.restype = ct.c_int
        ff.argtypes = [ct.c_void_p, ct.c_void_p]
        ok = True
        for msg in (b"", b"abc", bytes(range(256)) * 9000):
            out = ct.create_string_buffer(32)
            f(msg, len(msg), out)
            ok = ok and out.raw == hashlib.sha256(msg).digest()
        if ok:
            from .fastdraft import IDS, lib
            L = lib()
            recs_ = np.random.default_rng(1).integers(0, 2 ** 16, size=(2000, 8), dtype=np.uint32)
            recs_[:, 7] = 0
            ref_ = np.empty(2000 * 35 + 1, np.uint16)
            ai, au, af = (ct.cast(x, ct.c_void_p).value for x in (fi, fu, ff))
            for t0_, ntok_, pc_ in ((0, 35, 7), (0, 35 * 1000 - 3, 64), (0, 2000 * 35, 97), (37, 35 * 1500 - 37 + 1, 13)):
                buf_ = np.empty(pc_, np.uint16)
                dig_ = np.empty(32, np.uint8)
                L.fd_expand_range(IDS.ctypes.data, recs_.ctypes.data, 2000, t0_, t0_ + ntok_, ref_.ctypes.data)
                r_ = L.fd_hash_pieces(IDS.ctypes.data, recs_.ctypes.data, 2000, t0_, t0_ + ntok_, pc_, buf_.ctypes.data,
                                       ai, au, af, dig_.ctypes.data)
                ok = ok and r_ == 0 and dig_.tobytes() == hashlib.sha256(ref_[:ntok_].tobytes()).digest()
        if ok:
            fn = (ct.cast(f, ct.c_void_p).value, lc, ct.cast(fi, ct.c_void_p).value, ct.cast(fu, ct.c_void_p).value,
                  ct.cast(ff, ct.c_void_p).value)
    except Exception:                     # noqa: BLE001
        fn = None
    _SHA.append(fn)
    return fn


class StreamHashStale(RuntimeError):
    """the asynchronous stream hash did not fold every accepted chunk (a hash-pool task raised, or the host thread did
    not finish its last fold): S["H"] must not be reported"""


def fold_digests(S, hpend, release, block):
    """(NS14_HASH_ASYNC) fold the finished block digests into S["H"] in chain order (hash_records' fold) and release
    their chunks' draft slots (the records stay valid until their digests are done).  hpend: deque of (futures in chain
    order, slot or None).  A task that raised re-raises here, with S["H"] and hpend left at the last whole chunk."""
    import hashlib
    while hpend:
        futs, sl = hpend[0]
        if not block and len(hpend) <= 3 and not all(f.done() for f in futs):
            return
        if futs:
            H = bytes.fromhex(S["H"])
            for f in futs:
                dg = f.result()
                assert len(dg) % 32 == 0 and len(dg) >= 32
                for q in range(0, len(dg), 32):          # (a group of blocks: its digests in block order)
                    H = hashlib.sha256(H + dg[q:q + 32]).digest()
            S["H"] = H.hex()
        hpend.popleft()
        if sl is not None:
            release(sl)


def hash_exit_flush(hflush, herr, hexit):
    """the host thread's last act: the blocking fold of every pending digest.  An exception (a hash-pool task raised)
    must not die with the thread: it is recorded in herr and hexit, and the loop raises StreamHashStale"""
    try:
        hflush(True)
    except BaseException as e:           # noqa: BLE001
        herr.append(e)
        hexit.append(e)


def hash_stale_reason(thread_alive, npend, hexit):
    """None iff the stream hash covers every chunk handed to the host thread; else why it does not"""
    if hexit:
        return f"stream hash stale: the final fold raised {type(hexit[0]).__name__}: {hexit[0]}"
    if thread_alive:
        return "stream hash stale: the host thread did not finish its final fold"
    if npend:
        return f"stream hash stale: {npend} chunk(s) of block digests were never folded"
    return None


def hash_records_async(V, recs, ntok, scan=False):
    """(round 12, NS14_HASH_ASYNC=1) hash_records with the block digests as FUTURES on the hash pool: returns the
    futures in chain order; the caller folds them into V.S["H"] in that order (H = sha256(H + digest) per block --
    hash_records' fold) and keeps `recs` valid until they are done.  The same bytes, the same blocks, the same chain:
    a block completed from V.hb is digested from a private copy, the trailing partial block is expanded into V.hb now.
    With OpenSSL's SHA256 available (native_sha256) the full blocks are digested in contiguous groups, one native call
    per group (fastdraft.c fd_hash_blocks); a future's result is then the group's digests concatenated in block order.
    scan=True: a second small pool (NS14_SCAN_THREADS, default 4; NS14_SCAN_CPUS or the hash threads' cores) scans the
    records for the host decode (fastdraft.c fd_dec_scan, one task per contiguous record range) -- its own pool, so a
    scan never queues behind the previous chunks' hash tasks; (hash futures, scan futures in record order) is returned."""
    import hashlib
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from .doom_gpu import HBLOCK
    from .fastdraft import IDS, lib
    L = lib()
    recs = np.ascontiguousarray(recs, np.uint32)
    rp, nrec, BT = recs.ctypes.data, recs.shape[0], HBLOCK
    nt = max(int(os.environ.get("NS_HASH_THREADS", "0")), 1)
    pool = getattr(V, "_hpool", None)
    if pool is None:
        cpus = _cpu_list(os.environ.get("NS14_HASH_CPUS", ""))
        if cpus:
            pool = V._hpool = ThreadPoolExecutor(nt, initializer=lambda: os.sched_setaffinity(0, cpus))
        else:
            pool = V._hpool = ThreadPoolExecutor(nt)
    tl = getattr(V, "_fd_tls", None)
    if tl is None:
        tl = V._fd_tls = threading.local()
    futs = []
    parts = []
    if scan and nrec:
        spool = getattr(V, "_spool", None)
        nsc = max(int(os.environ.get("NS14_SCAN_THREADS", "4")), 1)
        if spool is None:
            cpus = _cpu_list(os.environ.get("NS14_SCAN_CPUS", "") or os.environ.get("NS14_HASH_CPUS", ""))
            if cpus:
                spool = V._spool = ThreadPoolExecutor(nsc, initializer=lambda: os.sched_setaffinity(0, cpus))
            else:
                spool = V._spool = ThreadPoolExecutor(nsc)
        ns = min(nsc, max(1, nrec // 4096))
        rc = [nrec * g // ns for g in range(ns + 1)]

        def scan_range(i0, i1):
            sb = getattr(tl, "st", None)
            if sb is None or sb.shape[0] < i1 - i0:
                sb = tl.st = np.empty((i1 - i0 + 1024, 5), np.uint32)
            k = L.fd_dec_scan(rp, i0, i1, sb.ctypes.data)
            return sb[:k].copy()
        parts = [spool.submit(scan_range, rc[g], rc[g + 1]) for g in range(ns)]
    o = 0
    if V.hb:
        take = min((2 * BT - len(V.hb)) // 2, ntok)
        buf = np.empty(take, np.uint16)
        L.fd_expand_range(IDS.ctypes.data, rp, nrec, 0, take, buf.ctypes.data)
        V.hb += buf.tobytes()
        o = take
        if len(V.hb) < 2 * BT:
            return (futs, parts) if scan else futs
        full = bytes(V.hb)
        V.hb = bytearray()
        futs.append(pool.submit(lambda b=full: hashlib.sha256(b).digest()))
    nb = (ntok - o) // BT
    if nb:
        def dig(j, o=o):
            b = getattr(tl, "buf", None)
            if b is None:
                b = tl.buf = np.empty(BT, np.uint16)
            L.fd_expand_range(IDS.ctypes.data, rp, nrec, o + j * BT, o + (j + 1) * BT, b.ctypes.data)
            return hashlib.sha256(memoryview(b).cast("B")).digest()
        PC = int(os.environ.get("NS14_HASH_PIECE", "0"))      # (round 14) tokens per piece (a divisor of BT), 0 = one 2 MB buffer
        if PC > 0 and BT % PC == 0:
            def digp(j, o=o):                                  # the same bytes in the same order -> the same digest (SHA-256 is a
                b = getattr(tl, "pbuf", None)                  # stream hash); the thread's buffer is PC tokens instead of BT
                if b is None:
                    b = tl.pbuf = np.empty(PC, np.uint16)
                h = hashlib.sha256()
                mv_ = memoryview(b).cast("B")
                t0_ = o + j * BT
                for q in range(0, BT, PC):
                    L.fd_expand_range(IDS.ctypes.data, rp, nrec, t0_ + q, t0_ + q + PC, b.ctypes.data)
                    h.update(mv_)
                return h.digest()
        sha = native_sha256()
        nat = os.environ.get("NS14_HASH_NATIVE", "0") == "1"
        if sha is not None and (nat or (PC > 0 and BT % PC == 0)):
            ng = min(nb, nt)
            cuts = [nb * g // ng for g in range(ng + 1)]
            if nat:

                def grp(j0, j1, o=o):
                    b = getattr(tl, "buf", None)
                    if b is None:
                        b = tl.buf = np.empty(BT, np.uint16)
                    dg = np.empty(32 * (j1 - j0), np.uint8)
                    k = L.fd_hash_blocks(IDS.ctypes.data, rp, nrec, o, BT, j0, j1, b.ctypes.data, sha[0], dg.ctypes.data, None)
                    if k < 0:
                        raise AssertionError("stream hash: a block is not fully covered by the records")
                    return dg.tobytes()
            else:

                def grp(j0, j1, o=o):                           # (round 14) each block in PC-token pieces, ONE native call per
                    b = getattr(tl, "pbuf", None)               # block (no interpreter lock between the pieces)
                    if b is None:
                        b = tl.pbuf = np.empty(PC, np.uint16)
                    dg = np.empty(32 * (j1 - j0), np.uint8)
                    for j in range(j0, j1):
                        k = L.fd_hash_pieces(IDS.ctypes.data, rp, nrec, o + j * BT, o + (j + 1) * BT, PC, b.ctypes.data,
                                             sha[2], sha[3], sha[4], dg.ctypes.data + 32 * (j - j0))
                        if k < 0:
                            raise AssertionError("stream hash: a block is not fully covered by the records")
                    return dg.tobytes()
            futs += [pool.submit(grp, cuts[g], cuts[g + 1]) for g in range(ng)]
        else:
            futs += [pool.submit(digp if PC > 0 and BT % PC == 0 else dig, j) for j in range(nb)]
        o += nb * BT
    if o < ntok:
        buf = np.empty(ntok - o, np.uint16)
        L.fd_expand_range(IDS.ctypes.data, rp, nrec, o, ntok, buf.ctypes.data)
        V.hb += buf.tobytes()
    return (futs, parts) if scan else futs


class PipelinedVerifier3(PipelinedVerifier2):
    """loop v4: records from the fast draft, tokens expanded and compared on the device"""
    _closing = []                       # (v13) drafter shutdowns in the background

    @classmethod
    def join_closing(cls):
        while cls._closing:
            cls._closing.pop().join(timeout=30)


    def prestart_draft(self, chunk, prev, stop_at=None, frames=None):
        """(round 10, start-up) start the drafter process in a thread NOW, from the stream's current state, with the
        configuration run() will use (S["n_em"] == 0, no tail, prev = the token run() will start from); run() checks the
        configuration and uses it (else starts its own).  The drafter only drafts: nothing it produces is used before
        run() compares it on the device."""
        from .fastdraft import FastDraftProc
        from .gpu_frames6 import V6Runner
        S, G, stream = self.S, self.G, self.stream
        merge = self.merge_input and isinstance(G, V6Runner)
        cross = merge and self.defer_prtf and self.cross
        ops = np.asarray([c.op for c in self.host.code], np.int64)
        cfg = dict(n=S["n_em"], prev=prev, ptail=list(S.get("tail", []))[-2 * F:], chunk=chunk, stop_at=stop_at,
                   cross=cross, ops=ops, max_merge=self.max_merge, max_cross=self.max_cross, tamper=self.tamper_draft)
        cfg.update(self._cfg13(G, frames))
        box = {}
        st = stream.state()

        def go():
            try:
                class _St:                       # (the state captured now: the stream object is not touched later)
                    ref = stream.ref
                    block = stream.block

                    @staticmethod
                    def state():
                        return st
                box["dp"] = FastDraftProc(_St, cfg, self.depth + self.ring + 3 + int(os.environ.get("NS_FD_MORE_SLOTS", "0")), self.tool_args, dev=G.dev, mode="records")
            except BaseException as e:            # noqa: BLE001
                box["err"] = e
        th = threading.Thread(target=go, daemon=True)
        th.start()
        self._dp_pre = (th, box, cfg)

    def _cfg13(self, G, frames):
        """(v13) the drafter crosses every small tool request (not only PRTF) except the one completing the run's last
        frame (absolute draft-tool frame count fstop)"""
        if not (getattr(G, "_v13", False) and os.environ.get("NS13_DEFER_ALL", "1") == "1" and self.defer_prtf
                and os.environ.get("NS13_CROSSALL", "1") == "1"):
            return {}
        # (relative to the drafter's own tool at its start: the drafter may be started before the host's tool state is)
        out = dict(crossall=True, fstop_rel=None if frames is None else frames - len(self.S["frames"]))
        tr = getattr(G, "_ctl13", {}).get("tamper_read")
        if tr:
            out["tamper_read"] = tr                # (negative control) the drafter answers its tr-th READ wrongly
        return out

    def close_draft(self):
        """(round 14) the drafter's shutdown that run(defer_close=True) left to the caller: in the background, as run()
        would have started it (the next run joins it first)"""
        dp = getattr(self, "_dp_deferred", None)
        self._dp_deferred = None
        if dp is None:
            return
        th_c = threading.Thread(target=dp.close, kwargs=dict(only_dev=True), daemon=True)
        th_c.start()
        PipelinedVerifier3._closing.append(th_c)

    def run(self, chunk, max_tokens=None, frames=None, ckpt_every=1200.0, log_every=60.0, stop_at=None, defer_close=False):
        self._dp_deferred = None
        from .fastdraft import FastDraftProc, expand_host
        from .gpu_frames6 import MergedPositions, MergeViolation, V6Runner
        S, G, stream, host = self.S, self.G, self.stream, self.host
        PipelinedVerifier3.join_closing()
        merge = self.merge_input and isinstance(G, V6Runner)
        assert getattr(self, "tool_args", None) is not None, "loop v4 needs the drafter process (tool_args)"
        t_seg = time.time()
        wall0, n0 = S["wall"], S["n_em"]
        last_ck = last_log = time.time()
        consumed = [S["n_em"]]
        ops = np.asarray([c.op for c in host.code], np.int64)
        cross = merge and self.defer_prtf and self.cross
        hostdec = os.environ.get("NS_FD_HOSTDEC", "records")
        ex = fdx()
        dev = G.dev
        idl = ids()
        xcheck = {"chunks": 0, "tokens": 0} if os.environ.get("NS_FD_XCHECK") == "1" else None

        hq: queue.Queue = queue.Queue()
        herr = []
        hdone = threading.Condition()
        pending = [0]
        slots = threading.Semaphore(self.ring)
        mmpin = [torch.empty(1, dtype=torch.int64).pin_memory() for _ in range(self.ring)]
        free_pins = list(range(self.ring))
        acc = [S["n_em"]]
        hbuf = [np.empty(0, np.uint16)]
        stats = dict(expand_s=0.0, dec_s=0.0, hash_s=0.0, check_s=0.0, upload_bytes=0)
        LP = {} if os.environ.get("NS12_LOOPPROF") == "1" else None       # (round 10) main-loop sections, seconds
        SY = os.environ.get("NS12_LOOPPROF_SYNC") == "1"
        SD = {int(x) for x in os.environ.get("NS13_SYNCDBG_CHUNKS", "").split(",") if x} \
            if os.environ.get("NS13_SYNCDBG_LOOP") else None      # (round 11, diagnostics) host sync sites per chunk

        def lp(name, t0):
            if LP is None:
                return t0
            if SY:
                torch.cuda.synchronize(dev)
            t1 = time.time()
            LP[name] = LP.get(name, 0.0) + t1 - t0
            return t1

        def fail(b):
            if S["bad"] is None or b["index"] < S["bad"]["index"]:
                S["bad"] = b

        import collections
        hasync = (os.environ.get("NS14_HASH_ASYNC") == "1" and hostdec == "records" and xcheck is None
                  and int(os.environ.get("NS_HASH_THREADS", "0")) > 1)
        hpend = collections.deque()      # (round 12) (block-digest futures in chain order, the chunk's draft slot)
        # (measured, not adopted: default off) the decode from a pool's scan of the records
        dec_st = hasync and os.environ.get("NS14_DEC_ST", "0") == "1"
        dec_x = os.environ.get("NS14_DEC_XCHECK") == "1"                # (check) the scan == a direct scan of the records
        # (round 14, opt-in NS14_EARLY_HASH=1) the hash (and, with NS14_DEC_ST=1, the host decode's scan) of a chunk is
        # submitted by a feeder thread WHEN THE CHUNK IS LAUNCHED, not by the host thread after the GPU accepted it: the
        # digests are ready by then, and the host thread no longer spends its time on the submit (or on waiting for the scan).
        # Only the computation moves: the digests are folded into S["H"] by the host thread in accepted chunk order, as before
        # (a chunk the GPU rejects is never folded: its entry is appended to hpend only when the host thread processes it),
        # the chunk's draft slot is released only after its digests are done, as before, and V.hb (the partial block carried
        # across chunks) is touched by the feeder thread alone, in launch order.
        early_hash = hasync and os.environ.get("NS14_EARLY_HASH", "0") == "1"
        feedq: queue.Queue = queue.Queue()
        feedready, feedlock, feedev = {}, threading.Lock(), {}

        def feeder():
            while True:
                it_ = feedq.get()
                if it_ is None:
                    return
                n_, recs_, need_ = it_
                try:
                    r_ = hash_records_async(self, recs_, need_, scan=dec_st)
                except BaseException as e:                             # noqa: BLE001
                    r_ = e
                with feedlock:
                    feedready[n_] = r_
                    ev_ = feedev.pop(n_, None)
                if ev_ is not None:
                    ev_.set()

        def feed_take(n_):
            """(host thread) the feeder's (hash futures, scan futures) of chunk n_, waiting for its submit"""
            while True:
                with feedlock:
                    if n_ in feedready:
                        r_ = feedready.pop(n_)
                        break
                    ev_ = feedev.setdefault(n_, threading.Event())
                ev_.wait()
            if isinstance(r_, BaseException):
                raise r_
            return r_

        hexit = []                       # an error of the host thread's last fold (the stream hash would be stale)

        def hflush(block):
            fold_digests(S, hpend, lambda sl: dp.release(sl), block)

        def hoster():
            while True:
                item = hq.get()
                if item is None:
                    hash_exit_flush(hflush, herr, hexit)
                    return
                th = time.time()
                slot_held = False
                try:
                    n, t, recs, info, pin, ev_done, kind, dreq, nskip, cdreqs, slot, keep = item
                    tc = time.time()
                    ev_done.synchronize()
                    k = int(mmpin[pin][0])
                    free_pins.append(pin)
                    slots.release()
                    if k < t + 1:
                        preds_dev, Dd = keep
                        # (v14: a lazy records chunk keeps no prediction array -- the kernels compared in place)
                        got = int(preds_dev[nskip + k]) if preds_dev is not None else -1
                        if Dd is None:            # (v11 records mode: the draft token from the host's own expansion)
                            hx = expand_host(recs, np.empty(35 * len(recs) + 64, np.uint16))
                            exp_k = int(hx[k]) if k < len(hx) else int(C.L_HALT)
                        else:
                            exp_k = int(Dd[1 + k])
                        fail(dict(index=n + k, step=(n + k) // F, offset=(n + k) % F, got=got, expected=exp_k,
                                  where="device"))
                        herr.append(RuntimeError("prediction differs"))
                    stats["check_s"] += time.time() - tc
                    if not herr:
                        te = time.time()
                        need = t + 1
                        toks = None
                        if hostdec == "tokens" or xcheck is not None:
                            if len(hbuf[0]) < need + 1:
                                hbuf[0] = np.empty(need + 64, np.uint16)
                            toks = expand_host(recs, hbuf[0])[:need]
                        stats["expand_s"] += time.time() - te
                        if xcheck is not None and keep[1] is not None:     # (diagnostics) device == host expansion
                            dd = keep[1].cpu().numpy().view(np.uint16)
                            assert int(dd[0]) == info["prev"] and np.array_equal(dd[1:], toks), "device expansion differs"
                            xcheck["chunks"] += 1
                            xcheck["tokens"] += len(toks)
                        tq = time.time()
                        if toks is not None:
                            self._hash_fast(toks)
                        elif hasync:
                            th0 = time.time()
                            hflush(False)
                            th1 = time.time()
                            stats["hflush_s"] = stats.get("hflush_s", 0.0) + th1 - th0
                            st_all = None
                            if early_hash:
                                tw0 = time.time()
                                hf_, parts_ = feed_take(n)            # submitted at launch (feeder thread)
                                stats["feed_wait_s"] = stats.get("feed_wait_s", 0.0) + time.time() - tw0
                                hpend.append((hf_, slot))
                                th2 = time.time()
                                stats["hsubmit_s"] = stats.get("hsubmit_s", 0.0) + th2 - th1
                                if parts_:
                                    st_all = [x.result() for x in parts_]
                                    stats["scan_wait_s"] = stats.get("scan_wait_s", 0.0) + time.time() - th2
                                    st_all = np.concatenate(st_all) if st_all else np.empty((0, 5), np.uint32)
                            elif dec_st:
                                hf_, parts_ = hash_records_async(self, recs, need, scan=True)
                                hpend.append((hf_, slot))
                                th2 = time.time()
                                stats["hsubmit_s"] = stats.get("hsubmit_s", 0.0) + th2 - th1
                                st_all = [x.result() for x in parts_]
                                stats["scan_wait_s"] = stats.get("scan_wait_s", 0.0) + time.time() - th2
                                st_all = np.concatenate(st_all) if st_all else np.empty((0, 5), np.uint32)
                            else:
                                hpend.append((hash_records_async(self, recs, need), slot))
                            slot_held = True
                            if st_all is not None and dec_x:
                                fl_ = recs[:, 7]
                                ii_ = np.nonzero(fl_ & 3)[0]
                                ref_ = np.stack([ii_.astype(np.uint32), fl_[ii_], np.where(ii_ > 0, recs[ii_ - 1, 0],
                                                np.uint32(0xFFFFFFFF)).astype(np.uint32), recs[ii_, 5], recs[ii_, 6]],
                                                axis=1).astype(np.uint32)
                                assert np.array_equal(ref_, st_all), "the hash threads' record scan differs"
                                stats["dec_xcheck"] = stats.get("dec_xcheck", 0) + len(ii_)
                        else:
                            hash_records(self, recs, need)
                        stats["hash_s"] += time.time() - tq
                        S["tail"] = [int(x) for x in info["tail"][-F:]]
                        nf = len(getattr(host.tool, "frames", ()))
                        nfx = [0]
                        td = time.time()
                        dec = (lambda a, b: host_records(host, recs[a // F:b // F])) if hostdec == "records" else \
                              (lambda a, b: host_frames_native(host, toks[a:b]))
                        if hasync and dec_st and toks is None and st_all is not None:
                            dec = lambda a, b, st_all=st_all: host_records_st(host, recs, st_all, a // F, b // F)
                        o = 0
                        for s_, add, i0 in cdreqs:
                            req = dec(o, s_ + 1)
                            assert req is not None, "request framing differs from the draft's"
                            tdq = time.time()
                            nfx[0] += dreq_host(req, (n + s_, add, i0))
                            stats["dreq_s"] = stats.get("dreq_s", 0.0) + time.time() - tdq
                            o = s_ + 1
                            if herr:
                                break
                        if herr:
                            pass
                        elif kind == "halt":
                            dec(o, t)
                        else:
                            req = dec(o, t + 1)
                            assert (req is not None) == (kind in ("req", "dreq")), "request framing differs from the draft's"
                            if kind == "req":
                                self._req = req
                            elif kind == "dreq":
                                tdq = time.time()
                                nfx[0] += dreq_host(req, dreq)
                                stats["dreq_s"] = stats.get("dreq_s", 0.0) + time.time() - tdq
                        stats["dec_s"] += time.time() - td
                        if len(getattr(host.tool, "frames", ())) != nf + nfx[0]:
                            herr.append(AssertionError("a frame was detected outside a request"))
                        acc[0] = n + t + 1
                        if not herr and getattr(self, "on_accept", None):
                            self.on_accept()
                except BaseException as e:
                    herr.append(e)
                S["host_s"] += time.time() - th
                if slot is not None and not slot_held:
                    dp.release(slot)
                if hasync and hq.empty():
                    try:
                        hflush(True)             # (nothing queued: the chain is current before the main thread reads it)
                    except BaseException as e:   # noqa: BLE001
                        herr.append(e)
                with hdone:
                    pending[0] -= 1
                    hdone.notify_all()

        def dreq_host(req, d):
            """(host thread) a deferred request (input rows = the draft's bytes, already fed): the host's own answer,
            == the draft's else FAIL; (v13, NS13_DEFER_ALL) any tool request, and the frames its answer detects are
            reported here, in stream order (verified = after every token up to the request was accepted)"""
            nf0 = len(getattr(host.tool, "frames", ()))
            self._deferred_request(req, d, fail, herr, any_op=defer_all)
            k1 = len(getattr(host.tool, "frames", ()))
            for k in range(nf0, k1):
                fr = dict(k=k, sha256=host.tool.frames[k], wall_s=round(wall0 + time.time() - t_seg, 2),
                          seg_wall_s=round(time.time() - t_seg, 2), tokens=d[0] + 1, deferred=True)
                if self.on_frame:
                    self.on_frame(fr)
                S["frames"].append(fr)
                self.log(dict(event="frame", **fr))
            return k1 - nf0

        def drain():
            with hdone:
                while pending[0]:
                    hdone.wait()
            if herr and S["bad"] is None:
                raise herr[0]

        cfg = dict(n=S["n_em"], prev=S["last"], ptail=list(S.get("tail", []))[-2 * F:], chunk=chunk,
                   stop_at=stop_at, cross=cross, ops=ops, max_merge=self.max_merge,
                   max_cross=self.max_cross, tamper=self.tamper_draft)
        cfg.update(self._cfg13(G, frames))
        pre = getattr(self, "_dp_pre", None)
        self._dp_pre = None
        dp = None
        if pre is not None:
            # (round 10) the drafter process started while the network was being seeded (prestart_draft): used only if
            # it was started from exactly this stream state and configuration
            th, box, cfg0 = pre
            th.join()
            dp = box.get("dp")
            same = dp is not None and all((np.array_equal(cfg0[k], cfg[k]) if isinstance(cfg[k], np.ndarray)
                                           else cfg0[k] == cfg[k]) for k in cfg) and set(cfg0) == set(cfg)
            if not same:
                self.log(dict(event="draft_prestart_unused", differing=sorted(
                    k for k in set(cfg0) | set(cfg) if not (k in cfg0 and k in cfg and (
                        np.array_equal(cfg0[k], cfg[k]) if isinstance(cfg[k], np.ndarray) else cfg0[k] == cfg[k]))),
                    vals={k: (str(cfg0.get(k))[:40], str(cfg.get(k))[:40]) for k in ("fstop", "crossall", "n", "prev")}))
                if dp is not None:
                    dp.close()
                dp = None
            self.S["draft_prestarted"] = dp is not None
        if dp is None:
            dp = FastDraftProc(stream, cfg, self.depth + self.ring + 3 + int(os.environ.get("NS_FD_MORE_SLOTS", "0")), self.tool_args, dev=dev, mode="records")
        self._dp = dp
        if (os.environ.get("NS_FD_SPARE_NEXT") == "1" and os.environ.get("NS14_RESPAWN", "1") == "1"
                and os.environ.get("NS15_LIVE_DRAFT") != "1"):      # (round 15) a kept drafter needs no spare
            # (round 10, persistent workers) the next segment's drafter; (round 14, NS14_RESPAWN=0: none during THIS run -- a
            # measurement knob for single-segment jobs: the spare's set-up is one core for ~3 s on the drafter's cores)
            from .fastdraft import prespawn
            if os.environ.get("NS14_SPAWN_ASYNC", "1") == "1":
                # (round 14) started by a thread: the process spawn (~90 ms) and the log line were on the main thread
                # before its first dp.get(), i.e. before the first chunk of the segment was launched
                threading.Thread(target=prespawn, args=(stream.ref.prog, tuple(self.tool_args)), daemon=True).start()
            else:
                prespawn(stream.ref.prog, tuple(self.tool_args))
        self.log(dict(event="fastdraft", spare=getattr(dp, "spare", None), build=dp.build_log, mode="records", hostdec=hostdec, ready_s=round(time.time() - t_seg, 3),
                      env={k: v for k, v in os.environ.items() if k.startswith("NS_FD")}))
        hp = HostPrintf(host) if os.environ.get("NS_FD_HOST_PRINTF", "1") == "1" else None
        rec11 = os.environ.get("NS11_REC") == "1" and hasattr(G, "feed_records") and getattr(G, "_v11on", False)
        v13 = getattr(G, "_v13", False)
        defer_all = v13 and os.environ.get("NS13_DEFER_ALL", "1") == "1" and self.defer_prtf
        gate = None
        if os.getenv("NS_GATE_FRAME") == "1":
            from .frame_gate import FrameGate
            gate = FrameGate(host.tool, frames, self.out_dir)
        f0_tool = len(getattr(host.tool, "frames", ())) - len(S["frames"])
        cstream = None
        if v13 and os.environ.get("NS13_COPYSTREAM", "1") == "1":
            cstream = torch.cuda.Stream(dev)
        prc11 = [None]                  # the previous chunk's last record (device), set after the first chunk
        ht = threading.Thread(target=hoster, daemon=True)
        ht.start()
        ft = None
        if early_hash:
            ft = threading.Thread(target=feeder, daemon=True)
            ft.start()
        self._req = None
        pend_in = None
        n_in = host.n_input
        tail = np.asarray(S.get("tail", []), np.int64)[-2 * F:]

        def to_dev(a):
            return torch.from_numpy(np.ascontiguousarray(a, np.uint16).view(np.int16)).to(dev)

        def feed_pending():
            nonlocal pend_in
            if pend_in is not None:
                itok, ipos = pend_in
                pend_in = None
                G.feed_chunk(itok.astype(np.int64), positions=ipos)

        lazy = v13 and rec11 and hasattr(G, "feed_records_lazy")
        lazyq = []                      # (v13) launched records chunks whose premise flags were not yet read
        upl = [None, None] if os.environ.get("NS14_UPLOAD_T") == "1" else None    # (round 14, diagnostic) the upload's events
        mlazy = lazy and hasattr(G, "feed_records_merged_lazy") and os.environ.get("NS14_MLAZY", "1") == "1"

        def expand_dd(rd_, t_, info_):
            """the chunk's tokens D = [prev, tokens...(, HALT)] on the device (cuda/fdx.cu)"""
            Dd_ = torch.empty(t_ + 2, dtype=torch.int16, device=dev)
            Dd_[:1].fill_(info_["prev"])
            ex.expand(rd_, Dd_, 1, idl)
            if info_["halted"]:
                Dd_[t_ + 1:t_ + 2].fill_(C.L_HALT)
            return Dd_

        def eager_merged(inp_, heads_, n_ready_, cd_):
            """a merged chunk through the evaluator's eager merged path (v12: fast, MergeViolation -> the serial feeds);
            returns (preds, nskip)"""
            itok_ = np.concatenate([h[0] for h in heads_])
            ipos_ = np.concatenate([h[1] for h in heads_])
            ns_ = len(itok_)
            reqs_ = [(self.pin + 1 + i0, self.pin + 1 + i0 + len(add), ns_ + s_ + 1) for s_, add, i0 in cd_]
            try:
                with torch.cuda.device(dev):
                    toks_ = torch.cat([to_dev(itok_), inp_])
                return G.feed_chunk(toks_, positions=MergedPositions(ipos_, G.next_pos, ns_ + len(inp_), reqs_, n_ready_),
                                    commit=False), ns_
            except MergeViolation:
                S["merge_fallbacks"] = S.get("merge_fallbacks", 0) + 1
                cuts = [0] + [s_ + 1 for s_, _, _ in cd_] + [len(inp_)]
                hs = ([heads_[0]] if n_ready_ else [None]) + heads_[1 if n_ready_ else 0:]
                parts = []
                for k in range(len(cuts) - 1):
                    rows = inp_[cuts[k]:cuts[k + 1]]
                    h = hs[k]
                    if k:
                        G.commit_pending()
                    if h is not None:
                        with torch.cuda.device(dev):
                            tk = torch.cat([to_dev(h[0]), rows])
                        pk = G.feed_chunk(tk, positions=MergedPositions(h[1], G.next_pos, len(h[0]) + len(rows)),
                                          commit=False)
                        parts.append(pk[len(h[0]):])
                    else:
                        parts.append(G.feed_chunk(rows, commit=False))
                return torch.cat(parts), 0

        def put_item(it):
            with hdone:
                pending[0] += 1
            hq.put(it)

        def resolve_all(keep_last=False):
            """(v13) read the premise flags of the lazy chunks in launch order; accepted ones go to the host thread.  A
            failed premise: the state before that chunk is restored and it and every later lazy chunk are evaluated
            again by v12's own path (eager: fast, then safe retry), in order.  Returns True if that happened."""
            while len(lazyq) > (1 if keep_last else 0):
                tok, args, it = lazyq[0]
                if G.resolve13(tok):
                    lazyq.pop(0)
                    put_item(it)
                    continue
                self.log(dict(event="lazy_rollback", chunk_index=tok["i"], n=it[0], t=it[1], queued=len(lazyq),
                              stats={k: v for k, v in G.stats.items() if "merge" in k or "safe" in k or "lsm" in k}))
                if os.environ.get("NS13_DEBUG") == "1":
                    print("NS13 lazy rollback", tok["i"], it[0], it[1], len(lazyq), flush=True)
                G.rollback13(tok)
                redo = list(lazyq)
                lazyq.clear()
                for _, lza_, it_ in redo:
                    if isinstance(lza_[0], str):             # (v14) a merged chunk: the eager merged path
                        _, rd_, t_, info_, heads_, nr_, cd_ = lza_
                        with torch.cuda.device(dev):
                            Dd_ = expand_dd(rd_, t_, info_)
                        p_, ns_ = eager_merged(Dd_[:t_ + 1], heads_, nr_, cd_)
                        with torch.cuda.device(dev):
                            m_ = torch.full((1,), t_ + 1, dtype=torch.int64, device=dev)
                            pv_ = p_[ns_:ns_ + t_ + 1]
                            if pv_.shape[0] != t_ + 1:
                                m_.fill_(min(pv_.shape[0], t_ + 1) if pv_.shape[0] < t_ + 1 else 0)
                            else:
                                ex.mismatch(pv_.contiguous(), Dd_[1:t_ + 2], m_)
                            mmpin[it_[4]].copy_(m_, non_blocking=True)
                            e_ = torch.cuda.Event()
                            e_.record(torch.cuda.current_stream(dev))
                        G.commit_pending()
                        put_item(it_[:5] + (e_,) + it_[6:8] + (ns_,) + it_[9:11] + ((p_, Dd_),))
                        continue
                    rd_, prc_, nrec_, halted_, t_ = lza_
                    with torch.cuda.device(dev):
                        if G._ctl13.get("redo_safe"):          # (check) the redo through the safe retry, in pieces
                            G.force_retry = True
                        try:
                            p_, m_ = G.feed_records(rd_, prc_, nrec_, halted_, commit=False)
                        finally:
                            G.__dict__.pop("force_retry", None)
                        Dd_ = None
                        if m_ is None:
                            Dd_ = torch.empty(t_ + 2, dtype=torch.int16, device=dev)
                            Dd_[:1].fill_(it_[3]["prev"])
                            ex.expand(rd_, Dd_, 1, idl)
                            if halted_:
                                Dd_[t_ + 1:t_ + 2].fill_(C.L_HALT)
                            m_ = torch.full((1,), t_ + 1, dtype=torch.int64, device=dev)
                            pv_ = p_[:t_ + 1]
                            if pv_.shape[0] != t_ + 1:
                                m_.fill_(min(pv_.shape[0], t_ + 1) if pv_.shape[0] < t_ + 1 else 0)
                            else:
                                ex.mismatch(pv_.contiguous(), Dd_[1:t_ + 2], m_)
                        mmpin[it_[4]].copy_(m_, non_blocking=True)
                        e_ = torch.cuda.Event()
                        e_.record(torch.cuda.current_stream(dev))
                    G.commit_pending()
                    it_ = it_[:5] + (e_,) + it_[6:11] + ((p_, Dd_),)
                    put_item(it_)
                S["lazy_redone"] = S.get("lazy_redone", 0) + len(redo)
                return True
            return False

        try:
            # (wave 15) live keys: the session ends by wall time; read each iteration (a follower takes the leader's end)
            while S["bad"] is None and not S["halted"] and not herr \
                    and not ((dln := getattr(self, "deadline", None)) is not None and time.time() > dln):
                if max_tokens is not None and S["n_em"] >= max_tokens:
                    break
                if frames is not None and len(S["frames"]) >= frames:
                    break
                tr = time.time()
                item = dp.get()
                if item is None:
                    break
                if item == "flush":                  # (fresh input) the drafter waits for this frame's acceptance: no lazy chunk is held back
                    resolve_all()
                    continue
                if item[0] == "frame_wait":
                    # A request to sample input cannot authorize a picture. Finish
                    # every comparison and use only the host's accepted output.
                    resolve_all()
                    drain()
                    if S["bad"] is not None:
                        break
                    gate.before_read(item[1], dp.inq, self.on_frame)
                    continue
                n, t, recs, info, ev, dreqs, slot = item
                assert n == S["n_em"], (n, S["n_em"])
                assert info["prev"] == S["last"], (info["prev"], S["last"])
                S["ref_s"] += time.time() - tr
                tg = time.time()
                lp("get", tr)
                tpl = tg
                # v11 records mode (opt-in NS11_REC=1): a plain chunk (no deferred request inputs, nothing pending) is fed
                # to the evaluator as its records -- no token tensor; the comparison is the kernels' own (mm11)
                use_rec = (rec11 and prc11[0] is not None and not dreqs and pend_in is None
                           and len(recs) * F == t + (0 if info["halted"] else 1))
                # (v14) a merged chunk whose stream rows are whole records: one lazy records chunk with the input rows'
                # entries in its overlay (feed_records_merged_lazy); else / on refusal the eager merged path below
                mrec = (mlazy and prc11[0] is not None and (bool(dreqs) or (pend_in is not None and merge))
                        and len(recs) >= 1 and len(recs) * F == t + (0 if info["halted"] else 1))
                sdx = None
                if SD and S["chunks"] in SD:
                    import contextlib
                    from .gpu_frames13 import sync_sites
                    sdx = contextlib.ExitStack()
                    sdx.enter_context(sync_sites(os.environ["NS13_SYNCDBG_LOOP"], f"chunk{S['chunks']}"))
                with torch.cuda.device(dev):
                    if cstream is not None:
                        # (v13) the upload on its own stream: it overlaps the previous chunk's kernels; the compute
                        # stream waits for it; the slot is released only after this chunk's completion event (hoster)
                        with torch.cuda.stream(cstream):
                            if upl is not None:               # (round 14, diagnostic NS14_UPLOAD_T=1) the copy's own duration
                                if upl[1] is not None and upl[1].query():    # on its stream, read one chunk later (no sync)
                                    stats["upload_dev_ms"] = stats.get("upload_dev_ms", 0.0) + upl[0].elapsed_time(upl[1])
                                    stats["upload_dev_n"] = stats.get("upload_dev_n", 0) + 1
                                upl[0] = torch.cuda.Event(enable_timing=True)
                                upl[0].record(cstream)
                            rd = torch.from_numpy(recs.view(np.int32)).to(dev, non_blocking=True)
                            if G._ctl13.get("copy_flip") == S["chunks"] + 1 and len(recs):
                                rd[0, 1].bitwise_xor_(1)    # (negative control) one bit of the uploaded copy flipped
                            cev = torch.cuda.Event(enable_timing=upl is not None)
                            cev.record(cstream)
                            if upl is not None:
                                upl[1] = cev
                        torch.cuda.current_stream(dev).wait_event(cev)
                        rd.record_stream(torch.cuda.current_stream(dev))
                    else:
                        rd = torch.from_numpy(recs.view(np.int32)).to(dev, non_blocking=True)
                    if use_rec or mrec:
                        Dd = None
                    else:
                        Dd = expand_dd(rd, t, info)
                stats["upload_bytes"] += recs.nbytes
                tpl = lp("upload", tpl)
                inp = Dd[:t + 1] if Dd is not None else None
                exp_d = Dd[1:t + 2] if Dd is not None else None
                nskip = 0
                cd = []
                mm11 = None
                for s_, add in dreqs:
                    assert n_in + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
                    cd.append((s_, add, n_in))
                    n_in += len(add)
                ltok = None
                if lazy and not use_rec and not mrec:
                    resolve_all()
                mdone = False
                if cd or (pend_in is not None and merge):
                    heads = [] if pend_in is None else [pend_in]
                    n_ready = 0 if pend_in is None else len(pend_in[0])
                    pend_in = None
                    for s_, add, i0 in cd:
                        heads.append((np.asarray([C.L_IS0 + b for b in add], np.uint16),
                                      np.asarray([self.pin + 1 + i0 + k for k in range(len(add))], np.int64)))
                    if mrec:
                        itok = np.concatenate([h[0] for h in heads])
                        ipos = np.concatenate([h[1] for h in heads])
                        reqs = [(self.pin + 1 + i0, self.pin + 1 + i0 + len(add), len(itok) + s_ + 1) for s_, add, i0 in cd]
                        with torch.cuda.device(dev):
                            lz = G.feed_records_merged_lazy(rd, prc11[0], len(recs), bool(info["halted"]), to_dev(itok),
                                                            ipos, reqs, n_ready)
                        if lz is not None:
                            preds, mm11, ltok = lz
                            lzargs = ("merged", rd, t, info, heads, n_ready, list(cd))
                            mdone = True
                            stats["v14_mlazy_chunks"] = stats.get("v14_mlazy_chunks", 0) + 1
                        else:
                            resolve_all()
                            with torch.cuda.device(dev):
                                Dd = expand_dd(rd, t, info)
                            inp, exp_d = Dd[:t + 1], Dd[1:t + 2]
                    if not mdone:
                        preds, nskip = eager_merged(inp, heads, n_ready, cd)
                elif use_rec:
                    lz = G.feed_records_lazy(rd, prc11[0], len(recs), bool(info["halted"])) if lazy else None
                    if lz is not None:
                        preds, mm11, ltok = lz
                        lzargs = (rd, prc11[0], len(recs), bool(info["halted"]), t)
                        if ltok is None and lazyq and resolve_all():
                            # (the chunk ran eagerly behind a lazy chunk whose premise failed: void, evaluated again)
                            preds, mm11 = G.feed_records(rd, prc11[0], len(recs), bool(info["halted"]), commit=False)
                    else:
                        preds, mm11 = G.feed_records(rd, prc11[0], len(recs), bool(info["halted"]), commit=False)
                    stats["v11_rec_chunks"] = stats.get("v11_rec_chunks", 0) + 1
                    if mm11 is None:              # (the chunk ran another path: the host-side comparison needs tokens)
                        Dd = torch.empty(t + 2, dtype=torch.int16, device=dev)
                        Dd[:1].fill_(info["prev"])
                        ex.expand(rd, Dd, 1, idl)
                        if info["halted"]:
                            Dd[t + 1:t + 2].fill_(C.L_HALT)
                        exp_d = Dd[1:t + 2]
                else:
                    feed_pending()
                    preds = G.feed_chunk(inp, commit=False)
                lpk = "mlazy" if mdone else ("rec" if mm11 is not None else ("merged" if nskip else "tok"))
                tpl = lp("feed_" + lpk, tpl)
                if LP is not None:
                    LP["n_" + lpk] = LP.get("n_" + lpk, 0) + 1
                if rec11 and len(recs):
                    prc11[0] = rd[-1].clone()
                slots.acquire()
                tpl = lp("slot_wait", tpl)
                pin = free_pins.pop()
                with torch.cuda.device(dev):
                    mm = torch.full((1,), t + 1, dtype=torch.int64, device=dev)
                    pv = preds[nskip:nskip + t + 1] if preds is not None else None
                    if mm11 is not None:
                        mm = mm11
                    elif pv.shape[0] != t + 1:
                        mm.fill_(min(pv.shape[0], t + 1) if pv.shape[0] < t + 1 else 0)
                    else:
                        ex.mismatch(pv.contiguous(), exp_d, mm)
                    mmpin[pin].copy_(mm, non_blocking=True)
                    ev_done = torch.cuda.Event()
                    ev_done.record(torch.cuda.current_stream(dev))
                tpl = lp("mm", tpl)
                G.commit_pending()
                tpl = lp("commit", tpl)
                if sdx is not None:
                    sdx.close()
                S["gpu_s"] += time.time() - tg
                if S["chunks"] < 4 + S.get("chunks0", 0):         # (round 10: the first chunks' host-side times)
                    fc = S.setdefault("first_chunks", [])
                    if len(fc) < 4:
                        fc.append(dict(at_s=round(tg - t_seg, 3), gpu_s=round(time.time() - tg, 3), rec=bool(use_rec),
                                       wait_s=round(tg - tr, 3)))
                S["n_em"] += t + 1
                S["chunks"] += 1
                tl = info["tail"]
                S["last"] = int(tl[-1])
                consumed[0] = S["n_em"]
                kind = "halt" if S["last"] == C.L_HALT else ("req" if S["last"] == C.L_TOOL else "plain")
                tail = np.concatenate([tail, tl[-2 * F:].astype(np.int64)])[-2 * F:]
                dreq = None
                if kind == "req" and self.defer_prtf and len(tail) == 2 * F and S["n_em"] % F == 0:
                    pc = int(tail[1]) | (int(tail[2]) << 8) | (int(tail[3]) << 16) | (int(tail[4]) << 24)
                    add = ev.get(S["n_em"] - 1)
                    last_fr = frames is not None and info.get("nfr", 1 << 60) >= f0_tool + frames
                    boundary = gate is not None and info["nfr"] > len(host.tool.frames)
                    if not boundary and 0 <= pc < len(ops) and (ops[pc] == D.PRTF or (defer_all and not last_fr)) and add is not None \
                            and len(add) <= self.max_merge:
                        assert n_in + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
                        dreq = (S["n_em"] - 1, bytes(add), n_in)
                        kind = "dreq"
                it = (n, t, recs, info, pin, ev_done, kind, dreq, nskip, cd, slot, (preds, Dd))
                if early_hash:
                    feedq.put((n, recs, t + 1))        # (round 14) hashed now; folded when the host thread accepts the chunk
                if ltok is not None:
                    lazyq.append((ltok, lzargs, it))
                    resolve_all(keep_last=True)       # the earlier lazy chunks: their flags are on the host by now
                else:
                    put_item(it)
                if kind == "dreq":
                    itok = np.asarray([C.L_IS0 + b for b in dreq[1]], np.uint16)
                    ipos = np.asarray([self.pin + 1 + n_in + k for k in range(len(itok))], np.int64)
                    n_in += len(itok)
                    pend_in = (itok, ipos)
                    if not merge:
                        feed_pending()
                elif kind != "plain":
                    nf = len(getattr(host.tool, "frames", ()))
                    tw = time.time()
                    resolve_all()
                    drain()
                    S["wait_s"] = S.get("wait_s", 0.0) + time.time() - tw
                    if S["bad"] is not None:
                        break
                    if kind == "halt":
                        S["halted"] = True
                    else:
                        req, self._req = self._req, None
                        th = time.time()
                        assert host.n_input == n_in, (host.n_input, n_in)
                        add = self._answer(req, ev)
                        if gate is not None and S["bad"] is not None:
                            break
                        if add is not None:
                            if merge and len(add) <= self.max_merge:
                                pend_in = (np.asarray([C.L_IS0 + b for b in add], np.uint16),
                                           np.asarray([self.pin + 1 + n_in + k for k in range(len(add))], np.int64))
                            else:
                                B = 1 << 20
                                for j0 in range(0, len(add), B):
                                    seg = add[j0:j0 + B]
                                    G.feed_chunk([C.L_IS0 + b for b in seg],
                                                 positions=[self.pin + 1 + n_in + j0 + k for k in range(len(seg))])
                            n_in += len(add)
                        S["host_s"] += time.time() - th
                        S["req_feed_s"] = S.get("req_feed_s", 0.0) + time.time() - th
                    for k in range(nf, len(getattr(host.tool, "frames", ()))):
                        fr = dict(k=k, sha256=host.tool.frames[k], wall_s=round(wall0 + time.time() - t_seg, 2),
                                  seg_wall_s=round(time.time() - t_seg, 2), tokens=S["n_em"])
                        if gate is not None:
                            gate.after_read(fr, info["nfr"], dp.inq, self.on_frame)
                        elif self.on_frame:
                            self.on_frame(fr)
                        S["frames"].append(fr)
                        self.log(dict(event="frame", **fr))
                lp("after", tpl)
                now = time.time()
                S["wall"] = wall0 + (now - t_seg)
                if now - last_log >= log_every:
                    last_log = now
                    self.log(self.progress(now - t_seg, S["n_em"] - n0))
                if now - last_ck >= ckpt_every:
                    resolve_all()
                    drain()
                    feed_pending()
                    if S["bad"] is None:
                        self.stream.load(dp.state())
                        self.save()
                    last_ck = time.time()
            TT = [("loop", time.time())]
            resolve_all()
            drain()
            TT.append(("drain", time.time()))
            if S["bad"] is None:
                feed_pending()
                torch.cuda.synchronize(dev)
            TT.append(("pending", time.time()))
        finally:
            if gate is not None:
                host.tool.script = gate.replay
            hq.put(None)
            ht.join(timeout=60)
            if ft is not None:                         # the host thread is done: the feeder may stop
                feedq.put(None)
                ft.join(timeout=10)
            hstale = hash_stale_reason(ht.is_alive(), len(hpend), hexit)
            if hp is not None:
                hp.restore()
                stats.update(host_printf_native=hp.n_native, host_printf_python=hp.n_python,
                             host_printf_checked=hp.n_checked)
            try:
                dstats = dp.stats()
            except Exception:                          # noqa: BLE001
                dstats = None
            try:
                if S["bad"] is None and os.environ.get("NS_NO_FINAL_CKPT") != "1" and dp.p.is_alive():
                    self.stream.load(dp.state())
            finally:
                if "TT" in locals():
                    TT.append(("stats", time.time()))
                if defer_close and dp is not None:
                    # (round 14) the caller closes the drafter when its own post-processing of the run is done
                    # (e1m1_faithful.gpu computes the seam state first: the drafter's shutdown in the background -- its
                    # process exit, the page-unlocking of its slots -- slowed that from 0.03 s to 0.26-0.55 s in half the runs)
                    self._dp_deferred = dp
                elif v13 and os.environ.get("NS13_ASYNC_CLOSE", "1") == "1":
                    # (v13) the drafter is not needed after the loop: its shutdown (process exit, unregistering its
                    # slots) runs in the background; the next run joins it first
                    th_c = threading.Thread(target=dp.close, kwargs=dict(only_dev=True), daemon=True)
                    th_c.start()
                    PipelinedVerifier3._closing.append(th_c)
                else:
                    dp.close()
                if "TT" in locals():
                    TT.append(("close", time.time()))
        if hstale is not None:
            # the chained stream hash S["H"] does not cover every accepted chunk: never report it (hard error)
            S["hash_stale"] = hstale
            raise StreamHashStale(hstale) from (hexit[0] if hexit else None)
        if S["bad"] is not None:
            S["n_em"] = min(S["n_em"], acc[0])
        S["wall"] = wall0 + (time.time() - t_seg)
        res = self.progress(time.time() - t_seg, S["n_em"] - n0)
        res.update(wait_s=round(S.get("wait_s", 0.0), 2), req_feed_s=round(S.get("req_feed_s", 0.0), 2),
                   loop="v4", draft="fast/records", hostdec=hostdec, merge_input=merge, defer_prtf=self.defer_prtf,
                   cross=cross, merge_fallbacks=S.get("merge_fallbacks", 0), host_stats={k: round(v, 3) for k, v in stats.items()},
                   first_chunks=S.get("first_chunks"), loop_prof=None if LP is None else {k: round(v, 3) for k, v in LP.items()},
                   draft_stats=dstats, xcheck=xcheck,
                   ev_stats={k: v for k, v in getattr(G, "stats", {}).items() if isinstance(v, (int, float))})
        ts = time.time()
        if S["bad"] is None and os.environ.get("NS_NO_FINAL_CKPT") != "1":
            self.save()
        res["final_ckpt_s"] = round(time.time() - ts, 2)
        if "TT" in locals():
            res["tail_marks"] = {k: round(v - t_seg, 3) for k, v in TT}
        return res


import atexit                            # noqa: E402
atexit.register(PipelinedVerifier3.join_closing)
