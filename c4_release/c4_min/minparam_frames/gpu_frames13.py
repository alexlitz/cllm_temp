"""GPU teacher-forced frame evaluator, v13 (round 11, opt-in `--ev v13`).  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.25

v12 (gpu_frames12: v11's P / M / T kernels + the device-resident memory store) with the same kernels and arithmetic;
what changes is scheduling around them:
  * (loop v4, fast_verify4) a chunk's records are uploaded on a dedicated copy stream, so the copy overlaps the previous
    chunk's kernels (the compute stream waits on the copy's event; the slot is released only after the chunk's own
    completion event, as before);
  * the host side of the loop and the drafter are pinned to disjoint core sets (NS13_AFFINITY), the stream hash runs on
    its own pool of pinned threads;
  * the dense input feed of the merged (request) chunks without the host synchronisations that do not decide anything
    (see V13Runner below), so its host work overlaps the previous chunk's kernels.
Every value the network computes is computed by the same kernels as v12; the gates are v12's (netspeed_gate12 with
--ev v13, merge_gate) plus the loop's own comparison of every emitted token.
"""
from __future__ import annotations

import contextlib
import os
import traceback
import warnings

import torch

from .gpu_frames12 import V12Runner


@contextlib.contextmanager
def sync_sites(path, tag=""):
    """(diagnostics) every host synchronisation inside the block, with its call stack, appended to `path`"""
    sites = []
    orig = warnings.showwarning

    def _sw(msg, *a, **k):
        sites.append(" | ".join(x.strip().replace("\n", " :: ") for x in traceback.format_stack(limit=7)[:-2]))
    warnings.showwarning = _sw
    torch.cuda.set_sync_debug_mode(1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = _sw
            yield
    finally:
        torch.cuda.set_sync_debug_mode(0)
        warnings.showwarning = orig
        with open(path, "a") as fh:
            for s in sites:
                fh.write(f"{tag} == {s}\n")


INT32_MAX = (1 << 31) - 1


# The dense (safe) path refused a valid stream when one piece held a row with an in-piece index >= 2^24 (one MI325X,
# 2026-12-26: token 36,920,553,294, row 16,787,619, the same in four runs; pieces ending before that row pass).  The operation
# that loses the index is not identified.  Pieces are therefore cut below 2^24 rows (a multiple of 35); the default piece
# (2,100,000) is far below, so default runs are unchanged.
SAFE_ROWS_MAX = 2 ** 24 // 35 * 35


class V13Runner(V12Runner):
    """v12 + lazy acceptance of records chunks (NS13_LAZY=1, default on): a records chunk is evaluated and its commit
    is launched WITHOUT the host reading its premise flags; the next chunk is launched behind it; then the host reads
    the flags (by then on the host already, the GPU busy with the next chunk).  Exactness argument:
      * the commit's store write is guarded ON THE DEVICE by a sticky abort flag = OR of every launched chunk's premise
        flags (fail = the run-time premises, deferred = the fatal checks): a chunk whose premise failed, and every chunk
        launched after it, writes nothing to the store (its slot keys are replaced by a value above the slot mask
        before the write kernel, so every thread of k_commit returns at its first test);
      * the host-side state a commit changes (next_pos, n, the frame anchor, the token context, the structural caches'
        entries) is snapshotted before each lazy chunk; a failed premise restores the snapshot of the failed chunk,
        clears the abort flag, and the failed chunk and every later one are evaluated again by v12's own path (fast,
        then safe retry, with its host syncs), in order;
      * nothing of a lazy chunk reaches the host's verification thread (its predictions' comparison, the record
        decode, the frames) before its premise flags were read and found clear.
    So every accepted chunk was evaluated on exactly the state v12 evaluates it on, by the same kernels.
    """
    _v13 = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._abort13 = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self._lazy_tok = None
        self._ctl13 = {k: int(v) for k, v in (x.split("=") for x in os.environ.get("NS13_CTL", "").split(",") if x)}
        self._lazy_n = 0
        if self._v12on:
            # the store's table sized for the commits in flight (capacity only: open addressing, any size holds the
            # same entries; v12's own sizing is headroom 1)
            self._p11.memcache.__dict__["_ht_headroom"] = int(os.environ.get("NS13_HT_HEADROOM", "4"))

    def _feed(self, toks, positions=None, record=False):
        """a records chunk in safe mode (its fast evaluation's premise failed).  v12 evaluates its tokens through the
        dense path in ONE piece (~1.1 KB of device memory per row: a 16.8M-row chunk does not fit).  Here the chunk is
        evaluated as consecutive pieces of at most NS13_SAFE_PIECE rows (records [a, b) with the record before a as the
        context), each committed before the next -- the serial feeds of smaller chunks (the loop's chunking is free:
        every chunk size reproduces the same stream) -- each piece first by v12's fast path and, only if ITS premise
        fails, by v12's safe path (exactly _feed_chunk6's rule, per piece)."""
        B = min(int(os.environ.get("NS13_SAFE_PIECE", "2100000")), SAFE_ROWS_MAX)
        if self._safe and self._rec_args is not None and positions is None and not record:
            rd, prc, nrec, mode = self._rec_args
            N = 35 * nrec + (1 if mode == 2 else 0)
            if N > B:
                assert B % 35 == 0
                R = B // 35
                ra = self._rec_args
                parts, nsafe = [], 0
                try:
                    for a in range(0, nrec, R):
                        b = min(nrec, a + R)
                        last = b == nrec
                        pr = prc if a == 0 else rd[a - 1]
                        self._rec_args = (rd[a:b].contiguous(), pr.contiguous(), b - a, mode if last else 1)
                        self._anchor = self.next_pos
                        self._safe = False
                        self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
                        p = V12Runner._feed(self, None, None, False)
                        if int(self._fail[0]) or self.force_retry:
                            self._pend, self._lsmC, self._deferred, self._ht_pend, self._flag11 = {}, {}, [], None, None
                            self._safe = True
                            p = V12Runner._feed(self, None, None, False)
                            self._safe = False
                            nsafe += 1
                        parts.append(p)
                        if not last and not (a == 0 and self._ctl13.get("piece_nocommit")):
                            self.commit_pending()       # (_safe False: the commit as _feed_chunk6 runs it)
                        elif not last:                  # (negative control) the first piece's entries never committed
                            self._pend, self._lsmC, self._deferred, self._ht_pend, self._flag11 = {}, {}, [], None, None
                        if os.environ.get("NS13_DEBUG") == "1":
                            import time as _t
                            torch.cuda.synchronize(self.dev)
                            print("NS13 piece", a, b, round(_t.time() % 1000, 3), nsafe, flush=True)
                finally:
                    self._rec_args = ra
                    self._safe = True
                    self._mm11 = None        # (the pieces' own comparisons are piece-relative: the caller compares preds)
                self.stats["v13_safe_pieces"] = self.stats.get("v13_safe_pieces", 0) + len(parts)
                self.stats["v13_safe_pieces_safe"] = self.stats.get("v13_safe_pieces_safe", 0) + nsafe
                return torch.cat([p.to(torch.int16) for p in parts])
        if (self._safe and toks is not None and self._rec_args is None and positions is None and not record
                and int(os.environ.get("NS13_SAFE_PIECE_TOK", "1")) == 1):
            """(wave 15, 2026-12-24) a TOKEN chunk in safe mode.  The run's first chunk is token mode (no previous record:
            fast_verify4.run), and when its premise fails v12 re-evaluates its tokens through the dense path in ONE piece
            (~1.1 KB per row: 16.8M rows do not fit an A5000 -- docs/GENERALITY_2026_12_24.md §6, mzoom).  As for records
            chunks: consecutive pieces of at most B rows (B a multiple of 35, so the frame phase is kept; a loop chunk starts
            at a step row), each committed before the next -- the serial feeds of smaller chunks -- with the context of piece
            k > 0 the 35 stream tokens before its first row (what _after_chunk keeps for a whole chunk); each piece first by
            v12's fast path and, only if ITS premise fails, by v12's safe path.  (Negative control NS13_CTL=piece_nocommit_tok=1:
            the commit between pieces is dropped.)"""
            N = int(toks.shape[0]) if isinstance(toks, torch.Tensor) else len(toks)
            if N > B:
                assert B % 35 == 0
                parts, nsafe = [], 0
                try:
                    for a in range(0, N, B):
                        b = min(N, a + B)
                        if a:
                            self._ctx_from_tokens(toks, a)
                            self._anchor = self.next_pos
                        self._safe = False
                        self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
                        p = V12Runner._feed(self, toks[a:b], None, False)
                        if int(self._fail[0]) or self.force_retry:
                            self._pend, self._lsmC, self._deferred, self._ht_pend, self._flag11 = {}, {}, [], None, None
                            self._safe = True
                            p = V12Runner._feed(self, toks[a:b], None, False)
                            self._safe = False
                            nsafe += 1
                        parts.append(p)
                        if b < N and not self._ctl13.get("piece_nocommit_tok"):
                            self.commit_pending()       # (_safe False: the commit as _feed_chunk6 runs it)
                        elif b < N:                      # (negative control) the piece's entries never committed
                            self._pend, self._lsmC, self._deferred, self._ht_pend, self._flag11 = {}, {}, [], None, None
                finally:
                    self._safe = True
                    self._mm11 = None
                self.stats["v13_safe_pieces_tok"] = self.stats.get("v13_safe_pieces_tok", 0) + len(parts)
                self.stats["v13_safe_pieces_tok_safe"] = self.stats.get("v13_safe_pieces_tok_safe", 0) + nsafe
                return torch.cat([p.to(torch.int16) for p in parts])
        if self._safe:
            if toks is not None:
                n = int(toks.shape[0]) if isinstance(toks, torch.Tensor) else len(toks)
            else:
                n = 35 * self._rec_args[2] + (1 if self._rec_args[3] == 2 else 0) if self._rec_args is not None else 0
            if n > SAFE_ROWS_MAX:
                raise RuntimeError(f"safe (dense) evaluation of {n} rows in one piece: limit {SAFE_ROWS_MAX} (row index < 2^24)")
        return V12Runner._feed(self, toks, positions, record)

    def _ctx_from_tokens(self, toks, a):
        """the token context (_ctx: device int16[35]) of the piece that starts at row a: the 35 stream tokens before it"""
        t = toks[a - 35:a]
        if not isinstance(t, torch.Tensor):
            import numpy as np
            t = torch.as_tensor(np.asarray(t).astype(np.int64))
        t = t.to(self.dev, non_blocking=True)
        if t.dtype != torch.int16:
            t = t.to(torch.int16)
        self._ctx = t[-35:].clone()

    def lazy_ok(self):
        return (self._v12on and not self._safe and not self.force_retry and self._lazy_tok is None
                and os.environ.get("NS13_LAZY", "1") == "1")

    # ------------------------------------------------------------------ host state a commit changes
    def _snap13(self):
        P = self._p11
        cs = []
        for n in P.sheads:
            hd = P.heads[n][1]
            if hd["own"]:
                c = hd["cache"]
                cs.append((c, c.pos, c.K, c.V, c.__dict__.get("_grp"), c.__dict__.get("hk"), c.__dict__.get("_clean")))
        return dict(next_pos=self.next_pos, n=self.n, anchor=self._anchor, ctx=self._ctx, caches=cs)

    def _restore13(self, s):
        self.next_pos, self.n, self._anchor, self._ctx = s["next_pos"], s["n"], s["anchor"], s["ctx"]
        for c, pos, K, V, grp, hk, clean in s["caches"]:
            c.pos, c.K, c.V = pos, K, V
            c._grp, c.hk, c._clean = grp, hk, clean
        self._pend, self._lsmC, self._deferred, self._ht_pend, self._flag11 = {}, {}, [], None, None
        self._lazy_tok = None

    # ------------------------------------------------------------------ lazy records chunk
    @torch.no_grad()
    def feed_records_lazy(self, rd, prc, nrec, halted):
        """as feed_records(commit=False) without the premise read.  Returns (preds, mm, token) -- token None: the chunk
        was resolved eagerly (it did not run the store path) -- or None if lazy evaluation is not available now."""
        if not self.lazy_ok():
            return None
        snap = self._snap13()
        self._anchor = self.next_pos
        self._rec_args = (rd.contiguous(), prc.contiguous(), int(nrec), 2 if halted else 1)
        self._mm11 = None
        try:
            with self._hp:
                self._sel = None
                self._graph_done = False
                self._adv = 0
                self._mtab = None
                self._pmin = self.next_pos
                self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
                preds = self._feed(None, None, False)
                self._lazy_n += 1
                if self._ctl13.get("fail") == self._lazy_n:      # (negative control) a failed premise in this chunk
                    self._fail.fill_(1)
                if self._ht_pend is None or self._mm11 is None:
                    # not the store path (e.g. the table could not hold the chunk): v12's own decision, now
                    if int(self._fail[0]) or self.force_retry:
                        self.stats["safe_retries"] = self.stats.get("safe_retries", 0) + 1
                        self._safe = True
                        try:
                            preds = self._feed(None, None, False)
                        finally:
                            self._safe = False
                    self._xdone = True
                    self._after_chunk(None, None)
                    self._ctx_from_records(rd, prc, nrec, halted)
                    return preds, self._mm11, None
        finally:
            self._rec_args = None
        self._xdone = True
        self._after_chunk(None, None)
        self._ctx_from_records(rd, prc, nrec, halted)
        tok = dict(snap=snap, pin=torch.zeros(2, dtype=torch.int32).pin_memory(), ev=None, i=self._lazy_n)
        self._lazy_tok = tok
        self.stats["v13_lazy_chunks"] = self.stats.get("v13_lazy_chunks", 0) + 1
        return preds, self._mm11, tok

    def _ctx_from_records(self, rd, prc, nrec, halted):
        """V12Runner.feed_records' tail: the next token chunk's context from the last two records (device)"""
        if self._v12on and nrec >= 1 and not halted:
            from .fast_verify4 import fdx, ids
            two = torch.cat([prc.view(1, 8), rd.view(-1, 8)])[-2:].contiguous()
            D = torch.empty(70, dtype=torch.int16, device=self.dev)
            fdx().expand(two, D, 0, ids())
            self._ctx = D[34:69].clone()

    def commit_pending(self):
        tok, self._lazy_tok = self._lazy_tok, None
        if tok is None:
            return super().commit_pending()
        # the premise flags of this chunk (not read here): fail (-> v12's safe retry) and the deferred fatal checks
        d = torch.stack(self._deferred).any() if self._deferred else torch.zeros((), dtype=torch.bool, device=self.dev)
        self._deferred = []
        fl = torch.stack([(self._fail[0] != 0), d]).to(torch.int32)
        self._abort13.bitwise_or_(fl.max().reshape(1))
        hp = self._ht_pend
        if hp is not None and self._ctl13.get("noguard") != tok["i"]:
            cargs, NE = hp
            assert int(cargs[3].shape[0]) - 1 < INT32_MAX        # (the slot mask: an INT32_MAX key is above it)
            if NE:
                cargs[0][:NE].masked_fill_(self._abort13[0] != 0, INT32_MAX)     # guarded: an aborted chunk writes nothing
        super().commit_pending()
        tok["pin"].copy_(fl, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.dev))
        tok["ev"] = ev

    def resolve13(self, tok):
        """True: the lazy chunk's premises held (it is accepted as v12 would have accepted its fast evaluation)"""
        tok["ev"].synchronize()
        f, d = (int(x) for x in tok["pin"].tolist())
        if d:
            raise AssertionError("a deferred check failed (cam hash collision or step rows before the step lane is final)")
        return f == 0

    def rollback13(self, tok):
        if os.environ.get("NS13_DEBUG") == "1":
            import time as _t
            print("NS13 rollback at", round(_t.time() % 1000, 3), flush=True)
        """the state before the lazy chunk `tok` (every later lazy chunk wrote nothing to the store: abort was set)"""
        torch.cuda.current_stream(self.dev).synchronize()
        self._restore13(tok["snap"])
        self._abort13.zero_()
        self.stats["v13_rollbacks"] = self.stats.get("v13_rollbacks", 0) + 1
