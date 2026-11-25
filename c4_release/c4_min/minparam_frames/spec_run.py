"""Sound speculation (chunked verify) for the framed fp64 / fp32 machines.  *[draft — AI-written, pending review]*

Public API (import from other branches):

    from c4_min.minparam_frames import spec_run as S
    out = S.generate(code, "fp64", drafter=S.reference_drafter(code))    # base builds
    eng = S.SpecFrameEngine("fp64", "neural", drafter)                    # I/O builds: drop-in
    io05b_run.run_io(eng, ...)                                            # for io_gate.FrameEngine

A drafter is any callable drafter(pos, n) -> list of up to n token ids (VBASE ids) predicted for
emitted positions pos, pos+1, ...  Wrong or empty drafts change only the speed: every emitted
token is the network's own argmax at its position (batch.speculate).
"""
from __future__ import annotations

import random
import time
from typing import Callable, List, Optional, Sequence

from . import codec as C
from .batch import BatchRunner, speculate

VB = C.VBASE


# ------------------------------------------------------------------ drafters --
class TokenDrafter:
    """Draft from a token-id list (the emitted stream of a reference run), optionally tampered."""

    def __init__(self, ids: Sequence[int], kind: str = "honest", seed: int = 0):
        self.kind = kind
        ids = list(ids)
        if kind == "honest":
            self.ids = ids
        elif kind == "empty":
            self.ids = []
        elif kind == "corrupt":            # every 97th token replaced by another valid id
            self.ids = [(_other(t) if i % 97 == 96 else t) for i, t in enumerate(ids)]
        elif kind == "shift":              # off by one position
            self.ids = ids[1:]
        elif kind == "random":
            rnd = random.Random(seed)
            self.ids = [VB + rnd.randrange(C.VOCAB) for _ in ids]
        elif kind == "io_tamper":          # output bytes flipped, request/frame ends swapped
            self.ids = _io_tamper(ids)
        else:
            raise KeyError(kind)

    def __call__(self, pos, n):
        return self.ids[pos:pos + n]


def _other(t):
    if VB <= t < VB + 256:
        return VB + ((t - VB) ^ 0x5A)
    return VB + C.L_END if t != VB + C.L_END else VB + C.L_MNP


def _io_tamper(ids):
    out = list(ids)
    for i, t in enumerate(out):
        if t == VB + C.L_THEND and i + 1 < len(out):
            out[i + 1] = VB + ((out[i + 1] - VB) ^ 0x21)        # stdout byte
        elif t == VB + C.L_TOOL:
            out[i] = VB + C.L_END                                # hide the request
        elif t == VB + C.L_END and i % 3 == 0:
            out[i] = VB + C.L_TOOL                               # invent a request
    return out


def reference_drafter(code, kind="honest", max_steps=10 ** 7):
    """Base builds: draft = the 0.5B reference frame stream (validate_autonomous_corpus88)."""
    from .run import reference_tokens
    ref, exp = reference_tokens(code, max_steps)
    return TokenDrafter(exp, kind), ref, exp


# ------------------------------------------------------------------ base builds --
def generate(code, kind="fp64", drafter: Optional[Callable] = None, net=None, max_tokens=10 ** 9,
             chunk=35 * 32, record=False, stats=None):
    """Speculative counterpart of run.generate (same prompt, same stop at HALT)."""
    from .run import get_net
    spec, comp = net if net is not None else get_net(kind)
    br = BatchRunner(comp, record=record)
    prompt = [t - VB for t in C.build_prompt(code)]
    st = stats if stats is not None else {}
    dr = drafter or (lambda pos, n: [])
    loc = lambda pos, n: [t - VB for t in dr(pos, n)]
    t0 = time.perf_counter()
    em, _ = speculate(br, prompt, loc, stop_local=(C.L_HALT,), max_tokens=max_tokens, chunk=chunk,
                      stats=st)
    t1 = time.perf_counter()
    return dict(emitted=[VB + t for t in em], prompt_tokens=len(prompt), seconds=t1 - t0,
                forwards_rows=st["fed_rows"], stats=st, runner=br)


# ------------------------------------------------------------------ I/O builds --
class SpecFrameEngine:
    """io05b_run engine (generate(ctx, n_check, limit)) with batched prefill and chunked verify.
    Same contract as io_gate.FrameEngine: prefill ctx, report the first replayed position whose
    argmax differs from ctx, decode until HALT / TOOL_CALL / limit."""

    def __init__(self, kind, mode, drafter: Optional[Callable] = None, chunk=35 * 32,
                 prefill_chunk=4096):
        from .io_gate import get_io_net, STOP
        self.spec, self.net = get_io_net(kind, mode)
        self.drafter = drafter or (lambda pos, n: [])
        self.chunk = chunk
        self.prefill_chunk = prefill_chunk
        self.stop = tuple(t - VB for t in STOP)
        self.emitted_total = 0          # emitted-stream index of the next generated token
        self.forwards = 0
        self.stats = {}
        self.calls = []

    def generate(self, ctx, n_check, limit):
        br = BatchRunner(self.net)
        st = {}
        t0 = time.perf_counter()
        base = self.emitted_total
        dr = lambda pos, n: [t - VB for t in self.drafter(pos, n)]
        em, replay = speculate(br, [t - VB for t in ctx], dr, stop_local=self.stop,
                               max_tokens=limit, chunk=self.chunk, emitted_base=base,
                               prefill_chunk=self.prefill_chunk, stats=st)
        start = len(ctx) - n_check
        bad = None
        for p in range(max(0, start - 1), len(ctx) - 1):
            if VB + replay[p] != ctx[p + 1]:
                bad = p + 1
                break
        out = [VB + t for t in em]
        self.emitted_total += len(out)
        self.forwards += br.n
        for k, v in st.items():
            self.stats[k] = self.stats.get(k, 0) + v
        self.calls.append(dict(ctx=len(ctx), out=len(out), s=round(time.perf_counter() - t0, 3)))
        return out, bad


# ------------------------------------------------------------------ long runs --
class TraceStream:
    """Reference token stream served lazily from a reference trace (list of frame states, the
    validate_autonomous_corpus88.reference format) -- no materialised token list."""

    def __init__(self, trace, halted=True):
        self.trace = trace
        self.n = len(trace) * C.FRAME + (1 if halted else 0)
        self._k, self._f = -1, None

    def tok(self, pos):
        k = pos // C.FRAME
        if k >= len(self.trace):
            return VB + C.L_HALT
        if k != self._k:
            self._k, self._f = k, C.frame_tokens(self.trace[k])
        return self._f[pos % C.FRAME]

    def __call__(self, pos, n):
        return [self.tok(p) for p in range(pos, min(self.n, pos + n))]


def generate_stream(code, ref_stream: TraceStream, drafter=None, net=None, kind="fp64",
                    chunk=35 * 32, progress_every=0, log=None):
    """Long run: speculative decode with every emitted token compared on the fly against
    ref_stream (and hashed); nothing but counters is kept.  drafter defaults to ref_stream."""
    import hashlib
    from .run import get_net
    spec, comp = net if net is not None else get_net(kind)
    br = BatchRunner(comp)
    prompt = [t - VB for t in C.build_prompt(code)]
    st = {}
    dr = drafter or ref_stream
    loc = lambda pos, n: [t - VB for t in dr(pos, n)]
    state = dict(n=0, bad=None, h=hashlib.sha256(), next=progress_every)
    t0 = time.perf_counter()

    def on_tokens(ts):
        for t in ts:
            g = VB + t
            if state["bad"] is None and (state["n"] >= ref_stream.n or g != ref_stream.tok(state["n"])):
                state["bad"] = state["n"]
            state["h"].update(g.to_bytes(4, "little"))
            state["n"] += 1
        if progress_every and state["n"] >= state["next"]:
            state["next"] += progress_every
            el = time.perf_counter() - t0
            msg = dict(tokens=state["n"], steps=state["n"] // C.FRAME, s=round(el, 1),
                       tok_per_s=round(state["n"] / el), bad=state["bad"], cache_rows=br.cache_rows(),
                       pruned=br.pruned)
            if log:
                log(msg)
    speculate(br, prompt, loc, stop_local=(C.L_HALT,), max_tokens=ref_stream.n + 35, chunk=chunk,
              stats=st, on_tokens=on_tokens)
    t1 = time.perf_counter()
    exact = state["bad"] is None and state["n"] == ref_stream.n
    return dict(exact=exact, first_bad=state["bad"], emitted=state["n"], expected=ref_stream.n,
                stream_sha256_u32le=state["h"].hexdigest(), seconds=t1 - t0, prompt_tokens=len(prompt),
                stats=st, cache_rows=br.cache_rows(), pruned=br.pruned)
