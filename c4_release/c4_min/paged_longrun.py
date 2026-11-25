"""Code paging + context compaction for the 0.5B VM (OPT-IN driver; no weight change).

docs/SELFHOST_05B.md.  Extends c4_min/autonomous_longrun.py (frame-selection compaction):

* The prompt holds only a RESIDENT subset of the program: ``BOS, entry(i) for i in resident
  (ascending), SEED, seed frame``.  Each entry is the same 8 tokens build_prompt emits for
  instruction i (``MIN, i & 0xFF, (i >> 8) & 0xFF, OP, imm bytes``), verbatim.  The fetch
  CAM is content-addressed by the low 16 index bits (fetch lemma, phase-compensated, every
  PC, every competing index, every distance <= 32,767), so a resident subset with distinct
  low-16 indices fetches exactly what the full program would, for every resident index.
* Residency rule (P1): every PC a frame in the context is fetched through is resident:
  PC(f) for every context frame f, and PC 0 (the seed frame's).  The next frame fetches
  through PC(last), so it is included.  P2: no two resident instructions share low 16 bits.
* Page miss: at a frame boundary, if the page of PC(last) is not resident, the host
  rebuilds the context (it also compacts, rules R1-R4 unchanged) with pages chosen as:
  the pages P1 requires, then most-recently-used pages up to the code budget.  The host
  decodes PC tokens to pick pages; it never creates or alters a token -- every prompt token
  is a verbatim program entry, every frame token was emitted by the model.
* Optional live-set rules (OFF by default; each strains "host computes nothing" no more
  than compaction does, and each has a stated premise):
    drop_popped_stack (R_SP): a stack byte below the current SP (and at or above the lowest
      SP seen) has no live reader.  Premise P_SP: the program never loads a stack byte that
      it has not re-written since it was popped.  A violation is not silent: the model then
      reads another key/sink and the per-token comparison fails.
    drop_zero_bytes (R_Z): a byte whose latest emitted value is 0 needs no key, provided no
      other kept frame carries a key for it (then the zero sink answers 0).  No premise.

Engines: anything with ``prefill(ids) -> first token`` and ``advance(last, draft) -> list
of emitted tokens`` (all model argmaxes; speculative when ``draft`` is non-empty).
Tokens emitted past a frame boundary at which the host rebuilds are discarded (they were
computed in a context the plain loop would not use); the rebuild's prefill supplies the
next token.  So with or without speculation every kept token is the argmax in exactly the
context the plain paged loop uses.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

from . import isa
from .autonomous_longrun import FrameMeta, select_frames

FRAME = 35
M32 = 0xFFFFFFFF


@dataclass
class PagedConfig:
    frame_tokens: int = 9000          # compaction trigger: frame-region tokens (memory age budget)
    code_tokens: int = 8000           # resident program budget (8 tokens per instruction)
    page: int = 32                    # instructions per page (aligned)
    tail: int = 3
    compact_every: Optional[int] = None   # force a rebuild every N frames (testing)
    max_positions: int = 32768
    mru: bool = True                  # fill the budget with most-recently-used pages
    prefetch: int = 0                 # BFS levels of static successor pages of PC(last)
    drop_popped_stack: bool = False
    drop_zero_bytes: bool = False
    stack_hi: int = 0x400008          # R_SP applies to [lowest SP seen, current SP) below this


@dataclass
class PagedRun:
    emitted: List[int] = field(default_factory=list)
    frames: int = 0
    halted: bool = False
    termination: Optional[str] = None
    rebuilds: int = 0
    page_misses: int = 0
    compactions: int = 0
    prefill_tokens: int = 0
    max_context: int = 0
    max_kept_frames: int = 0
    max_resident: int = 0
    discarded_tokens: int = 0
    wall_seconds: float = 0.0
    prefill_seconds: float = 0.0
    rounds: int = 0
    log: List[dict] = field(default_factory=list)


def entry_ids(A, i: int, ins: isa.Instr) -> List[int]:
    return ([A.T_MIN, A.T_BYTE(i & 0xFF), A.T_BYTE((i >> 8) & 0xFF), A.T_OP(ins.op)]
            + [A.T_BYTE((int(ins.imm) >> (8 * j)) & 0xFF) for j in range(4)])


def paged_prompt(A, code: Sequence[isa.Instr], resident: Sequence[int],
                 input_tokens: Optional[Sequence[int]] = None) -> List[int]:
    """``input_tokens`` (I/O build, docs/IO_05B.md): the input section, placed between the
    program entries and SEED exactly as autonomous_qwen05b_io.build_prompt_io places it."""
    ids = [A.T_BOS]
    for i in sorted(resident):
        ids += entry_ids(A, i, code[i])
    return ids + list(input_tokens or []) + [A.T_SEED] + A.seed_frame_ids()


def _word(A, ids, start):
    return sum((ids[start + j] - A.VBASE) << (8 * j) for j in range(4))


class Pager:
    """Page bookkeeping.  Pages are aligned blocks of cfg.page instruction indices."""

    def __init__(self, n_code: int, cfg: PagedConfig, code=None):
        self.n, self.cfg, self.code = n_code, cfg, code
        self.max_pages = max(1, cfg.code_tokens // (8 * cfg.page))
        self.resident: Set[int] = set()
        self.last_use: Dict[int, int] = {}

    def page(self, pc: int) -> int:
        return pc // self.cfg.page

    def indices(self, pages) -> List[int]:
        P = self.cfg.page
        return [i for p in sorted(pages) for i in range(p * P, min(self.n, (p + 1) * P))]

    def touch(self, pc: int, t: int):
        if 0 <= pc < self.n:
            self.last_use[self.page(pc)] = t

    def successors(self, p: int) -> List[int]:
        """Static successor pages of page p: the next page and every JMP/JSR/BZ/BNZ target
        in p (read from the program, as compaction reads store widths)."""
        P, out = self.cfg.page, []
        if (p + 1) * P < self.n:
            out.append(p + 1)
        for i in range(p * P, min(self.n, (p + 1) * P)):
            ins = self.code[i]
            if ins.op in (isa.JMP, isa.JSR, isa.BZ, isa.BNZ) and 0 <= int(ins.imm) < self.n:
                out.append(int(ins.imm) // P)
        return out

    def choose(self, needed_pcs: Set[int], hot_pc: Optional[int] = None) -> Optional[Set[int]]:
        """P1 pages + prefetch + MRU pages up to the budget, P2 alias-free.  None = cannot."""
        P = self.cfg.page
        need = {self.page(pc) for pc in needed_pcs}
        slots = 65536 // P if P <= 65536 else 1          # alias classes of aligned pages
        assert 65536 % P == 0, "page size must divide 65536"
        cls = {}
        for p in need:
            c = p % slots
            if c in cls and cls[c] != p:
                return None                                # two needed pages alias mod 2^16
            cls[c] = p
        if len(need) > self.max_pages:
            return None
        chosen = set(need)
        if self.cfg.prefetch and hot_pc is not None and 0 <= hot_pc < self.n:
            frontier = [self.page(hot_pc)]
            for _ in range(self.cfg.prefetch):
                nxt = []
                for q in frontier:
                    for r in self.successors(q):
                        if len(chosen) >= self.max_pages:
                            break
                        if r in chosen or (r % slots) in cls:
                            continue
                        chosen.add(r); cls[r % slots] = r; nxt.append(r)
                frontier = nxt
        for p in ([] if not self.cfg.mru else sorted(self.last_use, key=lambda q: -self.last_use[q])):
            if len(chosen) >= self.max_pages:
                break
            if p in chosen or (p % slots) in cls:
                continue
            chosen.add(p)
            cls[p % slots] = p
        return chosen


def run_paged(A, engine, code: Sequence[isa.Instr], cfg: PagedConfig, *, max_frames: int,
              draft: Optional[Callable[[int, int], List[int]]] = None, S: int = 140,
              max_seconds: float = 1e12, log_every: int = 0, logf=None,
              input_tokens: Optional[List[int]] = None, input_mem: Optional[Dict[int, int]] = None,
              request_token: Optional[int] = None,
              on_request: Optional[Callable[[int], List[int]]] = None) -> PagedRun:
    """draft(n, k): proposed tokens for emitted positions n .. n+k-1 (may be wrong/short).

    I/O build (opt-in; all None = the plain paged driver): ``input_tokens`` is the input
    section (a list the driver extends in place), ``input_mem`` the byte memory those rows
    write (byte -> value; R_Z keeps a zero writer when a non-zero input row holds its byte,
    else the row would answer instead of the sink).  A frame ending in ``request_token``
    (T_TOOL_CALL) is a request: ``on_request(frame_index)`` returns the tokens the host
    appends to the input section, and the context is rebuilt (same rule as a page miss)."""
    input_mem = input_mem if input_mem is not None else {}
    out = PagedRun()
    t_start = time.monotonic()
    pager = Pager(len(code), cfg, code)
    context: List[FrameMeta] = []
    writer: Dict[int, int] = {}          # byte -> emission index of latest writer
    value: Dict[int, int] = {}           # byte -> latest emitted value (R_Z)
    min_sp = [M32]
    prompt_len = [0]
    pc_of: Dict[int, int] = {0: 0}       # emission index -> PC token value (0 = seed)
    prev_pc = 0
    since = 0

    def live_set(cur_sp: int) -> Set[int]:
        def needed(b):
            if cfg.drop_popped_stack and min_sp[0] <= b < cur_sp and b < cfg.stack_hi:
                return False
            if cfg.drop_zero_bytes and value.get(b, 1) == 0 and input_mem.get(b, 0) == 0:
                return False
            return True
        return {w for b, w in writer.items() if needed(b)}

    def select(cur_sp: int) -> List[FrameMeta]:
        if not context:
            return []
        live = live_set(cur_sp)
        by = {m.index: m for m in context}
        while True:
            keep = set(select_frames(context, live, tail=cfg.tail))
            if not (cfg.drop_popped_stack or cfg.drop_zero_bytes):
                break
            # a dropped writer's byte must have no OTHER kept key (else an older value would
            # answer instead of the sink); restore such writers and close again.
            extra = set()
            for i in keep:
                m = by[i]
                if m.is_store:
                    for j in range(m.width):
                        b = (m.addr + j) & M32
                        w = writer.get(b)
                        if w is not None and w not in keep and w in by and w not in live:
                            if not (cfg.drop_popped_stack and min_sp[0] <= b < cur_sp
                                    and b < cfg.stack_hi):
                                extra.add(w)
            if not extra:
                break
            live |= extra
        return [m for m in context if m.index in keep]

    def rebuild(cur_sp: int, why: str):
        nonlocal context
        t0 = time.monotonic()
        kept = select(cur_sp)
        if len(kept) < len(context):
            out.compactions += 1
        context = kept
        need = {p for p in ({pc_of[m.index] for m in context} | {0}) if 0 <= p < len(code)}
        pages = pager.choose(need, pc_of[context[-1].index] if context else 0)
        if pages is None:
            return None, "code_set_too_large"
        pager.resident = pages
        res = pager.indices(pages)
        prompt = paged_prompt(A, code, res, input_tokens)
        ids = prompt + [t for m in context for t in m.ids]
        if FRAME * len(context) + FRAME >= cfg.frame_tokens and not cfg.compact_every:
            return None, "live_set_too_large"
        if len(ids) + 2 * FRAME >= cfg.max_positions:
            return None, "positions_exhausted"
        out.rebuilds += 1
        out.prefill_tokens += len(ids)
        out.max_context = max(out.max_context, len(ids))
        out.max_kept_frames = max(out.max_kept_frames, len(context))
        out.max_resident = max(out.max_resident, len(res))
        prompt_len[0] = len(prompt)
        if hasattr(engine, "sync"):                 # schedule simulators only (RefEngine)
            engine.sync(len(out.emitted))
        nxt = engine.prefill(ids)
        out.prefill_seconds += time.monotonic() - t0
        if logf and (log_every and out.rebuilds % log_every == 0):
            logf(dict(frame=out.frames, why=why, kept=len(context), resident=len(res),
                      ctx=len(ids), wall=round(time.monotonic() - t_start, 1)))
        return (nxt, len(ids)), None

    # initial context: P1 pages for the seed (PC 0) plus MRU (none yet) -> page of 0
    pager.touch(0, 0)
    r, err = rebuild(cfg.stack_hi, "start")
    if err:
        out.termination = err
        return out
    nxt, ctx_len = r
    current: List[int] = []
    pending = [nxt]
    while True:
        stop = False
        rebuilt = False
        while pending:
            tok = pending.pop(0)
            out.emitted.append(tok)
            if tok == A.T_HALT:
                out.halted, out.termination, stop = True, "halt", True
                break
            current.append(tok)
            if len(current) < FRAME:
                continue
            out.frames += 1
            k = out.frames
            is_store = current[A.O_MEMM] == A.T_MST
            meta = FrameMeta(k, current, is_store)
            op = code[prev_pc].op if 0 <= prev_pc < len(code) else None
            if is_store:
                meta.addr = _word(A, current, A.O_A0)
                meta.width = 1 if op == isa.SC else 4
                val = _word(A, current, A.O_V0)
                for j in range(meta.width):
                    b = (meta.addr + j) & M32
                    writer[b] = k
                    value[b] = (val >> (8 * j)) & 0xFF
            context.append(meta)
            prev_pc = _word(A, current, A.OFF["PC"] + 1)
            cur_sp = _word(A, current, A.OFF["SP"] + 1)
            min_sp[0] = min(min_sp[0], cur_sp)
            pc_of[k] = prev_pc
            pager.touch(prev_pc, k)
            current = []
            since += 1
            if k >= max_frames:
                out.termination, stop = "frame_budget", True
                break
            if time.monotonic() - t_start > max_seconds:
                out.termination, stop = "wall_timeout", True
                break
            # a PC past the program (the frame of HALT) is never fetched: the token after
            # its END is HALT, decided by the frame's own (resident) op.
            miss = 0 <= prev_pc < len(code) and pager.page(prev_pc) not in pager.resident
            full = (ctx_len - len(pending) + 1 + FRAME - prompt_len[0] >= cfg.frame_tokens
                    or ctx_len - len(pending) + 1 + 2 * FRAME >= cfg.max_positions)
            forced = bool(cfg.compact_every) and since >= cfg.compact_every
            req = request_token is not None and meta.ids[-1] == request_token
            if req:
                out.requests = getattr(out, "requests", 0) + 1
                add = list(on_request(k) if on_request else [])
                input_tokens.extend(add)
            if miss or full or forced or req:
                out.page_misses += int(miss)
                out.discarded_tokens += len(pending)
                pending = []
                r, err = rebuild(cur_sp, "request" if req else
                                 ("miss" if miss else ("full" if full else "forced")))
                if err:
                    out.termination, stop = err, True
                    break
                nxt, ctx_len = r
                pending = [nxt]
                since = 0
                rebuilt = True
                continue
        if stop:
            break
        if rebuilt:
            continue
        n = len(out.emitted)
        d = draft(n, S - 1) if draft else []
        if hasattr(engine, "sync"):
            engine.sync(n)
        new = engine.advance(out.emitted[-1], d)
        out.rounds += 1
        ctx_len += len(new)
        out.max_context = max(out.max_context, ctx_len)
        pending = list(new)
    out.wall_seconds = time.monotonic() - t_start
    out.memory = value                    # byte -> latest value, decoded from emitted store frames
    return out


# ------------------------------------------------------------------------ engines ----
class LeanEngine:
    """fast_qwen05b.LeanVM through the speculative decoder (B=1)."""

    def __init__(self, vm, cap: int = 32768 + 256, chunk: int = 1024):
        from .spec_qwen05b import SpecDecoder
        self.dec = SpecDecoder(vm)
        self.vm, self.cap, self.chunk = vm, cap, chunk
        vm.softmax_lastdim = True        # opt-in kernel layout (fast_qwen05b), same math

    def _retry(self, fn):
        """A shared GPU can run out of memory transiently: free the cache, wait, redo the
        SAME computation (prefill rebuilds from scratch; advance restores the KV length)."""
        import torch
        for attempt in range(1000):
            T0 = getattr(self.vm, "T", 0)
            try:
                return fn()
            except torch.OutOfMemoryError:
                self.vm.T = T0
                torch.cuda.empty_cache()
                self.oom_retries = getattr(self, "oom_retries", 0) + 1
                time.sleep(60)
        raise RuntimeError("out of memory for 1000 minutes")

    def prefill(self, ids):
        """Chunked prefill (KV cache of the earlier chunks + the next chunk, causal): bounds
        the attention-score memory at long contexts; same tokens, same positions."""
        def go():
            self.vm.reset(1, cap=self.cap)
            nxt = None
            for a in range(0, len(ids), self.chunk):
                nxt = self.vm.forward([ids[a:a + self.chunk]])[0]
            return nxt
        return self._retry(go)

    def advance(self, last, draft):
        return self._retry(lambda: self.dec.advance(last, draft))


class HFEngine:
    """Stock transformers model, input_ids + DynamicCache only (guarded)."""

    def __init__(self, model):
        import torch
        self.model, self.torch = model, torch
        self.dev = next(model.parameters()).device
        self.cache = None

    def _fwd(self, ids):
        torch = self.torch
        with torch.no_grad():
            return self.model(input_ids=torch.tensor([ids], dtype=torch.long, device=self.dev),
                              past_key_values=self.cache, use_cache=True)

    def prefill(self, ids):
        from transformers import DynamicCache
        self.cache = DynamicCache()
        return int(self._fwd(ids).logits[0, -1].argmax().item())

    def advance(self, last, draft):
        chunk = [last] + list(draft)
        n0 = self.cache.get_seq_length()
        preds = self._fwd(chunk).logits[0].argmax(-1).tolist()
        j = 0
        while j < len(draft) and preds[j] == draft[j]:
            j += 1
        self.cache.crop(n0 + j + 1)
        return preds[:j + 1]


class RefEngine:
    """Schedule simulator: a perfect model that returns the reference tokens (no weights).
    Used only to measure rebuild/page-miss/prefill schedules before a real run."""

    def __init__(self, get, chunk: int = 35 * 8):
        self.get, self.n, self.chunk = get, 0, chunk

    def sync(self, n):
        self.n = n

    def prefill(self, ids):
        return self.get(self.n, 1)[0]

    def advance(self, last, draft):
        return self.get(self.n, self.chunk)
