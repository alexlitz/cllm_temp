"""Run the autonomous 0.5B VM past its context window by frame selection.

See docs/AUTONOMOUS_VM_LONGRUN.md.  At a frame boundary the context is rebuilt as
``prompt + a subset of the already-emitted frames, verbatim and in order`` and the
stock prefill is re-run.  The host never creates a token: it decodes PC / address
byte tokens, looks up opcodes in the program (store width), tracks the latest
writer of each byte address, and selects frames by rules R1-R4.

Every forward is ``model(input_ids=..., past_key_values=cache, use_cache=True)``;
a guard asserts no other argument reaches the model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import torch

from . import isa

FRAME = 35


@dataclass
class FrameMeta:
    index: int                 # 1-based emission index
    ids: List[int]
    is_store: bool
    addr: int = 0
    width: int = 0


@dataclass
class LongRun:
    emitted: List[int] = field(default_factory=list)   # full stream, incl. HALT
    frames: int = 0
    halted: bool = False
    termination: Optional[str] = None
    compactions: int = 0
    forwards: int = 0
    prefill_tokens: int = 0
    max_context: int = 0
    max_kept_frames: int = 0
    wall_seconds: float = 0.0
    kept_history: List[int] = field(default_factory=list)


def _word(A, ids, start):
    return sum((ids[start + j] - A.VBASE) << (8 * j) for j in range(4))


def select_frames(metas: List[FrameMeta], live: Set[int], tail: int = 3) -> List[int]:
    """Rules R1-R4 over the frames currently in context (ascending emission
    index, with gaps).  Returns the kept emission indices, ascending."""
    by_index = {m.index: m for m in metas}
    last = metas[-1].index
    keep: Set[int] = set(i for i in live if i in by_index)
    for i in range(max(1, last - tail + 1), last + 1):          # R1
        if i in by_index:
            keep.add(i)
    changed = True
    while changed:
        changed = False
        for i in list(keep):
            m = by_index[i]
            if m.is_store and i - 1 >= 1 and i - 1 not in keep:    # R3
                # A kept store's true predecessor is always still in context:
                # it was kept by R3 at every earlier compaction.
                assert i - 1 in by_index, ("missing predecessor", i)
                keep.add(i - 1)
                changed = True
            nxt = by_index.get(i + 1)
            if nxt is not None and nxt.is_store and i + 1 not in keep:   # R4
                keep.add(i + 1)
                changed = True
        first = by_index.get(1)                                    # R4, k = seed
        if first is not None and first.is_store and 1 not in keep:
            keep.add(1)
            changed = True
    return sorted(keep)


def run_longrun(A, model, code, *, max_frames: int, compact_tokens: int = 9000,
                compact_every: Optional[int] = None, max_seconds: float = 1e9,
                tail: int = 3, log=None) -> LongRun:
    """Greedy AR loop with frame-selection compaction.  ``compact_every`` forces
    a compaction every N frames (testing); otherwise compaction triggers when
    the context reaches ``compact_tokens``."""
    from transformers import DynamicCache
    device = next(model.parameters()).device
    prompt = A.build_prompt(code)
    out = LongRun()
    started = time.monotonic()

    original = model.forward

    def guarded(*args, **kwargs):
        assert not args and set(kwargs) == {"input_ids", "past_key_values", "use_cache"}
        assert kwargs["input_ids"].dtype == torch.long and kwargs["use_cache"] is True
        out.forwards += 1
        return original(**kwargs)

    context: List[FrameMeta] = []        # frames currently visible, ascending
    writer: Dict[int, int] = {}          # byte address -> emission index of latest writer
    prev_pc = 0                          # PC of the previous frame (seed: 0)
    since_compact = 0
    model.forward = guarded
    try:
        with torch.no_grad():
            def prefill():
                ids = prompt + [t for m in context for t in m.ids]
                out.prefill_tokens += len(ids)
                out.max_context = max(out.max_context, len(ids))
                cache = DynamicCache()
                res = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                            past_key_values=cache, use_cache=True)
                return cache, len(ids), int(res.logits[0, -1].argmax().item())

            cache, ctx_len, nxt = prefill()
            current: List[int] = []
            while True:
                out.emitted.append(nxt)
                if nxt == A.T_HALT:
                    out.halted, out.termination = True, "halt"
                    break
                current.append(nxt)
                if len(current) == FRAME:
                    out.frames += 1
                    op = code[prev_pc].op if 0 <= prev_pc < len(code) else None
                    is_store = current[A.O_MEMM] == A.T_MST
                    meta = FrameMeta(out.frames, current, is_store)
                    if is_store:
                        meta.addr = _word(A, current, A.O_A0)
                        meta.width = 1 if op == isa.SC else 4
                        for j in range(meta.width):
                            writer[(meta.addr + j) & 0xFFFFFFFF] = meta.index
                    context.append(meta)
                    prev_pc = _word(A, current, A.OFF["PC"] + 1)
                    current = []
                    since_compact += 1
                    if out.frames >= max_frames:
                        out.termination = "frame_budget"
                        break
                    if time.monotonic() - started > max_seconds:
                        out.termination = "wall_timeout"
                        break
                    ctx_tokens = ctx_len + 1          # + the token about to be fed
                    due = (since_compact >= compact_every if compact_every
                           else ctx_tokens + FRAME >= compact_tokens)
                    if due:
                        keep = select_frames(context, set(writer.values()), tail=tail)
                        if len(keep) < len(context):
                            keep_set = set(keep)
                            context = [m for m in context if m.index in keep_set]
                            out.compactions += 1
                            out.max_kept_frames = max(out.max_kept_frames, len(context))
                            out.kept_history.append(len(context))
                            if (not compact_every and
                                    len(prompt) + FRAME * len(context) + 4 * FRAME >= compact_tokens):
                                out.termination = "live_set_too_large"
                                break
                            cache, ctx_len, nxt = prefill()
                            since_compact = 0
                            if log and out.compactions % 20 == 0:
                                log(f"frame {out.frames}: compaction {out.compactions}, "
                                    f"kept {len(context)} frames, ctx {ctx_len}")
                            continue
                        since_compact = 0
                        if not compact_every and ctx_tokens + FRAME >= compact_tokens:
                            out.termination = "live_set_too_large"
                            break
                res = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
                            past_key_values=cache, use_cache=True)
                ctx_len += 1
                out.max_context = max(out.max_context, ctx_len)
                nxt = int(res.logits[0, -1].argmax().item())
    finally:
        model.forward = original
    out.wall_seconds = time.monotonic() - started
    return out
