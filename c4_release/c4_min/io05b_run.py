"""Host loop for the 0.5B I/O build (docs/IO_05B.md).

The host only (a) routes tokens: it puts the input section (data rows, stdin blocks, tool
results) between the program and the seed frame and re-prefills the model's own emitted
frames verbatim after it, and (b) in tool mode performs the system call named by a TOOL_CALL
frame.  Every frame token is the model's argmax.  Visible stdout = the token after each
``</think>``.

Engines: ``LeanEngine`` (c4_min/fast_qwen05b.LeanVM on a sparse export of the I/O build) and
``HFEngine`` (the stock HF forward on the dense model, plain greedy loop).
After every re-prefill the engine's argmax at each re-prefilled frame position is compared with
the frame's next token (self-consistency: the replayed frames are what the model emits with the
longer input section in place).
"""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

import torch

from . import isa
from . import autonomous_qwen05b_io as IO
from . import io05b_oracle as O

EP = IO.EP
M32 = 0xFFFFFFFF
STOP = (EP.T_HALT, IO.T_TOOL_CALL)


# ------------------------------------------------------------------ memory from tokens
def token_memory(code, input_tokens, frames) -> Dict[int, int]:
    """Byte memory as written by the input section and the emitted MST frames.  A frame's op is
    code[PC of the previous frame] (the seed frame's PC is 0); SC writes 1 byte, others 4."""
    mem: Dict[int, int] = {}
    O.apply_input(mem, input_tokens, 0)
    prev_pc = 0
    F = EP.FRAME
    for k in range(len(frames) // F):
        f = frames[k * F:(k + 1) * F]
        b = lambda o: sum((f[o + j] - EP.VBASE) << (8 * j) for j in range(4))
        if f[EP.O_MEMM] == EP.T_MST:
            op = code[prev_pc].op
            addr, val = b(EP.O_A0), b(EP.O_V0)
            for j in range(1 if op == isa.SC else 4):
                mem[(addr + j) & M32] = (val >> (8 * j)) & 255
        prev_pc = b(1)
    return mem


def cstring(mem, p, limit=1 << 16):
    out = bytearray()
    while len(out) < limit:
        c = mem.get((p + len(out)) & M32, 0)
        if c == 0:
            break
        out.append(c)
    return bytes(out)


def c_format(fmt: bytes, args: List[int], mem) -> bytes:
    """C printf over the integer conversions the c4 ABI can pass (d i u x X c s %, flags - 0,
    width, precision, l/h ignored)."""
    out = bytearray()
    ai = 0
    for m in re.finditer(rb"%([-0]*)(\d*)(?:\.(\d*))?[lh]*([diuxXcs%])|%|[^%]+", fmt):
        s = m.group(0)
        if not s.startswith(b"%") or m.group(4) is None:
            out += s
            continue
        flags, width, prec, conv = m.group(1), m.group(2), m.group(3), m.group(4)
        if conv == b"%":
            out += b"%"
            continue
        a = args[ai] & M32 if ai < len(args) else 0
        ai += 1
        spec = "%" + flags.decode() + width.decode() + ("." + (prec or b"0").decode() if prec is not None else "")
        if conv in (b"d", b"i"):
            out += (spec + "d").encode() % (a - (1 << 32) if a & 0x80000000 else a)
        elif conv == b"u":
            out += (spec + "d").encode() % a
        elif conv in (b"x", b"X"):
            out += (spec + conv.decode()).encode() % a
        elif conv == b"c":
            out += (("%" + flags.decode() + width.decode() + "c").encode()) % bytes([a & 255])
        else:
            out += (spec + "s").encode() % cstring(mem, a)
    return bytes(out)


class ToolRunner:
    """The external runner of tool-call mode: stub filesystem, stdin, stdout capture."""

    def __init__(self, files: Optional[Dict[str, bytes]] = None, stdin: bytes = b""):
        self.files = dict(files or {})
        self.stdin, self.stdin_pos = bytes(stdin), 0
        self.fds: Dict[int, list] = {}
        self.next_fd = 3
        self.stdout = bytearray()
        self.log: List[dict] = []

    def handle(self, op, argc, sp, mem) -> List[int]:
        arg = lambda i: sum(mem.get((sp + 8 + 4 * (argc - 1 - i) + j) & M32, 0) << (8 * j) for j in range(4))
        data = b""
        if op == isa.OPEN:
            path = cstring(mem, arg(0)).decode("latin-1")
            if path in self.files:
                r = self.next_fd
                self.fds[r] = [self.files[path], 0]
                self.next_fd += 1
            else:
                r = -1
            call = dict(call="open", path=path)
        elif op == isa.READ:
            fd, n = arg(0), arg(2)
            if fd == 0:
                data = self.stdin[self.stdin_pos:self.stdin_pos + n]
                self.stdin_pos += len(data)
                r = len(data)
            elif fd in self.fds:
                buf, pos = self.fds[fd]
                data = buf[pos:pos + n]
                self.fds[fd][1] += len(data)
                r = len(data)
            else:
                r = -1
            call = dict(call="read", fd=fd, n=n)
        elif op == isa.CLOS:
            fd = arg(0)
            r = 0 if self.fds.pop(fd, None) is not None else -1
            call = dict(call="close", fd=fd)
        elif op == isa.PRTF:
            text = c_format(cstring(mem, arg(0)), [arg(i) for i in range(1, argc)], mem)
            self.stdout += text
            r = len(text)
            call = dict(call="printf", text=text.decode("latin-1"))
        else:
            raise ValueError(op)
        call["result"] = r
        self.log.append(call)
        r &= M32
        return [IO.T_IS((r >> (8 * j)) & 255) for j in range(4)] + [IO.T_IS(b) for b in data]


# ------------------------------------------------------------------ engines
class LeanEngine:
    def __init__(self, npz, device="cpu", linear="csr", chunk=512):
        from . import fast_qwen05b as FQ
        self.vm = FQ.LeanVM(npz=npz, device=device, linear=linear, head="dedup", attn="compact")
        self.chunk = chunk

    def generate(self, ctx, n_check, limit):
        """prefill ctx; returns (generated tokens, first inconsistent replay position or None)."""
        vm = self.vm
        vm.reset(1, cap=len(ctx) + limit + 64)
        bad = None
        nxt = None
        start = len(ctx) - n_check          # positions whose argmax must equal ctx[pos+1]
        for i in range(0, len(ctx), self.chunk):
            seg = ctx[i:i + self.chunk]
            am = vm.forward([seg], all_positions=True)[0]
            for j, a in enumerate(am):
                p = i + j
                if start - 1 <= p < len(ctx) - 1 and bad is None and a != ctx[p + 1]:
                    bad = p + 1
            nxt = am[-1]
        out = [nxt]
        while len(out) < limit and nxt not in STOP:
            nxt = vm.forward([[nxt]])[0]
            out.append(nxt)
        return out, bad


class SpecLeanEngine(LeanEngine):
    """LeanEngine with sound greedy speculation (the c4_min/spec_qwen05b.py SpecDecoder rule).

    The prefill and its replay-consistency check are LeanEngine's, unchanged.  Generation then
    runs speculative rounds: one causal forward over [last emitted token, draft ...]; the emitted
    tokens are the model's argmaxes up to and including the first one that differs from the
    draft, cut after the first STOP token (HALT / TOOL_CALL) and at ``limit``.  ``draft`` is any
    token list position-aligned with the run's emitted stream (normally the I/O reference VM's
    tokens, I/O tokens included); it decides only how many tokens a forward yields, never which.
    ``run_io`` passes the run's emitted-token count as ``offset``."""

    wants_offset = True

    def __init__(self, npz, draft, device="cpu", linear="csr", chunk=512, S=140):
        super().__init__(npz, device=device, linear=linear, chunk=chunk)
        self.draft = list(draft)
        self.S = S
        self.rounds = self.accepted = self.fed = 0

    @classmethod
    def on(cls, engine, draft, S=140):
        """a speculative engine sharing ``engine``'s loaded weights"""
        self = cls.__new__(cls)
        self.vm, self.chunk, self.draft, self.S = engine.vm, engine.chunk, list(draft), S
        self.rounds = self.accepted = self.fed = 0
        return self

    def generate(self, ctx, n_check, limit, offset=0):
        vm = self.vm
        vm.reset(1, cap=len(ctx) + limit + self.S + 64)
        bad = None
        nxt = None
        start = len(ctx) - n_check
        for i in range(0, len(ctx), self.chunk):
            seg = ctx[i:i + self.chunk]
            am = vm.forward([seg], all_positions=True)[0]
            for j, a in enumerate(am):
                p = i + j
                if start - 1 <= p < len(ctx) - 1 and bad is None and a != ctx[p + 1]:
                    bad = p + 1
            nxt = am[-1]
        out = [nxt]
        while len(out) < limit and out[-1] not in STOP:
            n = offset + len(out)                    # global index of the next emitted token
            d = self.draft[n:n + min(self.S - 1, limit - len(out) - 1)]
            T0 = vm.T
            preds = vm.forward([[out[-1]] + d], all_positions=True)[0]
            j = 0
            while j < len(d) and preds[j] == d[j]:
                j += 1
            new = list(preds[:j + 1])
            for k, t in enumerate(new):              # cut after the first STOP token
                if t in STOP:
                    new = new[:k + 1]
                    break
            new = new[:limit - len(out)]
            vm.T = T0 + len(new)                     # keep the KV rows of the fed tokens used
            out += new
            self.rounds += 1
            self.accepted += min(j, len(new))
            self.fed += 1 + len(d)
        return out, bad


class HFEngine:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def generate(self, ctx, n_check, limit):
        from transformers import DynamicCache
        cache = DynamicCache()
        dev = next(self.model.parameters()).device
        bad = None
        out = self.model(input_ids=torch.tensor([ctx], device=dev), past_key_values=cache, use_cache=True,
                         logits_to_keep=n_check + 1)
        am = out.logits[0].argmax(-1).tolist()
        for j, a in enumerate(am[:-1]):
            p = len(ctx) - n_check - 1 + j
            if bad is None and a != ctx[p + 1]:
                bad = p + 1
        nxt = am[-1]
        res = [nxt]
        while len(res) < limit and nxt not in STOP:
            out = self.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
            res.append(nxt)
        return res, bad


# ------------------------------------------------------------------ the loop
def run_io(engine, code, mode, input_tokens, stdin_blocks=None, tool_runner=None, max_tokens=400000,
           compact_tokens=None, compact_every=None, window=32768):
    """Run one program.  Neural mode: each TOOL_CALL (READ request) appends the next of
    ``stdin_blocks`` (token lists from io05b_link.stdin_tokens) or, when none remain, [T_IEOF].
    Tool mode: ``tool_runner.handle`` answers.  Context compaction (frame selection rules R1-R4 of
    c4_min/autonomous_longrun, unchanged) keeps prompt + kept frames under ``compact_tokens``
    (default: prompt + 9,000); the input section is part of the prompt and always kept.
    Returns a report dict incl. the full emitted stream."""
    from . import autonomous_longrun as LR
    F = EP.FRAME
    inp = list(input_tokens)
    blocks = list(stdin_blocks or [])
    emitted: List[int] = []
    metas: List = []                  # frames in context (LR.FrameMeta), ascending
    writer: Dict[int, int] = {}
    nframes, prev_pc = 0, 0
    events, inconsistent = [], []
    t0 = time.perf_counter()
    prefills = compactions = max_ctx = 0
    contiguous = True
    termination = None
    while True:
        prompt = IO.build_prompt_io(code, inp)
        budget = compact_tokens or (len(prompt) + 9000)
        if len(prompt) + 4 * F > min(budget, window):
            termination = "prompt_too_long"
            break
        ctx_frames = [t for m in metas for t in m.ids]
        ctx = prompt + ctx_frames
        room = min(budget, window) - len(ctx)
        limit = max(F, (room // F) * F)
        if compact_every:
            limit = min(limit, compact_every * F)
        limit = min(limit, max_tokens - len(emitted) + 1)
        if getattr(engine, "wants_offset", False):
            gen, bad = engine.generate(ctx, len(ctx_frames) if contiguous else 0, limit, offset=len(emitted))
        else:
            gen, bad = engine.generate(ctx, len(ctx_frames) if contiguous else 0, limit)
        prefills += 1
        max_ctx = max(max_ctx, len(ctx) + len(gen))
        if bad is not None:
            inconsistent.append(bad - len(prompt))
        emitted += gen
        full = len(gen) - (len(gen) % F)
        for k in range(0, full, F):
            fr = gen[k:k + F]
            nframes += 1
            meta = LR.FrameMeta(nframes, fr, fr[EP.O_MEMM] == EP.T_MST)
            if meta.is_store:
                meta.addr = sum((fr[EP.O_A0 + j] - EP.VBASE) << (8 * j) for j in range(4))
                meta.width = 1 if code[prev_pc].op == isa.SC else 4
                for j in range(meta.width):
                    writer[(meta.addr + j) & M32] = nframes
            metas.append(meta)
            prev_pc = sum((fr[1 + j] - EP.VBASE) << (8 * j) for j in range(4))
        last = emitted[-1]
        if last == EP.T_HALT:
            termination = "halt"
            break
        if len(emitted) >= max_tokens:
            termination = "token_budget"
            break
        if len(gen) % F:
            termination = "off_grid"                # HALT/TOOL_CALL never land off the frame grid
            break
        if last == IO.T_TOOL_CALL:
            if mode == "neural":
                add = blocks.pop(0) if blocks else [IO.T_IEOF]
            else:
                pc_prev = sum((emitted[-2 * F + 1 + j] - EP.VBASE) << (8 * j) for j in range(4)) \
                    if len(emitted) >= 2 * F else 0
                ins = code[pc_prev]
                sp = sum((emitted[-F + 11 + j] - EP.VBASE) << (8 * j) for j in range(4))
                mem = token_memory(code, inp, emitted)
                add = tool_runner.handle(ins.op, ins.imm, sp, mem)
            events.append(dict(frame=nframes, appended=len(add)))
            inp += add
            continue
        # context full: compact (frame selection)
        keep = LR.select_frames(metas, set(writer.values()))
        if len(keep) == len(metas):
            termination = "live_set_too_large"
            break
        ks = set(keep)
        metas = [m for m in metas if m.index in ks]
        compactions += 1
        contiguous = False
    stdout = bytes(emitted[i + 1] - EP.VBASE for i in range(len(emitted) - 1) if emitted[i] == IO.T_THINK_END)
    return dict(emitted=emitted, input_tokens=inp, stdout=stdout, events=events, prefills=prefills,
                compactions=compactions, max_context=max_ctx, termination=termination,
                replay_inconsistent=inconsistent, seconds=time.perf_counter() - t0)


def reference(code, mode, input_tokens, stdin_blocks=None, tool_runner=None, max_steps=200000):
    blocks = list(stdin_blocks or [])

    def on_request(m, st):
        if mode == "neural":
            return blocks.pop(0) if blocks else [IO.T_IEOF]
        ins = code[st["at"]]
        return tool_runner.handle(ins.op, ins.imm, m.sp, m.mem)
    return O.run(code, mode, input_tokens, on_request, max_steps=max_steps)


def render(tokens) -> str:
    """the visible text of a token stream: everything outside think (generation starts inside)."""
    out, inside = [], True
    for t in tokens:
        if t == IO.T_THINK_END:
            inside = False
        elif t == IO.T_THINK_START:
            inside = True
        elif not inside and EP.VBASE <= t < EP.VBASE + 256:
            out.append(chr(t - EP.VBASE))
    return "".join(out)
