"""Run the Doom bytecode (or any c4vm32-ABI program prepared by doom_frames) on a 35-byte frame
network: fetch24 + ext_io + tool I/O + signed DIV/MOD + unbounded positions, with sound
speculation (chunked verify), proven-exact eviction, mid-run input rows and checkpoints.
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM.md)

Every emitted token is the network's own argmax (a draft only decides how many tokens one
batched pass yields) and is compared with the reference stream (doom_frames.Ref) as it is
produced; the run stops at the first difference and reports it.  The host:
  * feeds the prompt (program entries, data rows, the seed frame at its reserved position);
  * on TOOL_CALL performs the call with ITS OWN copy of the memory the model's tokens wrote
    (input rows + MST frames; the op is code[PC of the previous frame]) and feeds the result
    bytes as input rows at the next reserved input positions (they must equal the reference's);
  * evicts cache entries by the proven rules (batch_u).

    python -m c4_min.minparam_frames.doom_run --kind fp64 --out ~/c4_runs/frames_doom/fp64
    (re-run the same command to resume from the newest checkpoint)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

from . import codec as C                                  # noqa: E402
from . import doom_frames as D                            # noqa: E402
from .batch_u import EvictBatchRunner                     # noqa: E402

F = C.FRAME
STOPS = (C.L_HALT, C.L_TOOL)


def build_net(kind, moe=False):
    """the Doom variant build; moe=True: its MoE organisation (moe.py, opt-in)."""
    if kind == "fp64":
        from . import fp64 as M
    elif kind in ("mixed", "mixed-plan"):
        from . import mixed as M
    elif kind == "fp32":
        from . import fp32 as M
    else:
        raise KeyError(kind)
    spec = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
    if moe:
        from .moe import moe_spec
        spec = moe_spec(spec)
    if kind == "mixed-plan":            # fp32-designated cells evaluated in float32 (LLMVM_MIXED.md §5.5)
        assert not moe
        return spec, M.compile_plan(spec)
    return spec, spec.compile()


class RefStream:
    """The reference frames, produced lazily (drafts and the comparison stream)."""

    def __init__(self, ref: D.Ref):
        self.ref = ref
        self.buf = []
        self.base = 0
        self.done = False
        self.events = {}            # emitted index of a TOOL_CALL token -> delivered bytes

    def ensure(self, upto):
        while not self.done and self.base + len(self.buf) < upto:
            f, ev = self.ref.step()
            if ev is not None and ev[0] == "req":
                self.events[self.base + len(self.buf) + 34] = ev[1]
            self.buf += f
            if self.ref.halted:
                self.buf.append(C.L_HALT)
                self.done = True

    def tok(self, pos):
        self.ensure(pos + 1)
        k = pos - self.base
        return self.buf[k] if 0 <= k < len(self.buf) else None

    def __call__(self, pos, n):
        self.ensure(pos + n)
        k = pos - self.base
        return self.buf[k:k + n]

    def drop(self, upto):
        k = upto - self.base
        if k > 1 << 16:
            del self.buf[:k]
            self.base = upto
            for p in [p for p in self.events if p < upto - F]:
                del self.events[p]

    def state(self):
        return dict(ref=self.ref.state(), buf=list(self.buf), base=self.base, done=self.done,
                    events=dict(self.events))

    def load(self, st):
        self.ref.load(st["ref"])
        self.buf, self.base, self.done = list(st["buf"]), st["base"], st["done"]
        self.events = dict(st["events"])


class Host:
    """What the host keeps: token memory from the model's tokens, its tool runner, stdout."""

    def __init__(self, prog, tool: D.DoomTool):
        self.code = prog["code"]
        self.mem = D.Mem()
        for i, b in enumerate(prog["data"]):
            if b:
                self.mem.wb(C.IN_BASE + i, b)
        self.n_input = len(prog["data"])
        self.tool = tool
        self.stdout = tool.stdout
        self.frame = []
        self.prev_pc = 0
        self.req_pc = None

    def token(self, t):
        """one emitted token; returns ("req", op, imm, sp) when a request frame completes."""
        self.frame.append(t)
        if len(self.frame) < F:
            if len(self.frame) == 1 and t == C.L_HALT:
                self.frame = []
            return None
        f = self.frame
        self.frame = []
        w = lambda o: f[o] | (f[o + 1] << 8) | (f[o + 2] << 16) | (f[o + 3] << 24)
        op = self.code[self.prev_pc].op
        imm = self.code[self.prev_pc].imm
        if f[25] == C.L_MST:
            a, v = w(26), w(30)
            if op == D.SC:
                self.mem.wb(a, v)
            else:
                self.mem.ww(a, v)
        elif f[25] == C.L_THEND:
            self.stdout.append(f[26])
        out = None
        if f[34] == C.L_TOOL:
            out = ("req", op, imm, w(11))
        self.prev_pc = w(1)
        return out

    def state(self):
        return dict(pages={k: bytes(p) for k, p in self.mem.pages.items()}, n_input=self.n_input,
                    tool=self.tool.state(), frame=list(self.frame), prev_pc=self.prev_pc)

    def load(self, st):
        self.mem.pages = {k: bytearray(p) for k, p in st["pages"].items()}
        self.n_input = st["n_input"]
        self.tool.load(st["tool"])
        self.stdout = self.tool.stdout
        self.frame, self.prev_pc = list(st["frame"]), st["prev_pc"]


def run(kind, out_dir: Path, prog=None, files=None, stdin=b"", chunk=35 * 32, ckpt_every=1800.0,
        max_tokens=None, log_every=60.0, prefill_chunk=4096, gap_rows=D.GAP_ROWS_FP32,
        label="doom-title", verbose=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if prog is None:
        prog = D.load_program()
    if files is None:
        files = {"doom1.wad": D.read_wad()}
    spec, net = build_net(kind)
    fpr = spec.fingerprint()
    lay = D.prompt_layout(prog, gap_rows)
    pin = D.entry_len_rows(prog)                     # position of the last (MIN,8) row
    R = EvictBatchRunner(net)
    ref = D.make_ref(prog, tool=D.DoomTool(files=files, stdin=stdin))
    stream = RefStream(ref)
    host = Host(prog, D.DoomTool(files=files, stdin=stdin))
    emittable = set(int(t) for t in net.out_ids)
    S = dict(n_em=0, last=None, chunk=chunk, bad=None, rounds=0, accepted=0, fed=0, reqs=0,
             gap_rows=0, hchain=hashlib.sha256(b"frames-doom").hexdigest(), wall=0.0,
             prefill_s=None, halted=False, ckpts=0)
    pend = bytearray()
    ck = out_dir / "ckpt.pkl"
    if ck.exists():
        st = pickle.load(open(ck, "rb"))
        assert st["fingerprint"] == fpr and st["translation"] == prog["translation_sha256"]
        R.load(st["runner"])
        stream.load(st["stream"])
        host.load(st["host"])
        S = st["S"]
        log(out_dir, dict(event="resume", n_em=S["n_em"], steps=S["n_em"] // F), verbose)
    else:
        t0 = time.time()
        head = lay["head"]
        for i in range(0, len(head), prefill_chunk):
            R.feed_many(head[i:i + prefill_chunk])
            R.commit()
            if verbose and (i // prefill_chunk) % 200 == 0:
                log(out_dir, dict(event="prefill", rows=i, of=len(head),
                                  s=round(time.time() - t0, 1), cache=R.cache_rows()), verbose)
        R.next_pos = lay["seed_pos"]
        R.feed_many(lay["seed"][:-1])
        R.commit()
        S["last"] = lay["seed"][-1]
        S["prefill_s"] = round(time.time() - t0, 1)
        log(out_dir, dict(event="prefill_done", s=S["prefill_s"], rows=R.n, cache=R.cache_rows(),
                          by_role=R.cache_by_role()), verbose)
        save(ck, R, stream, host, S, fpr, prog)
    t_seg = time.time()
    wall0 = S["wall"]
    n_seg0 = S["n_em"]
    last_ck = last_log = time.time()
    cur = S["chunk"]
    while True:
        if S["halted"] or S["bad"] is not None:
            break
        if max_tokens is not None and S["n_em"] >= max_tokens:
            break
        base = R.n
        d = stream(S["n_em"], cur - 1)
        for i, t in enumerate(d):
            if t in STOPS or t not in emittable:
                d = d[:i]
                break
        preds = R.feed_many([S["last"]] + d).tolist()
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        R.truncate(base + j + 1)
        R.commit()
        S["rounds"] += 1
        S["accepted"] += j
        S["fed"] += 1 + len(d)
        cur = min(2 * cur, chunk) if j == len(d) else max(2, min(cur, 2 * j + 2) // 2)
        req = None
        for t in new:
            exp = stream.tok(S["n_em"])
            if t != exp:
                S["bad"] = dict(index=S["n_em"], step=S["n_em"] // F, offset=S["n_em"] % F,
                                got=t, expected=exp)
                break
            pend += t.to_bytes(2, "little")
            S["n_em"] += 1
            r = host.token(t)
            if t == C.L_HALT:
                S["halted"] = True
                break
            if r is not None:
                req = r
        if len(pend) >= 1 << 21:
            S["hchain"] = hashlib.sha256(bytes.fromhex(S["hchain"]) + bytes(pend)).hexdigest()
            pend = bytearray()
        S["last"] = new[-1]
        if S["bad"] is None and req is not None:
            _, op, imm, sp = req
            add = host.tool.handle(op, imm, sp, host.mem)
            want = stream.events.get(S["n_em"] - 1)
            if want is None or bytes(want) != bytes(add):
                S["bad"] = dict(index=S["n_em"] - 1, kind="tool_result", op=op,
                                got=add.hex()[:64], expected=None if want is None else bytes(want).hex()[:64])
                break
            i0 = host.n_input
            assert i0 + len(add) <= len(prog["data"]) + lay["gap_len"], "input reservation exhausted"
            for j0 in range(0, len(add), prefill_chunk):
                seg = add[j0:j0 + prefill_chunk]
                R.feed_gap([C.L_IS0 + b for b in seg],
                           [pin + 1 + i0 + j0 + k for k in range(len(seg))])
            for k, b in enumerate(add):
                host.mem.wb(C.STDIN_BASE + i0 + k, b)
            host.n_input += len(add)
            S["reqs"] += 1
            S["gap_rows"] += len(add)
        stream.drop(S["n_em"])
        now = time.time()
        if now - last_log >= log_every:
            last_log = now
            el = S["wall"] = wall0 + (now - t_seg)
            log(out_dir, progress(S, R, host, now - t_seg, S["n_em"] - n_seg0), verbose)
        if now - last_ck >= ckpt_every:
            S["chunk"] = cur
            S["wall"] = wall0 + (now - t_seg)
            S["hchain"] = hashlib.sha256(bytes.fromhex(S["hchain"]) + bytes(pend)).hexdigest()
            pend = bytearray()
            save(ck, R, stream, host, S, fpr, prog)
            last_ck = time.time()
    S["wall"] = wall0 + (time.time() - t_seg)
    S["hchain"] = hashlib.sha256(bytes.fromhex(S["hchain"]) + bytes(pend)).hexdigest()
    so = bytes(host.stdout)
    res = progress(S, R, host, time.time() - t_seg, S["n_em"] - n_seg0)
    res.update(event="end", label=label, kind=kind, fingerprint=fpr[:16],
               translation_sha256=prog["translation_sha256"], exact_so_far=S["bad"] is None,
               first_bad=S["bad"], halted=S["halted"],
               stdout_bytes=len(so), stdout_sha256=hashlib.sha256(so).hexdigest(),
               stdout_equals_reference=so == bytes(ref.stdout[:len(so)]) if not S["halted"] else
               so == bytes(ref.stdout),
               title_line_sha256=D.title_line_sha(so), prefill_s=S["prefill_s"])
    save(ck, R, stream, host, S, fpr, prog)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1))
    log(out_dir, res, verbose)
    return res


def progress(S, R, host, seg_s, seg_tokens):
    return dict(event="progress", tokens=S["n_em"], steps=S["n_em"] // F, wall_s=round(S["wall"], 1),
                seg_tok_per_s=round(seg_tokens / max(seg_s, 1e-9), 1), rounds=S["rounds"],
                accepted=S["accepted"], fed=S["fed"], requests=S["reqs"], input_rows=S["gap_rows"],
                cache_rows=R.cache_rows(), cache_by_role=R.cache_by_role(), dominated=R.n_dom,
                stdout_bytes=len(host.stdout), bad=S["bad"], hchain=S["hchain"][:16],
                t=time.strftime("%Y-%m-%d %H:%M:%S"))


def save(ck: Path, R, stream, host, S, fpr, prog):
    tmp = ck.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(runner=R.state(), stream=stream.state(), host=host.state(), S=dict(S),
                         fingerprint=fpr, translation=prog["translation_sha256"]), f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    if ck.exists():
        os.replace(ck, ck.with_suffix(".prev.pkl"))
    os.replace(tmp, ck)
    S["ckpts"] = S.get("ckpts", 0) + 1


def log(out_dir, msg, verbose):
    line = json.dumps(msg)
    with open(Path(out_dir) / "log.jsonl", "a") as f:
        f.write(line + "\n")
    if verbose:
        print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32", "mixed", "mixed-plan"), default="fp64")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=35 * 32)
    ap.add_argument("--ckpt-every", type=float, default=1800.0)
    ap.add_argument("--max-tokens", type=int, default=None)
    a = ap.parse_args()
    run(a.kind, a.out, chunk=a.chunk, ckpt_every=a.ckpt_every, max_tokens=a.max_tokens)


if __name__ == "__main__":
    main()
