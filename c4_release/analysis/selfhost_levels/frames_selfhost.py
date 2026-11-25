#!/usr/bin/env python3
"""Self-host levels on the 35-byte FRAME networks (fp64 / fp32 I/O builds, neural mode),
streamed: sound chunked-verify speculation (perf/spec-frames ``batch.speculate``: every
emitted token is the network's own argmax given the emitted prefix), every emitted token
compared ON THE FLY with the reference stream (io05b_oracle.Machine stepped lazily), only
counters / a hash / stdout kept -- so runs of hundreds of millions of tokens fit in memory.

Prompt = the selfhost_io layout: the compiler (system_prompt.c linked by
io05b_link.compile_io, neural mode, the original READ/PRTF compiler) as 8-token instruction
entries, its data rows, the C source as stdin rows + EOF, SEED, seed frame.  Pass = the
stream is exact to HALT, the listing parsed from the NETWORK's stdout equals the host
compiler32's code and data for the source.

    l1:   --src oneliner|ifelse|loop      (compiled program then run on the frames, exact)
    l2:   --src self                       (the compiler's own source)
    --compiler <json>: run a machine-made compiler instead of the host-linked C0 (L3)

Requires the perf/spec-frames code (batch.py, spec_run.py) on sys.path: --spec-root.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--src", default="oneliner")
    ap.add_argument("--spec-root", required=True,
                    help="c4_release dir of a perf/spec-frames checkout (batch.py, spec_run.py)")
    ap.add_argument("--nul", action="store_true", help="append NUL to stdin (as selfhost_io)")
    ap.add_argument("--chunk", type=int, default=35 * 32)
    ap.add_argument("--progress", type=int, default=2_000_000)
    ap.add_argument("--max-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    root = Path(a.spec_root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root.parent / "hf_release/c4-vm-minflop"))
    pkg64 = "/home/alexlitz/Documents/misc/c4_release/hf_release/c4-vm-minflop"
    sys.path.insert(1, pkg64)
    from c4_min import io05b_link as LK, io05b_oracle as O
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.batch import BatchRunner, speculate
    from c4_min.minparam_frames.io_gate import get_io_net, STOP
    from c4_min.minparam_frames.selfhost_io import build_prompt_any, SRCS, COMPILER
    from c4vm_minflop import compiler32 as C32, api as PKG
    VB = C.VBASE

    if a.src == "self":
        src, want_exit = PKG.link_stdlib(Path(COMPILER).read_text()), None
        host_src = src
    else:
        src, want_exit = SRCS[a.src]
        host_src = PKG.link_stdlib(src)
    lk = LK.compile_io(Path(COMPILER).read_text(), "neural")
    stdin = PKG.link_stdlib(src).encode() if a.src != "self" else src.encode()
    if a.nul:
        stdin += b"\0"
    inp = lk["input_tokens"] + LK.stdin_tokens(stdin, eof=True)
    spec, net = get_io_net(a.kind, "neural")
    prompt = build_prompt_any(lk["code"], inp)

    # ---- the lazily stepped reference stream (also the draft)
    class Ref:
        def __init__(self):
            self.m = O.Machine(lk["code"], "neural", inp)
            self.buf, self.base, self.done, self.steps = [], 0, False, 0
            self.event = None

        def ensure(self, upto):
            while not self.done and self.base + len(self.buf) < upto:
                st = self.m.step()
                self.steps += 1
                self.buf.extend(O.frame_tokens(st))
                if st["halt"]:
                    self.buf.append(IO.EP.T_HALT)
                    self.done = True
                elif st["event"] and st["event"][0] == "request":
                    self.event = "request"          # neural stdin is fully in the prompt:
                    self.done = True               # a request is not expected; stop there

        def tok(self, p):
            self.ensure(p + 1)
            i = p - self.base
            return self.buf[i] if 0 <= i < len(self.buf) else None

        def drop_before(self, p):
            k = p - self.base
            if k > 1 << 16:
                del self.buf[:k]
                self.base = p

        def __call__(self, pos, n):
            self.ensure(pos + n)
            i = pos - self.base
            return [t - VB for t in self.buf[max(0, i):max(0, i) + n]]

    ref = Ref()
    state = dict(n=0, bad=None, h=hashlib.sha256(), next=a.progress, out=bytearray(),
                 prev_think=False)
    br = BatchRunner(net)
    t0 = time.perf_counter()
    log = open(RESULTS / f"frames_{a.kind}_{a.src}_{a.tag}.log", "a", buffering=1) \
        if RESULTS.exists() else None

    def on_tokens(ts):
        for t in ts:
            g = VB + t
            r = ref.tok(state["n"])
            if state["bad"] is None and g != r:
                state["bad"] = state["n"]
            if state["prev_think"]:
                state["out"].append((g - VB) & 0xFF)
            state["prev_think"] = g == IO.T_THINK_END
            state["h"].update(g.to_bytes(4, "little"))
            state["n"] += 1
        ref.drop_before(state["n"])
        if state["n"] >= state["next"]:
            state["next"] += a.progress
            el = time.perf_counter() - t0
            msg = dict(tokens=state["n"], steps=state["n"] // C.FRAME, s=round(el, 1),
                       tok_per_s=round(state["n"] / el), bad=state["bad"],
                       cache_rows=br.cache_rows(), pruned=br.pruned)
            print(json.dumps(msg), flush=True)
            if log:
                log.write(json.dumps(msg) + "\n")
        if state["bad"] is not None:
            raise StopIteration
    st = {}
    try:
        speculate(br, [t - VB for t in prompt], ref, stop_local=tuple(t - VB for t in STOP),
                  max_tokens=a.max_tokens, chunk=a.chunk, stats=st, on_tokens=on_tokens)
    except StopIteration:
        pass
    t1 = time.perf_counter()
    ref.ensure(state["n"] + 1)
    exact = state["bad"] is None and ref.done and state["n"] == ref.base + len(ref.buf)
    nums = [int(x) for x in bytes(state["out"]).split()]
    words, data = [], []
    if nums:
        nc = nums[0]
        words = nums[1:1 + nc]
        if len(nums) > 1 + nc:
            data = nums[2 + nc:2 + nc + nums[1 + nc]]
    hw, hd = C32.compile_c(host_src, link_stdlib=False)
    code_eq = [w & 0xFFFFFFFF for w in words] == [int(w) & 0xFFFFFFFF for w in hw]
    data_eq = [b & 0xFF for b in data] == [int(b) & 0xFF for b in (hd or [])]
    strip = lambda d: list(d)[:max([i + 1 for i, b in enumerate(d) if b] or [0])]  # noqa: E731
    data_eq_strip = strip(data) == strip([int(b) for b in (hd or [])])
    rep = dict(kind=a.kind, src=a.src, nul=a.nul, fingerprint=spec.fingerprint(),
               compiler_instructions=len(lk["code"]), prompt_tokens=len(prompt),
               input_rows=len(inp), emitted=state["n"], reference_steps=ref.steps,
               ref_event=ref.event, exact=exact, first_bad=state["bad"],
               stream_sha256_u32le=state["h"].hexdigest(), words=len(words), data=len(data),
               code_equal_host=code_eq, data_equal_host=data_eq,
               data_equal_host_mod_trailing_zeros=data_eq_strip,
               listing_sha=hashlib.sha256(json.dumps([words, data]).encode()).hexdigest(),
               seconds=round(t1 - t0, 1), tok_per_s=round(state["n"] / max(1e-9, t1 - t0)),
               spec_stats=st, cache_rows=br.cache_rows(), pruned=br.pruned)
    phase2_ok = True
    if want_exit is not None and code_eq:
        from c4vm_minflop import abi as ABI
        from c4_min.minparam_frames.selfhost_io import run_frames
        from c4_min.minparam_frames.io_gate import FrameEngine
        code2 = ABI.tag_syscalls([w & 255 for w in words], [w >> 8 for w in words], len(words))
        ref2 = O.run(code2, "neural", [IO.T_IB(b) for b in data], None, max_steps=1_000_000)
        run2 = run_frames(FrameEngine(a.kind, "neural"), code2, "neural",
                          [IO.T_IB(b) for b in data], len(ref2["tokens"]) + 70)
        ex2 = run2["emitted"] == ref2["tokens"]
        rep["phase2"] = dict(tokens=len(ref2["tokens"]), exact=ex2, exit=ref2["exit"],
                             expected_exit=want_exit)
        phase2_ok = ex2 and ref2["exit"] == want_exit
    if a.src == "self":
        rep["listing"] = dict(code=words, data=data)
    ok = exact and code_eq and (data_eq or (a.nul and data_eq_strip)) and phase2_ok
    rep["pass"] = ok
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"frames_{a.kind}_{a.src}_{a.tag}.json").write_text(json.dumps(rep, indent=1))
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"frames {a.kind} self-host {a.src}: {state['n']:,} tokens == reference "
          f"({ref.steps:,} steps) exact {exact}; listing from the network's stdout == host "
          f"compiler32 (code {code_eq}, data {data_eq}, {len(words)} words); "
          f"phase2 {rep.get('phase2')}; {rep['seconds']} s, {rep['tok_per_s']} tok/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
