#!/usr/bin/env python3
"""The blog's example programs (Mandelbrot, Eliza) through a 35-token frame network on the GPU.
*[draft — AI-written, pending review]*  docs/BLOG_EVIDENCE_2026_12_23.md item 1.

The C source (old/mandelbrot_c4.c, old/eliza_simple.c) is compiled and linked with the neural-mode
libc by io05b_link.compile_io (compiler32).  Prompt = program + input section (data rows, stdin
rows) + seed frame.  The reference stream (io05b_oracle.Machine, stepped lazily) is the draft;
gpu_frames2.GpuFrameRunner2 evaluates it in causal teacher-forced chunks (the driver of
analysis/selfhost_levels/frames_selfhost_gpu.py), so every emitted token is the network's own
argmax given the emitted prefix and is compared with the reference.  A mismatch is a FAIL.
stdout is read from the NETWORK's `</think> BYTE <think>` tokens and compared with the reference
VM's stdout and with gcc.

--interactive (Eliza): stdin is delivered one line per input request.  Each TOOL_CALL the network
emits appends the next line's rows to the input section; the context is then re-prefilled from
position 0 (prompt with the longer input section + every token emitted so far) and every
re-prefilled emitted position must reproduce its token (replay consistency, as io05b_run.run_io).

DIV/MOD semantics come from LLMVM_SIGNED_DIVMOD (set by --signed before any import): the
Mandelbrot source divides negative fixed-point values, so it needs the signed build to equal gcc.

    python examples/blog_examples_frames.py --prog mandel --argv 60 30 --signed --kind fp64 --out x.json
    python examples/blog_examples_frames.py --prog eliza --interactive --kind fp32 --out y.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if "--signed" in sys.argv:
    os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(2, str(ROOT / "analysis/selfhost_levels"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

OLD = ROOT.parent / "old"
PROGS = {"mandel": OLD / "mandelbrot_c4.c", "eliza": OLD / "eliza_simple.c"}
ELIZA_STDIN = b"hello\ni feel sad today\nmy mother never listens\nno\ni had a dream about a computer\nbye\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prog", required=True, choices=list(PROGS))
    ap.add_argument("--argv", nargs="*", default=None)
    ap.add_argument("--stdin", default=None, help="stdin text (default: the Eliza conversation)")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--signed", action="store_true")
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed-plan"])
    ap.add_argument("--bounded", action="store_true", help="bounded-position build (default unbounded + eviction)")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=350_000)
    ap.add_argument("--need-gib", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--progress", type=int, default=20_000_000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    unbounded = not a.bounded

    from c4_min import io05b_link as LK, io05b_oracle as O, io05b_gate as GATE
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import byte_memory_oracle_divmod as BMO
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.io_gate import get_io_net, STOP
    from c4_min.minparam_frames.selfhost_io import build_prompt_any
    import frames_selfhost_gpu as SG
    assert BMO.SIGNED_DIVMOD == a.signed
    VB = C.VBASE
    F = C.FRAME

    src = PROGS[a.prog].read_text()
    argv = [a.prog.encode()] + [x.encode() for x in a.argv] if a.argv is not None else None
    stdin = (a.stdin.encode().decode("unicode_escape").encode() if a.stdin is not None
             else (ELIZA_STDIN if a.prog == "eliza" else b""))
    lk = LK.compile_io(src, "neural", argv=argv)
    if a.interactive:
        lines = stdin.splitlines(keepends=True)
        blocks = [LK.stdin_tokens(l, eof=False) for l in lines] + [[IO.T_IEOF]]
        inp = list(lk["input_tokens"]) + [IO.T_IE]          # nothing delivered yet: "more may follow"
    else:
        blocks = []
        inp = list(lk["input_tokens"]) + LK.stdin_tokens(stdin, eof=True)
    n_input0 = len(inp)

    spec, net = get_io_net(a.kind, "neural", unbounded)
    fp = spec.fingerprint()
    m = O.Machine(lk["code"], "neural", inp)
    SG.wait_gpu(a.dev, a.need_gib)
    G = SG.make_runner(net, a.dev, unbounded, True)
    stop_local = set(t - VB for t in STOP)
    print(json.dumps(dict(prog=a.prog, kind=a.kind, fingerprint=fp[:8], signed_divmod=a.signed,
                          unbounded=unbounded, instructions=len(lk["code"]), input_rows=len(inp),
                          interactive=a.interactive)), flush=True)

    ref_buf = []           # reference tokens (local ids) not yet consumed
    ref_done = [False]
    ref_steps = [0]
    ref_requests = []

    def ref_fill(n):
        """extend the reference until n tokens are buffered or it stops at a HALT / request"""
        while len(ref_buf) < n and not ref_done[0]:
            st = m.step()
            ref_steps[0] += 1
            ft = O.frame_tokens(st)
            ref_buf.extend(t - VB for t in ft)
            if st["halt"]:
                ref_buf.append(IO.EP.T_HALT - VB)
                ref_done[0] = True
            elif st["event"] and st["event"][0] == "request":
                ref_done[0] = "request"

    chunks = []            # the network's output (local ids), one array per accepted chunk
    n_emitted = 0
    next_prog = a.progress
    h = hashlib.sha256()
    bad = None
    events, replay_bad = [], []
    prefills = 0
    prefill_s = decode_s = ref_s = 0.0
    termination = None
    t_all = time.perf_counter()
    while bad is None and termination is None:
        # ---- (re-)prefill: prompt with the current input section + every emitted token
        tp = time.perf_counter()
        G.reset()
        prompt = build_prompt_any(lk["code"], inp)
        P = np.asarray([t - VB for t in prompt], np.int64)
        ctx = np.concatenate([P] + chunks)
        for i in range(0, len(ctx) - 1, a.chunk):
            j = min(i + a.chunk, len(ctx) - 1)
            preds = G.feed_chunk(ctx[i:j]).cpu().numpy()
            # rows i..j-1 predict tokens i+1..j; replayed emitted positions must reproduce
            lo = max(i, len(P) - 1)
            if j > lo:
                mm = np.nonzero(preds[lo - i:] != ctx[lo + 1:j + 1])[0]
                if len(mm):
                    replay_bad.append(int(lo + mm[0] + 1 - len(P)))
        last = int(ctx[-1])
        torch.cuda.synchronize(G.dev)
        prefills += 1
        prefill_s += time.perf_counter() - tp
        if replay_bad:
            bad = dict(replay_inconsistent=replay_bad[:5])
            break
        # ---- decode until HALT or TOOL_CALL
        while True:
            tr = time.perf_counter()
            ref_fill(a.chunk - 1)
            d = np.asarray(ref_buf[:a.chunk - 1], np.int64)
            ref_s += time.perf_counter() - tr
            tg = time.perf_counter()
            preds = G.feed_chunk(np.concatenate([[last], d]), commit=False).cpu().numpy()
            mm = np.nonzero(preds[:len(d)] != d)[0]
            if len(mm):
                j = int(mm[0])
                n0 = n_emitted
                bad = dict(index=n0 + j, step=(n0 + j) // F, offset=(n0 + j) % F,
                           got=int(preds[j]) + VB, expected=int(d[j]) + VB)
                break
            ends = len(d) > 0 and int(d[-1]) in stop_local
            if ends:
                new = d                                  # the last row's prediction is not consumed
            else:
                new = np.concatenate([d, preds[len(d):len(d) + 1]])
                ref_fill(len(d) + 1)
                if len(ref_buf) <= len(d) or ref_buf[len(d)] != int(new[-1]):
                    bad = dict(index=n_emitted + len(d), got=int(new[-1]) + VB,
                               expected=(ref_buf[len(d)] + VB) if len(ref_buf) > len(d) else None)
                    break
            G.commit_pending()
            torch.cuda.synchronize(G.dev)
            decode_s += time.perf_counter() - tg
            del ref_buf[:len(new)]
            chunks.append(new)
            n_emitted += len(new)
            if n_emitted >= next_prog:
                next_prog += a.progress
                print(json.dumps(dict(tokens=n_emitted, steps=ref_steps[0], wall_s=round(time.perf_counter() - t_all, 1),
                                      gpu_s=round(decode_s, 1), ref_s=round(ref_s, 1), cache_rows=G.cache_rows())), flush=True)
            h.update((new + VB).astype("<u4").tobytes())
            last = int(new[-1])
            if last + VB == IO.EP.T_HALT:
                termination = "halt"
                break
            if last + VB == IO.T_TOOL_CALL:
                add = blocks.pop(0) if blocks else [IO.T_IEOF]
                assert ref_done[0] == "request" and not ref_buf, "network requested where the reference did not"
                m.deliver(add)
                ref_done[0] = False
                ref_requests.append(ref_steps[0])
                events.append(dict(frame=n_emitted // F, appended=len(add)))
                inp = inp + list(add)
                break
    wall = time.perf_counter() - t_all
    emitted_np = np.concatenate(chunks) if chunks else np.zeros(0, np.int64)
    g = emitted_np + VB
    sel = np.nonzero(g[:-1] == IO.T_THINK_END)[0]
    net_stdout = bytes(((g[sel + 1] - VB) & 0xFF).astype(np.uint8).tolist())
    ref_stdout = bytes(m.stdout)
    exact = bad is None and termination == "halt" and ref_done[0] is True and not ref_buf
    gcc = GATE.gcc_run(src, stdin, None, argv)
    rep = dict(prog=a.prog, source=str(PROGS[a.prog].relative_to(ROOT.parent)),
               source_sha256=hashlib.sha256(src.encode()).hexdigest(), argv=a.argv,
               stdin=stdin.decode("latin1"), interactive=a.interactive, kind=a.kind, fingerprint=fp,
               signed_divmod=a.signed, unbounded=unbounded, evict=unbounded,
               evaluator="gpu_frames2.GpuFrameRunner2 (teacher-forced causal chunks; draft = reference stream)",
               dev=a.dev, gpu_name=torch.cuda.get_device_name(G.dev), chunk=a.chunk,
               instructions=len(lk["code"]), input_rows_start=n_input0, input_rows_end=len(inp),
               prompt_tokens_end=len(build_prompt_any(lk["code"], inp)),
               emitted_tokens=int(len(emitted_np)), reference_steps=ref_steps[0], exit=int(m.ax),
               exact=exact, first_bad=bad, termination=termination,
               stream_sha256_u32le=h.hexdigest(), requests=events, prefills=prefills,
               replay_inconsistent=replay_bad,
               stdout_equals_reference=net_stdout == ref_stdout,
               gcc=dict(stdout_equal=gcc.get("stdout") == net_stdout, exit_equal=gcc.get("exit") == (m.ax & 255),
                        error=gcc.get("error")),
               wall_s=round(wall, 1), prefill_s=round(prefill_s, 1), decode_gpu_s=round(decode_s, 1),
               reference_s=round(ref_s, 1),
               tok_per_s_decode=round(len(emitted_np) / max(decode_s, 1e-9)),
               cache_rows=G.cache_rows(), peak_gpu_gib=round(torch.cuda.max_memory_allocated(G.dev) / 2 ** 30, 2),
               stdout=net_stdout.decode("latin1"))
    ok = bool(exact and rep["stdout_equals_reference"] and rep["gcc"]["stdout_equal"])
    rep["pass"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "stdout"}), flush=True)
    print(net_stdout.decode("latin1"))
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"{a.prog} {a.argv or ''} on {a.kind} frames ({fp[:8]}, signed_divmod={a.signed}, unbounded={unbounded}), "
          f"GPU teacher-forced: {len(emitted_np):,} tokens == reference ({ref_steps[0]:,} steps) exact {exact}; "
          f"stdout == reference {rep['stdout_equals_reference']}, == gcc {rep['gcc']['stdout_equal']}; "
          f"{prefills} prefills; {rep['wall_s']} s wall")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
