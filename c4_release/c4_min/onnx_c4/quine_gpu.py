"""The quine printed by the frame network, in FULL, on the GPU (teacher-forced long chunks, every
emitted token checked against the reference machine).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md section 5.

What runs: the fp32 neural-I/O UNBOUNDED frame network (the same build whose step graph is embedded
in quine.c; fingerprints asserted equal) on the quine's printer bytecode, with the quine's data rows
(nT, nP, T, P) as the input section.  Prompt = io05b layout (selfhost_io.build_prompt_any).
Evaluator = gpu_frames2.GpuFrameRunner2 via analysis/selfhost_levels/frames_selfhost_gpu.py (from
feat/frames-selfhost-gpu 322f8190): one causal chunk of up to --chunk rows per pass, the draft is
the reference stream (io05b_oracle.Machine stepped lazily), a mismatch is a FAIL; unbounded cache
policy (D) + (Z) + the capped-content-head rule.  The bytes between </think> and <think> in the
NETWORK's accepted stream are the output; gate: output == quine.c byte for byte, every token ==
reference, HALT reached.

    python -m c4_min.onnx_c4.quine_gpu --dev cuda:1 --ckpt CK --out x.json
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

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.quine_gpu", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(2, str(ROOT / "analysis/selfhost_levels"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

HBLOCK = 1 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    ap.add_argument("--chunk", type=int, default=350_000)
    ap.add_argument("--prefill-chunk", type=int, default=65_536)
    ap.add_argument("--need-gib", type=float, default=7.0)
    ap.add_argument("--progress", type=int, default=20_000_000)
    ap.add_argument("--max-tokens", type=int, default=4_000_000_000)
    ap.add_argument("--work", type=Path, default=Path("/tmp/c4onnx_quine"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ck-every", type=float, default=1800.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import frames_selfhost_gpu as FG
    from c4_min import io05b_oracle as O, autonomous_qwen05b_io as IO
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.io_gate import get_io_net, STOP
    from c4_min.minparam_frames.selfhost_io import build_prompt_any
    from c4_min.onnx_c4 import quine as Q
    VB = C.VBASE
    a.work.mkdir(parents=True, exist_ok=True)
    info, code, data = Q.build(a.work / "quine.c", a.work / f"{a.kind}_neural.onnx", kind=a.kind)
    src = (a.work / "quine.c").read_bytes()
    inp = IO.data_tokens(list(data))
    spec, net = get_io_net(a.kind, "neural", True)
    fp = spec.fingerprint()
    assert fp[:16] == info["fingerprint"], (fp, info["fingerprint"])
    prompt = build_prompt_any(code, inp)
    print(json.dumps(dict(fingerprint=fp[:16], prompt_tokens=len(prompt), input_rows=len(inp),
                          printer_instructions=len(code), source_bytes=len(src),
                          source_sha256=info["sha256"])), flush=True)
    ref = FG.Ref(O, IO, code, inp)
    FG.wait_gpu(a.dev, a.need_gib)
    G = FG.make_runner(net, a.dev, True, True)
    stops_local = np.asarray([t - VB for t in STOP], np.int64)
    emittable = np.zeros(int(max(net.out_ids.max(), len(net.E))) + 1, bool)
    emittable[np.asarray(net.out_ids)] = True
    is_stop = np.zeros_like(emittable)
    is_stop[stops_local] = True
    state = dict(n=0, bad=None, H=b"", hb=b"", out=bytearray(), prev_think=False, last=None,
                 rounds=0, gpu_s=0.0, ref_s=0.0, host_s=0.0)
    prior, resumed = 0.0, None
    key = [info["sha256"], fp, len(prompt)]
    if a.ckpt and os.path.exists(a.ckpt):
        with open(a.ckpt, "rb") as f:
            ck = pickle.load(f)
        assert ck["args"] == key, "checkpoint belongs to a different run"
        FG.load_caches(G, ck["caches"])
        G.next_pos, G.n, G.pruned = ck["next_pos"], ck["n"], ck["pruned"]
        ref.load(ck["ref"])
        state.update(ck["state"])
        prior = ck["wall"]
        resumed = dict(tokens=state["n"], wall=prior)
        print(json.dumps(dict(resumed=resumed)), flush=True)
    t0 = time.perf_counter()
    t_ck = t0

    def save_ck():
        ck = dict(args=key, caches=FG.save_caches(G), next_pos=G.next_pos, n=G.n, pruned=G.pruned,
                  ref=ref.state(), state=state, wall=prior + time.perf_counter() - t0)
        tmp = a.ckpt + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, a.ckpt)

    T_THINK_END = IO.T_THINK_END

    def take(new_local):
        g = new_local + VB
        prev = np.concatenate([[T_THINK_END if state["prev_think"] else -1], g[:-1]])
        sel = prev == T_THINK_END
        if sel.any():
            state["out"].extend(((g[sel] - VB) & 0xFF).astype(np.uint8).tobytes())
        state["prev_think"] = bool(g[-1] == T_THINK_END)
        b = g.astype("<u4").tobytes()
        hb = state["hb"] + b
        while len(hb) >= 4 * HBLOCK:
            state["H"] = hashlib.sha256(state["H"] + hashlib.sha256(hb[:4 * HBLOCK]).digest()).digest()
            hb = hb[4 * HBLOCK:]
        state["hb"] = hb
        state["n"] += len(new_local)
        state["last"] = int(new_local[-1])

    next_prog = (state["n"] // a.progress + 1) * a.progress
    if state["n"] == 0 and G.n == 0:
        P = [t - VB for t in prompt]
        tp = time.time()
        for i in range(0, len(P) - 1, a.prefill_chunk):
            G.feed_chunk(P[i:min(i + a.prefill_chunk, len(P) - 1)])
        torch.cuda.synchronize(G.dev)
        state["last"] = P[-1]
        print(json.dumps(dict(prefill_rows=len(P) - 1, prefill_s=round(time.time() - tp, 1),
                              cache_rows=G.cache_rows())), flush=True)
    halted = False
    while state["bad"] is None and state["n"] < a.max_tokens:
        tr = time.time()
        n_em = state["n"]
        d = ref.get(n_em, a.chunk - 1) - VB
        dc = np.clip(d, 0, len(emittable) - 1)
        bad_tok = np.nonzero(~emittable[dc] | is_stop[dc])[0]
        if len(bad_tok):
            k = bad_tok[0]
            d = d[:k + 1] if is_stop[d[k]] else d[:k]
        stop_end = len(d) > 0 and bool(is_stop[d[-1]])
        state["ref_s"] += time.time() - tr
        tg = time.time()
        preds = G.feed_chunk(np.concatenate([[state["last"]], d]).astype(np.int64), commit=False).cpu().numpy()
        mm = np.nonzero(preds[:len(d)] != d)[0]
        if len(mm):
            j = int(mm[0])
            state["bad"] = dict(index=n_em + j, got=int(preds[j]) + VB, expected=int(d[j]) + VB)
            if j:
                take(d[:j])
            break
        G.commit_pending()
        torch.cuda.synchronize(G.dev)
        state["gpu_s"] += time.time() - tg
        th = time.time()
        if stop_end:
            new = d
            halted = True
        else:
            new = np.concatenate([d, preds[len(d):len(d) + 1]])
            exp = ref.get(n_em + len(d), 1)
            if len(exp) == 0 or int(exp[0]) != int(new[-1]) + VB:
                state["bad"] = dict(index=n_em + len(d), got=int(new[-1]) + VB,
                                    expected=int(exp[0]) if len(exp) else None)
                take(new[:-1]) if len(new) > 1 else None
                break
        take(new)
        state["rounds"] += 1
        ref.drop_before(state["n"])
        state["host_s"] += time.time() - th
        if halted or (new.size and bool(is_stop[new[-1]])):
            break
        if state["n"] >= next_prog:
            next_prog += a.progress
            el = time.perf_counter() - t0 + prior
            print(json.dumps(dict(tokens=state["n"], out_bytes=len(state["out"]),
                                  prefix_ok=src.startswith(bytes(state["out"])), s=round(el, 1),
                                  tok_per_s=round(state["n"] / el), cache_rows=G.cache_rows(),
                                  gpu_s=round(state["gpu_s"], 1), ref_s=round(state["ref_s"], 1),
                                  ref_steps=ref.steps)), flush=True)
        if a.ckpt and time.perf_counter() - t_ck > a.ck_every:
            save_ck()
            t_ck = time.perf_counter()
    t1 = time.perf_counter()
    ref.ensure(state["n"] + 1)
    exact = state["bad"] is None and ref.done and state["n"] == ref.total()
    out = bytes(state["out"])
    el = t1 - t0 + prior
    rep = dict(fingerprint=fp, evaluator="gpu_frames2.GpuFrameRunner2 (frames_selfhost_gpu.make_runner, unbounded)",
               dev=a.dev, gpu_name=torch.cuda.get_device_name(G.dev), prompt_tokens=len(prompt),
               input_rows=len(inp), printer_instructions=len(code), emitted=state["n"],
               reference_steps=ref.steps, ref_event=ref.event, halted=halted, exact=exact,
               first_bad=state["bad"], output_bytes=len(out), source_bytes=len(src),
               output_equals_source=out == src, source_sha256=info["sha256"],
               output_sha256=hashlib.sha256(out).hexdigest(),
               stream_sha256_chain1M_u32le=hashlib.sha256(state["H"] + hashlib.sha256(state["hb"]).digest()).hexdigest(),
               seconds=round(el, 1), tok_per_s=round(state["n"] / max(1e-9, el)), resumed=resumed,
               gpu_s=round(state["gpu_s"], 1), ref_s=round(state["ref_s"], 1), host_s=round(state["host_s"], 1),
               cache_rows=G.cache_rows(), peak_gpu_gib=round(torch.cuda.max_memory_allocated(G.dev) / 2 ** 30, 2))
    ok = exact and rep["output_equals_source"]
    rep["pass"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"quine printed by the {a.kind} neural-I/O frame network {fp[:8]} on GPU: {state['n']:,} tokens == reference, "
          f"output {len(out):,} B == quine.c {rep['output_equals_source']}; {rep['seconds']} s, {rep['tok_per_s']} tok/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
