#!/usr/bin/env python3
"""A frame program of analysis/doom_generality/src (brick, chip8, mzoom) on the NEURAL-I/O frame network
(signed DIV/MOD + neural I/O + unbounded positions; fp32 fingerprint cdd71098), frames 0..N-1.
*[draft -- AI-written, pending review]*  docs/GENERALITY_2026_12_24.md

The route of examples/blog_examples_frames.py (Mandelbrot / Eliza, BLOG_EVIDENCE_2026_12_23.md): the SAME C source is
compiled and linked with the neural-mode libc by io05b_link.compile_io -- printf, putchar and read are C library code in
ordinary bytecode, every output byte leaves as a `</think> BYTE <think>` token triple of the network, stdin is rows of the
prompt's input section -- and the reference evaluator gpu_frames2.GpuFrameRunner2 checks the reference VM's stream
(io05b_oracle.Machine) in causal teacher-forced chunks: every emitted token is the network's own argmax given the emitted
prefix.  One mismatch is a failure.  There are no v11-v14 kernels for this build: this is NOT the fast pipeline.

Input: the key batches of the run (--keys, the Doom images' key file) are laid out as stdin, batch k padded to --batch
bytes (the programs read(0, keys, 16) once per frame and stop parsing at the ff 00 marker, so the padding is not read as
keys); the native comparison (tools/native/PROG, gcc -m32) runs with the same padded batches.

The program never halts: the run stops at the end of the chunk in which the N-th frame line's newline was emitted.
A frame's time is the wall time at which the chunk holding its newline was accepted.

    python analysis/doom_generality/tools/neural_io_run.py --prog brick --frames 3 --keys KEYS.bin --out X.json [--dev cuda:1]
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
import time
from pathlib import Path

os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})

G_DIR = Path(__file__).resolve().parents[1]
ROOT = G_DIR.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(2, str(ROOT / "analysis/selfhost_levels"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def padded_batches(keys_path, n, width):
    """batches 0..n-1 of a key file (u32 index, u32 len, bytes)..., each padded with zeros to `width` bytes;
    a missing batch is ff 00 (the host rule's default)"""
    kb = Path(keys_path).read_bytes() if keys_path else b""
    bt, p = {}, 0
    while p + 8 <= len(kb):
        i, ln = struct.unpack_from("<II", kb, p)
        bt[i] = kb[p + 8:p + 8 + ln]
        p += 8 + ln
    out = []
    for k in range(n):
        b = bt.get(k, b"\xff\x00")
        assert len(b) <= width, (k, len(b))
        out.append(b + bytes(width - len(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prog", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--keys", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--kind", default="fp32", choices=["fp64", "fp32"])
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--chunk", type=int, default=350_000)
    ap.add_argument("--need-gib", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--loop-print", action="store_true",
                    help="replace the generated print section (16 printf calls of 1,000 arguments each: 112K instructions, more "
                         "than the 65,536 this build's prompt can index) by a loop of 16,000 printf(\"%%08x\", word) calls: the "
                         "same output text; the native comparison stays the UNCHANGED source's build")
    ap.add_argument("--ref-cache", type=Path, default=None,
                    help="the reference stream as a file (PATH.z: zlib blocks of uint16 tokens, ~13x smaller than raw; PATH.json), made if missing: the Python reference VM "
                         "produces ~15K steps/s, so the stream is made BEFORE the GPU (and its lock) is taken")
    ap.add_argument("--ref-only", action="store_true", help="make the reference stream file and stop (no GPU)")
    ap.add_argument("--want", default=None, help="a vm_ref.py json of the same program and keys (frame hashes; optional)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    from c4_min import io05b_link as LK, io05b_oracle as O
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import byte_memory_oracle_divmod as BMO
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.io_gate import get_io_net
    from c4_min.minparam_frames.selfhost_io import build_prompt_any
    import frames_selfhost_gpu as SG
    assert BMO.SIGNED_DIVMOD
    VB, F = C.VBASE, C.FRAME

    src_path = G_DIR / "src" / f"{a.prog}.c"
    src = src_path.read_text()
    if a.loop_print:
        b0, b1 = src.index("/*PRINT_FRAME_BEGIN*/"), src.index("/*PRINT_FRAME_END*/")
        h0 = src.rindex("int print_frame() {", 0, b0)
        src = (src[:h0] + "int pfi;\nint print_frame() {\n    pfi = 0;\n    while (pfi < 64000) {\n"
               "        printf(\"%08x\", *(int *)(fb + pfi));\n        pfi = pfi + 4;\n    }\n" + src[b1:])
    batches = padded_batches(a.keys, a.frames + 1, a.batch)
    stdin = b"".join(batches)
    # the native build with the same padded batches
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        for k, b in enumerate(batches):
            tf.write(struct.pack("<II", k, len(b)) + b)
    nat = subprocess.run([str(G_DIR / "tools/native" / a.prog)], env=dict(os.environ, KEYS=tf.name, NREAD=str(a.frames)),
                         capture_output=True).stdout
    os.unlink(tf.name)
    nat_lines = nat.split(b"\n")[:-1]
    assert len(nat_lines) == a.frames, (len(nat_lines), a.frames)

    lk = LK.compile_io(src, "neural", argv=None)
    inp = list(lk["input_tokens"]) + LK.stdin_tokens(stdin, eof=True)
    m = O.Machine(lk["code"], "neural", inp)
    code_sha = hashlib.sha256(repr((lk["code"], inp)).encode()).hexdigest()
    # ---- the reference stream (local token ids, uint16), to the step that emits the N-th frame line's newline
    rc = a.ref_cache
    meta = json.loads(Path(str(rc) + ".json").read_text()) if rc is not None and Path(str(rc) + ".json").exists() else None
    if meta is None or meta["code_sha"] != code_sha or meta["frames"] != a.frames:
        t0 = time.perf_counter()
        nl_steps, steps, parts, buf = [], 0, [], []
        fh = open(str(rc) + ".z", "wb") if rc is not None else None
        while len(nl_steps) < a.frames:
            st = m.step()
            steps += 1
            buf.extend(t - VB for t in O.frame_tokens(st))
            assert not st["halt"], "the program halted"
            ev = st["event"]
            if ev:
                assert ev[0] != "request", "an input request (all stdin is in the prompt)"
                if ev[0] == "out" and ev[1] == 10:
                    nl_steps.append(steps)
            if len(buf) >= 3_500_000 or len(nl_steps) == a.frames:
                arr = np.asarray(buf, np.uint16)
                if fh is not None:
                    z = zlib.compress(arr.tobytes(), 6)
                    fh.write(struct.pack("<II", len(z), len(arr)) + z)
                else:
                    parts.append(arr)
                buf = []
        ref_stdout = bytes(m.stdout)
        meta = dict(code_sha=code_sha, frames=a.frames, steps=steps, tokens=steps * F, nl_steps=nl_steps,
                    stdout_sha256=hashlib.sha256(ref_stdout).hexdigest(), reference_s=round(time.perf_counter() - t0, 1),
                    stdout_equals_native=ref_stdout.split(b"\n")[:a.frames] == nat_lines)
        if fh is not None:
            fh.close()
            Path(str(rc) + ".stdout").write_bytes(ref_stdout)
            Path(str(rc) + ".json").write_text(json.dumps(meta))
        else:
            ref_parts = parts
        print(json.dumps(dict(reference="made", **{k: v for k, v in meta.items() if k != "nl_steps"})), flush=True)
    if a.ref_only:
        return 0
    if rc is not None:
        ref_stdout = Path(str(rc) + ".stdout").read_bytes()

        def blocks():
            with open(str(rc) + ".z", "rb") as f:
                while True:
                    hd = f.read(8)
                    if not hd:
                        return
                    nz, n = struct.unpack("<II", hd)
                    arr = np.frombuffer(zlib.decompress(f.read(nz)), np.uint16)
                    assert len(arr) == n
                    yield arr
        ref_parts = blocks()
    nl_steps, ref_steps = meta["nl_steps"], [meta["steps"]]
    n_ref = meta["tokens"]
    ref_it = iter(ref_parts)
    rbuf = [np.zeros(0, np.int64)]

    def take(n):
        """the next n reference tokens (fewer at the end of the stream)"""
        while len(rbuf[0]) < n:
            nx = next(ref_it, None)
            if nx is None:
                break
            rbuf[0] = np.concatenate([rbuf[0], nx.astype(np.int64)])
        out, rbuf[0] = rbuf[0][:n], rbuf[0][n:]
        return out
    spec, net = get_io_net(a.kind, "neural", True)
    fp = spec.fingerprint()
    SG.wait_gpu(a.dev, a.need_gib)
    Gr = SG.make_runner(net, a.dev, True, True)
    print(json.dumps(dict(prog=a.prog, kind=a.kind, fingerprint=fp[:8], instructions=len(lk["code"]), input_rows=len(inp),
                          frames=a.frames, stdin_bytes=len(stdin), reference_tokens=n_ref)), flush=True)
    pos = 0

    t_all = time.perf_counter()
    Gr.reset()
    prompt = build_prompt_any(lk["code"], inp)
    P = np.asarray([t - VB for t in prompt], np.int64)
    for i in range(0, len(P) - 1, a.chunk):
        Gr.feed_chunk(P[i:min(i + a.chunk, len(P) - 1)])
    last = int(P[-1])
    torch.cuda.synchronize(Gr.dev)
    prefill_s = time.perf_counter() - t_all
    chunks, n_emitted, bad = [], 0, None
    h = hashlib.sha256()
    decode_s = ref_s = 0.0
    frame_t, nl_seen = [], 0
    t_dec = time.perf_counter()
    while bad is None and pos < n_ref:
        tr = time.perf_counter()
        d = take(a.chunk - 1)
        ref_s += time.perf_counter() - tr
        tg = time.perf_counter()
        preds = Gr.feed_chunk(np.concatenate([[last], d]), commit=False).cpu().numpy()
        mm = np.nonzero(preds[:len(d)] != d)[0]
        if len(mm):
            j = int(mm[0])
            bad = dict(index=n_emitted + j, step=(n_emitted + j) // F, offset=(n_emitted + j) % F,
                       got=int(preds[j]) + VB, expected=int(d[j]) + VB)
            break
        # the chunk's rows are [last] + d: the last row's prediction is the token after d (examples/blog_examples_frames.py).
        # It is consumed (and becomes the first row of the next chunk) unless the reference stops here.
        if pos + len(d) < n_ref:
            nxt = int(preds[len(d)])
            want1 = int(take(1)[0])
            if want1 != nxt:
                bad = dict(index=n_emitted + len(d), got=nxt + VB, expected=want1 + VB)
                break
            d = np.concatenate([d, [nxt]])
        Gr.commit_pending()
        torch.cuda.synchronize(Gr.dev)
        decode_s += time.perf_counter() - tg
        pos += len(d)
        chunks.append(d)
        n_emitted += len(d)
        h.update((d + VB).astype("<u4").tobytes())
        last = int(d[-1])
        now = time.perf_counter() - t_dec
        while nl_seen < len(nl_steps) and nl_steps[nl_seen] * F <= n_emitted:
            frame_t.append(round(now, 3))
            nl_seen += 1
            print(json.dumps(dict(frame=nl_seen - 1, t_s=round(now, 1), tokens=n_emitted, gpu_s=round(decode_s, 1),
                                  ref_s=round(ref_s, 1))), flush=True)
    wall = time.perf_counter() - t_all
    g = (np.concatenate(chunks) if chunks else np.zeros(0, np.int64)) + VB
    sel = np.nonzero(g[:-1] == IO.T_THINK_END)[0]
    net_stdout = bytes(((g[sel + 1] - VB) & 0xFF).astype(np.uint8).tolist())
    net_lines = net_stdout.split(b"\n")[:a.frames]
    ref_lines = ref_stdout.split(b"\n")[:a.frames]

    def fsha(ln):   # the frame reference's hash of a word-hex line: sha256 of the 64,000 little-endian framebuffer bytes
        raw = bytes.fromhex(ln.decode())
        return hashlib.sha256(b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))).hexdigest()

    want = [x["sha256"] for x in json.loads(Path(a.want).read_text())["frames"]] if a.want else None
    eq_nat = [k for k in range(min(len(net_lines), a.frames)) if net_lines[k] == nat_lines[k]]
    eq_want = None if want is None else [k for k in range(len(net_lines)) if len(net_lines[k]) == 128000 and fsha(net_lines[k]) == want[k]]
    dt = [b - x for x, b in zip([0.0] + frame_t, frame_t)]
    exact = bad is None and len(frame_t) == a.frames
    rep = dict(prog=a.prog, source=str(src_path.relative_to(ROOT)), source_sha256=hashlib.sha256(src.encode()).hexdigest(),
               loop_print=a.loop_print, kind=a.kind, fingerprint=fp, signed_divmod=True, unbounded=True, io="neural",
               evaluator="gpu_frames2.GpuFrameRunner2 (teacher-forced causal chunks; draft = reference stream)",
               dev=a.dev, chunk=a.chunk, instructions=len(lk["code"]), input_rows=len(inp), prompt_tokens=len(prompt),
               frames=a.frames, emitted_tokens=int(n_emitted), reference_steps=ref_steps[0], newline_steps=nl_steps,
               exact=exact, first_bad=bad, stream_sha256_u32le=h.hexdigest(),
               stdout_bytes=len(net_stdout), frames_equal_reference_vm=sum(1 for x, y in zip(net_lines, ref_lines) if x == y),
               frames_equal_native=len(eq_nat), frames_equal_frame_reference=None if eq_want is None else len(eq_want),
               frame_done_s=frame_t, frame_s=[round(x, 3) for x in dt],
               wall_s=round(wall, 1), prefill_s=round(prefill_s, 1), decode_gpu_s=round(decode_s, 1), reference_s=meta["reference_s"], reference_read_s=round(ref_s, 1),
               fps_all_frames=round(a.frames / frame_t[-1], 5) if exact else None,
               fps_after_first=round((a.frames - 1) / (frame_t[-1] - frame_t[0]), 5) if exact and a.frames > 1 else None,
               tok_per_s_decode=round(n_emitted / max(decode_s, 1e-9)), cache_rows=Gr.cache_rows(),
               peak_gpu_gib=round(torch.cuda.max_memory_allocated(Gr.dev) / 2 ** 30, 2),
               load=open("/proc/loadavg").read().split()[:3])
    ok = bool(exact and rep["frames_equal_native"] == a.frames and rep["frames_equal_reference_vm"] == a.frames)
    rep["pass"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "newline_steps"}), flush=True)
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"{a.prog} frames 0-{a.frames - 1} {'(print section as a loop) ' if a.loop_print else ''}on {a.kind} neural-I/O frames ({fp[:8]}, signed, unbounded), GPU teacher-forced: "
          f"{n_emitted:,} tokens == reference ({ref_steps[0]:,} steps) exact {exact}; frames == native gcc {len(eq_nat)}/{a.frames}; "
          f"{rep['fps_after_first']} fps after the first frame; {rep['wall_s']} s wall")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
