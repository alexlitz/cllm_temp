"""Doom on a 35-byte frame network, verified on the GPU: boot -> HALT (title) or E1M1 gameplay
from a frame-0 checkpoint seeded as tokens.  Checkpoint / resume.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md

Evaluator: gpu_frames2.GpuFrameRunner2 (docs/DOOM_REAL_VERIFY.md) with the unbounded-build cache
rules of analysis/selfhost_levels/frames_selfhost_gpu.py ((D)+(Z) eviction, and for capped
content heads the CPU evaluator's past-the-cap rule -- copied here, not imported).  One long
causal chunk per pass with the reference stream as the draft: every row's argmax must equal the
next reference token; the token after each chunk is the network's own and is compared too.  A
mismatch is a FAIL (no rollback needed).  The draft is the native frame reference (frref.c,
gated == doom_frames.Ref); requests are answered by the host from its OWN memory (written from
the network's tokens: data rows, input rows, MST frames) and the delivered bytes must equal the
reference's.  Stream hash: sha256 chain over 2^20-token blocks of u16le local ids.

    python -m c4_min.minparam_frames.doom_gpu title --kind fp64 --out ~/c4_runs/frames_doom_faithful/title_fp64
    (re-run the same command to resume from out/ckpt.pkl)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import codec as C  # noqa: E402
from . import doom_frames as D  # noqa: E402
from . import gpu_frames2 as G2  # noqa: E402
from .doom_run import Host, build_net  # noqa: E402
from .e1m1_gpu import host_frames  # noqa: E402
from .frref import FastRef, FastStream  # noqa: E402

F = C.FRAME
HBLOCK = 1 << 20
torch.set_num_threads(4)


# ------------------------------------------------------------------ GPU runner (unbounded rules)
class UnboundedRunner(G2.GpuFrameRunner2):
    """GpuFrameRunner2 with the unbounded-build rule for capped content heads"""
    def _lookup(self, c, hd, q, r, cpos, cK, cV):
        if not (c.cam and c.dcap and c.window is not None):
            return G2.GpuFrameRunner2._lookup(self, c, hd, q, r, cpos, cK, cV)
        return lookup_capped(self, c, hd, q, r, cpos, cK, cV)


def make_runner(net, dev, check=False, ev=None):
    """ev: evaluator version, 'v2' (GpuFrameRunner2, the default) or 'v3' (gpu_frames3, docs/
    FRAMES_DOOM_FAITHFUL.md §3.11); default from DOOM_GPU_EVAL"""
    ev = ev or os.environ.get("DOOM_GPU_EVAL", "v2")
    if ev == "v3":
        from .gpu_frames3 import FastRunner
        G = FastRunner(net, dev=dev, evict=True, check=check)
    elif ev == "v4":
        from .gpu_frames4 import CompactRunner
        G = CompactRunner(net, dev=dev, evict=True, check=check)
    elif ev == "v5":
        from .gpu_frames5 import FusedRunner
        G = FusedRunner(net, dev=dev, evict=True, check=check)
    elif ev == "v6":
        from .gpu_frames6 import V6Runner
        G = V6Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v7":                           # round 5 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.16
        from .gpu_frames7 import V7Runner
        G = V7Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v8":                           # round 6 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.17
        from .gpu_frames8 import V8Runner
        G = V8Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v9":                           # round 7 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.20
        from .gpu_frames9 import V9Runner
        G = V9Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v10":                          # round 8 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.22
        from .gpu_frames10 import V10Runner
        G = V10Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v11":                          # round 9 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.23
        from .gpu_frames11 import V11Runner
        G = V11Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v12":                          # round 10 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.24
        from .gpu_frames12 import V12Runner
        G = V12Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v13":                          # round 11 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.25
        from .gpu_frames13 import V13Runner
        G = V13Runner(net, dev=dev, evict=True, check=check)
    elif ev == "v14":                          # round 12 (opt-in), docs/FRAMES_DOOM_FAITHFUL.md §3.26
        from .gpu_frames14 import V14Runner
        G = V14Runner(net, dev=dev, evict=True, check=check)
    else:
        assert ev == "v2", ev
        G = UnboundedRunner(net, dev=dev, evict=True, check=check)
    if os.environ.get("DOOM_GPU_PROF") == "1":
        G.prof = {}
    if os.environ.get("DOOM_GPU_PLAIN_LOOKUP") == "1":
        G._lookup = lambda *a: G2.GpuFrameRunner2._lookup(G, *a)
    return G


def lookup_capped(self, c, hd, q, r, cpos, cK, cV):
    """the shared, int64-safe implementation (gpu_frames.lookup_capped; docs/HORIZONS.md section 3)"""
    from .gpu_frames import lookup_capped as L
    return L(self, c, hd, q, r, cpos, cK, cV)


def unique_caches(G):
    seen, out = set(), []
    for lc in G.caches:
        for c in lc or ():
            if id(c) not in seen:
                seen.add(id(c))
                out.append(c)
    return out


def save_caches(G):
    return [dict(pos=c.pos.cpu().numpy(), K=c.K.cpu().numpy(), V=c.V.cpu().numpy(), hk=c.hk.cpu().numpy())
            for c in unique_caches(G)]


def load_caches(G, st):
    for c, d in zip(unique_caches(G), st, strict=True):
        c.pos, c.K, c.V, c.hk = (torch.as_tensor(d[k], device=G.dev) for k in ("pos", "K", "V", "hk"))
        c._grp = None


def wait_gpu(dev, need_gib, log):
    i = torch.device(dev).index
    while True:
        free, _ = torch.cuda.mem_get_info(i)
        if free / 2 ** 30 >= need_gib:
            return free
        log(dict(event="waiting_for_gpu", dev=dev, free_gib=round(free / 2 ** 30, 1)))
        time.sleep(60)


def cache_by_role(G):
    out = {}
    for lc in G.caches:
        for c in lc or ():
            pass
    seen = set()
    for li, lc in enumerate(G.caches):
        for c, hd in zip(lc or (), (G.L[li] or {}).get("heads", ())):
            if id(c) in seen:
                continue
            seen.add(id(c))
            role = hd["h"].role
            out[role] = out.get(role, 0) + c.n
    return out


# ------------------------------------------------------------------ the verify loop
class Verifier:
    """State of one verified run: GPU caches, the reference stream, the host, counters."""

    def __init__(self, G, stream, host, pin, out_dir, label, fpr, prog, gap_len, n_data):
        self.G, self.stream, self.host = G, stream, host
        self.pin, self.out_dir, self.label = pin, Path(out_dir), label
        self.fpr, self.prog = fpr, prog
        self.gap_len, self.n_data = gap_len, n_data
        self.S = dict(n_em=0, last=None, bad=None, halted=False, reqs=0, input_rows=0, chunks=0,
                      H=hashlib.sha256(b"frames-doom-gpu").hexdigest(), wall=0.0,
                      gpu_s=0.0, ref_s=0.0, host_s=0.0, ckpt_s=0.0, frames=[])
        self.hb = bytearray()
        self.on_frame = None

    def log(self, m):
        m.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S"))
        line = json.dumps(m)
        with open(self.out_dir / "log.jsonl", "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def _hash(self, toks):
        self.hb += np.asarray(toks, np.uint16).tobytes()
        B = 2 * HBLOCK
        while len(self.hb) >= B:
            self.S["H"] = hashlib.sha256(bytes.fromhex(self.S["H"]) + hashlib.sha256(self.hb[:B]).digest()).hexdigest()
            del self.hb[:B]

    def _hash_fast(self, toks):
        """_hash without the bytearray memmoves (round 6): the same chained sha256 over the same 2*HBLOCK-byte blocks;
        full blocks are hashed straight from the token buffer"""
        mv = memoryview(np.ascontiguousarray(np.asarray(toks, np.uint16))).cast("B")
        B = 2 * HBLOCK
        o = 0
        if self.hb:
            take = min(B - len(self.hb), len(mv))
            self.hb += mv[:take]
            o = take
            if len(self.hb) < B:
                return
            self.S["H"] = hashlib.sha256(bytes.fromhex(self.S["H"]) + hashlib.sha256(self.hb).digest()).hexdigest()
            self.hb = bytearray()
        nt = int(os.environ.get("NS_HASH_THREADS", "0"))
        if nt > 1 and len(mv) - o >= 2 * B:
            # (round 7, opt-in) the inner block digests are independent: computed by a pool of threads (hashlib
            # releases the interpreter lock for large buffers); the chain is then folded in block order -- the same
            # values as the loop below
            nb = (len(mv) - o) // B
            pool = getattr(self, "_hpool", None)
            if pool is None:
                from concurrent.futures import ThreadPoolExecutor
                pool = self._hpool = ThreadPoolExecutor(nt)
            ds = list(pool.map(lambda k: hashlib.sha256(mv[o + k * B:o + (k + 1) * B]).digest(), range(nb)))
            H = bytes.fromhex(self.S["H"])
            for d in ds:
                H = hashlib.sha256(H + d).digest()
            self.S["H"] = H.hex()
            o += nb * B
        while len(mv) - o >= B:
            self.S["H"] = hashlib.sha256(bytes.fromhex(self.S["H"]) + hashlib.sha256(mv[o:o + B]).digest()).hexdigest()
            o += B
        self.hb += mv[o:]

    def final_hash(self):
        return hashlib.sha256(bytes.fromhex(self.S["H"]) + hashlib.sha256(self.hb).digest()).hexdigest()

    def save(self):
        t = time.time()
        ck = self.out_dir / "ckpt.pkl"
        tmp = ck.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(dict(caches=save_caches(self.G), next_pos=self.G.next_pos, n=self.G.n,
                             stream=self.stream.state(), host=self.host.state(), S=dict(self.S),
                             hb=bytes(self.hb), fingerprint=self.fpr,
                             translation=self.prog["translation_sha256"]), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, ck)
        self.S["ckpt_s"] += time.time() - t

    def load(self, ck):
        st = pickle.load(open(ck, "rb"))
        assert st["fingerprint"] == self.fpr and st["translation"] == self.prog["translation_sha256"]
        load_caches(self.G, st["caches"])
        self.G.next_pos, self.G.n = st["next_pos"], st["n"]
        self.stream.load(st["stream"])
        self.host.load(st["host"])
        self.S = st["S"]
        self.hb = bytearray(st["hb"])

    def run(self, chunk, max_tokens=None, frames=None, ckpt_every=1200.0, log_every=60.0):
        S, G, stream, host = self.S, self.G, self.stream, self.host
        t_seg = time.time()
        wall0, n0 = S["wall"], S["n_em"]
        last_ck = last_log = time.time()
        stopn = np.zeros(1 << 16, bool)
        stopn[[C.L_HALT, C.L_TOOL]] = True
        while S["bad"] is None and not S["halted"]:
            if max_tokens is not None and S["n_em"] >= max_tokens:
                break
            if frames is not None and len(S["frames"]) >= frames:
                break
            n_em = S["n_em"]
            tr = time.time()
            d = np.asarray(stream(n_em, chunk - 1), np.int64)
            st_ = np.nonzero(stopn[d])[0]
            if len(st_):
                d = d[:st_[0]]
            S["ref_s"] += time.time() - tr
            tg = time.time()
            preds = G.feed_chunk(np.concatenate([[S["last"]], d]), commit=False).cpu().numpy()
            if len(d) and np.any(preds[:len(d)] != d):
                j = int(np.argmax(preds[:len(d)] != d))
                S["bad"] = dict(index=n_em + j, step=(n_em + j) // F, offset=(n_em + j) % F,
                                got=int(preds[j]), expected=int(d[j]))
                break
            G.commit_pending()
            torch.cuda.synchronize(G.dev)
            S["gpu_s"] += time.time() - tg
            th = time.time()
            new = np.concatenate([d, preds[len(d):len(d) + 1]])
            exp = np.asarray(stream(n_em, len(new)), np.int64)
            if not np.array_equal(new, exp):
                k = int(np.argmax(new != exp)) if len(exp) == len(new) else len(exp)
                S["bad"] = dict(index=n_em + k, step=(n_em + k) // F, offset=(n_em + k) % F,
                                got=int(new[k]), expected=int(exp[k]) if k < len(exp) else None)
                break
            S["n_em"] += len(new)
            S["chunks"] += 1
            self._hash(new)
            S["last"] = int(new[-1])
            nf = len(getattr(host.tool, "frames", ()))
            if S["last"] == C.L_HALT:
                host_frames(host, new[:-1])
                S["halted"] = True
            else:
                req = host_frames(host, new)
                if req is not None:
                    self._request(req)
            for k in range(nf, len(getattr(host.tool, "frames", ()))):
                fr = dict(k=k, sha256=host.tool.frames[k], wall_s=round(wall0 + time.time() - t_seg, 2),
                          seg_wall_s=round(time.time() - t_seg, 2), tokens=S["n_em"])
                if self.on_frame:
                    self.on_frame(fr)
                S["frames"].append(fr)
                self.log(dict(event="frame", **fr))
            S["host_s"] += time.time() - th
            stream.drop(S["n_em"])
            now = time.time()
            S["wall"] = wall0 + (now - t_seg)
            if now - last_log >= log_every:
                last_log = now
                self.log(self.progress(now - t_seg, S["n_em"] - n0))
            if now - last_ck >= ckpt_every:
                self.save()
                last_ck = time.time()
        S["wall"] = wall0 + (time.time() - t_seg)
        res = self.progress(time.time() - t_seg, S["n_em"] - n0)
        self.save()
        return res

    def _request(self, req):
        S, host, G = self.S, self.host, self.G
        _, op, imm, sp = req
        add = host.tool.handle(op, imm, sp, host.mem)
        want = self.stream.events.get(S["n_em"] - 1)
        if want is None or bytes(want) != bytes(add):
            S["bad"] = dict(index=S["n_em"] - 1, kind="tool_result", op=op, got=bytes(add).hex()[:64],
                            expected=None if want is None else bytes(want).hex()[:64])
            return
        i0 = host.n_input
        assert i0 + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
        B = 1 << 20
        for j0 in range(0, len(add), B):
            seg = add[j0:j0 + B]
            G.feed_chunk([C.L_IS0 + b for b in seg], positions=[self.pin + 1 + i0 + j0 + k for k in range(len(seg))])
        for k, b in enumerate(add):
            host.mem.wb(C.STDIN_BASE + i0 + k, b)
        host.n_input += len(add)
        S["reqs"] += 1
        S["input_rows"] += len(add)

    def progress(self, seg_s, seg_tokens):
        S = self.S
        return dict(event="progress", label=self.label, tokens=S["n_em"], steps=S["n_em"] // F,
                    wall_s=round(S["wall"], 1), seg_tok_s=round(seg_tokens / max(seg_s, 1e-9)),
                    chunks=S["chunks"], requests=S["reqs"], input_rows=S["input_rows"],
                    n_input_total=self.host.n_input, cache_rows=self.G.cache_rows(),
                    stdout_bytes=len(self.host.stdout), frames=len(S["frames"]), bad=S["bad"],
                    gpu_s=round(S["gpu_s"], 1), ref_s=round(S["ref_s"], 1), host_s=round(S["host_s"], 1),
                    ckpt_s=round(S["ckpt_s"], 1),
                    gpu_peak_gib=round(torch.cuda.max_memory_allocated(self.G.dev) / 2 ** 30, 2),
                    hchain=S["H"][:16],
                    prof=None if self.G.prof is None else {k: round(v, 2) for k, v in sorted(
                        self.G.prof.items(), key=lambda kv: -kv[1])[:12]})


# ------------------------------------------------------------------ title
def title(kind, out_dir, chunk=2_100_000, dev="cuda:1", need_gib=15.0, max_tokens=None,
          ckpt_every=1200.0, prefill_chunk=4096):
    from .batch_u import EvictBatchRunner
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    prog = D.load_program()
    wad = D.read_wad()
    spec, net = build_net(kind)
    fpr = spec.fingerprint()
    lay = D.prompt_layout(prog)
    pin = D.entry_len_rows(prog)
    fr = FastRef(prog, D.DoomTool(files={"doom1.wad": wad}))
    stream = FastStream(fr)
    host = Host(prog, D.DoomTool(files={"doom1.wad": wad}))
    ck = out_dir / "ckpt.pkl"
    logf = lambda m: print(json.dumps(m), flush=True)
    R = None
    if not ck.exists():
        t0 = time.time()
        R = EvictBatchRunner(net)
        head = lay["head"]
        for i in range(0, len(head), prefill_chunk):
            R.feed_many(head[i:i + prefill_chunk])
            R.commit()
        R.next_pos = lay["seed_pos"]
        R.feed_many(lay["seed"][:-1])
        R.commit()
        prefill_s = round(time.time() - t0, 1)
    wait_gpu(dev, need_gib, logf)
    G = make_runner(net, dev)
    V = Verifier(G, stream, host, pin, out_dir, f"title-{kind}", fpr, prog, lay["gap_len"], len(prog["data"]))
    if ck.exists():
        V.load(ck)
        V.log(dict(event="resume", tokens=V.S["n_em"]))
    else:
        G.load_cpu_runner(R)
        del R
        V.S["last"] = lay["seed"][-1]
        V.S["prefill_s"] = prefill_s
        V.log(dict(event="prefill_done", kind=kind, fingerprint=fpr[:16], s=prefill_s, rows=G.n,
                   cache=G.cache_rows(), by_role=cache_by_role(G)))
    res = V.run(chunk, max_tokens=max_tokens, ckpt_every=ckpt_every)
    so = bytes(host.stdout)
    res.update(event="end", kind=kind, fingerprint=fpr[:16], translation_sha256=prog["translation_sha256"],
               exact=V.S["bad"] is None, first_bad=V.S["bad"], halted=V.S["halted"],
               stream_sha256=V.final_hash(), stdout_bytes=len(so), stdout_sha256=hashlib.sha256(so).hexdigest(),
               title_line_sha256=D.title_line_sha(so), dev=dev, chunk=chunk,
               total_s=round(time.time() - t_all, 1), prefill_s=V.S.get("prefill_s"))
    res["stdout_matches_c4vm32"] = res["stdout_sha256"].startswith(D.TITLE_STDOUT_SHA16)
    res["title_matches"] = (res["title_line_sha256"] or "").startswith(D.TITLE_LINE_SHA8)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1))
    V.log(res)
    return res


def ref_stream_hash(prog, tool, start_state=None, n_tokens=None):
    """the reference stream's hash, computed the same way (2^20-token blocks), from a reference
    state (None: program start) for n_tokens (None: to HALT)."""
    fr = FastRef(prog, tool)
    if start_state is not None:
        fr.load(start_state)
    s = FastStream(fr)
    H = hashlib.sha256(b"frames-doom-gpu").hexdigest()
    hb = bytearray()
    n = 0
    while not s.done and (n_tokens is None or n < n_tokens):
        k = 35 * HBLOCK if n_tokens is None else min(35 * HBLOCK, n_tokens - n)
        x = s(n, k)
        n += len(x)
        hb += x.tobytes()
        s.drop(n)
        B = 2 * HBLOCK
        while len(hb) >= B:
            H = hashlib.sha256(bytes.fromhex(H) + hashlib.sha256(hb[:B]).digest()).hexdigest()
            del hb[:B]
    return hashlib.sha256(bytes.fromhex(H) + hashlib.sha256(hb).digest()).hexdigest(), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["title", "title-refhash"])
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed", "mixed-plan"])
    ap.add_argument("--out", type=Path, required=False)
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--need-gib", type=float, default=15.0)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--ckpt-every", type=float, default=1200.0)
    a = ap.parse_args()
    if a.what == "title-refhash":
        prog = D.load_program()
        h, n = ref_stream_hash(prog, D.DoomTool(files={"doom1.wad": D.read_wad()}))
        print(json.dumps(dict(stream_sha256=h, tokens=n)))
        return
    r = title(a.kind, a.out, a.chunk, a.dev, a.need_gib, a.max_tokens, a.ckpt_every)
    raise SystemExit(0 if r["exact"] else 1)


if __name__ == "__main__":
    main()
