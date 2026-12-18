"""s4_gpu.py -- S4: the frame network runs the L5b program (the network's own forward over its own
stored weights, soft float), verified on the GPU token by token.
*[draft -- AI-written, pending review]*  docs/SELFSIM_L5B.md §5.

OUTER machine = the frame network (fp64 or fp32 base build), evaluated by
gpu_frames2.GpuFrameRunner2 (docs/DOOM_REAL_VERIFY.md) in teacher-forced causal chunks: the draft
is the reference stream (refvm.c, the C port of the frame ABI reference, checked == the Python
reference on a prefix), every outer row's argmax must equal the next draft token, and the token
after each chunk is the network's own.  The cache policy for the bounded builds (window prune)
is the one of analysis/selfhost_levels/frames_selfhost_gpu.py (branch feat/frames-selfhost-gpu,
copied here, not imported, so that file is not touched).

INNER: the L5b program stores every token its emulated network emits at OUT + 4 i; those stores
are read back from the OUTER network's own verified MST frames and compared with the real
network's stream for the target (== the reference VM's).

    python s4_gpu.py --kind fp64 --target imm2 --ckpt /path/ck.pkl --out results/s4_fp64_imm2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import s3_compile as S  # noqa: E402
import s3_run as S3  # noqa: E402
from c4_min.minparam_frames import codec as C, run as R  # noqa: E402
from c4_min.selfsim_l5b import gen  # noqa: E402

F = C.FRAME


def window_prune(c):
    """(copied from frames_selfhost_gpu.py) BatchRunner.prune on a gpu_frames.Cache: keep, per head
    (and per cam key), the rows within `window` positions of the latest one; a hash group holding
    two different cam keys raises."""
    if c.window is None or c.n < 2:
        return 0
    pos, hk = c.pos, c.hk
    n = pos.shape[0]
    if not c.cam:
        keep = pos >= pos.max() - c.window
    else:
        last = torch.ones(n, dtype=torch.bool, device=pos.device)
        last[:-1] = hk[1:] != hk[:-1]
        idx = torch.arange(n, device=pos.device)
        li = torch.where(last, idx, torch.full_like(idx, n))
        li = torch.flip(torch.cummin(torch.flip(li, [0]), 0).values, [0])
        if not bool((c.K[:, c.cam_dims] == c.K[li][:, c.cam_dims]).all()):
            raise AssertionError("cam hash collision in window prune")
        keep = pos >= pos[li] - c.window
    k = int(keep.sum().item())
    if k == n:
        return 0
    c.pos, c.K, c.V, c.hk = pos[keep], c.K[keep], c.V[keep], hk[keep]
    c._grp = None
    return n - k


def make_runner(net, dev, check, unbounded):
    """bounded builds: window prune; unbounded builds: (D)+(Z) eviction and, for capped content
    heads, the CPU evaluator's past-the-cap rule (lookup_capped) -- as frames_selfhost_gpu.py."""
    from c4_min.minparam_frames import gpu_frames2 as G2
    from c4_min.minparam_frames.gpu_frames import SHIFT

    class Runner(G2.GpuFrameRunner2):
        pruned = 0

        def commit_pending(self):
            super().commit_pending()
            if not unbounded:
                seen = set()
                for lc in self.caches:
                    for c in lc or ():
                        if id(c) not in seen:
                            seen.add(id(c))
                            self.pruned += window_prune(c)

        def _lookup(self, c, hd, q, r, cpos, cK, cV):
            if not (c.cam and c.dcap and c.window is not None):
                return G2.GpuFrameRunner2._lookup(self, c, hd, q, r, cpos, cK, cV)
            return lookup_capped(self, c, hd, q, r, cpos, cK, cV, SHIFT)
    return Runner(net, dev=dev, evict=unbounded, check=check)


# (copied from frames_selfhost_gpu.py)
def lookup_capped(self, c, hd, q, r, cpos, cK, cV, SHIFT):
    """gpu_frames._lookup for a capped content head with the CPU evaluator's rule: past
    dcap - window from the latest candidate the window argument does not hold, so every cached
    entry with the key is used (core.Runner._window / batch.BatchRunner._attn)."""
    from c4_min.minparam_frames.gpu_frames import _hash_cols
    memo = self._memo.get(id(c))
    if memo is None:
        spos, sK, sV, shk = c.combined(cpos, cK, cV)
        grp = self._groups(c, spos, shk, cpos.shape[0] == 0) if spos.shape[0] else None
        memo = self._memo[id(c)] = (spos, sK, sV, shk, grp)
    spos, sK, sV, shk, grp = memo
    if spos.shape[0] == 0:
        return None, None
    dev = q.device
    gid, ghash, comp = grp
    qa = q[:, hd["cam_q"]] * hd["qscale"]
    qh = _hash_cols(qa)
    gq = torch.searchsorted(ghash, qh)
    gq_c = gq.clamp(max=ghash.shape[0] - 1)
    hit = ghash[gq_c] == qh
    last = torch.searchsorted(comp, (gq_c << SHIFT) + r, right=True) - 1
    lc = last.clamp(min=0)
    ok = hit & (last >= 0) & (gid[lc] == gq_c)
    okk = ok & (sK[lc][:, c.cam_dims] == qa).all(dim=1)
    if not bool(torch.equal(okk, ok)):
        raise AssertionError("cam hash collision")
    if not bool(ok.any()):
        return None, ok
    last = lc[ok]
    q = q[ok]
    r = r[ok]
    past = (r - spos[last]) > (c.dcap - c.window)
    lo_w = torch.searchsorted(comp, (gid[last] << SHIFT) + (spos[last] - c.window))
    lo_g = torch.searchsorted(comp, gid[last] << SHIFT)
    lo = torch.where(past, lo_g, lo_w)
    W = int((last - lo).max().item()) + 1
    offs = torch.arange(W - 1, -1, -1, device=dev)
    idx = last.unsqueeze(1) - offs.unsqueeze(0)
    idc = idx.clamp(min=0)
    valid = (idx >= lo.unsqueeze(1)) & (idx >= 0) & (gid[idc] == gid[last].unsqueeze(1))
    d = torch.clamp(r.unsqueeze(1) - spos[idc], max=c.dcap)
    logits = torch.einsum("nwd,nd->nw", sK[idc], q) - hd["rho"] * d.to(q.dtype)
    logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
    m = torch.clamp(logits.max(dim=1).values, min=0.0)
    e = torch.exp(logits - m.unsqueeze(1))
    den = torch.exp(-m) + e.sum(dim=1)
    out = torch.einsum("nw,nwd->nd", e / den.unsqueeze(1), sV[idc])
    return out, ok


def unique_caches(G):
    seen, out = set(), []
    for lc in G.caches:
        for c in lc or ():
            if id(c) not in seen:
                seen.add(id(c))
                out.append(c)
    return out


def wait_gpu(dev, need_gib):
    i = torch.device(dev).index
    while True:
        free, _ = torch.cuda.mem_get_info(i)
        if free / 2 ** 30 >= need_gib:
            return free
        print(json.dumps(dict(waiting_for_gpu=dev, free_gib=round(free / 2 ** 30, 1))), flush=True)
        time.sleep(60)


class RefStream:
    """refvm 'tokens' mode through a pipe (uint16 local ids), restartable at a step."""

    def __init__(self, path, skip_steps, drop):
        self.p = subprocess.Popen([S3.REFVM, path, "100000000000", "tokens", str(skip_steps)],
                                  stdout=subprocess.PIPE, bufsize=1 << 22)
        self.buf = np.zeros(0, np.int64)
        self.eof = False
        if drop:
            self.take(drop)

    def peek(self, n):
        while len(self.buf) < n and not self.eof:
            b = self.p.stdout.read(2 * max(n - len(self.buf), 1 << 20))
            if not b:
                self.eof = True
                break
            if len(b) % 2:
                b += self.p.stdout.read(1)
            self.buf = np.concatenate([self.buf, np.frombuffer(b, "<u2").astype(np.int64)])
        return self.buf[:n]

    def take(self, n):
        out = self.peek(n)
        self.buf = self.buf[len(out):]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "fp32u", "fp64u"])
    ap.add_argument("--target", default="imm2")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--chunk", type=int, default=1_050_000)
    ap.add_argument("--prefill-chunk", type=int, default=65_536)
    ap.add_argument("--need-gib", type=float, default=10.0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--progress", type=int, default=50_000_000)
    ap.add_argument("--max-tokens", type=int, default=10 ** 12)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ck-every", type=float, default=1800.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    b = S.build(a.kind, a.target)
    code, expected = b["code"], b["expected"]
    path = f"/tmp/l5b_s4_{a.kind}_{a.target}.bin"
    S3.write_code(code, path)
    chk = S3.refvm_check(code, path, 200000)
    assert chk["equal"], chk
    prompt = [t - C.VBASE for t in C.build_prompt(code)]
    spec, net = R.get_net(a.kind[:4], unbounded=a.kind.endswith("u"))
    fp = spec.fingerprint()
    src_sha = hashlib.sha256(b["src"].encode()).hexdigest()
    print(json.dumps(dict(kind=a.kind, target=a.target, fingerprint=fp[:8], outer_instructions=len(code),
                          outer_prompt_tokens=len(prompt), inner_expected=len(expected),
                          source_sha256=src_sha[:16], refvm_check=chk)), flush=True)
    wait_gpu(a.dev, a.need_gib)
    G = make_runner(net, a.dev, not a.no_check, a.kind.endswith("u"))
    OUT0, NOUT = gen.OUT, len(expected)
    state = dict(n=0, bad=None, H=hashlib.sha256().hexdigest(), last=None, rounds=0, gpu_s=0.0, ref_s=0.0,
                 host_s=0.0, inner={}, wall=0.0, mst=0)
    resumed = None
    if a.ckpt and os.path.exists(a.ckpt):
        with open(a.ckpt, "rb") as f:
            ck = pickle.load(f)
        assert ck["args"] == [a.kind, a.target, fp, src_sha], "checkpoint belongs to a different run"
        for c, d in zip(unique_caches(G), ck["caches"], strict=True):
            c.pos, c.K, c.V, c.hk = (torch.as_tensor(d[k], device=G.dev) for k in ("pos", "K", "V", "hk"))
            c._grp = None
        G.next_pos, G.n, G.pruned = ck["next_pos"], ck["n"], ck["pruned"]
        state.update(ck["state"])
        resumed = dict(tokens=state["n"], wall=state["wall"])
        print(json.dumps(dict(resumed=resumed, cache_rows=G.cache_rows())), flush=True)
    ref = RefStream(path, state["n"] // F, state["n"] % F)
    t0 = time.perf_counter()
    wall0 = state["wall"]
    t_ck = t0

    def save_ck():
        state["wall"] = wall0 + time.perf_counter() - t0
        ck = dict(args=[a.kind, a.target, fp, src_sha],
                  caches=[dict(pos=c.pos.cpu().numpy(), K=c.K.cpu().numpy(), V=c.V.cpu().numpy(),
                               hk=c.hk.cpu().numpy()) for c in unique_caches(G)],
                  next_pos=G.next_pos, n=G.n, pruned=G.pruned, state=state)
        tmp = a.ckpt + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, a.ckpt)

    carry = np.zeros(0, np.int64)            # emitted tokens of an unfinished frame

    def take(new):
        """account verified emitted tokens (local ids): running hash, inner stores at OUT"""
        nonlocal carry
        h = hashlib.sha256(bytes.fromhex(state["H"]) + new.astype("<u2").tobytes())
        state["H"] = h.hexdigest()
        state["n"] += len(new)
        state["last"] = int(new[-1])
        buf = np.concatenate([carry, new])
        k = len(buf) // F
        fr = buf[:k * F].reshape(k, F)
        carry = buf[k * F:]
        if k:
            mst = np.nonzero(fr[:, 25] == C.L_MST)[0]
            if len(mst):
                state["mst"] += len(mst)
                w = lambda o: fr[mst, o] | (fr[mst, o + 1] << 8) | (fr[mst, o + 2] << 16) | (fr[mst, o + 3] << 24)
                ad, va = w(26), w(30)
                sel = (ad >= OUT0) & (ad < OUT0 + 4 * NOUT) & (ad % 4 == 0)
                for aa, vv in zip(ad[sel].tolist(), va[sel].tolist()):
                    state["inner"][(aa - OUT0) // 4] = vv

    if state["n"] == 0 and G.n == 0:
        tp = time.time()
        for i in range(0, len(prompt) - 1, a.prefill_chunk):
            G.feed_chunk(prompt[i:min(i + a.prefill_chunk, len(prompt) - 1)])
        torch.cuda.synchronize(G.dev)
        state["last"] = prompt[-1]
        print(json.dumps(dict(prefill_rows=len(prompt) - 1, prefill_s=round(time.time() - tp, 1),
                              cache_rows=G.cache_rows())), flush=True)
    else:
        assert carry.size == 0 or True
        if state["n"] % F:
            raise SystemExit("checkpoint not at a frame boundary")
    next_prog = (state["n"] // a.progress + 1) * a.progress
    halted = False
    while state["bad"] is None and state["n"] < a.max_tokens:
        tr = time.time()
        d = ref.peek(a.chunk - 1).copy()
        n_em = state["n"]
        state["ref_s"] += time.time() - tr
        if len(d) == 0:
            break
        tg = time.time()
        preds = G.feed_chunk(np.concatenate([[state["last"]], d]).astype(np.int64), commit=False).cpu().numpy()
        mm = np.nonzero(preds[:len(d)] != d)[0]
        if len(mm):
            j = int(mm[0])
            state["bad"] = dict(index=n_em + j, step=(n_em + j) // F, offset=(n_em + j) % F,
                                got=int(preds[j]), expected=int(d[j]))
            break
        G.commit_pending()
        torch.cuda.synchronize(G.dev)
        state["gpu_s"] += time.time() - tg
        th = time.time()
        ref.take(len(d))
        if d[-1] == C.L_HALT:
            new = d
            halted = True
        else:
            # the network's own next token (after the chunk) must equal the reference's next token
            nx = ref.peek(1)
            if len(nx) == 0 or int(nx[0]) != int(preds[len(d)]):
                state["bad"] = dict(index=n_em + len(d), got=int(preds[len(d)]),
                                    expected=int(nx[0]) if len(nx) else None)
                take(d)
                break
            ref.take(1)
            new = np.concatenate([d, preds[len(d):len(d) + 1]])
        take(new)
        state["rounds"] += 1
        state["host_s"] += time.time() - th
        if halted or new[-1] == C.L_HALT:
            halted = True
            break
        if state["n"] >= next_prog:
            next_prog += a.progress
            el = wall0 + time.perf_counter() - t0
            msg = dict(tokens=state["n"], steps=state["n"] // F, s=round(el, 1),
                       tok_per_s=round(state["n"] / max(el, 1e-9)), inner_tokens=len(state["inner"]),
                       cache_rows=G.cache_rows(), pruned=G.pruned, gpu_s=round(state["gpu_s"], 1),
                       ref_s=round(state["ref_s"], 1), host_s=round(state["host_s"], 1))
            print(json.dumps(msg), flush=True)
        if a.ckpt and time.perf_counter() - t_ck > a.ck_every and carry.size == 0:
            save_ck()
            t_ck = time.perf_counter()
            print(json.dumps(dict(checkpoint=state["n"])), flush=True)
    el = wall0 + time.perf_counter() - t0
    inner = [state["inner"].get(i) for i in range(NOUT)]
    n_inner = sum(1 for x in inner if x is not None)
    inner_ok = inner == expected
    exact = state["bad"] is None and halted
    rep = dict(kind=a.kind, target=a.target, target_program=S.TARGETS[a.target], fingerprint=fp,
               evaluator="gpu_frames2.GpuFrameRunner2 (+ window prune)", dev=a.dev,
               gpu_name=torch.cuda.get_device_name(G.dev), check=not a.no_check,
               outer_instructions=len(code), outer_prompt_tokens=len(prompt), source_sha256=src_sha,
               refvm_check=chk, outer_emitted=state["n"], outer_steps=state["n"] // F,
               outer_exact=exact, first_bad=state["bad"], halted=halted,
               stream_sha256_chain=state["H"], inner_expected=len(expected), inner_found=n_inner,
               inner_equal=inner_ok, inner_prompt_tokens=len(b["prompt"]),
               inner_forwards=len(b["prompt"]) + len(expected) - 1,
               seconds=round(el, 1), tok_per_s=round(state["n"] / max(el, 1e-9)), resumed=resumed,
               chunk=a.chunk, rounds=state["rounds"], gpu_s=round(state["gpu_s"], 1),
               ref_s=round(state["ref_s"], 1), host_s=round(state["host_s"], 1),
               cache_rows=G.cache_rows(), pruned=G.pruned, mst_frames=state["mst"],
               peak_gpu_gib=round(torch.cuda.max_memory_allocated(G.dev) / 2 ** 30, 2))
    rep["outer_tokens_per_inner_token"] = round(state["n"] / rep["inner_forwards"])
    rep["seconds_per_inner_token"] = round(el / rep["inner_forwards"], 2)
    rep["pass"] = bool(exact and inner_ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)
    print(("PROOF_RESULT: PROVEN " if rep["pass"] else "PROOF_RESULT: REFUTED ") +
          f"L5b {a.kind} on {a.kind}: target {a.target}, {state['n']:,} outer tokens == reference, "
          f"inner {n_inner}/{len(expected)} tokens == the real network's stream: {inner_ok}; {rep['seconds']} s")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
