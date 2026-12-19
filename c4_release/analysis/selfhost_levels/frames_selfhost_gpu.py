#!/usr/bin/env python3
"""Self-host levels on the 35-byte FRAME networks, verified on the GPU (teacher-forced long chunks).
*[draft — AI-written, pending review]*  docs/SELFHOST_LEVELS.md section "Frames self-host on the GPU".

Same run as frames_selfhost.py (the CPU driver): prompt = the selfhost_io layout (compiler linked by
io05b_link.compile_io, neural mode, its data rows, the C source as stdin rows + EOF, SEED, seed
frame); the reference stream (io05b_oracle.Machine, stepped lazily) is the draft; every emitted
token is the network's own argmax given the emitted prefix and is compared with the reference;
the listing is parsed from the NETWORK's stdout and compared with compiler32.  Same stream hash
(sha256 chain over 2^20-token blocks of u32le global ids) as the CPU driver.

The evaluator is gpu_frames2.GpuFrameRunner2 (docs/DOOM_REAL_VERIFY.md): one causal chunk of up
to --chunk rows per pass (the draft is the reference), the cache is the verifier's own accepted
state.  A chunk with a mismatch is a FAIL (the draft is the reference), so no rollback is needed.

Cache policy, mirroring the CPU driver's BatchRunner:
  * bounded builds: no (D)/(Z) eviction; the window prune of BatchRunner.prune (a support row
    older than the latest row of the same head [and cam key] minus 800/rho - 1 positions is
    never inside a later query's window) -- `WindowCache`;
  * unbounded builds (--unbounded): (D) + (Z) (FRAMES_UNBOUNDED_EVICTION.md, as the Doom GPU
    runs) and, for capped content heads, the CPU evaluator's past-the-cap rule (no window once
    the query is more than dcap - window past the latest candidate).

    python analysis/selfhost_levels/frames_selfhost_gpu.py --kind fp64 --src oneliner --tag gpu
    python analysis/selfhost_levels/frames_selfhost_gpu.py --kind fp64 --src self --ckpt CK --tag gpu
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "hf_release/c4-vm-minflop"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

HBLOCK = 1 << 20


# --------------------------------------------------------------------------- reference
class Ref:
    """io05b_oracle.Machine stepped lazily; tokens kept in a numpy buffer (global ids)."""

    def __init__(self, O, IO, code, inp):
        self.O, self.IO = O, IO
        self.m = O.Machine(code, "neural", inp)
        self.buf = np.zeros(0, np.int64)
        self.base, self.done, self.steps, self.event = 0, False, 0, None
        self.time = 0.0

    def state(self):
        return dict(m=self.m, buf=self.buf, base=self.base, done=self.done, steps=self.steps,
                    event=self.event)

    def load(self, st):
        self.__dict__.update(st)

    def ensure(self, upto):
        if self.done or self.base + len(self.buf) >= upto:
            return
        t0 = time.time()
        O, IO = self.O, self.IO
        need = upto - self.base - len(self.buf)
        out = []
        n = 0
        while n < need:
            st = self.m.step()
            self.steps += 1
            ft = O.frame_tokens(st)
            out.extend(ft)
            n += len(ft)
            if st["halt"]:
                out.append(IO.EP.T_HALT)
                self.done = True
                break
            if st["event"] and st["event"][0] == "request":
                self.event = "request"          # neural stdin is fully in the prompt:
                self.done = True               # a request is not expected; stop there
                break
        self.buf = np.concatenate([self.buf, np.asarray(out, np.int64)])
        self.time += time.time() - t0

    def get(self, p, n):
        """global ids of emitted positions p .. p+n-1 (fewer at the end of the stream)"""
        self.ensure(p + n)
        i = p - self.base
        return self.buf[i:i + n]

    def drop_before(self, p):
        k = p - self.base
        if k > 1 << 20:
            self.buf = self.buf[k:]
            self.base = p

    def total(self):
        return self.base + len(self.buf)


# --------------------------------------------------------------------------- caches
def window_prune(c):
    """BatchRunner.prune on a gpu_frames.Cache (bounded builds): keep, per head (and, for content
    heads, per cam key), the rows within `window` positions of the latest one.  A hash group that
    holds two different cam keys raises (never silently merged)."""
    if c.window is None or c.n < 2:
        return 0
    pos, hk = c.pos, c.hk
    n = pos.shape[0]
    if not c.cam:
        keep = pos >= pos.max() - c.window
    else:
        # entries are sorted by (hash, position): the group's latest is its last entry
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


def make_runner(net, dev, unbounded, check):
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


def lookup_capped(self, c, hd, q, r, cpos, cK, cV, SHIFT=None):
    """the shared, int64-safe implementation (gpu_frames.lookup_capped; docs/HORIZONS.md §3)"""
    from c4_min.minparam_frames.gpu_frames import lookup_capped as L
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
        dv = G.dev
        c.pos, c.K, c.V, c.hk = (torch.as_tensor(d[k], device=dv) for k in ("pos", "K", "V", "hk"))
        c._grp = None


def wait_gpu(dev, need_gib):
    i = torch.device(dev).index
    while True:
        free, _ = torch.cuda.mem_get_info(i)
        if free / 2 ** 30 >= need_gib:
            return free
        print(json.dumps(dict(waiting_for_gpu=dev, free_gib=round(free / 2 ** 30, 1))), flush=True)
        time.sleep(60)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed-plan"],
                    help="mixed-plan = llmvm-mixed with the fp32-designated cells in float32 (LLMVM_MIXED.md §5.5)")
    ap.add_argument("--src", default="oneliner")
    ap.add_argument("--nul", action="store_true")
    ap.add_argument("--unbounded", action="store_true")
    ap.add_argument("--start-pos", type=int, default=0)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--chunk", type=int, default=350_000)
    ap.add_argument("--prefill-chunk", type=int, default=65_536)
    ap.add_argument("--need-gib", type=float, default=8.0)
    ap.add_argument("--no-check", action="store_true", help="GpuFrameRunner2 check=False (faster)")
    ap.add_argument("--progress", type=int, default=10_000_000)
    ap.add_argument("--max-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--tag", default="gpu")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ck-every", type=float, default=1800.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--libc-printf", action="store_true",
                    help="neural libc text with printf(c) for the compiler32-only alias __c4_prtf(c)")
    ap.add_argument("--libc-c4", action="store_true",
                    help="libc with every immediate in c4's signed 24-bit range (new C0; implies the printf variant)")
    ap.add_argument("--compiler-from", default=None,
                    help="L3a: run the machine-made C1 (listing in this selfio L2 result json)")
    ap.add_argument("--hostfree", action="store_true",
                    help="host-link-free compiler (selfhost_hostfree.c, SELFHOST_LEVELS §12): the compiler is a "
                         "listing decoded by the c4 loader only (seed = compiler32's compile; --compiler-from = a "
                         "machine-made listing from a --hostfree --src selfhf result); no symbol table, no site "
                         "rewriting, no data-length patch.  --src selfhf = the compiler's own source")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from c4_min import io05b_link as LK, io05b_oracle as O
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.io_gate import get_io_net, STOP
    from c4_min.minparam_frames.selfhost_io import build_prompt_any, SRCS, COMPILER
    from c4vm_minflop import compiler32 as C32, api as PKG
    VB = C.VBASE

    libc_variant = None
    if a.libc_printf:
        # the neural libc's raw output primitive __c4_prtf(c) is a compiler32-only alias; the original
        # compiler (C0) does not know it and compiles a call to address 0.  printf(c) is the standard
        # c4 builtin with the same code (PSH; PRTF; ADJ 1).  Checked below: the LINKED compiler is
        # instruction-for-instruction the default one, so prompt, reference and C0 are unchanged.
        lk_default = LK.compile_io(Path(COMPILER).read_text(), "neural")
        _ls = LK.libc_source
        LK.libc_source = lambda m, u: _ls(m, u).replace("__c4_prtf(", "printf(")
        lk_var = LK.compile_io(Path(COMPILER).read_text(), "neural")
        assert [(i.op, i.imm) for i in lk_var["code"]] == [(i.op, i.imm) for i in lk_default["code"]] \
            and lk_var["data"] == lk_default["data"], "libc variant changes the linked compiler"
        libc_variant = "printf(c) for __c4_prtf(c); linked compiler identical to the default"
    if a.libc_c4:
        # c4's code word is op | imm << 8 in 32 bits: immediates outside the signed 24-bit range do not
        # survive a listing (api.py decodes imm as signed 24-bit).  The neural libc's large constants
        # are written as shifts (computed at run time) and the link placeholder gets a 23-bit value.
        # This CHANGES the linked compiler C0 (a new seed); the selfio L2 run is its gate.
        LK.DLEN_MAGIC = 0x5DA7A0
        _ls2 = LK._compile
        subs = (("__c4_prtf(", "printf("), ("0x7E1DA7A0", "0x5DA7A0"), ("0xE00000", "(7 << 21)"),
                ("0xC00000", "(3 << 22)"), ("0xD00000", "(13 << 20)"), ("2147483647", "((1 << 31) - 1)"))

        def _c4src(s_):
            for x_, y_ in subs:
                s_ = s_.replace(x_, y_)
            return _ls2(s_)
        LK._compile = _c4src
        libc_variant = "c4-24bit libc: " + "; ".join(f"{x_} -> {y_}" for x_, y_ in subs)
    hostfree = None
    if a.hostfree:
        # SELFHOST_LEVELS §12: the compiler needs no link step.  It is a listing (code words + data bytes)
        # decoded by the c4 loader (signed 24-bit imm, abi.tag_syscalls); data bytes are T_IB rows.
        from c4_min.minparam_frames import selfhost_hostfree as HF
        assert not (a.libc_printf or a.libc_c4)
        assert HF.SOURCE.read_text() == HF.source(), "selfhost_hostfree.c is stale"
        if a.compiler_from:
            c1 = json.loads(Path(a.compiler_from).read_text())
            assert c1["pass"] and c1["src"] == "selfhf" and c1.get("hostfree"), \
                "the compiler must come from a passing --hostfree --src selfhf run"
            mw, md = c1["listing"]["code"], c1["listing"]["data"]
            origin = dict(compiler_from=a.compiler_from, generation=c1["hostfree"]["generation"] + 1,
                          parent_listing_sha=c1["listing_sha"])
        else:
            mw, md = HF.seed()
            origin = dict(compiler_from="seed: compiler32.compile_c(selfhost_hostfree.c, link_stdlib=False)",
                          generation=0)
        code_c, dtok = HF.load_listing(mw, md)
        lk = dict(code=code_c, input_tokens=dtok)
        hostfree = dict(origin, source=str(HF.SOURCE.relative_to(ROOT)),
                        source_sha256=hashlib.sha256(HF.SOURCE.read_bytes()).hexdigest(),
                        compiler_words=len(mw), compiler_data=len(md),
                        compiler_listing_sha=hashlib.sha256(json.dumps([list(mw), list(md)]).encode()).hexdigest(),
                        host_roles="c4 loader (signed-24 imm decode, abi.tag_syscalls), data bytes as T_IB rows, "
                                   "source bytes as T_IS rows + T_IEOF, prompt building, token routing")
        print(json.dumps(dict(hostfree=hostfree)), flush=True)
        link_assist = None
        if a.src == "selfhf":
            src, want_exit = HF.source(), None
            host_src = src
            stdin = src.encode()
        else:
            src, want_exit = SRCS[a.src]
            host_src = PKG.link_stdlib(src)
            stdin = host_src.encode()
    else:
        # the exact text io05b_link compiles for the compiler (compiler + neural libc + memory.c4)
        seen_src = []
        _orig_compile = LK._compile

        def _cap(s):
            if a.libc_c4:
                for x_, y_ in subs:
                    s = s.replace(x_, y_)
            seen_src.append(s)
            return _orig_compile(s)
        LK._compile = _cap
        lk = LK.compile_io(Path(COMPILER).read_text(), "neural")
        LK._compile = _orig_compile
        io_src = seen_src[0]
        io_src_full = io_src
        if True:
            if C32._source_calls_any(io_src_full, C32.STDLIB_SYMBOLS):
                io_src_full += "\n" + (Path(C32.__file__).parent / "stdlib" / "memory.c4").read_text()
        link_assist = None
        if a.compiler_from:
            # L3a: the compiler that runs is C1 = the listing a machine printed (words + data); the link step
            # (syscall sites -> neural libc) takes ONLY the symbol table from compiler32 (host assist)
            c1 = json.loads(Path(a.compiler_from).read_text())
            assert c1["pass"] and c1["src"] == "selfio", "C1 must come from a passing selfio L2 run"
            mw, md = c1["listing"]["code"], c1["listing"]["data"]

            def s24(w):
                w &= 0xFFFFFFFF
                imm = (w >> 8) & 0xFFFFFF
                imm = imm - (1 << 24) if imm & 0x800000 else imm
                return (imm << 8) | (w & 255)

            def _machine(s):
                hw_, hd_, comp_ = _orig_compile(s)
                return [s24(w) for w in mw], list(md), comp_
            LK._compile = _machine
            lk1 = LK.compile_io(Path(COMPILER).read_text(), "neural")
            LK._compile = _orig_compile
            diff_ix = [i for i, (x_, y_) in enumerate(zip(lk1["code"], lk["code"])) if (x_.op, x_.imm) != (y_.op, y_.imm)]
            link_assist = dict(c1_from=a.compiler_from, c1_words=len(mw), c1_data=len(md),
                               imm_decode="signed 24-bit (api.py)", linked_c1_vs_c0_differ_at=diff_ix[:20],
                               differing=[(i, (lk1["code"][i].op, lk1["code"][i].imm), (lk["code"][i].op, lk["code"][i].imm)) for i in diff_ix[:20]],
                               symbols_from="compiler32 (function addresses of the same source)",
                               linked_c1_equals_linked_c0=[(i.op, i.imm) for i in lk1["code"]] ==
                               [(i.op, i.imm) for i in lk["code"]] and lk1["data"] == lk["data"])
            print(json.dumps(dict(link_assist=link_assist)), flush=True)
            lk = lk1
        if a.src == "self":
            src, want_exit = PKG.link_stdlib(Path(COMPILER).read_text()), None
            host_src = src
        elif a.src == "selfio":
            # L2 on the exact compile_io source: its listing can be linked for the frames (L3a)
            src, want_exit = io_src_full, None
            host_src = src
        else:
            src, want_exit = SRCS[a.src]
            host_src = PKG.link_stdlib(src)
        stdin = PKG.link_stdlib(src).encode() if a.src not in ("self", "selfio") else src.encode()
    if a.nul:
        stdin += b"\0"
    inp = lk["input_tokens"] + LK.stdin_tokens(stdin, eof=True)
    spec, net = get_io_net(a.kind, "neural", a.unbounded)
    assert a.start_pos == 0 or (a.unbounded and a.start_pos % (1 << 22) == 0), a.start_pos
    prompt = build_prompt_any(lk["code"], inp)
    fp = spec.fingerprint()
    print(json.dumps(dict(kind=a.kind, src=a.src, fingerprint=fp[:8], prompt_tokens=len(prompt),
                          input_rows=len(inp), compiler_instructions=len(lk["code"]))), flush=True)

    ref = Ref(O, IO, lk["code"], inp)
    wait_gpu(a.dev, a.need_gib)
    t_build = time.time()
    G = make_runner(net, a.dev, a.unbounded, not a.no_check)
    print(json.dumps(dict(runner_built_s=round(time.time() - t_build, 1), nnz=G.nnz)), flush=True)
    stops_local = np.asarray([t - VB for t in STOP], np.int64)
    emittable = np.zeros(int(max(net.out_ids.max(), len(net.E))) + 1, bool)
    emittable[np.asarray(net.out_ids)] = True
    is_stop = np.zeros_like(emittable)
    is_stop[stops_local] = True

    state = dict(n=0, bad=None, H=b"", hb=b"", out=bytearray(), prev_think=False, last=None,
                 rounds=0, gpu_s=0.0, ref_s=0.0, host_s=0.0)
    prior = 0.0
    resumed = None
    if a.ckpt and os.path.exists(a.ckpt):
        with open(a.ckpt, "rb") as f:
            ck = pickle.load(f)
        assert ck["args"] == [a.kind, a.src, a.nul, fp, len(prompt), a.start_pos, a.unbounded, a.libc_printf, a.libc_c4,
                              a.hostfree, a.compiler_from], \
            "checkpoint belongs to a different run"
        load_caches(G, ck["caches"])
        G.next_pos, G.n, G.pruned = ck["next_pos"], ck["n"], ck["pruned"]
        ref.load(ck["ref"])
        state.update(ck["state"])
        prior = ck["wall"]
        resumed = dict(tokens=state["n"], wall=prior)
        print(json.dumps(dict(resumed=resumed, cache_rows=G.cache_rows())), flush=True)
    t0 = time.perf_counter()
    t_ck = t0

    def save_ck():
        ck = dict(args=[a.kind, a.src, a.nul, fp, len(prompt), a.start_pos, a.unbounded, a.libc_printf, a.libc_c4,
                        a.hostfree, a.compiler_from],
                  caches=save_caches(G), next_pos=G.next_pos, n=G.n, pruned=G.pruned,
                  ref=ref.state(), state=state, wall=prior + time.perf_counter() - t0)
        tmp = a.ckpt + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, a.ckpt)

    RESULTS.mkdir(exist_ok=True)
    log = open(RESULTS / f"frames_{a.kind}_{a.src}_{a.tag}.log", "a", buffering=1)
    T_THINK_END = IO.T_THINK_END

    def take(new_local):
        """account emitted tokens (local ids): hash, stdout, counters"""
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
    else:
        assert G.n == len(prompt) + state["n"] - 1, (G.n, len(prompt), state["n"])
    halted = False
    while state["bad"] is None and state["n"] < a.max_tokens:
        tr = time.time()
        n_em = state["n"]
        d = ref.get(n_em, a.chunk - 1) - VB
        bad_tok = np.nonzero(~emittable[np.clip(d, 0, len(emittable) - 1)] | is_stop[np.clip(d, 0, len(emittable) - 1)])[0]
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
            state["bad"] = dict(index=n_em + j, step=(n_em + j) // C.FRAME, offset=(n_em + j) % C.FRAME,
                                got=int(preds[j]) + VB, expected=int(d[j]) + VB)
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
            msg = dict(tokens=state["n"], steps=state["n"] // C.FRAME, s=round(el, 1),
                       tok_per_s=round(state["n"] / el), bad=state["bad"], cache_rows=G.cache_rows(),
                       pruned=G.pruned, gpu_s=round(state["gpu_s"], 1), ref_s=round(state["ref_s"], 1),
                       host_s=round(state["host_s"], 1), ref_steps=ref.steps)
            print(json.dumps(msg), flush=True)
            log.write(json.dumps(msg) + "\n")
        if a.ckpt and time.perf_counter() - t_ck > a.ck_every:
            save_ck()
            t_ck = time.perf_counter()
            log.write(json.dumps(dict(checkpoint=state["n"], file=a.ckpt)) + "\n")
    t1 = time.perf_counter()
    ref.ensure(state["n"] + 1)
    exact = state["bad"] is None and ref.done and state["n"] == ref.total()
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
    strip = lambda d_: list(d_)[:max([i + 1 for i, b in enumerate(d_) if b] or [0])]  # noqa: E731
    data_eq_strip = strip(data) == strip([int(b) for b in (hd or [])])
    el = t1 - t0 + prior
    rep = dict(kind=a.kind, src=a.src, nul=a.nul, fingerprint=fp, unbounded=a.unbounded,
               start_pos=a.start_pos, evaluator="gpu_frames2.GpuFrameRunner2", dev=a.dev,
               gpu_name=torch.cuda.get_device_name(G.dev), check=not a.no_check,
               compiler_instructions=len(lk["code"]), prompt_tokens=len(prompt),
               input_rows=len(inp), emitted=state["n"], reference_steps=ref.steps,
               ref_event=ref.event, exact=exact, first_bad=state["bad"],
               stream_sha256_chain1M_u32le=hashlib.sha256(
                   state["H"] + hashlib.sha256(state["hb"]).digest()).hexdigest(),
               words=len(words), data=len(data),
               code_equal_host=code_eq, data_equal_host=data_eq,
               data_equal_host_mod_trailing_zeros=data_eq_strip,
               listing_sha=hashlib.sha256(json.dumps([words, data]).encode()).hexdigest(),
               seconds=round(el, 1), tok_per_s=round(state["n"] / max(1e-9, el)), resumed=resumed,
               chunk=a.chunk, rounds=state["rounds"], gpu_s=round(state["gpu_s"], 1),
               ref_s=round(state["ref_s"], 1), host_s=round(state["host_s"], 1),
               cache_rows=G.cache_rows(), pruned=G.pruned,
               peak_gpu_gib=round(torch.cuda.max_memory_allocated(G.dev) / 2 ** 30, 2))
    rep["link_assist"] = link_assist
    rep["libc_variant"] = libc_variant
    if hostfree is not None:
        hostfree["listing_equals_compiler_run"] = (rep["listing_sha"] == hostfree["compiler_listing_sha"]
                                                   if a.src == "selfhf" else None)
    rep["hostfree"] = hostfree
    phase2_ok = True
    if want_exit is not None and code_eq:
        from c4vm_minflop import abi as ABI
        from c4_min.minparam_frames.selfhost_io import run_frames
        from c4_min.minparam_frames.io_gate import FrameEngine
        if hostfree is not None:
            code2, dt2 = HF.load_listing(words, data)
        else:
            code2 = ABI.tag_syscalls([w & 255 for w in words], [w >> 8 for w in words], len(words))
            dt2 = [IO.T_IB(b) for b in data]
        ref2 = O.run(code2, "neural", dt2, None, max_steps=1_000_000)
        run2 = run_frames(FrameEngine(a.kind, "neural", unbounded=a.unbounded, evict=a.unbounded), code2,
                          "neural", dt2, len(ref2["tokens"]) + 70)
        ex2 = run2["emitted"] == ref2["tokens"]
        rep["phase2"] = dict(tokens=len(ref2["tokens"]), exact=ex2, exit=ref2["exit"], expected_exit=want_exit,
                             evaluator="core.Runner (CPU, plain one-token loop)")
        phase2_ok = ex2 and ref2["exit"] == want_exit
    if a.src in ("self", "selfio", "selfhf"):
        rep["listing"] = dict(code=words, data=data)
    ok = exact and code_eq and (data_eq or (a.nul and data_eq_strip)) and phase2_ok
    rep["pass"] = ok
    (RESULTS / f"frames_{a.kind}_{a.src}_{a.tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "listing"}), flush=True)
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"frames {a.kind} self-host {a.src} on GPU: {state['n']:,} tokens == reference "
          f"({ref.steps:,} steps) exact {exact}; stream {rep['stream_sha256_chain1M_u32le'][:16]}; "
          f"listing == compiler32 (code {code_eq}, data {data_eq}, {len(words)} words); "
          f"phase2 {rep.get('phase2')}; {rep['seconds']} s, {rep['tok_per_s']} tok/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
