"""E1M1 segments on the frame network, from the start or seeded from a mid-run checkpoint.
*[draft — AI-written, pending review]*  docs/FRAMES_E1M1_MOE.md.

A LANE verifies a segment of the E1M1 run: every token the network emits is compared with the
reference stream (doom_frames.Ref + doom_e1m1.E1M1Tool), as in doom_run (chunked verify with the
reference as the draft, eviction on, mid-run input rows at reserved positions).

Checkpoint -> KV-prefix seeding (what a verifier lane starts from).  Given the reference state after
step S (registers, byte memory, tool/host state, input rows delivered so far) and frame S, the lane's
context is, in position order:

  1. the PROGRAM PREFIX: BOS, the 9-token program entries, the data rows -- identical for every lane
     (prefilled once; `--prefix-cache` stores the evaluator state);
  2. the reserved input positions: rows delivered after S go to pin+1+n_input(S)+j as in a run from
     the start (earlier deliveries are memory now, item 3);
  3. MEMORY FRAMES ending just before frame S's position: one ordinary 35-token store frame
     `PC=P0 AX SP BP STK  MST a v  END` per 4-byte-aligned word a whose current value differs from
     what the prefix holds there (data rows, else 0).  The network computes their memory keys
     itself, from the tokens (the byte-memory key of value byte j is a+j; the word is keyed whole
     because the opcode at P0 -- the instruction the previous frame's step row fetched -- is not SC);
  4. a BRIDGE frame with PC = PC(S-1) and no store, so that frame S's own store (if any) is keyed
     with the byte width of the instruction that produced it (SC: one byte);
  5. frame S, at its true position (seed_pos + 1 + 35 S ... ); its END token is the first input of
     the decode.

The host computes no value: it chooses which tokens to feed and at which positions; the memory
frames are copies of the checkpoint's memory, which a lane takes as given (the segment chaining of
the verifier is what makes a checkpoint trusted).  Whether the seeded context is equivalent for
every later read is checked, not assumed: the lane compares every emitted token with the reference.

    python -m c4_min.minparam_frames.e1m1_lanes --kind fp64 --from start --steps 20000 --out x.json
    python -m c4_min.minparam_frames.e1m1_lanes --kind fp64 --from ~/c4_runs/frames_e1m1/refck/step50000000.pkl --steps 20000 --out y.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

from . import codec as C                                  # noqa: E402
from . import doom_e1m1 as E                              # noqa: E402
from . import doom_frames as D                            # noqa: E402
from .batch_u import EvictBatchRunner                     # noqa: E402
from .doom_run import Host, RefStream, build_net          # noqa: E402

F = C.FRAME
STOPS = (C.L_HALT, C.L_TOOL)


def frame_ids(pc, ax, sp, bp, stk, mrow=None):
    return D.frame_local(dict(pc=pc, ax=ax, sp=sp, bp=bp, stk=stk, mrow=mrow))


def prefix_values(prog):
    """byte value the program prefix holds at an address (data rows; else 0)."""
    base, data = C.IN_BASE, prog["data"]

    def f(a):
        i = a - base
        return data[i] if 0 <= i < len(data) else 0
    return f


def memory_words(ref, prog):
    """[(aligned address, word)] whose current bytes differ from the prefix's, except the input
    rows the stubs have already consumed ([BASE, BASE + CUR): Doom's own code never reads the
    input section -- Ref asserts it -- and the stubs read only from BASE + CUR on)."""
    pv = prefix_values(prog)
    out = []
    skip_lo = prog["base"]
    skip_hi = prog["base"] + ref.mem.rw(prog.get("cur", D.CUR_ADDR))
    for k in sorted(ref.mem.pages):
        p = ref.mem.pages[k]
        mv = memoryview(p).cast("I")
        base = k << 16
        lo, hi = C.IN_BASE, C.IN_BASE + len(prog["data"])
        for j, w in enumerate(mv):
            a = base + 4 * j
            if skip_lo <= a and a + 4 <= skip_hi:
                continue
            if lo - 4 < a < hi:
                if any(p[4 * j + t] != pv(a + t) for t in range(4)):
                    out.append((a, w))
            elif w:
                out.append((a, w))
    return out


def memory_words_np(ref, prog, arrays=False):
    """memory_words with numpy (round 5, seeding start-up): the same [(address, word)] list in the same order
    (pages ascending, words ascending; the consumed-input skip; in the data range a word counts if any of its
    bytes differs from the prefix's byte there, elsewhere if it is non-zero).  seed_check.py compares the two
    on every reference checkpoint used."""
    import numpy as np
    data = np.frombuffer(bytes(prog["data"]), np.uint8)
    skip_lo = prog["base"]
    skip_hi = prog["base"] + ref.mem.rw(prog.get("cur", D.CUR_ADDR))
    lo, hi = C.IN_BASE, C.IN_BASE + len(prog["data"])
    outa, outw = [], []
    for k in sorted(ref.mem.pages):
        p = ref.mem.pages[k]
        w = np.frombuffer(bytes(p), np.uint32).astype(np.int64)
        a = (k << 16) + 4 * np.arange(len(w), dtype=np.int64)
        keep = ~((skip_lo <= a) & (a + 4 <= skip_hi))
        ind = (lo - 4 < a) & (a < hi)
        sel = keep & ~ind & (w != 0)
        if ind.any():
            b = np.frombuffer(bytes(p), np.uint8).reshape(-1, 4).astype(np.int64)
            pa = a[:, None] + np.arange(4)[None, :] - C.IN_BASE
            pv = np.where((pa >= 0) & (pa < len(data)), data[np.clip(pa, 0, max(len(data) - 1, 0))] if len(data) else 0, 0)
            sel |= keep & ind & (b != pv).any(axis=1)
        outa.append(a[sel])
        outw.append(w[sel])
    if not outa:
        return [] if not arrays else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    A, W = np.concatenate(outa), np.concatenate(outw)
    if arrays:                       # (round 10, start-up) the same words as two arrays, no Python tuples
        return A, W
    return list(zip(A.tolist(), W.tolist()))


def seed_tokens_np(words, regs):
    """the seed's memory frames as one int64 array: [frame_ids(0, mrow=(a, w), **regs) for (a, w) in words]
    concatenated -- the template frame with the address and value bytes filled in (positions 26-33)"""
    import numpy as np
    t0 = np.asarray(frame_ids(0, mrow=(0, 0), **regs), np.int64)
    if isinstance(words, tuple):     # (round 10) (addresses, words) arrays
        n = len(words[0])
        aw = np.stack([np.asarray(words[0], np.int64), np.asarray(words[1], np.int64)], axis=1) & 0xFFFFFFFF
    else:
        n = len(words)
        aw = np.asarray(words, np.int64).reshape(n, 2) & 0xFFFFFFFF if n else None
    out = np.tile(t0, (n, 1))
    if n:
        for j in range(4):
            out[:, 26 + j] = (aw[:, 0] >> (8 * j)) & 255
            out[:, 30 + j] = (aw[:, 1] >> (8 * j)) & 255
    return out.reshape(-1)


def seed_tokens_dev(words, regs, tail, dev):
    """(round 10, start-up) seed_tokens_np(words, regs) ++ tail as an int16 tensor built on the device: the template
    frame repeated, the address / value bytes (positions 26-33) written from the words (the same token ids)"""
    import numpy as np
    import torch
    t0 = torch.as_tensor(np.asarray(frame_ids(0, mrow=(0, 0), **regs), np.int64)).to(torch.int16).to(dev)
    A = torch.as_tensor(np.asarray(words[0], np.int64) & 0xFFFFFFFF).to(dev)
    W = torch.as_tensor(np.asarray(words[1], np.int64) & 0xFFFFFFFF).to(dev)
    n = int(A.shape[0])
    out = torch.empty(n * 35 + len(tail), dtype=torch.int16, device=dev)
    fr = out[:n * 35].view(n, 35)
    fr.copy_(t0.view(1, 35).expand(n, 35))
    for j in range(4):
        fr[:, 26 + j] = ((A >> (8 * j)) & 255).to(torch.int16)
        fr[:, 30 + j] = ((W >> (8 * j)) & 255).to(torch.int16)
    out[n * 35:] = torch.as_tensor(np.asarray(tail, np.int64)).to(torch.int16).to(dev)
    return out


def make_runner(net, prog, lay, prefix_cache=None, log=print):
    R = EvictBatchRunner(net)
    if prefix_cache and Path(prefix_cache).exists():
        st = pickle.load(open(prefix_cache, "rb"))
        assert st["translation"] == prog["translation_sha256"] and st["fingerprint"] == net.spec.fingerprint()
        R.load(st["runner"])
        log(dict(event="prefix_loaded", rows=R.n, cache=R.cache_rows()))
        return R
    t0 = time.time()
    head = lay["head"]
    for i in range(0, len(head), 4096):
        R.feed_many(head[i:i + 4096])
        R.commit()
        if (i // 4096) % 400 == 0:
            log(dict(event="prefill", rows=i, of=len(head), s=round(time.time() - t0, 1)))
    log(dict(event="prefix_done", rows=R.n, s=round(time.time() - t0, 1), cache=R.cache_rows(),
             by_role=R.cache_by_role()))
    if prefix_cache:
        tmp = Path(str(prefix_cache) + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(dict(runner=R.state(), translation=prog["translation_sha256"],
                             fingerprint=net.spec.fingerprint()), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, prefix_cache)
    return R


def run_lane(kind, ckpt, steps, out, prefix_cache=None, img=None, compact=False, planar=False,
             chunk=35 * 32, moe=False, log_every=60.0):
    out = Path(out)
    logf = out.with_suffix(".log.jsonl")

    def log(m):
        line = json.dumps(m)
        print(line, flush=True)
        with open(logf, "a") as fh:
            fh.write(line + "\n")

    prog = E.load_program(img, expect_sha=None, compact=compact) if img else E.load_program(compact=compact)
    spec, net = build_net(kind, moe=moe)
    lay = D.prompt_layout(prog)
    pin = D.entry_len_rows(prog)
    wad = E.read_wad()
    ref = E.make_ref(prog, wad)
    ref.tool.planar = planar
    t_all = time.time()
    R = make_runner(net, prog, lay, prefix_cache, log)
    rows_prefix = R.n
    host_tool = E.E1M1Tool(wad)
    host_tool.slot, host_tool.planar = ref.tool.slot, planar
    host = Host(prog, host_tool)
    seed_info = {}
    t_seed = time.time()
    if ckpt in (None, "start"):
        R.next_pos = lay["seed_pos"]
        R.feed_many(lay["seed"][:-1])
        R.commit()
        last = lay["seed"][-1]
        S0 = 0
    else:
        st = pickle.load(open(ckpt, "rb"))
        ref.load(st["ref"])
        # advance to a plain frame S (no I/O event) and keep frame S and PC(S-1)
        while True:
            pc_prev = ref.pc
            f, ev = ref.step()
            if ev is None:
                break
        S0 = ref.steps
        words = memory_words(ref, prog)
        P0 = 0
        assert prog["code"][P0].op != D.SC
        regs = dict(ax=ref.ax, sp=ref.sp, bp=ref.bp, stk=ref.mem.rw(ref.sp))
        last_pos = lay["seed_pos"] + 36 + F * (S0 - 1)            # frame S token 0
        n_pre = F * (len(words) + 1)
        assert last_pos - n_pre > lay["seed_pos"] + 35, "checkpoint too early to seed"
        R.next_pos = last_pos - n_pre
        toks = []
        for a, w in words:
            toks += frame_ids(P0, mrow=(a, w), **regs)
        toks += frame_ids(pc_prev, **regs)                         # bridge, no store
        for i in range(0, len(toks), 4096):
            R.feed_many(toks[i:i + 4096])
            R.commit()
        assert R.next_pos == last_pos
        R.feed_many(f[:-1])
        R.commit()
        last = f[-1]
        # the host's copy: the checkpoint memory, the tool state, the next request's input index
        host.mem.pages = {k: bytearray(p) for k, p in ref.mem.pages.items()}
        host.n_input = ref.n_input
        host.tool.load(ref.tool.state())
        host.stdout = host.tool.stdout       # load() replaces the tool's stdout buffer: re-link
        host.prev_pc = ref.pc
        seed_info = dict(memory_frames=len(words), seed_tokens=len(toks) + F,
                         memory_bytes_live=sum(1 for a, w in words for t in range(4) if (w >> 8 * t) & 255))
    seed_s = round(time.time() - t_seed, 1)
    stream = RefStream(ref)
    log(dict(event="seeded", start_step=S0, seed_s=seed_s, **seed_info, cache=R.cache_rows(),
             by_role=R.cache_by_role()))
    emittable = set(int(t) for t in net.out_ids)
    n_em, bad, cur, reqs, gap_rows = 0, None, chunk, 0, 0
    goal = F * steps
    t0 = last_log = time.time()
    hh = hashlib.sha256()
    while n_em < goal and bad is None:
        base = R.n
        d = stream(n_em, cur - 1)
        for i, t in enumerate(d):
            if t in STOPS or t not in emittable:
                d = d[:i]
                break
        preds = R.feed_many([last] + d).tolist()
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        R.truncate(base + j + 1)
        R.commit()
        cur = min(2 * cur, chunk) if j == len(d) else max(2, min(cur, 2 * j + 2) // 2)
        req = None
        for t in new:
            exp = stream.tok(n_em)
            if t != exp:
                bad = dict(index=n_em, step=S0 + n_em // F, offset=n_em % F, got=t, expected=exp)
                break
            hh.update(t.to_bytes(2, "little"))
            n_em += 1
            r = host.token(t)
            if t == C.L_HALT:
                bad = dict(halted=True)
                break
            if r is not None:
                req = r
        last = new[-1]
        if bad is None and req is not None:
            _, op, imm, sp = req
            add = host.tool.handle(op, imm, sp, host.mem)
            want = stream.events.get(n_em - 1)
            if want is None or bytes(want) != bytes(add):
                bad = dict(index=n_em - 1, kind="tool_result", op=op)
                break
            i0 = host.n_input
            assert i0 + len(add) <= len(prog["data"]) + lay["gap_len"], "input reservation exhausted"
            for j0 in range(0, len(add), 4096):
                seg = add[j0:j0 + 4096]
                R.feed_gap([C.L_IS0 + b for b in seg], [pin + 1 + i0 + j0 + k for k in range(len(seg))])
            for k, b in enumerate(add):
                host.mem.wb(C.STDIN_BASE + i0 + k, b)
            host.n_input += len(add)
            reqs += 1
            gap_rows += len(add)
        stream.drop(n_em)
        if time.time() - last_log >= log_every:
            last_log = time.time()
            log(dict(event="progress", tokens=n_em, steps=n_em // F, tok_per_s=round(n_em / (last_log - t0), 1),
                     cache=R.cache_rows(), by_role=R.cache_by_role(), requests=reqs))
    wall = time.time() - t0
    res = dict(event="end", kind=kind, moe=moe, fingerprint=spec.fingerprint()[:16],
               translation_sha256=prog["translation_sha256"], image_sha256=prog["image"]["sha256"],
               compact=compact, start=("start" if ckpt in (None, "start") else str(ckpt)),
               start_step=S0, steps_checked=n_em // F, tokens_checked=n_em, exact=bad is None,
               first_bad=bad, requests=reqs, input_rows=gap_rows, prefix_rows=rows_prefix,
               seed=seed_info, seed_s=seed_s, decode_s=round(wall, 1), tok_per_s=round(n_em / max(wall, 1e-9), 1),
               cache_rows=R.cache_rows(), cache_by_role=R.cache_by_role(), dominated=R.n_dom,
               token_sha256=hh.hexdigest(), frames_seen=len(host.tool.frames),
               total_s=round(time.time() - t_all, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    log(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32", "mixed"), default="fp64")
    ap.add_argument("--from", dest="ckpt", default="start")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix-cache", default=None)
    ap.add_argument("--img", type=Path, default=None)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--planar", action="store_true")
    ap.add_argument("--moe", action="store_true")
    a = ap.parse_args()
    r = run_lane(a.kind, a.ckpt, a.steps, a.out, a.prefix_cache, a.img, a.compact, a.planar, moe=a.moe)
    raise SystemExit(0 if r["exact"] else 1)


if __name__ == "__main__":
    main()
