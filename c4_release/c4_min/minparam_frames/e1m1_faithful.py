"""E1M1 on the 35-byte frame networks with the FAITHFUL program image (docs/DOOM_PORT_FIDELITY.md:
analysis/doom_fidelity/doom_fidelity.c4img, sha256 b0737433..., frames == native linuxdoom-1.10).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md

Wiring is the old image's (doom_e1m1): doom_frames.prepare (ABI translation + result stubs,
cursor word 0xBFFFFC), E1M1Tool (keyboard host rule of doom_rt keys mode, fd-0 READ as a tool
request, frame lines hashed from the host's own stdout).  The keyboard batches come from the
fidelity agent's key files (results/keys_*.bin: repeated (u32 batch, u32 len, bytes); a missing
batch is ff 00, as refvm_dump's KeyHost).  The scripted file equals doom_e1m1.batch_for_frame.

    reference:  python -m c4_min.minparam_frames.e1m1_faithful ref --frames 26 --keys script --out X.json --ckpt-dir D
    GPU:        python -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp64 --ckpt D/frame00_read.pkl --out DIR --frames 26
"""
from __future__ import annotations

import os as _os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_k, "4")
import argparse
import hashlib
import json
import os
import pickle
import struct
import time
from pathlib import Path

import numpy as np

from . import codec as C
from . import doom_e1m1 as E
from . import doom_frames as D
from .frref import FastRef, FastStream

ROOT = Path(__file__).resolve().parents[2]
FID = ROOT / "analysis" / "doom_fidelity"
FID_IMG = FID / "doom_fidelity.c4img"
FID_SHA = "b0737433e832fcfd469412374dfcc4fb2c6e27d6105cd75b2e941fc85560b43a"
F = C.FRAME
_PREFIX_MEMO = {}
_PROG_MEMO = {}
_GPU_PREFIX = {}            # (round 10, persistent workers) the runner's caches right after the prefix load, on the device


def load_keys(name):
    if isinstance(name, str) and name.startswith("live:"):      # (wave 15) live keys: the session's committed log, batch by batch
        from .live_play import LiveBatches
        return LiveBatches(name[5:])
    p = Path(name)
    if not p.exists():
        p = FID / "results" / f"keys_{name}.bin"
    b = p.read_bytes()
    i, d = 0, {}
    while i < len(b):
        k, n = struct.unpack_from("<II", b, i)
        i += 8
        d[k] = bytes(b[i:i + n])
        i += n
    return lambda k: d.get(k, b"\xff\x00")


def script_ref_frames():
    r = json.loads((FID / "results" / "fidelity_script26_ref.json").read_text())
    return {int(f["k"]): f["sha256"] for f in r["frames"]}


def load_program(img=FID_IMG, expect=FID_SHA, compact=False):
    return E.load_program(Path(img), expect_sha=expect, compact=compact)


def make_tool(keys="script", planar=False, wad=None):
    t = E.E1M1Tool(wad if wad is not None else E.read_wad(), script=load_keys(keys))
    t.planar = planar
    return t


def save_state(path: Path, st, extra):
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(ref=st, **extra), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


# ------------------------------------------------------------------ reference (native, fast)
def reference(frames=26, keys="script", img=FID_IMG, expect=FID_SHA, compact=False, planar=False,
              want=None, ckpt_dir=None, ckpt_frames=(0,), log=print, stop_on_mismatch=True):
    """Frame reference on FastRef: per-frame sha256 (vs `want`), steps per frame, input rows,
    the opcode-free counters, and Ref.state() checkpoints at the fd-0 read that detects frame k."""
    prog = load_program(img, expect, compact)
    tool = make_tool(keys, planar)
    fr = FastRef(prog, tool)
    out_buf = np.empty(35 * (1 << 20) + 1, np.uint16)
    rec, reads = [], []
    t0 = time.time()
    nf = 0
    n_req = 0
    bad = None
    while len(tool.frames) < frames:
        toks, evs, halted = fr.run(1 << 20, out_buf)
        if halted:
            raise SystemExit("E1M1 halted")
        for _, add in evs:
            n_req += 1
        while nf < len(tool.frames):
            sha = tool.frames[nf]
            eq = None if want is None else want.get(nf) == sha
            rec.append(dict(frame=nf, sha256=sha, equal=eq, detected_at_step=fr.steps, n_input=fr.n_input))
            log(json.dumps(rec[-1]))
            if ckpt_dir is not None and nf in ckpt_frames:
                save_state(Path(ckpt_dir) / f"frame{nf:02d}_read.pkl", fr.state(),
                           dict(label=f"frame {nf} (at the fd-0 read that detected it)", frame=nf,
                                image_sha256=prog["image"]["sha256"], compact=compact, planar=planar, keys=str(keys),
                                translation_sha256=prog["translation_sha256"]))
            if eq is False and bad is None:
                bad = nf
            nf += 1
        if bad is not None and stop_on_mismatch:
            break
    per = [dict(frame=r["frame"], steps=r["detected_at_step"] - p["detected_at_step"],
                tokens=F * (r["detected_at_step"] - p["detected_at_step"]),
                input_rows=r["n_input"] - p["n_input"]) for p, r in zip(rec, rec[1:])]
    return dict(program=dict(image_sha256=prog["image"]["sha256"], n_code=prog["n_doom"], compact=compact,
                             planar=planar, translated=len(prog["code"]),
                             translation_sha256=prog["translation_sha256"], data_bytes=len(prog["data"])),
                keys=str(keys), frames=rec, n_frames=len(rec),
                all_equal=None if want is None else all(r["equal"] for r in rec), first_mismatch=bad,
                steps=fr.steps, tokens=F * fr.steps, per_frame=per, requests=n_req, input_rows_total=fr.n_input,
                reserved_input_rows=D.GAP_ROWS_FP32, wall_s=round(time.time() - t0, 1),
                stdout_hash_chain=tool.hash_hex)


def seam_state(words, tool_state, n_input, last_frame, step):
    """the VM state at a segment boundary, as digests: memory words (address, value) that differ
    from the prefix (e1m1_lanes.memory_words), the I/O tool state, the input-row count, the last
    frame's 35 tokens (registers and the step's output), and the reference step"""
    h = hashlib.sha256()
    if isinstance(words, tuple):      # (round 10) (addresses, words) arrays: the same bytes in one update
        import numpy as np
        h.update(np.stack([np.asarray(words[0], np.int64) & 0xFFFFFFFF, np.asarray(words[1], np.int64) & 0xFFFFFFFF],
                          axis=1).astype("<u4").tobytes())
        nw = len(words[0])
    else:
        for a, w in words:
            h.update(struct.pack("<II", a & 0xFFFFFFFF, w & 0xFFFFFFFF))
        nw = len(words)
    return dict(step=int(step), n_words=nw, words_sha256=h.hexdigest(),
                tool_sha256=hashlib.sha256(pickle.dumps(tool_state, protocol=4)).hexdigest(),
                n_input=int(n_input), last_frame=[int(t) for t in last_frame])


# ------------------------------------------------------------------ GPU (seed frame-0 checkpoint, one long chunk)
def gpu(kind, ckpt, out_dir, frames=26, chunk=2_100_000, dev="cuda:1", need_gib=15.0, keys="script",
        img=FID_IMG, expect=FID_SHA, compact=False, planar=False, want=None, ckpt_every=1200.0,
        prefill_chunk=4096, max_tokens=None, evaluator=None, pipe=None, devs=None, stop_step=None,
        prefix_cache=None, prebuilt=None, live=None):
    """live: (wave 15) the key orchestrator's configuration dict for `live:` keys (lead, seconds, sources, record_keys,
    info) -- a served job's; the direct command's comes from live_play.config().  evaluator: GPU evaluator ('v2' default, 'v3' = gpu_frames3); pipe: draft and host processing off the
    critical path (fast_verify.PipelinedVerifier); devs: two devices -> the two-GPU row split
    (fast_verify2); stop_step: stop exactly after the frame of this reference step and write the host's
    state there (seam_out.json: the network-derived memory words, I/O state, input rows, last frame) --
    a segment boundary of fast_segments.py; a seeded run writes the state it was seeded with
    (seam_in.json); prefix_cache: CPU prefill of the program prefix saved / loaded (pickle);
    prebuilt: (spec, net, G) from an earlier call in the same process (a long-lived segment worker, see
    gpu-seq): the build and the GPU runner are reused, the runner is reset before it is seeded"""
    import os
    import torch
    from .batch_u import EvictBatchRunner
    from .doom_gpu import Verifier, make_runner, wait_gpu, cache_by_role
    from .doom_run import Host, build_net
    from .e1m1_lanes import frame_ids, memory_words
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    PH = {}                                     # (round 10) start-up phases, seconds since t_all
    mark = lambda k: PH.__setitem__(k, round(time.time() - t_all, 3))
    spec, net = build_net(kind) if prebuilt is None else prebuilt[:2]
    mark("build_net")
    mk = (str(img), expect, compact, id(spec))
    if os.environ.get("NS_PREFIX_MEMO") == "1" and mk in _PROG_MEMO:     # (persistent workers: read-only reuse)
        prog, fpr, lay, pin = _PROG_MEMO[mk]
    else:
        prog = load_program(img, expect, compact)
        fpr = spec.fingerprint()
        lay = D.prompt_layout(prog)
        pin = D.entry_len_rows(prog)
        if os.environ.get("NS_PREFIX_MEMO") == "1":
            _PROG_MEMO.clear()
            _PROG_MEMO[mk] = (prog, fpr, lay, pin)
    mark("program")
    wad = E.read_wad()
    live_cfg, live = live, None                # (a served job's configuration arrives in `live`; the direct command's is live_play.config())
    if isinstance(keys, str) and keys.startswith("live:"):      # (wave 15) the trusted key orchestrator of a live session
        from . import live_play
        cfg = live_cfg if isinstance(live_cfg, dict) else live_play.config()
        live = live_play.LiveSession(keys[5:], lead=cfg.get("lead", 1), seconds=cfg.get("seconds", 60.0),
                                    sources=cfg.get("sources", ()), info=cfg.get("info"), record_keys=cfg.get("record_keys"),
                                    frames_before=0 if ckpt in (None, "", "boot") else 1,   # the stepper stops after frame 0
                                    role=cfg.get("role", "solo"),          # two GPUs: leader (commits) | follower (display)
                                    min_frames=cfg.get("min_frames", 0), max_seconds=cfg.get("max_seconds"),
                                    log=lambda m: print(json.dumps(m), flush=True))
        live.set_palette(wad)
    fr = FastRef(prog, make_tool(keys, planar, wad))
    host = Host(prog, make_tool(keys, planar, wad))
    host.tool.slot = prog.get("slot", 8)          # compact translation: arguments 4 bytes apart
    if live is not None:
        live.tool = host.tool                      # (wave 15) the session's frame files take frame k's bytes from here
    boot = ckpt in (None, "", "boot")          # boot: from the program start, no seed (as doom_gpu.title)
    ck = out_dir / "ckpt.pkl"
    logf = lambda m: print(json.dumps(m), flush=True)
    seed_info = None
    # (wave 16) boot through the persistent machinery: with a prefix cache the unseeded start loads the program prefix as the
    # seeded runs do (the CPU prefill's pickle, or a served worker's device copy) and feeds the prompt's 36 fixed seed tokens
    # (SEED + the initial frame of prompt_layout: constants of the layout, no VM state) on the GPU.  Nothing else is supplied:
    # no memory frames, no reference checkpoint.  NS16_BOOT_FAST=0: the old path (CPU prefill of prefix + seed in this call).
    boot_fast = boot and bool(prefix_cache) and os.environ.get("NS16_BOOT_FAST", "1") == "1"
    if boot_fast:
        S0 = 0
        if not ck.exists():
            t0 = time.time()
            R = EvictBatchRunner(net)
            pc_key = (fpr, prog["translation_sha256"])
            if Path(prefix_cache).exists():
                pk = (str(prefix_cache), os.path.getmtime(prefix_cache))
                pst = _PREFIX_MEMO.get(pk) if os.environ.get("NS_PREFIX_MEMO") == "1" else None
                if pst is None:
                    pst = pickle.load(open(prefix_cache, "rb"))
                    if os.environ.get("NS_PREFIX_MEMO") == "1":
                        _PREFIX_MEMO.clear()
                        _PREFIX_MEMO[pk] = pst
                assert pst["key"] == pc_key, "prefix cache of another build / image"
                R.load(pst["runner"])
            else:
                head = lay["head"]
                for i in range(0, len(head), prefill_chunk):
                    R.feed_many(head[i:i + prefill_chunk])
                    R.commit()
                tmp = Path(prefix_cache).with_suffix(".tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(dict(key=pc_key, runner=R.state()), fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, prefix_cache)
            seed_info = dict(boot=True, boot_fast=True, memory_frames=0, seed_tokens=0, prefill_s=round(time.time() - t0, 1))
            mark("prefix")
    elif boot:
        S0 = 0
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
            seed_info = dict(boot=True, memory_frames=0, seed_tokens=0, prefill_s=round(time.time() - t0, 1))
    else:
        stc = pickle.load(open(ckpt, "rb"))
        assert stc.get("translation_sha256", prog["translation_sha256"]) == prog["translation_sha256"]
        # ---- the frame S after the checkpoint (first frame with no I/O event), its regs, memory words
        fr.load(stc["ref"])
        while True:
            pc_prev = fr.pc
            f, ev = fr.step()
            if ev is None:
                break
        S0 = fr.steps
        mark("ref_ckpt")
    if not boot and not ck.exists():
        t0 = time.time()
        R = EvictBatchRunner(net)
        pc_key = (fpr, prog["translation_sha256"])
        if prefix_cache and Path(prefix_cache).exists():
            pk = (str(prefix_cache), os.path.getmtime(prefix_cache))
            pst = _PREFIX_MEMO.get(pk) if os.environ.get("NS_PREFIX_MEMO") == "1" else None
            if pst is None:
                pst = pickle.load(open(prefix_cache, "rb"))
                if os.environ.get("NS_PREFIX_MEMO") == "1":    # (persistent workers: loaded once, read only)
                    _PREFIX_MEMO.clear()
                    _PREFIX_MEMO[pk] = pst
            assert pst["key"] == pc_key, "prefix cache of another build / image"
            R.load(pst["runner"])
        else:
            head = lay["head"]
            for i in range(0, len(head), prefill_chunk):
                R.feed_many(head[i:i + prefill_chunk])
                R.commit()
            if prefix_cache:
                tmp = Path(prefix_cache).with_suffix(".tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(dict(key=pc_key, runner=R.state()), fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, prefix_cache)
        prefill_s = round(time.time() - t0, 1)
        mark("prefix")
        snap = D.Mem()
        snap.pages = fr.mem.pages                      # one copy (FlatMem.pages builds a dict per access)
        fast_seed = os.environ.get("NS_FAST_SEED") == "1"     # round 5 (opt-in): numpy seeding, seed_check.py
        if fast_seed:
            from .e1m1_lanes import memory_words_np, seed_tokens_np
            words = memory_words_np(type("S", (), {"mem": snap})(), prog,
                                    arrays=os.environ.get("NS12_WORDS_ARR", "1") == "1")
        else:
            words = memory_words(type("S", (), {"mem": snap})(), prog)
        regs = dict(ax=fr.ax, sp=fr.sp, bp=fr.bp, stk=fr.mem.rw(fr.sp))
        last_pos = lay["seed_pos"] + 36 + F * (S0 - 1)
        if os.environ.get("NS_TAMPER_SEED"):           # negative control: one wrong seeded memory word
            if isinstance(words, tuple):
                Wt = words[1].copy()
                Wt[len(Wt) // 2] ^= 1
                words = (words[0], Wt)
            else:
                a0, w0 = words[len(words) // 2]
                words = list(words)
                words[len(words) // 2] = (a0, w0 ^ 1)
        seam_in = seam_state(words, fr.tool.state(), fr.n_input, list(f), S0)
        if fast_seed and isinstance(words, tuple) and os.environ.get("NS12_SEED_DEV", "1") == "1" and \
                evaluator in ("v12", "v13", "v14"):
            from .e1m1_lanes import seed_tokens_dev     # (round 10) the same tokens, built on the device
            toks = seed_tokens_dev(words, regs, frame_ids(pc_prev, **regs), dev)
        elif fast_seed:
            toks = np.concatenate([seed_tokens_np(words, regs), np.asarray(frame_ids(pc_prev, **regs), np.int64)])
        else:
            toks = []
            for a, wv in words:
                toks += frame_ids(0, mrow=(a, wv), **regs)
            toks += frame_ids(pc_prev, **regs)
        seed_info = dict(memory_frames=len(words[0]) if isinstance(words, tuple) else len(words),
                         seed_tokens=len(toks) + F, prefill_s=prefill_s)
        mark("seed_tokens")
    t_pre = time.time()
    wait_gpu(dev, need_gib, logf)
    pipe = pipe if pipe is not None else os.environ.get("DOOM_GPU_PIPE") == "1"
    if prebuilt is not None:
        G = prebuilt[2]
        G.reset()
    elif devs:
        from .fast_verify2 import make_two_gpu
        G = make_two_gpu(net, kind, devs, ev=evaluator)
    else:
        G = make_runner(net, dev, ev=evaluator)
    stream = FastStream(fr)
    if pipe:
        from .fast_verify import PipelinedVerifier as Verifier
        if os.environ.get("NS_LOOP") == "3":        # round 4 (opt-in): fast_verify3
            from .fast_verify3 import PipelinedVerifier2 as Verifier
        if os.environ.get("NS_LOOP") == "4":        # round 8 (opt-in): fast draft records, device expansion + compare
            from .fast_verify4 import PipelinedVerifier3 as Verifier
        if os.environ.get("NS_TAMPER_DRAFT"):
            Verifier.tamper_draft = int(os.environ["NS_TAMPER_DRAFT"])
    V = Verifier(G, stream, host, pin, out_dir, f"e1m1-faithful-{kind}", fpr, prog, lay["gap_len"], len(prog["data"]))
    V.tool_args = (keys, planar)                   # (round 5: the drafter process rebuilds the tool from these)
    if boot and os.environ.get("NS16_MAX_MERGE"):
        # (wave 16, opt-in, unseeded runs only) the size up to which a tool answer rides inside a chunk (the drafter's bytes fed
        # as input rows through the input-row kernel, the host's own answer compared with them afterwards) instead of ending
        # the chunk: the level load's WAD reads are up to 20,228 bytes, 129 of them above the default 4,096
        V.max_merge = int(os.environ["NS16_MAX_MERGE"])
    if ck.exists():
        V.load(ck)
        if hasattr(G, "sync_to_worker"):
            G.sync_to_worker()
        V.log(dict(event="resume", tokens=V.S["n_em"], frames=len(V.S["frames"])))
    elif boot_fast:
        mark("verifier")
        stop_tok = None if stop_step is None else F * stop_step
        if (pipe and os.environ.get("NS_LOOP") == "4" and hasattr(V, "prestart_draft")
                and os.environ.get("NS12_DRAFT_EARLY", "1") == "1" and getattr(G, "_v12on", False)
                and os.environ.get("NS15_LIVE_DRAFT") != "1"):
            V.prestart_draft(chunk, int(lay["seed"][-1]), stop_tok, frames=None if stop_step is not None else frames)
        gk = (pc_key, str(prefix_cache), id(G))
        snap = _GPU_PREFIX.get(gk) if os.environ.get("NS_PREFIX_MEMO") == "1" else None
        if snap is not None:              # a persistent worker: the prefix caches from its device copy (as the seeded path)
            from .doom_gpu import unique_caches
            for c, (p_, K_, V_, h_) in zip(unique_caches(G), snap[0], strict=True):
                c.pos, c.K, c.V, c.hk = p_.clone(), K_.clone(), V_.clone(), h_.clone()
                c._grp = None
            G.next_pos, G.n = snap[1], snap[2]
        else:
            G.load_cpu_runner(R)
            if os.environ.get("NS_PREFIX_MEMO") == "1":
                from .doom_gpu import unique_caches
                _GPU_PREFIX.clear()
                _GPU_PREFIX[gk] = ([(c.pos.clone(), c.K.clone(), c.V.clone(), c.hk.clone()) for c in unique_caches(G)],
                                   G.next_pos, G.n)
        del R
        torch.cuda.synchronize(G.dev)
        mark("load_cpu_runner")
        t0 = time.time()
        G.next_pos = lay["seed_pos"]
        G.feed_chunk(np.asarray(lay["seed"][:-1], np.int64))
        torch.cuda.synchronize(G.dev)
        mark("seed_feed")
        V.S["last"] = lay["seed"][-1]
        seed_info.update(seed_s=round(time.time() - t0, 3), start_step=0, cache=G.cache_rows(), by_role=cache_by_role(G),
                         frames_before=0, n_input=host.n_input)
        V.S["seed"] = seed_info
        V.log(dict(event="prefill_done", **seed_info))
    elif boot:
        G.load_cpu_runner(R)
        del R
        V.S["last"] = lay["seed"][-1]
        seed_info.update(start_step=0, cache=G.cache_rows(), by_role=cache_by_role(G), frames_before=0,
                         n_input=host.n_input)
        V.S["seed"] = seed_info
        V.log(dict(event="prefill_done", **seed_info))
    else:
        mark("verifier")
        if (pipe and os.environ.get("NS_LOOP") == "4" and hasattr(V, "prestart_draft")
                and os.environ.get("NS12_DRAFT_EARLY", "1") == "1" and getattr(G, "_v12on", False)
                and os.environ.get("NS15_LIVE_DRAFT") != "1"):     # (round 15) a kept drafter is reset inside run(): no pre-start
            # (round 10) the drafter's start-up overlaps the seeding (its state: the stream at the segment start)
            V.prestart_draft(chunk, int(f[-1]), None if stop_step is None else F * (stop_step - S0),
                             frames=None if stop_step is not None else frames)
        gk = (pc_key, str(prefix_cache), id(G)) if prefix_cache else None
        snap = _GPU_PREFIX.get(gk) if (gk is not None and os.environ.get("NS_PREFIX_MEMO") == "1") else None
        if snap is not None:
            # (round 10) a persistent worker: the prefix caches as the first load left them (device copies; the same
            # entries load_cpu_runner writes)
            from .doom_gpu import unique_caches
            t_pc = time.time()
            pc_t = []
            i_c = 0
            for c, (p_, K_, V_, h_) in zip(unique_caches(G), snap[0], strict=True):
                before = [str(t.device) for t in (c.pos, c.K, c.V, c.hk)]
                t_c = time.time()
                cl = (p_.clone(), K_.clone(), V_.clone(), h_.clone())
                t_a = time.time()
                c.pos, c.K, c.V, c.hk = cl
                t_b = time.time()
                c._grp = None
                pc_t.append([round((time.time() - t_c) * 1e3, 1), int(K_.numel() * K_.element_size()), str(K_.device),
                             str(K_.dtype), list(K_.shape), type(c).__name__, round((t_a - t_c) * 1e3, 1),
                             round((t_b - t_a) * 1e3, 1), [str(t.device) for t in (p_, K_, V_, h_)], before,
                             getattr(c, "owner", None) is not None, [list(t.shape) for t in (p_, K_, V_, h_)]])
                i_c += 1
            G.next_pos, G.n = snap[1], snap[2]
            mark("prefix_copies")             # (round 14) the restore's copies; the synchronize below is the rest
            PH["prefix_n"] = len(snap[0])     # (round 14) how many cache tensors were copied, and how many bytes
            PH["prefix_bytes"] = int(sum(t.numel() * t.element_size() for c_ in snap[0] for t in c_))
            PH["prefix_dev"] = str(snap[0][0][1].device)
            PH["prefix_t"] = pc_t
        else:
            G.load_cpu_runner(R)
            if gk is not None and os.environ.get("NS_PREFIX_MEMO") == "1":
                from .doom_gpu import unique_caches
                _GPU_PREFIX.clear()
                _GPU_PREFIX[gk] = ([(c.pos.clone(), c.K.clone(), c.V.clone(), c.hk.clone()) for c in unique_caches(G)],
                                   G.next_pos, G.n)
        del R
        torch.cuda.synchronize(G.dev)
        mark("load_cpu_runner")
        t0 = time.time()
        G.next_pos = last_pos - len(toks)
        # (round 10, v12) the first two seed frames as their own chunk: the evaluator then has the frame context and the
        # remaining seed frames run its step kernels instead of the dense path (the same rows, the same values)
        st0 = {k: v for k, v in getattr(G, "stats", {}).items() if isinstance(v, (int, float))}
        tz = []
        head = 70 if (getattr(G, "_v12on", False) and len(toks) > 70) else 0
        if head:
            G.feed_chunk(toks[:head])
        for i in range(head, len(toks), chunk):
            G.feed_chunk(toks[i:i + chunk])
            if os.environ.get("NS12_SEEDPROF") == "1":
                torch.cuda.synchronize(G.dev)
                tz.append(round(time.time() - t0, 3))
        assert G.next_pos == last_pos
        G.feed_chunk(f[:-1])
        torch.cuda.synchronize(G.dev)
        mark("seed_feed")
        PH["seed_stats"] = {k: v - st0.get(k, 0) for k, v in getattr(G, "stats", {}).items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and v != st0.get(k, 0)}
        PH["seed_chunk_t"] = tz
        V.S["last"] = f[-1]
        host.mem.pages = {k: bytearray(p) for k, p in fr.mem.pages.items()}
        host.n_input = fr.n_input
        host.tool.load(fr.tool.state())
        host.stdout = host.tool.stdout
        host.prev_pc = fr.pc
        seed_info.update(seed_s=round(time.time() - t0, 1), start_step=S0, cache=G.cache_rows(),
                         by_role=cache_by_role(G), frames_before=len(host.tool.frames), n_input=fr.n_input)
        V.S["seed"] = seed_info
        (out_dir / "seam_in.json").write_text(json.dumps(seam_in))
        V.log(dict(event="seeded", **seed_info))
    V.S.setdefault("start_step", S0)
    t_run = time.time()
    mark("run_start")
    want = want or {}

    def on_frame(r):
        r["equal"] = want.get(r["k"]) == r["sha256"] if want else None
        r["t_abs"] = round(time.time(), 6)             # (wave 15) the verification's wall time, unrounded (frame-time statistics)
        if live is not None:
            # (wave 15) a verified frame: commit the due key batches (by the lead rule), queue the frame's files
            if not (host.tool.fresh and r["k"] in live.verified_t):      # (fresh input) reported when its last token was accepted
                live.verified(r["k"])
            # the machine's input region (0xC00000 + i, i < 2^21 - 1: every tool answer is appended, nothing is evicted) is
            # nearly full: the session ends here, as at its time limit (an input past the region is refused by the loop)
            left = V.n_data + V.gap_len - host.n_input
            if left < live_play.INPUT_MARGIN and not live.input_full:
                live.input_full = dict(k=r["k"], input_rows=int(host.n_input), left=int(left))
                logf(dict(event="live_input_region_full", **live.input_full))
                V.deadline = time.time()
    V.on_frame = on_frame
    if live is not None and host.tool.fresh:
        def on_accept():
            """(host thread, after a chunk is accepted) the frame line is printed a few steps before the READ that scans it: a
            frame whose every token is accepted is reported here, and the keys received by now are that READ's batch"""
            k = len(host.tool.frames)
            if k not in live.verified_t and (fb := host.tool.printed_frame()) is not None:
                live.verified(k, fb)
        V.on_accept = on_accept
    if live is not None:
        live.deadline_sink = lambda t: setattr(V, "deadline", t)   # (two GPUs) the follower ends with the leader
        if live.role == "leader" and not live.wait_for_follower():
            logf(dict(event="live_follower_timeout", what="the follower did not reach its first commit-gated READ"))
        t_run = time.time()                          # (live) the run's clock starts here, sources included
        # the session ends by time: run() breaks its loop at the deadline.  (wave 16 integration) a follower has none until
        # the leader's clock has started (live_play's poller thread sets it); with min_frames the deadline is max_seconds
        # until the frame count is reached
        V.deadline = live.first_deadline(t_run)
        live.start(t_run)                            # the key sources and the session's clock start with the run
    if live is not None:                             # (wave 15) a live session ends like any run (the common tail below)
        res = V.run(chunk, max_tokens=max_tokens, frames=frames, ckpt_every=ckpt_every)
    elif stop_step is not None:
        assert pipe, "stop_step needs the pipelined verifier"
        # (round 14) the drafter's shutdown is left to this function: it runs after the seam state is computed, not beside it
        res = V.run(chunk, max_tokens=max_tokens, frames=None, ckpt_every=ckpt_every,
                    stop_at=F * (stop_step - V.S["start_step"]), defer_close=True)
        t_seam = time.time()
        if V.S["bad"] is None:
            snap = D.Mem()
            snap.pages = host.mem.pages
            if os.environ.get("NS_FAST_SEED") == "1":
                from .e1m1_lanes import memory_words_np
                hw = memory_words_np(type("S", (), {"mem": snap})(), prog,
                                     arrays=os.environ.get("NS12_WORDS_ARR", "1") == "1")
            else:
                hw = memory_words(type("S", (), {"mem": snap})(), prog)
            mark("seam_mem")
            so = seam_state(hw, host.tool.state(), host.n_input, list(V.S.get("tail", [])),
                            V.S["start_step"] + V.S["n_em"] // F)
            mark("seam_state")
            (out_dir / "seam_out.json").write_text(json.dumps(so))
            mark("seam_write")
        PH["seam_s"] = round(time.time() - t_seam, 3)
        if hasattr(V, "close_draft"):       # (round 14) the drafter's shutdown after the seam, not during it
            V.close_draft()
    else:
        res = V.run(chunk, max_tokens=max_tokens, frames=frames, ckpt_every=ckpt_every)
    frs = V.S["frames"]
    gaps = [b["wall_s"] - a["wall_s"] for a, b in zip(frs, frs[1:])]   # cumulative wall: valid across resumes
    tok_gaps = [b["tokens"] - a["tokens"] for a, b in zip(frs, frs[1:])]
    res["phase_s"] = dict(pre_seed=round(t_pre - t_all, 2), seed=round(t_run - t_pre, 2), run=round(time.time() - t_run, 2))
    res["run_t_abs"] = [t_run, time.time()]       # (round 11) absolute: decode spans of concurrent workers on one GPU
    res["phase_marks"] = PH
    res.update(event="end", kind=kind, fingerprint=fpr[:16], translation_sha256=prog["translation_sha256"],
               image_sha256=prog["image"]["sha256"], compact=compact, planar=planar, keys=str(keys),
               exact=V.S["bad"] is None, first_bad=V.S["bad"], start_step=V.S["start_step"],
               frames_verified=frs, frames_equal=sum(1 for x in frs if x.get("equal")),
               seed=V.S.get("seed"), stream_sha256=V.final_hash(), dev=devs or dev, chunk=chunk,
               evaluator=evaluator or os.environ.get("DOOM_GPU_EVAL", "v2"), pipelined=bool(pipe),
               tokens_per_frame=tok_gaps, seconds_per_frame=[round(g, 1) for g in gaps],
               total_s=round(time.time() - t_all, 1))
    if len(frs) >= 2:
        res["verified_fps_frames_after_first"] = round((len(frs) - 1) / max(sum(gaps), 1e-9), 6)
    if live is not None and not live.closed:
        fr_frames = None
        if os.environ.get("NS15_REFERENCE") == "1":     # the committed log replayed on the reference VM (about 1 fps)
            try:
                rr = reference(len(host.tool.frames), keys=str(live.commits_path), img=img, expect=expect,
                               compact=compact, planar=planar, want=None, ckpt_dir=None, log=lambda m: None)
                fr_frames = [x.get("sha256") for x in rr["frames"]] if isinstance(rr, dict) and "frames" in rr else None
            except Exception as e:                      # noqa: BLE001
                logf(dict(event="live_reference_failed", error=repr(e)[:300]))
        res["live"] = live.close(list(host.tool.frames), V.S.get("bad"), V.S.get("lazy_redone", 0), fr_frames, t_run)
        res["live"]["ended_by"] = "input region full" if live.input_full else "time"
        if res["live"].get("min_frames") and res["live"].get("min_frames_met") is False and not live.input_full and V.S.get("bad") is None:
            res["live"]["ended_by"] = "max_seconds before min_frames"
        res["live"]["input_rows"] = dict(end=int(host.n_input), reserved=int(V.n_data + V.gap_len), full_at=live.input_full or None)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1))
    V.log(res)
    return res


def main():
    import faulthandler                     # (round 11, diagnostics) kill -USR1 <pid>: every thread's stack
    import signal as _sig
    faulthandler.register(_sig.SIGUSR1, all_threads=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ref", "gpu", "prefix", "gpu-seq", "gpu-serve"])
    ap.add_argument("--jobs", default=None, help="gpu-seq: JSON list of segments [{ckpt, out, frames|stop_step}]")
    ap.add_argument("--frames", type=int, default=26)
    ap.add_argument("--keys", default="script")
    ap.add_argument("--img", default=str(FID_IMG))
    ap.add_argument("--expect", default=FID_SHA, help="image sha256 ('' = any)")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--planar", action="store_true")
    ap.add_argument("--wordhex", action="store_true",
                    help="opt-in word-hex frame line (printf %%08x per framebuffer word; DOOM_STEPS_OPT.md §8)")
    ap.add_argument("--want", default="script26", help="script26 | <frames json with k/sha256> | ''")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--ckpt-frames", default="0")
    ap.add_argument("--ckpt", default=None, help="frame-0 reference checkpoint; 'boot' = from the program start")
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--chunk", type=int, default=2_100_000)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--lead", type=int, default=0, help="live keys (wave 15): batch k is committed once frames 0..k-1-lead are verified (0 = lock-step)")
    ap.add_argument("--session", default="/dev/shm/llmvm_live/session", help="live keys: the session directory (--keys live:DIR)")
    ap.add_argument("--peer", action="append", default=[], help="live keys: a key source, repeatable: poisson:MEAN_MS:SEED | file[:DIR]")
    ap.add_argument("--seconds", type=float, default=60.0, help="live keys: the session's length")
    ap.add_argument("--min-frames", type=int, default=0, help="live keys: the session does not end at --seconds before this many "
                    "frames are verified (0 = off); it ends at --max-seconds in any case")
    ap.add_argument("--max-seconds", type=float, default=None, help="live keys, with --min-frames: the cap (default --seconds + 600)")
    ap.add_argument("--record-keys", default=None, help="live keys: a copy of the committed key log (replayable with --keys FILE)")
    ap.add_argument("--role", default="solo", choices=["solo", "leader", "follower"],
                    help="live keys, two GPUs: leader = commits the key batches (its --lead is the session's); follower = the "
                         "displayed session, waits for the leader's commits at every READ (--lead 0)")
    ap.add_argument("--need-gib", type=float, default=15.0)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--no-stop", action="store_true")
    ap.add_argument("--ev", default=None, help="GPU evaluator: v2 (default) | v3")
    ap.add_argument("--pipe", action="store_true", help="draft + host processing off the critical path")
    ap.add_argument("--devs", default=None, help="two devices, e.g. cuda:0,cuda:1 (row split)")
    ap.add_argument("--stop-step", type=int, default=None, help="segment end: stop after this reference step (seam_out.json)")
    ap.add_argument("--prefix-cache", default=None, help="CPU prefill of the program prefix (pickle; made if missing)")
    a = ap.parse_args()
    if isinstance(a.keys, str) and a.keys.startswith("live:"):
        fresh = os.environ.get("LLMVM_FRESH_INPUT") == "1"
        assert not fresh or a.role == "solo", "LLMVM_FRESH_INPUT: one GPU only"
        assert a.lead >= 1 or a.role == "follower" or fresh, \
            "live keys: --lead 0 is a cycle with this drafter (it waits for batch k+1 inside the READ whose answer the host \
needs to report frame k); the minimum is 1 (a follower takes the leader's commits and may sit at 0)"
        # (wave 15) live keys: the trusted key orchestrator's configuration for this process (load_keys / gpu read it)
        from . import live_play
        live_play.configure(a.keys[5:], a.lead, a.seconds, a.peer, a.record_keys,
                           dict(w=320, h=200, image=os.path.basename(a.img), ev=a.ev, dev=a.dev), role=a.role,
                           min_frames=a.min_frames, max_seconds=a.max_seconds)
    if a.wordhex:
        a.planar = "word"
    expect = a.expect or None
    if a.want == "script26":
        want = script_ref_frames()
    elif a.want:
        j = json.loads(Path(a.want).read_text())
        fl = j["frames"] if isinstance(j, dict) else j
        want = {int(x.get("k", x.get("frame"))): x["sha256"] for x in fl}
    else:
        want = None
    if a.what == "prefix":                       # only make the prefix cache (fast_segments.py)
        from .batch_u import EvictBatchRunner
        from .doom_run import build_net
        prog = load_program(a.img, expect, a.compact)
        spec, net = build_net(a.kind)
        lay = D.prompt_layout(prog)
        R = EvictBatchRunner(net)
        for i in range(0, len(lay["head"]), 4096):
            R.feed_many(lay["head"][i:i + 4096])
            R.commit()
        tmp = Path(a.prefix_cache).with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(dict(key=(spec.fingerprint(), prog["translation_sha256"]), runner=R.state()), fh,
                        protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, a.prefix_cache)
        print(json.dumps(dict(prefix_cache=a.prefix_cache, rows=R.n)))
        return
    if a.what == "ref":
        if a.ckpt_dir:
            Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True)
        r = reference(a.frames, a.keys, a.img, expect, a.compact, a.planar, want, a.ckpt_dir,
                      {int(x) for x in a.ckpt_frames.split(",") if x}, stop_on_mismatch=not a.no_stop)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k not in ("frames", "per_frame")}))
        raise SystemExit(0 if r["all_equal"] in (True, None) else 1)
    if a.what == "gpu-serve":
        # round 5 (opt-in): a persistent segment worker -- builds the network and the GPU runner once and then
        # serves job files (fast_segments --serve) until DIR/stop exists.  Each job is a list of segments run
        # exactly as gpu-seq runs them (re-seeded per segment, runner reset); per-job environment overrides
        # (controls) are applied for the job only.
        import torch
        from .doom_gpu import make_runner
        from .doom_run import build_net
        from .fastdraft import set_thp
        set_thp()                                       # (round 14, NS14_THP) this worker's anonymous huge pages: on / off
        t0 = time.time()
        spec, net = build_net(a.kind)
        G = make_runner(net, a.dev, ev=a.ev)
        warm = {}
        if os.environ.get("NS_PREFIX_MEMO") == "1" and a.prefix_cache and Path(a.prefix_cache).exists():
            # (round 10) worker warm-up, once per worker: the program and the prefix prefill read into the memos the
            # segments use (read only), so a segment's start-up is only its own seed
            t1 = time.time()
            prog = load_program(a.img, expect, a.compact)
            _PROG_MEMO.clear()
            _PROG_MEMO[(str(a.img), expect, a.compact, id(spec))] = (prog, spec.fingerprint(), D.prompt_layout(prog),
                                                                     D.entry_len_rows(prog))
            pk = (str(a.prefix_cache), os.path.getmtime(a.prefix_cache))
            _PREFIX_MEMO.clear()
            _PREFIX_MEMO[pk] = pst = pickle.load(open(a.prefix_cache, "rb"))
            E.read_wad()
            if pst["key"] == (spec.fingerprint(), prog["translation_sha256"]):
                # the prefix caches loaded on the device once (segments restore them by device copies)
                from .batch_u import EvictBatchRunner
                from .doom_gpu import unique_caches
                R = EvictBatchRunner(net)
                R.load(pst["runner"])
                G.reset()
                G.load_cpu_runner(R)
                del R
                _GPU_PREFIX.clear()
                _GPU_PREFIX[(pst["key"], str(a.prefix_cache), id(G))] = (
                    [(c.pos.clone(), c.K.clone(), c.V.clone(), c.hk.clone()) for c in unique_caches(G)], G.next_pos, G.n)
                # the other evaluator paths' kernels loaded too (a segment's first rows run them): two frames of the
                # boot seed through the runner, then the runner reset (segments restore the prefix from the copy)
                lay_ = D.prompt_layout(prog)
                G.next_pos = lay_["seed_pos"]
                try:
                    G.feed_chunk(np.asarray(lay_["seed"][:70], np.int64))
                    G.feed_chunk(np.asarray(lay_["seed"][70:140], np.int64))
                except Exception as e:                           # noqa: BLE001
                    warm["warm_feed_error"] = repr(e)[:200]
                G.reset()
            if os.environ.get("NS_FD_SPARE_NEXT") == "1":      # the first segment's drafter process, started now
                from .fastdraft import prespawn
                prespawn(prog, (a.keys, a.planar))
            warm["warm_s"] = round(time.time() - t1, 1)
        if os.environ.get("NS14_SLOT_POOL", "1") == "1":
            # (round 14) the drafter's page-locked block made and registered now, not inside the first segment
            from .fastdraft import prime_slot_pool
            warm["slot"] = prime_slot_pool(int(os.environ.get("NS14_SLOT_CHUNK", "16800000")), a.dev)
        def _worker_cleanup():
            """(round 14) whatever way this worker ends: its drafter processes are closed and every drafter block it created
            is page-unlocked and unlinked (the blocks had accumulated: 127 of them, 19 GB of /dev/shm)"""
            for fn in (lambda: __import__("c4_min.minparam_frames.fast_verify4", fromlist=["PipelinedVerifier3"]).PipelinedVerifier3.join_closing(),
                       lambda: __import__("c4_min.minparam_frames.fastdraft", fromlist=["close_live_drafts"]).close_live_drafts(),
                       lambda: __import__("c4_min.minparam_frames.fastdraft", fromlist=["unlink_slot_pool"]).unlink_slot_pool(a.dev)):
                try:
                    fn()
                except Exception:                              # noqa: BLE001
                    pass
        import atexit
        import signal as _sig
        import sys
        atexit.register(_worker_cleanup)
        for _s in (_sig.SIGTERM, _sig.SIGINT, _sig.SIGHUP):     # a signal ends the worker through the normal exit path
            try:
                _sig.signal(_s, lambda *_: sys.exit(143))
            except Exception:                                  # noqa: BLE001
                pass
        jd = Path(a.jobs)
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "ready.json").write_text(json.dumps(dict(pid=os.getpid(), dev=a.dev, kind=a.kind, ev=a.ev,
                                                       setup_s=round(time.time() - t0, 1), **warm)))
        while not (jd / "stop").exists():
            js = sorted(jd.glob("*.job.json"))
            if not js:
                if os.environ.get("NS14_KEEP_AWAKE", "1") == "1":
                    # (round 14) a tiny kernel per poll: an idle A5000 drops to 210 MHz, and the first CUDA operation of the
                    # next job then pays its wake-up (measured: the first 8-byte device copy of a segment took 88 ms)
                    try:
                        G.idle_touch = torch.zeros(1, device=G.dev).add_(1)
                    except Exception:          # noqa: BLE001
                        pass
                time.sleep(0.005)            # (round 14) was 0.05: the poll is part of the with-start-up figure
                continue
            jf = js[0]
            job = json.loads(jf.read_text())
            run = jf.with_name(jf.name.replace(".job.json", ".running.json"))
            jf.rename(run)
            old = {k: os.environ.get(k) for k in job.get("env", {})}
            os.environ.update(job.get("env", {}))
            res, ok = [], True
            try:
                assert job["kind"] == a.kind and job["ev"] == a.ev, "a job for another build / evaluator"
                jw = job.get("want")
                if jw == "script26":
                    want = script_ref_frames()
                elif jw:
                    j = json.loads(Path(jw).read_text())
                    fl = j["frames"] if isinstance(j, dict) else j
                    want = {int(x.get("k", x.get("frame"))): x["sha256"] for x in fl}
                else:
                    want = None
                for seg in job["segments"]:
                    t1 = time.time()
                    r = gpu(a.kind, seg["ckpt"], seg["out"], seg.get("frames"), job["chunk"], a.dev, 0.0, job["keys"],
                            job["img"], job.get("expect") or None, job["compact"], job["planar"], want, evaluator=a.ev,
                            pipe=True, stop_step=seg.get("stop_step"), prefix_cache=job.get("prefix_cache"),
                            prebuilt=(spec, net, G), live=job.get("live"))      # (wave 15) live keys: the orchestrator's config
                    res.append(dict(out=seg["out"], exact=r["exact"], call_s=round(time.time() - t1, 1),
                                    t0=t1, t1=time.time()))
                    ok = ok and r["exact"]
            except BaseException as e:                 # noqa: BLE001
                import traceback
                res.append(dict(error=traceback.format_exc()))
                ok = False
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            try:
                import torch
                with torch.cuda.device(G.dev):
                    torch.cuda.synchronize(G.dev)
                    G.reset()                          # (an idle worker holds no chunk-sized buffers)
                    torch.cuda.empty_cache()
            except BaseException:                      # noqa: BLE001
                pass
            done = run.with_name(run.name.replace(".running.json", ".done.json"))
            tmp = done.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(ok=ok, segments=res)))
            os.replace(tmp, done)
            run.unlink()
        raise SystemExit(0)
    if a.what == "gpu-seq":
        # a long-lived segment worker (fast_segments.py --long-lived): one process per device builds the
        # network and the GPU runner once and runs its segments one after the other
        from .doom_gpu import make_runner
        from .doom_run import build_net
        t0 = time.time()
        spec, net = build_net(a.kind)
        G = make_runner(net, a.dev, ev=a.ev)
        setup_s = round(time.time() - t0, 1)
        ok = True
        for k, job in enumerate(json.loads(Path(a.jobs).read_text())):
            t1 = time.time()
            r = gpu(a.kind, job["ckpt"], job["out"], job.get("frames"), a.chunk, a.dev, 0.0, a.keys, a.img, expect,
                    a.compact, a.planar, want, evaluator=a.ev, pipe=True, stop_step=job.get("stop_step"),
                    prefix_cache=a.prefix_cache, prebuilt=(spec, net, G))
            print(json.dumps(dict(event="seq_segment", k=k, out=job["out"], exact=r["exact"],
                                  call_s=round(time.time() - t1, 1), setup_s=setup_s if k == 0 else 0.0)), flush=True)
            ok = ok and r["exact"]
        raise SystemExit(0 if ok else 1)
    r = gpu(a.kind, a.ckpt, a.out, a.frames, a.chunk, a.dev, a.need_gib, a.keys, a.img, expect, a.compact,
            a.planar, want, max_tokens=a.max_tokens, evaluator=a.ev, pipe=a.pipe or None,
            devs=a.devs.split(",") if a.devs else None, stop_step=a.stop_step, prefix_cache=a.prefix_cache)
    raise SystemExit(0 if r["exact"] else 1)


if __name__ == "__main__":
    main()
