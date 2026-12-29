"""From c4_release run python -m analysis.doom_netspeed.verify_one --out run1."""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
import zlib
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis/doom_steps_opt"
WALK = DATA / "results/gate_faithful_walk7_1100.json"
IMAGES = {
    "e": ("r2_e_o2", "e8d9b91031a804f05d5d4f26960c5a48d8131605a047148ec6fb737be3e66b11"),
    "f": ("r3_o3", "ff751b717bd90db454b7d61e06184d57eba5fa257a313f65666d4b3fbf05025e"),
}
# Images with their own key logs and references (--keys, --want). No published stream digest.
SL = ROOT / "analysis/doom_session_length"
GEN = ROOT / "analysis/doom_generality/images"
OTHER = {
    "sl2": (SL / "images/sl2.c4img", "8d49d0c2d810a97bed9f58492f03ea1bb0ea54c625cd238d64ac108d45e83380"),
    "sl3": (SL / "images/sl3.c4img", "38c5c817bf2a74dd54e6237b6abb20a34b52f9a3c06b8b1aef19c6207bd6ee50"),
    "brick": (GEN / "brick.c4img", "632c291e36e87c635bc14d7f0c971f6314270e1c138dbe42166dbbeab6947acf"),
    "chip8": (GEN / "chip8.c4img", "9c0a7fe78aabba306a73e9a3b6379ef5a14d9b0d1e8b4b1566803db94b4bf69d"),
    "mzoom": (GEN / "mzoom.c4img", "04aa8b6a9d9e3deeeeb9b251078734344ca0f74853bb9deb08f897c4fe759dee"),
}
STREAMS = {
    "e": "02a89a59783bd3d31093e3e90d0c381ad4ca084fabc97d37be0bcacc1c90e4d3",
    "f": "b3bd90c6b7d0672ee800c5ae24715c12d6d03ff3bde203d9f644f040af27a875",
    # the faithful image from boot, walk_7 0-1099 (FRAMES_DOOM_FAITHFUL.md 3.27 gives these eight digits only)
    "faithful": "5fd4d128",
}
# The faithful (unoptimised) image: the full translation, byte planes (as r13/runs13.sh runs it).
FAITHFUL = (ROOT / "analysis/doom_fidelity/doom_fidelity.c4img",
            "b0737433e832fcfd469412374dfcc4fb2c6e27d6105cd75b2e941fc85560b43a")
# Frame networks: the build name of e1m1_faithful.gpu and the fingerprint a run must report.
KINDS = {
    "fp32": ("fp32", "8b5d4fe1c21ba359"),
    "fp64": ("fp64", "cc937c2703dbb713"),
    "mixed": ("mixed-plan", "1b63ba6770c464a7"),
}


def image_file(name):
    """Path and expected sha256 of a named image."""
    if name == "faithful":
        return FAITHFUL
    if name in IMAGES:
        return DATA / "images" / (IMAGES[name][0] + ".c4img"), IMAGES[name][1]
    return OTHER[name]


def load_want(path, image_sha256=None, keys=None):
    """Frame list of a CPU replay: {k: sha256} and {k: step at which the frame was detected} (may be empty).

    With image_sha256 / keys (a key log file): a list that names its image or its key log (session_reference
    writes both) must name these ones -- a list made for another image or another log is refused.
    """
    j = json.loads(Path(path).read_text())
    if isinstance(j, dict):
        if image_sha256 and j.get("image_sha256") not in (None, image_sha256):
            raise RuntimeError(f"{path} is a frame list of another image")
        if keys and j.get("keys_sha256") not in (None, hashlib.sha256(Path(keys).read_bytes()).hexdigest()):
            raise RuntimeError(f"{path} is a frame list of another key log")
    rows = j["frames"] if isinstance(j, dict) else j
    index = lambda x: int(x.get("k", x.get("frame")))
    return ({index(x): x["sha256"] for x in rows},
            {index(x): x["detected_at_step"] for x in rows if "detected_at_step" in x})


def percentiles(values):
    values = sorted(values)
    pick = lambda q: round(values[math.ceil(len(values)*q)-1]/1e6, 3)
    return dict(p50=pick(.5), p90=pick(.9), p99=pick(.99), p999=pick(.999), max=round(values[-1]/1e6, 3))


def cpu_groups(cores, spec):
    """Three disjoint core lists (verifier, hash threads, drafter) from 'MAIN,HASH,DRAFT[@OFFSET]', e.g. 8,8,8@24."""
    sizes, _, offset = spec.partition("@")
    sizes = [int(x) for x in sizes.split(",")]
    if len(sizes) != 3 or min(sizes) < 1:
        raise ValueError("expected MAIN,HASH,DRAFT[@OFFSET]")
    cores = cores[int(offset or 0):]
    if len(cores) < sum(sizes):
        raise ValueError("not enough cores for this layout")
    a, b = sizes[0], sizes[0]+sizes[1]
    return cores[:a], cores[a:b], cores[b:b+sizes[2]]


def cgroup_cpu():
    """nr_periods, nr_throttled, throttled_usec, usage_usec of this cgroup (empty outside cgroup v2)."""
    try:
        text = Path("/sys/fs/cgroup/cpu.stat").read_text()
    except OSError:
        return {}
    return {k: int(v) for k, v in (line.split() for line in text.splitlines())}


class GcWatch:
    """Collections of the verifier process during the run: count, total and longest pause."""

    def __init__(self):
        self.n, self.total_ns, self.max_ns, self.start = [0, 0, 0], 0, 0, 0
        gc.callbacks.append(self)

    def __call__(self, phase, info):
        if phase == "start":
            self.start = time.monotonic_ns()
        else:
            d = time.monotonic_ns() - self.start
            self.n[info["generation"]] += 1
            self.total_ns += d
            self.max_ns = max(self.max_ns, d)

    def report(self):
        gc.callbacks.remove(self)
        return dict(collections=self.n, total_ms=round(self.total_ns/1e6, 1), max_ms=round(self.max_ns/1e6, 3))


def configure(a):
    cores = sorted(os.sched_getaffinity(0))
    layout = getattr(a, "cpus", None)
    if layout or len(cores) >= 24:
        main, hashing, draft = cpu_groups(cores, layout or "8,8,8")
        os.environ["NS14_HASH_CPUS"] = ",".join(map(str, hashing))
        os.environ["NS14_DRAFT_CPUS"] = ",".join(map(str, draft))
        os.sched_setaffinity(0, main)
    os.environ.update(LLMVM_FRESH_INPUT=str(int(a.fresh_input)),
                      NS_PUSH_INPUT=str(int(a.push)), NS_GATE_FRAME="1", NS_FRAME_HZ=str(a.hz),
                      NS_FRAME_STDIN=str(int(a.stdin)), NS_SAMPLE_INPUT=str(int(a.sample)), NS14_SLOT_POOL="1",
                      NS13_ASYNC_CLOSE="0", NS_NO_FINAL_CKPT="1", NS_DRAFT_PROC="1",
                      NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4",
                      NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1", NS_HOST_NATIVE="1",
                      NS11_REC="1", NS14_HASH_ASYNC="1", NS15_LIVE_DRAFT="0",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    # Scheduling knobs of a run (threads, pieces, pipeline). The comparisons of summarize() do not depend on them.
    knobs = dict(x.split("=", 1) for x in getattr(a, "env", None) or ())
    for name in knobs:
        # Not the frame barrier, the input mode, a negative control or a diagnostic that changes the evaluation path.
        if not name.startswith(("NS", "OMP_", "MKL_")) or any(x in name for x in (
                "FRAME", "INPUT", "CTL", "TAMPER", "FORCE", "POISON", "NO", "DEBUG", "CHECK", "REC", "DRAFT_")) \
                or name == "NS_LOOP":
            raise ValueError(f"{name} is not a scheduling knob")
    os.environ.update(knobs)
    import torch
    if not torch.version.hip:
        raise RuntimeError("this benchmark requires PyTorch for ROCm")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx942":
        raise RuntimeError("this wave64 port was tested on gfx942 only")
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    os.environ.setdefault("RV_HOSTCXX", "g++")
    os.environ.setdefault("RV_HOSTCC", "gcc")
    props = torch.cuda.get_device_properties(0)
    return dict(device=torch.cuda.get_device_name(0) or card_name(), arch=arch, gcn_arch=props.gcnArchName,
                device_memory_gib=round(props.total_memory/2**30, 1), torch=torch.__version__,
                hip=torch.version.hip, available_cpus=len(cores))


def card_name():
    """PyTorch for ROCm returns no device name in this image: the card's identifiers as rocm-smi reports them."""
    try:
        text = subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return "unnamed"
    found = {}
    for line in text.splitlines():
        for key in ("Card Series", "Card Model", "Card SKU"):
            if key + ":" in line and line.split(":")[-1].strip() not in ("", "N/A"):
                found.setdefault(key, line.split(":")[-1].strip())
    return ", ".join(f"{k} {v}" for k, v in found.items()) or "unnamed"


def summarize(r, want, a):
    frames = r["frames_verified"]
    if not (r["exact"] and r["seed"]["boot"] and len(frames) == a.frames
            and r["image_sha256"] == image_file(a.image)[1]
            and r["fingerprint"] == KINDS[getattr(a, "kind", "fp32")][1]):
        raise RuntimeError("run failed verification or frame count")
    for i, frame in enumerate(frames):
        if frame["k"] != i or frame["sha256"] != want[i]:
            raise RuntimeError(f"first frame mismatch at {i}")
    if (not a.stdin and a.frames == 1100 and not getattr(a, "keys", None)
            and not r["stream_sha256"].startswith(STREAMS[a.image])):
        raise RuntimeError("boot stream changed")
    if getattr(a, "stream", None) and r["stream_sha256"] != a.stream:
        raise RuntimeError("stream digest differs from --stream")
    dt = [b["ready_ns"] - x["release_ns"] for x, b in zip(frames, frames[1:])]
    if min(dt) <= 0:
        raise RuntimeError("invalid frame timing")
    def p99(values):
        return round(sorted(values)[math.ceil(len(values)*.99)-1]/1e6, 3)
    elapsed = frames[-1]["release_ns"] - frames[0]["release_ns"]
    result = dict(frames_equal=len(frames), intervals=len(dt), target_hz=a.hz,
                  fps_after_first=round(1e9*len(dt)/elapsed, 3), service_p99_ms=p99(dt),
                  stream_sha256=r["stream_sha256"], tokens=r["tokens"], service_ms=percentiles(dt),
                  unique_hashes=len({f["sha256"] for f in frames}), image_sha256=r["image_sha256"],
                  fingerprint=r["fingerprint"], input_rows=r.get("n_input_total"),
                  gpu_peak_gib=r.get("gpu_peak_gib"))
    # As long_report: a frame is detected at the same step as in the uninterrupted CPU replay. Required of every frame.
    steps = getattr(a, "steps", None) or {}
    result["step_offsets_equal"] = sum(f["tokens"] == 35*steps.get(f["k"], -1) for f in frames)
    if result["step_offsets_equal"] != len(frames):
        first = next(f["k"] for f in frames if f["tokens"] != 35*steps.get(f["k"], -1))
        raise RuntimeError(f"step offset of frame {first} differs from the CPU replay (or no step list)")
    if a.hz:
        late = [f["ready_ns"] - f["deadline_ns"] for f in frames[1:]]
        result.update(missed=sum(x > 0 for x in late), worst_late_ms=round(max(0,max(late))/1e6,3),
                      late_ms=percentiles([max(0, x) for x in late]))
    if a.stdin:
        waits = [f["received_ns"]-f["request_ns"] for f in frames[:-1]]
        if a.push:
            received = frames[-2]["replies_consumed"]
            if not received:
                raise RuntimeError("no complete input received")
            result.update(lines_sampled=received, events=sum(f["event_pairs"] for f in frames[:-1]),
                          poll_p99_ms=p99(waits))
        elif a.sample:
            delays = []
            for frame in frames[:-1]:
                while len(delays) < frame["replies_consumed"]:
                    delays.append(frame["received_ns"] - frames[len(delays)]["request_ns"])
            if not delays or min(delays) < 0:
                raise RuntimeError("missing or unsolicited responses")
            result.update(replies_sampled=len(delays), in_flight=len(dt)-len(delays),
                          events=sum(f["event_pairs"] for f in frames[:-1]),
                          request_to_sample_p99_ms=p99(delays), poll_p99_ms=p99(waits))
        else:
            result["input_wait_p99_ms"] = p99(waits)
    return result


class FrameView:
    """--view: send each accepted frame's 64,000 palette indices to file descriptor `fd` (stdout) for a remote window.
    A thread compresses and writes; when the reader is slow, frames are dropped from the view, never from the check, and
    the verifier does not wait. Record: MAGIC, frame u32, input lines whose effect this frame is the first to show u32,
    ready_ns u64, length u32, zlib data."""

    MAGIC = b"LLMVMFRM"
    FRESH_MAGIC = b"LLMVMFR1"
    HEAD = "<8sIIQI"

    def __init__(self, fd, depth=8):
        self.fd, self.q = fd, queue.Queue(depth)
        self.sent = self.dropped = self.lines = 0
        self.error = None
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def wrap(self, release):
        """Queue before sampling. The header counts all lines that could affect this picture."""
        def call(gate, frame, nfr, inbox):
            if frame["k"] + 1 == nfr and frame.get("equal") is not False:     # the acceptance rule of release()
                fresh = getattr(gate, "fresh", False)
                pixels = gate.accepted[1] if fresh else gate.tool.frame_bytes(frame["k"])
                if pixels is None:
                    raise RuntimeError(f"no pixels of frame {frame['k']}")
                consumed = gate.sampler.consumed if gate.sampler else 0
                lines = consumed if fresh else self.lines
                magic = self.FRESH_MAGIC if fresh else self.MAGIC
                try:
                    self.q.put_nowait((magic, frame["k"], lines, time.monotonic_ns(), pixels))
                except queue.Full:
                    self.dropped += 1
                self.lines = consumed
            return release(gate, frame, nfr, inbox)
        return call

    def _write(self):
        while (item := self.q.get()) is not None:
            if self.error:
                continue
            magic, k, lines, ready, pixels = item
            data = zlib.compress(pixels, 1)
            data = memoryview(struct.pack(self.HEAD, magic, k, lines, ready, len(data)) + data)
            try:
                while data:
                    data = data[os.write(self.fd, data):]
                self.sent += 1
            except OSError as e:                    # the viewer went away: the check goes on
                self.error = repr(e)

    def close(self):
        try:
            self.q.put(None, timeout=5)
        except queue.Full:
            pass
        self.thread.join(5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", choices=[*IMAGES, "faithful", *OTHER], default="f")
    p.add_argument("--kind", choices=list(KINDS), default="fp32", help="frame network")
    p.add_argument("--stream", help="expected stream digest of this run (an earlier run of the same session)")
    p.add_argument("--env", action="append", metavar="NAME=VALUE", help="scheduling knob for this run, repeatable")
    p.add_argument("--cpus", metavar="MAIN,HASH,DRAFT[@OFFSET]", help="core layout; default 8,8,8 from the first core")
    p.add_argument("--gc", choices=["default", "off"], default="default", help="off: no cyclic collection in the verifier")
    p.add_argument("--keys", type=Path, help="replayed key log (u32 batch, u32 length, bytes); default walk_7")
    p.add_argument("--want", type=Path, help="frame list of a CPU replay of --keys; default: replay after the run")
    p.add_argument("--chunk", type=int, default=16_800_000)
    p.add_argument("--prefix-cache", type=Path, help="program-prefix cache (made if missing): the boot fast path")
    p.add_argument("--frames", type=int, default=1100)
    p.add_argument("--hz", type=float, default=35, help="0 for unpaced")
    p.add_argument("--effects", action="store_true", help="replay each nonempty sampled batch with its events omitted")
    p.add_argument("--fresh-input", action="store_true", default=os.getenv("LLMVM_FRESH_INPUT") == "1",
                   help="sample before the READ so the next frame can respond (also LLMVM_FRESH_INPUT=1)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true", help="receive events independently of frame requests")
    mode.add_argument("--stdin", action="store_true", help="request one batch per line, then check with CPU")
    mode.add_argument("--sample", action="store_true", help="sample available stdin events without waiting")
    p.add_argument("--view", action="store_true", help="with --push: also write each accepted frame to stdout for a remote window")
    p.add_argument("--out", required=True, type=Path, help="new directory")
    a = p.parse_args()
    if a.fresh_input and not (a.stdin or a.sample or a.push or a.keys):
        p.error("--fresh-input needs live input or --keys recorded with the same rule")
    if a.image in OTHER and not a.keys and not (a.stdin or a.sample or a.push):
        p.error("this image has no default key log: give --keys or a live input mode")
    if a.keys and (a.stdin or a.sample or a.push):
        p.error("--keys replays a log: not with a live input mode")
    if a.want and not a.keys:
        p.error("--want goes with --keys")
    if a.image == "faithful" and (a.stdin or a.sample or a.push or a.prefix_cache):
        p.error("the faithful image: a replayed key log, from the old boot path")
    # e, f and the faithful image: the committed walk_7 list has 1,100 frames and the input table ends near frame
    # 2,554 (e and f past 1,100: --keys with the walk_7 log file and --want with a longer list of that log).
    limit = (2500 if a.want and a.image in IMAGES else 1100) if a.image in IMAGES or a.image == "faithful" else 70000
    if not 2 <= a.frames <= limit or not math.isfinite(a.hz) or a.hz < 0:
        p.error(f"choose 2 to {limit} frames and a finite nonnegative rate")
    if a.view and not a.push:
        p.error("--view goes with --push")
    if a.push:
        if not a.hz:
            p.error("--push requires a paced run")
        a.sample = True
    if a.sample:
        a.stdin = True
    if a.effects and not a.sample:
        p.error("--effects requires --push or --sample")
    start = time.monotonic_ns()
    env = configure(a)
    from c4_min.minparam_frames import e1m1_faithful as ef, fastdraft
    from c4_min.minparam_frames.frame_gate import record
    a.out.mkdir(parents=True, exist_ok=False)
    image, sha = image_file(a.image)
    a.steps = None
    if a.stdin:
        keys = a.out.resolve() / "input.bin"
        keys.write_bytes(record(0, b"\xff\x00"))
        want = None
    elif a.keys:
        keys = a.keys.resolve(strict=True)
        want = None
        if a.want:
            want, a.steps = load_want(a.want, sha, keys)
            if any(k not in want for k in range(a.frames)):
                p.error("--want does not cover the requested frames")
    else:
        keys = "walk_7"
        want = {x.get("k", x.get("frame")): x["sha256"] for x in json.loads(WALK.read_text())["frames"]}
    args = dict(img=image, expect=sha, compact=a.image != "faithful",
                planar=False if a.image == "faithful" else "word", keys=str(keys), frames=a.frames)
    if a.gc == "off":
        gc.disable()
    watch, cpu0 = GcWatch(), cgroup_cpu()
    from c4_min.minparam_frames import doom_gpu
    ckpt = dict(saved=0, loaded=0)

    def counted(name):
        inner = getattr(doom_gpu.Verifier, name)

        def call(self, *x, **kw):
            ckpt["saved" if name == "save" else "loaded"] += 1
            return inner(self, *x, **kw)
        return call
    with contextlib.ExitStack() as stack:
        if a.push:
            log = stack.enter_context((a.out/"verifier.log").open("w"))
            stack.enter_context(contextlib.redirect_stdout(log))
        if a.view:
            from c4_min.minparam_frames.frame_gate import FrameGate
            view = FrameView(1)
            stack.callback(view.close)
            stack.enter_context(patch.object(FrameGate, "release", view.wrap(FrameGate.release)))
        for name in ("save", "load"):         # every checkpoint the verifier writes or reads goes through these two
            stack.enter_context(patch.object(doom_gpu.Verifier, name, counted(name)))
        stack.callback(fastdraft.unlink_slot_pool)
        stack.callback(gc.collect)
        # No host checkpoint at any point of the run (the loop's default writes one every 1,200 s).
        r = ef.gpu(KINDS[a.kind][0], "boot", a.out, dev="cuda:0", chunk=a.chunk, ckpt_every=float("inf"),
                   evaluator="v14", pipe=True, want=want, prefix_cache=a.prefix_cache, **args)
    ckpt_files = sorted(x.name for x in a.out.glob("ckpt*"))
    if ckpt["saved"] or ckpt["loaded"] or ckpt_files:
        raise RuntimeError(f"a checkpoint was written or read in this run: {ckpt} {ckpt_files}")
    if want is None or not a.steps:
        # No list, or one without this image's step offsets (the committed walk_7 list is the faithful image's):
        # the CPU replay of the same batches gives both.
        ref = ef.reference(log=lambda _: None, **args)
        (a.out / "cpu.json").write_text(json.dumps(ref))
        replay = {x["frame"]: x["sha256"] for x in ref["frames"]}
        if want is not None and any(want[k] != replay.get(k) for k in range(a.frames)):
            raise RuntimeError("the CPU replay differs from the committed frame list")
        want = replay
        a.steps = {x["frame"]: x["detected_at_step"] for x in ref["frames"]}
    cpu1 = cgroup_cpu()
    report = summarize(r, want, a)
    hs, ev = r.get("host_stats") or {}, r.get("ev_stats") or {}
    report.update(kind=a.kind, fresh_input=a.fresh_input, chunk=a.chunk, env_overrides=a.env or [], cpus=a.cpus or "8,8,8", gc_mode=a.gc,
                  gc=watch.report(), cgroup_cpu={k: cpu1[k]-cpu0[k] for k in cpu1 if k in cpu0},
                  chunks=r.get("chunks"), rollbacks=ev.get("v13_rollbacks", 0), safe_pieces=ev.get("v13_safe_pieces", 0),
                  loop_s=dict(run=r.get("wall_s"), launch=r.get("gpu_s"), draft_wait=r.get("ref_s"),
                              frame_wait=r.get("wait_s"), host_thread=r.get("host_s"), decode=hs.get("dec_s"),
                              hash=hs.get("hash_s")),
                  loop_prof=r.get("loop_prof"))
    digest = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest() if f and Path(f).is_file() else None
    report.update(env, image=a.image, keys=str(keys), keys_sha256=digest(keys),
                  want=str(a.want) if a.want else None, want_sha256=digest(a.want), boot=True,
                  checkpoints=ckpt["saved"] + ckpt["loaded"], checkpoint_files=ckpt_files,
                  boot_fast=bool(r["seed"].get("boot_fast")), first_ready_s=round((r["frames_verified"][0]["ready_ns"]-start)/1e9, 3))
    if a.view:
        report["view"] = dict(sent=view.sent, dropped=view.dropped, error=view.error)
    text = json.dumps(report, indent=2)
    (a.out / "verified.json").write_text(text+"\n")
    print(text, flush=True)
    if a.effects:
        from .input_effect import measure
        print(json.dumps(measure(a.out)))


if __name__ == "__main__":
    main()
