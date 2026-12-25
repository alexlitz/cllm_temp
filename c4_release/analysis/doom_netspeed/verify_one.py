"""From c4_release run python -m analysis.doom_netspeed.verify_one --out run1."""
import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis/doom_steps_opt"
WALK = DATA / "results/gate_faithful_walk7_1100.json"
IMAGES = {
    "e": ("r2_e_o2", "e8d9b91031a804f05d5d4f26960c5a48d8131605a047148ec6fb737be3e66b11"),
    "f": ("r3_o3", "ff751b717bd90db454b7d61e06184d57eba5fa257a313f65666d4b3fbf05025e"),
}
STREAMS = {
    "e": "02a89a59783bd3d31093e3e90d0c381ad4ca084fabc97d37be0bcacc1c90e4d3",
    "f": "b3bd90c6b7d0672ee800c5ae24715c12d6d03ff3bde203d9f644f040af27a875",
}


def configure(a):
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) >= 24:
        def group(offset):
            return ",".join(map(str, cores[offset:offset+8]))
        os.environ["NS14_HASH_CPUS"] = group(8)
        os.environ["NS14_DRAFT_CPUS"] = group(16)
        os.sched_setaffinity(0, cores[:8])
    os.environ.update(NS_PUSH_INPUT=str(int(a.push)), NS_GATE_FRAME="1", NS_FRAME_HZ=str(a.hz),
                      NS_FRAME_STDIN=str(int(a.stdin)), NS_SAMPLE_INPUT=str(int(a.sample)), NS14_SLOT_POOL="1",
                      NS13_ASYNC_CLOSE="0", NS_NO_FINAL_CKPT="1", NS_DRAFT_PROC="1",
                      NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4",
                      NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1", NS_HOST_NATIVE="1",
                      NS11_REC="1", NS14_HASH_ASYNC="1", NS15_LIVE_DRAFT="0",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    import torch
    if not torch.version.hip:
        raise RuntimeError("this benchmark requires PyTorch for ROCm")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx942":
        raise RuntimeError("this wave64 port was tested on gfx942 only")
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    os.environ.setdefault("RV_HOSTCXX", "g++")
    os.environ.setdefault("RV_HOSTCC", "gcc")
    return dict(device=torch.cuda.get_device_name(0), arch=arch, torch=torch.__version__,
                hip=torch.version.hip, available_cpus=len(cores))


def summarize(r, want, a):
    frames = r["frames_verified"]
    if not (r["exact"] and r["seed"]["boot"] and len(frames) == a.frames
            and r["image_sha256"] == IMAGES[a.image][1]
            and r["fingerprint"] == "8b5d4fe1c21ba359"):
        raise RuntimeError("run failed verification or frame count")
    for i, frame in enumerate(frames):
        if frame["k"] != i or frame["sha256"] != want[i]:
            raise RuntimeError(f"first frame mismatch at {i}")
    if not a.stdin and a.frames == 1100 and r["stream_sha256"] != STREAMS[a.image]:
        raise RuntimeError("boot stream changed")
    dt = [b["ready_ns"] - x["release_ns"] for x, b in zip(frames, frames[1:])]
    if min(dt) <= 0:
        raise RuntimeError("invalid frame timing")
    def p99(values):
        return round(sorted(values)[math.ceil(len(values)*.99)-1]/1e6, 3)
    elapsed = frames[-1]["release_ns"] - frames[0]["release_ns"]
    result = dict(frames_equal=len(frames), intervals=len(dt), target_hz=a.hz,
                  fps_after_first=round(1e9*len(dt)/elapsed, 3), service_p99_ms=p99(dt),
                  stream_sha256=r["stream_sha256"], tokens=r["tokens"])
    if a.hz:
        late = [f["ready_ns"] - f["deadline_ns"] for f in frames[1:]]
        result.update(missed=sum(x > 0 for x in late), worst_late_ms=round(max(0,max(late))/1e6,3))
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", choices=IMAGES, default="f")
    p.add_argument("--frames", type=int, default=1100)
    p.add_argument("--hz", type=float, default=35, help="0 for unpaced")
    p.add_argument("--effects", action="store_true", help="replay each nonempty sampled batch with its events omitted")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true", help="receive events independently of frame requests")
    mode.add_argument("--stdin", action="store_true", help="request one batch per line, then check with CPU")
    mode.add_argument("--sample", action="store_true", help="sample available stdin events without waiting")
    p.add_argument("--out", required=True, type=Path, help="new directory")
    a = p.parse_args()
    if not 2 <= a.frames <= 1100 or not math.isfinite(a.hz) or a.hz < 0:
        p.error("choose 2 to 1100 frames and a finite nonnegative rate")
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
    image, sha = IMAGES[a.image]
    if a.stdin:
        keys = a.out.resolve() / "input.bin"
        keys.write_bytes(record(0, b"\xff\x00"))
        want = None
    else:
        keys = "walk_7"
        want = {x.get("k", x.get("frame")): x["sha256"] for x in json.loads(WALK.read_text())["frames"]}
    args = dict(img=DATA / "images" / (image+".c4img"), expect=sha, compact=True,
                planar="word", keys=str(keys), frames=a.frames)
    with contextlib.ExitStack() as stack:
        if a.push:
            log = stack.enter_context((a.out/"verifier.log").open("w"))
            stack.enter_context(contextlib.redirect_stdout(log))
        stack.callback(fastdraft.unlink_slot_pool)
        stack.callback(gc.collect)
        r = ef.gpu("fp32", "boot", a.out, dev="cuda:0", chunk=16_800_000,
                   evaluator="v14", pipe=True, want=want, **args)
    if a.stdin:
        ref = ef.reference(log=lambda _: None, **args)
        (a.out / "cpu.json").write_text(json.dumps(ref))
        want = {x["frame"]: x["sha256"] for x in ref["frames"]}
    report = summarize(r, want, a)
    report.update(env, first_ready_s=round((r["frames_verified"][0]["ready_ns"]-start)/1e9, 3))
    text = json.dumps(report, indent=2)
    (a.out / "verified.json").write_text(text+"\n")
    print(text, flush=True)
    if a.effects:
        from .input_effect import measure
        print(json.dumps(measure(a.out)))


if __name__ == "__main__":
    main()
