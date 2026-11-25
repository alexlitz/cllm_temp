"""Paging/compaction schedule of the real driver with a perfect stand-in model (RefEngine):
rebuilds, page misses, prefill tokens, max context, for a choice of budgets.  No weights.

    python3 simulate_schedule.py --task compile --src loop --frame-tokens 23000 --code-tokens 8800 --page 16 --rsp --rz
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from c4_min import autonomous_qwen05b_divmod_base as A        # noqa: E402
from c4_min import paged_longrun as PL                         # noqa: E402
from c4_min import selfhost_05b as SH                          # noqa: E402
from c4_min.run_selfhost_05b import Expected, SRCS             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="compile")
    ap.add_argument("--src", default="oneliner")
    ap.add_argument("--frame-tokens", type=int, default=23000)
    ap.add_argument("--code-tokens", type=int, default=8800)
    ap.add_argument("--page", type=int, default=16)
    ap.add_argument("--rsp", action="store_true")
    ap.add_argument("--rz", action="store_true")
    ap.add_argument("--prefetch", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=10**8)
    ap.add_argument("--max-seconds", type=float, default=1e9)
    a = ap.parse_args()
    if a.task == "compile":
        code, _m, info = SH.compiler_image(SRCS[a.src][0])
    else:
        from c4_min import doom_image_05b as DI
        code, info = DI.load()
    exp = Expected(code, a.max_frames + 1)
    cfg = PL.PagedConfig(frame_tokens=a.frame_tokens, code_tokens=a.code_tokens, page=a.page,
                         drop_popped_stack=a.rsp, drop_zero_bytes=a.rz, prefetch=a.prefetch)
    t0 = time.time()
    r = PL.run_paged(A, PL.RefEngine(exp.get), code, cfg, max_frames=a.max_frames,
                     max_seconds=a.max_seconds)
    print(json.dumps(dict(task=a.task, src=a.src, cfg=vars(cfg), frames=r.frames, halted=r.halted,
                          termination=r.termination, rebuilds=r.rebuilds, page_misses=r.page_misses,
                          compactions=r.compactions, prefill_tokens=r.prefill_tokens,
                          prefill_per_frame=round(r.prefill_tokens / max(1, r.frames), 1),
                          max_context=r.max_context, max_kept_frames=r.max_kept_frames,
                          max_resident=r.max_resident, sim_seconds=round(time.time() - t0, 1))))


if __name__ == "__main__":
    main()
