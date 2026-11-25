"""Reference-only measurements for 0.5B self-host (no model).

For each self-host test program: run the memory-I/O compiler image on the streaming
byte reference, check the returned bytecode equals the host compiler's, and measure what
the 0.5B would need: steps, tokens, distinct PCs, and the compaction live set over time
(the real ``select_frames`` on reference store metadata).

    python3 analysis/selfhost_05b/measure_reference.py [--src oneliner] [--limit 9000]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from c4_min import selfhost_05b as SH                       # noqa: E402
from c4_min.autonomous_longrun import FrameMeta, select_frames   # noqa: E402

SRCS = {
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}


def simulate_compaction(trace, limit_frames):
    """Driver-equivalent selection on reference metadata.  Compaction when the frame
    region reaches ``limit_frames``; returns the kept-set sizes after each compaction."""
    context, writer, kept_hist = [], {}, []
    for n, st in enumerate(trace, 1):
        is_store = st["mrow"] is not None
        m = FrameMeta(n, [], is_store)
        if is_store:
            m.addr, m.width = st["mrow"][0], st["width"]
            for j in range(m.width):
                writer[(m.addr + j) & 0xFFFFFFFF] = n
        context.append(m)
        if len(context) >= limit_frames:
            keep = set(select_frames(context, set(writer.values()), tail=3))
            context = [c for c in context if c.index in keep]
            kept_hist.append(len(context))
            if len(context) >= limit_frames:
                return kept_hist, "live_set_too_large", n
    return kept_hist, "ok", len(trace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=list(SRCS))
    ap.add_argument("--limit-frames", type=int, default=10**9)
    ap.add_argument("--out", default=str(Path(__file__).with_name("results") / "reference_measure.json"))
    a = ap.parse_args()
    res = {}
    for name in a.src:
        src, want = SRCS[name]
        t0 = time.time()
        code, mem, info = SH.compiler_image(src)
        trace = list(SH.ref_stream(code, 5_000_000))
        memory = SH.ref_stream.memory
        got_words, got_data = SH.read_result(memory)
        host_words, host_data = SH.host_compile(src)
        halted = bool(trace and trace[-1]["halt"])
        pcs = sorted({st["ipc"] for st in trace})
        stores = [st for st in trace if st["mrow"] is not None]
        latest = {}
        for k, st in enumerate(trace, 1):
            if st["mrow"] is not None:
                for j in range(st["width"]):
                    latest[(st["mrow"][0] + j) & 0xFFFFFFFF] = k
        live_frames = len(set(latest.values()))
        hist, verdict, at = simulate_compaction(trace, a.limit_frames)
        r = dict(program_instructions=len(code), image=info, steps=len(trace), halted=halted,
                 exit_ax=trace[-1]["ax"] if trace else None,
                 bytecode_equal=(got_words == host_words and got_data == host_data),
                 ncode=len(got_words), ndata=len(got_data),
                 tokens=35 * len(trace), distinct_pcs=len(pcs), store_frames=len(stores),
                 sc_frames=sum(1 for st in stores if st["width"] == 1),
                 written_bytes=len(latest), latest_writer_frames_at_exit=live_frames,
                 compaction=dict(limit_frames=a.limit_frames, verdict=verdict, at_step=at,
                                 max_kept=max(hist) if hist else None,
                                 compactions=len(hist)),
                 seconds=round(time.time() - t0, 1))
        res[name] = r
        print(name, json.dumps(r))
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
