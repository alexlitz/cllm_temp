"""fast == dense (bit-identical residuals and tokens) for the I/O builds on the asm I/O programs
(context = prompt + the reference frames, i.e. what the model emits per the gates; the request
program uses its final, re-prefilled input section)."""
import os, sys
from pathlib import Path
if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.io_dense_check", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min import io05b_gate as G, io05b_run as R, autonomous_qwen05b_io as IO  # noqa
from c4_min.minparam_frames import io_gate as IG, run as RR, codec as C  # noqa
from c4_min.minparam_frames.core import Runner  # noqa


def main():
    bad = []
    n = 0
    for kind in ("fp64", "fp32"):
        for mode in ("neural", "tool"):
            spec, net = IG.get_io_net(kind, mode)
            for c in G.cases(mode, ["asm"]):
                ref = R.reference(c["code"], mode, c["input"], stdin_blocks=c["blocks"],
                                  tool_runner=R.ToolRunner() if mode == "tool" else None)
                inp = list(c["input"]) + [t for _, add in ref["appended"] for t in add]
                ctx = IO.build_prompt_io(c["code"], inp) + list(ref["tokens"][:-1])
                outs = {}
                for ev in ("dense", "fast"):
                    run = Runner(net, mode=ev, step_lane="ROLE_END_0", record=True)
                    toks = [run.feed(t - C.VBASE) for t in ctx]
                    outs[ev] = (run, toks)
                eq = RR.residuals_equal(spec, outs["dense"][0], outs["fast"][0])
                same = outs["dense"][1] == outs["fast"][1]
                n += 1
                print(kind, mode, c["name"], len(ctx), eq["equal"], same, flush=True)
                if not (eq["equal"] and same):
                    bad.append((kind, mode, c["name"]))
    print(("PROOF_RESULT: PROVEN " if not bad else "PROOF_RESULT: REFUTED ")
          + f"I/O builds fp64+fp32 x neural+tool: fast == dense (bit-identical residuals and argmax at every "
          f"position) on {n} asm I/O contexts" + (f" failing {bad}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
