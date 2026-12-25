"""Generate a continuous CPU reference and compact consumed input at GPU seed boundaries."""
import argparse
import json
from pathlib import Path
from .verify_one import DATA, IMAGES, WALK


def main():
    import numpy as np
    from c4_min.minparam_frames import e1m1_faithful as ef
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--frames", type=int, default=50000)
    p.add_argument("--seeds", type=int, nargs="*", default=[2000,26000])
    a = p.parse_args()
    run = a.run
    run.mkdir(exist_ok=True, parents=True)
    name, sha = IMAGES["f"]
    prog = ef.load_program(DATA/"images"/(name+".c4img"), sha, True)
    ref = ef.FastRef(prog, ef.make_tool("walk_7", "word"))
    buf = np.empty(35*(1 << 20)+1, np.uint16)
    want = [r["sha256"] for r in json.loads(WALK.read_text())["frames"]]
    path = run/("reference.jsonl" if a.seeds else "cpu.jsonl")
    with path.open("x") as f:
        for k in range(a.frames):
            while len(ref.tool.frames) == k:
                if ref.run(1 << 20, buf)[2]:
                    raise RuntimeError("unexpected halt")
            digest = ref.tool.frames[k]
            if k < len(want) and digest != want[k]:
                raise RuntimeError(f"reference drift at {k}")
            print(json.dumps(dict(frame=k, sha256=digest, detected_at_step=ref.steps,
                                  n_input=ref.n_input)), file=f, flush=True)
            if k+1 in a.seeds:
                # Save unmodified state for restoring the running reference.
                original = ref.state()
                base = len(prog["data"])
                cur = ref.s.cur_addr
                pos = base + ref.mem.rw(cur)
                pending = ref.n_input-pos
                print(k+1, cur, pos, pending, flush=True)
                if not 4 <= pending <= 1024:
                    raise RuntimeError("expected one outstanding read")
                start = ef.C.STDIN_BASE
                tail = ref.mem.m[start+pos:start+ref.n_input].tobytes()
                ref.mem.write(start+base, bytes(ref.n_input-base))
                ref.mem.write(start+base, tail)
                ref.mem.ww(cur, 0)
                ref.s.n_input = base+pending
                ef.save_state(run/f"seed-{k+1}.pkl", ref.state(),
                              dict(translation_sha256=prog["translation_sha256"], image_sha256=sha))
                ref.load(original)


if __name__ == "__main__":
    main()
