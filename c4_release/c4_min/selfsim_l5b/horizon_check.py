"""horizon_check.py -- the bounded fp64 frame build's memory-read horizon, on the CPU evaluator.
*[draft -- AI-written, pending review]*

Target addsi (IMM 300; PSH; IMM 42; SI; IMM 300; LI; HALT): SI stores 42 at 300 (step 4), LI reads
mem[300] (step 6; 300 is not the stack top, so the read goes through a memory head).
Teacher-forced core.Runner (fast); after the SI frame, every cached memory-head entry is aged by D
rows (its stored row r_i -> r_i - D), so the LI reads a word last written D (+ a few) rows earlier.
The network's own next tokens are compared with the reference stream for D around 2^34.

    python horizon_check.py --kind fp64 [--unbounded]
"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "c4_release", ROOT / "hf_release/c4-vm-minflop", ROOT / "c4_release/tests"):
    sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--unbounded", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    from c4_min import isa
    from c4_min.minparam_frames import codec as C, run as R
    from c4_min.minparam_frames.core import Runner
    P = [isa.Instr(isa.IMM, 300), isa.Instr(isa.PSH, 0), isa.Instr(isa.IMM, 42), isa.Instr(isa.SI, 0),
         isa.Instr(isa.IMM, 300), isa.Instr(isa.LI, 0), isa.Instr(isa.HALT, 0)]
    ref, exp = R.reference_tokens(P)
    spec, comp = R.get_net(a.kind, unbounded=a.unbounded)
    prompt = [t - C.VBASE for t in C.build_prompt(P)]
    expl = [t - C.VBASE for t in exp]
    F = C.FRAME
    res = []
    for D in [2 ** 34 - 10 ** 6, 2 ** 34 - 1000, 2 ** 34 - 200, 2 ** 34 - 100, 2 ** 34 - 60, 2 ** 34 - 35,
              2 ** 34, 2 ** 34 + 35, 2 ** 34 + 100, 2 ** 34 + 10 ** 6, 2 ** 35]:
        run = Runner(comp, mode="fast", step_lane="ROLE_END_0")
        for t in prompt:
            nxt = run.feed(t)
        bad = None
        for i in range(len(expl)):
            if nxt != expl[i]:
                bad = dict(index=i, step=i // F, offset=i % F, got=int(nxt), expected=expl[i])
                break
            if i == 4 * F:                           # after the SI frame (its store entry is the END row)
                for li, lc in enumerate(run.cache):
                    if lc is None:
                        continue
                    for hi, c in enumerate(lc):
                        if comp.layers[li][1]["heads"][hi]["h"].role != "memory":
                            continue
                        for b in [c["ents"]] + list(c["cam"].values()):
                            b[:] = [(e[0] - D,) + tuple(e[1:]) for e in b]
            if expl[i] == C.L_HALT:
                break
            nxt = run.feed(expl[i])
        res.append(dict(D=D, D_minus_2_34=D - 2 ** 34, exact=bad is None, first_bad=bad))
        print(json.dumps(res[-1]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(dict(kind=a.kind, unbounded=a.unbounded, fingerprint=spec.fingerprint()[:8],
                                         results=res), indent=1))


if __name__ == "__main__":
    main()
