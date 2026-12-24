"""Round 13: the cell / head names the round-12 controls address, per build.  *[draft -- AI-written, pending review]*

Round 12's control commands name fp32 cells (`instart#158`, `in_addr#161`, `square#188`).  The same cells of another
build have other numbers; they are found here from the spec by role and by their ORDINAL among the input-row kernel's
closure cells of that role (fp32: the values round 12 used -- asserted).

    python names13.py [kind ...]
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# ordinal of the control's cell among the closure's cells with that name prefix, in creation order
ORD = dict(instart=0, in_addr=0, square=0)
FP32 = dict(instart="instart#158", in_addr="in_addr#161", square="square#188")
_memo = {}


def in_names(kind):
    """{'instart': head name, 'in_addr': cell name, 'square': cell name} of the build (the input-row kernel's closure)"""
    if kind in _memo:
        return _memo[kind]
    os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
    for p in (str(ROOT), str(ROOT.parent / "hf_release/c4-vm-minflop"), str(ROOT / "tests")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.doom_run import build_net
    spec, _ = build_net(kind)
    mem = next((s, x) for s, L in enumerate(spec.sub) for x in L if isinstance(x, Head) and x.role == "memory")
    hi, own = mem
    # the closure of gen14.in_plan, from the spec alone: non-step cells before the memory head that (transitively)
    # write a lane the owner's K / V maps or a role lane read
    need = {l for rd, _ in own.k for l, w in rd if float(w) != 0.0} | {l for rd in own.v for l, w in rd if float(w) != 0.0}
    need |= {l for l in spec.lanes if l.startswith("ROLE_")}
    inc = []
    for li in range(hi - 1, -1, -1):
        for x in spec.sub[li]:
            if x.step:
                continue
            if isinstance(x, Head):
                ws = {l for od in x.o for l, w in od if float(w) != 0.0}
                rs = {l for rd, _ in x.q for l, w in rd if float(w) != 0.0}
            else:
                ws = {l for l, w in x.out if float(w) != 0.0}
                rs = {l for l, w in list(x.w) + list(x.gw) + [y for kw, _ in x.keys for y in kw] if float(w) != 0.0}
            if ws & need:
                inc.append((li, x.name))
                need |= rs
    inc = sorted((n for _, n in inc), key=lambda n: int(n.split("#")[1]))       # (creation order: the name's number)
    out = {}
    for pre, k in ORD.items():
        c = [n for n in inc if n.split("#")[0] == pre]
        assert len(c) > k, (kind, pre, c)
        out[pre] = c[k]
    out["_all"] = {pre: [n for n in inc if n.split("#")[0] == pre] for pre in ORD}
    if kind == "fp32":
        assert {k: out[k] for k in FP32} == FP32, out
    _memo[kind] = out
    return out


if __name__ == "__main__":
    for k in sys.argv[1:] or ["fp32", "fp64", "mixed-plan"]:
        print(k, in_names(k))
