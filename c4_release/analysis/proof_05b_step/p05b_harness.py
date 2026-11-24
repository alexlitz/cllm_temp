"""Teacher-forced checking of emitted tokens on the actual sparse weights."""
from __future__ import annotations
import sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_model as PM  # noqa: E402
import p05b_spec as S   # noqa: E402

_MODELS = {}


def model(order="csr", dtype=torch.float32):
    key = (order, dtype)
    if key not in _MODELS:
        _MODELS[key] = PM.Sparse05B(order=order, dtype=dtype)
    return _MODELS[key]


def red(t):
    r = t - PM.VBASE
    r = torch.where((r >= 0) & (r < PM.NVM), r, torch.full_like(r, PM.OTHER))
    return r


def check_stream(m, prefix, suffix, n_check, batch=256, cache=None):
    """prefix: list[int] shared context EXCLUDING its last token; suffix: LongTensor [N, S]
    whose column 0 is the prefix's last token.  Checks that the argmax at suffix column c
    equals suffix[:, c+1] for the last ``n_check`` predicted columns (the row at column
    S-1 has no target, so S-1 predictions exist).  Returns dict(wrong=[(case, col, got,
    want)], min_margin=tensor[n_check])."""
    if cache is None:
        _, cache = m.forward(torch.tensor([prefix]), keep=[0], want_cache=True)
    N, Sx = suffix.shape
    cols = list(range(Sx - 1 - n_check, Sx - 1))
    wrong, minm = [], torch.full((n_check,), float("inf"), dtype=torch.float64)
    for s in range(0, N, batch):
        ids = suffix[s:s + batch]
        lg = m.forward(ids, keep=cols, cache=cache).double()
        want = red(ids[:, [c + 1 for c in cols]])
        ref = lg.gather(-1, want[..., None])[..., 0]
        lg2 = lg.scatter(-1, want[..., None], float("-inf"))
        other, arg = lg2.max(-1)
        marg = ref - other
        bad = ~(marg > 0) | ~torch.isfinite(ref)
        for b, c in bad.nonzero().tolist():
            wrong.append((s + b, cols[c], int(arg[b, c]), int(want[b, c]), float(marg[b, c])))
        minm = torch.minimum(minm, marg.min(0).values)
    return dict(wrong=wrong, min_margin=minm, cases=N, cache=cache)


def program_stream(code, max_steps=4096):
    steps, _ = S.run(code, max_steps)
    toks = S.prompt(code)
    for st in steps:
        toks += S.frame_tokens(st)
    if steps and steps[-1]["halt"]:
        toks.append(S.T_HALT)
    return toks, len(S.prompt(code)), steps


def check_program(m, code, max_steps=4096):
    toks, npr, steps = program_stream(code, max_steps)
    ids = torch.tensor([toks])
    cols = list(range(npr - 1, len(toks) - 1))
    lg = m.forward(ids, keep=cols).double()[0]
    want = red(ids[0, npr:])
    ref = lg.gather(-1, want[:, None])[:, 0]
    other = lg.scatter(-1, want[:, None], float("-inf")).max(-1).values
    marg = ref - other
    return dict(positions=len(cols), wrong=[int(i) for i in (~(marg > 0)).nonzero()[:, 0]],
                margins=marg, steps=steps)


if __name__ == "__main__":
    from c4_min import isa
    P = isa.assemble
    m = model()
    progs = {
        "psh_add": P([("IMM", 5), ("PSH", 0), ("IMM", 7), ("ADD", 0), ("HALT", 0)]),
        "si_li": P([("IMM", 0x30), ("PSH", 0), ("IMM", 0x41), ("SI", 0), ("IMM", 0x30), ("LI", 0), ("HALT", 0)]),
        "func": P([("JSR", 4), ("HALT", 0), ("IMM", 77), ("HALT", 0), ("ENT", 0), ("LEV", 0)]),
    }
    for nm, code in progs.items():
        t = time.time()
        r = check_program(m, code)
        print(nm, r["positions"], "wrong", r["wrong"], "min margin %.4g" % float(r["margins"].min()),
              "%.2fs" % (time.time() - t))
