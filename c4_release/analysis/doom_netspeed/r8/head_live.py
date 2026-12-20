"""Round 8 (exploration): per opcode, which step-row HEADS are live when heads join the backward closure
(a step head is needed iff it writes a lane that is live; only then are its q reads sinks).
*[draft -- AI-written, pending review]*  Informational; the proof is proofs/check_heads_live.py."""
import json
import sys
import time

sys.path.insert(0, '.')
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402
from c4_min.minparam_frames.proofs import check_steps as CS  # noqa: E402
from c4_min.minparam_frames.proofs import check_premise_h as PH  # noqa: E402

kind = sys.argv[1] if len(sys.argv) > 1 else 'fp32'
t0 = time.time()
spec, plan = CR.build(kind)
skip, _ = PH.skip_fn(spec)
fails = []
hb, checks, _ = CR.head_bounds(spec, plan, skip, fails)
toks = CR.token_sets(spec)[("END", 0)]
ol = CS.opc_lanes(spec)
F = CS.fetch_sublayer(spec, ol)
out = {}
for o in ol:
    r, snap = CS.analyse_op(spec, plan, o, ol, F, toks, hb, fails)
    zs = set(r["zero"])
    zl = {l for l in spec.lanes if all(CR.is_zero_iv(st[l]) for st in snap)}
    fin = snap[-1]
    logit = {t: CR.pre_iv(spec.unembed[t][0], spec.unembed[t][1], fin, False, spec.dtype) for t in spec.out_ids}
    best_lo = max(v[0] for v in logit.values())
    cand = [t for t in spec.out_ids if logit[t][1] >= best_lo]
    # sinks WITHOUT every head's q: role/opc lanes, unembedding candidates, k/v/flag reads of heads the row supports
    sinks = set(CR.role_lanes(spec)) | set(ol)
    for t in cand:
        sinks.update(l for l, _ in spec.unembed[t][0])
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                sinks.update(l for l, _ in c.k[c.flag_dim][0])
                fiv = CR.pre_iv(c.k[c.flag_dim][0], c.k[c.flag_dim][1], snap[s], False, spec.dtype)
                if not (fiv[0] == 0.0 and fiv[1] == 0.0):
                    sinks.update(CR.kv_reads(c))
    live = {l for l in sinks if l not in zl}
    cells = [(s, c) for s, L in enumerate(spec.sub) for c in L]
    needed = set()
    changed = True
    while changed:
        changed = False
        for s, c in reversed(cells):
            if c.name in needed or c.name in zs:
                continue
            if not isinstance(c, Head) and not c.step and s <= F:
                pass
            if any(l in live for l in CR.writes(c)):
                needed.add(c.name)
                new = {l for l in (CR.q_reads(c) if isinstance(c, Head) else CR.reads(c)) if l not in zl} - live
                if new:
                    live |= new
                    changed = True
    heads = sorted(c.name for s, c in cells if isinstance(c, Head) and c.name in needed)
    nstep = sorted(c.name for s, c in cells if not isinstance(c, Head) and c.step and c.name in needed)
    out[o] = dict(heads=heads, n_heads=len(heads), step_cells=len(nstep), live=len(live))
    mem = [h for h in heads if h.startswith('memory')]
    print(o, len(heads), 'mem', len(mem), 'cells', len(nstep), 'live', len(live), round(time.time() - t0), flush=True)
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else '/dev/shm/w8ns8/head_live.json', 'w'), indent=1)
