"""Round 8: dump the frame network's sublayer structure (heads, support kind, query kind, depth of K/V reads).
*[draft -- AI-written, pending review]*"""
import sys
import time

sys.path.insert(0, '.')
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402

kind = sys.argv[1] if len(sys.argv) > 1 else 'fp32'
t = time.time()
spec, net = build_net(kind)
print('built', round(time.time() - t, 1), 'lanes', len(spec.lanes), 'sub', len(spec.sub), 'fp',
      spec.fingerprint()[:8], 'step_lane', spec.step_lane)
for i, L in enumerate(spec.sub):
    if not L:
        continue
    if i % 2 == 0:
        for h in L:
            kr = sorted({spec.ready[l] for d in h.k for l, _ in d[0]} | {spec.ready[l] for d in h.v for l, _ in d})
            ql = sorted({l for d in h.q for l, _ in d[0]})
            qr = sorted({spec.ready[l] for l in ql})
            print(f'A{i:3d} {h.name:26s} role={h.role:9s} step={int(h.step)} sup={h.support:4s} rho={h.rho:g} '
                  f'dcap={h.dcap} nq={len(h.q)} nv={len(h.v)} kvready={kr[-3:]} qready={qr[-2:]} qconst={not ql}')
    else:
        ns = sum(not u.step for u in L)
        st = sum(u.step for u in L)
        print(f'F{i:3d} units ns={ns} step={st}')
