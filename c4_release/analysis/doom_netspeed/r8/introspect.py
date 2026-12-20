"""Round 8 (exploration): the v9 runner's per-head / per-pack structures.  *[draft -- AI-written, pending review]*"""
import sys

sys.path.insert(0, '.')
import torch  # noqa: E402
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402
from c4_min.minparam_frames.doom_gpu import make_runner  # noqa: E402

spec, net = build_net('fp32')
R = make_runner(net, sys.argv[1] if len(sys.argv) > 1 else 'cuda:1', ev='v9')
print('step_ready', R._step_ready, 'nA', R.nA, 'nB', R.nB, 'xpos', R._xpos, 'elanes', R.elanes.shape, 'ETe', tuple(R.ETe.shape))
print('U5', [tuple(x.shape) if x is not None else None for x in R._U5], 'out_ids', R.out_ids.shape)
for li, L in enumerate(R.L):
    if L is None:
        continue
    if L['kind'] == 'attn':
        for hd in L['heads']:
            c = hd['cache']
            print(li, hd['h'].name, 'own', hd['own'], 'owner', getattr(c, 'owner', None), type(c).__name__, 'cam', c.cam,
                  'win', c.window, 'dcap', c.dcap, 'g', c.g, 'step', hd['step'], 'qconst', hd['qconst'] is not None,
                  'odesc5' in hd, 'rho', hd['rho'], 'K4', hd['K4'].out, hd['K4'].P, 'V4', hd['V4'].out, 'O', hd['O'].out,
                  hd['O'].P, 'Q4', hd['Q4'].out, hd['Q4'].P, 'Qg' in hd, 'cam_q' in hd and hd['cam_q'], hd.get('qscale'),
                  'outlA', hd['out4']['outlA'] is not None)
    else:
        for t, (d, C, cast) in enumerate(L['parts']):
            if li < 12 or li > 214:
                print(li, 'part', t, 'all', None if d['all'] is None else int(d['all']['H']), 'ns',
                      None if d['ns'] is None else int(d['ns']['H']), 'C', C, 'cast', cast,
                      'sinks', None if d['all'] is None else len(d['all']['sinks4']))
print('stackF', {k: len(v[1]) for k, v in R._stackF4.items()})
print('fused', sorted(R._fused), 'sfused', sorted(R._sfused)[:5], len(R._sfused))
print('run_first', {k: (len(v[0]) if hasattr(v[0], '__len__') else v[0]) for k, v in R._run_first.items()})
print('srun_first', sorted(R._srun_first))
