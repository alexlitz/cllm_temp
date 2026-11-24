import json, sys
import numpy as np
z = np.load(sys.argv[1])
lay = json.loads(str(z['div_layout'])); flags = json.loads(str(z['div_flags']))
width = dict(BL=1, BH=1, UL=1, UH=1, A=8, BORROW=16, NEXT_LOW=16, NEXT_HIGH=16, VALID=15, QBIT=32)
chan = {}
for k, base in lay.items():
    for i in range(width[k]): chan[base + i] = f'{k}{i}'
for k, c in flags.items(): chan[c] = f'flag_{k}'
fw = z['forwards']; P = int(z['prompt'][0])
ref = z['cpu_b1']
for tag in ('gpu_b1', 'gpu_b16'):
    x = z[tag]
    print('==', tag, 'vs cpu_b1')
    first = None
    for fi, f in enumerate(fw):
        for L in range(x.shape[1]):
            d = np.abs(x[fi, L] - ref[fi, L])
            if d.max() > 0:
                cs = np.argsort(-d)[:6]
                if first is None:
                    first = (f, L)
                    print(' first any-diff: forward', f, 'frame offset', (f - 1) % 35, 'layer-input', L,
                          [(int(c), chan.get(int(c), '-'), float(ref[fi, L, c]), float(x[fi, L, c])) for c in cs])
                dd = {c: d[c] for c in chan if d[c] > 0}
                if dd:
                    c = max(dd, key=dd.get)
                    print(' first div-chan diff: forward', f, 'offset', (f - 1) % 35, 'layer-input', L, chan[c],
                          'cpu', float(ref[fi, L, c]), tag, float(x[fi, L, c]), 'n_div_chans', len(dd))
                    break
        else:
            continue
        break
