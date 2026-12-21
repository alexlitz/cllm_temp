"""Round 8 (exploration): per frame role class, which heads it can be a support row of, and which heads it needs.
*[draft -- AI-written, pending review]*"""
import sys

sys.path.insert(0, '.')
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402
from c4_min.minparam_frames.gpu_frames8 import role_classes  # noqa: E402

spec, net = build_net('fp32')
cl, checks = role_classes(spec, None)
for c in cl:
    print(c['cls'], 'step' if c.get('step') else '', 'support:', c['support'], 'needed heads:',
          [n for n in c['needed'] if '#' in n and n.split('#')[0] in ('marker', 'gather_byte', 'gather_flag', 'prog_byte',
                                                                        'prog_op', 'instart', 'fetch', 'emit', 'memory')])
print('checks', checks)
