"""Round 8 (exploration): per opcode family class and per opcode, which step-row heads have an output lane live on the
row (END-live and class-live).  *[draft -- AI-written, pending review]*"""
import json
import sys

sys.path.insert(0, '.')
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.doom_run import build_net  # noqa: E402
from c4_min.minparam_frames.gpu_frames8 import role_classes  # noqa: E402
from c4_min.minparam_frames.gpu_frames9 import step_classes  # noqa: E402
from c4_min.minparam_frames.proofs import check_steps as CS  # noqa: E402

spec, net = build_net(sys.argv[1] if len(sys.argv) > 1 else 'fp32')
cl, _ = role_classes(spec, None)
end = [c for c in cl if c['role_lane'] == spec.step_lane][0]
el = set(end['live'])
cm, F, forced = step_classes(spec, None)
heads = [(s, h) for s, L in enumerate(spec.sub) for h in L if isinstance(h, Head) and h.name in set(end['needed'])]
for m in cm:
    live = set(m['live']) & el
    hs = [h.name for s, h in heads if s > F and any(l in live for od in h.o for l, _ in od)]
    print(m['name'], len(m['ops']), 'heads after F live:', len(hs), [x for x in hs if 'memory' in x][:20])
print('END needed heads', sorted(n for n in end['needed'] if '#' in n and any(n == h.name for _, h in heads)))
