"""Regenerate the 'Test jobs' section of docs/STATUS_MAP_2026_11_23.md from the proof queue state."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jobs
Q = os.path.expanduser('~/c4_runs/proof_queue')
BASIS = {'fp64-selfemu-depth3-machine': '1,437,850 steps, 55 min unloaded', 'fp64-ownforward-loopsum': '5,437 s unloaded',
         'fp64-ownforward-array': '12,295 s unloaded', 'fp64-ownforward-divide': 'never run on fp64',
         'fp32-corpus1096': '2,307 s (package log)', 'fp32-selfemu-depth2': '29,341 steps + ALU battery at 13-43 steps/s',
         'fp32-doom-100k': '12.7 steps/s at 2 threads (smoke) -> ~7,900 s',
         'q05b-battery-gpu': '1,831 tokens; GPU (CPU `api.check` 0.83 s/token)',
         'q05b-corpus88-gpu': '130,218 tokens; CPU would be ~30 h, so GPU'}
rows = ['| job | state | timeout | result / cost basis |', '|---|---|---|---|']
for j in jobs.JOBS:
    jid = j['id']; st = '?'; res = BASIS.get(jid[5:], '')
    if os.path.exists(f'{Q}/done/{jid}.json'):
        d = json.load(open(f'{Q}/done/{jid}.json'))
        st = ('PASS' if d['verdict'] == 'PROVEN' else d['verdict']) + ' ' + d['finished'][5:16]
        res = f"{d['wall_s']:.0f} s — " + d['detail'][:110].replace('|', '/')
    elif os.path.exists(f'{Q}/running/{jid}.json'): st = 'RUNNING'
    elif os.path.exists(f'{Q}/pending/{jid}.json'): st = 'QUEUED'
    rows.append(f"| {jid[5:]} | {st} | {j['timeout_s']:,} s | {res} |")
p = os.path.join(HERE, '..', '..', 'docs', 'STATUS_MAP_2026_11_23.md'); t = open(p).read()
s = t.index('## Test jobs'); e = t.index('## Footnotes')
head = t[s:].split('\n\n')[0:2]
t = t[:s] + '\n\n'.join(head) + '\n\n' + '\n'.join(rows) + '\n\n' + t[e:]
open(p, 'w').write(t)
print('\n'.join(rows))
