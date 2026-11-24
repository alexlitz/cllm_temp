"""Summarize run_vm_divmod_battery JSONL checkpoints: exact counts, failure classes."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path


def load(paths):
    shards, headers = {}, []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            if r['kind'] == 'header':
                headers.append(r)
            elif r['kind'] == 'shard':
                shards[(Path(p).name, r['shard_start'])] = r   # last write wins on resume
    return headers, list(shards.values())


def classify(f):
    a, b = f['a'], f['b']
    if b == 0: return 'b=0'
    if a < b: return 'a<b'
    if a == b: return 'a==b'
    bl = b.bit_length()
    return f'b bits {((bl - 1) // 4) * 4 + 1}-{((bl - 1) // 4) * 4 + 4}'


def main(paths):
    headers, shards = load(paths)
    pairs = sum(s['pairs'] for s in shards); programs = sum(s['programs'] for s in shards)
    passed = sum(s['passed'] for s in shards)
    fails = [f for s in shards for f in s['fails']]
    pair_fail = {(f['a'], f['b']) for f in fails}
    out = dict(files=len(paths), shards=len(shards), pairs=pairs, programs=programs, passed=passed,
               failed_programs=len(fails), pairs_with_any_failure=len(pair_fail),
               pairs_fully_exact=pairs - len(pair_fail),
               by_op=dict(Counter(f['op'] for f in fails)),
               by_first_bad=dict(Counter(f"step{f['step']}/off{f['offset']}/{f['field']}" for f in fails)),
               by_class=dict(Counter(classify(f) for f in fails)),
               wall_seconds=round(sum(s['wall'] for s in shards), 1), forwards=sum(s['forwards'] for s in shards),
               channels=sorted({h['allocated_channels'] for h in headers}),
               batch_sizes=sorted({h['batch_size'] for h in headers}),
               examples=[dict(op=f['op'], a=hex(f['a']), b=hex(f['b']), got=hex(f['final_ax'] or 0),
                              want=hex(f['expected']), step=f['step'], offset=f['offset'],
                              got_token=f['got_token'], expected_token=f['expected_token']) for f in fails[:25]])
    print(json.dumps(out, indent=1))
    return out, fails


if __name__ == '__main__':
    main(sys.argv[1:])
