import json, sys, struct
d = json.load(open(sys.argv[1]))
a = {f['k']: f['sha256'] for f in d['frames']}
b = {f['k']: f['sha256'] for f in json.load(open(sys.argv[2]))['frames']}


def rd(p):
    x = open(p, 'rb').read()
    m = {}
    o = 0
    while o + 8 <= len(x):
        k, l = struct.unpack_from('<II', x, o)
        m[k] = x[o + 8:o + 8 + l]
        o += 8 + l
    return m


src = rd(sys.argv[3])
got = rd(sys.argv[4])
same = all(src.get(k, b'\xff\x00') == v for k, v in got.items())
k = d['keys']
L = k.get('latencyImmediate', {})
print(sys.argv[1].split('/')[-1], 'frames', len(a), 'rejected', d['rejected'], '== refvm', sum(1 for i in a if b.get(i) == a[i]),
      'log==source', same, 'fps', k['verifiedFpsAfterFirst'], 'p50/p95', L.get('p50Ms'), L.get('p95Ms'), flush=True)
