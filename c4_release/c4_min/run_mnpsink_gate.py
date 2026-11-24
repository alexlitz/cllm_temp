"""AR gate for the opt-in MNP-sink fix (docs/FIX_05B_STEP2_STK_BYTE.md).

Programs  IMM a; PSH; IMM b; DIV|MOD; HALT  run through the genuine token-only
batched loop validate_divmod_integrated.run_batch (input_ids + KV cache only,
each member feeds its own argmax, forward guard on); every emitted token of every
frame is compared with the reference trace afterwards.

Sets:
  failing   the 232 (a, b) pairs whose DIV and MOD programs failed in the
            vm-div-battery run (analysis/autonomous_qwen05b/mnpsink_failing_pairs.json)
  fresh     new seed: N uniform pairs + N/4 log-uniform pairs + every top byte of
            a (0..255) x 2 random pairs; DIV and MOD twin per pair
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

for key, value in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'),
                   ('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4')]:
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'c4_release'))
import numpy as np
import torch

FAILING = ROOT / 'c4_release/analysis/autonomous_qwen05b/mnpsink_failing_pairs.json'


def fresh_pairs(n_uniform, seed):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, 1 << 32, size=(n_uniform, 2), dtype=np.uint64).tolist()
    n_log = n_uniform // 4
    bits = rng.integers(0, 33, size=(n_log, 2)).tolist()
    raw = rng.integers(0, 1 << 32, size=(n_log, 2), dtype=np.uint64).tolist()
    logu = [tuple(0 if bl == 0 else ((x & ((1 << bl) - 1)) | (1 << (bl - 1))) for bl, x in zip(bs, xs))
            for bs, xs in zip(bits, raw)]
    top = []
    for hb in range(256):
        for _ in range(2):
            a = (hb << 24) | int(rng.integers(0, 1 << 24))
            top.append((a, int(rng.integers(0, 1 << 32))))
    return [tuple(p) for p in u] + logu + top


def wait_gpu(device, need_mib=4500, minutes=120):
    if not device.startswith('cuda'):
        return
    idx = int(device.split(':')[1])
    t0 = time.time()
    while time.time() - t0 < minutes * 60:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits',
                              '-i', str(idx)], capture_output=True, text=True).stdout.split(',')
        if int(out[1]) - int(out[0]) >= need_mib:
            return
        time.sleep(20)
    raise SystemExit('no free GPU memory')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=('failing', 'fresh', 'explicit'), required=True)
    ap.add_argument('--pairs-json', type=Path, help='[[a,b],...] for --set explicit')
    ap.add_argument('--model', default='autonomous_qwen05b_divmod_endpark_mnpsink')
    ap.add_argument('--n-uniform', type=int, default=800)
    ap.add_argument('--seed', type=int, default=20261124)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    import importlib
    M = importlib.import_module('c4_min.' + args.model)
    from c4_min import validate_divmod_integrated as VD
    from c4_min import validate_normanchor_base as G
    assert VD.A is M._DIVMOD
    A = VD.A
    G.A = A
    pairs = ([tuple(p) for p in json.loads(FAILING.read_text())] if args.set == 'failing'
             else [tuple(p) for p in json.loads(args.pairs_json.read_text())] if args.set == 'explicit'
             else fresh_pairs(args.n_uniform, args.seed))
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            if r.get('kind') == 'shard':
                done.add(r['shard_start'])
    wait_gpu(args.device)
    vm = M.build(device=args.device)
    sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
    from llmvm_qwen05b import sparse_io
    header = dict(kind='header', set=args.set, seed=args.seed, n_uniform=args.n_uniform, pairs=len(pairs),
                  programs=2 * len(pairs), model=args.model, mnp_sink_fix=getattr(vm, 'mnp_sink_fix', None),
                  state_dict_sha256=sparse_io.state_dict_sha256(vm.model), device=args.device,
                  batch_size=args.batch_size,
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path(M.__file__), Path(VD.__file__))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('a') as fh:
        fh.write(json.dumps(header, default=str) + '\n')
    print('header', json.dumps(header, default=str), flush=True)
    P = A.isa.assemble
    half = args.batch_size // 2
    for s in range(0, len(pairs), half):
        if s in done:
            continue
        entries = []
        for a, b in pairs[s:s + half]:
            for op in ('DIV', 'MOD'):
                want = 0 if b == 0 else (a // b if op == 'DIV' else a % b)
                code = P([('IMM', a), ('PSH', 0), ('IMM', b), (op, 0), ('HALT', 0)])
                entries.append((f'{op}:{a:#x}:{b:#x}', (code, {len(code) - 1: want})))
        t0 = time.monotonic()
        results, forwards = VD.run_batch(vm, entries)
        fails = [dict(name=n, step=r['first_bad']['step'], offset=r['first_bad']['offset'],
                      got=r['first_bad']['got_token'], want=r['first_bad']['expected_token'])
                 for n, r in results.items() if not r['ok']]
        row = dict(kind='shard', shard_start=s, programs=len(entries), passed=len(entries) - len(fails),
                   tokens_checked=sum(r['emitted_tokens'] for r in results.values()),
                   forwards=forwards, wall=round(time.monotonic() - t0, 1), fails=fails)
        with args.out.open('a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(f"shard {s}: {row['passed']}/{row['programs']} in {row['wall']}s", flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
