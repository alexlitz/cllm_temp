"""Operand battery for the canonical 0.5B VM's own DIV/MOD (radix-16 long
division composed in strict 35-token frames), on the END-anchored-park build.

For each (a, b): the 5-instruction programs  IMM a; PSH; IMM b; DIV; HALT  and
the MOD twin run through the genuine token-only loop of
validate_divmod_integrated.run_batch (input_ids only, KV cache, each member
feeds its own argmax, forward guard on).  Every emitted token of every frame is
compared with the reference trace (ref_steps: UNSIGNED 32-bit floor division,
x/0 = x%0 = 0), so a pass is full machine state at every step, not only AX.

Pair generators edge_pairs() / battery_pairs() are copied verbatim from the
standalone Newton unit (branch autonomous/divide-05b,
c4_min/autonomous_divide05b.py @ 1f1997db) so both dividers see identical inputs.

Shards with JSONL checkpoints; resumable (already-recorded shard ids skipped).
"""
from __future__ import annotations
import argparse, hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path

for key, value in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'),
                   ('OMP_NUM_THREADS', '2'), ('MKL_NUM_THREADS', '2')]:
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'c4_release'))

import numpy as np
import torch

MASK32 = 0xFFFFFFFF


# ---- copied verbatim from autonomous/divide-05b c4_min/autonomous_divide05b.py
def edge_pairs():
    """The exhaustive edge cross product: 0, +-1, INT_MIN, INT_MAX, every
    power of two and its neighbours (incl. 0x100), byte/word boundaries --
    as 32-bit patterns, every value against every value (so b = 0, b > a,
    b == a and all four sign combinations are all present)."""
    vals = {0, 1, 2, 3, 7, 10, 0xFF, 0x100, 0x101, 0xFFFF, 0x10000, 0x10001,
            0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
            0x0F0F0F0F, 0xF0F0F0F0, 0x00FF00FF, 0xA0000000, 0x12345678}
    for k in range(32):
        for d in (-1, 0, 1):
            vals.add(((1 << k) + d) & MASK32)
    vals = sorted(vals)
    return [(a, b) for a in vals for b in vals]


def battery_pairs(n_uniform, n_log, seed=20261123):
    """n_uniform pairs uniform over all 32-bit patterns (= uniformly random
    signed int32 pairs) + n_log pairs with log-uniform magnitudes (bit
    length uniform on 0..32 independently for a and b, so b = 0, b > a and
    small divisors are all well represented)."""
    rng = np.random.default_rng(seed)
    ua = rng.integers(0, 1 << 32, size=n_uniform, dtype=np.uint64)
    ub = rng.integers(0, 1 << 32, size=n_uniform, dtype=np.uint64)
    pairs = list(zip(ua.tolist(), ub.tolist()))

    def logu(n):
        bits = rng.integers(0, 33, size=n)
        raw = rng.integers(0, 1 << 32, size=n, dtype=np.uint64)
        v = []
        for bl, x in zip(bits.tolist(), raw.tolist()):
            v.append(0 if bl == 0 else ((x & ((1 << bl) - 1)) | (1 << (bl - 1))))
        return v
    pairs += list(zip(logu(n_log), logu(n_log)))
    return pairs
# ---- end copied block


FIELDS = (('PC', 0, 4), ('AX', 5, 9), ('SP', 10, 14), ('BP', 15, 19), ('STK', 20, 24),
          ('MEM_MARKER', 25, 25), ('MEM_ADDR', 26, 29), ('MEM_VAL', 30, 33), ('END', 34, 34))


def field(offset):
    return next((n for n, lo, hi in FIELDS if lo <= offset <= hi), 'HALT')


def gpu_state():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
        return [tuple(int(x) for x in line.split(',')) for line in out.strip().splitlines()]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=('edge', 'battery'), required=True)
    ap.add_argument('--n-uniform', type=int, default=200000)
    ap.add_argument('--n-log', type=int, default=60000)
    ap.add_argument('--start', type=int, default=0, help='first pair index (battery slicing)')
    ap.add_argument('--stop', type=int, default=0, help='one past last pair index (0 = all)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=128, help='programs per batched AR run')
    ap.add_argument('--out', type=Path, required=True, help='JSONL checkpoint file')
    ap.add_argument('--max-seconds', type=float, default=0, help='stop cleanly after this wall time')
    ap.add_argument('--pairs-json', type=Path, help='explicit [[a,b],...] list instead of a named set')
    ap.add_argument('--seed', type=int, default=20261123, help='battery seed (20261123 = the original run)')
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    # Import order matters: endpark registers the divmod module it wraps, and
    # the validator must bind that same module object.
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    from c4_min import validate_divmod_integrated as VD
    from c4_min import validate_normanchor_base as G
    from c4_min import byte_memory_oracle_divmod as BMO
    if os.environ.get('LLMVM_SIGNED_DIVMOD') == '1':
        assert BMO.SIGNED_DIVMOD
    assert VD.A is EP._DIVMOD, 'validator bound a different divmod module'
    A = VD.A
    G.A = A

    if args.pairs_json:
        pairs = [tuple(p) for p in json.loads(args.pairs_json.read_text())]
        set_name = 'explicit:' + args.pairs_json.name
    elif args.set == 'edge':
        pairs = edge_pairs(); set_name = 'edge'
    else:
        pairs = battery_pairs(args.n_uniform, args.n_log, seed=args.seed)
        set_name = f'battery(n_uniform={args.n_uniform},n_log={args.n_log},seed={args.seed})'
    stop = args.stop or len(pairs)
    index = list(range(args.start, stop))

    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            if row.get('kind') == 'shard':
                done.add(row['shard_start'])

    if args.device.startswith('cuda'):        # wait for free memory (shared GPUs)
        while torch.cuda.mem_get_info(torch.device(args.device))[0] < 5 * 2**30:
            time.sleep(30)
    started = time.monotonic()
    vm = EP.build(device=args.device)
    sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
    from llmvm_qwen05b import sparse_io
    weights_sha = sparse_io.state_dict_sha256(vm.model)
    model = vm.model
    # Prove WHICH build is under test (an earlier gate silently tested the plain build).
    assert len(vm.end_parks) >= 6
    header = dict(kind='header', set=set_name, pairs_total=len(pairs), slice=[args.start, stop],
                  model_module='autonomous_qwen05b_divmod_endpark', end_parks=len(vm.end_parks),
                  version=getattr(vm, 'version', 1), divide=getattr(vm, 'divide', 'v2'),
                  signed_divmod=getattr(vm, 'signed_divmod', False),
                  fixes=list(getattr(vm, 'fixes', ())),
                  state_dict_sha256=weights_sha,
                  allocated_channels=vm.B.D, layers=model.config.num_hidden_layers,
                  hidden=model.config.hidden_size, intermediate=model.config.intermediate_size,
                  parameters=sum(p.numel() for p in model.parameters()),
                  tied=model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr(),
                  batch_size=args.batch_size, device=args.device, frame=A.FRAME,
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__), Path(EP.__file__), Path(A.__file__), A._SOURCE, Path(VD.__file__))},
                  build_seconds=time.monotonic() - started, gpu_at_start=gpu_state())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('a') as fh:
        fh.write(json.dumps(header) + '\n')
    print('header', json.dumps(header), flush=True)

    P = A.isa.assemble
    half = max(1, args.batch_size // 2)          # DIV + MOD twin per pair
    for s in range(0, len(index), half):
        shard_start = index[s]
        if shard_start in done:
            continue
        if args.max_seconds and time.monotonic() - started > args.max_seconds:
            print('max-seconds reached; stopping cleanly', flush=True)
            break
        chunk = [pairs[i] for i in index[s:s + half]]
        entries = []
        for a, b in chunk:
            for op in ('DIV', 'MOD'):
                want = BMO.divmod_word(getattr(A.isa, op), a, b)   # LLMVM_SIGNED_DIVMOD selects
                code = P([('IMM', a), ('PSH', 0), ('IMM', b), (op, 0), ('HALT', 0)])
                entries.append((f'{op}:{a:#x}:{b:#x}', (code, {len(code) - 1: want})))
        t0 = time.monotonic()
        results, forwards = VD.run_batch(vm, entries)
        wall = time.monotonic() - t0
        fails = []
        for name, r in results.items():
            if not r['ok']:
                op, a, b = name.split(':')
                fb = r['first_bad']
                fails.append(dict(op=op, a=int(a, 16), b=int(b, 16), step=fb['step'], offset=fb['offset'],
                                  field=field(fb['offset']), got_token=fb['got_token'],
                                  expected_token=fb['expected_token'], final_ax=r['final_ax'],
                                  expected=list(r['expected_operator_answers'].values())[0],
                                  halted=r['halted'], frames=r['frames']))
        row = dict(kind='shard', shard_start=shard_start, pairs=len(chunk), programs=len(entries),
                   passed=len(entries) - len(fails), forwards=forwards, wall=round(wall, 2),
                   fails=fails, gpu=gpu_state())
        with args.out.open('a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(f"shard {shard_start}: {row['passed']}/{row['programs']} in {wall:.1f}s "
              f"({len(fails)} fail) rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}MiB "
              f"cuda_peak={torch.cuda.max_memory_allocated(args.device) // 2**20 if args.device.startswith('cuda') else 0}MiB",
              flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
