"""Long-input gate on the v5 + I/O build with delivery-relative input (docs/REBUILD_05B_V5_UNBOUNDED.md §12).

A straight-line reader reads every stdin word of a delivery with LI (one LI frame per 4 input bytes: the frame's
AX tokens ARE the bytes read, so comparing every emitted token with the reference checks every input byte), adds
it into a running sum, reads the delivery's flag row, and issues a READ request (neural mode: T_TOOL_CALL) for
the next delivery until EOF.  The host answers each request by placing the next delivery at input rows DLEN..
(here DLEN = 0), at the positions that delivery would have in a prompt; nothing is re-prefilled.

  python -m c4_min.run_v5_long_input --npz V5IO.sparse.npz --deliveries 100 --block 1020 [--jump J]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v5_long_input', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
os.environ['LLMVM_IO_DELIVERY'] = 'relative'
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)
import torch  # noqa: E402


def reader_program(isa, IO, block):
    """sum of the delivery's words; flag row at index `block`; READ for more; HALT with the sum at EOF."""
    assert block % 4 == 0
    P = []
    P.append(("IMM", 0))                                     # AX = sum = 0
    start = len(P)
    for k in range(block // 4):
        P += [("PSH", 0), ("IMM", IO.STDIN_BASE + 4 * k), ("LI", 0), ("ADD", 0)]
    P += [("PSH", 0), ("IMM", IO.FLAG_BASE + block), ("LC", 0), ("PSH", 0), ("IMM", IO.FLAG_EOF), ("EQ", 0)]
    bnz = len(P)
    P.append(("BNZ", 0))
    P += [("READ", 0), ("IMM", 0), ("ADD", 0), ("JMP", start)]
    done = len(P)
    P += [("IMM", 0), ("ADD", 0), ("HALT", 0)]
    P[bnz] = ("BNZ", done)
    return isa.assemble(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--deliveries', type=int, default=100)
    ap.add_argument('--block', type=int, default=1020, help='input bytes per delivery (multiple of 4, < N_MAX)')
    ap.add_argument('--seed', type=int, default=20261205)
    ap.add_argument('--jump', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--log-every', type=int, default=2000)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--checkpoint', help='resumable state file (pickle); resumed if present')
    ap.add_argument('--checkpoint-every', type=float, default=900.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.environ['LLMVM_05B_NPZ'] = a.npz
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_oracle as O
    from c4_min import isa
    EP = IO.EP
    code = reader_program(isa, IO, a.block)
    rng = random.Random(a.seed)
    data = [bytes(rng.randrange(256) for _ in range(a.block)) for _ in range(a.deliveries)]
    dels = [[IO.T_IS(b) for b in d] + [IO.T_IEOF if k == a.deliveries - 1 else IO.T_IE] for k, d in enumerate(data)]
    t0 = time.perf_counter()
    blocks = [list(x) for x in dels[1:]]
    ref = O.run(code, 'neural', dels[0], on_request=lambda m, st: blocks.pop(0) if blocks else [IO.T_IEOF],
                max_steps=10 ** 8)
    exp = ref['tokens']
    want_sum = 0
    for d in data:
        for k in range(0, a.block, 4):
            want_sum = (want_sum + int.from_bytes(d[k:k + 4], 'little')) & 0xFFFFFFFF
    assert ref['status'] == 'halted' and ref['exit'] == want_sum, (ref['status'], ref['exit'], want_sum)
    print(json.dumps(dict(instructions=len(code), deliveries=a.deliveries, input_bytes=a.block * a.deliveries,
                          expected_tokens=len(exp), steps=ref['steps'], ref_seconds=round(time.perf_counter() - t0, 1))),
          flush=True)
    prompt = IO.build_prompt_io(code, dels[0], v5=True)
    if a.device.startswith('cuda'):
        while torch.cuda.mem_get_info(torch.device(a.device))[0] < 4 * 2 ** 30:
            time.sleep(30)
    vm = FQ.LeanVM(npz=a.npz, device=a.device)
    b = UB.BoundedVM(vm, EP, evict=True, jump=a.jump)
    b.io = IO
    meta = json.loads(open(a.npz + '.json').read())
    fr = meta.get('fetch_readout') or {}
    b.readout_group = (int(fr.get('layer', 1)), int(fr.get('kv_group', 0)))
    b.blocks = [list(x) for x in dels[1:]]
    b.keep_input_rows = True
    b.progress = True
    b.checkpoint = a.checkpoint
    b.checkpoint_every = a.checkpoint_every
    t1 = time.perf_counter()
    got = b.run_spec(prompt, code, exp, len(exp) + 70, EP.T_HALT, log_every=a.log_every)
    dt = time.perf_counter() - t1
    bad = FQ.first_diff(got, exp)
    rep = dict(npz=a.npz, weights=vm.info['state_dict_sha256'], instructions=len(code), deliveries=a.deliveries,
               block=a.block, input_bytes=a.block * a.deliveries, tokens=len(exp), emitted=len(got), steps=ref['steps'],
               exact=bad is None, first_bad=bad, exit=ref['exit'], requests=getattr(b, 'requests', 0),
               reference_requests=len(ref['appended']), delivered_rows=b.input_total, jump=a.jump,
               last_position=int(b.row_pos[-1]), input_row_positions=[int(b.input_start), int(b.input_start + a.block)],
               max_cached_rows=b.max_cached, live_bytes=len(b.latest), seconds=round(dt, 1), resumed_from=getattr(b, 'resumed_from', None),
               tok_s=round(len(got) / max(dt, 1e-9), 1), timeline=b.timeline)
    print(json.dumps({k: v for k, v in rep.items() if k != 'timeline'}), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
