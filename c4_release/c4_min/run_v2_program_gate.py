"""AR gate for named programs on the llmvm-qwen2.5-0.5b package weights (docs/REBUILD_05B_V2.md).

Genuine autoregressive generation (prompt ids only, each next input = the model's own
argmax), every emitted token compared with the reference VM's serialised trace AFTER
generation.  Two paths:
  --path plain : the package's literal generate loop (run_ar on api.load_sparse(...)),
  --path lean  : the sparse lean runner (c4_min/fast_qwen05b.LeanVM, same weights).

Program specs:  asm:pshgap<N>   (IMM low-1; PSH x N; LC; HALT, low = 0x10000 - 4N)
                src:<loop_sum|loop_mix>:<n>   (validate_autonomous_longrun.LONG_SOURCES)
                base:<name>     (the builder's own battery)
    python -m c4_min.run_v2_program_gate --path lean --device cpu asm:pshgap35 asm:pshgap500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v2_program_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

from c4_min import fast_qwen05b as FQ  # noqa: E402
from c4_min import isa  # noqa: E402


def pshgap(n):
    low = 0x10000 - 4 * n
    return isa.assemble([("IMM", low - 1)] + [("PSH", 0)] * n + [("LC", 0), ("HALT", 0)])


def program(spec, A, V):
    kind, _, rest = spec.partition(':')
    if kind == 'asm' and rest.startswith('pshgap'):
        return pshgap(int(rest[6:]))
    if kind == 'src':
        from c4_min import validate_autonomous_longrun as LRV
        name, n = rest.split(':')
        src = LRV.LONG_SOURCES[name].format(n=int(n))
        return V.compile_case(dict(id=-1, desc=spec, src=src, expected=0))[0]
    if kind == 'c1096':
        e = next(e for e in FQ.entries_for(V, 'corpus1096', A) if str(e['id']) == rest)
        return e['code']
    if kind == 'base':
        return A._programs()[rest]
    raise ValueError(spec)


def wait_gpu(device, need_gib):
    if not device.startswith('cuda'):
        return
    while torch.cuda.mem_get_info(torch.device(device))[0] < need_gib * 2**30:
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='+')
    ap.add_argument('--path', choices=['plain', 'lean'], default='lean')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-steps', type=int, default=4096)
    ap.add_argument('--need-gib', type=float, default=4.0)
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A, V = FQ.load_A()
    wait_gpu(a.device, a.need_gib)
    if a.path == 'plain':
        sys.path.insert(0, str(FQ.PKG))
        from llmvm_qwen05b import api, sparse_io
        model = api.load_sparse(FQ.NPZ, device=a.device)
        weights = sparse_io.state_dict_sha256(model.cpu()) if a.device == 'cpu' else None
        gen = lambda prompt, n: A.run_ar(model, prompt, n)[0]  # noqa: E731
    else:
        vm = FQ.LeanVM(device=a.device)
        weights = vm.info['state_dict_sha256']
        gen = lambda prompt, n: vm.run_ar(prompt, n, A.T_HALT)  # noqa: E731
    rows = []
    for spec in a.specs:
        code = program(spec, A, V)
        # Byte-coherent reference (A.ref_steps; supports LC/SC); when the word-level
        # validator reference also runs the program, the two serialisations must agree.
        from c4_min import validate_autonomous_longrun as LRV
        trace = A.ref_steps(code, max_steps=a.max_steps)
        halted = bool(trace and trace[-1]['halt'])
        prompt, expected = A.build_prompt(code), LRV.expected_tokens(A, trace, halted)
        word = V.reference(code, a.max_steps, A.SP_INIT)
        if word['status'] == 'halted':
            assert LRV.expected_tokens(A, word['trace'], True) == expected, spec
        ref = dict(trace=trace, status='halted' if halted else 'not_halted',
                   word_reference=word['status'])
        t0 = time.perf_counter()
        out = gen(prompt, len(expected) + 70)
        dt = time.perf_counter() - t0
        bad = FQ.first_diff(out, expected)
        rows.append(dict(spec=spec, instructions=len(code), steps=len(ref['trace']), status=ref['status'],
                         word_reference=ref['word_reference'],
                         prompt_tokens=len(prompt), tokens=len(expected), emitted=len(out),
                         last_position=len(prompt) + len(expected) - 1, exact=bad is None,
                         first_bad_token=bad, seconds=round(dt, 1),
                         got=None if bad is None or bad >= len(out) else out[bad],
                         want=None if bad is None or bad >= len(expected) else expected[bad]))
        print(json.dumps(rows[-1]), flush=True)
    rep = dict(path=a.path, device=a.device, weights_sha256=weights, npz=str(FQ.NPZ),
               programs=len(rows), exact=sum(r['exact'] for r in rows), rows=rows)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
