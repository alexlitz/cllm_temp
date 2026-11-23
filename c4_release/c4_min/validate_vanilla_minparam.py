"""Measure the reduced-vocabulary carrier without changing its forward path.

Examples::

    PYTHONHASHSEED=0 python -u c4_release/c4_min/validate_vanilla_minparam.py \
        --dtype float32 --output /tmp/vanilla-fp32.json

Reference state is computed only after autoregressive execution. Every emitted
token, including markers and zero-filled non-store fields, must match exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers.models.qwen2 import Qwen2ForCausalLM
from c4_min import vanilla_minparam as V


def cases():
    p = V.isa.assemble
    result = {
        "imm_edge": (p([("IMM", 0xffffffff), ("IMM", 0x80000000),
                         ("IMM", 0x12345678), ("HALT", 0)]), 0x12345678),
        "sum15": (p(sum(([('IMM', n), ('PSH', 0)] for n in range(1, 5)), [])
                    + [('IMM', 5)] + [('ADD', 0)] * 4 + [('HALT', 0)]), 15),
        "add_carry": (p([("IMM", 0x7fffffff), ("PSH", 0), ("IMM", 1),
                          ("ADD", 0), ("HALT", 0)]), 0x80000000),
        "add_wrap": (p([("IMM", 0xffffffff), ("PSH", 0), ("IMM", 1),
                         ("ADD", 0), ("HALT", 0)]), 0),
        "sub_underflow": (p([("IMM", 3), ("PSH", 0), ("IMM", 10),
                              ("SUB", 0), ("HALT", 0)]), 0xfffffff9),
        "jmp": (V._programs()["jmp"], 1),
        "bz_taken": (V._programs()["bz_taken"], 0),
        "bz_not": (V._programs()["bz_not"], 6),
        "halt_only": (p([('HALT',0)]),0),
        "func": (V._programs()['func'],0),
        "func_locals": (p([('JSR',4),('HALT',0),('NOP',0),('NOP',0),
                           ('ENT',2),('IMM',7),('LEV',0)]),7),
        "nested_calls": (p([('JSR',4),('HALT',0),('NOP',0),('NOP',0),
                            ('ENT',1),('JSR',9),('LEV',0),('NOP',0),('NOP',0),
                            ('ENT',2),('IMM',42),('LEV',0)]),42),
        "ent_zero": (p([('ENT',0),('HALT',0)]),0),
        "ent_two": (p([('ENT',2),('HALT',0)]),0),
        "ent_65": (p([('ENT',65),('HALT',0)]),0),
        "ent_negative": (p([('ENT',-1),('HALT',0)]),0),
        "legacy_straight_line_alias": (V._programs()['loop'],6),
        "countdown_three": (p([('IMM',3),('PSH',0),('IMM',1),('SUB',0),
                               ('BNZ',1),('HALT',0)]),0),
        "wide_word": (p([('IMM',0x12345678),('PSH',0),('IMM',0x89abcdef),
                         ('SI',0),('IMM',0x12345678),('LI',0),('HALT',0)]),0x89abcdef),
        "near_miss_zero": (p([('IMM',0x10004),('PSH',0),('IMM',0xdeadbeef),
                              ('SI',0),('IMM',0x10014),('LI',0),('HALT',0)]),0),
    }
    for address in (0x104,0x10004,0x01000004,0x80000004):
        result[f'address_{address:08x}']=(p([
            ('IMM',4),('PSH',0),('IMM',17),('SI',0),
            ('IMM',address),('PSH',0),('IMM',93),('SI',0),
            ('IMM',4),('LI',0),('IMM',address),('LI',0),('HALT',0)]),93)
    return result


def frame_tokens(state):
    tokens = []
    for name in V.REGS:
        value = state[name.lower()]
        tokens.append(V.M_IDS[name])
        tokens.extend(V.T_BYTE((value >> (8 * i)) & 255) for i in range(4))
    memory = state['mrow']
    tokens.append(V.T_MST if memory else V.T_MNP)
    for value in memory or (0, 0):
        tokens.extend(V.T_BYTE((value >> (8 * i)) & 255) for i in range(4))
    return tokens + [V.T_END]


def run_case(vm, code, final_ax, max_steps=20):
    calls = []
    original = vm.model.forward

    def guarded(*args, **kwargs):
        assert not args
        assert set(kwargs) == {"input_ids", "past_key_values", "use_cache"}, set(kwargs)
        assert kwargs['input_ids'].dtype == torch.long
        assert kwargs['use_cache'] is True
        assert kwargs['input_ids'].shape[0] == 1
        calls.append(kwargs['input_ids'].shape[1])
        return original(**kwargs)

    vm.model.forward = guarded
    start = time.perf_counter()
    try:
        frames, emitted, forwards, halted = V.run_program(vm, code, max_steps=max_steps)
    finally:
        vm.model.forward = original
    wall = time.perf_counter() - start
    reference = V.ref_steps(code, max_steps=max_steps)
    assert reference[-1]['ax'] == final_ax, (reference[-1]['ax'], final_ax)
    expected = sum((frame_tokens(s) for s in reference), []) + [V.T_HALT]
    first = next((i for i, (a, b) in enumerate(zip(emitted, expected)) if a != b), None)
    if first is None and len(emitted) != len(expected):
        first = min(len(emitted), len(expected))
    assert forwards == len(calls) == len(emitted)
    assert calls[0] == len(V.build_prompt(code))
    assert all(n == 1 for n in calls[1:])
    result = dict(ok=first is None, frames=len(frames), expected_frames=len(reference),
                  halted=halted, forwards=forwards, tokens=len(emitted), wall_seconds=wall,
                  final_ax=V.decode_frame_ids(frames[-1])['AX'] if frames else None,
                  expected_final_ax=final_ax, forward_guard_passed=True,
                  prompt_tokens=len(V.build_prompt(code)),
                  program=[dict(op=V.isa.NAMES[i.op],imm=i.imm) for i in code],
                  emitted_sha256=hashlib.sha256(json.dumps(emitted).encode()).hexdigest(),
                  expected_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest())
    if first is not None:
        step, offset = divmod(first, V.FRAME)
        result['first_bad'] = dict(step=step, offset=offset,
            got=emitted[first] if first < len(emitted) else None,
            expected=expected[first] if first < len(expected) else None,
            decoded_frame=V.decode_frame_ids(frames[step]) if step < len(frames) else None,
            reference=reference[step] if step < len(reference) else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dtype', choices=['float32', 'float64'], default='float32')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--include-boundary', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dtype = getattr(torch, args.dtype)
    if args.device.startswith('cuda'):
        torch.empty(0, device=args.device)  # initialize this device before resetting counters
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.perf_counter()
    vm = V.build(device=args.device, dtype=dtype)
    assert type(vm.model) is Qwen2ForCausalLM
    assert vm.model.config.intermediate_size == 3392
    assert max(vm.ffn_units.values()) <= 3392 and vm.B.D <= 896
    assert all(p.dtype == dtype for p in vm.model.parameters())
    assert vm.model.lm_head.weight.data_ptr() == vm.model.model.embed_tokens.weight.data_ptr()
    report = dict(dtype=args.dtype, device=args.device, torch_version=torch.__version__,
                  stock_class=type(vm.model).__name__, config=vm.model.config.to_dict(),
                  source_sha256=hashlib.sha256(Path(V.__file__).read_bytes()).hexdigest(),
                  validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  parameters=sum(p.numel() for p in vm.model.parameters()),
                  nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in vm.model.parameters()),
                  bands=vm.B.D, ffn_units=vm.ffn_units, build_seconds=time.perf_counter()-started,
                  tied_embeddings=True, results={}, boundary_results={})
    print('build', json.dumps({k: report[k] for k in ['dtype', 'parameters', 'nonzero_parameters', 'bands', 'build_seconds']}), flush=True)
    all_cases = cases()
    if args.only:
        assert not set(args.only) - set(all_cases), set(args.only) - set(all_cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if args.device.startswith('cuda'):
            report['peak_gpu_allocated_mib'] = torch.cuda.max_memory_allocated(args.device)/2**20
            report['peak_gpu_reserved_mib'] = torch.cuda.max_memory_reserved(args.device)/2**20
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    for name, (code, expected) in all_cases.items():
        if args.only and name not in args.only:
            continue
        result = run_case(vm, code, expected)
        report['results'][name] = result
        save()
        print(name, json.dumps(result), flush=True)
    if args.include_boundary:
        code = V.isa.assemble([('IMM', 4), ('PSH', 0), ('IMM', 17), ('SI', 0),
                              ('IMM', 0x10004), ('PSH', 0), ('IMM', 93), ('SI', 0),
                              ('IMM', 4), ('LI', 0), ('HALT', 0)])
        report['boundary_results']['address_4_vs_10004'] = run_case(vm, code, 17)
        save()
        print('boundary address_4_vs_10004', json.dumps(report['boundary_results']['address_4_vs_10004']), flush=True)
    passed = sum(r['ok'] for r in report['results'].values())
    print(f'{passed}/{len(report["results"])} supported-program gates token-exact; peak RSS {report["peak_rss_mib"]:.0f} MiB', flush=True)
    return int(passed != len(report['results']) or any(not r['ok'] for r in report['boundary_results'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
