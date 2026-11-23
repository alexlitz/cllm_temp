"""Bounded complete-token gates for the isolated phase-compensated carrier."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-u', *sys.argv],
              {**os.environ, 'PYTHONHASHSEED':'0'})
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
for key in ('USE_TF', 'USE_FLAX'):
    os.environ[key] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from c4_min import autonomous_qwen05b_phasecomp as A
from c4_min import validate_autonomous_qwen05b as G
from c4_min import validate_autonomous_byte_memory as M
from c4_min import validate_autonomous_corpus88 as C


def cases(include_long=False):
    short = G.programs()
    memory = M.programs()
    history = G.memory_history_programs()
    result = {
        'halt_only': (short['halt_only'], 0, 8),
        'near_miss_zfod': (short['near_miss_zfod'], 0, 20),
        'latest_write': (short['latest_write'], 93, 20),
        'compiled_slot_update_7': (memory['compiled_slot_update_7'][0], 57, 24),
        'compiled_slot_update_28': (memory['compiled_slot_update_28'][0], 78, 24),
        'overlap_words': (memory['overlap_words'][0], 0xccdd3344, 20),
        'history_present_16': (history['history_present_16'], 0xdeadbeef, 32),
        'history_missing_16': (history['history_missing_16'], 0, 32),
    }
    if include_long:
        sample = next(row for row in json.loads(C.SAMPLE.read_text()) if row['id'] == 750)
        code, _, _, metadata = C.compile_case(sample)
        assert metadata['main_parameters'] == 0 and metadata['data_bytes'] == 0
        result['corpus_750'] = (code, sample['expected'] & 0xffffffff, 512)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--staged-long', action='store_true',
                        help='Run corpus750 only after every smoke case passes')
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    G.A = A
    selected = cases(args.staged_long)
    if args.only:
        assert not set(args.only)-set(selected)
        selected = {name:item for name,item in selected.items() if name in args.only}
    if args.device.startswith('cuda'):
        torch.empty(0, device=args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.monotonic()
    vm = A.build(device=args.device)
    assert type(vm.model).__name__ == 'Qwen2ForCausalLM'
    assert {p.dtype for p in vm.model.parameters()} == {torch.float32}
    assert vm.model.lm_head.weight.data_ptr() == vm.model.model.embed_tokens.weight.data_ptr()
    report = dict(scope='True token generation; synthetic component and teacher-forced probes are separate.',
        device=args.device, actual_parameter_dtype='float32', tf32=False, batch_size=1,
        selected_cases=list(selected), phase_compensation=vm.phase_compensation,
        parameters=sum(p.numel() for p in vm.model.parameters()), band_dimensions=vm.B.D,
        ffn_units=vm.ffn_units, config=vm.model.config.to_dict(),
        build_seconds=time.monotonic()-started, results={}, complete=False,
        diagnostic_teacher_forced_forward_calls=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        dependencies = {}
        for name, module in sorted(sys.modules.items()):
            source = getattr(module, '__file__', None)
            if name.startswith(('c4_min.', 'c4vm_minflop.')) and source and Path(source).suffix == '.py':
                dependencies[name] = dict(path=str(Path(source).resolve()),
                    sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
        report['project_dependencies'] = dependencies
        report['validator_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        assert report['peak_rss_mib'] < 8192
        if args.device.startswith('cuda'):
            report['peak_gpu_allocated_mib'] = torch.cuda.max_memory_allocated(args.device)/2**20
            report['peak_gpu_reserved_mib'] = torch.cuda.max_memory_reserved(args.device)/2**20
        report['physical_generation_forward_calls'] = sum(r.get('physical_forward_calls', 0) for r in report['results'].values())
        report['per_sequence_emitted_tokens'] = sum(r.get('emitted_tokens', 0) for r in report['results'].values())
        report['wall_seconds'] = time.monotonic()-started
        args.output.write_text(json.dumps(report, indent=2)+'\n')

    print('build', report['parameters'], report['band_dimensions'], vm.phase_compensation, flush=True)
    save()
    for name, (code, expected_ax, max_steps) in selected.items():
        if name == 'corpus_750' and any(not r['ok'] for r in report['results'].values()):
            report['results'][name] = dict(ok=False, verdict='not_run_after_smoke_failure')
            break
        shapes = []
        captured = {}
        case_start = time.monotonic()
        limit_seconds = 900 if name == 'corpus_750' else 180
        original_run = A.run_program

        def run_and_capture(*positional, **keywords):
            result = original_run(*positional, **keywords)
            captured['frames'], captured['emitted'], _, _ = result
            return result

        def guard(module, positional, keywords):
            assert not positional and set(keywords) == {'input_ids', 'past_key_values', 'use_cache'}
            assert keywords['input_ids'].dtype == torch.long and keywords['use_cache'] is True
            shape = list(keywords['input_ids'].shape)
            assert shape[0] == 1
            if time.monotonic()-case_start > limit_seconds:
                raise TimeoutError(f'between-forward wall budget {limit_seconds}s')
            shapes.append(shape)

        hook = vm.model.register_forward_pre_hook(guard, with_kwargs=True)
        A.run_program = run_and_capture
        try:
            result = G.run_case(vm, code, max_steps, expected_ax)
            emitted = captured['emitted']
            reference = A.ref_steps(code, max_steps)
            expected = [token for state in reference for token in G.frame_tokens(state)]
            if reference and reference[-1]['halt']:
                expected.append(A.T_HALT)
            comparison = C.compare_tokens(emitted, expected)
            assert comparison['exact'] == result['ok']
            assert len(shapes) == result['forwards'] == len(emitted)
            assert shapes[0] == [1, len(A.build_prompt(code))]
            assert all(shape == [1, 1] for shape in shapes[1:])
            result.update(token_comparison=comparison, emitted_ids=emitted,
                physical_forward_calls=len(shapes), prefill_input_shape=shapes[0],
                decode_input_shape=[1,1], verdict='pass' if result['ok'] else 'token_mismatch')
        except Exception as error:
            result = dict(ok=False, verdict='execution_error', error=f'{type(error).__name__}: {error}',
                          attempted_forward_calls=len(shapes))
        finally:
            A.run_program = original_run
            hook.remove()
        report['results'][name] = result
        save()
        print(name, json.dumps({k:v for k,v in result.items() if k not in ('program','emitted_ids')}), flush=True)
    report['complete'] = True
    report['all_cases_exact'] = all(r['ok'] for r in report['results'].values())
    save()
    print('summary', report['all_cases_exact'], report['physical_generation_forward_calls'],
          report['peak_rss_mib'], flush=True)
    return int(not report['all_cases_exact'])


if __name__ == '__main__':
    raise SystemExit(main())
