"""CPU-only postrun audit of every saved combined-corpus token and its provenance.

No model is constructed or forwarded. Recompile the immutable sample, regenerate
both independent references, compare all saved IDs, and retain baseline outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import sys

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
for key in ('USE_TF', 'USE_FLAX'):
    os.environ[key] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c4_min import validate_autonomous_corpus88 as C
from c4_min import autonomous_qwen05b_combined as A
from c4_min.byte_memory_oracle_divmod import byte_ref_steps

ARTIFACTS = C.ROOT / 'c4_release/analysis/autonomous_qwen05b'


def manifest(path):
    return {'path': str(path.resolve()), 'sha256': C.sha(path.read_bytes())}


def indexed(rows):
    result = {row['id']: row for row in rows}
    assert len(result) == len(rows), 'Duplicate case ID'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ARTIFACTS / 'combined_corpus88_tokens.json')
    parser.add_argument('--readiness', type=Path, default=ARTIFACTS / 'combined_corpus88_readiness.json')
    parser.add_argument('--baseline', type=Path, default=ARTIFACTS / 'corpus88_baseline_159bda64.json')
    parser.add_argument('--output', type=Path, default=ARTIFACTS / 'combined_postrun_integrity.json')
    args = parser.parse_args()
    run, ready, baseline = (json.loads(path.read_text()) for path in
                            (args.run, args.readiness, args.baseline))
    assert run['phase'] == 'execute' and ready['phase'] == 'readiness'
    assert run['readiness_manifest']['sha256'] == C.sha(args.readiness.read_bytes())
    assert run['source_sha256'] == ready['source_sha256']
    assert run['model_source'] == ready['model_source']
    assert run['limits'] == ready['limits']
    assert run['batch_plan'] == ready['batch_plan']
    sources = {**C.source_hashes(), 'combined_driver': C.sha(
        Path(__file__).with_name('validate_combined_corpus88.py').read_bytes())}
    assert sources == run['source_sha256'], 'Validator/compiler/sample changed'
    verified_dependencies = {}
    source = run['model_source']
    for name, item in [('model', source), *source['dependencies'].items()]:
        # Resolve against this checkout, so an archived report remains auditable
        # after import without silently reading a different worktree's sources.
        recorded = Path(item['path'])
        assert recorded.parent.name == 'c4_min', recorded
        local = Path(__file__).parent / recorded.name
        assert C.sha(local.read_bytes()) == item['sha256'], str(local)
        verified_dependencies[name] = manifest(local)
    compatible = ('sample', 'compiler', 'package_api', 'package_abi', 'package_isa')
    assert all(baseline['source_sha256'][k] == sources[k] for k in compatible)
    rows, ready_rows, old_rows = (indexed(d['programs']) for d in (run, ready, baseline))
    samples = indexed(json.loads(C.SAMPLE.read_text()))
    assert len(rows) == 88 and rows.keys() == ready_rows.keys() == old_rows.keys() == samples.keys()
    assert set(run['selected_ids']) == rows.keys() and len(run['selected_ids']) == len(rows)
    audited = []
    transitions = Counter()
    prior_nonpasses = []
    same_baseline_passes = 0
    for case_id, row in rows.items():
        code, packaged, memory, fresh = C.compile_case(samples[case_id])
        C.readiness_case(A, code, packaged, memory, fresh, run['limits']['max_steps'])
        fresh = json.loads(json.dumps(fresh))  # Normalize tuple/list serialization.
        for key, value in fresh.items():
            assert row[key] == ready_rows[case_id][key] == value, (case_id, key)
        old = old_rows[case_id]
        for key in ('source_sha256', 'program_sha256', 'program', 'expected_exit', 'reference',
                    'package_reference', 'expected_emitted_tokens', 'prompt_tokens'):
            assert row[key] == old[key], (case_id, 'baseline input/reference', key)
        ref = C.reference(code, run['limits']['max_steps'], A.SP_INIT)
        assert ref['status'] == 'halted' and ref['exit'] == row['expected_exit']
        assert byte_ref_steps(code, run['limits']['max_steps']) == ref['trace'], case_id
        expected = [token for state in ref['trace'] for token in C.frame_tokens(A, state)] + [A.T_HALT]
        emitted = row['emitted_ids']
        assert all(type(token) is int for token in emitted)
        comparison = C.compare_tokens(emitted, expected)
        assert comparison == row['token_comparison'] and comparison['exact'], case_id
        assert len(emitted) == 35 * ref['steps'] + 1 == row['expected_emitted_tokens']
        assert emitted[-1] == A.T_HALT and A.T_HALT not in emitted[:-1]
        assert row['verdict'] == 'pass' and row['reference_expected_pass'] and not row['blockers']
        execution = row['execution']
        assert execution['termination'] == 'halt' and execution['forward_guard_passed']
        assert execution['emitted_prefix_tokens'] == execution['prefix_forward_calls'] == len(emitted)
        transitions[f"{old['verdict']} -> pass"] += 1
        if old['verdict'] == 'pass':
            assert emitted == old['emitted_ids'], case_id
            assert old['token_comparison'] == comparison, case_id
            same_baseline_passes += 1
        else:
            prior_nonpasses.append({'id': case_id, 'prior_verdict': old['verdict'],
                'prior_first_bad': old.get('token_comparison', {}).get('first_bad'),
                'prior_termination': old.get('execution', {}).get('termination'),
                'current_verdict': row['verdict']})
        audited.append({'id': case_id, 'frames': ref['steps'], 'checked_tokens': len(emitted),
                        'token_sha256': comparison['actual_sha256'],
                        'reference_trace_sha256': C.json_sha(ref['trace']),
                        'program_sha256': row['program_sha256'], 'prior_verdict': old['verdict']})
    seen = []
    for index, (batch, planned) in enumerate(zip(run['batches'], run['batch_plan']['batches'])):
        assert batch['index'] == index and batch['ids'] == planned['ids']
        members = [rows[case_id] for case_id in batch['ids']]
        seen += batch['ids']
        calls = max(len(row['emitted_ids']) for row in members)
        assert batch['batch_size'] == len(members) <= run['limits']['batch_size'] <= 4
        assert batch['physical_forward_calls'] == batch['attempted_physical_forward_calls'] == calls
        assert batch['failed_physical_forward_calls'] == 0 and batch['forward_guard_passed']
        assert batch['decode_forward_calls'] == calls - 1
        assert batch['prefill_input_shape'] == [len(members), planned['prompt_tokens']]
        assert batch['decode_input_shape'] == [len(members), 1]
        assert calls == planned['expected_physical_calls']
        assert batch['total_lane_outputs'] == calls * len(members)
        assert batch['checked_prefix_tokens'] == sum(len(row['emitted_ids']) for row in members)
        for row in members:
            ex = row['execution']
            assert ex['batch_index'] == index and ex['batch_size'] == len(members)
            assert row['prompt_tokens'] == planned['prompt_tokens']
            assert ex['shared_batch_forward_calls'] == calls
            assert ex['post_termination_forward_calls'] == calls - len(row['emitted_ids'])
            for key in ('prefill_input_shape', 'decode_input_shape'):
                assert ex[key] == batch[key]
    assert len(seen) == len(set(seen)) == len(rows) and set(seen) == rows.keys()
    frames = sum(row['frames'] for row in audited)
    tokens = sum(row['checked_tokens'] for row in audited)
    calls = sum(batch['physical_forward_calls'] for batch in run['batches'])
    lanes = sum(batch['total_lane_outputs'] for batch in run['batches'])
    assert frames == 3718 and tokens == 130218 and calls == 63764 and lanes == 186918
    assert len(run['batches']) == len(run['batch_plan']['batches']) == 29
    assert run['summary']['checked_model_prefix_tokens'] == tokens
    assert run['summary']['physical_model_forward_calls'] == calls
    assert run['summary']['attempted_physical_model_forward_calls'] == calls
    assert run['summary']['model_passes'] == 88 and run['summary']['verdict_counts'] == {'pass': 88}
    assert run['batch_plan']['expected_checked_prefix_tokens'] == tokens
    assert run['batch_plan']['planned_physical_forward_calls'] == calls
    assert run['batch_plan']['planned_total_lane_outputs'] == lanes
    assert same_baseline_passes == 71
    # The comparison itself must reject altered or truncated saved streams.
    original = next(iter(rows.values()))['emitted_ids']
    altered = original.copy()
    altered[26] += 1
    assert not C.compare_tokens(altered, original)['exact']
    assert not C.compare_tokens(original[:-1], original)['exact']
    result = {'passed': True, 'scope': 'CPU-only postrun integrity; no model construction or forwards',
        'audit_source': manifest(Path(__file__)),
        'inputs': {key: manifest(path) for key, path in
                   [('run', args.run), ('readiness', args.readiness), ('baseline', args.baseline)]},
        'summary': {'programs': len(rows), 'frames': frames, 'checked_tokens': tokens,
                    'verified_physical_forward_calls': calls, 'batches': len(run['batches']),
                    'total_lane_outputs': lanes, 'unchecked_post_halt_lane_outputs': lanes - tokens,
                    'audit_model_forward_calls': 0, 'dual_reference_traces_exact': len(rows),
                    'recompiled_programs_exact': len(rows), 'recorded_token_hashes_exact': len(rows),
                    'baseline_passing_token_streams_preserved': same_baseline_passes},
        'baseline': {'original_verdict_counts': baseline['summary']['verdict_counts'],
                     'transitions': dict(sorted(transitions.items())),
                     'previous_nonpasses': prior_nonpasses,
                     'limits': baseline['limits'],
                     'caveat': 'Baseline timeouts remain timeouts; this comparison does not attribute their causes.'},
        'source_sha256': sources, 'verified_model_sources': verified_dependencies,
        'negative_checks': {'altered_memory_token_rejected': True, 'missing_stop_rejected': True},
        'cases': audited, 'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    assert result['peak_rss_mib'] < 8192
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'passed': result['passed'], **result['summary'],
                      'baseline_transitions': result['baseline']['transitions']}))


if __name__ == '__main__':
    main()
