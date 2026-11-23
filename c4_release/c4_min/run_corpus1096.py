"""Detached 1,096-program corpus run on the autonomous stock-Qwen VM.

Source: c4_release/tests/test_suite_1000.py generate_test_programs()
(seeded random(42), 1,096 programs; the same generator behind the fp64/fp32
1,096/1,096 logs).  Adapter and machinery are shared with the 88-corpus
validator (standalone-noargs-empty-data): compile with tag_syscalls, no argv
prologue, autonomous SP_INIT, memory init empty.  Every program keeps its
denominator slot: pass / token_mismatch / timeout / unsupported.

Batched frames on one GPU, per-batch JSON checkpoints, resumable by skipping
already-recorded ids.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path

for key, value in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'),
                   ('OMP_NUM_THREADS', '2'), ('MKL_NUM_THREADS', '2')]:
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'c4_release'))
sys.path.insert(0, str(ROOT / 'hf_release/c4-vm-minflop'))
sys.path.insert(0, str(ROOT / 'c4_release/tests'))

from c4vm_minflop import compiler32 as compiler, abi as package_abi, isa  # noqa
from c4_min import validate_autonomous_corpus88 as V                      # noqa

MASK = V.MASK


def compile_case(src):
    words, data = compiler.compile_c(src, link_stdlib=True)
    parsed = compiler.Compiler32()
    parsed.compile(src)
    main_parameters = parsed.function_param_counts.get('main')
    code = package_abi.tag_syscalls([int(w) & 255 for w in words],
                                    [int(w) >> 8 for w in words], len(words))
    return code, main_parameters, len(data or [])


def classify(code, main_parameters, data_len):
    used = {i.op for i in code}
    io = sorted(used & V.IO_OPS)
    missing = sorted(used - V.REFERENCE_OPS - V.IO_OPS)
    reasons = []
    if main_parameters != 0:
        reasons.append('argv-adapter')
    if io:
        reasons.append('io:' + ','.join(isa.NAMES[o] for o in io))
    if missing:
        reasons.append('isa:' + ','.join(isa.NAMES.get(o, str(o)) for o in missing))
    if data_len:
        reasons.append('data-segment')
    return reasons


def frame_field(offset):
    """Machine-state field holding frame token `offset` (35-token frame)."""
    for name, lo, hi in (('PC', 0, 4), ('AX', 5, 9), ('SP', 10, 14), ('BP', 15, 19),
                         ('STK', 20, 24), ('MEM_MARKER', 25, 25), ('MEM_ADDR', 26, 29),
                         ('MEM_VAL', 30, 33), ('END', 34, 34)):
        if lo <= offset <= hi:
            return name
    return 'HALT'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-source', type=Path,
                    default=Path(__file__).with_name('autonomous_qwen05b_divmod_phasecomp.py'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--max-steps', type=int, default=10000)
    ap.add_argument('--max-context-tokens', type=int, default=16384)
    ap.add_argument('--max-seconds-per-case', type=float, default=900)
    ap.add_argument('--batches', type=int, default=0, help='stop after N batches (0=all)')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert 1 <= args.batch_size <= 4

    from test_suite_1000 import generate_test_programs
    programs = generate_test_programs()
    assert len(programs) == 1096

    A, model_source = V.load_model_source(args.model_source)
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    vm = A.build(device=args.device)
    print(f'build {time.time()-t0:.1f}s from {args.model_source.name}', flush=True)

    state = {'programs': {}, 'batches': []}
    if args.output.exists():
        prior = json.loads(args.output.read_text())
        if 'programs' in prior:
            state = prior
            print(f"resume: {len(prior['programs'])} recorded", flush=True)

    entries = []
    for idx, (src, expected, desc) in enumerate(programs):
        pid = 100000 + idx
        if str(pid) in state['programs']:
            continue
        try:
            code, mp, dl = compile_case(src)
        except Exception as e:
            state['programs'][str(pid)] = dict(id=pid, idx=idx, desc=desc,
                                               verdict='compile_error',
                                               error=str(e)[:120])
            continue
        reasons = classify(code, mp, dl)
        row = dict(id=pid, idx=idx, desc=desc, expected_exit=expected & MASK,
                   instructions=len(code),
                   counts=dict(sorted(Counter(isa.NAMES.get(i.op, i.op)
                                              for i in code).items())))
        if reasons:
            row.update(verdict='unsupported', reasons=reasons)
            state['programs'][str(pid)] = row
            continue
        ref = V.reference(code, args.max_steps, A.SP_INIT)
        if ref['status'] != 'halted':
            row.update(verdict='reference_' + str(ref['status']))
            state['programs'][str(pid)] = row
            continue
        prompt = A.build_prompt(code)
        row.update(prompt_tokens=len(prompt), steps=len(ref['trace']),
                   expected_tokens=35 * len(ref['trace']) + len(prompt) + 1)
        row['_code_obj'] = code
        entries.append(row)

    batches = V.group_batches(entries, args.batch_size)
    print(f'{len(entries)} runnable, {len(batches)} batches '
          f'({len(state["programs"])} already recorded)', flush=True)
    done = 0
    for b in batches:
        prompts = [A.build_prompt(r['_code_obj']) for r in b]
        limits = [min(args.max_context_tokens - r['prompt_tokens'],
                      r['expected_tokens'] + 64) for r in b]
        t1 = time.time()
        streams, results, shared = V.run_token_batch(
            A, vm.model, prompts, limits, args.max_seconds_per_case, 10 ** 9)
        wall = time.time() - t1
        for r, stream, execution in zip(b, streams, results):
            code = r.pop('_code_obj')
            finished = V.finish_case(A, code, args.max_steps,
                                     r['expected_exit'], stream, execution)
            tc = finished['token_comparison']
            tc.pop('actual_sha256', None); tc.pop('expected_sha256', None)
            fb = tc.get('first_bad')
            # State-trace verdict.  The expected stream is the reference
            # trace serialized frame by frame (PC, AX, SP, BP, STK, MEM
            # marker + address + value, END), so token-exactness of frame k
            # IS equality of the step-k machine state.  Frames before the
            # first bad token are state-exact.
            r['state_steps_expected'] = r['steps']
            r['state_steps_exact'] = (r['steps'] if fb is None
                                      else min(fb['step'], r['steps']))
            if fb is not None:
                r['first_bad'] = dict(step=fb['step'], offset=fb['offset'],
                                      field=frame_field(fb['offset']),
                                      actual=fb['actual'], expected=fb['expected'])
            r.update(verdict=finished['verdict'], token_comparison=tc,
                     emitted=len(stream))
            state['programs'][str(r['id'])] = r
        state['batches'].append(dict(index=len(state['batches']), size=len(b),
                                     wall_seconds=round(wall, 1),
                                     calls=shared['physical_forward_calls']))
        args.output.write_text(json.dumps(state, indent=1))
        done += 1
        c = Counter(r['verdict'] for r in state['programs'].values())
        print(f"batch {len(state['batches'])}/{len(batches)}: +{len(b)} "
              f"wall={wall:.0f}s total={dict(c)}", flush=True)
        if args.batches and done >= args.batches:
            break
    c = Counter(r['verdict'] for r in state['programs'].values())
    rows = [r for r in state['programs'].values() if 'state_steps_expected' in r]
    print(f"FINAL {c.get('pass', 0)}/1096 verdicts={dict(c)} "
          f"state_steps_exact={sum(r['state_steps_exact'] for r in rows)}"
          f"/{sum(r['state_steps_expected'] for r in rows)}", flush=True)


if __name__ == '__main__':
    main()
