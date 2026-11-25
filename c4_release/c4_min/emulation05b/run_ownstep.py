"""Emulation kind A (mechanism form) on llmvm-qwen2.5-0.5b: gate.

1. The REAL 0.5B (lean runner, greedy, v2 weights) runs the target program P from its prompt:
   stream S_real (checked against the reference VM too).
2. The emulator program E = ownstep_emulator.emulator_source(prompt(P)) -- a c4 program that
   computes the 0.5B's next tokens from a token context -- is compiled for the 0.5B standalone
   adapter and run ON the 0.5B through the sound speculative long-run loop (compaction).
   Every token of that run is compared with the reference VM's trace of E.
3. The emulator's output context is decoded from the MEM rows the 0.5B itself emitted while
   running E (latest write per word wins), and its continuation after prompt(P) must equal S_real
   token for token.

    python c4_min/emulation05b/run_ownstep.py --device cuda:0 --rowblock 140 --output out.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from c4_min.emulation05b import ownstep_emulator as O, run_isa_emulation as R   # noqa: E402

TARGETS = {
    # PSH (store + same-step STK forwarding), LI (memory CAM read of an emitted MST row), HALT
    'pshli': [('IMM', 7), ('PSH', 0), ('IMM', 65532), ('LI', 0), ('HALT', 0)],
    'addsi': [('IMM', 300), ('PSH', 0), ('IMM', 42), ('SI', 0), ('IMM', 300), ('LI', 0),
              ('HALT', 0)],
    # larger targets (SELFHOST_05B_LEVELS.md, L5a frontier): a store-bearing countdown loop
    'cnt2': [('IMM', 2), ('PSH', 0), ('IMM', 1), ('SUB', 0), ('BNZ', 1), ('HALT', 0)],
    'cnt3': [('IMM', 3), ('PSH', 0), ('IMM', 1), ('SUB', 0), ('BNZ', 1), ('HALT', 0)],
    'cnt5': [('IMM', 5), ('PSH', 0), ('IMM', 1), ('SUB', 0), ('BNZ', 1), ('HALT', 0)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='pshli', choices=sorted(TARGETS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rowblock', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--S', type=int, default=140)
    ap.add_argument('--context-budget', type=int, default=11000)
    ap.add_argument('--max-steps', type=int, default=2_000_000)
    ap.add_argument('--ops', default='target', choices=['target', 'full'],
                    help="datapath bodies compiled in: the target program's opcodes, or all 27")
    ap.add_argument('--prefill-chunk', type=int, default=512)
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()

    import torch
    from c4_min import fast_qwen05b as FQ, spec_qwen05b as SQ
    A, V = FQ.load_A()
    isa = V.isa
    P = [isa.Instr(getattr(isa, o), i) for o, i in TARGETS[a.target]]
    p_prompt, p_expected, p_ref = FQ.draft(A, V, P, 1000)
    ops = None if a.ops == 'full' else {int(i.op) for i in P}
    src = O.emulator_source(p_prompt, len(P), 64, ops=ops)
    E = R.compile_standalone(V, src)
    e_prompt, e_expected, e_ref = FQ.draft(A, V, E, a.max_steps)
    mem = {}
    for st in e_ref['trace']:
        if st['mrow'] is not None:
            mem[st['mrow'][0]] = st['mrow'][1]
    plan = dict(target=a.target, ops=a.ops, target_program=TARGETS[a.target], target_steps=p_ref['steps'],
                target_prompt_tokens=len(p_prompt), target_stream_tokens=len(p_expected),
                emulator_instructions=len(E), emulator_prompt_tokens=len(e_prompt),
                emulator_ref_status=e_ref['status'], emulator_steps=e_ref['steps'],
                emulator_tokens=len(e_expected), emulator_written_words=len(mem))
    print(json.dumps(plan), flush=True)
    if a.plan:
        return
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.rowblock:
        R.install_rowblock(FQ, a.rowblock)
    R.install_chunked_prefill(SQ, a.prefill_chunk)
    R.install_failfast(SQ)
    if a.device.startswith('cuda'):
        FQ.wait_gpu(a.device, 3500)
    vm = FQ.LeanVM(device=a.device, linear='csr' if a.device == 'cpu' else 'dense')
    vm.softmax_lastdim = True     # same math, last-dim softmax layout (feat/05b-selfhost-paging)
    assert vm.info['state_dict_sha256'] == R.V2_SHA, vm.info
    # 1. the real 0.5B on P
    t0 = time.perf_counter()
    s_real = vm.run_ar(p_prompt, len(p_expected) + 70, A.T_HALT)
    t_real = time.perf_counter() - t0
    real_vs_ref = FQ.first_diff(s_real, p_expected)
    # 2. the emulator on the 0.5B
    t0 = time.perf_counter()
    run = SQ.spec_longrun(A, vm, E, e_expected, max_frames=e_ref['steps'] + 8,
                          compact_tokens=len(e_prompt) + a.context_budget, S=a.S)
    dt = time.perf_counter() - t0
    bad = FQ.first_diff(run.emitted, e_expected)
    # 3. decode the emulator's context from the 0.5B's OWN emitted MEM rows
    emitted_mem = {}
    frames = (len(run.emitted) - (1 if run.halted else 0)) // 35
    for k in range(frames):
        f = run.emitted[35 * k:35 * k + 35]
        if f[A.O_MEMM] == A.T_MST:                  # every E store is a word store (SI/PSH/...)
            addr = sum((f[A.O_A0 + j] - A.VBASE) << (8 * j) for j in range(4))
            val = sum((f[A.O_V0 + j] - A.VBASE) << (8 * j) for j in range(4))
            emitted_mem[addr] = val
    last = run.emitted[-36:-1] if run.halted else None
    n_ctx = (sum((last[A.OFF['AX'] + 1 + j] - A.VBASE) << (8 * j) for j in range(4))
             if last else 0)
    words = [emitted_mem.get(O.CTX_BASE + 4 * i, 0) for i in range((n_ctx + 2) // 3)]
    ctx = O.unpack_tokens(words, n_ctx) if n_ctx else []
    cont = ctx[len(p_prompt):]
    own_vs_real = FQ.first_diff(cont, s_real)
    row = dict(plan, weights=vm.info, device=a.device, rowblock=a.rowblock, S=a.S,
               real_run=dict(tokens=len(s_real), exact_vs_reference=real_vs_ref is None,
                             seconds=t_real),
               emulator_run=dict(emitted=len(run.emitted), exact=bad is None, first_bad_token=bad,
                                 halted=run.halted, termination=run.termination,
                                 compactions=run.compactions, max_context=run.max_context,
                                 max_kept_frames=run.max_kept_frames,
                                 prefill_tokens=run.prefill_tokens, seconds=dt,
                                 tokens_per_s=len(run.emitted) / dt,
                                 machine_steps_per_s=frames / dt),
               emulated=dict(context_tokens=n_ctx, prompt_prefix_equal=ctx[:len(p_prompt)] == p_prompt,
                             continuation_tokens=len(cont), equals_real_stream=own_vs_real is None,
                             first_diff=own_vs_real,
                             emulated_tokens_per_s=len(cont) / dt,
                             emulated_steps_per_s=p_ref['steps'] / dt),
               host=FQ.host_state(), peak_rss_mib=FQ.rss_mib())
    ok = (real_vs_ref is None and bad is None and run.halted and own_vs_real is None
          and row['emulated']['prompt_prefix_equal'])
    row['gate'] = 'PASS' if ok else 'FAIL'
    print(json.dumps({k: v for k, v in row.items() if k != 'host'}), flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(row, indent=1, default=str))
    print('GATE', row['gate'])
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
