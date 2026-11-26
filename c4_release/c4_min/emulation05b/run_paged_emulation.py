"""Emulation programs on the 0.5B through code paging + compaction + sound speculation.

Uses the self-host driver unchanged (c4_min/run_selfhost_05b.run_code -> paged_longrun.run_paged:
resident code pages in the prompt, frame-selection compaction, the reference as untrusted draft,
every emitted token compared with the byte-memory reference).  Paging keeps every prompt row at
a low absolute position; see EMULATION_05B.md for why that matters on v2 (prompt rows past
~12.1K tokens are not fetched correctly).

    python c4_min/emulation05b/run_paged_emulation.py --what depth2:sum --device cuda:0 --spec
    python c4_min/emulation05b/run_paged_emulation.py --what ownstep:pshli --device cuda:0 --spec
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import torch                                                          # noqa: E402

V2_SHA = '8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4'
# --npz (opt-in): the v3 candidate (docs/REBUILD_05B_V3.md, branch rebuild/05b-v3-memhead)
V3_SHA = 'e7aad23703918b036c9097ab8801593958a43eb4c1770527ce26703fcb373900'


def word(A, toks, s):
    return sum((toks[s + j] - A.VBASE) << (8 * j) for j in range(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--what', required=True,
                    help='depth2:<prog> | depth1:<prog> | ownstep:<target>[:full|target]')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--spec', action='store_true')
    ap.add_argument('--S', type=int, default=140)
    ap.add_argument('--frame-tokens', type=int, default=9000)
    ap.add_argument('--code-tokens', type=int, default=8000)
    ap.add_argument('--page', type=int, default=8)
    ap.add_argument('--prefetch', type=int, default=2)
    ap.add_argument('--rz', action='store_true')
    ap.add_argument('--max-frames', type=int, default=3_000_000)
    ap.add_argument('--log', type=int, default=2000)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--npz', type=Path, default=None,
                    help='sparse export to run (default: the package v2, whose hash is asserted)')
    a = ap.parse_args()

    from c4_min import fast_qwen05b as FQ, paged_longrun as PL, run_selfhost_05b as RS
    from c4_min import autonomous_qwen05b_divmod_base as AB
    from c4_min.emulation05b import run_isa_emulation as R, ownstep_emulator as O, run_ownstep as RO
    A, V = FQ.load_A()
    isa = V.isa
    kind, name, *rest = a.what.split(':')
    info = dict(what=a.what)
    if kind in ('depth1', 'depth2', 'depth3'):
        case = R.build_case(A, V, name, int(kind[-1]), 3_000_000)
        code = case['code']
        info.update(expected_exit=case['expected_exit'], inner_steps=case['inner_steps'],
                    ref_steps=case['ref_steps'], program_instructions=len(code))
    else:
        P = [isa.Instr(getattr(isa, o), i) for o, i in RO.TARGETS[name]]
        p_prompt, p_expected, p_ref = FQ.draft(A, V, P, 1000)
        ops = None if (rest and rest[0] == 'full') else {int(i.op) for i in P}
        code = R.compile_standalone(V, O.emulator_source(p_prompt, len(P), 64, ops=ops))
        info.update(target_program=RO.TARGETS[name], ops='full' if ops is None else 'target',
                    target_steps=p_ref['steps'], program_instructions=len(code))
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.device.startswith('cuda'):
        FQ.wait_gpu(a.device, 4000)
    vm = FQ.LeanVM(npz=a.npz or FQ.NPZ, device=a.device, linear='dense' if a.device.startswith('cuda') else 'csr')
    if a.npz is None:
        assert vm.info['state_dict_sha256'] == V2_SHA, vm.info
    engine = PL.LeanEngine(vm, cap=32768 + a.S + 64)
    cfg = PL.PagedConfig(frame_tokens=a.frame_tokens, code_tokens=a.code_tokens, page=a.page,
                         compact_every=None, max_positions=32768, drop_popped_stack=False,
                         drop_zero_bytes=a.rz, prefetch=a.prefetch)
    row, r, exp = RS.run_code(code, engine, cfg, spec=a.spec, S=a.S, max_frames=a.max_frames,
                              max_seconds=1e12, log=a.log, label=a.what)
    row.update(info, weights=vm.info, config=vars(cfg), device=a.device, spec=a.spec, S=a.S)
    halt_ax = None
    if r.halted:
        last = r.emitted[-36:-1]
        halt_ax = word(A, last, A.OFF['AX'] + 1)
    if kind in ('depth1', 'depth2', 'depth3'):
        row['exit'] = halt_ax
        row['exit_ok'] = halt_ax == info['expected_exit']
        row['emulated_steps_per_s'] = info['inner_steps'] / row['wall_seconds'] if r.halted else None
        ok = row['exact'] and row['halt_matches'] and row['exit_ok']
    else:
        # the emulator's context, decoded from the store frames the 0.5B itself emitted
        mem = {}
        for k in range(r.frames):
            f = r.emitted[35 * k:35 * k + 35]
            if f[A.O_MEMM] == A.T_MST:
                mem[word(A, f, A.O_A0)] = word(A, f, A.O_V0)
        n_ctx = halt_ax or 0
        ctx = O.unpack_tokens([mem.get(O.CTX_BASE + 4 * i, 0) for i in range((n_ctx + 2) // 3)], n_ctx)
        s_real = vm.run_ar(p_prompt, len(p_expected) + 70, A.T_HALT)   # the real 0.5B on P
        cont = ctx[len(p_prompt):]
        d = FQ.first_diff(cont, p_expected)
        row['emulated'] = dict(context_tokens=n_ctx, prompt_prefix_equal=ctx[:len(p_prompt)] == p_prompt,
                               continuation_tokens=len(cont), equals_reference_stream=d is None,
                               first_diff=d, real_0p5b_stream_equals_reference=s_real == p_expected,
                               equals_real_0p5b_stream=cont == s_real,
                               emulated_steps_per_s=p_ref['steps'] / row['wall_seconds'],
                               emulated_tokens_per_s=len(cont) / row['wall_seconds'])
        ok = row['exact'] and row['halt_matches'] and d is None and cont == s_real and row['emulated']['prompt_prefix_equal']
    row['gate'] = 'PASS' if ok else 'FAIL'
    row['host'] = FQ.host_state()
    print(json.dumps({k: v for k, v in row.items() if k != 'host'}), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(row, indent=1, default=str))
    print('GATE', row['gate'])
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
