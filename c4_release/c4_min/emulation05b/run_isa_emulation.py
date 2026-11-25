"""Emulation kinds B (ISA depth 2) and C (depth 3) on llmvm-qwen2.5-0.5b.

The 0.5B runs the emulator program (c4_min/emulation05b/isa_emulator.py) through the sound
speculative long-run loop (c4_min/spec_qwen05b.spec_longrun: greedy draft->verify on the lean
runner + frame-selection compaction).  Every emitted token is compared after the run with the
reference VM's serialised trace of the emulator program (validate_autonomous_corpus88.reference
+ frame_tokens); the final AX (exit) must equal the emulated program's expected exit.

    python c4_min/emulation05b/run_isa_emulation.py --program sum --output out.json
    python c4_min/emulation05b/run_isa_emulation.py --program sum --plan     # sizes only
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from c4_min.emulation05b import isa_emulator as E          # noqa: E402

V2_SHA = '8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4'


def compile_standalone(V, src):
    words, data = V.compiler.compile_c(src, link_stdlib=True)
    assert not data, 'data segment present (the 0.5B adapter has no initial memory)'
    parsed = V.compiler.Compiler32()
    parsed.compile(src)
    assert parsed.function_param_counts.get('main') == 0
    code = V.package_abi.tag_syscalls([int(w) & 255 for w in words],
                                      [int(w) >> 8 for w in words], len(words))
    used = {i.op for i in code}
    bad = used - V.REFERENCE_OPS
    assert not bad, f'ops outside the 0.5B reference set: {sorted(V.isa.NAMES[o] for o in bad)}'
    return code


def programs():
    out = {'sum': (E.SRC, E.EXPECT)}
    for name, src, exp in E.ALU_PROGRAMS:
        out[name] = (src, exp)
    return out


def build_case(A, V, name, depth, max_steps):
    src, expect = programs()[name]
    inner = compile_standalone(V, src)
    ref_inner = V.reference(inner, max_steps, A.SP_INIT)
    prog, level_codes = inner, [inner]
    for _ in range(depth - 1):
        prog = compile_standalone(V, E.interpreter_for_code(prog, {}))
        level_codes.append(prog)
    ref = V.reference(prog, max_steps, A.SP_INIT)
    expected = [t for st in ref['trace'] for t in V.frame_tokens(A, st)]
    if ref['status'] == 'halted':
        expected.append(A.T_HALT)
    # live words at the end of the reference run (what compaction must keep visible)
    mem = {}
    for st in ref['trace']:
        if st['mrow'] is not None:
            mem[st['mrow'][0]] = st['mrow'][1]
    return dict(name=name, depth=depth, expected_exit=expect & 0xFFFFFFFF,
                inner_steps=ref_inner['steps'], inner_status=ref_inner['status'],
                program_instructions=len(prog), level_instructions=[len(c) for c in level_codes],
                prompt_tokens=len(A.build_prompt(prog)), ref_status=ref['status'],
                ref_steps=ref['steps'], ref_exit=ref['exit'], expected_tokens=len(expected),
                written_words=len(mem), nonzero_written_words=sum(1 for v in mem.values() if v),
                code=prog, expected=expected)


def install_rowblock(FQ, R):
    """Dense linear maps always see exactly R rows (zero-padded blocks), so the GEMM shape --
    hence the cuBLAS kernel and every row's summation order -- is the same for prefill,
    verify chunks and single tokens."""
    orig = FQ.Lin.__call__

    def call(self, x):
        if self.mode == 'csr' or self.nrow == 0:
            return orig(self, x)
        n = x.shape[0]
        pad = (-n) % R
        if pad:
            x = torch.cat([x, x.new_zeros(pad, x.shape[1])], 0)
        y = torch.cat([F.linear(x[i:i + R], self.w) for i in range(0, x.shape[0], R)], 0)
        return y[:n]
    import torch
    import torch.nn.functional as F
    FQ.Lin.__call__ = call


def install_chunked_prefill(SQ, chunk=512):
    """Prefill in causal chunks of `chunk` tokens (the lean long-run loop's own prefill shape,
    CANONICAL_FASTPATHS 'chunked prefill + compaction'); a one-shot prefill of a 20K-token
    context needs a 20K x 7*20K score matrix per kv group."""
    def prefill(self, ids, cap):
        self.vm.reset(1, cap=cap)
        nxt = None
        if not chunk:
            return self.vm.forward([ids])[0]
        for i in range(0, len(ids), chunk):
            nxt = self.vm.forward([ids[i:i + chunk]])[0]
        return nxt
    SQ.SpecDecoder.prefill = prefill


class Diverged(Exception):
    pass


def install_failfast(SQ, every=200):
    """Honest draft = reference stream: a round that accepts fewer draft tokens than it was
    offered means the model's argmax differs from the reference there -> stop at once (the
    run would otherwise crawl at one token per forward).  Progress line every `every` rounds."""
    orig = SQ.SpecDecoder.advance
    t0 = [time.perf_counter()]
    tot = [0]

    def advance(self, last, draft, limit=None):
        d = list(draft[:max(0, limit - 1)] if limit is not None else draft)
        T0 = self.vm.T
        new = orig(self, last, draft, limit)
        tot[0] += len(new)
        if len(new) < len(d) + 1:
            j = len(new) - 1
            raise Diverged(f'model token {new[j]} != reference {d[j]} at emitted token {tot[0] - 1} '
                           f'(position {T0 + j + 1} in the current context)')
        if self.rounds % every == 0:
            dt = time.perf_counter() - t0[0]
            print(f'progress rounds={self.rounds} tokens={tot[0]} {tot[0] / dt:.0f} tok/s', flush=True)
        return new
    SQ.SpecDecoder.advance = advance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--program', default='sum', choices=sorted(programs()))
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--max-steps', type=int, default=3_000_000)
    ap.add_argument('--max-frames', type=int, default=0, help='stop early (prefix gate)')
    ap.add_argument('--context-budget', type=int, default=9000,
                    help='compaction trigger = prompt tokens + this (kept-frame tokens bound)')
    ap.add_argument('--S', type=int, default=140)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rowblock', type=int, default=0,
                    help='GPU: every linear map on blocks of exactly this many rows (zero-padded)')
    ap.add_argument('--no-failfast', action='store_true')
    ap.add_argument('--prefill-chunk', type=int, default=512)
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()

    import torch
    from c4_min import fast_qwen05b as FQ, spec_qwen05b as SQ
    A, V = FQ.load_A()
    case = build_case(A, V, a.program, a.depth, a.max_steps)
    plan = {k: v for k, v in case.items() if k not in ('code', 'expected')}
    print(json.dumps(plan), flush=True)
    if a.plan:
        if a.output:
            a.output.write_text(json.dumps(plan, indent=1))
        return
    assert case['ref_status'] == 'halted' and case['ref_exit'] == case['expected_exit']
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.rowblock:
        install_rowblock(FQ, a.rowblock)
    install_chunked_prefill(SQ, a.prefill_chunk)
    if not a.no_failfast:
        install_failfast(SQ)
    if a.device.startswith('cuda'):
        FQ.wait_gpu(a.device, 3000)
    vm = FQ.LeanVM(device=a.device, linear='csr' if a.device == 'cpu' else 'dense')
    vm.softmax_lastdim = True     # same math, last-dim softmax layout (feat/05b-selfhost-paging)
    assert vm.info['state_dict_sha256'] == V2_SHA, vm.info
    prompt_len = case['prompt_tokens']
    frames = case['ref_steps'] + 8 if not a.max_frames else a.max_frames
    t0 = time.perf_counter()
    run = SQ.spec_longrun(A, vm, case['code'], case['expected'], max_frames=frames,
                          compact_tokens=prompt_len + a.context_budget, S=a.S)
    dt = time.perf_counter() - t0
    exp = case['expected'] if not a.max_frames else case['expected'][:35 * a.max_frames]
    bad = FQ.first_diff(run.emitted, exp)
    exit_ax = None
    if run.halted and len(run.emitted) >= 36:
        last = run.emitted[-36:-1]
        exit_ax = sum((last[A.OFF['AX'] + 1 + j] - A.VBASE) << (8 * j) for j in range(4))
    row = dict(plan, weights=vm.info, device=a.device, threads=a.threads, S=a.S, rowblock=a.rowblock,
               compact_tokens=prompt_len + a.context_budget, max_frames=frames,
               emitted=len(run.emitted), compared=len(exp), exact=bad is None,
               first_bad_token=bad, first_bad=None if bad is None else dict(
                   step=bad // 35, offset=bad % 35,
                   got=run.emitted[bad] if bad < len(run.emitted) else None,
                   want=exp[bad] if bad < len(exp) else None),
               halted=run.halted, exit=exit_ax, exit_ok=exit_ax == case['expected_exit'],
               termination=run.termination, compactions=run.compactions,
               max_context=run.max_context, max_kept_frames=run.max_kept_frames,
               prefill_tokens=run.prefill_tokens, rounds=run.rounds,
               accepted_draft_tokens=run.accepted_draft, seconds=dt,
               tokens_per_s=len(run.emitted) / dt,
               machine_steps_per_s=(len(run.emitted) // 35) / dt,
               emulated_steps_per_s=(case['inner_steps'] / dt if run.halted else None),
               host=FQ.host_state(), peak_rss_mib=FQ.rss_mib())
    print(json.dumps({k: v for k, v in row.items() if k != 'host'}), flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(row, indent=1, default=str))
    ok = bad is None and (a.max_frames or (run.halted and row['exit_ok']))
    print('GATE', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
