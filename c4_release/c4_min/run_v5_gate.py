"""Gate for the v5 bounded-KV runner: every emitted token vs the reference VM's serialised trace.

  python -m c4_min.run_v5_gate --npz V5.sparse.npz [--jump N] [--no-evict] SPEC...
Specs as in run_v2_program_gate (base:NAME, src:loop_sum:N, asm:pshgapN, c1096:ID) plus
--set corpus1096 [--shard i n].
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v5_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402


def pagealias_program(rounds, a_at=64):
    """paging regression program (REBUILD_05B_V5 §12.7): instructions 64.. (region A) and 65,600.. (region B)
    share code slot 64, so every round trip replaces that slot's page twice.  A counts rounds in memory
    (load/store), B does an ADD and jumps back; HALT with the count."""
    from c4_min import isa
    a, B0 = 0x20000, 65600
    code = [('JMP', a_at)] + [('NOP', 0)] * (a_at - 1)
    regA = [('IMM', a), ('PSH', 0), ('IMM', a), ('LI', 0), ('PSH', 0), ('IMM', 1), ('ADD', 0), ('SI', 0),
            ('IMM', a), ('LI', 0), ('PSH', 0), ('IMM', rounds), ('LT', 0), ('BZ', a_at + 15), ('JMP', B0),
            ('IMM', a), ('LI', 0), ('HALT', 0)]
    code += regA
    code += [('NOP', 0)] * (B0 - len(code))
    code += [('IMM', 0x1234), ('PSH', 0), ('IMM', 0x10), ('ADD', 0), ('JMP', a_at)]
    return isa.assemble(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='*')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--max-steps', type=int, default=20000)
    ap.add_argument('--jump', type=int, default=0)
    ap.add_argument('--no-evict', action='store_true')
    ap.add_argument('--w-tail', type=int, default=70)
    ap.add_argument('--set', default=None)
    ap.add_argument('--shard', type=int, nargs=2, default=None)
    ap.add_argument('--max-tokens', type=int, default=None, help='skip programs whose trace is longer')
    ap.add_argument('--log-every', type=int, default=0)
    ap.add_argument('--spec', action='store_true', help='chunked draft->verify (draft = reference trace)')
    ap.add_argument('--div', choices=['edge', 'battery', 'pairs'], default=None,
                    help='DIV/MOD operand battery (run_vm_divmod_battery generators): IMM a; PSH; IMM b; op; HALT')
    ap.add_argument('--n-uniform', type=int, default=2000)
    ap.add_argument('--n-log', type=int, default=600)
    ap.add_argument('--seed', type=int, default=20261125)
    ap.add_argument('--pairs-json', type=Path)
    ap.add_argument('--slice', type=int, nargs=2, default=None, help='pair index range [lo, hi)')
    ap.add_argument('--hf', action='store_true', help='stock transformers Qwen2ForCausalLM + DynamicCache (literal loop)')
    ap.add_argument('--rebase-above', type=int, default=0)
    ap.add_argument('--rebase-to', type=int, default=100000)
    ap.add_argument('--check-host-rows', action='store_true', help='regression monitor: BoundedVM.check_host_rows after every frame')
    ap.add_argument('--page', type=int, default=0, help='code paging (REBUILD_05B_V5 §12.5): prompt holds the first page only; pages load at their natural slots on demand')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    os.environ['LLMVM_05B_NPZ'] = a.npz
    torch.set_num_threads(a.threads)
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import run_v2_program_gate as G
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    if a.hf:
        sys.path.insert(0, str(FQ.PKG))
        from llmvm_qwen05b import api
        from c4_min import unbounded_hf as UH
        if a.device.startswith('cuda'):
            while torch.cuda.mem_get_info(torch.device(a.device))[0] < 3.5 * 2**30:
                time.sleep(30)
        model = api.load_sparse(a.npz, device=a.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        bvm = UH.HFBounded(model, A, evict=not a.no_evict, jump=a.jump, w_tail=a.w_tail)
        import json as _j, numpy as _np
        vm = type('I', (), {})(); vm.info = _j.loads(bytes(_np.load(a.npz)['meta']).decode())
        vm.info['state_dict_sha256'] = vm.info['state_dict_sha256']
    else:
        vm = FQ.LeanVM(npz=a.npz, device=a.device)
        bvm = UB.BoundedVM(vm, A, evict=not a.no_evict, jump=a.jump, w_tail=a.w_tail)
    bvm.progress = a.log_every > 0
    bvm.rebase_above, bvm.rebase_to = a.rebase_above, a.rebase_to
    # fetch readout location: v5c/v5e builds (anchors at VBASE+308) read it at L0 g0, later builds at L1 g0
    _meta = json.loads(open(a.npz + '.json').read()) if os.path.exists(a.npz + '.json') else {}
    _fr = (_meta.get('fetch_readout') or {})
    bvm.readout_group = (int(_fr.get('layer', 1)), int(_fr.get('kv_group', 0)))
    bvm.readout_layer = bvm.readout_group[0]
    jobs = []
    bvm.check_rows = a.check_host_rows
    for spec in a.specs:
        if spec.startswith('pagealias:'):
            parts = spec.split(':')
            jobs.append((spec, pagealias_program(int(parts[1]), *(int(x) for x in parts[2:]))))
            continue
        jobs.append((spec, G.program(spec, A, V)))
    if a.set:
        entries = FQ.entries_for(V, a.set, A)
        if a.shard:
            i, n = a.shard
            entries = [e for k, e in enumerate(entries) if k % n == i]
        jobs += [(f"{a.set}:{e['id']}", e['code']) for e in entries]
    if a.div:
        from c4_min import run_vm_divmod_battery as DB
        from c4_min import isa
        if a.div == 'edge':
            pairs = DB.edge_pairs()
        elif a.div == 'battery':
            pairs = DB.battery_pairs(a.n_uniform, a.n_log, seed=a.seed)
        else:
            pairs = [tuple(p) for p in json.loads(a.pairs_json.read_text())]
        if a.slice:
            pairs = pairs[a.slice[0]:a.slice[1]]
        for x, y in pairs:
            for op in ('DIV', 'MOD'):
                jobs.append((f'{op}:{x:#x}:{y:#x}', isa.assemble([('IMM', x), ('PSH', 0), ('IMM', y), (op, 0), ('HALT', 0)])))
    rows = []
    for spec, code in jobs:
        trace = A.ref_steps(code, max_steps=a.max_steps)
        halted = bool(trace and trace[-1]['halt'])
        if a.page:
            bvm.paging = dict(page=a.page, prompt_code=min(a.page, len(code)))
            prompt = FX5.build_prompt(A, code[:bvm.paging['prompt_code']], anchor_base=FX5.anchor_base_for(_meta))
        else:
            prompt = FX5.build_prompt(A, code, anchor_base=FX5.anchor_base_for(_meta))
        expected = LRV.expected_tokens(A, trace, halted)
        if a.max_tokens and len(expected) > a.max_tokens:
            continue
        t0 = time.perf_counter()
        if a.spec:
            out = bvm.run_spec(prompt, code, expected, len(expected) + 70, A.T_HALT, log_every=a.log_every)
        else:
            out = bvm.run(prompt, code, len(expected) + 70, A.T_HALT, log_every=a.log_every)
        dt = time.perf_counter() - t0
        bad = FQ.first_diff(out, expected)
        rows.append(dict(spec=spec, status='halted' if halted else 'not_halted', prompt_tokens=len(prompt),
                         tokens=len(expected), emitted=len(out), exact=bad is None, first_bad_token=bad,
                         last_position=bvm.position(len(prompt) + len(expected) - 1),
                         max_cached_rows=bvm.max_cached, end_cached_rows=bvm.cached_rows(),
                         end_cached_floats=bvm.cached_floats(), live_bytes=len(bvm.latest),
                         rebases=getattr(bvm, 'rebases', 0), page_loads=getattr(bvm, 'page_loads', 0), seconds=round(dt, 1), tok_s=round(len(out) / max(dt, 1e-9), 1),
                         got=None if bad is None or bad >= len(out) else out[bad],
                         want=None if bad is None or bad >= len(expected) else expected[bad],
                         timeline=bvm.timeline or None))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'timeline'}), flush=True)
    rep = dict(npz=a.npz, spec=a.spec, weights_sha256=vm.info['state_dict_sha256'], jump=a.jump, evict=not a.no_evict,
               w_tail=a.w_tail, programs=len(rows), exact=sum(r['exact'] for r in rows), rows=rows)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
