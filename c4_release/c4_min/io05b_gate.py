"""Gate for the 0.5B I/O build: every emitted token vs the reference VM, stdout vs the reference
and vs gcc, stdin consumption / tool calls vs the reference (docs/IO_05B.md).

  python -m c4_min.io05b_gate --mode neural --set print stdin --output out.json
  python -m c4_min.io05b_gate --mode tool --set tool --device cuda:0 --linear dense
  python -m c4_min.io05b_gate --mode neural --set asm
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from c4_min import isa, autonomous_qwen05b_io as IO, io05b_link as LK, io05b_run as R  # noqa: E402
from c4_min import io05b_programs as PG  # noqa: E402

NPZ = Path(os.path.expanduser(os.environ.get('IO05B_NPZ_DIR') or os.environ.get('IO05B_DIR', '~/c4_runs/io05b')))  # IO05B_NPZ_DIR / IO05B_DIR: another export dir (e.g. the v3 base)


def asm_programs():
    P = isa.assemble
    return {
        'data_print': dict(code=P([("IMM", 0x10000), ("LC", 0), ("PRTF", 0), ("IMM", 0x10001), ("LC", 0),
                                   ("PRTF", 0), ("IMM", 0x10002), ("LI", 0), ("HALT", 0)]),
                           input=[IO.T_IB(c) for c in b'Hi!\x07'] + [IO.T_IEOF]),
        'flag_read': dict(code=P([("IMM", 0xE00004), ("LC", 0), ("PSH", 0), ("IMM", 0x10003), ("LC", 0),
                                  ("ADD", 0), ("HALT", 0)]), input=[IO.T_IB(c) for c in b'abcd'] + [IO.T_IEOF]),
        'stdin_read': dict(code=P([("IMM", 0xC00002), ("LC", 0), ("PRTF", 0), ("IMM", 0xC00000), ("LI", 0),
                                   ("HALT", 0)]), input=[IO.T_IS(c) for c in b'xyz\x80'] + [IO.T_IEOF]),
        'psh_prtf': dict(code=P([("IMM", 65), ("PSH", 0), ("PRTF", 0), ("IMM", 0xFF), ("PRTF", 0), ("LI", 0),
                                 ("HALT", 0)]), input=[IO.T_IEOF]),
        'request': dict(code=P([("IMM", 7), ("READ", 0), ("IMM", 0xC00001), ("LC", 0), ("PRTF", 0),
                                ("HALT", 0)]), input=[IO.T_IE], blocks=[[IO.T_IS(ord('k')), IO.T_IEOF]]),
    }


def io_wrong_drafts(e):
    """Wrong drafts aimed at the I/O protocol (spec engine).  Each must leave the output equal to
    the plain loop's: the draft only changes how many tokens a forward yields."""
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    import random
    F, out = EP.FRAME, {}
    te = [i for i, t in enumerate(e) if t == IO.T_THINK_END]
    if te:                                                   # a wrong output byte
        d = list(e)
        d[te[0] + 1] = IO.VBASE + ((d[te[0] + 1] - IO.VBASE + 1) & 255)
        out['io_wrong_byte'] = d
        d = list(e)                                          # output markers dropped (a plain NOP MEM)
        d[te[0]] = EP.T_BYTE(0)
        out['io_no_think_end'] = d
    tc = [i for i, t in enumerate(e) if t == IO.T_TOOL_CALL]
    if tc:                                                   # the request never made
        d = list(e)
        d[tc[0]] = e[F - 1]
        out['io_no_tool_call'] = d
    k = min(2, max(0, len(e) // F - 1))                      # a request claimed early
    d = list(e)
    d[k * F + F - 1] = IO.T_TOOL_CALL
    out['io_early_tool_call'] = d
    d = list(e)                                              # output claimed in a plain frame
    i = k * F + EP.O_MEMM
    d[i:i + 3] = [IO.T_THINK_END, IO.VBASE + 65, IO.T_THINK_START]
    out['io_spurious_output'] = d
    rng = random.Random(963)                                 # random tokens from the trace's vocabulary
    voc = sorted(set(e))
    out['random'] = [rng.choice(voc) for _ in e]
    return {k: v for k, v in out.items() if v != e}


def gcc_run(src, stdin, files, argv=None):
    """compile with gcc and run in a temp dir (files written there); returns (stdout, exit) or None."""
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / 'p.c'
        c.write_text('#include <stdio.h>\n#include <stdlib.h>\n#include <unistd.h>\n#include <fcntl.h>\n' + src)
        exe = Path(d) / 'p'
        r = subprocess.run(['gcc', '-std=gnu89', '-w', '-static-libgcc', '-o', str(exe), str(c)], capture_output=True)
        if r.returncode:
            return dict(error=r.stderr.decode()[-400:])
        for name, data in (files or {}).items():
            (Path(d) / name).write_bytes(data)
        p = subprocess.run([str(exe)] + [x.decode() for x in (argv or [b''])[1:]], input=stdin or b'', capture_output=True, cwd=d, timeout=20)
        return dict(stdout=p.stdout, exit=p.returncode & 255)


def cases(mode, sets):
    out = []
    for sname in sets:
        if sname == 'asm':
            for name, e in asm_programs().items():
                if mode == 'tool' and name in ('data_print', 'stdin_read', 'psh_prtf', 'request'):
                    continue
                out.append(dict(name=name, set='asm', code=e['code'], input=e['input'],
                                blocks=e.get('blocks', []), runner=({}, b'') if mode == 'tool' else None, gcc=None))
            continue
        for name, e in PG.SETS[sname].items():
            lk = LK.compile_io(e['src'], mode, argv=e.get('argv'))
            stdin = e.get('stdin', b'')
            if mode == 'neural':
                blocks = e.get('blocks') or [stdin]
                inp = lk['input_tokens'] + LK.stdin_tokens(blocks[0], eof=len(blocks) == 1)
                rest = [LK.stdin_tokens(b, eof=(k == len(blocks) - 2)) for k, b in enumerate(blocks[1:])]
                runner = None
            else:
                inp, rest = lk['input_tokens'], []
                runner = (e.get('files'), stdin)
            out.append(dict(name=name, set=sname, code=lk['code'], input=inp, blocks=rest, runner=runner,
                            src=e['src'], stdin=stdin, files=e.get('files'), sites=lk['sites'], argv=e.get('argv')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='neural', choices=IO.MODES)
    ap.add_argument('--set', nargs='+', default=['asm'])
    ap.add_argument('--engine', default='lean', choices=['lean', 'hf', 'spec'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--linear', default='csr')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--names', nargs='*', default=[])
    ap.add_argument('--S', type=int, default=140, help='spec engine: tokens per verify forward')
    ap.add_argument('--bench-plain', action='store_true', help='spec engine: also run the plain lean loop and compare')
    ap.add_argument('--adversarial', action='store_true',
                    help='spec engine: also run wrong drafts (I/O-token attacks); each must reproduce plain')
    ap.add_argument('--adv-kinds', default='', help='comma list of wrong-draft kinds (default: all)')
    ap.add_argument('--compact-every', type=int, default=0)
    ap.add_argument('--compact-tokens', type=int, default=0)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--queue', action='store_true', help='print a PROOF_RESULT line (TEST job)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    npz = NPZ / f'llmvm_qwen05b_io_{a.mode}.sparse.npz'
    man = json.loads((NPZ / f'llmvm_qwen05b_io_{a.mode}.manifest.json').read_text())
    if a.device.startswith('cuda'):
        from c4_min import fast_qwen05b as FQ
        FQ.wait_gpu(a.device, 4000, minutes=600)
    if a.engine in ('lean', 'spec'):
        eng = R.LeanEngine(npz, device=a.device, linear=a.linear)
    else:
        sys.path.insert(0, str(ROOT.parent / 'hf_release/llmvm-qwen2.5-0.5b'))
        from llmvm_qwen05b import sparse_io
        eng = R.HFEngine(sparse_io.load_sparse(npz).to(a.device))
    rows = []
    for c in cases(a.mode, a.set):
        if a.names and c['name'] not in a.names:
            continue
        mk_runner = (lambda: R.ToolRunner(files=c['runner'][0], stdin=c['runner'][1])) if c['runner'] else (lambda: None)
        ref_runner = mk_runner()
        ref = R.reference(c['code'], a.mode, c['input'], stdin_blocks=c['blocks'], tool_runner=ref_runner)
        plain_stats = None
        if a.engine == 'spec' and (a.bench_plain or a.adversarial):
            pr = mk_runner()
            prun = R.run_io(eng, c['code'], a.mode, c['input'], stdin_blocks=c['blocks'], tool_runner=pr,
                            max_tokens=len(ref['tokens']) + 70, compact_every=a.compact_every or None,
                            compact_tokens=a.compact_tokens or None)
            plain_stats = dict(emitted=prun['emitted'], seconds=prun['seconds'])
        run_runner = mk_runner()
        if a.engine == 'spec':
            use = R.SpecLeanEngine.on(eng, ref['tokens'], S=a.S)     # draft: the I/O reference VM
        else:
            use = eng
        run = R.run_io(use, c['code'], a.mode, c['input'], stdin_blocks=c['blocks'], tool_runner=run_runner,
                       max_tokens=len(ref['tokens']) + 70, compact_every=a.compact_every or None,
                       compact_tokens=a.compact_tokens or None)
        exp = ref['tokens']
        got = run['emitted']
        bad = next((i for i, (x, y) in enumerate(zip(got, exp)) if x != y), None)
        if bad is None and len(got) != len(exp):
            bad = min(len(got), len(exp))
        ref_out = bytes(ref['stdout']) if a.mode == 'neural' else bytes(ref_runner.stdout)
        run_out = run['stdout'] if a.mode == 'neural' else bytes(run_runner.stdout)
        row = dict(name=c['name'], set=c['set'], mode=a.mode, instructions=len(c['code']),
                   input_rows=len(run['input_tokens']), steps=ref['steps'], tokens=len(exp), emitted=len(got),
                   exact=bad is None, first_bad=bad,
                   first_bad_detail=None if bad is None else dict(step=bad // 35, offset=bad % 35,
                                                                  got=got[bad] if bad < len(got) else None,
                                                                  want=exp[bad] if bad < len(exp) else None),
                   stdout=run_out.decode('latin-1'), stdout_equals_reference=run_out == ref_out,
                   render_equals_stdout=(R.render(got) == ref_out.decode('latin-1')) if a.mode == 'neural' else None,
                   exit=ref['exit'], requests=len(run['events']), reference_requests=len(ref['appended']),
                   requests_equal=[e['appended'] for e in run['events']] == [len(x[1]) for x in ref['appended']],
                   tool_log_equal=(run_runner.log == ref_runner.log) if run_runner else None,
                   prefills=run['prefills'], compactions=run['compactions'], max_context=run['max_context'],
                   termination=run['termination'], replay_inconsistent=run['replay_inconsistent'][:5],
                   seconds=round(run['seconds'], 1), tokens_per_s=round(len(got) / run['seconds'], 2))
        if a.engine == 'spec':
            row['spec'] = dict(S=a.S, rounds=use.rounds, accepted_draft_tokens=use.accepted, fed_tokens=use.fed)
        if plain_stats is not None:
            row['plain'] = dict(seconds=round(plain_stats['seconds'], 1),
                                tokens_per_s=round(len(plain_stats['emitted']) / plain_stats['seconds'], 2),
                                spec_equals_plain=plain_stats['emitted'] == got,
                                speedup=round(plain_stats['seconds'] / run['seconds'], 2))
        if a.adversarial:
            adv = {}
            kinds = set(a.adv_kinds.split(',')) if a.adv_kinds else None
            for kind, d in io_wrong_drafts(exp).items():
                if kinds is not None and kind not in kinds:
                    continue
                rr = mk_runner()
                ae = R.SpecLeanEngine.on(eng, d, S=a.S)
                ar = R.run_io(ae, c['code'], a.mode, c['input'], stdin_blocks=c['blocks'], tool_runner=rr,
                              max_tokens=len(ref['tokens']) + 70, compact_every=a.compact_every or None,
                              compact_tokens=a.compact_tokens or None)
                adv[kind] = dict(output_equals_plain=ar['emitted'] == plain_stats['emitted'],
                                 draft_differs=d != exp, accepted_draft_tokens=ae.accepted, rounds=ae.rounds,
                                 tool_log_equal=(rr.log == ref_runner.log) if rr else None)
            row['adversarial'] = adv
        if c.get('src'):
            g = gcc_run(c['src'], c.get('stdin'), c.get('files'), c.get('argv'))
            row['gcc'] = dict(stdout_equal=g.get('stdout') == ref_out, exit_equal=g.get('exit') == (ref['exit'] & 255),
                              error=g.get('error'))
        row['pass'] = bool(row['exact'] and row['stdout_equals_reference'] and row['requests_equal']
                           and (plain_stats is None or row['plain']['spec_equals_plain'])
                           and all(v['output_equals_plain'] and v['tool_log_equal'] in (None, True)
                                   for v in row.get('adversarial', {}).values())
                           and not row['replay_inconsistent'] and (row.get('tool_log_equal') in (None, True))
                           and (not c.get('src') or (row['gcc']['stdout_equal'] and row['gcc']['exit_equal'])))
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ('stdout',)}), flush=True)
    rep = dict(mode=a.mode, sets=a.set, engine=a.engine, device=a.device, linear=a.linear,
               weights=dict(sha256=man['state_dict_sha256'], nonzero=man['nonzero']),
               programs=len(rows), passed=sum(r['pass'] for r in rows),
               tokens=sum(r['emitted'] for r in rows), rows=rows)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))
    if a.output:
        a.output.write_text(json.dumps(rep, indent=1))
    if a.queue:
        bad = [r['name'] for r in rows if not r['pass']]
        line = (f"{a.mode} {'/'.join(a.set)} on {a.device} ({a.engine}, {a.linear}), weights {man['state_dict_sha256'][:8]}: "
                f"{rep['passed']}/{rep['programs']} programs pass (every token vs reference, stdout vs reference and gcc), "
                f"{rep['tokens']} tokens" + (f", S={a.S}" if a.engine == 'spec' else ''))
        print(('PROOF_RESULT: PROVEN ' if not bad and rows else 'PROOF_RESULT: REFUTED ') + line + (f' failing {bad}' if bad else ''))
        sys.exit(0 if not bad and rows else 1)


if __name__ == '__main__':
    main()
