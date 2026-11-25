"""Read ages of the emulation programs in the UNCOMPACTED token stream (reference trace).

For every memory read a step makes (LI address, binary-op / SI / LEV pops, and the STK field =
word at the new SP that every frame carries), find the step of the latest write to each byte
read, and the age in tokens = 35 x (read step - write step).  The v2 limit
(REBUILD_05B_V2.md, PROOF_05B_MEMORY_READ_PATH (a)): a live read older than ~11,958 tokens can
lose to the zero sink.  Under compaction every kept key's age is < (max context - prompt), which
the long-run driver bounds by the trigger; this script says how many reads NEED that.

    python c4_min/emulation05b/read_ages.py --output ages.json
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

LIMIT = 11_958


def ages(V, A, code, max_steps):
    isa = V.isa
    ref = V.reference(code, max_steps, A.SP_INIT)
    writer = {}                                   # byte address -> step of latest write
    out = []
    sp = bp = A.SP_INIT
    prev = dict(pc=0, ax=0, sp=A.SP_INIT, bp=A.SP_INIT)
    POP = {isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.OR, isa.AND, isa.XOR, isa.SHL,
           isa.SHR, isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE, isa.SI}
    for k, st in enumerate(ref['trace']):
        op = st['op']
        reads = []
        if op == isa.LI:
            reads.append(prev['ax'])
        if op in POP:
            reads.append(prev['sp'])
        if op == isa.LEV:
            reads += [prev['bp'], prev['bp'] + 4]
        if st['mrow'] is not None:                # this step's own store is visible to STK
            for j in range(4):
                writer[(st['mrow'][0] + j) & 0xFFFFFFFF] = k
        reads.append(st['sp'])                    # STK field
        for a in reads:
            ws = [writer.get((a + j) & 0xFFFFFFFF) for j in range(4)]
            ws = [w for w in ws if w is not None]
            if ws:
                out.append(35 * (k - min(ws)))
        prev = st
    return ref, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    from c4_min import fast_qwen05b as FQ
    from c4_min.emulation05b import run_isa_emulation as R, ownstep_emulator as O, run_ownstep as RO
    A, V = FQ.load_A()
    rows = []
    for name in sorted(R.programs()):
        for depth in (1, 2):
            case = R.build_case(A, V, name, depth, 3_000_000)
            ref, ag = ages(V, A, case['code'], 3_000_000)
            rows.append(dict(kind=f'depth{depth}', program=name, steps=ref['steps'],
                             reads=len(ag), max_age_tokens=max(ag) if ag else 0,
                             reads_older_than_limit=sum(1 for x in ag if x > LIMIT)))
            print(json.dumps(rows[-1]), flush=True)
    isa = V.isa
    for t, prog in RO.TARGETS.items():
        P = [isa.Instr(getattr(isa, o), i) for o, i in prog]
        p_prompt, _e, _r = FQ.draft(A, V, P, 1000)
        E = R.compile_standalone(V, O.emulator_source(p_prompt, len(P), 64))
        ref, ag = ages(V, A, E, 3_000_000)
        rows.append(dict(kind='ownstep', program=t, steps=ref['steps'], reads=len(ag),
                         max_age_tokens=max(ag), reads_older_than_limit=sum(1 for x in ag if x > LIMIT)))
        print(json.dumps(rows[-1]), flush=True)
    if a.output:
        a.output.write_text(json.dumps(dict(limit_tokens=LIMIT, rows=rows), indent=1))


if __name__ == '__main__':
    main()
