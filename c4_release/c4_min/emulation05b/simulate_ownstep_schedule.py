"""Schedule simulation (no weights): does the own-step emulator's live set fit a frame budget
under paging + compaction?  paged_longrun.RefEngine returns the reference tokens."""
import os, sys, json
if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))
from c4_min import fast_qwen05b as FQ, paged_longrun as PL, run_selfhost_05b as RS
from c4_min import autonomous_qwen05b_divmod_base as AB
from c4_min.emulation05b import run_isa_emulation as R, ownstep_emulator as O, run_ownstep as RO
A, V = FQ.load_A(); isa = V.isa
target, ops_mode = sys.argv[1], sys.argv[2]
for spec in sys.argv[3:]:
    ft, rz = spec.split(',')
    P = [isa.Instr(getattr(isa, o), i) for o, i in RO.TARGETS[target]]
    pp, _, _ = FQ.draft(A, V, P, 1000)
    code = R.compile_standalone(V, O.emulator_source(pp, len(P), 64, ops=None if ops_mode == 'full' else {int(i.op) for i in P}))
    exp = RS.Expected(code, 3_000_000)
    eng = PL.RefEngine(lambda n, k: exp.get(n, k))
    cfg = PL.PagedConfig(frame_tokens=int(ft), code_tokens=8000, page=8, compact_every=None, max_positions=32768,
                         drop_popped_stack=False, drop_zero_bytes=rz == '1', prefetch=2)
    r = PL.run_paged(AB, eng, code, cfg, max_frames=3_000_000, draft=None, S=140, max_seconds=1e9, log_every=10**9, logf=lambda d: None)
    print(json.dumps(dict(target=target, ops=ops_mode, frame_tokens=int(ft), rz=rz, frames=r.frames, halted=r.halted,
                          termination=r.termination, max_kept_frames=r.max_kept_frames, max_context=r.max_context)), flush=True)
