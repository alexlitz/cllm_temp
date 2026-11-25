"""Schedule simulation (no weights) of ISA depth 3 under code paging + compaction + R_Z:
paged_longrun.RefEngine returns the reference tokens; the driver's own live-set check decides."""
import os, sys, json
if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))
from c4_min import fast_qwen05b as FQ, paged_longrun as PL, run_selfhost_05b as RS
from c4_min import autonomous_qwen05b_divmod_base as AB
from c4_min.emulation05b import run_isa_emulation as R
A, V = FQ.load_A()
case = R.build_case(A, V, 'sum', 3, 3_000_000)
for ft in [int(x) for x in sys.argv[1:]]:
    exp = RS.Expected(case['code'], 3_000_000)
    eng = PL.RefEngine(lambda n, k: exp.get(n, k))
    cfg = PL.PagedConfig(frame_tokens=ft, code_tokens=int(os.environ.get("CODE_TOKENS", "8000")), page=8, compact_every=None, max_positions=32768,
                         drop_popped_stack=False, drop_zero_bytes=True, prefetch=2)
    r = PL.run_paged(AB, eng, case['code'], cfg, max_frames=3_000_000, draft=None, S=140, max_seconds=1e9,
                     log_every=10**9, logf=lambda d: None)
    print(json.dumps(dict(code_tokens=cfg.code_tokens, program_instructions=len(case['code']), ref_steps=case['ref_steps'], frame_tokens=ft,
                          frames=r.frames, halted=r.halted, termination=r.termination,
                          max_kept_frames=r.max_kept_frames, max_context=r.max_context)), flush=True)
