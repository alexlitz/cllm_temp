"""s3_compile.py -- build the c4 program for a target and compile it with compiler32 (frame ABI)."""
import sys, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "c4_release")); sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop")); sys.path.insert(0, str(ROOT / "c4_release/tests"))
from c4_min import isa
from c4_min.minparam_frames import codec as C, run as R
from c4_min.selfsim_l5b import gen

TARGETS = {
    'imm2': [('IMM', 7), ('HALT', 0)],
    'pshli': [('IMM', 7), ('PSH', 0), ('IMM', 65532), ('LI', 0), ('HALT', 0)],
    'addsi': [('IMM', 300), ('PSH', 0), ('IMM', 42), ('SI', 0), ('IMM', 300), ('LI', 0), ('HALT', 0)],
    'cnt5': [('IMM', 5), ('PSH', 0), ('IMM', 1), ('SUB', 0), ('BNZ', 1), ('HALT', 0)],
}

def target(name):
    P = [isa.Instr(getattr(isa, o), i) for o, i in TARGETS[name]]
    ref, exp = R.reference_tokens(P, 10000)
    return P, [t - C.VBASE for t in C.build_prompt(P)], [t - C.VBASE for t in exp], ref

def build(kind, name, cape=None):
    from c4_min.minparam_frames.selfemu import compile_frame_abi
    P, prompt, exp, ref = target(name)
    n_rows = len(prompt) + len(exp)
    src = gen.source(kind, prompt, max_tokens=len(exp), mode="c4", cape=cape or n_rows + 2)
    t0 = time.time()
    code = compile_frame_abi(src)
    return dict(src=src, code=code, prompt=prompt, expected=exp, ref=ref, compile_s=time.time() - t0)

if __name__ == "__main__":
    b = build(sys.argv[1], sys.argv[2])
    print(len(b["src"].splitlines()), "source lines;", len(b["code"]), "instructions;", len(b["prompt"]), "inner prompt;", len(b["expected"]), "inner emitted;", round(b["compile_s"], 1), "s")
