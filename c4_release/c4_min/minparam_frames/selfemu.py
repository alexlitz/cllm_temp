"""Depth-2 self-emulation through the frame path.

The framed machine runs E1 = a C interpreter of the machine's own compiled
bytecode (the frame ABI: instruction-index PC, slot-unit LEA/ENT/ADJ, word memory
at byte addresses, SP = 0x10000, no data segment, no I/O).  The emulator has no
malloc: its three tables live at fixed addresses (pointers assigned from integer
constants), and the guest program's code is loaded by explicit stores.

Every emitted token of the machine's run of E1 is compared with the 0.5B
reference frame stream for E1, and E1's exit must equal the guest's exit.

    python -m c4_min.minparam_frames.selfemu --kind fp64 --out x.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "c4_release/tests"))

SRC = ("int main() { int s; int i; s = 0; i = 1; "
       "while (i < 6) { s = s + i; i = i + 1; } return s; }")
ALU = [
    ("div", "int main() { int a; int b; a = 100; b = 7; return a / b; }", 14),
    ("mod", "int main() { int a; int b; a = 100; b = 7; return a % b; }", 2),
    ("subneg", "int main() { int a; int b; a = 5; b = 7; return a - b; }", 4294967294),
    ("mul", "int main() { int a; int b; a = 12345; b = 6789; return a * b; }", 83810205),
    ("cmp", "int main() { int a; a = 0; if (100 > 7) { a = a + 1; } if (3 == 3) { a = a + 1; } "
            "return a; }", 2),
]
OPN = dict(LEA=0, IMM=1, JMP=2, JSR=3, BZ=4, BNZ=5, ENT=6, ADJ=7, LEV=8, LI=9, SI=11, PSH=13,
           OR=14, XOR=15, AND=16, EQ=17, NE=18, LT=19, GT=20, LE=21, GE=22, SHL=23, SHR=24,
           ADD=25, SUB=26, MUL=27, DIV=28, MOD=29, HALT=38, NOP=39)
OPBASE, IMMBASE, MEMBASE = 0x40000, 0x80000, 0x100000
GUEST_TOP = 0x2000


def _lit(v):
    v &= 0xFFFFFFFF
    if v >= 0x80000000:
        v -= 0x100000000
    return str(v) if v >= 0 else f"(0 - {-v})"


_POP = "t = m[sp]; sp = sp + 4;"
BODIES = [
    ("PSH", "sp = sp - 4; m[sp] = ax;"),
    ("LEA", "ax = bp + 4 * imm;"),
    ("IMM", "ax = imm;"),
    ("LI", "ax = m[ax];"),
    ("SI", _POP + " m[t] = ax;"),
    ("ADD", _POP + " ax = t + ax;"),
    ("SUB", _POP + " ax = t - ax;"),
    ("MUL", _POP + " ax = t * ax;"),
    ("BZ", "if (ax == 0) { pc = imm; }"),
    ("BNZ", "if (ax != 0) { pc = imm; }"),
    ("JMP", "pc = imm;"),
    ("LEV", "sp = bp; bp = m[sp]; pc = m[sp + 4]; sp = sp + 8;"),
    ("ENT", "sp = sp - 4; m[sp] = bp; bp = sp; sp = sp - 4 * imm;"),
    ("JSR", "sp = sp - 4; m[sp] = pc; pc = imm;"),
    ("ADJ", "sp = sp + 4 * imm;"),
    ("EQ", _POP + " r = 0; if (t == ax) { r = 1; } ax = r;"),
    ("NE", _POP + " r = 0; if (t != ax) { r = 1; } ax = r;"),
    ("LT", _POP + " r = 0; if (t < ax) { r = 1; } ax = r;"),
    ("GT", _POP + " r = 0; if (t > ax) { r = 1; } ax = r;"),
    ("LE", _POP + " r = 0; if (t <= ax) { r = 1; } ax = r;"),
    ("GE", _POP + " r = 0; if (t >= ax) { r = 1; } ax = r;"),
    ("DIV", _POP + " if (ax == 0) { ax = 0; } else { ax = t / ax; }"),
    ("MOD", _POP + " if (ax == 0) { ax = 0; } else { ax = t % ax; }"),
    ("NOP", "t = 0;"),
    ("HALT", "running = 0;"),
]


def emulator_source(code) -> str:
    """C source of an interpreter of `code` (frame ABI), runnable on the frame ABI."""
    used = {int(i.op) for i in code}
    bodies = [(OPN[n], b) for n, b in BODIES if OPN[n] in used or n == "HALT"]
    disp = "{ running = 0; ax = 0 - 777; }"
    for k, body in reversed(bodies):
        disp = f"if (op == {k}) {{ {body} }} else {{ {disp} }}"
    load = []
    for i, ins in enumerate(code):
        if int(ins.op):
            load.append(f"    o[{i}] = {int(ins.op)};")
        if int(ins.imm) & 0xFFFFFFFF:
            load.append(f"    q[{i}] = {_lit(int(ins.imm))};")
    n = len(code)
    return f"""
int main() {{
    int *o; int *q; int *m;
    int pc; int sp; int bp; int ax; int running; int op; int imm; int t; int r;
    o = {OPBASE}; q = {IMMBASE}; m = {MEMBASE};
{chr(10).join(load)}
    pc = 0; sp = {GUEST_TOP}; bp = {GUEST_TOP}; ax = 0; running = 1;
    while (running == 1) {{
        if (pc < 0) {{ running = 0; }} else {{ if (pc >= {n}) {{ running = 0; }} else {{
            op = o[pc]; imm = q[pc]; pc = pc + 1;
            {disp}
        }} }}
    }}
    return ax;
}}
"""


def compile_frame_abi(src):
    from c4_min import run_corpus1096 as RC
    code, mp, dl = RC.compile_case(src)
    reasons = RC.classify(code, mp, dl)
    assert not reasons, reasons
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--which", default="sum", help="sum | alu:<name>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine", default="plain", choices=["plain", "spec"])
    ap.add_argument("--depth", type=int, default=2, choices=[2, 3],
                    help="3: the emulator runs an emulator of the guest (spec engine, streamed)")
    ap.add_argument("--draft", default="honest")
    args = ap.parse_args()
    from c4_min.minparam_frames import run as R
    if args.which == "sum":
        guest_src, expect = SRC, 15
    else:
        name = args.which.split(":", 1)[1]
        _, guest_src, expect = [a for a in ALU if a[0] == name][0]
    guest = compile_frame_abi(guest_src)
    gref, _ = R.reference_tokens(guest)
    assert gref["status"] == "halted" and gref["exit"] == expect & 0xFFFFFFFF, gref["exit"]
    e1 = compile_frame_abi(emulator_source(guest))
    if args.depth == 3:
        return depth3(args, guest, gref, e1, expect)
    ref, exp = R.reference_tokens(e1, max_steps=2_000_000)
    assert ref["status"] == "halted", ref["status"]
    net = R.get_net(args.kind)
    t0 = time.time()
    if args.engine == "spec":
        from c4_min.minparam_frames import spec_run as S
        g = S.generate(e1, net=net, drafter=S.TokenDrafter(exp, args.draft), max_tokens=len(exp) + 35)
        g["decode_s"], g["prefill_s"] = g["seconds"], 0.0      # spec: one timing incl. prefill
    else:
        g = R.generate(e1, args.kind, "fast", max_tokens=len(exp) + 35, net=net)
    cmp = R.compare(g["emitted"], exp)
    out = dict(kind=args.kind, which=args.which, fingerprint=net[0].fingerprint(),
               guest_instructions=len(guest), guest_steps=gref["steps"], guest_exit=gref["exit"],
               emulator_instructions=len(e1), emulator_steps=ref["steps"],
               emulator_exit_reference=ref["exit"], expected_exit=expect & 0xFFFFFFFF,
               prompt_tokens=g["prompt_tokens"], emitted_tokens=len(g["emitted"]),
               token_exact=cmp["exact"], first_bad=cmp["first_bad"],
               decode_s=g["decode_s"], prefill_s=g["prefill_s"], wall_s=time.time() - t0,
               engine=args.engine, draft=args.draft, engine_stats=g.get("stats"),
               stream_sha256=hashlib.sha256(json.dumps(g["emitted"]).encode()).hexdigest())
    out["pass"] = bool(cmp["exact"] and ref["exit"] == expect & 0xFFFFFFFF)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    msg = (f"{args.kind} depth-2 {args.which}: emulator {len(e1)} instr, {ref['steps']} machine "
           f"steps, {len(g['emitted'])} tokens all equal to the 0.5B reference stream: "
           f"{cmp['exact']}; exit {ref['exit']} (guest {expect}); {g['decode_s']:.0f}s")
    print(("PROOF_RESULT: PROVEN " if out["pass"] else "PROOF_RESULT: REFUTED ") + msg)
    return 0 if out["pass"] else 1


def depth3(args, guest, gref, e1, expect):
    """Depth 3: E2 = emulator of E1 = emulator of the guest; the frame machine runs E2.  Streamed:
    every emitted token compared on the fly with the reference trace of E2 (spec engine only)."""
    from c4_min import validate_autonomous_corpus88 as V
    from c4_min.minparam_frames import codec as C, run as R, spec_run as S
    assert args.engine == "spec", "depth 3 is run with the speculative engine (streamed check)"
    e2 = compile_frame_abi(emulator_source(e1))
    t0 = time.time()
    ref = V.reference(e2, 20_000_000, C.SP_INIT)
    ref_s = time.time() - t0
    assert ref["status"] == "halted", ref["status"]
    stream = S.TraceStream(ref["trace"])
    net = R.get_net(args.kind)
    prog = []
    def log(m):
        prog.append(m)
        print(json.dumps(m), flush=True)
    dr = stream if args.draft == "honest" else None
    g = S.generate_stream(e2, stream, drafter=dr, net=net, progress_every=2_000_000, log=log)
    out = dict(kind=args.kind, which=args.which, depth=3, fingerprint=net[0].fingerprint(),
               guest_instructions=len(guest), guest_steps=gref["steps"], e1_instructions=len(e1),
               e2_instructions=len(e2), e2_steps=ref["steps"], e2_exit_reference=ref["exit"],
               expected_exit=expect & 0xFFFFFFFF, reference_s=round(ref_s, 1), progress=prog,
               **{k: v for k, v in g.items()})
    out["pass"] = bool(g["exact"] and ref["exit"] == expect & 0xFFFFFFFF)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    msg = (f"{args.kind} depth-3 {args.which}: E2 {len(e2)} instr, {ref['steps']} machine steps, "
           f"{g['emitted']} tokens all equal to the reference stream: {g['exact']}; exit {ref['exit']} "
           f"(guest {expect}); {g['seconds']:.0f}s")
    print(("PROOF_RESULT: PROVEN " if out["pass"] else "PROOF_RESULT: REFUTED ") + msg)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
