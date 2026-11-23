#!/usr/bin/env python3
"""OWN-FORWARD self-emulation for the SHIPPED fp64 machine (llmvm-fp64).

A c4 program, running ON the machine, that computes the MACHINE'S OWN STEP
FUNCTION in its designed-cell form — not an if-else ISA interpreter:

  * FETCH   — the address-keyed CodeCAM (unique keys) as a table read at PC;
  * READS   — the four shared memory reads (mem[SP], mem[AX], mem[BP],
              mem[BP+4]) as the softmax1+ALiBi CAM cell's DECISION computation:
              score(row) = 4096*match - age over the write log, argmax vs the
              sink (score 0, value 0 = ZFOD).  This is the documented
              byte-exact collapse (softmax_cam_read == gather_value); the
              end-to-end gate re-verifies it through the emulator;
  * DECODE  — the one-hot (op == k);
  * COMMIT  — next = sum_k onehot[k] * candidate_k, the literal mul-add
              commit_onehot, accumulated over the op set (no switch);
  * UPDATE  — registers committed, one write-log row appended per step
              (addr/val/active), HALT freezes.

Scope: the machine's Phase-1 datapath (IMM LEA PSH ADD SUB CMPx6 LI LC SI SC
JMP BZ BNZ JSR ENT ADJ LEV NOP HALT).  The Phase-2 ALU families (bit-serial
SiLU-gate OR/AND/XOR, half-limb MUL, long-division DIV/MOD) are documented as
the next milestone in docs/OWNFORWARD_SELFEMU.md.

Gates (this file): for each battery program, run the REAL machine capturing
(pc, sp, bp, ax) after every step + the memory write log; run the EMULATOR on
the machine (its own printf trace + write-log dump); require byte-exact
equality of both, values normalized mod 2^32.

    PYTHONHASHSEED=0 python -m c4_min.ownforward.gen_emulator            # gates
    PYTHONHASHSEED=0 python -m c4_min.ownforward.gen_emulator --loop     # + the slow loop battery entry
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32")

import torch  # noqa: E402

from c4vm_minflop_fp32 import isa  # noqa: E402
from c4vm_minflop_fp32.api import compile_c, _halves, _join_SP as _joinSP, _join_AX as _joinAXt  # noqa: E402
from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM  # noqa: E402
from c4vm_minflop_fp32.abi import _install_compiler_abi, STACK_TOP, _MASK32  # noqa: E402

M32 = 0xFFFFFFFF
STACK_INIT = STACK_TOP

# The Phase-1 op slice (opcode ids from isa).
OPS = [("IMM", isa.IMM), ("LEA", isa.LEA), ("JMP", isa.JMP), ("JSR", isa.JSR),
       ("BZ", isa.BZ), ("BNZ", isa.BNZ), ("ENT", isa.ENT), ("ADJ", isa.ADJ),
       ("LEV", isa.LEV), ("LI", isa.LI), ("LC", isa.LC), ("SI", isa.SI),
       ("SC", isa.SC), ("PSH", isa.PSH), ("SHL", isa.SHL), ("SHR", isa.SHR),
       ("MUL", isa.MUL), ("DIV", isa.DIV), ("MOD", isa.MOD),
       ("EQ", isa.EQ), ("NE", isa.NE),
       ("LT", isa.LT), ("GT", isa.GT), ("LE", isa.LE), ("GE", isa.GE),
       ("ADD", isa.ADD), ("SUB", isa.SUB), ("NOP", isa.NOP), ("HALT", isa.HALT)]

BATTERY = [
    ("straightline",
     "int main() { int a; int b; a = 5; b = 3; return a + b; }"),
    ("branch",
     "int main() { int a; a = 2 + 2; if (a == 5) { return 1; } return 10; }"),
    ("cmpmix",
     "int main() { int a; int b; a = 7; b = 3; if (a > b) { if (a >= 7) { "
     "if (b != 4) { return 1; } } } return 0; }"),
    ("array",
     "int main() { int i; int s; int *p; p = 64; i = 0; s = 0; "
     "while (i < 4) { p[0] = i; s = s + p[0]; i = i + 1; } return s; }"),
    ("callchain",
     "int f(int x) { return x + 1; }\n"
     "int g(int x) { return f(x) + f(x); }\n"
     "int main() { return g(3); }"),
    # slow entry, opt-in: ~350K machine steps
    ("loopsum",
     "int main() { int s; int i; s = 0; i = 1; while (i < 6) { s = s + i; "
     "i = i + 1; } return s; }"),
]


# opt-in entry (``--only divide``): DIV + MOD through the half-limb restoring divide
EXTRA_DIVIDE = (
    "divide",
    "int main() { int a; int b; int q; int r; a = 100; b = 7; q = a / b; r = a % b; "
    "if (q == 14) { if (r == 2) { return a / b + a % b; } } return 0 - 1; }")


# opt-in regression entries (``--only shiftsign`` / ``--only divbig``): the three
# counterexamples of docs/PROOF_FASTPATH_SOUNDNESS.md S6 through the WHOLE emulator
EXTRA_REGRESSION = [
    ("shiftsign",
     "int main() { int a; int b; int c; a = 0 - 8; b = a >> 1; c = 5 << (0 - 1); "
     "if (b == 0 - 4) { if (c == 0) { return 1; } } return 0; }"),
    ("divbig",
     "int main() { int a; int b; a = 70000; b = 40000; "
     "if (a % b == 30000) { if (a / b == 1) { return 1; } } return 0; }"),
]

# ``--only helpers``: the emulator's own shl()/shr()/divmod() text, called ON THE
# MACHINE next to the machine's native SHL/SHR/DIV/MOD on the same operands, plus the
# ISA specification computed in Python.  (op, v, n) with v, n as 32-bit patterns.
HELPER_CASES = [
    ("SHR", 0xFFFFFFF8, 1),               # -8 >> 1   (old emulator 0x7FFFFFFC)
    ("SHL", 5, 0xFFFFFFFF),               # 5 << -1   (old emulator 5)
    ("MOD", 70000, 40000),                # (old emulator 161072)
    ("DIV", 70000, 40000),
    ("DIV", 4109064068, 3547106304), ("MOD", 4109064068, 3547106304),
    ("SHR", 0x80000000, 31), ("SHR", 0x80000001, 0x80000000), ("SHR", 0x7FFFFFFF, 32),
    ("SHR", 0xFFFFFFFF, 0), ("SHR", 12345, 3), ("SHL", 1, 31), ("SHL", 3, 32),
    ("SHL", 0xFFFFFFFF, 0xFFFFFFE0), ("SHL", 12345, 3),
    ("DIV", 0xFFFFFFFF, 0xFFFFFFFF), ("MOD", 0xFFFFFFFE, 0xFFFFFFFF),
    ("DIV", 0xFFFFFFFF, 65536), ("MOD", 0xFFFFFFFF, 65537), ("DIV", 100, 7),
    ("MOD", 5, 0), ("DIV", 5, 0),
]


def _c_lit(v):
    """A 32-bit pattern as a c4 expression (no unary minus / no literal >= 2^31)."""
    v &= M32
    if v < 0x80000000:
        return str(v)
    return f"(0 - {0x100000000 - v - 1} - 1)"


def _spec(op, v, n):
    sx = v - 0x100000000 if v & 0x80000000 else v
    if op == "SHL":
        return (v << min(n, 32)) & M32
    if op == "SHR":
        return (sx >> min(n, 32)) & M32
    if op == "DIV":
        return (v // n) & M32 if n else 0
    return (v % n) & M32 if n else 0


def helpers_source():
    """The emulator's helper functions (verbatim from emulator_source) + a main that
    prints, per case, the helper's result and the machine's NATIVE op result."""
    instrs, _ = compile_c(BATTERY[0][1])
    full = emulator_source(instrs)
    helpers = full[full.index("int shl("):full.index("int camread(")]
    body = ["int main() {", "    int a; int b;"]
    for op, v, n in HELPER_CASES:
        body.append(f"    a = {_c_lit(v)}; b = {_c_lit(n)};")
        if op == "SHL":
            body.append('    printf("%d %d\\n", shl(a, b), a << b);')
        elif op == "SHR":
            body.append('    printf("%d %d\\n", shr(a, b), a >> b);')
        else:
            body.append("    divmod(a, b);")
            nat = "a / b" if op == "DIV" else "a % b"
            body.append(f'    printf("%d %d\\n", {"gq" if op == "DIV" else "gr"}, {nat});')
    body += ["    return 0;", "}"]
    return "int gq; int gr;\n" + helpers.replace("int gq; int gr;", "") + "\n".join(body)


def helpers_gate():
    """Run the emulator's helper functions ON THE MACHINE against the machine's own
    native SHL/SHR/DIV/MOD and the ISA spec.  Returns (ok, rows, result)."""
    import importlib
    run_c = importlib.import_module(compile_c.__module__).run_c
    r = run_c(helpers_source(), max_steps=20_000_000)
    lines = [l.split() for l in r.stdout.decode("latin-1").splitlines() if l.strip()]
    rows = []
    for (op, v, n), parts in zip(HELPER_CASES, lines):
        emu, nat = int(parts[0]) & M32, int(parts[1]) & M32
        rows.append(dict(op=op, v=v, n=n, emulator=emu, machine_native=nat,
                         spec=_spec(op, v, n), ok=(emu == nat == _spec(op, v, n))))
    ok = len(rows) == len(HELPER_CASES) and all(x["ok"] for x in rows) and r.halted
    return ok, rows, r



# --------------------------------------------------------------------------- #
def _joinPC(vm):
    return int(round(float(vm.PChi[0]))) * 65536 + int(round(float(vm.PClo[0])))


def _joinBP(vm):
    return int(round(float(vm.BPhi[0]))) * 65536 + int(round(float(vm.BPlo[0])))


def run_real(instrs):
    vm = Fp32LimbFullISAVM(instrs, B=1, device="cpu", mask=_MASK32, files={})
    _install_compiler_abi(vm)
    vm.PChi, vm.PClo = _halves(0, vm)
    vm.SPhi, vm.SPlo = _halves(STACK_INIT, vm)
    vm.BPhi, vm.BPlo = _halves(STACK_INIT, vm)
    vm.AXhi, vm.AXlo = _halves(0, vm)
    trace, wlog = [], []
    # record every committed write (addr, val) in order — the write-log ground truth
    orig_write = vm.mem.write
    def rec_write(a_hi, a_lo, v_hi, v_lo, active):
        if float(active[0]) > 0.5:
            wlog.append((((int(round(float(a_hi[0]))) & 0xFFFF) * 65536 + (int(round(float(a_lo[0]))) & 0xFFFF)) & M32, ((int(round(float(v_hi[0]))) & 0xFFFF) * 65536 + (int(round(float(v_lo[0]))) & 0xFFFF)) & M32))
        orig_write(a_hi, a_lo, v_hi, v_lo, active)
    vm.mem.write = rec_write
    steps = 0
    while steps < 200_000 and not bool(vm.halted[0]):
        vm.io._cur_sp = _joinSP(vm)
        vm.step()
        steps += 1
        trace.append((_joinPC(vm), _joinSP(vm) & M32, _joinBP(vm), _joinAXt(vm) & M32))
    return trace, wlog, steps


# --------------------------------------------------------------------------- #
# the EMULATOR program (subset-C, the machine's own dialect)
# --------------------------------------------------------------------------- #
def _cands(op_name, k, V):
    """One op's candidate expressions (or None for the default), as C exprs in
    terms of: pc, sp, bp, ax, imm, stk, liv, lbp, lpc (all locals of the step)."""
    d = {
        "IMM":  ("pc1", "sp", "bp", "imm", None, None, None),
        "LEA":  ("pc1", "sp", "bp", "bp + 4 * imm", None, None, None),
        "JMP":  ("imm", "sp", "bp", "ax", None, None, None),
        "JSR":  ("imm", "sp - 4", "bp", "ax", "sp - 4", "pc + 1", "1"),
        "BZ":   ("bzsel", "sp", "bp", "ax", None, None, None),
        "BNZ":  ("bnzsel", "sp", "bp", "ax", None, None, None),
        "ENT":  ("pc1", "sp - 4 - 4 * imm", "sp - 4", "ax", "sp - 4", "bp", "1"),
        "ADJ":  ("pc1", "sp + 4 * imm", "bp", "ax", None, None, None),
        "LEV":  ("lpc", "bp + 8", "lbp", "ax", None, None, None),
        "LI":   ("pc1", "sp", "bp", "liv", None, None, None),
        "LC":   ("pc1", "sp", "bp", "lcsel", None, None, None),
        "SI":   ("pc1", "sp + 4", "bp", "ax", "stk", "ax", "1"),
        "SC":   ("pc1", "sp + 4", "bp", "ax", "stk", "ax % 256", "1"),
        "PSH":  ("pc1", "sp - 4", "bp", "ax", "sp - 4", "ax", "1"),
        "EQ":   ("pc1", "sp + 4", "bp", "eqr", None, None, None),
        "NE":   ("pc1", "sp + 4", "bp", "ner", None, None, None),
        "LT":   ("pc1", "sp + 4", "bp", "ltr", None, None, None),
        "GT":   ("pc1", "sp + 4", "bp", "gtr", None, None, None),
        "LE":   ("pc1", "sp + 4", "bp", "ler", None, None, None),
        "GE":   ("pc1", "sp + 4", "bp", "ger", None, None, None),
        "ADD":  ("pc1", "sp + 4", "bp", "stk + ax", None, None, None),
        "SUB":  ("pc1", "sp + 4", "bp", "stk - ax", None, None, None),
        "SHL":  ("pc1", "sp + 4", "bp", "shl(stk, ax)", None, None, None),
        "SHR":  ("pc1", "sp + 4", "bp", "shr(stk, ax)", None, None, None),
        "MUL":  ("pc1", "sp + 4", "bp", "stk * ax", None, None, None),
        "DIV":  ("pc1", "sp + 4", "bp", "gq", None, None, None),
        "MOD":  ("pc1", "sp + 4", "bp", "gr", None, None, None),
        "NOP":  None,
        "HALT": None,
    }
    return d[op_name]


def emulator_source(instrs) -> str:
    ncode = len(instrs)
    load = "\n".join(f"    cop[{i}] = {int(ins.op)};  cimm[{i}] = {int(ins.imm)};"
                     for i, ins in enumerate(instrs))
    acc = []
    for name, k in OPS:
        c = _cands(name, k, None)
        if c is None:
            c = ("pc1", "sp", "bp", "ax", None, None, None)
        pc_e, sp_e, bp_e, ax_e, wa, wv, wk = c
        acc.append(f"        if (op == {k}) {{ oh = 1; }}")
        acc.append(f"        cpc = cpc + oh * ({pc_e});")
        acc.append(f"        csp = csp + oh * ({sp_e});")
        acc.append(f"        cbp = cbp + oh * ({bp_e});")
        acc.append(f"        cax = cax + oh * ({ax_e});")
        if wa is not None:
            acc.append(f"        cwa = cwa + oh * ({wa});")
            acc.append(f"        cwv = cwv + oh * ({wv});")
            acc.append(f"        cwk = cwk + oh * ({wk});")
        acc.append("        oh = 0;")
    accumulate = "\n".join(acc)
    return f"""
int *cop; int *cimm;
int *la; int *lv; int *lk;
int nlog;
int ncode;

/* The machine's shift count is the UNSIGNED value of AX, saturated at the width:
   SHL(v, n) = (v << min(n, 32)) mod 2^32, SHR(v, n) = (signed v) >> min(n, 32)
   (arithmetic).  In this dialect '<' / '>=' are SIGNED and '/' / '%' are UNSIGNED,
   so an unsigned count >= 2^31 is 'n < 0', and a negative SHR operand is floored
   through its complement: floor(v / p) = -1 - ((-1 - v) / p) with 0 <= -1 - v < 2^31. */
int shl(int v, int n) {{
    int i; int r;
    if (n < 0) {{ return 0; }}
    if (n >= 32) {{ return 0; }}
    r = v; i = 0;
    while (i < n) {{ r = r * 2; i = i + 1; }}
    return r;
}}

int shr(int v, int n) {{
    int i; int p;
    if (n < 0) {{ if (v < 0) {{ return 0 - 1; }} return 0; }}
    if (n >= 32) {{ if (v < 0) {{ return 0 - 1; }} return 0; }}
    p = 1; i = 0;
    while (i < n) {{ p = p * 2; i = i + 1; }}
    if (v < 0) {{ return (0 - 1) - ((0 - 1 - v) / p); }}
    return v / p;
}}

int gq; int gr;
int divmod(int v, int d) {{
    int i; int b; int rhi; int rlo; int qhi; int qlo; int dhi; int dlo; int p; int ge; int t;
    gq = 0; gr = 0;
    if (d == 0) {{ return; }}
    dhi = d / 65536; dlo = d % 65536;
    rhi = 0; rlo = 0; qhi = 0; qlo = 0;
    i = 31;
    while (i >= 0) {{
        p = 1; b = 0;
        while (b < i) {{ p = p * 2; b = b + 1; }}
        t = v / p; t = t % 2;                       /* bit i of v */
        rlo = rlo * 2 + t; rhi = rhi * 2;           /* rem = rem<<1 | bit */
        if (rlo >= 65536) {{ rlo = rlo - 65536; rhi = rhi + 1; }}
        qlo = qlo * 2; qhi = qhi * 2;
        if (qlo >= 65536) {{ qlo = qlo - 65536; qhi = qhi + 1; }}
        ge = 0;
        if (rhi > dhi) {{ ge = 1; }}
        if (rhi == dhi) {{ if (rlo >= dlo) {{ ge = 1; }} }}
        if (ge == 1) {{                               /* rem = rem - d, 16-bit borrow */
            if (rlo >= dlo) {{ rlo = rlo - dlo; rhi = rhi - dhi; }}
            else {{ rlo = rlo + 65536 - dlo; rhi = rhi - dhi - 1; }}
            qlo = qlo + 1;
        }}
        i = i - 1;
    }}
    gq = qhi * 65536 + qlo;
    gr = rhi * 65536 + rlo;
    return 0;
}}

int camread(int q) {{
    int i; int s; int best; int bi;
    best = 0; bi = 0 - 1;
    i = 0;
    while (i < nlog) {{
        s = 0 - (nlog - i);
        if (lk[i] == 1) {{ if (la[i] == q) {{ s = 4096 - (nlog - i); }} }}
        if (s > best) {{ best = s; bi = i; }}
        i = i + 1;
    }}
    if (bi < 0) {{ return 0; }}
    return lv[bi];
}}

int main() {{
    int pc; int sp; int bp; int ax;
    int op; int imm; int running; int oh; int k;
    int cpc; int csp; int cbp; int cax; int cwa; int cwv; int cwk;
    int stk; int liv; int lbp; int lpc; int pc1; int bzsel; int bnzsel; int lcsel;
    int eqr; int ner; int ltr; int gtr; int ler; int ger; int t; int i; int nstep;
    cop = malloc({4 * ncode + 64});
    cimm = malloc({4 * ncode + 64});
    la = malloc(4096);
    lv = malloc(4096);
    lk = malloc(4096);
    nlog = 0;
    ncode = {ncode};
{load}
    pc = 0; sp = {STACK_INIT}; bp = {STACK_INIT}; ax = 0;
    running = 1; nstep = 0;
    while (running == 1) {{
        if (pc < 0) {{ running = 0; }}
        else {{ if (pc >= ncode) {{ running = 0; }}
        else {{
            op = cop[pc];
            imm = cimm[pc];
            stk = camread(sp);
            liv = camread(ax);
            lbp = camread(bp);
            lpc = camread(bp + 4);
            pc1 = pc + 1;
            bzsel = pc1; if (ax == 0) {{ bzsel = imm; }}
            bnzsel = pc1; if (ax != 0) {{ bnzsel = imm; }}
            lcsel = liv % 256; if (lcsel >= 128) {{ lcsel = lcsel - 256; }}
            eqr = 0; if (stk == ax) {{ eqr = 1; }}
            ner = 0; if (stk != ax) {{ ner = 1; }}
            ltr = 0; if (stk < ax) {{ ltr = 1; }}
            gtr = 0; if (stk > ax) {{ gtr = 1; }}
            ler = 0; if (stk <= ax) {{ ler = 1; }}
            ger = 0; if (stk >= ax) {{ ger = 1; }}
            if (op == {isa.DIV}) {{ divmod(stk, ax); }}
            if (op == {isa.MOD}) {{ divmod(stk, ax); }}
            cpc = 0; csp = 0; cbp = 0; cax = 0; cwa = 0; cwv = 0; cwk = 0;
            oh = 0;
            /* the one-hot mul-add commit over the op set */
{accumulate}
            pc = cpc; sp = csp; bp = cbp; ax = cax;
            la[nlog] = cwa; lv[nlog] = cwv; lk[nlog] = cwk; nlog = nlog + 1;
            nstep = nstep + 1;
            if (nstep > 400) {{ running = 0; printf("CAP %d\n", pc); }}
            if (op == {isa.HALT}) {{ running = 0; }}
            printf("%d %d %d %d\\n", pc, sp, bp, ax);
        }} }}
    }}
    i = 0;
    while (i < nlog) {{
        if (lk[i] == 1) {{ printf("W %d %d\\n", la[i], lv[i]); }}
        i = i + 1;
    }}
    return ax;
}}
"""


# --------------------------------------------------------------------------- #
# run the EMULATOR on the machine, parse its trace
# --------------------------------------------------------------------------- #
def run_emulator(instrs):
    from c4vm_minflop_fp32.api import run_c
    src = emulator_source(instrs)
    r = run_c(src, max_steps=20_000_000)
    trace, wlog = [], []
    for line in r.stdout.decode("latin-1").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "W":
            wlog.append((int(parts[1]) & M32, int(parts[2]) & M32))
        else:
            trace.append(tuple(int(p) & M32 for p in parts[:4]))
    return r, trace, wlog


def main():
    with_loop = "--loop" in sys.argv
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    torch.set_num_threads(1)
    import time
    passed = 0
    total = 0
    if only == "helpers":
        t0 = time.time()
        ok, rows, r = helpers_gate()
        for x in rows:
            print(f"  {x['op']} v={x['v']:#x} n={x['n']:#x}: emulator {x['emulator']:#x} "
                  f"machine-native {x['machine_native']:#x} spec {x['spec']:#x} "
                  f"{'ok' if x['ok'] else 'MISMATCH'}")
        print(f"helpers: {'PASS' if ok else 'FAIL'} ({len(rows)}/{len(HELPER_CASES)} cases, "
              f"{r.steps} machine-steps, {time.time() - t0:.0f}s wall)")
        print(f"OWN-FORWARD GATES: {int(ok)}/1")
        return 0 if ok else 1
    battery = BATTERY + [EXTRA_DIVIDE] + EXTRA_REGRESSION
    for name, src in battery:
        if only is not None:
            if name != only:
                continue
        elif name in ("divide", "shiftsign", "divbig"):
            continue                      # opt-in: --only <name>
        elif name == "loopsum" and not with_loop:
            print(f"{name}: SKIPPED (slow; --loop to include)")
            continue
        total += 1
        instrs, _mem = compile_c(src)
        t0 = time.time()
        rtrace, rwlog, rsteps = run_real(instrs)
        r, etrace, ewlog = run_emulator(instrs)
        dt = time.time() - t0
        ok_trace = rtrace == etrace
        ok_w = rwlog == ewlog
        ok = ok_trace and ok_w and r.halted
        passed += ok
        print(f"{name}: {'PASS' if ok else 'FAIL'} "
              f"(real {rsteps} steps; emulator {r.steps} machine-steps, "
              f"{dt:.0f}s wall; trace {'==' if ok_trace else 'DIFF'} "
              f"({len(rtrace)} vs {len(etrace)} rows), "
              f"writelog {'==' if ok_w else 'DIFF'} ({len(rwlog)} vs {len(ewlog)}))")
        if not ok:
            for i, (a, b) in enumerate(zip(rtrace, etrace)):
                if a != b:
                    print(f"  first trace divergence step {i}: real {a} vs emu {b}")
                    break
            for i, (a, b) in enumerate(zip(rwlog, ewlog)):
                if a != b:
                    print(f"  first write divergence {i}: real {a} vs emu {b}")
                    break
    print(f"OWN-FORWARD GATES: {passed}/{total}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
