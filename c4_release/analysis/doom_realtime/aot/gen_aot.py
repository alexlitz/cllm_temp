#!/usr/bin/env python3
"""Ahead-of-time compile a TRANSLATED machine program (the instruction stream the llmvm-fp64
lanes execute) to C, as an UNTRUSTED fast draft for doom_rt.  *[draft -- AI-written, pending review]*

Input: the binary dump written by `doom_rt --mode <m> --dump-prog <file>`:
  u32 n; then n x (i32 op, u32 imm)  (imm = the machine's CodeCAM imm, imm & 0xffffffff)
Output: <out>/aot_<k>.c (chunks of CH instructions, one C function each) + aot_main.c.

Semantics = src/draft.rs's interpreter loop (int32 wrapping arithmetic over flat memory,
word-granularity store sets).  The generated code never handles: I/O ops, HALT, ops >= 40,
a pc out of range, or a memory access outside the flat array -- it returns AOT_SLOW before
any side effect of that step, and the Rust interpreter executes that one step.  Every
step it does execute is recorded exactly as the interpreter records it.  Nothing here is
trusted: the verifier recomputes every step with the llmvm-fp64 step.

  python3 gen_aot.py prog.bin outdir [--chunk 2000]
"""
import os, struct, sys

CH = 2000
args = sys.argv[1:]
# --mx: the program is an mx program (src/macros.rs; LLMVM_MX=1): imm-generalised PSH / pops /
# LEV and the mx opcodes 42, 43, 45, 62, 46..61, 66..81 are compiled (draft.rs semantics)
MX = "--mx" in args
if MX:
    args.remove("--mx")
if "--chunk" in args:
    i = args.index("--chunk"); CH = int(args[i + 1]); del args[i:i + 2]
src, outdir = args
b = open(src, "rb").read()
n = struct.unpack_from("<I", b, 0)[0]
prog = [struct.unpack_from("<iI", b, 4 + 8 * i) for i in range(n)]
os.makedirs(outdir, exist_ok=True)
IO = {30, 31, 32, 33, 40, 41, 64, 65}

HDR = r"""#include <stdint.h>
typedef struct {
  uint32_t pc, ax, sp, bp;
  uint8_t *mem; uint64_t mem_len;      /* flat memory [0, mem_len) */
  uint32_t *stamp; uint32_t gen;        /* word stamps of the current segment's store set */
  uint32_t *addrs; uint64_t naddrs;     /* store-set byte addresses (capacity checked by the caller) */
  uint32_t *states; uint64_t t, t_end;  /* per-step proposals (pc, ax, sp, bp) */
} St;
#define AOT_BUDGET 0
#define AOT_SLOW 1
#define AOT_JUMP 2
#define OK4(a) ((uint64_t)(a) + 4 <= ML)
#define OK1(a) ((uint64_t)(a) < ML)
static inline uint32_t RD(const uint8_t *m, uint32_t a) { uint32_t v; __builtin_memcpy(&v, m + a, 4); return v; }
static inline void MARK(St *s, uint32_t w) {
  if (s->stamp[w] != s->gen) { s->stamp[w] = s->gen; uint32_t a = w << 2; uint32_t *p = s->addrs + s->naddrs;
    p[0] = a; p[1] = a + 1; p[2] = a + 2; p[3] = a + 3; s->naddrs += 4; } }
static inline void WW(St *s, uint8_t *m, uint32_t a, uint32_t v) {
  __builtin_memcpy(m + a, &v, 4); MARK(s, a >> 2); if (a & 3) MARK(s, (a >> 2) + 1); }
static inline void WB(St *s, uint8_t *m, uint32_t a, uint8_t v) { m[a] = v; MARK(s, a >> 2); }
"""

def alu_expr(op, L, R):
    """draft.rs alu(op, L, R) on uint32 C locals"""
    return {14: f"{L} | {R}", 15: f"{L} ^ {R}", 16: f"{L} & {R}",
            17: f"(uint32_t)({L} == {R})", 18: f"(uint32_t)({L} != {R})",
            19: f"(uint32_t)((int32_t){L} < (int32_t){R})", 20: f"(uint32_t)((int32_t){L} > (int32_t){R})",
            21: f"(uint32_t)((int32_t){L} <= (int32_t){R})", 22: f"(uint32_t)((int32_t){L} >= (int32_t){R})",
            23: f"({R} >= 32 ? 0u : {L} << {R})",
            24: f"(uint32_t)({R} >= 32 ? ((int32_t){L} >> 31) : ((int32_t){L} >> {R}))",
            25: f"{L} + {R}", 26: f"{L} - {R}", 27: f"{L} * {R}",
            28: f"({R} == 0 ? 0u : {L} / {R})", 29: f"({R} == 0 ? 0u : {L} % {R})"}[op]


def step_code(i, op, imm):
    """C for one instruction at pc i; uses locals ax sp bp t; on exit sets s->pc."""
    nxt = i + 1
    S = lambda pc: f"REC({pc});"
    if MX:
        c = mx_code(i, op, imm)
        if c is not None:
            return c
    if op in IO or op == 38 or op >= 40 or op < 0:
        return f"s->pc = {i}; goto slow;"
    simm = imm - (1 << 32) if imm >= (1 << 31) else imm
    shl2 = f"((uint32_t){imm}u << 2)"
    if op == 0:
        return f"ax = bp + {shl2}; {S(nxt)}"
    if op == 1:
        return f"ax = {imm}u; {S(nxt)}"
    if op == 2:
        return f"REC({imm}u); JUMP({imm}u);"
    if op == 3:
        return (f"{{ uint32_t a = sp - 4; if (!OK4(a)) {{ s->pc = {i}; goto slow; }} sp = a; WW(s, m, a, {nxt}u); }} "
                f"REC({imm}u); JUMP({imm}u);")
    if op in (4, 5):
        cond = "ax == 0" if op == 4 else "ax != 0"
        return f"if ({cond}) {{ REC({imm}u); JUMP({imm}u); }} {S(nxt)}"
    if op == 6:
        return (f"{{ uint32_t a = sp - 4; if (!OK4(a)) {{ s->pc = {i}; goto slow; }} WW(s, m, a, bp); bp = a; sp = bp - {shl2}; }} {S(nxt)}")
    if op == 7:
        return f"sp = sp + {shl2}; {S(nxt)}"
    if op == 8:
        return (f"{{ if (!OK4(bp) || !OK4(bp + 4)) {{ s->pc = {i}; goto slow; }} uint32_t nb = RD(m, bp), np = RD(m, bp + 4); "
                f"sp = bp + 8; bp = nb; REC(np); JUMP(np); }}")
    if op == 9:
        return f"if (!OK4(ax)) {{ s->pc = {i}; goto slow; }} ax = RD(m, ax); {S(nxt)}"
    if op == 10:
        return f"{{ if (!OK4(ax)) {{ s->pc = {i}; goto slow; }} int32_t b = (int32_t)(RD(m, ax) & 0xff); ax = (uint32_t)(b >= 128 ? b - 256 : b); }} {S(nxt)}"
    if op in (11, 12):
        chk = "OK4(d)" if op == 11 else "OK1(d)"
        st = "WW(s, m, d, ax)" if op == 11 else "WB(s, m, d, (uint8_t)ax)"
        return (f"{{ if (!OK4(sp)) {{ s->pc = {i}; goto slow; }} uint32_t d = RD(m, sp); if (!{chk}) {{ s->pc = {i}; goto slow; }} "
                f"sp += 4; {st}; }} {S(nxt)}")
    if op == 13:
        return f"{{ uint32_t a = sp - 4; if (!OK4(a)) {{ s->pc = {i}; goto slow; }} sp = a; WW(s, m, a, ax); }} {S(nxt)}"
    if 14 <= op <= 29:
        v = "v"
        e = {14: "v | ax", 15: "v ^ ax", 16: "v & ax",
             17: "(uint32_t)(v == ax)", 18: "(uint32_t)(v != ax)",
             19: "(uint32_t)((int32_t)v < (int32_t)ax)", 20: "(uint32_t)((int32_t)v > (int32_t)ax)",
             21: "(uint32_t)((int32_t)v <= (int32_t)ax)", 22: "(uint32_t)((int32_t)v >= (int32_t)ax)",
             23: "(ax >= 32 ? 0u : v << ax)",
             24: "(uint32_t)(ax >= 32 ? ((int32_t)v >> 31) : ((int32_t)v >> ax))",
             25: "v + ax", 26: "v - ax", 27: "v * ax",
             28: "(ax == 0 ? 0u : v / ax)", 29: "(ax == 0 ? 0u : v % ax)"}[op]
        return f"{{ if (!OK4(sp)) {{ s->pc = {i}; goto slow; }} uint32_t v = RD(m, sp); ax = {e}; sp += 4; }} {S(nxt)}"
    if op in (34, 35, 36, 37, 39):
        return S(nxt)
    return f"s->pc = {i}; goto slow;"

def mx_code(i, op, imm):
    """the mx semantics (draft.rs); None = not an mx-specific instruction"""
    nxt = i + 1
    S = lambda pc: f"REC({pc});"
    x4 = f"((uint32_t){imm}u << 2)"
    slow = f"{{ s->pc = {i}; goto slow; }}"
    if op == 8:
        return (f"{{ if (!OK4(bp) || !OK4(bp + 4)) {slow} uint32_t nb = RD(m, bp), np = RD(m, bp + 4); "
                f"sp = bp + 8 + {x4}; bp = nb; REC(np); JUMP(np); }}")
    if op in (11, 12):
        chk = "OK4(d)" if op == 11 else "OK1(d)"
        st = "WW(s, m, d, ax)" if op == 11 else "WB(s, m, d, (uint8_t)ax)"
        return (f"{{ if (!OK4(sp)) {slow} uint32_t d = RD(m, sp); if (!{chk}) {slow} "
                f"sp += 4 + {x4}; {st}; }} {S(nxt)}")
    if op == 13:
        return f"{{ uint32_t a = sp - 4 - {x4}; if (!OK4(a)) {slow} sp = a; WW(s, m, a, ax); }} {S(nxt)}"
    if 14 <= op <= 29:
        return f"{{ if (!OK4(sp)) {slow} uint32_t v = RD(m, sp); ax = {alu_expr(op, 'v', 'ax')}; sp += 4 + {x4}; }} {S(nxt)}"
    if op == 42:
        return (f"{{ uint32_t a = sp - 12; if (!OK4(a)) {slow} sp = a; WW(s, m, a, {nxt}u); }} "
                f"REC({imm}u); JUMP({imm}u);")
    if op == 43:
        return f"{{ uint32_t a = bp + {x4}; if (!OK4(a)) {slow} ax = RD(m, a); }} {S(nxt)}"
    if op == 45:
        return (f"{{ uint32_t a = bp + {x4}, b = sp - 8; if (!OK4(a) || !OK4(b)) {slow} "
                f"ax = RD(m, a); sp = b; WW(s, m, b, ax); }} {S(nxt)}")
    if op == 62:
        return f"{{ uint32_t b = sp - 8; if (!OK4(b)) {slow} ax = bp + {x4}; sp = b; WW(s, m, b, ax); }} {S(nxt)}"
    if 46 <= op <= 61:
        return (f"{{ uint32_t b = sp - 8, k = {imm}u; if (!OK4(b)) {slow} WW(s, m, b, ax); "
                f"ax = {alu_expr(op - 32, 'ax', 'k')}; }} {S(nxt)}")
    if 66 <= op <= 81:
        return (f"{{ uint32_t a = bp + {x4}, b = sp - 8; if (!OK4(a) || !OK4(b)) {slow} uint32_t x = RD(m, a); "
                f"WW(s, m, b, ax); ax = {alu_expr(op - 52, 'ax', 'x')}; }} {S(nxt)}")
    return None


nch = (n + CH - 1) // CH
for c in range(nch):
    lo, hi = c * CH, min(n, (c + 1) * CH)
    L = [HDR]
    L.append(f"uint32_t aot_c{c}(St *s) {{")
    L.append("  uint8_t *m = s->mem; const uint64_t ML = s->mem_len;")
    L.append("  uint32_t ax = s->ax, sp = s->sp, bp = s->bp; uint64_t t = s->t; const uint64_t te = s->t_end; uint32_t *st = s->states;")
    L.append(f"  static void *T[{hi - lo}] = {{" + ",".join(f"&&L{i}" for i in range(lo, hi)) + "};")
    # REC: record the step; stop at the budget with pc = the next pc
    L.append("#define REC(P) do { uint32_t _p = (P); uint32_t *_w = st + 4 * t; _w[0] = _p; _w[1] = ax; _w[2] = sp; _w[3] = bp; "
             "if (++t == te) { s->pc = _p; goto budget; } } while (0)")
    L.append(f"#define JUMP(P) do {{ uint32_t _q = (P); if (_q >= {lo}u && _q < {hi}u) goto *T[_q - {lo}u]; s->pc = _q; goto jump; }} while (0)")
    L.append(f"  goto *T[s->pc - {lo}u];")
    for i in range(lo, hi):
        op, imm = prog[i]
        L.append(f"L{i}: {step_code(i, op, imm)}")
    L.append(f"  s->pc = {hi}; goto jump;")
    L.append("budget: s->ax = ax; s->sp = sp; s->bp = bp; s->t = t; return AOT_BUDGET;")
    L.append("jump: s->ax = ax; s->sp = sp; s->bp = bp; s->t = t; return AOT_JUMP;")
    L.append("slow: s->ax = ax; s->sp = sp; s->bp = bp; s->t = t; return AOT_SLOW;")
    L.append("#undef REC\n#undef JUMP\n}")
    open(os.path.join(outdir, f"aot_{c}.c"), "w").write("\n".join(L) + "\n")

M = [HDR]
for c in range(nch):
    M.append(f"uint32_t aot_c{c}(St *s);")
M.append(f"static uint32_t (*const CH_FN[{nch}])(St *) = {{" + ",".join(f"aot_c{c}" for c in range(nch)) + "};")
M.append(f"""
/* run until the budget (t == t_end), or a step the C code does not execute (returns AOT_SLOW
   with s->pc = that step's pc, registers and t as before it) */
uint32_t aot_run(St *s) {{
  for (;;) {{
    if (s->t >= s->t_end) return AOT_BUDGET;
    if (s->pc >= {n}u) return AOT_SLOW;
    uint32_t r = CH_FN[s->pc / {CH}u](s);
    if (r != AOT_JUMP) return r;
  }}
}}
uint32_t aot_n(void) {{ return {n}u; }}
""")
open(os.path.join(outdir, "aot_main.c"), "w").write("\n".join(M) + "\n")
print(f"{n} instructions, {nch} chunks -> {outdir}")
