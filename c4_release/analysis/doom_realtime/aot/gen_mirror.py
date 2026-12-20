#!/usr/bin/env python3
"""Compile a TRANSLATED machine program (the instruction stream the llmvm-fp64 lanes execute)
to a C "mirror": an UNTRUSTED fast draft that runs the program on the machine's flat memory
WITHOUT per-step recording.  It is the sequential half of the checkpoint-parallel draft
(src/mirror.rs): it emits only round-boundary checkpoints (registers, seam state, the round's
store set); parallel expanders re-run each round with the recording AOT draft (gen_aot.py)
to produce the per-step proposals the verifier checks.  Nothing here is trusted.
*[draft -- AI-written, pending review]*

Differences from gen_aot.py (same semantics, same memory, same store set at word granularity):
  * labels only at basic-block leaders (gcc keeps ax/sp/bp in registers across a block);
  * the step budget is charged per block (one compare per block, not per step); a block
    that does not fit in the remaining budget returns MIR_NEAR and the Rust interpreter
    finishes the round step by step;
  * no per-step (pc, ax, sp, bp) record;
  * PUTCHAR (op 65) is executed in C into a byte buffer; the Rust side replays the bytes
    through DoomIO::putchar_byte, in order, before any other I/O step.
Exits before any side effect of a step it does not execute: I/O other than PUTCHAR, HALT,
ops >= 40, a pc out of range, a memory access outside the flat array (MIR_SLOW), a pc
that is not a block leader (MIR_NOENTRY).

  python3 gen_mirror.py prog.bin outdir [--chunk 4000]
"""
import os, struct, sys

CH = 4000
args = sys.argv[1:]
# --mx: the program is an mx program (src/macros.rs, LLMVM_MX=1; perf/doom-realtime-2):
# imm-generalised PSH / pops / LEV and the mx opcodes 42 JSRP, 43 LDL, 45 LDLP, 46..61 OPI,
# 62 LEAP, 66..81 OPL are compiled with draft.rs semantics; STL (44) and the mx2
# measurement-only opcodes (83..111) go to the interpreter.
MX = "--mx" in args
if MX:
    args.remove("--mx")
# --dirty: no store set; every store sets one byte per 4 KiB page in a dirty map
# (s->stamp is then a uint8_t map, page = byte address >> 12; a word store marks the pages of
# its first and last byte, no branch).  The checkpoint is the dirty pages.  ABI 3.
DIRTY = "--dirty" in args
if DIRTY:
    args.remove("--dirty")
# --wasm: no computed goto (WebAssembly has no indirect branch): the per-chunk label table
# becomes a switch (clang lowers it to br_table).  Same semantics, same ABI.  Used for the
# browser build (build_wasm_mirror.sh).
WASM = "--wasm" in args
if WASM:
    args.remove("--wasm")
# --slot N: syscall argument spacing in bytes (8: the padded translation; 4: the compact
# translation of lean images, LLMVM_DOOM_COMPACT=1); used by PUTCHAR
SLOT = 8
if "--slot" in args:
    i = args.index("--slot"); SLOT = int(args[i + 1]); del args[i:i + 2]
# --opt (base ISA only; same semantics, same ABI): per basic block, ONE bounds check of the
# whole stack range the block touches (relative to SP at block entry) instead of one per stack
# access, and stack-top forwarding: a pop that reads a slot this block pushed takes the pushed
# value from a register (the store itself still happens; nothing else in the block can have
# changed that slot: stack slots are 4-aligned offsets from the entry SP, and any store through
# a non-stack address (SI/SC) drops every forwarded value).  If the block-entry check fails the
# block exits before its first step (MIR_SLOW) and the Rust interpreter runs it step by step.
OPT = "--opt" in args
if OPT:
    args.remove("--opt")
MXOK = {42, 43, 45, 62} | set(range(46, 62)) | set(range(66, 82))
if "--chunk" in args:
    i = args.index("--chunk"); CH = int(args[i + 1]); del args[i:i + 2]
src, outdir = args
b = open(src, "rb").read()
n = struct.unpack_from("<I", b, 0)[0]
prog = [struct.unpack_from("<iI", b, 4 + 8 * i) for i in range(n)]
os.makedirs(outdir, exist_ok=True)
IO = {30, 31, 32, 33, 40, 41, 64, 65}
PUTCHAR = 65


def is_slow(op):
    if MX and op in MXOK:
        return False
    # (before --opt this read `... or op >= 40 ...`, which also sent PUTCHAR (65) to the Rust
    # interpreter: the C PUTCHAR below was never used; --opt compiles it, as documented)
    if OPT:
        return (op in IO and op != PUTCHAR) or op == 38 or (op >= 40 and op not in IO) or op < 0
    return (op in IO and op != PUTCHAR) or op == 38 or op >= 40 or op < 0


def ends_block(op):
    return op in (2, 3, 4, 5, 8) or (MX and op == 42) or is_slow(op)


# leaders: entry, branch targets, the instruction after any control transfer / slow op,
# chunk starts (so every chunk's first block is self-contained)
lead = bytearray(n + 1)
lead[0] = 1
for i, (op, imm) in enumerate(prog):
    if (op in (2, 3, 4, 5) or (MX and op == 42)) and imm < n:
        lead[imm] = 1
    if ends_block(op):
        lead[i + 1] = 1
    if is_slow(op):
        lead[i] = 1  # a slow op is a block of its own (it only exits)
for c in range(0, n, CH):
    lead[c] = 1
lead[n] = 1

HDR = r"""#include <stdint.h>
typedef struct {
  uint32_t pc, ax, sp, bp;
  uint8_t *mem; uint64_t mem_len;       /* flat memory [0, mem_len) */
  uint32_t *stamp; uint32_t gen;        /* word stamps of the current ROUND's store set */
  uint32_t *addrs; uint64_t naddrs;     /* store-set byte addresses (capacity checked by the caller) */
  int64_t bud;                          /* steps left in the round */
  uint64_t addr_cap;                    /* store-set entries allowed before MIR_ADDRFULL */
  uint8_t *out; uint64_t nout, out_cap; /* PUTCHAR bytes not yet replayed through DoomIO */
} MS;
#define MIR_NEAR 0     /* the next block does not fit in the budget (pc = its first instruction) */
#define MIR_SLOW 1     /* a step the C code does not execute (pc = that step) */
#define MIR_JUMP 2
#define MIR_NOENTRY 3  /* pc is not a block leader */
#define MIR_OUTFULL 4  /* PUTCHAR buffer full (pc = the PUTCHAR) */
#define MIR_ADDRFULL 5 /* store-set buffer near capacity (pc = a block leader) */
#define OK4(a) ((uint64_t)(a) + 4 <= ML)
#define OK1(a) ((uint64_t)(a) < ML)
static inline uint32_t RD(const uint8_t *m, uint32_t a) { uint32_t v; __builtin_memcpy(&v, m + a, 4); return v; }
static inline void MARK(MS *s, uint32_t w) {
  if (__builtin_expect(s->stamp[w] != s->gen, 0)) { s->stamp[w] = s->gen; uint32_t a = w << 2; uint32_t *p = s->addrs + s->naddrs;
    p[0] = a; p[1] = a + 1; p[2] = a + 2; p[3] = a + 3; s->naddrs += 4; } }
static inline void WW(MS *s, uint8_t *m, uint32_t a, uint32_t v) {
  __builtin_memcpy(m + a, &v, 4); MARK(s, a >> 2); if (a & 3) MARK(s, (a >> 2) + 1); }
static inline void WB(MS *s, uint8_t *m, uint32_t a, uint8_t v) { m[a] = v; MARK(s, a >> 2); }
"""
if DIRTY:
    HDR = HDR.replace("static inline void WW(", "static inline void WW_UNUSED(").replace("static inline void WB(", "static inline void WB_UNUSED(") + r"""
#define WW(s_, m_, a_, v_) do { uint32_t _a = (a_), _v = (v_); __builtin_memcpy((m_) + _a, &_v, 4); dm[_a >> 12] = 1; dm[(_a + 3u) >> 12] = 1; } while (0)
#define WB(s_, m_, a_, v_) do { uint32_t _a = (a_); (m_)[_a] = (v_); dm[_a >> 12] = 1; } while (0)
"""


ALU = {14: "{L} | {R}", 15: "{L} ^ {R}", 16: "{L} & {R}",
       17: "(uint32_t)({L} == {R})", 18: "(uint32_t)({L} != {R})",
       19: "(uint32_t)((int32_t){L} < (int32_t){R})", 20: "(uint32_t)((int32_t){L} > (int32_t){R})",
       21: "(uint32_t)((int32_t){L} <= (int32_t){R})", 22: "(uint32_t)((int32_t){L} >= (int32_t){R})",
       23: "({R} >= 32 ? 0u : {L} << {R})",
       24: "(uint32_t)({R} >= 32 ? ((int32_t){L} >> 31) : ((int32_t){L} >> {R}))",
       25: "{L} + {R}", 26: "{L} - {R}", 27: "{L} * {R}",
       28: "({R} == 0 ? 0u : {L} / {R})", 29: "({R} == 0 ? 0u : {L} % {R})"}


def alu(op, L, R):
    return "(" + ALU[op].format(L=L, R=R) + ")"


def mx_code(i, op, imm, back):
    """mx semantics (draft.rs / gen_aot.py --mx); None = not mx-specific"""
    nxt = i + 1
    ex = f"{{ s->pc = {i}; bud += {back}; goto slow; }}"
    x4 = f"((uint32_t){imm}u << 2)"
    if op == 8:
        return (f"{{ if (!OK4(bp) || !OK4(bp + 4)) {ex} uint32_t nb = RD(m, bp), np = RD(m, bp + 4); "
                f"sp = bp + 8 + {x4}; bp = nb; JUMP(np); }}")
    if op in (11, 12):
        chk = "OK4(d)" if op == 11 else "OK1(d)"
        st = "WW(s, m, d, ax)" if op == 11 else "WB(s, m, d, (uint8_t)ax)"
        return f"{{ if (!OK4(sp)) {ex} uint32_t d = RD(m, sp); if (!{chk}) {ex} sp += 4 + {x4}; {st}; }}"
    if op == 13:
        return f"{{ uint32_t a = sp - 4 - {x4}; if (!OK4(a)) {ex} sp = a; WW(s, m, a, ax); }}"
    if 14 <= op <= 29:
        return f"{{ if (!OK4(sp)) {ex} uint32_t v = RD(m, sp); ax = {alu(op, 'v', 'ax')}; sp += 4 + {x4}; }}"
    if op == 42:
        return f"{{ uint32_t a = sp - 12; if (!OK4(a)) {ex} sp = a; WW(s, m, a, {nxt}u); }} JUMP({imm}u);"
    if op == 43:
        return f"{{ uint32_t a = bp + {x4}; if (!OK4(a)) {ex} ax = RD(m, a); }}"
    if op == 45:
        return f"{{ uint32_t a = bp + {x4}, b = sp - 8; if (!OK4(a) || !OK4(b)) {ex} ax = RD(m, a); sp = b; WW(s, m, b, ax); }}"
    if op == 62:
        return f"{{ uint32_t b = sp - 8; if (!OK4(b)) {ex} ax = bp + {x4}; sp = b; WW(s, m, b, ax); }}"
    if 46 <= op <= 61:
        return f"{{ uint32_t b = sp - 8, k = {imm}u; if (!OK4(b)) {ex} WW(s, m, b, ax); ax = {alu(op - 32, 'ax', 'k')}; }}"
    if 66 <= op <= 81:
        return (f"{{ uint32_t a = bp + {x4}, b = sp - 8; if (!OK4(a) || !OK4(b)) {ex} uint32_t x = RD(m, a); "
                f"WW(s, m, b, ax); ax = {alu(op - 52, 'ax', 'x')}; }}")
    return None


def step_code(i, op, imm, back):
    """C for one instruction at pc i inside a block; `back` = steps of the block not yet
    executed when this instruction starts (refunded to the budget on a mid-block exit)."""
    nxt = i + 1
    if MX:
        c = mx_code(i, op, imm, back)
        if c is not None:
            return c
    ex = f"{{ s->pc = {i}; bud += {back}; goto slow; }}"
    shl2 = f"((uint32_t){imm}u << 2)"
    if op == 0:
        return f"ax = bp + {shl2};"
    if op == 1:
        return f"ax = {imm}u;"
    if op == 2:
        return f"JUMP({imm}u);"
    if op == 3:
        return (f"{{ uint32_t a = sp - 4; if (!OK4(a)) {ex} sp = a; WW(s, m, a, {nxt}u); }} JUMP({imm}u);")
    if op in (4, 5):
        cond = "ax == 0" if op == 4 else "ax != 0"
        return f"if ({cond}) JUMP({imm}u);"
    if op == 6:
        return (f"{{ uint32_t a = sp - 4; if (!OK4(a)) {ex} WW(s, m, a, bp); bp = a; sp = bp - {shl2}; }}")
    if op == 7:
        return f"sp = sp + {shl2};"
    if op == 8:
        return (f"{{ if (!OK4(bp) || !OK4(bp + 4)) {ex} uint32_t nb = RD(m, bp), np = RD(m, bp + 4); "
                f"sp = bp + 8; bp = nb; JUMP(np); }}")
    if op == 9:
        return f"if (!OK4(ax)) {ex} ax = RD(m, ax);"
    if op == 10:
        return f"{{ if (!OK4(ax)) {ex} int32_t b = (int32_t)(RD(m, ax) & 0xff); ax = (uint32_t)(b >= 128 ? b - 256 : b); }}"
    if op in (11, 12):
        chk = "OK4(d)" if op == 11 else "OK1(d)"
        st = "WW(s, m, d, ax)" if op == 11 else "WB(s, m, d, (uint8_t)ax)"
        return (f"{{ if (!OK4(sp)) {ex} uint32_t d = RD(m, sp); if (!{chk}) {ex} sp += 4; {st}; }}")
    if op == 13:
        return f"{{ uint32_t a = sp - 4; if (!OK4(a)) {ex} sp = a; WW(s, m, a, ax); }}"
    if 14 <= op <= 29:
        e = {14: "v | ax", 15: "v ^ ax", 16: "v & ax",
             17: "(uint32_t)(v == ax)", 18: "(uint32_t)(v != ax)",
             19: "(uint32_t)((int32_t)v < (int32_t)ax)", 20: "(uint32_t)((int32_t)v > (int32_t)ax)",
             21: "(uint32_t)((int32_t)v <= (int32_t)ax)", 22: "(uint32_t)((int32_t)v >= (int32_t)ax)",
             23: "(ax >= 32 ? 0u : v << ax)",
             24: "(uint32_t)(ax >= 32 ? ((int32_t)v >> 31) : ((int32_t)v >> ax))",
             25: "v + ax", 26: "v - ax", 27: "v * ax",
             28: "(ax == 0 ? 0u : v / ax)", 29: "(ax == 0 ? 0u : v % ax)"}[op]
        return f"{{ if (!OK4(sp)) {ex} uint32_t v = RD(m, sp); ax = {e}; sp += 4; }}"
    if op == PUTCHAR:
        # DoomIO PUTCHAR: a0 = word at sp + 8 (argc - 1); stdout <- a0 & 0xff; AX <- a0
        return (f"{{ uint32_t a = sp + {SLOT}u * ({imm}u - 1u); if (!OK4(a)) {ex} "
                f"if (s->nout >= s->out_cap) {{ s->pc = {i}; bud += {back}; s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; return MIR_OUTFULL; }} "
                f"ax = RD(m, a); s->out[s->nout++] = (uint8_t)ax; }}")
    if op in (34, 35, 36, 37, 39):
        return ";"
    raise AssertionError((i, op))


ALU_E = {14: "v | ax", 15: "v ^ ax", 16: "v & ax",
         17: "(uint32_t)(v == ax)", 18: "(uint32_t)(v != ax)",
         19: "(uint32_t)((int32_t)v < (int32_t)ax)", 20: "(uint32_t)((int32_t)v > (int32_t)ax)",
         21: "(uint32_t)((int32_t)v <= (int32_t)ax)", 22: "(uint32_t)((int32_t)v >= (int32_t)ax)",
         23: "(ax >= 32 ? 0u : v << ax)",
         24: "(uint32_t)(ax >= 32 ? ((int32_t)v >> 31) : ((int32_t)v >> ax))",
         25: "v + ax", 26: "v - ax", 27: "v * ax",
         28: "(ax == 0 ? 0u : v / ax)", 29: "(ax == 0 ? 0u : v % ax)"}


def opt_block(i, j):
    """--opt code for block [i, j) or None (then the per-instruction code is used): the
    stack offsets (relative to SP at block entry) of every stack access are known statically
    unless an ADJ/ENT immediate is huge; returns (entry check, body lines)."""
    off, lo, hi = 0, 0, 0          # current SP offset; accessed byte range [lo, hi)
    fwd = {}                       # offset -> C variable holding the word stored there
    body = []
    acc = False

    def touch(o):
        nonlocal lo, hi, acc
        acc = True
        lo, hi = min(lo, o), max(hi, o + 4)

    for p in range(i, j):
        op, imm = prog[p]
        back = j - p
        ex = f"{{ s->pc = {p}; bud += {back}; goto slow; }}"
        nxt = p + 1
        if op == 13:                                   # PSH
            touch(off - 4)
            body.append(f"uint32_t t{p} = ax; {{ uint32_t a = sp - 4; sp = a; WW(s, m, a, t{p}); }}")
            off -= 4
            fwd[off] = f"t{p}"
        elif op == 3:                                  # JSR (ends the block)
            touch(off - 4)
            body.append(f"{{ uint32_t a = sp - 4; sp = a; WW(s, m, a, {nxt}u); }} JUMP({imm}u);")
            off -= 4
        elif op == 6:                                  # ENT
            if imm >= (1 << 20):
                return None
            touch(off - 4)
            body.append(f"uint32_t t{p} = bp; {{ uint32_t a = sp - 4; WW(s, m, a, t{p}); bp = a; sp = bp - ((uint32_t){imm}u << 2); }}")
            fwd[off - 4] = f"t{p}"
            off = off - 4 - 4 * imm
        elif op == 7:                                  # ADJ
            if imm >= (1 << 20):
                return None
            body.append(f"sp = sp + ((uint32_t){imm}u << 2);")
            off += 4 * imm
        elif op in (11, 12):                           # SI / SC: target is not a stack offset
            touch(off)
            src = fwd.get(off, "RD(m, sp)")
            chk = "OK4(d)" if op == 11 else "OK1(d)"
            st = "WW(s, m, d, ax)" if op == 11 else "WB(s, m, d, (uint8_t)ax)"
            body.append(f"{{ uint32_t d = {src}; if (!{chk}) {ex} sp += 4; {st}; }}")
            off += 4
            fwd.clear()
        elif 14 <= op <= 29:
            touch(off)
            src = fwd.get(off, "RD(m, sp)")
            body.append(f"{{ uint32_t v = {src}; ax = {ALU_E[op]}; sp += 4; }}")
            off += 4
        else:
            # no stack access by offset (LEA, IMM, JMP, BZ/BNZ, LEV, LI/LC, PUTCHAR, 34-39)
            body.append(step_code(p, op, imm, back))
    chk = None
    if acc:
        conds = []
        if lo < 0:
            conds.append(f"sp < {-lo}u")
        conds.append(f"(uint64_t)sp + {hi} > ML" if hi >= 0 else f"(uint64_t)sp > ML + {-hi}")
        chk = f"if (__builtin_expect({' || '.join(conds)}, 0)) {{ s->pc = {i}; bud += {j - i}; goto slow; }}"
    return chk, body


# blocks
starts = [i for i in range(n) if lead[i]]
nch = (n + CH - 1) // CH
for c in range(nch):
    lo, hi = c * CH, min(n, (c + 1) * CH)
    L = [HDR]
    L.append(f"uint32_t mir_c{c}(MS *s) {{")
    L.append("  uint8_t *m = s->mem; const uint64_t ML = s->mem_len;")
    L.append("  uint32_t ax = s->ax, sp = s->sp, bp = s->bp; int64_t bud = s->bud;")
    if DIRTY:
        L.append("  uint8_t *const dm = (uint8_t *)s->stamp;")
    if WASM:
        cases = []
        for i in range(lo, hi):
            if is_slow(prog[i][0]):
                cases.append(f"case {i - lo}u: goto S{i};")
            elif lead[i]:
                cases.append(f"case {i - lo}u: goto B{i};")
        L.append("  uint32_t dq = s->pc - %du;" % lo)
        L.append(f"#define JUMP(P) do {{ uint32_t _q = (P); if (_q >= {lo}u && _q < {hi}u) {{ dq = _q - {lo}u; goto dispatch; }} s->pc = _q; goto jump; }} while (0)")
        # entry and every in-chunk jump: one switch; a non-leader target stores the (unchanged
        # at entry) registers back and returns MIR_NOENTRY, as the computed-goto version does
        L.append("dispatch: switch (dq) { " + " ".join(cases) + " default: goto noentry_q; }")
    else:
        tab = []
        for i in range(lo, hi):
            tab.append(f"&&B{i}" if lead[i] and not is_slow(prog[i][0]) else ("&&S" + str(i) if is_slow(prog[i][0]) else "0"))
        L.append(f"  static void *const T[{hi - lo}] = {{" + ",".join(tab) + "};")
        L.append(f"#define JUMP(P) do {{ uint32_t _q = (P); if (_q >= {lo}u && _q < {hi}u) goto *(T[_q - {lo}u] ? T[_q - {lo}u] : &&noentry_q); s->pc = _q; goto jump; }} while (0)")
        L.append(f"  {{ void *e = T[s->pc - {lo}u]; if (!e) return MIR_NOENTRY; goto *e; }}")
    L.append("noentry_q: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; return MIR_NOENTRY;")
    i = lo
    while i < hi:
        assert lead[i]
        j = i + 1
        while j < hi and not lead[j]:
            j += 1
        op = prog[i][0]
        if is_slow(op):
            L.append(f"S{i}: s->pc = {i}; goto slow;")
            i = j
            continue
        blen = j - i
        L.append(f"B{i}: if (bud < {blen}) {{ s->pc = {i}; goto near; }} bud -= {blen};")
        if not DIRTY:
            L.append(f"  if (__builtin_expect(s->naddrs > s->addr_cap, 0)) {{ bud += {blen}; s->pc = {i}; goto addrfull; }}")
        ob = opt_block(i, j) if (OPT and not MX) else None
        if ob is not None:
            chk, body = ob
            if chk:
                L.append(f"  {chk}")
            for ln in body:
                L.append(f"  {ln}")
        else:
            for p in range(i, j):
                o, imm = prog[p]
                L.append(f"  {step_code(p, o, imm, j - p)}")
        # falls through to the next block (or the next chunk)
        i = j
    L.append(f"  s->pc = {hi}; goto jump;")
    L.append("near: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; return MIR_NEAR;")
    L.append("addrfull: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; return MIR_ADDRFULL;")
    L.append("jump: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; return MIR_JUMP;")
    L.append("slow: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; return MIR_SLOW;")
    L.append("#undef JUMP\n}")
    open(os.path.join(outdir, f"mir_{c}.c"), "w").write("\n".join(L) + "\n")

M = [HDR]
for c in range(nch):
    M.append(f"uint32_t mir_c{c}(MS *s);")
M.append(f"static uint32_t (*const CH_FN[{nch}])(MS *) = {{" + ",".join(f"mir_c{c}" for c in range(nch)) + "};")
M.append(f"""
/* run until a block does not fit in the budget, or a step the C code does not execute */
uint32_t mir_run(MS *s) {{
  for (;;) {{
    if (s->pc >= {n}u) return MIR_SLOW;
    uint32_t r = CH_FN[s->pc / {CH}u](s);
    if (r != MIR_JUMP) return r;
  }}
}}
uint32_t mir_n(void) {{ return {n}u; }}
uint32_t mir_abi(void) {{ return {3 if DIRTY else 2}u; }}
uint32_t mir_mx(void) {{ return {1 if MX else 0}u; }}
""")
open(os.path.join(outdir, "mir_main.c"), "w").write("\n".join(M) + "\n")
print(f"{n} instructions, {len(starts)} leaders, {nch} chunks -> {outdir}")
