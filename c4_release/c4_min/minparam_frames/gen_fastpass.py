"""The fast pass's mirror (round 8, opt-in): the frame program compiled to C, block by block, with frref.c's semantics
and NO per-step output -- only the store log the expanders need (fastdraft.c).  *[draft -- AI-written, pending
review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.21

Like analysis/doom_realtime/aot/gen_mirror.py (labels only at basic-block leaders, the step budget charged once per
block, a block that does not fit exits before its first step), but for the FRAME program and frref.c's machine:
  * flat 2^32-byte memory (no bounds), the 64 KiB dirty-page map, the frame protocol's guard (LI/LC/SI/SC below the
    stubs may not touch [guard_lo, 0xE00000)), signed DIV/MOD (frref.c), SHL/SHR by >= 32 is an error;
  * every memory write appends one store-log entry (fastdraft.c's rules);
  * requests, EXIT, PUTCHAR, ops it does not know, an error, a word access at an address > 0xFFFFFFFC: the block
    exits BEFORE that step (MIR_SLOW, nothing of the step done) and fastdraft.c's stepper (frref.c's switch) takes it.
The mirror is untrusted draft code: whatever it computes, every token is checked against the network.

    lib = build(prog)            # cached by (program, generator) sha256 under FRREF_CACHE; gcc -O2, <= 4 jobs
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CH = 4000
OPT = os.environ.get("NS_FD_MIRROR_OPT", "1") == "1"
SLOWOPS = {30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 64, 65}   # requests, MALC.., EXIT, LSEEK, FSTAT, GETCHAR, PUTCHAR
KNOWN = set(range(0, 30)) | {39}

HDR = r"""#include <stdint.h>
#include <string.h>
typedef struct {
  uint32_t pc, ax, sp, bp;
  uint8_t *mem; uint8_t *dirty;
  uint64_t *log; uint64_t nlog, mask, lim;
  int64_t bud;
  int32_t guard; uint32_t guard_lo;
} MS;
#define MIR_NEAR 0
#define MIR_SLOW 1
#define MIR_JUMP 2
#define MIR_NOENTRY 3
static inline uint32_t RD(const uint8_t *m, uint32_t a) { uint32_t v; memcpy(&v, m + a, 4); return v; }
#define LOGW(a_, v_) (L[(n++) & K] = (uint64_t)(a_) | ((uint64_t)(v_) << 32))
#define WW(a_, v_) do { uint32_t _a = (a_), _v = (v_); memcpy(m + _a, &_v, 4); LOGW(_a, _v); } while (0)
#define WB(a_, v_) do { uint32_t _a = (a_); m[_a] = (uint8_t)(v_); uint32_t _w = _a & ~3u; LOGW(_w, RD(m, _w)); } while (0)
#define GH(a_) (G && GL <= (a_) && (a_) < 0x00E00000u)
static inline uint32_t SDIV(uint32_t v, uint32_t x, int mod) {
  if (x == 0) return 0;
  int64_t a = (int32_t)v, b = (int32_t)x;
  int64_t q = (a < 0 ? -a : a) / (b < 0 ? -b : b);
  if ((a < 0) != (b < 0)) q = -q;
  return (uint32_t)(mod ? a - q * b : q);
}
"""

ALU = {14: "v | ax", 15: "v ^ ax", 16: "v & ax", 17: "(uint32_t)(v == ax)", 18: "(uint32_t)(v != ax)",
       19: "(uint32_t)((int32_t)v < (int32_t)ax)", 20: "(uint32_t)((int32_t)v > (int32_t)ax)",
       21: "(uint32_t)((int32_t)v <= (int32_t)ax)", 22: "(uint32_t)((int32_t)v >= (int32_t)ax)",
       23: "v << ax", 24: "(uint32_t)((int32_t)v >> ax)", 25: "v + ax", 26: "v - ax", 27: "v * ax",
       28: "SDIV(v, ax, 0)", 29: "SDIV(v, ax, 1)"}


def gen(ops, imms, stub_start, outdir):
    n = len(ops)
    slow = [(o in SLOWOPS) or (o not in KNOWN) for o in ops]
    lead = bytearray(n + 1)
    lead[0] = 1
    for i, (o, imm) in enumerate(zip(ops, imms)):
        if o in (2, 3, 4, 5) and 0 <= imm < n:
            lead[imm] = 1
        if o in (2, 3, 4, 5, 8) or slow[i]:
            lead[i + 1] = 1
        if slow[i]:
            lead[i] = 1
    for c in range(0, n, CH):
        lead[c] = 1
    lead[n] = 1

    def step(i, back):
        o, imm = ops[i], imms[i]
        ex = f"{{ s->pc = {i}u; bud += {back}; goto slow; }}"
        g = i < stub_start
        u4 = (4 * imm) & 0xFFFFFFFF
        if o == 0:
            return f"ax = bp + {u4}u;"
        if o == 1:
            return f"ax = {imm & 0xFFFFFFFF}u;"
        if o == 2:
            return f"JUMP({imm & 0xFFFFFFFF}u);"
        if o == 3:
            return f"{{ uint32_t a = sp - 4u; if (a > 0xFFFFFFFCu) {ex} sp = a; WW(a, {i + 1}u); }} JUMP({imm & 0xFFFFFFFF}u);"
        if o in (4, 5):
            return f"if ({'ax == 0' if o == 4 else 'ax != 0'}) JUMP({imm & 0xFFFFFFFF}u);"
        if o == 6:
            return (f"{{ uint32_t a = sp - 4u; if (a > 0xFFFFFFFCu) {ex} WW(a, bp); bp = a; sp = a - {u4}u; }}")
        if o == 7:
            return f"sp = sp + {u4}u;"
        if o == 8:
            return (f"{{ uint32_t b = bp; if (b > 0xFFFFFFF8u) {ex} uint32_t nb = RD(m, b), np = RD(m, b + 4u); "
                    f"sp = b + 8u; bp = nb; JUMP(np); }}")
        if o == 9:
            gc = f"if (GH(ax)) {ex} " if g else ""
            return f"{{ {gc}if (ax > 0xFFFFFFFCu) {ex} ax = RD(m, ax); }}"
        if o == 10:
            gc = f"if (GH(ax)) {ex} " if g else ""
            return f"{{ {gc}ax = (uint32_t)(int32_t)(int8_t)m[ax]; }}"
        if o in (11, 12):
            gc = f"if (GH(d)) {ex} " if g else ""
            if o == 11:
                return f"{{ if (sp > 0xFFFFFFFCu) {ex} uint32_t d = RD(m, sp); {gc}if (d > 0xFFFFFFFCu) {ex} sp += 4u; WW(d, ax); }}"
            return f"{{ if (sp > 0xFFFFFFFCu) {ex} uint32_t d = RD(m, sp); {gc}sp += 4u; WB(d, ax); }}"
        if o == 13:
            return f"{{ uint32_t a = sp - 4u; if (a > 0xFFFFFFFCu) {ex} sp = a; WW(a, ax); }}"
        if 14 <= o <= 29:
            sh = f"if (ax >= 32u) {ex} " if o in (23, 24) else ""
            return f"{{ if (sp > 0xFFFFFFFCu) {ex} {sh}uint32_t v = RD(m, sp); ax = {ALU[o]}; sp += 4u; }}"
        if o == 39:
            return ";"
        raise AssertionError((i, o))

    def opt_block(i, j):
        """the block's steps with stack-top forwarding: a pop (ALU operand, SI/SC address) of a stack slot this block
        pushed (PSH / ENT, at a known offset from the block's entry SP; offsets are taken mod 2^32 as the address
        arithmetic is) takes the pushed word from a C variable instead of re-reading memory.  The store itself still
        happens and is logged.  Any SI / SC (a store through an address that may alias a slot) drops every forwarded
        word.  Loads (LI / LC) do not store.  Everything else is step(): identical code."""
        off, fwd, out = 0, {}, []
        M = 1 << 32
        for p in range(i, j):
            o, imm = ops[p], imms[p]
            back = j - p
            ex = f"{{ s->pc = {p}u; bud += {back}; goto slow; }}"
            g = p < stub_start
            if o == 13:
                out.append(f"uint32_t t{p} = ax; {{ uint32_t a = sp - 4u; if (a > 0xFFFFFFFCu) {ex} sp = a; WW(a, t{p}); }}")
                off = (off - 4) % M
                fwd[off] = f"t{p}"
            elif o == 6:
                u4 = (4 * imm) & 0xFFFFFFFF
                out.append(f"uint32_t t{p} = bp; {{ uint32_t a = sp - 4u; if (a > 0xFFFFFFFCu) {ex} WW(a, t{p}); bp = a; sp = a - {u4}u; }}")
                fwd[(off - 4) % M] = f"t{p}"
                off = (off - 4 - 4 * imm) % M
            elif o == 7:
                out.append(step(p, back))
                off = (off + 4 * imm) % M
            elif 14 <= o <= 29 and off in fwd:
                sh = f"if (ax >= 32u) {ex} " if o in (23, 24) else ""
                out.append(f"{{ {sh}uint32_t v = {fwd[off]}; ax = {ALU[o]}; sp += 4u; }}")
                off = (off + 4) % M
            elif 14 <= o <= 29:
                out.append(step(p, back))
                off = (off + 4) % M
            elif o in (11, 12):
                if off in fwd:
                    gc = f"if (GH(d)) {ex} " if g else ""
                    if o == 11:
                        out.append(f"{{ uint32_t d = {fwd[off]}; {gc}if (d > 0xFFFFFFFCu) {ex} sp += 4u; WW(d, ax); }}")
                    else:
                        out.append(f"{{ uint32_t d = {fwd[off]}; {gc}sp += 4u; WB(d, ax); }}")
                else:
                    out.append(step(p, back))
                off = (off + 4) % M
                fwd.clear()
            else:
                out.append(step(p, back))            # (LEA IMM LI LC NOP; JMP JSR BZ BNZ LEV end the block)
        return out

    files = []
    nch = (n + CH - 1) // CH
    for c in range(nch):
        lo, hi = c * CH, min(n, (c + 1) * CH)
        L = [HDR, f"uint32_t mir_c{c}(MS *s) {{",
             "  uint8_t *m = s->mem; uint64_t *L = s->log; const uint64_t K = s->mask;",
             "  uint64_t n = s->nlog; const int32_t G = s->guard; const uint32_t GL = s->guard_lo;",
             "  uint32_t ax = s->ax, sp = s->sp, bp = s->bp; int64_t bud = s->bud;"]
        tab = []
        for i in range(lo, hi):
            tab.append(f"&&S{i}" if slow[i] else (f"&&B{i}" if lead[i] else "0"))
        L.append(f"  static void *const T[{hi - lo}] = {{" + ",".join(tab) + "};")
        L.append(f"#define JUMP(P) do {{ uint32_t _q = (P); if (_q >= {lo}u && _q < {hi}u) {{ if (!T[_q - {lo}u]) {{ s->pc = _q; goto noentry_q; }} goto *T[_q - {lo}u]; }} s->pc = _q; goto jump; }} while (0)")
        L.append(f"  {{ void *e = T[s->pc - {lo}u]; if (!e) return MIR_NOENTRY; goto *e; }}")
        L.append("noentry_q: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; s->nlog = n; return MIR_NOENTRY;")
        i = lo
        while i < hi:
            j = i + 1
            while j < hi and not lead[j]:
                j += 1
            if slow[i]:
                L.append(f"S{i}: s->pc = {i}u; goto slow;")
                i = j
                continue
            blen = j - i
            L.append(f"B{i}: if (bud < {blen}) {{ s->pc = {i}u; goto near; }} bud -= {blen};")
            if OPT:
                L.extend("  " + x for x in opt_block(i, j))
            else:
                for p in range(i, j):
                    L.append("  " + step(p, j - p))
            i = j
        L.append(f"  s->pc = {hi}u; goto jump;")
        for lab, code in (("near", "MIR_NEAR"), ("jump", "MIR_JUMP"), ("slow", "MIR_SLOW")):
            L.append(f"{lab}: s->ax = ax; s->sp = sp; s->bp = bp; s->bud = bud; s->nlog = n; return {code};")
        L.append("#undef JUMP\n}")
        f = Path(outdir) / f"fp_{c}.c"
        f.write_text("\n".join(L) + "\n")
        files.append(f)
    M = [HDR] + [f"uint32_t mir_c{c}(MS *s);" for c in range(nch)]
    M.append(f"static uint32_t (*const CH_FN[{nch}])(MS *) = {{" + ",".join(f"mir_c{c}" for c in range(nch)) + "};")
    M.append(f"""
uint32_t fd_mir_run(MS *s) {{
  for (;;) {{
    if (s->pc >= {n}u) return MIR_SLOW;
    uint32_t r = CH_FN[s->pc / {CH}u](s);
    if (r != MIR_JUMP) return r;
  }}
}}
uint32_t fd_mir_n(void) {{ return {n}u; }}
""")
    f = Path(outdir) / "fp_main.c"
    f.write_text("\n".join(M) + "\n")
    files.append(f)
    return files, sum(lead[:n]), nch


def build(prog, log=None, jobs=4):
    """the mirror library for this frame program (path); cached"""
    code = prog["code"]
    ops = [int(i.op) for i in code]
    imms = [int(i.imm) for i in code]
    stub = int(min(prog["stubs"].values()))
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(repr((ops, imms, stub, OPT)).encode())
    tag = h.hexdigest()[:16]
    d = Path(os.environ.get("FRREF_CACHE", Path.home() / ".cache" / "c4_frref"))
    d.mkdir(parents=True, exist_ok=True)
    so = d / f"fastpass_{tag}.so"
    if so.exists():
        return str(so)
    import tempfile
    import time
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=os.environ.get("FD_BUILD_TMP", "/dev/shm")) as td:
        files, nlead, nch = gen(ops, imms, stub, td)
        objs = [str(f.with_suffix(".o")) for f in files]
        def cc(fo):
            subprocess.check_call(["gcc", "-O2", "-fPIC", "-fno-strict-aliasing", "-c", "-o", fo[1], str(fo[0])])
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(cc, zip(files, objs)))
        tmp = so.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.check_call(["gcc", "-shared", "-static-libgcc", "-o", str(tmp)] + objs)
        os.replace(tmp, so)
    if log:
        log(dict(event="fastpass_built", so=str(so), instructions=len(ops), leaders=nlead, chunks=nch,
                 build_s=round(time.time() - t0, 1)))
    return str(so)
