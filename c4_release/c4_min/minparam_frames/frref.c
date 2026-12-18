/* Native frame-protocol reference VM for the Doom frame programs (doom_frames.Ref, in C).
 * *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md
 *
 * Same ISA, same frame tokens (doom_frames.frame_local) and same guards as doom_frames.Ref.
 * Requests (OPEN READ CLOS PRTF LSEEK FSTAT GETCHAR) are NOT executed here: run() stops before
 * the request instruction and returns ST_REQ; the Python side runs the tool (doom_frames.DoomTool
 * or doom_e1m1.E1M1Tool) on this memory, writes the delivered bytes, and calls finish_req().
 * PUTCHAR bytes go to an output buffer the Python side drains (before every request and after
 * every run() call), so stdout order is the reference's.
 * Memory: a 2^32-byte MAP_NORESERVE mapping (untouched pages read 0, like Mem's absent pages); a
 * bitmap of 64 KiB pages written so far reproduces Mem.pages exactly.
 */
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

enum { LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH,
       OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD,
       OPEN, READ, CLOS, PRTF, MALC, EXIT_ = 38, NOP = 39,
       LSEEK = 40, FSTAT = 41, GETCHAR = 64, PUTCHAR = 65 };

enum { ST_FULL = 0, ST_REQ = 1, ST_HALT = 2, ST_ERR = 3 };

typedef struct {
    uint32_t pc, ax, sp, bp;
    int64_t steps;
    int64_t n_input;
    int32_t halted, guard;
    uint32_t guard_lo, cur_addr;
    int64_t stub_start;
    uint8_t *mem;               /* 2^32 + 8 bytes */
    uint8_t *dirty;             /* 65536 page flags */
    const int32_t *op;
    const int64_t *imm;
    int64_t n_code;
    uint8_t *outb;              /* PUTCHAR bytes */
    int64_t outb_n, outb_cap;
    int32_t err, err_pc;        /* err: 1 guard, 2 shift count, 3 pc out of code, 4 bad op, 5 putchar buffer */
    /* token ids */
    int32_t L_REG[5], L_MST, L_MNP, L_END, L_THEND, L_THSTART, L_TOOL, L_HALT;
} St;

void *frref_map(void) {
    void *p = mmap(0, (1ULL << 32) + 4096, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? 0 : p;
}

void frref_unmap(void *p) { munmap(p, (1ULL << 32) + 4096); }

/* zero the whole mapping cheaply (drop the pages) */
void frref_clear(void *p) { madvise(p, (1ULL << 32) + 4096, MADV_DONTNEED); }

static inline uint32_t rb(St *s, uint32_t a) { return s->mem[a]; }
static inline uint32_t rw(St *s, uint32_t a) {
    if (a <= 0xFFFFFFFCu) { uint32_t v; memcpy(&v, s->mem + a, 4); return v; }
    return rb(s, a) | (rb(s, a + 1) << 8) | (rb(s, a + 2) << 16) | ((uint32_t)rb(s, a + 3) << 24);
}
static inline void wb(St *s, uint32_t a, uint32_t b) { s->mem[a] = (uint8_t)b; s->dirty[a >> 16] = 1; }
static inline void ww(St *s, uint32_t a, uint32_t v) {
    if ((a & 0xFFFF) <= 65532) { memcpy(s->mem + a, &v, 4); s->dirty[a >> 16] = 1; return; }
    for (int j = 0; j < 4; j++) wb(s, a + j, v >> (8 * j));
}

static inline int32_t sx(uint32_t v) { return (int32_t)v; }

static inline int guard_hit(St *s, int64_t i, uint32_t a) {
    return s->guard && i < s->stub_start && s->guard_lo <= a && a < 0x00E00000u;
}

static inline uint16_t *put_word(uint16_t *o, int32_t tag, uint32_t v) {
    o[0] = tag; o[1] = v & 255; o[2] = (v >> 8) & 255; o[3] = (v >> 16) & 255; o[4] = v >> 24;
    return o + 5;
}

/* frame_local(st, ev): kind 0 none, 1 out(byte), 2 req */
static void frame(St *s, uint16_t *o, int has_m, uint32_t ma, uint32_t mv, int kind, uint32_t byte) {
    uint16_t *f = o;
    o = put_word(o, s->L_REG[0], s->pc);
    o = put_word(o, s->L_REG[1], s->ax);
    o = put_word(o, s->L_REG[2], s->sp);
    o = put_word(o, s->L_REG[3], s->bp);
    o = put_word(o, s->L_REG[4], rw(s, s->sp));
    if (!has_m) {
        o[0] = s->L_MNP;
        for (int j = 1; j < 9; j++) o[j] = 0;
        o[9] = s->L_END;
    } else {
        o[0] = s->L_MST;
        o[1] = ma & 255; o[2] = (ma >> 8) & 255; o[3] = (ma >> 16) & 255; o[4] = ma >> 24;
        o[5] = mv & 255; o[6] = (mv >> 8) & 255; o[7] = (mv >> 16) & 255; o[8] = mv >> 24;
        o[9] = s->L_END;
    }
    if (kind == 1) { f[25] = s->L_THEND; f[26] = byte & 255; f[27] = s->L_THSTART; }
    else if (kind == 2) f[34] = s->L_TOOL;
}

static inline int is_req(int op) {
    return op == OPEN || op == READ || op == CLOS || op == PRTF || op == LSEEK || op == FSTAT || op == GETCHAR;
}

/* run up to max_frames steps; tokens to out (35 per step, plus L_HALT after the EXIT frame).
 * *n_tok = tokens written.  Returns ST_FULL (max_frames done), ST_REQ (stopped BEFORE a request
 * instruction at s->pc), ST_HALT, ST_ERR. */
int frref_run(St *s, uint16_t *out, int64_t max_frames, int64_t *n_tok) {
    int64_t k = 0;
    uint16_t *o = out;
    int st = ST_FULL;
    while (k < max_frames) {
        if (s->halted) { st = ST_HALT; break; }
        int64_t i = s->pc;
        if (i < 0 || i >= s->n_code) { s->err = 3; s->err_pc = (int32_t)i; st = ST_ERR; break; }
        int op = s->op[i];
        int64_t imm = s->imm[i];
        if (is_req(op)) { st = ST_REQ; break; }
        uint32_t pc = (uint32_t)(i + 1), ax = s->ax, sp = s->sp, bp = s->bp;
        int has_m = 0, kind = 0; uint32_t ma = 0, mv = 0, byte = 0;
        switch (op) {
        case IMM: ax = (uint32_t)imm; break;
        case LEA: ax = (uint32_t)((int64_t)bp + 4 * imm); break;
        case PSH: sp -= 4; ww(s, sp, ax); has_m = 1; ma = sp; mv = ax; break;
        case LI: if (guard_hit(s, i, ax)) { s->err = 1; s->err_pc = (int32_t)i; return ST_ERR; }
                 ax = rw(s, ax); break;
        case LC: { if (guard_hit(s, i, ax)) { s->err = 1; s->err_pc = (int32_t)i; return ST_ERR; }
                   uint32_t b = rb(s, ax); ax = (uint32_t)(int32_t)(int8_t)b; break; }
        case SI: case SC: {
            uint32_t addr = rw(s, sp); sp += 4;
            if (guard_hit(s, i, addr)) { s->err = 1; s->err_pc = (int32_t)i; return ST_ERR; }
            if (op == SI) { ww(s, addr, ax); mv = ax; } else { wb(s, addr, ax); mv = ax & 255; }
            has_m = 1; ma = addr; break; }
        case JMP: pc = (uint32_t)imm; break;
        case BZ: if (ax == 0) pc = (uint32_t)imm; break;
        case BNZ: if (ax != 0) pc = (uint32_t)imm; break;
        case JSR: sp -= 4; ww(s, sp, (uint32_t)(i + 1)); has_m = 1; ma = sp; mv = (uint32_t)(i + 1);
                  pc = (uint32_t)imm; break;
        case ENT: sp -= 4; ww(s, sp, bp); has_m = 1; ma = sp; mv = bp; bp = sp;
                  sp = (uint32_t)((int64_t)sp - 4 * imm); break;
        case ADJ: sp = (uint32_t)((int64_t)sp + 4 * imm); break;
        case LEV: sp = bp; bp = rw(s, sp); pc = rw(s, sp + 4); sp += 8; break;
        case NOP: break;
        case EXIT_: s->halted = 1; break;
        case PUTCHAR:
            ax = rw(s, sp);
            if (s->outb_n >= s->outb_cap) { s->err = 5; s->err_pc = (int32_t)i; return ST_ERR; }
            s->outb[s->outb_n++] = ax & 255; kind = 1; byte = ax & 255; break;
        default:
            if (op >= OR && op <= MOD) {
                uint32_t v = rw(s, sp); sp += 4;
                switch (op) {
                case ADD: ax = v + ax; break;
                case SUB: ax = v - ax; break;
                case MUL: ax = v * ax; break;
                case DIV: case MOD:
                    if (ax == 0) ax = 0;
                    else {
                        int64_t a = sx(v), b = sx(ax);
                        int64_t q = (a < 0 ? -a : a) / (b < 0 ? -b : b);
                        if ((a < 0) != (b < 0)) q = -q;
                        ax = (uint32_t)(op == DIV ? q : a - q * b);
                    }
                    break;
                case SHL: if (ax >= 32) { s->err = 2; s->err_pc = (int32_t)i; return ST_ERR; }
                          ax = v << ax; break;
                case SHR: if (ax >= 32) { s->err = 2; s->err_pc = (int32_t)i; return ST_ERR; }
                          ax = (uint32_t)(sx(v) >> ax); break;
                case OR: ax = v | ax; break;
                case XOR: ax = v ^ ax; break;
                case AND: ax = v & ax; break;
                case EQ: ax = v == ax; break;
                case NE: ax = v != ax; break;
                case LT: ax = sx(v) < sx(ax); break;
                case GT: ax = sx(v) > sx(ax); break;
                case LE: ax = sx(v) <= sx(ax); break;
                case GE: ax = sx(v) >= sx(ax); break;
                }
            } else { s->err = 4; s->err_pc = (int32_t)i; return ST_ERR; }
        }
        s->pc = pc; s->ax = ax; s->sp = sp; s->bp = bp;
        s->steps++;
        frame(s, o, has_m, ma, mv, kind, byte);
        o += 35; k++;
        if (s->halted) { *o++ = s->L_HALT; st = ST_HALT; break; }
    }
    *n_tok = o - out;
    return st;
}

/* the request frame after the Python side ran the tool and wrote the delivered bytes */
void frref_finish_req(St *s, uint16_t *out) {
    s->pc = s->pc + 1;
    s->steps++;
    frame(s, out, 0, 0, 0, 2, 0);
}

void frref_mark(St *s, uint32_t a, uint32_t n) {
    for (uint64_t p = a >> 16; p <= ((uint64_t)a + (n ? n - 1 : 0)) >> 16 && p < 65536; p++) s->dirty[p] = 1;
}
