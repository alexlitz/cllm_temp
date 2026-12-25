/* The fast draft (round 8, opt-in): a sequential FAST PASS that runs the frame program with no per-step output and
 * emits only round checkpoints (start registers + the round's store log), and parallel EXPANDERS that re-run each
 * round from its checkpoint and write the per-step information the verifier needs -- either the 35 frame tokens
 * (uint16 local ids, frref.c's frame()) or a 32-byte per-step RECORD that the GPU expands to the same tokens
 * (cuda/fdx.cu, codec.py layout).  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.21
 *
 * NOTHING HERE IS TRUSTED.  Every token the network is teacher-forced on is compared with its prediction; a wrong
 * checkpoint, store log, record or token is rejected at its index (fd_tamper_* controls).
 *
 * Semantics: frref.c's frref_run, instruction for instruction (same guard, same errors, same request stops, same
 * signed DIV/MOD, the same flat 2^32-byte memory with its 64 KiB dirty-page map).  The fast pass is frref_run with
 * the frame output replaced by a store log, optionally accelerated by a generated block-compiled mirror of the
 * program (gen_fastpass.py: fd_mir_run); the mirror leaves every step it does not compile (requests, EXIT, PUTCHAR,
 * errors, a word access that wraps 2^32) to the stepper below.
 *
 * Store log: one uint64 per memory write, (address | value << 32), a 4-byte little-endian store at address; a byte
 * store (SC) is logged as the aligned word that holds it (its value after the store); the bytes the tool delivers at
 * a request are logged as the aligned words that cover them.  Replaying a round's entries in order on a memory equal
 * to the round's start memory gives the round's end memory.
 *
 * Record (32 bytes): pc, ax, sp, bp, stk (word at sp after the step), maddr, mval, fl; fl bit 0 = memory store row
 * (MST, else MNP), bit 1 = PUTCHAR row (THEND, byte = fl >> 8 & 255, THSTART), bit 2 = request row (TOOL_CALL in
 * place of END), bit 3 = a HALT token follows this frame.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

enum { LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH,
       OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD,
       OPEN, READ, CLOS, PRTF, MALC, EXIT_ = 38, NOP = 39,
       LSEEK = 40, FSTAT = 41, GETCHAR = 64, PUTCHAR = 65 };

/* frref.c's St (same layout: the FastRef object owns it; state()/load()/FlatMem keep working) */
typedef struct {
    uint32_t pc, ax, sp, bp;
    int64_t steps;
    int64_t n_input;
    int32_t halted, guard;
    uint32_t guard_lo, cur_addr;
    int64_t stub_start;
    uint8_t *mem;
    uint8_t *dirty;
    const int32_t *op;
    const int64_t *imm;
    int64_t n_code;
    uint8_t *outb;
    int64_t outb_n, outb_cap;
    int32_t err, err_pc;
    int32_t L_REG[5], L_MST, L_MNP, L_END, L_THEND, L_THSTART, L_TOOL, L_HALT;
} St;

typedef struct { uint32_t pc, ax, sp, bp, stk, ma, mv, fl; } Rec;

enum { FL_M = 1, FL_PUT = 2, FL_TOOL = 4, FL_HALT = 8 };
enum { S_OK = 0, S_REQ = 1, S_ERR = 2, S_HALT = 3 };

/* ------------------------------------------------------------------ the stepper (frref_run's switch) */
typedef struct {
    uint32_t pc, ax, sp, bp;
    uint8_t *mem;
    uint8_t *dirty;               /* may be 0 (expanders) */
    const int32_t *op;
    const int64_t *imm;
    int64_t n_code;
    int32_t guard;
    uint32_t guard_lo;
    int64_t stub_start;
    int32_t err, err_pc;
    int32_t halted;
    uint8_t *outb; int64_t outb_n, outb_cap;   /* PUTCHAR bytes (fast pass) */
} M;

static inline uint32_t rb(const M *s, uint32_t a) { return s->mem[a]; }
static inline uint32_t rw(const M *s, uint32_t a) {
    if (a <= 0xFFFFFFFCu) { uint32_t v; memcpy(&v, s->mem + a, 4); return v; }
    return rb(s, a) | (rb(s, a + 1) << 8) | (rb(s, a + 2) << 16) | ((uint32_t)rb(s, a + 3) << 24);
}
static inline void mark(M *s, uint32_t a) { if (s->dirty) s->dirty[a >> 16] = 1; }
static inline void wb(M *s, uint32_t a, uint32_t b) { s->mem[a] = (uint8_t)b; mark(s, a); }
static inline void ww(M *s, uint32_t a, uint32_t v) {
    if ((a & 0xFFFF) <= 65532) { memcpy(s->mem + a, &v, 4); mark(s, a); return; }
    for (int j = 0; j < 4; j++) wb(s, a + j, v >> (8 * j));
}
static inline int32_t sx(uint32_t v) { return (int32_t)v; }
static inline int guard_hit(const M *s, int64_t i, uint32_t a) {
    return s->guard && i < s->stub_start && s->guard_lo <= a && a < 0x00E00000u;
}
static inline int is_req(int op) {
    return op == OPEN || op == READ || op == CLOS || op == PRTF || op == LSEEK || op == FSTAT || op == GETCHAR;
}

/* one step.  Returns S_OK (executed; *has_m, *ma, *mv, *kind, *byte describe its frame), S_REQ (a request at pc:
 * not executed), S_ERR (s->err set), S_HALT (EXIT executed: its frame is still to be written, then HALT) */
static inline int gstep(M *s, int *has_m, uint32_t *ma, uint32_t *mv, int *kind, uint32_t *byte) {
    int64_t i = s->pc;
    if (i < 0 || i >= s->n_code) { s->err = 3; s->err_pc = (int32_t)i; return S_ERR; }
    int op = s->op[i];
    int64_t imm = s->imm[i];
    if (is_req(op)) return S_REQ;
    uint32_t pc = (uint32_t)(i + 1), ax = s->ax, sp = s->sp, bp = s->bp;
    *has_m = 0; *kind = 0;
    switch (op) {
    case IMM: ax = (uint32_t)imm; break;
    case LEA: ax = (uint32_t)((int64_t)bp + 4 * imm); break;
    case PSH: sp -= 4; ww(s, sp, ax); *has_m = 1; *ma = sp; *mv = ax; break;
    case LI: if (guard_hit(s, i, ax)) { s->err = 1; s->err_pc = (int32_t)i; return S_ERR; }
             ax = rw(s, ax); break;
    case LC: { if (guard_hit(s, i, ax)) { s->err = 1; s->err_pc = (int32_t)i; return S_ERR; }
               uint32_t b = rb(s, ax); ax = (uint32_t)(int32_t)(int8_t)b; break; }
    case SI: case SC: {
        uint32_t addr = rw(s, sp); sp += 4;
        if (guard_hit(s, i, addr)) { s->err = 1; s->err_pc = (int32_t)i; return S_ERR; }
        if (op == SI) { ww(s, addr, ax); *mv = ax; } else { wb(s, addr, ax); *mv = ax & 255; }
        *has_m = 1; *ma = addr; break; }
    case JMP: pc = (uint32_t)imm; break;
    case BZ: if (ax == 0) pc = (uint32_t)imm; break;
    case BNZ: if (ax != 0) pc = (uint32_t)imm; break;
    case JSR: sp -= 4; ww(s, sp, (uint32_t)(i + 1)); *has_m = 1; *ma = sp; *mv = (uint32_t)(i + 1);
              pc = (uint32_t)imm; break;
    case ENT: sp -= 4; ww(s, sp, bp); *has_m = 1; *ma = sp; *mv = bp; bp = sp;
              sp = (uint32_t)((int64_t)sp - 4 * imm); break;
    case ADJ: sp = (uint32_t)((int64_t)sp + 4 * imm); break;
    case LEV: sp = bp; bp = rw(s, sp); pc = rw(s, sp + 4); sp += 8; break;
    case NOP: break;
    case EXIT_: s->halted = 1; break;
    case PUTCHAR:
        ax = rw(s, sp);
        if (s->outb) {
            if (s->outb_n >= s->outb_cap) { s->err = 5; s->err_pc = (int32_t)i; return S_ERR; }
            s->outb[s->outb_n++] = ax & 255;
        }
        *kind = 1; *byte = ax & 255; break;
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
            case SHL: if (ax >= 32) { s->err = 2; s->err_pc = (int32_t)i; return S_ERR; }
                      ax = v << ax; break;
            case SHR: if (ax >= 32) { s->err = 2; s->err_pc = (int32_t)i; return S_ERR; }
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
        } else { s->err = 4; s->err_pc = (int32_t)i; return S_ERR; }
    }
    s->pc = pc; s->ax = ax; s->sp = sp; s->bp = bp;
    return s->halted ? S_HALT : S_OK;
}

/* ------------------------------------------------------------------ output: tokens / records */
typedef struct { int32_t L_REG[5], L_MST, L_MNP, L_END, L_THEND, L_THSTART, L_TOOL, L_HALT; } Ids;

static inline void put_word(uint16_t *o, int32_t tag, uint32_t v) {
    o[0] = (uint16_t)tag; o[1] = v & 255; o[2] = (v >> 8) & 255; o[3] = (v >> 16) & 255; o[4] = v >> 24;
}
static inline void rec_tokens(const Ids *L, const Rec *r, uint16_t *o) {
    put_word(o, L->L_REG[0], r->pc);
    put_word(o + 5, L->L_REG[1], r->ax);
    put_word(o + 10, L->L_REG[2], r->sp);
    put_word(o + 15, L->L_REG[3], r->bp);
    put_word(o + 20, L->L_REG[4], r->stk);
    if (r->fl & FL_M) {
        o[25] = L->L_MST;
        o[26] = r->ma & 255; o[27] = (r->ma >> 8) & 255; o[28] = (r->ma >> 16) & 255; o[29] = r->ma >> 24;
        o[30] = r->mv & 255; o[31] = (r->mv >> 8) & 255; o[32] = (r->mv >> 16) & 255; o[33] = r->mv >> 24;
    } else {
        o[25] = L->L_MNP;
        for (int j = 26; j < 34; j++) o[j] = 0;
    }
    o[34] = L->L_END;
    if (r->fl & FL_PUT) { o[25] = L->L_THEND; o[26] = (r->fl >> 8) & 255; o[27] = L->L_THSTART; }
    if (r->fl & FL_TOOL) o[34] = L->L_TOOL;
}

/* host-side expansion (the device kernel cuda/fdx.cu computes the same function): n records -> 35 n tokens (+ HALT) */
int64_t fd_expand(const int32_t *ids, const Rec *rec, int64_t n, uint16_t *out) {
    Ids L; memcpy(&L, ids, sizeof L);
    for (int64_t i = 0; i < n; i++) rec_tokens(&L, rec + i, out + 35 * i);
    int64_t k = 35 * n;
    if (n && (rec[n - 1].fl & FL_HALT)) out[k++] = (uint16_t)L.L_HALT;
    return k;
}

/* ------------------------------------------------------------------ host decode from records (trusted helper of the loop)
 * The records are what the device expanded into the tokens it compared with the network's predictions, so the
 * memory writes they hold ARE the accepted tokens' writes (rec_tokens is injective on maddr / mval / the MST flag).
 * Same rule as hostdec.c: the opcode at the PREVIOUS row's pc decides a byte (SC) or word store, stream order. */
int64_t fd_dec_pages(const Rec *rec, int64_t n, int64_t prev_pc, const int32_t *ops, int64_t nops, int32_t SC_,
                     uint8_t *touched) {
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        if (!(rec[i].fl & FL_M)) continue;
        int64_t pc = i ? (int64_t)rec[i - 1].pc : prev_pc;
        if (pc < 0 || pc >= nops) return -1;
        uint32_t a = rec[i].ma;
        int nb = ops[pc] == SC_ ? 1 : 4;
        for (int j = 0; j < nb; j++) touched[((a + (uint32_t)j) & 0xFFFFFFFFu) >> 16] = 1;
        k++;
    }
    return k;
}
void fd_dec_apply(const Rec *rec, int64_t n, int64_t prev_pc, const int32_t *ops, int32_t SC_, uint8_t **pages) {
    for (int64_t i = 0; i < n; i++) {
        if (!(rec[i].fl & FL_M)) continue;
        int64_t pc = i ? (int64_t)rec[i - 1].pc : prev_pc;
        uint32_t a = rec[i].ma;
        uint64_t v = rec[i].mv;
        int nb = ops[pc] == SC_ ? 1 : 4;
        for (int j = 0; j < nb; j++) {
            uint32_t ad = (a + (uint32_t)j) & 0xFFFFFFFFu;
            pages[ad >> 16][ad & 0xFFFF] = (uint8_t)((v >> (8 * j)) & 255);
        }
    }
}
/* one pass: the writes in stream order through a persistent page table (pages[p] == 0: not allocated yet -> returns
 * -2 - p before writing anything of that store; the caller allocates and calls again from the start: replaying a
 * prefix of the same writes in the same order leaves the same memory); -1: an opcode index out of range; else the
 * number of PUTCHAR bytes written to put (stdout order) */
int64_t fd_dec_apply2(const Rec *rec, int64_t n, int64_t prev_pc, const int32_t *ops, int64_t nops, int32_t SC_,
                      uint8_t **pages, uint8_t *put) {
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        uint32_t fl = rec[i].fl;
        if (i + 48 < n && (rec[i + 48].fl & FL_M)) {
            /* (round 12) a hint only: the page byte a store 48 records ahead will write (no semantic effect) */
            uint32_t a2 = rec[i + 48].ma;
            const uint8_t *pg = pages[a2 >> 16];
            if (pg) __builtin_prefetch(pg + (a2 & 0xFFFF), 1, 1);
        }
        if (fl & FL_PUT) put[k++] = (fl >> 8) & 255;
        if (!(fl & FL_M)) continue;
        int64_t pc = i ? (int64_t)rec[i - 1].pc : prev_pc;
        if (pc < 0 || pc >= nops) return -1;
        uint32_t a = rec[i].ma;
        uint64_t v = rec[i].mv;
        int nb = ops[pc] == SC_ ? 1 : 4;
        for (int j = 0; j < nb; j++) {
            uint32_t ad = (a + (uint32_t)j) & 0xFFFFFFFFu;
            if (!pages[ad >> 16]) return -2 - (int64_t)(ad >> 16);
        }
        for (int j = 0; j < nb; j++) {
            uint32_t ad = (a + (uint32_t)j) & 0xFFFFFFFFu;
            pages[ad >> 16][ad & 0xFFFF] = (uint8_t)((v >> (8 * j)) & 255);
        }
    }
    return k;
}

/* (round 12) fd_dec_apply2 in two steps, so that the scan of the records can run where their cache lines already are
 * (the stream-hash threads): fd_dec_scan copies, for the store / PUTCHAR records i in [i0, i1), the fields
 * fd_dec_apply2 reads -- 5 words (i, fl, pc of record i - 1 or 0xFFFFFFFF for i == 0, ma, mv) -- in record order;
 * fd_dec_apply_st applies entries [0, m) exactly as fd_dec_apply2 applies those records (the same PUTCHAR bytes, the
 * same byte / word rule from the previous row's pc, the same page protocol: -2 - p before anything of that store is
 * written, the caller allocates and replays from the first entry). */
int64_t fd_dec_scan(const Rec *rec, int64_t i0, int64_t i1, uint32_t *st) {
    int64_t k = 0;
    for (int64_t i = i0; i < i1; i++) {
        uint32_t fl = rec[i].fl;
        if (!(fl & (FL_M | FL_PUT))) continue;
        uint32_t *e = st + 5 * k++;
        e[0] = (uint32_t)i; e[1] = fl; e[2] = i ? rec[i - 1].pc : 0xFFFFFFFFu; e[3] = rec[i].ma; e[4] = rec[i].mv;
    }
    return k;
}
int64_t fd_dec_apply_st(const uint32_t *st, int64_t m, int64_t prev_pc, const int32_t *ops, int64_t nops, int32_t SC_,
                        uint8_t **pages, uint8_t *put) {
    int64_t k = 0;
    for (int64_t q = 0; q < m; q++) {
        const uint32_t *e = st + 5 * q;
        uint32_t fl = e[1];
        if (fl & FL_PUT) put[k++] = (fl >> 8) & 255;
        if (!(fl & FL_M)) continue;
        int64_t pc = e[0] ? (int64_t)e[2] : prev_pc;
        if (pc < 0 || pc >= nops) return -1;
        uint32_t a = e[3];
        uint64_t v = e[4];
        int nb = ops[pc] == SC_ ? 1 : 4;
        for (int j = 0; j < nb; j++) {
            uint32_t ad = (a + (uint32_t)j) & 0xFFFFFFFFu;
            if (!pages[ad >> 16]) return -2 - (int64_t)(ad >> 16);
        }
        for (int j = 0; j < nb; j++) {
            uint32_t ad = (a + (uint32_t)j) & 0xFFFFFFFFu;
            pages[ad >> 16][ad & 0xFFFF] = (uint8_t)((v >> (8 * j)) & 255);
        }
    }
    return k;
}

/* tokens [t0, t1) of the stream the records expand to (35 per record, + HALT after a FL_HALT record) -> out */
int64_t fd_expand_range(const int32_t *ids, const Rec *rec, int64_t n, int64_t t0, int64_t t1, uint16_t *out) {
    Ids L; memcpy(&L, ids, sizeof L);
    uint16_t f[36];
    int64_t o = 0;
    for (int64_t i = t0 / 35; i < n && i * 35 < t1; i++) {
        int64_t b = i * 35;
        int64_t lo = t0 > b ? t0 - b : 0, hi = t1 - b < 35 ? t1 - b : 35;
        if (lo == 0 && hi == 35) { rec_tokens(&L, rec + i, out + o); o += 35; }
        else { rec_tokens(&L, rec + i, f); memcpy(out + o, f + lo, (hi - lo) * 2); o += hi - lo; }
        if ((rec[i].fl & FL_HALT) && b + 35 >= t0 && b + 35 < t1) out[o++] = (uint16_t)L.L_HALT;
    }
    return o;
}

/* (round 12) the stream hash's blocks j in [j0, j1) -- block j = tokens [o + j BT, o + (j + 1) BT) -- in ONE call (no
 * interpreter lock between blocks): each expanded (fd_expand_range) into buf and digested by `sha` (OpenSSL's SHA256,
 * passed in: the digest python's hashlib.sha256 computes) -> dig + 32 (j - j0); with st != 0 also the host decode's scan
 * (fd_dec_scan) of the records whose first token lies in each block, in order -> st, their count returned. */
typedef unsigned char *(*fd_sha_fn)(const unsigned char *, size_t, unsigned char *);
int64_t fd_hash_blocks(const int32_t *ids, const Rec *rec, int64_t n, int64_t o, int64_t BT, int64_t j0, int64_t j1,
                       uint16_t *buf, fd_sha_fn sha, unsigned char *dig, uint32_t *st) {
    int64_t k = 0;
    for (int64_t j = j0; j < j1; j++) {
        int64_t t0 = o + j * BT, t1 = t0 + BT;
        if (fd_expand_range(ids, rec, n, t0, t1, buf) != BT) return -1;
        sha((const unsigned char *)buf, (size_t)(2 * BT), dig + 32 * (j - j0));
        if (st) {
            int64_t i0 = (t0 + 34) / 35, i1 = (t1 + 34) / 35;
            if (i0 > n) i0 = n;
            if (i1 > n) i1 = n;
            if (i1 > i0) k += fd_dec_scan(rec, i0, i1, st + 5 * k);
        }
    }
    return k;
}

/* (round 14) tokens [t0, t1) of the records' stream, in pieces of PC tokens expanded into buf (PC uint16) and hashed by
 * OpenSSL's SHA256_Init / Update / Final (passed in; the same family of functions as the `sha` of fd_hash_blocks): the
 * digest of exactly the bytes fd_expand_range writes for [t0, t1) -- the same bytes hashlib.sha256 digests as one block --
 * without a 2 MB buffer per thread.  -> dig (32 bytes).  -1: a piece not fully covered by the records. */
typedef int (*fd_sha_init_fn)(void *);
typedef int (*fd_sha_update_fn)(void *, const unsigned char *, size_t);
typedef int (*fd_sha_final_fn)(unsigned char *, void *);
int64_t fd_hash_pieces(const int32_t *ids, const Rec *rec, int64_t n, int64_t t0, int64_t t1, int64_t PC, uint16_t *buf,
                       fd_sha_init_fn init, fd_sha_update_fn update, fd_sha_final_fn final, unsigned char *dig) {
    unsigned char ctx[512] __attribute__((aligned(16)));     /* OpenSSL's SHA256_CTX is 112 bytes on 64-bit */
    init(ctx);
    for (int64_t t = t0; t < t1; t += PC) {
        int64_t e = t + PC < t1 ? t + PC : t1;
        if (fd_expand_range(ids, rec, n, t, e, buf) != e - t) return -1;
        update(ctx, (const unsigned char *)buf, (size_t)(2 * (e - t)));
    }
    final(dig, ctx);
    return 0;
}

/* PUTCHAR bytes of n records (stdout order) -> out; returns the count */
int64_t fd_dec_put(const Rec *rec, int64_t n, uint8_t *out) {
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) if (rec[i].fl & FL_PUT) out[k++] = (rec[i].fl >> 8) & 255;
    return k;
}

/* ------------------------------------------------------------------ the generated mirror's ABI (gen_fastpass.py) */
typedef struct {
    uint32_t pc, ax, sp, bp;
    uint8_t *mem;
    uint8_t *dirty;
    uint64_t *log; uint64_t nlog, mask, lim;   /* store log ring: entry k at log[k & mask]; stop before nlog > lim */
    int64_t bud;                               /* steps left */
    int32_t guard; uint32_t guard_lo;
} MS;
typedef uint32_t (*mir_fn)(MS *);
/* the recording mirror's ABI (gen_fastpass.gen_rec) */
typedef struct { uint32_t pc, ax, sp, bp; uint8_t *mem; Rec *out; int64_t bud; int32_t guard; uint32_t guard_lo; } RS;
typedef uint32_t (*rmir_fn)(RS *);
enum { MIR_NEAR = 0, MIR_SLOW = 1, MIR_JUMP = 2, MIR_NOENTRY = 3, MIR_LOGFULL = 5 };

/* ------------------------------------------------------------------ the pipeline context */
typedef struct {
    uint32_t pc, ax, sp, bp;         /* start registers */
    int64_t step;                    /* global step index of its first step */
    int64_t nsteps;                  /* ordinary steps (the request step, if any, not counted) */
    uint64_t l0, l1, l2;             /* log: [l0, l1) the ordinary steps' stores, [l1, l2) the delivered bytes */
    int32_t fl;                      /* 1: ends with a request step; 2: ends with EXIT (its frame then HALT) */
    int32_t mode;                    /* 0 tokens, 1 records */
    uint8_t *dest;                   /* where its first step's output goes */
} Round;

#define NW_MAX 64
typedef struct Ctx Ctx;
typedef struct {
    Ctx *c;
    int id;
    M m;
    pthread_t th;
    _Atomic int64_t next;            /* next round index to process */
    _Atomic int64_t epoch;           /* (round 15) the reset epoch: re-reads its round index when it changes */
    int64_t busy_ns, wait_ns, apply_ns, steps, rmir_steps;
    Rec *scratch;
} Worker;

struct Ctx {
    St *st;                          /* the fast pass's state (FastRef's St) */
    M fm;                            /* the fast pass machine (mirrors st) */
    Ids L;
    uint64_t *log; uint64_t log_cap, log_mask;
    _Atomic uint64_t nlog;           /* entries written (published up to the last published round's l2) */
    Round *rounds; int64_t r_cap;
    _Atomic int64_t r_pub;           /* rounds published */
    int64_t r_open_step;             /* open round: start step */
    uint32_t r_open_regs[4];
    uint64_t r_open_l0;
    int open;
    _Atomic int64_t *done;           /* per round slot: r + 1 once round r is expanded (ring of r_cap) */
    _Atomic int64_t r_done_any;      /* count of rounds done (diagnostics) */
    _Atomic int32_t errflag;         /* an expander met an error (draft inconsistency) */
    int64_t err_round;
    int nw;
    Worker w[NW_MAX];
    int64_t round_steps;
    /* destination of the current chunk */
    uint8_t *dest_base; int64_t dest_step0; int32_t mode;
    _Atomic int stop;
    pthread_mutex_t mu; pthread_cond_t cv_pub, cv_done, cv_free;
    _Atomic int32_t waiters;
    mir_fn mir;
    rmir_fn rmir;
    int64_t fast_ns, fast_steps, mir_steps, slow_steps, wait_free_ns;
    uint8_t *old_dirty;                           /* (round 15) the dirty pages of the state the copies were filled from */
    _Atomic int64_t epoch;                         /* (round 15) bumped by fd_reset */
    int pin_base;                    /* -1: no pinning */
    uint64_t mem_pages_bytes;
};

static inline int64_t now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static inline void log_put(Ctx *c, uint64_t *n, uint32_t a, uint32_t v) {
    c->log[(*n)++ & c->log_mask] = (uint64_t)a | ((uint64_t)v << 32);
}

static int64_t min_next(Ctx *c) {
    int64_t m = INT64_MAX;
    for (int k = 0; k < c->nw; k++) { int64_t x = atomic_load_explicit(&c->w[k].next, memory_order_acquire); if (x < m) m = x; }
    return m;
}

/* the log entries no worker needs any more: below the l0 of the oldest unprocessed round */
static uint64_t log_floor(Ctx *c) {
    int64_t r = min_next(c);
    int64_t pub = atomic_load_explicit(&c->r_pub, memory_order_acquire);
    if (r >= pub) return c->open ? c->r_open_l0 : atomic_load(&c->nlog);
    return c->rounds[r % c->r_cap].l0;
}

static void publish(Ctx *c, uint64_t l1, uint64_t l2, int fl, int64_t nsteps) {
    int64_t r = atomic_load(&c->r_pub);
    /* wait for a free round slot (and its done flag consumed) */
    int64_t t0 = 0;
    while (r - min_next(c) >= c->r_cap - 1) {
        if (!t0) t0 = now_ns();
        pthread_mutex_lock(&c->mu);
        if (r - min_next(c) >= c->r_cap - 1) {
            struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 200000;
            if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&c->cv_free, &c->mu, &ts);
        }
        pthread_mutex_unlock(&c->mu);
    }
    if (t0) c->wait_free_ns += now_ns() - t0;
    Round *R = &c->rounds[r % c->r_cap];
    R->pc = c->r_open_regs[0]; R->ax = c->r_open_regs[1]; R->sp = c->r_open_regs[2]; R->bp = c->r_open_regs[3];
    R->step = c->r_open_step; R->nsteps = nsteps;
    R->l0 = c->r_open_l0; R->l1 = l1; R->l2 = l2; R->fl = fl; R->mode = c->mode;
    int64_t unit = c->mode ? (int64_t)sizeof(Rec) : 70;
    R->dest = c->dest_base + (R->step - c->dest_step0) * unit;
        atomic_store(&c->nlog, l2);
    atomic_store_explicit(&c->r_pub, r + 1, memory_order_release);
    c->open = 0;
    pthread_mutex_lock(&c->mu);
    pthread_cond_broadcast(&c->cv_pub);
    pthread_mutex_unlock(&c->mu);
}

static inline void sync_from_st(Ctx *c) {
    St *s = c->st; M *m = &c->fm;
    m->pc = s->pc; m->ax = s->ax; m->sp = s->sp; m->bp = s->bp; m->halted = s->halted;
    m->outb = s->outb; m->outb_n = s->outb_n; m->outb_cap = s->outb_cap;
}
static inline void sync_to_st(Ctx *c) {
    St *s = c->st; M *m = &c->fm;
    s->pc = m->pc; s->ax = m->ax; s->sp = m->sp; s->bp = m->bp; s->halted = m->halted; s->outb_n = m->outb_n;
    s->err = m->err; s->err_pc = m->err_pc;
}

static void open_round(Ctx *c) {
    if (c->open) return;
    c->open = 1;
    c->r_open_step = c->st->steps;
    c->r_open_regs[0] = c->fm.pc; c->r_open_regs[1] = c->fm.ax; c->r_open_regs[2] = c->fm.sp; c->r_open_regs[3] = c->fm.bp;
    c->r_open_l0 = atomic_load(&c->nlog);
}

/* make room for `need` more log entries (waits for the workers) */
static void log_room(Ctx *c, uint64_t n, uint64_t need) {
    while (n + need - log_floor(c) > c->log_cap) {
        int64_t t0 = now_ns();
        pthread_mutex_lock(&c->mu);
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 200000;
        if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
        pthread_cond_timedwait(&c->cv_free, &c->mu, &ts);
        pthread_mutex_unlock(&c->mu);
        c->wait_free_ns += now_ns() - t0;
    }
}

enum { FD_FULL = 0, FD_REQ = 1, FD_HALT = 2, FD_ERR = 3 };

/* run the fast pass up to max_steps steps (ordinary ones; it stops BEFORE a request).  Rounds of round_steps are
 * published as they close; the round in progress at a request stays open (fd_req_done closes it). */
int fd_run(Ctx *c, int64_t max_steps) {
    int64_t t0 = now_ns();
    St *st = c->st;
    sync_from_st(c);
    M *m = &c->fm;
    uint64_t n = atomic_load(&c->nlog);
    int64_t left = max_steps;
    int ret = FD_FULL;
    if (m->halted) { ret = FD_HALT; goto out; }
    while (left > 0) {
        open_round(c);
        int64_t in_round = st->steps - c->r_open_step;
        int64_t room = c->round_steps - in_round;
        if (room <= 0) {
            publish(c, n, n, 0, in_round);
            continue;
        }
        int64_t bud = room < left ? room : left;
        /* worst case one log entry per step (+4 for a wrapping word store, done by the stepper) */
        if (n + (uint64_t)bud + 8 - log_floor(c) > c->log_cap) {
            if (in_round) { publish(c, n, n, 0, in_round); continue; }
            log_room(c, n, (uint64_t)bud + 8);
        }
        int64_t done_here = 0;
        uint32_t mret = MIR_NEAR;
        if (c->mir) {
            MS ms = { m->pc, m->ax, m->sp, m->bp, m->mem, m->dirty, c->log, n, c->log_mask,
                      n + (uint64_t)bud + 8, bud, m->guard, m->guard_lo };
            mret = c->mir(&ms);
            done_here = bud - ms.bud;
            m->pc = ms.pc; m->ax = ms.ax; m->sp = ms.sp; m->bp = ms.bp;
            n = ms.nlog;
            c->mir_steps += done_here;
        }
        int64_t k = done_here;
        /* the stepper: the rest of the budget, or until a block leader the mirror can enter again */
        while (k < bud) {
            int has_m, kind; uint32_t ma = 0, mv = 0, byte = 0;
            uint32_t pc0 = m->pc;
            int op0 = (pc0 < (uint64_t)m->n_code) ? m->op[pc0] : -1;
            int r = gstep(m, &has_m, &ma, &mv, &kind, &byte);
            if (r == S_REQ) { ret = FD_REQ; break; }
            if (r == S_ERR) { ret = FD_ERR; break; }
            k++;
            c->slow_steps++;
            if (has_m) {
                if (op0 == SC) { uint32_t a4 = ma & ~3u; log_put(c, &n, a4, rw(m, a4)); }
                else if (ma <= 0xFFFFFFFCu) log_put(c, &n, ma, mv);
                else for (int j = 0; j < 4; j++) { uint32_t a = ma + j, a4 = a & ~3u; log_put(c, &n, a4, rw(m, a4)); }
            }
            if (r == S_HALT) { ret = FD_HALT; break; }
            if (c->mir && mret != MIR_NEAR) break;   /* one step past a SLOW / NOENTRY exit: back to the mirror */
        }
        st->steps += k;
        left -= k;
        if (ret == FD_HALT) {
            publish(c, n, n, 2, st->steps - c->r_open_step);
            break;
        }
        if (ret != FD_FULL) break;
        if (st->steps - c->r_open_step >= c->round_steps) publish(c, n, n, 0, st->steps - c->r_open_step);
    }
    if (ret == FD_FULL && c->open && st->steps > c->r_open_step) publish(c, n, n, 0, st->steps - c->r_open_step);
    atomic_store(&c->nlog, n);   /* (an open round's entries are not visible to workers: r_pub not advanced) */
out:
    sync_to_st(c);
    c->fast_ns += now_ns() - t0;
    c->fast_steps += max_steps - left;
    return ret;
}

/* after the request at st->pc was answered (the tool ran on this memory; the delivered bytes are written at
 * [a, a + len)): log those bytes, take the request step (pc + 1), close the round */
void fd_req_done(Ctx *c, uint32_t a, uint32_t len) {
    St *st = c->st;
    sync_from_st(c);
    open_round(c);
    uint64_t n = atomic_load(&c->nlog);
    uint64_t l1 = n;
    uint64_t nw = len ? (((uint64_t)a + len + 3) / 4 - (a / 4)) : 0;
    log_room(c, n, nw + 8);
    if (len) for (uint64_t w = a / 4; w <= ((uint64_t)a + len - 1) / 4; w++) {
        uint32_t a4 = (uint32_t)(w * 4);
        log_put(c, &n, a4, rw(&c->fm, a4));
    }
    int64_t ns = st->steps - c->r_open_step;
    st->pc = st->pc + 1;
    st->steps++;
    publish(c, l1, n, 1, ns);
    sync_from_st(c);
}

/* (wave 15, live keys) the request at st->pc is a READ whose input batch the trusted orchestrator has not committed
 * yet (a batch is committed once the network has verified the frames the lead rule requires).  The fast pass then
 * waits OUTSIDE fd_run (the worker process services its messages meanwhile); the ordinary steps before the request --
 * the round in progress -- are closed and published here as an ordinary round (fl 0), so they are expanded and reach
 * the worker process while it waits.  fd_req_done, once the batch is there, opens the request's own round and
 * publishes it (fl 1, one step) -- exactly how a request at the first step of a chunk is published already.  The
 * steps, their log entries and their order are those of a request answered at once; only the round they sit in differs. */
void fd_req_flush(Ctx *c) {
    St *st = c->st;
    sync_from_st(c);
    open_round(c);
    int64_t ns = st->steps - c->r_open_step;
    if (ns > 0) {
        uint64_t n = atomic_load(&c->nlog);
        publish(c, n, n, 0, ns);
    } else {
        c->open = 0;
    }
    sync_to_st(c);
}

/* ------------------------------------------------------------------ expanders */
static inline void emit(Worker *W, Round *R, int64_t i, const M *m, int has_m, uint32_t ma, uint32_t mv, int kind,
                        uint32_t byte, int extra) {
    Rec r = { m->pc, m->ax, m->sp, m->bp, rw(m, m->sp), has_m ? ma : 0, has_m ? mv : 0,
              (uint32_t)((has_m ? FL_M : 0) | (kind == 1 ? FL_PUT | (byte << 8) : 0) | extra) };
    if (R->mode) ((Rec *)R->dest)[i] = r;
    else {
        uint16_t *o = (uint16_t *)R->dest + 35 * i;
        rec_tokens(&W->c->L, &r, o);
        if (extra & FL_HALT) o[35] = (uint16_t)W->c->L.L_HALT;
    }
}

static void apply_log(Ctx *c, uint8_t *mem, uint64_t a, uint64_t b) {
    for (uint64_t k = a; k < b; k++) {
        uint64_t e = c->log[k & c->log_mask];
        uint32_t ad = (uint32_t)e, v = (uint32_t)(e >> 32);
        memcpy(mem + ad, &v, 4);         /* (word stores at ad <= 0xFFFFFFFC only: see the logging rules) */
    }
}

/* nsteps ordinary steps from the worker's registers -> records out[0..nsteps): the recording mirror where it can,
 * the stepper elsewhere.  -1: a request / error / early EXIT (the fast pass disagrees: the draft is inconsistent) */
static int run_steps(Worker *W, Rec *out, int64_t nsteps) {
    Ctx *c = W->c;
    M *m = &W->m;
    int64_t i = 0;
    while (i < nsteps) {
        if (c->rmir) {
            RS rs = { m->pc, m->ax, m->sp, m->bp, m->mem, out + i, nsteps - i, m->guard, m->guard_lo };
            (void)c->rmir(&rs);
            int64_t k = rs.out - (out + i);
            i += k; W->rmir_steps += k;
            m->pc = rs.pc; m->ax = rs.ax; m->sp = rs.sp; m->bp = rs.bp;
            if (i >= nsteps) break;
        }
        int has_m, kind; uint32_t ma = 0, mv = 0, byte = 0;
        int r = gstep(m, &has_m, &ma, &mv, &kind, &byte);
        if (r == S_REQ || r == S_ERR) return -1;
        Rec rr = { m->pc, m->ax, m->sp, m->bp, rw(m, m->sp), has_m ? ma : 0, has_m ? mv : 0,
                   (uint32_t)((has_m ? FL_M : 0) | (kind == 1 ? FL_PUT | (byte << 8) : 0) | (r == S_HALT ? FL_HALT : 0)) };
        out[i++] = rr;
        if (r == S_HALT && i != nsteps) return -1;
    }
    return 0;
}

#define SCRATCH 4096
static void expand_round(Worker *W, Round *R) {
    Ctx *c = W->c;
    M *m = &W->m;
    m->pc = R->pc; m->ax = R->ax; m->sp = R->sp; m->bp = R->bp; m->halted = 0; m->err = 0;
    int64_t i = 0;
    if (R->mode) {
        if (run_steps(W, (Rec *)R->dest, R->nsteps)) { atomic_store(&c->errflag, 1); c->err_round = R->step; return; }
        i = R->nsteps;
    } else {
        uint16_t *o = (uint16_t *)R->dest;
        while (i < R->nsteps) {
            int64_t k = R->nsteps - i < SCRATCH ? R->nsteps - i : SCRATCH;
            if (run_steps(W, W->scratch, k)) { atomic_store(&c->errflag, 1); c->err_round = R->step; return; }
            for (int64_t j = 0; j < k; j++) {
                rec_tokens(&c->L, W->scratch + j, o + 35 * (i + j));
                if (W->scratch[j].fl & FL_HALT) o[35 * (i + j) + 35] = (uint16_t)c->L.L_HALT;
            }
            i += k;
        }
    }
    W->steps += R->nsteps;
    if (R->fl & 1) {               /* the request step: the delivered bytes, then the request frame */
        apply_log(c, m->mem, R->l1, R->l2);
        m->pc = m->pc + 1;
        emit(W, R, i, m, 0, 0, 0, 2, 0, FL_TOOL);
        W->steps++;
    }
}

/* the recording mirror for the expanders (0: the stepper only) */
void fd_set_rmir(Ctx *c, void *f) { c->rmir = (rmir_fn)f; }

static void *worker_main(void *arg) {
    Worker *W = (Worker *)arg;
    Ctx *c = W->c;
    if (c->pin_base >= 0) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c->pin_base + W->id, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    int64_t r = atomic_load(&W->next);
    for (;;) {
        int64_t t0 = now_ns();
        int spins = 0;
        while (atomic_load_explicit(&c->r_pub, memory_order_acquire) <= r) {
            if (atomic_load(&c->stop)) return 0;
            if (atomic_load(&c->epoch) != atomic_load(&W->epoch)) {     /* (round 15) fd_reset: start over */
                atomic_store(&W->epoch, atomic_load(&c->epoch));
                r = atomic_load(&W->next);
                spins = 0;
                continue;
            }
            if (++spins < 2000) { __builtin_ia32_pause(); continue; }
            pthread_mutex_lock(&c->mu);
            if (atomic_load_explicit(&c->r_pub, memory_order_acquire) <= r && !atomic_load(&c->stop)) {
                struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 1000000;
                if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
                pthread_cond_timedwait(&c->cv_pub, &c->mu, &ts);
            }
            pthread_mutex_unlock(&c->mu);
        }
        int64_t t1 = now_ns();
        W->wait_ns += t1 - t0;
        Round *R = &c->rounds[r % c->r_cap];
        if (r % c->nw == W->id) {
            expand_round(W, R);
            atomic_store_explicit(&c->done[r % c->r_cap], r + 1, memory_order_release);
            atomic_fetch_add(&c->r_done_any, 1);
            pthread_mutex_lock(&c->mu);
            pthread_cond_broadcast(&c->cv_done);
            pthread_mutex_unlock(&c->mu);
            W->busy_ns += now_ns() - t1;
        } else {
            apply_log(c, W->m.mem, R->l0, R->l2);
            W->apply_ns += now_ns() - t1;
        }
        if (W->id == 0) {             /* the fast pass's dirty pages (the mirror does not mark them): from the log */
            uint8_t *d = c->st->dirty;
            for (uint64_t k = R->l0; k < R->l2; k++) {
                uint32_t a = (uint32_t)c->log[k & c->log_mask];
                d[a >> 16] = 1; d[(a + 3u) >> 16] = 1;
            }
        }
        r++;
        atomic_store_explicit(&W->next, r, memory_order_release);
        if ((r & 7) == 0) {
            pthread_mutex_lock(&c->mu);
            pthread_cond_broadcast(&c->cv_free);
            pthread_mutex_unlock(&c->mu);
        }
    }
}

/* ------------------------------------------------------------------ setup */
static uint8_t *map4g(void) {
    void *p = mmap(0, (1ULL << 32) + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? 0 : (uint8_t *)p;
}

/* ids: L_REG[5], MST, MNP, END, THEND, THSTART, TOOL, HALT (local ids).  The workers' memories are copies of the
 * fast pass's memory NOW (its dirty pages). */
Ctx *fd_create(St *st, const int32_t *ids, int nw, int64_t round_steps, int log_bits, int64_t r_cap, void *mir,
               int pin_base) {
    if (nw < 1 || nw > NW_MAX) return 0;
    Ctx *c = (Ctx *)calloc(1, sizeof(Ctx));
    c->st = st;
    memcpy(&c->L, ids, sizeof c->L);
    c->log_cap = 1ULL << log_bits; c->log_mask = c->log_cap - 1;
    c->log = (uint64_t *)malloc(c->log_cap * 8);
    c->r_cap = r_cap;
    c->rounds = (Round *)calloc(r_cap, sizeof(Round));
    c->done = (_Atomic int64_t *)calloc(r_cap, 8);
    c->round_steps = round_steps;
    c->nw = nw;
    c->mir = (mir_fn)mir;
    c->pin_base = pin_base;
    c->old_dirty = (uint8_t *)malloc(65536);
    if (c->old_dirty) memcpy(c->old_dirty, st->dirty, 65536);
    atomic_store(&c->epoch, 0);
    pthread_mutex_init(&c->mu, 0);
    pthread_cond_init(&c->cv_pub, 0); pthread_cond_init(&c->cv_done, 0); pthread_cond_init(&c->cv_free, 0);
    M *m = &c->fm;
    m->mem = st->mem; m->dirty = st->dirty; m->op = st->op; m->imm = st->imm; m->n_code = st->n_code;
    m->guard = st->guard; m->guard_lo = st->guard_lo; m->stub_start = st->stub_start;
    sync_from_st(c);
    for (int k = 0; k < nw; k++) {
        Worker *W = &c->w[k];
        W->c = c; W->id = k;
        W->m = *m;
        W->m.dirty = 0; W->m.outb = 0;
        W->m.mem = map4g();
        W->scratch = (Rec *)malloc(SCRATCH * sizeof(Rec));
        if (!W->m.mem) return 0;
        for (int p = 0; p < 65536; p++) if (st->dirty[p]) {
            memcpy(W->m.mem + ((uint64_t)p << 16), st->mem + ((uint64_t)p << 16), 65536);
            if (!k) c->mem_pages_bytes += 65536;
        }
        atomic_store(&W->next, 0);
        atomic_store(&W->epoch, 0);
    }
    for (int k = 0; k < nw; k++) pthread_create(&c->w[k].th, 0, worker_main, &c->w[k]);
    return c;
}

/* the output destination for rounds opened from now on: step s's output at base + (s - step0) * unit */
void fd_set_dest(Ctx *c, uint8_t *base, int64_t step0, int32_t mode) {
    c->dest_base = base; c->dest_step0 = step0; c->mode = mode;
}

/* (round 15) reset the context for the NEXT segment of the same program in place -- the expander threads, their 4 GB
 * mappings and the memory copies stay (the pages a drafter process gets at its start are what the host-side cost follows;
 * a persistent drafter keeps them): the caller has waited for every round of the previous segment (fd_wait, fd_sync) and
 * reloaded the FastRef state `st` (its flat memory refilled by FastRef.load).  The pages the OLD state had dirty and the new
 * one does not are zeroed in every copy (the new state never wrote them), the new state's dirty pages are copied in, the
 * round ring, the log, the flags and the per-segment statistics start at zero, and the epoch makes every expander re-read its
 * round index.  `old` (uint8[65536]): every page the copies may hold data in -- the FastRef's dirty bitmap as it stood after the
 * previous segment (the previous state's pages and every page stored during it: the fast pass marks its stores), taken before
 * FastRef.load clears it; every page in `old` but not dirty in the new state is zeroed.  0, or -1 if a round is still being
 * expanded. */
int fd_reset(Ctx *c, St *st, const uint8_t *old) {
    int64_t pub = atomic_load(&c->r_pub);
    if (min_next(c) < pub) return -1;
    int ctl = getenv("NS15_LIVE_CTL") != NULL;   /* (negative control) the stale pages are NOT zeroed: the next segment's draft
                                                    must then be wrong and the network's comparison must fail the run */
    atomic_store(&c->r_pub, 0);
    atomic_store(&c->nlog, 0);
    for (int k = 0; k < c->nw; k++) atomic_store(&c->w[k].next, 0);
    for (int64_t r = 0; r < c->r_cap; r++) atomic_store(&c->done[r], 0);
    atomic_store(&c->r_done_any, 0);
    atomic_store(&c->errflag, 0);
    c->err_round = 0;
    c->open = 0;
    for (int p = 0; p < 65536; p++) {
        int od = old[p], nd = st->dirty[p];      /* old: every page the copies may hold (the previous state's and its segment's stores) */
        if (od && !nd && !ctl) {
            for (int k = 0; k < c->nw; k++) memset(c->w[k].m.mem + ((uint64_t)p << 16), 0, 65536);
        } else if (nd) {
            for (int k = 0; k < c->nw; k++) memcpy(c->w[k].m.mem + ((uint64_t)p << 16), st->mem + ((uint64_t)p << 16), 65536);
        }
    }
    memcpy(c->old_dirty, st->dirty, 65536);
    c->st = st;
    c->fm.mem = st->mem; c->fm.dirty = st->dirty; c->fm.op = st->op; c->fm.imm = st->imm; c->fm.n_code = st->n_code;
    for (int k = 0; k < c->nw; k++) {
        c->w[k].m.op = st->op; c->w[k].m.imm = st->imm; c->w[k].m.n_code = st->n_code;
        c->w[k].busy_ns = c->w[k].wait_ns = c->w[k].apply_ns = c->w[k].steps = c->w[k].rmir_steps = 0;
    }
    c->fast_ns = c->fast_steps = c->mir_steps = c->slow_steps = c->wait_free_ns = 0;
    atomic_store(&c->epoch, atomic_load(&c->epoch) + 1);
    return 0;
}

/* rounds published so far (the next round's index) */
int64_t fd_rounds(Ctx *c) { return atomic_load(&c->r_pub); }

/* wait until rounds [r0, r1) are expanded; returns 0, or -1 if an expander met an inconsistency */
int fd_wait(Ctx *c, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; r++) {
        int spins = 0;
        while (atomic_load_explicit(&c->done[r % c->r_cap], memory_order_acquire) != r + 1) {
            if (atomic_load(&c->errflag)) return -1;
            if (++spins < 4000) { __builtin_ia32_pause(); continue; }
            pthread_mutex_lock(&c->mu);
            if (atomic_load_explicit(&c->done[r % c->r_cap], memory_order_acquire) != r + 1) {
                struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 1000000;
                if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
                pthread_cond_timedwait(&c->cv_done, &c->mu, &ts);
            }
            pthread_mutex_unlock(&c->mu);
        }
    }
    return atomic_load(&c->errflag) ? -1 : 0;
}

/* wait until every expander has processed every published round (then the dirty-page map is complete) */
void fd_sync(Ctx *c) {
    int64_t pub = atomic_load(&c->r_pub);
    while (min_next(c) < pub) { struct timespec ts = {0, 50000}; nanosleep(&ts, 0); }
}

/* 1 if rounds [r0, r1) are all expanded (no wait) */
int fd_poll(Ctx *c, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; r++)
        if (atomic_load_explicit(&c->done[r % c->r_cap], memory_order_acquire) != r + 1) return 0;
    return 1;
}

/* stats: fast_ns, fast_steps, mir_steps, slow_steps, wait_free_ns, then per worker busy, wait, apply, steps */
int fd_stats(Ctx *c, int64_t *out) {
    out[0] = c->fast_ns; out[1] = c->fast_steps; out[2] = c->mir_steps; out[3] = c->slow_steps; out[4] = c->wait_free_ns;
    out[5] = (int64_t)atomic_load(&c->nlog); out[6] = atomic_load(&c->r_pub); out[7] = (int64_t)c->mem_pages_bytes;
    for (int k = 0; k < c->nw; k++) {
        out[8 + 4 * k] = c->w[k].busy_ns; out[9 + 4 * k] = c->w[k].wait_ns;
        out[10 + 4 * k] = c->w[k].apply_ns; out[11 + 4 * k] = c->w[k].steps;
    }
    return c->nw;
}

void fd_destroy(Ctx *c) {
    atomic_store(&c->stop, 1);
    pthread_mutex_lock(&c->mu); pthread_cond_broadcast(&c->cv_pub); pthread_mutex_unlock(&c->mu);
    for (int k = 0; k < c->nw; k++) pthread_join(c->w[k].th, 0);
    for (int k = 0; k < c->nw; k++) { munmap(c->w[k].m.mem, (1ULL << 32) + 4096); free(c->w[k].scratch); }
    free(c->log); free(c->rounds); free((void *)c->done); free(c->old_dirty);
    free(c);
}

/* ------------------------------------------------------------------ native printf for the drafter's tool (untrusted;
 * the host's tool answers every request itself and compares).  doom_frames.printf's logic for the conversions it
 * handles exactly ('%' flags "-+ 0" width .prec, d i u x X c p s %); returns -1 (caller falls back to python) for a
 * '#' flag or anything else.  mem: the flat memory; argv: argc words. */
static int64_t cstrlen(const uint8_t *mem, uint32_t a, int64_t limit) {
    int64_t k = 0;
    while (k < limit && (uint64_t)a + k < (1ULL << 32) && mem[a + k]) k++;
    return k;
}
static int64_t emit_num(uint8_t *out, int64_t cap, int64_t o, const char *flags, int nf, int width, int prec,
                        int neg, uint64_t mag, int base, int upper) {
    char dig[40]; int nd = 0;
    const char *D = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    if (mag == 0) { if (prec != 0) dig[nd++] = '0'; }
    while (mag) { dig[nd++] = D[mag % base]; mag /= base; }
    int left = 0, plus = 0, space = 0, zero = 0;
    for (int k = 0; k < nf; k++) {
        if (flags[k] == '-') left = 1; else if (flags[k] == '+') plus = 1;
        else if (flags[k] == ' ') space = 1; else if (flags[k] == '0') zero = 1;
    }
    char sign = 0;
    if (neg) sign = '-'; else if (plus && base == 10) sign = '+'; else if (space && base == 10) sign = ' ';
    int nz = prec > nd ? prec - nd : 0;
    int body = nd + nz + (sign ? 1 : 0);
    int pad = width > body ? width - body : 0;
    if (prec >= 0) zero = 0;                       /* (C and python: a precision disables the 0 flag for ints) */
    if (o + body + pad > cap) return -2;
    if (!left && !zero) for (int k = 0; k < pad; k++) out[o++] = ' ';
    if (sign) out[o++] = sign;
    if (!left && zero) for (int k = 0; k < pad; k++) out[o++] = '0';
    for (int k = 0; k < nz; k++) out[o++] = '0';
    while (nd) out[o++] = dig[--nd];
    if (left) for (int k = 0; k < pad; k++) out[o++] = ' ';
    return o;
}
static inline uint32_t rw_flat(const uint8_t *mem, uint32_t a) {
    if (a <= 0xFFFFFFFCu) { uint32_t v; memcpy(&v, mem + a, 4); return v; }
    return mem[a] | (mem[(uint32_t)(a + 1)] << 8) | (mem[(uint32_t)(a + 2)] << 16) | ((uint32_t)mem[(uint32_t)(a + 3)] << 24);
}
/* the tool's argument words: argv[k] = word at sp + slot * (argc - 1 - k) (DoomTool.handle) */
void fd_argv(const uint8_t *mem, uint32_t sp, int slot, int argc, uint32_t *argv) {
    for (int k = 0; k < argc; k++) argv[k] = rw_flat(mem, sp + (uint32_t)(slot * (argc - 1 - k)));
}
/* memory through a 64 KiB page table (doom_frames.Mem: an absent page reads 0; addresses wrap at 2^32) */
static inline uint8_t pg_rb(uint8_t *const *pages, uint32_t a) { const uint8_t *p = pages[a >> 16]; return p ? p[a & 0xFFFF] : 0; }
static int64_t pg_cstr(uint8_t *const *pages, uint32_t a, uint8_t *out, int64_t limit) {
    int64_t k = 0;
    while (k < limit) { uint8_t b = pg_rb(pages, (uint32_t)(a + k)); if (!b) break; out[k++] = b; }
    return k;
}
void fd_argv_pg(uint8_t *const *pages, uint32_t sp, int slot, int argc, uint32_t *argv) {
    for (int k = 0; k < argc; k++) {
        uint32_t a = sp + (uint32_t)(slot * (argc - 1 - k));
        argv[k] = pg_rb(pages, a) | (pg_rb(pages, a + 1) << 8) | (pg_rb(pages, a + 2) << 16) | ((uint32_t)pg_rb(pages, a + 3) << 24);
    }
}
static int64_t printf_core(const uint8_t *fmt, int64_t n, const uint32_t *argv, int argc, uint8_t *out, int64_t cap,
                           const uint8_t *mem, uint8_t *const *pages);
/* the host's tool (doom_frames.Mem pages): the same printf; trusted host code, checked against doom_frames.printf */
int64_t fd_printf_pg(uint8_t *const *pages, const uint32_t *argv, int argc, uint8_t *out, int64_t cap, uint8_t *fmtbuf) {
    int64_t n = pg_cstr(pages, argv[0], fmtbuf, 1 << 16);
    return printf_core(fmtbuf, n, argv, argc, out, cap, 0, pages);
}
int64_t fd_printf(const uint8_t *mem, const uint32_t *argv, int argc, uint8_t *out, int64_t cap) {
    uint32_t fa = argv[0];
    int64_t n = cstrlen(mem, fa, 1 << 16);
    return printf_core(mem + fa, n, argv, argc, out, cap, mem, 0);
}
static int64_t printf_core(const uint8_t *fmt, int64_t n, const uint32_t *argv, int argc, uint8_t *out, int64_t cap,
                           const uint8_t *mem, uint8_t *const *pages) {
    int64_t o = 0, i = 0;
    int ai = 1;
    while (i < n) {
        uint8_t ch = fmt[i];
        if (ch != '%') { if (o >= cap) return -2; out[o++] = ch; i++; continue; }
        i++;
        char flags[16]; int nf = 0, width = 0, prec = -1;
        while (i < n && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '0' || fmt[i] == '#')) {
            if (fmt[i] == '#') return -1;
            if (nf < 15) flags[nf++] = fmt[i];
            else return -1;
            i++;
        }
        while (i < n && fmt[i] >= '0' && fmt[i] <= '9') { width = width * 10 + (fmt[i] - '0'); if (width > 100000) return -1; i++; }
        if (i < n && fmt[i] == '.') {
            i++; prec = 0;
            while (i < n && fmt[i] >= '0' && fmt[i] <= '9') { prec = prec * 10 + (fmt[i] - '0'); if (prec > 100000) return -1; i++; }
        }
        while (i < n && (fmt[i] == 'l' || fmt[i] == 'h' || fmt[i] == 'L' || fmt[i] == 'q' || fmt[i] == 'j' ||
                         fmt[i] == 'z' || fmt[i] == 't')) i++;
        if (i >= n) break;
        uint8_t conv = fmt[i++];
        if (conv == '%') { if (o >= cap) return -2; out[o++] = '%'; continue; }
        uint32_t arg = ai < argc ? argv[ai] : 0;
        ai++;
        if (conv == 'd' || conv == 'i') {
            int32_t v = (int32_t)arg;
            o = emit_num(out, cap, o, flags, nf, width, prec, v < 0, v < 0 ? (uint64_t)(-(int64_t)v) : (uint64_t)v, 10, 0);
        } else if (conv == 'u') {
            o = emit_num(out, cap, o, flags, nf, width, prec, 0, arg, 10, 0);
        } else if (conv == 'x' || conv == 'X') {
            for (int k = 0; k < nf; k++) if (flags[k] == '+' || flags[k] == ' ') return -1;   /* (python ignores them for x) */
            o = emit_num(out, cap, o, flags, nf, width, prec, 0, arg, 16, conv == 'X');
        } else if (conv == 'c') {
            if (o >= cap) return -2; out[o++] = arg & 0xFF;
        } else if (conv == 'p') {
            if (o + 2 > cap) return -2;
            out[o++] = '0'; out[o++] = 'x';
            o = emit_num(out, cap, o, "", 0, 0, -1, 0, arg, 16, 0);
        } else if (conv == 's') {
            if (nf || width || prec >= 0) return -1;
            if (mem) {
                int64_t L = cstrlen(mem, arg, 1 << 16);
                if (o + L > cap) return -2;
                memcpy(out + o, mem + arg, L); o += L;
            } else {
                if (o + (1 << 16) > cap) return -2;
                o += pg_cstr(pages, arg, out + o, 1 << 16);
            }
        } else {
            if (o + 2 > cap) return -2;
            out[o++] = '%'; out[o++] = conv;
        }
        if (o < 0) return o;
    }
    return o;
}
