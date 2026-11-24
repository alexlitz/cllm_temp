/* Native (untrusted) draft for the tier-2 speculate-and-verify pipeline: a line-by-line
 * C port of tier2_core.machine_draft (value-per-slot memory, signed compares, arithmetic
 * SHR, unsigned DIV/MOD, shift counts clamped at 32).  The draft only PROPOSES; nothing
 * it returns is accepted without the sound rule's checks, so a bug here can only cost
 * acceptance, never soundness.  Build: gcc -O2 -shared -fPIC -static-libgcc -o native_draft.so native_draft.c
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int64_t *keys, *vals; int64_t n, cap; int64_t *idx; int64_t hcap; } Mem;

static uint64_t h64(int64_t k) { uint64_t x = (uint64_t)k; x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }

static void mem_rehash(Mem *m, int64_t hcap) {
    free(m->idx);
    m->hcap = hcap;
    m->idx = (int64_t *)malloc(sizeof(int64_t) * hcap);
    for (int64_t i = 0; i < hcap; i++) m->idx[i] = -1;
    for (int64_t e = 0; e < m->n; e++) {
        uint64_t h = h64(m->keys[e]) & (hcap - 1);
        while (m->idx[h] >= 0) h = (h + 1) & (hcap - 1);
        m->idx[h] = e;
    }
}

static int64_t *mem_slot(Mem *m, int64_t k, int create) {
    uint64_t h = h64(k) & (m->hcap - 1);
    while (m->idx[h] >= 0) {
        int64_t e = m->idx[h];
        if (m->keys[e] == k) return &m->vals[e];
        h = (h + 1) & (m->hcap - 1);
    }
    if (!create) return NULL;
    if (m->n == m->cap) {
        m->cap *= 2;
        m->keys = (int64_t *)realloc(m->keys, sizeof(int64_t) * m->cap);
        m->vals = (int64_t *)realloc(m->vals, sizeof(int64_t) * m->cap);
    }
    m->keys[m->n] = k; m->vals[m->n] = 0;
    m->idx[h] = m->n;
    m->n++;
    if (2 * m->n > m->hcap) mem_rehash(m, 2 * m->hcap);
    return &m->vals[m->n - 1];
}

static inline int64_t get(Mem *m, int64_t k) { int64_t *p = mem_slot(m, k, 0); return p ? *p : 0; }
static inline void put(Mem *m, int64_t k, int64_t v) { *mem_slot(m, k, 1) = v; }
static inline int64_t sx(int64_t v) { return (v & 0x80000000LL) ? v - 0x100000000LL : v; }

#define M32 0xFFFFFFFFLL

/* regs: in/out [pc, ax, sp, bp].  mem_k/mem_v/mem_n: initial memory (in) and final memory
 * (out, capacity mem_cap).  states: (max_steps,4).  cp_regs: (ncp_cap,4); cp_off: ncp_cap+1
 * offsets into cp_k/cp_v (capacity cp_cap).  out[0]=nsteps out[1]=ncp out[2]=halted
 * out[3]=io out[4]=snapshot entries used.  Returns 0, or -1 if a buffer was too small
 * (out[4] = entries needed so far, out[5] = final mem size). */
int draft(const int64_t *ops, const int64_t *imms, int64_t n, int64_t base,
          int64_t *regs, int64_t *mem_k, int64_t *mem_v, int64_t *mem_n, int64_t mem_cap,
          int64_t K, int64_t max_steps, int64_t *states,
          int64_t *cp_regs, int64_t ncp_cap, int64_t *cp_off, int64_t *cp_k, int64_t *cp_v,
          int64_t cp_cap, int64_t *out) {
    Mem m; m.cap = (*mem_n > 16 ? *mem_n * 2 : 32); m.n = 0;
    m.keys = (int64_t *)malloc(sizeof(int64_t) * m.cap); m.vals = (int64_t *)malloc(sizeof(int64_t) * m.cap);
    m.idx = NULL; int64_t hc = 64; while (hc < 4 * m.cap) hc *= 2; mem_rehash(&m, hc);
    for (int64_t i = 0; i < *mem_n; i++) put(&m, mem_k[i], mem_v[i]);
    int64_t pc = regs[0], ax = regs[1], sp = regs[2], bp = regs[3];
    int64_t steps = 0, ncp = 0, used = 0; int halted = 0, io = 0, overflow = 0;
    int64_t hi_pc = base + n;
    cp_off[0] = 0;
    while (base <= pc && pc < hi_pc && steps < max_steps) {
        if (steps % K == 0) {
            if (ncp >= ncp_cap || used + m.n > cp_cap) { overflow = 1; used += m.n; }
            else {
                cp_regs[4 * ncp] = pc; cp_regs[4 * ncp + 1] = ax; cp_regs[4 * ncp + 2] = sp; cp_regs[4 * ncp + 3] = bp;
                memcpy(cp_k + used, m.keys, sizeof(int64_t) * m.n);
                memcpy(cp_v + used, m.vals, sizeof(int64_t) * m.n);
                used += m.n; cp_off[ncp + 1] = used;
            }
            ncp++;
        }
        int64_t op = ops[pc - base], imm = imms[pc - base], i = pc, v, a;
        pc += 1;
        switch (op) {
        case 1: ax = imm & M32; break;                                   /* IMM */
        case 0: ax = (bp + 4 * imm) & M32; break;                        /* LEA */
        case 13: sp -= 4; put(&m, sp, ax); break;                        /* PSH */
        case 9: ax = get(&m, ax) & M32; break;                           /* LI */
        case 11: a = get(&m, sp); sp += 4; put(&m, a, ax & M32); break;  /* SI */
        case 25: ax = (get(&m, sp) + ax) & M32; sp += 4; break;          /* ADD */
        case 26: ax = (get(&m, sp) - ax) & M32; sp += 4; break;          /* SUB */
        case 4: if (ax == 0) pc = imm; break;                            /* BZ */
        case 5: if (ax != 0) pc = imm; break;                            /* BNZ */
        case 2: pc = imm; break;                                         /* JMP */
        case 19: ax = sx(get(&m, sp)) < sx(ax); sp += 4; break;          /* LT */
        case 20: ax = sx(get(&m, sp)) > sx(ax); sp += 4; break;          /* GT */
        case 21: ax = sx(get(&m, sp)) <= sx(ax); sp += 4; break;         /* LE */
        case 22: ax = sx(get(&m, sp)) >= sx(ax); sp += 4; break;         /* GE */
        case 17: ax = get(&m, sp) == ax; sp += 4; break;                 /* EQ */
        case 18: ax = get(&m, sp) != ax; sp += 4; break;                 /* NE */
        case 27: ax = (int64_t)(((uint64_t)get(&m, sp) * (uint64_t)ax) & (uint64_t)M32); sp += 4; break;
        case 28: v = get(&m, sp); sp += 4; ax = ax ? (int64_t)(((uint64_t)v / (uint64_t)ax) & M32) : 0; break;
        case 29: v = get(&m, sp); sp += 4; ax = ax ? (int64_t)(((uint64_t)v % (uint64_t)ax) & M32) : 0; break;
        case 16: ax = get(&m, sp) & ax; sp += 4; break;                  /* AND */
        case 14: ax = get(&m, sp) | ax; sp += 4; break;                  /* OR */
        case 15: ax = get(&m, sp) ^ ax; sp += 4; break;                  /* XOR */
        case 23: { int64_t s = ax < 32 ? ax : 32; ax = (int64_t)(((uint64_t)get(&m, sp) << s) & M32); sp += 4; break; }
        case 24: { int64_t s = ax < 32 ? ax : 32; ax = (sx(get(&m, sp)) >> s) & M32; sp += 4; break; }
        case 10: { int64_t b = get(&m, ax) & 0xFF; ax = ((b & 0x80) ? b - 0x100 : b) & M32; break; }   /* LC */
        case 12: a = get(&m, sp); sp += 4; put(&m, a, ax & 0xFF); break; /* SC */
        case 3: sp -= 4; put(&m, sp, (i + 1) & M32); pc = imm; break;    /* JSR */
        case 6: put(&m, sp - 4, bp & M32); bp = sp - 4; sp = bp - 4 * imm; break;  /* ENT */
        case 7: sp += 4 * imm; break;                                    /* ADJ */
        case 8: { int64_t nbp = get(&m, bp), npc = get(&m, bp + 4); sp = bp + 8; bp = nbp; pc = npc; break; }
        case 38: halted = 1; break;                                      /* HALT */
        case 39: break;                                                  /* NOP */
        default: io = 1; pc = i; break;
        }
        if (io) break;
        states[4 * steps] = pc; states[4 * steps + 1] = ax; states[4 * steps + 2] = sp; states[4 * steps + 3] = bp;
        steps++;
        if (halted) break;
    }
    regs[0] = pc; regs[1] = ax; regs[2] = sp; regs[3] = bp;
    out[0] = steps; out[1] = ncp; out[2] = halted; out[3] = io; out[4] = used; out[5] = m.n;
    if (m.n > mem_cap) overflow = 1;
    else { memcpy(mem_k, m.keys, sizeof(int64_t) * m.n); memcpy(mem_v, m.vals, sizeof(int64_t) * m.n); *mem_n = m.n; }
    free(m.keys); free(m.vals); free(m.idx);
    return overflow ? -1 : 0;
}
