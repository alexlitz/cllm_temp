// GPU (CUDA) port of the llmvm-fp64 step (src/fp64.rs, itself a line-for-line port of
// web_canonical/web/fp64_step.js <- the package's CleverVM.step + FullISACleverVM +
// Fp64WholeFullISAVM) and of the per-segment part of the sound verifier rule
// (src/verifier.rs: C1, C3 memory, C4, C5 halt data, C6).  One CUDA thread = one
// segment ("lane").  *[draft -- AI-written, pending review]*
//
// MUST be compiled with --fmad=false (no a*b+c contraction) and without fast-math
// (IEEE division/sqrt, no flush-to-zero): every double operation then rounds as the
// Rust/JS port and the package's CPU torch kernels do.  Two rewrites are exact by IEEE
// semantics and are used for speed:  x / 2^k == x * 2^-k  (both are the correctly rounded
// value of the same real number), and nothing else.
//
// What the GPU does NOT do (the host does it, in trusted code, src/gpu.rs):
//   C0 boot, C2 seeding, C7 shape, C3 I/O (stdout bytes + seam state, by replaying the
//   lane's recorded PUTCHAR bytes through the same DoomIO host rules), C5 decision, and
//   every segment the GPU hands back as NEED_HOST (any I/O op other than PUTCHAR, any
//   address outside the flat array, own-write table overflow): those run on the CPU
//   verifier, unchanged.

#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#define NUM_OPS 40
#define T32 4294967296.0
#define INV_T32 (1.0 / 4294967296.0)
#define HI_OK (4294967295.0 - 8.0)

// ---------------------------------------------------------------- scalar helpers
__device__ __forceinline__ double rhe(double x) {
    double f = floor(x);
    double d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1.0;
    return (fmod(f, 2.0) == 0.0) ? f : f + 1.0;
}
__device__ __forceinline__ double u32i(double v) { return v - T32 * floor(v * INV_T32); }
__device__ __forceinline__ bool is_u32(double x) { return x >= 0.0 && x < T32 && x == trunc(x); }
__device__ __forceinline__ double fpm32(double x) {
    if (is_u32(x) && x != 0.0) return x;
    return x - T32 * floor(x * INV_T32);
}
__device__ __forceinline__ double fpm8(double x) { return x - 256.0 * floor(x * (1.0 / 256.0)); }
__device__ __forceinline__ double silu(double x) { return x / (1.0 + exp(-x)); }

__constant__ double POW2[64];
__constant__ double POW16[8];
__constant__ double INV_POW2[64];
__constant__ double INV_POW16[8];

__device__ double reciprocal_logsink(double b) {
    double m = u32i(rhe(b) - 1.0);
    double mx = -INFINITY;
    double logv[8];
    for (int j = 0; j < 8; j++) {
        double d = fmod(floor(m * INV_POW16[j]), 16.0);
        double lv = d > 0.0 ? log(POW16[j] * d) : -1e30;
        logv[j] = lv;
        if (lv > mx) mx = lv;
    }
    if (mx < 0.0) mx = 0.0;
    double e0 = exp(-mx);
    double s = 0.0;
    for (int j = 0; j < 8; j++) s += exp(logv[j] - mx);
    return e0 / (e0 + s);
}

__device__ void divmod_candidates(double v, double d, double* qo, double* ro) {
    double a = fpm32(v);
    double b = fpm32(d);
    double recip = reciprocal_logsink(b);
    double qf = a * recip;
    double q = rhe(qf);
    q = rhe(q);
    double ai = rhe(a);
    double bi = rhe(b);
    double qi = rhe(q);
    double hi = qi * bi;
    if (hi > ai) q -= 1.0;
    if (hi + bi <= ai) q += 1.0;
    qi = rhe(q);
    double r = ai - qi * bi;
    if (b == 0.0) { q = 0.0; r = ai; }
    r = u32i(r);
    if (b == 0.0) { q = 0.0; r = 0.0; }
    *qo = fpm32(q);
    *ro = fpm32(r);
}

__device__ double mul_candidate(double v, double d) {
    double ai = u32i(rhe(fpm32(v)));
    double bi = u32i(rhe(fpm32(d)));
    double al = fmod(ai, 65536.0);
    double ah = fmod(floor(ai * (1.0 / 65536.0)), 65536.0);
    double bl = fmod(bi, 65536.0);
    double bh = fmod(floor(bi * (1.0 / 65536.0)), 65536.0);
    double pll = al * bl;
    double plh = al * bh;
    double phl = ah * bl;
    double low = pll + (plh + phl) * 65536.0;
    return fpm32(u32i(rhe(low)));
}

__device__ void bitwise_candidates(double v, double d, double* o_or, double* o_and, double* o_xor) {
    double ai = u32i(rhe(fpm32(v)));
    double bi = u32i(rhe(fpm32(d)));
    const double S = 1.0e6;
    double s0 = silu(S * 0.0);
    double s1 = silu(S * 1.0);
    double sor = 0.0, sand = 0.0, sxor = 0.0;
    for (int i = 0; i < 32; i++) {
        double ab = fmod(floor(ai * INV_POW2[i]), 2.0);
        double bb = fmod(floor(bi * INV_POW2[i]), 2.0);
        double prod = ((ab == 1.0 ? s1 : s0) * bb) / S;
        sor += ((1.0 * ab + 1.0 * bb) + -1.0 * prod) * POW2[i];
        sand += ((0.0 * ab + 0.0 * bb) + 1.0 * prod) * POW2[i];
        sxor += ((1.0 * ab + 1.0 * bb) + -2.0 * prod) * POW2[i];
    }
    *o_or = fpm32(sor);
    *o_and = fpm32(sand);
    *o_xor = fpm32(sxor);
}

__device__ __forceinline__ double pow2c(double n) {
    double e = n > 32.0 ? 32.0 : n;
    if (e >= 0.0 && e == floor(e)) return POW2[(int)e];
    return pow(2.0, e);
}
__device__ __forceinline__ double shl_candidate(double v, double n) { return fpm32(v * pow2c(n)); }
__device__ __forceinline__ double shr_candidate(double v, double n) {
    double vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
    return fpm32(floor(vs / pow2c(n)));
}
__device__ __forceinline__ double b2f(bool b) { return b ? 1.0 : 0.0; }

struct LaneRegs {
    double pc, ax, sp, bp;
    bool halted;
    int op;
    bool alive;
};

// ---------------------------------------------------------------- step_sel / step_all
template <class M>
__device__ __forceinline__ void step_sel(LaneRegs& L, const int* __restrict__ ops, const double* __restrict__ imms, int n, M& mem) {
    double idx = rhe(L.pc);
    bool in_range = idx >= 0.0 && idx < (double)n;
    if (L.halted || !in_range) {
        L.op = in_range ? ops[(int)idx] : -1;
        L.alive = false;
        L.halted = true;
        return;
    }
    int iu = (int)idx;
    int op = ops[iu];
    double imm = imms[iu];
    L.op = op;
    L.alive = true;
    double pc = L.pc, sp = L.sp, bp = L.bp, ax = L.ax;
    double npc = pc + 1.0, nsp = sp, nbp = bp, nax = ax;
    switch (op) {
    case 0: nax = fpm32(bp + 4.0 * imm); break;
    case 1: nax = fpm32(imm); break;
    case 2: npc = imm; break;
    case 3: nsp = sp - 4.0; npc = imm; mem.write(sp - 4.0, fpm32(pc + 1.0), false); break;
    case 4: npc = ax == 0.0 ? imm : pc + 1.0; break;
    case 5: npc = ax != 0.0 ? imm : pc + 1.0; break;
    case 6: { double e = sp - 4.0; nbp = e; nsp = e - 4.0 * imm; mem.write(sp - 4.0, fpm32(bp), false); } break;
    case 7: nsp = sp + 4.0 * imm; break;
    case 8: nbp = mem.read(bp); npc = mem.read(bp + 4.0); nsp = bp + 8.0; break;
    case 9: nax = fpm32(mem.read(ax)); break;
    case 10: { double b = fpm8(mem.read(ax)); nax = fpm32(b >= 128.0 ? b - 256.0 : b); } break;
    case 11: { nsp = sp + 4.0; double a = mem.read(sp); mem.write(a, fpm32(ax), false); } break;
    case 12: { nsp = sp + 4.0; double a = mem.read(sp); mem.write(a, fpm8(ax), true); } break;
    case 13: nsp = sp - 4.0; mem.write(sp - 4.0, fpm32(ax), false); break;
    case 14: case 15: case 16: {
        nsp = sp + 4.0;
        double o1, o2, o3;
        bitwise_candidates(fpm32(mem.read(sp)), fpm32(ax), &o1, &o2, &o3);
        nax = op == 14 ? o1 : (op == 16 ? o2 : o3);
    } break;
    case 17: case 18: case 19: case 20: case 21: case 22: {
        nsp = sp + 4.0;
        double v = mem.read(sp);
        if (op == 17) nax = b2f(v == ax);
        else if (op == 18) nax = b2f(v != ax);
        else {
            double vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
            double as_ = ax >= 2147483648.0 ? ax - 4294967296.0 : ax;
            nax = op == 19 ? b2f(vs < as_) : op == 20 ? b2f(vs > as_) : op == 21 ? b2f(vs <= as_) : b2f(vs >= as_);
        }
    } break;
    case 23: nsp = sp + 4.0; nax = shl_candidate(fpm32(mem.read(sp)), ax); break;
    case 24: nsp = sp + 4.0; nax = shr_candidate(fpm32(mem.read(sp)), ax); break;
    case 25: nsp = sp + 4.0; nax = fpm32(mem.read(sp) + ax); break;
    case 26: nsp = sp + 4.0; nax = fpm32(mem.read(sp) - ax); break;
    case 27: nsp = sp + 4.0; nax = mul_candidate(fpm32(mem.read(sp)), fpm32(ax)); break;
    case 28: case 29: {
        nsp = sp + 4.0;
        double q, r;
        divmod_candidates(fpm32(mem.read(sp)), fpm32(ax), &q, &r);
        nax = op == 28 ? q : r;
    } break;
    default:
        if (op >= NUM_OPS || op < 0) { npc = 0.0; nsp = 0.0; nbp = 0.0; nax = 0.0; }
    }
    L.pc = npc; L.sp = nsp; L.bp = nbp; L.ax = nax;
    if (op == 38) L.halted = true;
}

// the package's literal evaluation: every candidate + the one-hot commit (port of step_all)
template <class M>
__device__ void step_all(LaneRegs& L, const int* __restrict__ ops, const double* __restrict__ imms, int n_, M& mem) {
    double n = (double)n_;
    double idx = rhe(L.pc);
    bool in_range = idx >= 0.0 && idx < n;
    double safe = idx < 0.0 ? 0.0 : (idx > n - 1.0 ? n - 1.0 : idx);
    int su = (int)safe;
    int op = ops[su];
    double imm = imms[su];
    L.op = in_range ? op : -1;
    double pc0 = L.pc, sp0 = L.sp, bp0 = L.bp, ax0 = L.ax;
    double pc_next = pc0 + 1.0;
    double stk = mem.read(sp0);
    double liv = mem.read(ax0);
    double lev_bp = mem.read(bp0);
    double lev_pc = mem.read(bp0 + 4.0);
    double npc[NUM_OPS], nsp[NUM_OPS], nbp[NUM_OPS], nax[NUM_OPS], wa[NUM_OPS], wv[NUM_OPS], wact[NUM_OPS];
    for (int k = 0; k < NUM_OPS; k++) { npc[k] = pc_next; nsp[k] = sp0; nbp[k] = bp0; nax[k] = ax0; wa[k] = 0.0; wv[k] = 0.0; wact[k] = 0.0; }
    nax[1] = fpm32(imm);
    nax[0] = fpm32(bp0 + 4.0 * imm);
    nsp[13] = sp0 - 4.0; wa[13] = sp0 - 4.0; wv[13] = fpm32(ax0); wact[13] = 1.0;
    nax[9] = fpm8(liv);
    double lcb = fpm8(liv);
    nax[10] = fpm32(lcb >= 128.0 ? lcb - 256.0 : lcb);
    for (int o = 11; o <= 12; o++) { nsp[o] = sp0 + 4.0; wa[o] = stk; wv[o] = fpm8(ax0); wact[o] = 1.0; }
    nsp[25] = sp0 + 4.0; nsp[26] = sp0 + 4.0;
    nax[25] = fpm32(stk + ax0);
    nax[26] = fpm32(stk - ax0);
    for (int o = 17; o <= 22; o++) nsp[o] = sp0 + 4.0;
    double sign = 2147483648.0;
    double vs = stk >= sign ? stk - 2.0 * sign : stk;
    double axs = ax0 >= sign ? ax0 - 2.0 * sign : ax0;
    nax[17] = b2f(stk == ax0); nax[18] = b2f(stk != ax0); nax[19] = b2f(vs < axs);
    nax[20] = b2f(vs > axs); nax[21] = b2f(vs <= axs); nax[22] = b2f(vs >= axs);
    npc[2] = imm;
    npc[4] = ax0 == 0.0 ? imm : pc_next;
    npc[5] = ax0 != 0.0 ? imm : pc_next;
    nsp[3] = sp0 - 4.0; npc[3] = imm; wa[3] = sp0 - 4.0; wv[3] = fpm32(pc0 + 1.0); wact[3] = 1.0;
    double ent_sp = sp0 - 4.0;
    nbp[6] = ent_sp; nsp[6] = ent_sp - 4.0 * imm; wa[6] = sp0 - 4.0; wv[6] = fpm32(bp0); wact[6] = 1.0;
    nsp[7] = sp0 + 4.0 * imm;
    nbp[8] = lev_bp; npc[8] = lev_pc; nsp[8] = bp0 + 8.0;
    for (int o = 14; o <= 29; o++) {
        if ((o >= 17 && o <= 22) || o == 25 || o == 26) continue;
        nsp[o] = sp0 + 4.0;
    }
    double v = fpm32(stk);
    double axm = fpm32(ax0);
    double b0, b1, b2;
    bitwise_candidates(v, axm, &b0, &b1, &b2);
    nax[14] = b0; nax[16] = b1; nax[15] = b2;
    nax[23] = shl_candidate(v, ax0);
    nax[24] = shr_candidate(v, ax0);
    double q, r;
    divmod_candidates(v, axm, &q, &r);
    nax[28] = q; nax[29] = r;
    nax[27] = mul_candidate(v, axm);
    nax[9] = fpm32(liv);
    wv[11] = fpm32(ax0);
    double pc = 0, sp = 0, bp = 0, ax = 0, wad = 0, wvd = 0, wactd = 0;
    for (int k = 0; k < NUM_OPS; k++) {
        double h = op == k ? 1.0 : 0.0;
        pc += h * npc[k]; sp += h * nsp[k]; bp += h * nbp[k]; ax += h * nax[k];
        wad += h * wa[k]; wvd += h * wv[k]; wactd += h * wact[k];
    }
    bool is_halt = op == 38;
    bool alive = !L.halted && in_range;
    L.alive = alive;
    bool is_byte = op == 12;
    if (alive) { L.pc = pc; L.sp = sp; L.bp = bp; L.ax = ax; }
    double act = wactd * (alive ? 1.0 : 0.0);
    if (act > 0.5) mem.write(wad, wvd, is_byte);
    L.halted = L.halted || (is_halt && !L.halted) || !in_range;
}

// ---------------------------------------------------------------- battery memory (word map)
struct BatMem {
    double a[4], w[4];
    bool wrote; double wa, wv; bool wb;
    __device__ double read(double q) {
        double r = rhe(q);
        r = r - T32 * floor(r * INV_T32);
        for (int j = 0; j < 4; j++) if (a[j] >= 0.0 && a[j] == r) return w[j];
        return 0.0;
    }
    __device__ void write(double addr, double val, bool b) { wrote = true; wa = addr; wv = val; wb = b; }
};

// inp: 6 per case (op, imm, pc, ax, sp, bp); words: 8 per case (addr, word) x4
// out: 9 per case (pc, ax, sp, bp, wa, wv, wrote, wbyte, halted)
__global__ void k_battery(const double* inp, const double* words, double* out, const int* ops, const double* imms, int n, int mode_all) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    BatMem m;
    // first match wins in a HashMap insert-overwrite (later keys overwrite): emulate by
    // filling in order and letting the LAST equal key win
    for (int j = 0; j < 4; j++) { m.a[j] = words[8 * b + 2 * j]; m.w[j] = words[8 * b + 2 * j + 1]; }
    for (int j = 0; j < 4; j++) for (int k = j + 1; k < 4; k++) if (m.a[j] >= 0.0 && m.a[j] == m.a[k]) m.w[j] = m.w[k];
    m.wrote = false; m.wa = m.wv = 0; m.wb = false;
    LaneRegs L; L.pc = inp[6 * b + 2]; L.ax = inp[6 * b + 3]; L.sp = inp[6 * b + 4]; L.bp = inp[6 * b + 5];
    L.halted = false; L.op = -1; L.alive = false;
    // each case is its own one-instruction program: ops[b], imms[b] -- but the lane's PC
    // indexes the program, so the battery program is the n-instruction list (as battery.rs)
    if (mode_all) step_all(L, ops, imms, n, m); else step_sel(L, ops, imms, n, m);
    double* o = out + 9 * b;
    o[0] = L.pc; o[1] = L.ax; o[2] = L.sp; o[3] = L.bp;
    o[4] = m.wa; o[5] = m.wv; o[6] = m.wrote ? 1.0 : 0.0; o[7] = m.wb ? 1.0 : 0.0; o[8] = L.halted ? 1.0 : 0.0;
}

__global__ void k_divmod(const double* a, const double* b, double* q, double* r, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    divmod_candidates(a[i], b[i], &q[i], &r[i]);
}

// ---------------------------------------------------------------- verifier lane memory
// own-write table entry (u64): bits 63..36 = word index + 1 (0 = empty), 35..32 = byte mask,
// 31..0 = the 4 bytes (little-endian)
#define ST_OK 0
#define ST_C1 1
#define ST_C4 2
#define ST_C6 3
#define ST_C3MEM 4
#define ST_HOST 5

struct Dev {
    // program
    const int* ops; const double* imms; const uint8_t* pc_ok; int n;
    // base memory
    uint8_t* base; uint64_t flat_len;
    // overlay (claimed deltas of the batch's earlier segments)
    uint32_t* obits;     // 1 bit per 4-byte word: some byte of the word has an overlay entry
    uint32_t* okeys;     // hash: byte address (0xFFFFFFFF empty)
    uint32_t* oidx;      // hash: index into ouniq
    uint32_t omask;
    uint32_t* ouniq;     // unique addresses (sorted)
    uint32_t* ooff;      // offsets into oent, nuniq+1
    uint32_t* oent;      // (seg << 8) | val, stable sorted by (addr, seg, order)
    // own-write tables
    unsigned long long* tab; uint16_t* used; uint32_t tbits; uint32_t tcap;
};

__device__ __forceinline__ uint32_t ohash(uint32_t a, uint32_t mask) {
    uint32_t h = a * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return h & mask;
}

struct LaneMemG {
    const Dev* D;
    unsigned long long* tab; uint16_t* used; uint32_t nused; uint32_t tmask, tcap;
    uint32_t seg;
    bool bad, host;

    __device__ __forceinline__ uint32_t hslot(uint32_t w) const { return (w * 2654435761u) >> (32 - __popc(tmask)); }
    // view of byte a before segment `lim` (base (+) claimed deltas of segments < lim)
    __device__ uint8_t view(uint32_t a, uint32_t lim) const {
        uint32_t w = a >> 2;
        if (D->obits[w >> 5] & (1u << (w & 31))) {
            uint32_t h = ohash(a, D->omask);
            while (true) {
                uint32_t k = D->okeys[h];
                if (k == 0xFFFFFFFFu) break;
                if (k == a) {
                    uint32_t u = D->oidx[h];
                    uint32_t lo = D->ooff[u], hi = D->ooff[u + 1];
                    // last entry with seg < lim
                    uint32_t L = lo, R = hi;  // find first entry with seg >= lim
                    while (L < R) { uint32_t m = (L + R) >> 1; if ((D->oent[m] >> 8) < lim) L = m + 1; else R = m; }
                    if (L > lo) return (uint8_t)(D->oent[L - 1] & 0xff);
                    break;
                }
                h = (h + 1) & D->omask;
            }
        }
        return D->base[a];
    }
    __device__ __forceinline__ int find(uint32_t w) const {
        uint32_t h = hslot(w);
        unsigned long long key = (unsigned long long)(w + 1);
        while (true) {
            unsigned long long e = tab[h];
            unsigned long long k = e >> 36;
            if (k == 0) return -1 - (int)h;  // empty slot (negative-encoded)
            if (k == key) return (int)h;
            h = (h + 1) & tmask;
        }
    }
    __device__ __forceinline__ uint8_t cur(uint32_t a) const {
        int s = find(a >> 2);
        if (s >= 0) {
            unsigned long long e = tab[s];
            uint32_t bi = a & 3;
            if ((e >> (32 + bi)) & 1) return (uint8_t)((e >> (8 * bi)) & 0xff);
        }
        return view(a, seg);
    }
    __device__ __forceinline__ void setb(uint32_t a, uint8_t v) {
        uint32_t w = a >> 2;
        int s = find(w);
        unsigned long long e;
        if (s < 0) {
            if (nused >= tcap) { host = true; return; }
            s = -1 - s;
            used[nused++] = (uint16_t)s;
            e = (unsigned long long)(w + 1) << 36;
        } else e = tab[s];
        uint32_t bi = a & 3;
        e &= ~(0xffull << (8 * bi));
        e |= ((unsigned long long)v) << (8 * bi);
        e |= 1ull << (32 + bi);
        tab[s] = e;
    }
    __device__ __forceinline__ double word_at(uint32_t a) {
        if ((uint64_t)a + 4 > D->flat_len) { host = true; return 0.0; }
        if ((a & 3) == 0) {
            uint32_t w = a >> 2;
            int s = find(w);
            if (s >= 0) {
                unsigned long long e = tab[s];
                if (((e >> 32) & 0xf) == 0xf) return (double)(uint32_t)(e & 0xffffffffu);
            } else if (!(D->obits[w >> 5] & (1u << (w & 31)))) {
                return (double)*(const uint32_t*)(D->base + a);
            }
        }
        uint32_t v = (uint32_t)cur(a) | ((uint32_t)cur(a + 1) << 8) | ((uint32_t)cur(a + 2) << 16) | ((uint32_t)cur(a + 3) << 24);
        return (double)v;
    }
    __device__ __forceinline__ uint32_t to_idx(double x) const { return isnan(x) ? 0u : (uint32_t)x; }
    __device__ double read(double q) {
        double a = is_u32(q) ? q : u32i(rhe(q));
        return word_at(to_idx(a));
    }
    __device__ void write(double addr, double val, bool is_byte) {
        double a = is_u32(addr) ? addr : u32i(rhe(addr));
        double v = is_u32(val) ? val : u32i(rhe(val));
        if (a > HI_OK) bad = true;
        uint32_t ai = to_idx(a), vi = to_idx(v);
        if (is_byte) {
            if ((uint64_t)ai + 1 > D->flat_len) { host = true; return; }
            setb(ai, (uint8_t)vi);
            return;
        }
        if ((uint64_t)ai + 4 > D->flat_len) { host = true; return; }
        setb(ai, (uint8_t)vi); setb(ai + 1, (uint8_t)(vi >> 8)); setb(ai + 2, (uint8_t)(vi >> 16)); setb(ai + 3, (uint8_t)(vi >> 24));
    }
    // IoMem::load_word (verifier LaneMem): a = u32i(rhe(addr)), bad if a > HI_OK
    __device__ double load_word(double addr) {
        double a = u32i(rhe(addr));
        if (a > HI_OK) bad = true;
        return word_at(to_idx(a));
    }
};

__device__ __forceinline__ bool dom(double x) { return is_u32(x) && x <= HI_OK; }
__device__ __forceinline__ bool pop_op(int o) { return (o >= 14 && o <= 29) || o == 11 || o == 12; }
__device__ __forceinline__ bool is_io_op(int o) { return o == 30 || o == 31 || o == 32 || o == 33 || o == 40 || o == 41 || o == 64 || o == 65; }

struct LaneIn {
    double seed[4];
    unsigned long long st_off;  // step index of the segment's first proposal in the batch states
    uint32_t len;
    uint32_t d_lo, d_hi;        // the segment's claimed delta entries in the batch d arrays
    uint32_t pad;
};
struct LaneOut {
    int status;
    uint32_t fail_t;            // step (relative) of the first failed check / NEED_HOST
    uint32_t nput;              // PUTCHAR bytes recorded
    uint32_t put_off;           // their offset in the compacted PUTCHAR arrays
    int last_op;
    int halted;
};

__global__ void k_verify(Dev D, const LaneIn* __restrict__ lin, LaneOut* __restrict__ lout, const uint32_t* __restrict__ states,
                         const uint32_t* __restrict__ d_addr, const uint8_t* __restrict__ d_val, uint32_t* put_t, uint8_t* put_b,
                         uint32_t put_cap, uint32_t* cput_t, uint8_t* cput_b, uint32_t* cput_n, int nlanes, int use_all) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nlanes) return;
    LaneIn in = lin[i];
    LaneMemG M;
    M.D = &D;
    M.tab = D.tab + ((size_t)i << D.tbits);
    M.used = D.used + ((size_t)i << D.tbits);
    M.nused = 0; M.tmask = (1u << D.tbits) - 1; M.tcap = D.tcap; M.seg = (uint32_t)i; M.bad = false; M.host = false;
    LaneRegs L; L.pc = in.seed[0]; L.ax = in.seed[1]; L.sp = in.seed[2]; L.bp = in.seed[3]; L.halted = false; L.op = -1; L.alive = false;
    const double n = (double)D.n;
    const uint32_t* stp = states + 4ull * in.st_off;
    int status = ST_OK;
    uint32_t fail_t = in.len;
    uint32_t nput = 0;
    for (uint32_t t = 0; t < in.len; t++) {
        double ppc = L.pc, pax = L.ax, psp = L.sp, pbp = L.bp;
        bool pre_halted = L.halted;
        M.bad = false;
        if (use_all) step_all(L, D.ops, D.imms, D.n, M); else step_sel(L, D.ops, D.imms, D.n, M);
        if (M.host) { status = ST_HOST; fail_t = t; break; }
        int op = L.op;
        bool bad = M.bad;
        if (op >= 0 && is_io_op(op) && !pre_halted && L.alive) {
            if (op != 65) { status = ST_HOST; fail_t = t; break; }
            // PUTCHAR (io.rs dispatch_inner): argc = u32i(imms[rhe(ppc)]), sp = rhe(psp)
            double argc = u32i(D.imms[(int)rhe(ppc)]);
            double sp = rhe(psp);
            M.bad = false;
            double a0 = M.load_word(sp + 8.0 * (argc - 1.0 - 0.0));
            if (M.host) { status = ST_HOST; fail_t = t; break; }
            if (M.bad) bad = true;
            if (nput >= put_cap) { status = ST_HOST; fail_t = t; break; }
            put_t[(size_t)i * put_cap + nput] = t;
            put_b[(size_t)i * put_cap + nput] = (uint8_t)((uint32_t)a0 & 0xff);
            nput++;
            L.ax = a0; L.sp = sp; L.pc = ppc + 1.0; L.bp = pbp;
        }
        bool inr = ppc >= 0.0 && ppc < n && floor(ppc + 0.5) == ppc;
        bool c4 = inr && D.pc_ok[(int)ppc] == 1;
        int opc = inr ? D.ops[(int)ppc] : -1;
        double pc = L.pc, ax = L.ax, sp = L.sp, bp = L.bp;
        bool c6 = is_u32(pc) && is_u32(ax) && is_u32(sp) && is_u32(bp) && sp <= HI_OK && bp <= HI_OK;
        if (opc >= 0) {
            if (opc < 64 && pop_op(opc) && !dom(psp)) c6 = false;
            else if ((opc == 9 || opc == 10) && !dom(pax)) c6 = false;
            else if (opc == 8 && !(dom(pbp) && dom(pbp + 4.0))) c6 = false;
        }
        if (bad) c6 = false;
        uint4 s = *(const uint4*)(stp + 4ull * t);
        bool c1 = pc == (double)s.x && ax == (double)s.y && sp == (double)s.z && bp == (double)s.w;
        if (!(c1 && c4 && c6)) {
            status = !c4 ? ST_C4 : (!c6 ? ST_C6 : ST_C1);
            fail_t = t;
            break;
        }
    }
    if (status == ST_OK) {
        // C3 memory, (a): every claimed entry of D_i equals the lane's end byte
        for (uint32_t k = in.d_lo; k < in.d_hi; k++) {
            uint32_t a = d_addr[k];
            if ((uint64_t)a >= D.flat_len) { status = ST_HOST; break; }
            if (M.cur(a) != d_val[k]) { status = ST_C3MEM; break; }
        }
        // (b): every byte the lane wrote equals base (+) D_0..D_i at that byte (== D_i's value
        // if claimed, else the pre-segment value)
        if (status == ST_OK) {
            for (uint32_t j = 0; j < M.nused && status == ST_OK; j++) {
                unsigned long long e = M.tab[M.used[j]];
                uint32_t w = (uint32_t)(e >> 36) - 1;
                for (uint32_t bi = 0; bi < 4; bi++) {
                    if (!((e >> (32 + bi)) & 1)) continue;
                    uint8_t own = (uint8_t)((e >> (8 * bi)) & 0xff);
                    if (own != M.view(4 * w + bi, (uint32_t)i + 1)) { status = ST_C3MEM; break; }
                }
            }
        }
    }
    for (uint32_t j = 0; j < M.nused; j++) M.tab[M.used[j]] = 0ull;
    uint32_t off = 0;
    if (nput > 0) {
        off = atomicAdd(cput_n, nput);
        for (uint32_t j = 0; j < nput; j++) {
            cput_t[off + j] = put_t[(size_t)i * put_cap + j];
            cput_b[off + j] = put_b[(size_t)i * put_cap + j];
        }
    }
    LaneOut o;
    o.status = status; o.fail_t = fail_t; o.nput = nput; o.put_off = off; o.last_op = L.op; o.halted = L.halted ? 1 : 0;
    lout[i] = o;
}

// ---------------------------------------------------------------- overlay build / teardown
__global__ void k_ovl_keys(const LaneIn* lin, int nlanes, const uint32_t* d_addr, const uint8_t* d_val, uint64_t flat_len, uint32_t* keys, uint32_t* vals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nlanes) return;
    LaneIn in = lin[i];
    for (uint32_t k = in.d_lo; k < in.d_hi; k++) {
        uint32_t a = d_addr[k];
        keys[k] = ((uint64_t)a < flat_len) ? a : 0xFFFFFFFFu;
        vals[k] = ((uint32_t)i << 8) | d_val[k];
    }
}
__global__ void k_ovl_insert(Dev D, const uint32_t* uniq, const int* nuniq_p) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int nu = *nuniq_p;
    if (u >= nu) return;
    uint32_t a = uniq[u];
    if (a == 0xFFFFFFFFu) return;
    uint32_t w = a >> 2;
    atomicOr(&D.obits[w >> 5], 1u << (w & 31));
    uint32_t h = ohash(a, D.omask);
    while (true) {
        uint32_t prev = atomicCAS(&D.okeys[h], 0xFFFFFFFFu, a);
        if (prev == 0xFFFFFFFFu) { D.oidx[h] = (uint32_t)u; return; }
        h = (h + 1) & D.omask;
    }
}
// after the verify kernel: base <- base (+) composed deltas (last writer), and clear the overlay
__global__ void k_ovl_apply_clear(Dev D, const uint32_t* uniq, const int* nuniq_p) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int nu = *nuniq_p;
    if (u >= nu) return;
    uint32_t a = uniq[u];
    if (a == 0xFFFFFFFFu) return;
    uint32_t last = D.oent[D.ooff[u + 1] - 1];
    D.base[a] = (uint8_t)(last & 0xff);
    uint32_t w = a >> 2;
    D.obits[w >> 5] = 0u;  // the whole bitmap word: every set bit in it belongs to some uniq address, all cleared here
}
__global__ void k_fill_u32(uint32_t* p, uint32_t v, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}
__global__ void k_offsets_fix(uint32_t* off, const int* nuniq_p, uint32_t total) {
    // off[0..nu) = exclusive scan of counts; off[nu] = total
    off[*nuniq_p] = total;
}
__global__ void k_scatter(uint8_t* base, const uint32_t* a, const uint8_t* v, int n, uint64_t flat_len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (uint64_t)a[i] < flat_len) base[a[i]] = v[i];
}

// ---------------------------------------------------------------- host API
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)

struct Slot {
    LaneIn* lin; LaneOut* lout; uint32_t* states; uint32_t* d_addr; uint8_t* d_val;
    uint32_t* cput_t; uint8_t* cput_b; uint32_t* cput_n;
    cudaEvent_t copied, start, done;
    int used;
};
struct Ctx {
    Dev D;
    int max_lanes; unsigned long long max_steps_batch; uint32_t max_d;
    cudaStream_t st, cp;           // compute stream, copy stream
    Slot slot[2];
    uint32_t* put_t; uint8_t* put_b; uint32_t put_cap;   // per-lane PUTCHAR scratch (compute stream only)
    // overlay build scratch (compute stream only)
    uint32_t *k_in, *v_in, *k_out, *counts; int* nuniq;
    void* cub_tmp; size_t cub_tmp_bytes;
    uint32_t ohash_size;
};
static Ctx C;

extern "C" int gv_device_info(char* buf, int len) {
    int dev = 0; cudaGetDevice(&dev);
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
    snprintf(buf, len, "{\"device\":%d,\"name\":\"%s\",\"sms\":%d,\"ccMajor\":%d,\"ccMinor\":%d,\"globalMemGB\":%.2f}", dev, p.name, p.multiProcessorCount, p.major, p.minor, p.totalGlobalMem / 1e9);
    return 0;
}

extern "C" int gv_mem_free(unsigned long long* free_b, unsigned long long* total_b) {
    size_t f, t; CK(cudaMemGetInfo(&f, &t)); *free_b = f; *total_b = t; return 0;
}

extern "C" int gv_set_device(int d) { CK(cudaSetDevice(d)); return 0; }

static int upload_consts() {
    double p2[64], p16[8], ip2[64], ip16[8];
    double v = 1.0; for (int i = 0; i < 64; i++) { p2[i] = v; v *= 2.0; }
    v = 1.0; for (int i = 0; i < 8; i++) { p16[i] = v; v *= 16.0; }
    for (int i = 0; i < 64; i++) ip2[i] = 1.0 / p2[i];   // exact: powers of two
    for (int i = 0; i < 8; i++) ip16[i] = 1.0 / p16[i];
    CK(cudaMemcpyToSymbol(POW2, p2, sizeof p2)); CK(cudaMemcpyToSymbol(POW16, p16, sizeof p16));
    CK(cudaMemcpyToSymbol(INV_POW2, ip2, sizeof ip2)); CK(cudaMemcpyToSymbol(INV_POW16, ip16, sizeof ip16));
    return 0;
}

// battery: n cases; mode_all 0/1; writes out (9n doubles)
extern "C" int gv_battery(const double* inp, const double* words, double* out, int n, int mode_all) {
    if (upload_consts()) return -1;
    int* ops; double* imms; double *dinp, *dw, *dout;
    int* hops = (int*)malloc(sizeof(int) * n); double* himm = (double*)malloc(sizeof(double) * n);
    for (int b = 0; b < n; b++) { hops[b] = (int)inp[6 * b]; himm[b] = inp[6 * b + 1]; }
    CK(cudaMalloc(&ops, sizeof(int) * n)); CK(cudaMalloc(&imms, sizeof(double) * n));
    CK(cudaMalloc(&dinp, sizeof(double) * 6 * n)); CK(cudaMalloc(&dw, sizeof(double) * 8 * n)); CK(cudaMalloc(&dout, sizeof(double) * 9 * n));
    CK(cudaMemcpy(ops, hops, sizeof(int) * n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(imms, himm, sizeof(double) * n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dinp, inp, sizeof(double) * 6 * n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, words, sizeof(double) * 8 * n, cudaMemcpyHostToDevice));
    k_battery<<<(n + 127) / 128, 128>>>(dinp, dw, dout, ops, imms, n, mode_all);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out, dout, sizeof(double) * 9 * n, cudaMemcpyDeviceToHost));
    cudaFree(ops); cudaFree(imms); cudaFree(dinp); cudaFree(dw); cudaFree(dout); free(hops); free(himm);
    return 0;
}

extern "C" int gv_divmod(const double* a, const double* b, double* q, double* r, int n) {
    if (upload_consts()) return -1;
    double *da, *db, *dq, *dr;
    CK(cudaMalloc(&da, 8ull * n)); CK(cudaMalloc(&db, 8ull * n)); CK(cudaMalloc(&dq, 8ull * n)); CK(cudaMalloc(&dr, 8ull * n));
    CK(cudaMemcpy(da, a, 8ull * n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, b, 8ull * n, cudaMemcpyHostToDevice));
    k_divmod<<<(n + 255) / 256, 256>>>(da, db, dq, dr, n);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(q, dq, 8ull * n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r, dr, 8ull * n, cudaMemcpyDeviceToHost));
    cudaFree(da); cudaFree(db); cudaFree(dq); cudaFree(dr);
    return 0;
}

// verifier context: program, pc_ok table, the boot memory (flat), capacities
extern "C" int gv_init(const int* ops, const double* imms, const uint8_t* pc_ok, int n, const uint8_t* flat, unsigned long long flat_len,
                       int max_lanes, unsigned long long max_steps_batch, unsigned int max_d, int tbits, unsigned int tcap, unsigned int put_cap) {
    if (upload_consts()) return -1;
    if (flat_len >= (1ull << 30)) { fprintf(stderr, "flat too large\n"); return -1; }
    memset(&C, 0, sizeof C);
    Dev& D = C.D;
    D.n = n; D.flat_len = flat_len;
    CK(cudaMalloc(&D.ops, sizeof(int) * n)); CK(cudaMemcpy((void*)D.ops, ops, sizeof(int) * n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&D.imms, sizeof(double) * n)); CK(cudaMemcpy((void*)D.imms, imms, sizeof(double) * n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&D.pc_ok, n)); CK(cudaMemcpy((void*)D.pc_ok, pc_ok, n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&D.base, flat_len + 16)); CK(cudaMemcpy(D.base, flat, flat_len, cudaMemcpyHostToDevice));
    size_t nwords = flat_len / 4 + 2;
    size_t bitwords = nwords / 32 + 2;
    CK(cudaMalloc(&D.obits, 4 * bitwords)); CK(cudaMemset(D.obits, 0, 4 * bitwords));
    uint32_t hs = 1; while (hs < 2 * max_d + 64) hs <<= 1;
    C.ohash_size = hs; D.omask = hs - 1;
    CK(cudaMalloc(&D.okeys, 4ull * hs)); CK(cudaMemset(D.okeys, 0xFF, 4ull * hs));
    CK(cudaMalloc(&D.oidx, 4ull * hs));
    CK(cudaMalloc(&D.ouniq, 4ull * (max_d + 1))); CK(cudaMalloc(&D.ooff, 4ull * (max_d + 2))); CK(cudaMalloc(&D.oent, 4ull * (max_d + 1)));
    D.tbits = tbits; D.tcap = tcap;
    CK(cudaMalloc(&D.tab, 8ull * max_lanes << tbits)); CK(cudaMemset(D.tab, 0, 8ull * max_lanes << tbits));
    CK(cudaMalloc(&D.used, 2ull * max_lanes << tbits));
    C.max_lanes = max_lanes; C.max_steps_batch = max_steps_batch; C.max_d = max_d; C.put_cap = put_cap;
    CK(cudaMalloc(&C.put_t, 4ull * max_lanes * put_cap)); CK(cudaMalloc(&C.put_b, 1ull * max_lanes * put_cap));
    for (int s = 0; s < 2; s++) {
        Slot& S = C.slot[s];
        CK(cudaMalloc(&S.lin, sizeof(LaneIn) * max_lanes)); CK(cudaMalloc(&S.lout, sizeof(LaneOut) * max_lanes));
        CK(cudaMalloc(&S.states, 16ull * max_steps_batch));
        CK(cudaMalloc(&S.d_addr, 4ull * (max_d + 1))); CK(cudaMalloc(&S.d_val, max_d + 1));
        CK(cudaMalloc(&S.cput_t, 4ull * max_steps_batch)); CK(cudaMalloc(&S.cput_b, 1ull * max_steps_batch)); CK(cudaMalloc(&S.cput_n, 4));
        CK(cudaEventCreate(&S.copied)); CK(cudaEventCreate(&S.start)); CK(cudaEventCreate(&S.done));
        S.used = 0;
    }
    CK(cudaMalloc(&C.k_in, 4ull * (max_d + 1))); CK(cudaMalloc(&C.v_in, 4ull * (max_d + 1)));
    CK(cudaMalloc(&C.k_out, 4ull * (max_d + 1)));
    CK(cudaMalloc(&C.counts, 4ull * (max_d + 1))); CK(cudaMalloc(&C.nuniq, sizeof(int)));
    size_t t1 = 0, t2 = 0, t3 = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, t1, C.k_in, C.k_out, C.v_in, D.oent, (int)max_d + 1, 0, 32);
    cub::DeviceRunLengthEncode::Encode(nullptr, t2, C.k_out, D.ouniq, C.counts, C.nuniq, (int)max_d + 1);
    cub::DeviceScan::ExclusiveSum(nullptr, t3, C.counts, D.ooff, (int)max_d + 1);
    C.cub_tmp_bytes = t1 > t2 ? t1 : t2; if (t3 > C.cub_tmp_bytes) C.cub_tmp_bytes = t3;
    CK(cudaMalloc(&C.cub_tmp, C.cub_tmp_bytes));
    CK(cudaStreamCreateWithFlags(&C.st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&C.cp, cudaStreamNonBlocking));
    CK(cudaDeviceSynchronize());
    return 0;
}

// read back base bytes (tests / cross-checks against the host memory)
extern "C" int gv_read_base(unsigned long long a, unsigned long long n, uint8_t* out) {
    CK(cudaStreamSynchronize(C.st));
    CK(cudaMemcpy(out, C.D.base + a, n, cudaMemcpyDeviceToHost)); return 0;
}

// start filling slot s: the copy stream waits until the slot's previous batch is done
extern "C" int gv_slot_begin(int s) {
    if (C.slot[s].used) CK(cudaStreamWaitEvent(C.cp, C.slot[s].done, 0));
    return 0;
}
// enqueue a host->device copy into slot s: kind 0 lanes (LaneIn), 1 states (u32), 2 d_addr (u32), 3 d_val (u8);
// off and bytes in bytes.  The host buffer must stay valid until gv_slot_copied(s) / gv_wait(s).
extern "C" int gv_stage(int s, int kind, unsigned long long off, const void* src, unsigned long long bytes) {
    Slot& S = C.slot[s];
    char* dst = kind == 0 ? (char*)S.lin : kind == 1 ? (char*)S.states : kind == 2 ? (char*)S.d_addr : (char*)S.d_val;
    unsigned long long cap = kind == 0 ? sizeof(LaneIn) * (unsigned long long)C.max_lanes : kind == 1 ? 16ull * C.max_steps_batch : kind == 2 ? 4ull * (C.max_d + 1) : (C.max_d + 1);
    if (off + bytes > cap) { fprintf(stderr, "gv_stage overflow kind %d\n", kind); return -1; }
    if (bytes) CK(cudaMemcpyAsync(dst + off, src, bytes, cudaMemcpyHostToDevice, C.cp));
    return 0;
}
// wait until the staged copies of slot s have completed (host buffers reusable)
extern "C" int gv_slot_copied(int s) { CK(cudaEventSynchronize(C.slot[s].copied)); return 0; }

// enqueue the batch of slot s on the compute stream (after its copies)
extern "C" int gv_launch(int s, int nlanes, unsigned long long nsteps, unsigned int nd, int use_all, int block) {
    if (nlanes > C.max_lanes || nsteps > C.max_steps_batch || nd > C.max_d) { fprintf(stderr, "batch too large\n"); return -1; }
    Slot& S = C.slot[s];
    cudaStream_t st = C.st;
    CK(cudaEventRecord(S.copied, C.cp));
    CK(cudaStreamWaitEvent(st, S.copied, 0));
    CK(cudaEventRecord(S.start, st));
    Dev D = C.D;
    int nd1 = (int)nd;
    if (nd > 0) {
        k_ovl_keys<<<(nlanes + 127) / 128, 128, 0, st>>>(S.lin, nlanes, S.d_addr, S.d_val, D.flat_len, C.k_in, C.v_in);
        size_t tb = C.cub_tmp_bytes;
        CK(cub::DeviceRadixSort::SortPairs(C.cub_tmp, tb, C.k_in, C.k_out, C.v_in, D.oent, nd1, 0, 32, st));
        tb = C.cub_tmp_bytes;
        CK(cub::DeviceRunLengthEncode::Encode(C.cub_tmp, tb, C.k_out, D.ouniq, C.counts, C.nuniq, nd1, st));
        tb = C.cub_tmp_bytes;
        CK(cub::DeviceScan::ExclusiveSum(C.cub_tmp, tb, C.counts, D.ooff, nd1, st));
        k_offsets_fix<<<1, 1, 0, st>>>(D.ooff, C.nuniq, nd);
        k_ovl_insert<<<(nd1 + 255) / 256, 256, 0, st>>>(D, D.ouniq, C.nuniq);
    }
    CK(cudaMemsetAsync(S.cput_n, 0, 4, st));
    k_verify<<<(nlanes + block - 1) / block, block, 0, st>>>(D, S.lin, S.lout, S.states, S.d_addr, S.d_val, C.put_t, C.put_b, C.put_cap,
                                                            S.cput_t, S.cput_b, S.cput_n, nlanes, use_all);
    CK(cudaGetLastError());
    if (nd > 0) {
        // base <- base (+) the batch's claimed deltas (last writer); clear the overlay
        k_ovl_apply_clear<<<(nd1 + 255) / 256, 256, 0, st>>>(D, D.ouniq, C.nuniq);
        k_fill_u32<<<(C.ohash_size + 255) / 256, 256, 0, st>>>(D.okeys, 0xFFFFFFFFu, C.ohash_size);
    }
    CK(cudaEventRecord(S.done, st));
    S.used = 1;
    return 0;
}

// wait for slot s; copy back lane results and the compacted PUTCHAR records (lane i's are at
// [put_off, put_off + nput)); *ms = GPU time of the batch (start..done on the compute stream)
extern "C" int gv_wait(int s, void* lout, int nlanes, uint32_t* put_t, uint8_t* put_b, unsigned int* nput_total, float* ms) {
    Slot& S = C.slot[s];
    CK(cudaEventSynchronize(S.done));
    CK(cudaMemcpy(lout, S.lout, sizeof(LaneOut) * nlanes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nput_total, S.cput_n, 4, cudaMemcpyDeviceToHost));
    if (*nput_total > 0) {
        CK(cudaMemcpy(put_t, S.cput_t, 4ull * *nput_total, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(put_b, S.cput_b, *nput_total, cudaMemcpyDeviceToHost));
    }
    CK(cudaEventElapsedTime(ms, S.start, S.done));
    return 0;
}

extern "C" int gv_host_register(void* p, unsigned long long bytes) { CK(cudaHostRegister(p, bytes, cudaHostRegisterDefault)); return 0; }
extern "C" int gv_host_unregister(void* p) { CK(cudaHostUnregister(p)); return 0; }
