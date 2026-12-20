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
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#ifndef KV_MINB
#define KV_MINB 1
#endif
#define NUM_OPS 40
#define NUM_OPS_MX 82
#define T32 4294967296.0
#define INV_T32 (1.0 / 4294967296.0)
#define HI_OK (4294967295.0 - 8.0)

// ---------------------------------------------------------------- scalar helpers
// fmod(y, 2^k) for INTEGRAL 0 <= y < 2^53 (the only operands it gets below): y - 2^k floor(y 2^-k)
// is exact (every product is a power-of-two scaling of an integer < 2^53, floor of an exactly
// representable value, and an exact integer subtraction), so it equals fmod bit for bit.  CUDA's
// fmod is a software loop; on a warp it serializes whole steps.
__device__ __forceinline__ double fmod_p2(double y, double m, double inv_m) { return y - m * floor(y * inv_m); }
// rhe tie: fmod(f, 2) == 0 for f = floor(x).  f - 2 floor(f/2) is 0 exactly when fmod(f, 2) is 0
// (both are exact for |f| < 2^53; for |f| >= 2^53 both are 0; inf/NaN give NaN in both).
__device__ __noinline__ double rhe_tie(double f) { return (f - 2.0 * floor(f * 0.5) == 0.0) ? f : f + 1.0; }
// integrality / range PREDICATES from the IEEE-754 bit pattern (integer ops; the same truth value as
// the fp64 formulas for every double, incl. +-0, subnormals, inf, NaN).  Values are untouched.
__device__ __forceinline__ bool is_integral_bits(double x) {   // floor(x) == x, NaN excluded
    unsigned long long b = (unsigned long long)__double_as_longlong(x);
    int e = (int)((b >> 52) & 0x7ff) - 1023;
    if ((b << 1) == 0) return true;               // +-0
    if (e < 0) return false;                      // 0 < |x| < 1 (and subnormals)
    if (e >= 52) return e != 1024 || (b << 12) == 0;  // large integers; inf yes, NaN no
    return (b << (12 + e)) == 0;
}
__device__ __forceinline__ double rhe(double x) {
    if (is_integral_bits(x)) return x;            // floor(x) == x bit for bit; d = 0 < 0.5
    double f = floor(x);
    double d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1.0;
    return rhe_tie(f);
}
__device__ __forceinline__ double u32i(double v) { return v - T32 * floor(v * INV_T32); }
// x >= 0 && x < 2^32 && x == trunc(x), from the bits (-0 included, NaN excluded)
__device__ __forceinline__ bool is_u32(double x) {
    unsigned long long b = (unsigned long long)__double_as_longlong(x);
    if ((b << 1) == 0) return true;
    if (b >> 63) return false;
    int e = (int)(b >> 52) - 1023;
    if (e < 0 || e > 31) return false;
    return (b << (12 + e)) == 0;
}
// the u32 value of an is_u32 double (exact)
__device__ __forceinline__ uint32_t u32_of(double x) {
    unsigned long long b = (unsigned long long)__double_as_longlong(x);
    if ((b << 1) == 0) return 0u;
    int e = (int)(b >> 52) - 1023;
    unsigned long long m = (b & ((1ull << 52) - 1)) | (1ull << 52);
    return (uint32_t)(m >> (52 - e));
}
__device__ __noinline__ double fpm32_slow(double x) { return x - T32 * floor(x * INV_T32); }
__device__ __forceinline__ double fpm32(double x) {
    if (is_u32(x) && x != 0.0) return x;
    return fpm32_slow(x);
}
__device__ __forceinline__ double fpm8(double x) { return x - 256.0 * floor(x * (1.0 / 256.0)); }
__device__ __forceinline__ double silu(double x) { return x / (1.0 + exp(-x)); }
__global__ void k_silu(double* o) { const double S = 1.0e6; o[0] = silu(S * 0.0); o[1] = silu(S * 1.0); }

#ifdef GV_COUNT
__device__ unsigned long long g_cnt[8];
__device__ unsigned long long g_opcyc[64], g_opn[64];  // steps, view calls (overlay), bsearch iters, own probes, hash probes, base word reads
#define CNT(i, v) atomicAdd(&g_cnt[i], (unsigned long long)(v))
#else
#define CNT(i, v)
#endif
__constant__ double POW2[64];
__constant__ double POW16[8];
__constant__ double INV_POW2[64];
__constant__ double INV_POW16[8];
__constant__ double SILU01[2];
__constant__ int cMX;   // LLMVM_MX=1: the mx machine (c4_min/mx/machine.py)
__constant__ double cSlot = 8.0;  // syscall argument spacing: 8 (padded translation), 4 (compact, LLMVM_DOOM_COMPACT=1)
__constant__ int cC1P;  // rule C1' (segment-granular; opt-in): no per-step proposals; states[st_off] = the lane's claimed end state

__device__ __noinline__ double reciprocal_logsink(double b) {
    double m = u32i(rhe(b) - 1.0);
    double mx = -INFINITY;
    double logv[8];
    for (int j = 0; j < 8; j++) {
        double d = fmod_p2(floor(m * INV_POW16[j]), 16.0, 1.0 / 16.0);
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

__device__ __noinline__ void divmod_candidates(double v, double d, double* qo, double* ro) {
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

__device__ __noinline__ double mul_candidate(double v, double d) {
    double ai = u32i(rhe(fpm32(v)));
    double bi = u32i(rhe(fpm32(d)));
    double al = fmod_p2(ai, 65536.0, 1.0 / 65536.0);
    double ah = fmod_p2(floor(ai * (1.0 / 65536.0)), 65536.0, 1.0 / 65536.0);
    double bl = fmod_p2(bi, 65536.0, 1.0 / 65536.0);
    double bh = fmod_p2(floor(bi * (1.0 / 65536.0)), 65536.0, 1.0 / 65536.0);
    double pll = al * bl;
    double plh = al * bh;
    double phl = ah * bl;
    double low = pll + (plh + phl) * 65536.0;
    return fpm32(u32i(rhe(low)));
}

__device__ __noinline__ void bitwise_candidates(double v, double d, double* o_or, double* o_and, double* o_xor) {
    double ai = u32i(rhe(fpm32(v)));
    double bi = u32i(rhe(fpm32(d)));
    const double S = 1.0e6;
    // silu(S*0), silu(S*1): the same expressions, evaluated once on this device at init (k_silu)
    double s0 = SILU01[0];
    double s1 = SILU01[1];
    double sor = 0.0, sand = 0.0, sxor = 0.0;
    for (int i = 0; i < 32; i++) {
        double ab = fmod_p2(floor(ai * INV_POW2[i]), 2.0, 0.5);
        double bb = fmod_p2(floor(bi * INV_POW2[i]), 2.0, 0.5);
        double prod = ((ab == 1.0 ? s1 : s0) * bb) / S;
        sor += ((1.0 * ab + 1.0 * bb) + -1.0 * prod) * POW2[i];
        sand += ((0.0 * ab + 0.0 * bb) + 1.0 * prod) * POW2[i];
        sxor += ((1.0 * ab + 1.0 * bb) + -2.0 * prod) * POW2[i];
    }
    *o_or = fpm32(sor);
    *o_and = fpm32(sand);
    *o_xor = fpm32(sxor);
}

__device__ __noinline__ double pow2_slow(double e) { return pow(2.0, e); }
__device__ __forceinline__ double pow2c(double n) {
    double e = n > 32.0 ? 32.0 : n;
    if (e >= 0.0 && e == floor(e)) return POW2[(int)e];
    return pow2_slow(e);
}
__device__ __noinline__ double shl_candidate(double v, double n) { return fpm32(v * pow2c(n)); }
__device__ __noinline__ double shr_candidate(double v, double n) {
    double vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
    return fpm32(floor(vs / pow2c(n)));
}
__device__ __forceinline__ double b2f(bool b) { return b ? 1.0 : 0.0; }
// the mx OPI/OPL ALU: op o (14..29) on the operand pair (v, x), as MxFp64VM._alu / fp64.rs alu_all
__device__ __noinline__ double alu_one(int o, double v, double x) {
    if (o == 25) return fpm32(v + x);
    if (o == 26) return fpm32(v - x);
    if (o >= 17 && o <= 22) {
        if (o == 17) return b2f(v == x);
        if (o == 18) return b2f(v != x);
        double vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
        double xs = x >= 2147483648.0 ? x - 4294967296.0 : x;
        return o == 19 ? b2f(vs < xs) : o == 20 ? b2f(vs > xs) : o == 21 ? b2f(vs <= xs) : b2f(vs >= xs);
    }
    double vm = fpm32(v), xm = fpm32(x);
    if (o <= 16) { double a, b, c; bitwise_candidates(vm, xm, &a, &b, &c); return o == 14 ? a : (o == 16 ? b : c); }
    if (o == 23) return shl_candidate(vm, x);
    if (o == 24) return shr_candidate(vm, x);
    if (o == 27) return mul_candidate(vm, xm);
    double q, r; divmod_candidates(vm, xm, &q, &r); return o == 28 ? q : r;
}

struct __align__(16) Ins { int op; int pad; double imm; };   // packed (op, imm): one 16-byte fetch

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
    const bool mx = cMX != 0;
    const double xi = mx ? 4.0 * imm : 0.0;
    switch (op) {
    case 0: nax = fpm32(bp + 4.0 * imm); break;
    case 1: nax = fpm32(imm); break;
    case 2: npc = imm; break;
    case 3: nsp = sp - 4.0; npc = imm; mem.write(sp - 4.0, fpm32(pc + 1.0), false); break;
    case 4: npc = ax == 0.0 ? imm : pc + 1.0; break;
    case 5: npc = ax != 0.0 ? imm : pc + 1.0; break;
    case 6: { double e = sp - 4.0; nbp = e; nsp = e - 4.0 * imm; mem.write(sp - 4.0, fpm32(bp), false); } break;
    case 7: nsp = sp + 4.0 * imm; break;
    case 8: nbp = mem.read(bp); npc = mem.read(bp + 4.0); nsp = bp + 8.0 + xi; break;
    case 9: nax = fpm32(mem.read(ax)); break;
    case 10: { double b = fpm8(mem.read(ax)); nax = fpm32(b >= 128.0 ? b - 256.0 : b); } break;
    case 11: { nsp = sp + 4.0 + xi; double a = mem.read(sp); mem.write(a, fpm32(ax), false); } break;
    case 12: { nsp = sp + 4.0 + xi; double a = mem.read(sp); mem.write(a, fpm8(ax), true); } break;
    case 13: nsp = sp - 4.0 - xi; mem.write(sp - 4.0 - xi, fpm32(ax), false); break;
    case 14: case 15: case 16: {
        nsp = sp + 4.0 + xi;
        double o1, o2, o3;
        bitwise_candidates(fpm32(mem.read(sp)), fpm32(ax), &o1, &o2, &o3);
        nax = op == 14 ? o1 : (op == 16 ? o2 : o3);
    } break;
    case 17: case 18: case 19: case 20: case 21: case 22: {
        nsp = sp + 4.0 + xi;
        double v = mem.read(sp);
        if (op == 17) nax = b2f(v == ax);
        else if (op == 18) nax = b2f(v != ax);
        else {
            double vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
            double as_ = ax >= 2147483648.0 ? ax - 4294967296.0 : ax;
            nax = op == 19 ? b2f(vs < as_) : op == 20 ? b2f(vs > as_) : op == 21 ? b2f(vs <= as_) : b2f(vs >= as_);
        }
    } break;
    case 23: nsp = sp + 4.0 + xi; nax = shl_candidate(fpm32(mem.read(sp)), ax); break;
    case 24: nsp = sp + 4.0 + xi; nax = shr_candidate(fpm32(mem.read(sp)), ax); break;
    case 25: nsp = sp + 4.0 + xi; nax = fpm32(mem.read(sp) + ax); break;
    case 26: nsp = sp + 4.0 + xi; nax = fpm32(mem.read(sp) - ax); break;
    case 27: nsp = sp + 4.0 + xi; nax = mul_candidate(fpm32(mem.read(sp)), fpm32(ax)); break;
    case 28: case 29: {
        nsp = sp + 4.0 + xi;
        double q, r;
        divmod_candidates(fpm32(mem.read(sp)), fpm32(ax), &q, &r);
        nax = op == 28 ? q : r;
    } break;
    default:
        if (mx && op == 42) { nsp = sp - 12.0; npc = imm; mem.write(sp - 12.0, fpm32(pc + 1.0), false); }
        else if (mx && op == 43) nax = fpm32(mem.read(bp + 4.0 * imm));
        else if (mx && op == 45) { nax = fpm32(mem.read(bp + 4.0 * imm)); nsp = sp - 8.0; mem.write(sp - 8.0, nax, false); }
        else if (mx && op == 62) { nax = fpm32(bp + 4.0 * imm); nsp = sp - 8.0; mem.write(sp - 8.0, nax, false); }
        else if (mx && op >= 46 && op <= 61) { mem.write(sp - 8.0, fpm32(ax), false); nax = alu_one(op - 32, ax, fpm32(imm)); }
        else if (mx && op >= 66 && op <= 81) { double x = fpm32(mem.read(bp + 4.0 * imm)); mem.write(sp - 8.0, fpm32(ax), false); nax = alu_one(op - 52, ax, x); }
        else if (op >= (mx ? NUM_OPS_MX : NUM_OPS) || op < 0) { npc = 0.0; nsp = 0.0; nbp = 0.0; nax = 0.0; }
    }
    L.pc = npc; L.sp = nsp; L.bp = nbp; L.ax = nax;
    if (op == 38) L.halted = true;
}

// step_sel with the memory accesses hoisted out of the opcode switch, so a warp whose lanes hold
// different opcodes issues ONE converged read (two for LEV) and ONE converged write instead of
// one serialized chain per opcode.  Same reads (addresses, order: all reads precede the write in
// every opcode), same write, same arithmetic as step_sel (gated equal by the port battery).
template <class M>
__device__ __forceinline__ void step_conv(LaneRegs& L, const Ins* __restrict__ P, int n, M& mem) {
    double idx = rhe(L.pc);
    bool in_range = idx >= 0.0 && idx < (double)n;
    if (L.halted || !in_range) {
        L.op = in_range ? P[(int)idx].op : -1;
        L.alive = false;
        L.halted = true;
        return;
    }
    int iu = (int)idx;
    Ins ins = P[iu];
    int op = ins.op;
    double imm = ins.imm;
    L.op = op;
    L.alive = true;
    double pc = L.pc, sp = L.sp, bp = L.bp, ax = L.ax;
    // reads
    bool r1 = op == 8 || op == 9 || op == 10 || op == 11 || op == 12 || (op >= 14 && op <= 29);
    double v1 = 0.0, v2 = 0.0;
    if (r1) v1 = mem.read(op == 8 ? bp : ((op == 9 || op == 10) ? ax : sp));
    if (op == 8) v2 = mem.read(bp + 4.0);
    const bool mx = cMX != 0;
    const double xi = mx ? 4.0 * imm : 0.0;
    double v3 = 0.0;   // mx: the frame-local word mem[BP + 4 imm]
    if (mx && (op == 43 || op == 45 || (op >= 66 && op <= 81))) v3 = mem.read(bp + 4.0 * imm);
    double npc = pc + 1.0, nsp = sp, nbp = bp, nax = ax;
    bool wr = false, wbyte = false;
    double wa = 0.0, wv = 0.0;
    switch (op) {
    case 0: nax = fpm32(bp + 4.0 * imm); break;
    case 1: nax = fpm32(imm); break;
    case 2: npc = imm; break;
    case 3: nsp = sp - 4.0; npc = imm; wr = true; wa = sp - 4.0; wv = fpm32(pc + 1.0); break;
    case 4: npc = ax == 0.0 ? imm : pc + 1.0; break;
    case 5: npc = ax != 0.0 ? imm : pc + 1.0; break;
    case 6: { double e = sp - 4.0; nbp = e; nsp = e - 4.0 * imm; wr = true; wa = sp - 4.0; wv = fpm32(bp); } break;
    case 7: nsp = sp + 4.0 * imm; break;
    case 8: nbp = v1; npc = v2; nsp = bp + 8.0 + xi; break;
    case 9: nax = fpm32(v1); break;
    case 10: { double b = fpm8(v1); nax = fpm32(b >= 128.0 ? b - 256.0 : b); } break;
    case 11: nsp = sp + 4.0 + xi; wr = true; wa = v1; wv = fpm32(ax); break;
    case 12: nsp = sp + 4.0 + xi; wr = true; wbyte = true; wa = v1; wv = fpm8(ax); break;
    case 13: nsp = sp - 4.0 - xi; wr = true; wa = sp - 4.0 - xi; wv = fpm32(ax); break;
    case 14: case 15: case 16: {
        nsp = sp + 4.0 + xi;
        double o1, o2, o3;
        bitwise_candidates(fpm32(v1), fpm32(ax), &o1, &o2, &o3);
        nax = op == 14 ? o1 : (op == 16 ? o2 : o3);
    } break;
    case 17: case 18: case 19: case 20: case 21: case 22: {
        nsp = sp + 4.0 + xi;
        double v = v1;
        if (op == 17) nax = b2f(v == ax);
        else if (op == 18) nax = b2f(v != ax);
        else {
            double vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
            double as_ = ax >= 2147483648.0 ? ax - 4294967296.0 : ax;
            nax = op == 19 ? b2f(vs < as_) : op == 20 ? b2f(vs > as_) : op == 21 ? b2f(vs <= as_) : b2f(vs >= as_);
        }
    } break;
    case 23: nsp = sp + 4.0 + xi; nax = shl_candidate(fpm32(v1), ax); break;
    case 24: nsp = sp + 4.0 + xi; nax = shr_candidate(fpm32(v1), ax); break;
    case 25: nsp = sp + 4.0 + xi; nax = fpm32(v1 + ax); break;
    case 26: nsp = sp + 4.0 + xi; nax = fpm32(v1 - ax); break;
    case 27: nsp = sp + 4.0 + xi; nax = mul_candidate(fpm32(v1), fpm32(ax)); break;
    case 28: case 29: {
        nsp = sp + 4.0 + xi;
        double q, r;
        divmod_candidates(fpm32(v1), fpm32(ax), &q, &r);
        nax = op == 28 ? q : r;
    } break;
    default:
        if (mx && op == 42) { nsp = sp - 12.0; npc = imm; wr = true; wa = sp - 12.0; wv = fpm32(pc + 1.0); }
        else if (mx && op == 43) nax = fpm32(v3);
        else if (mx && op == 45) { nax = fpm32(v3); nsp = sp - 8.0; wr = true; wa = sp - 8.0; wv = nax; }
        else if (mx && op == 62) { nax = fpm32(bp + 4.0 * imm); nsp = sp - 8.0; wr = true; wa = sp - 8.0; wv = nax; }
        else if (mx && op >= 46 && op <= 61) { wr = true; wa = sp - 8.0; wv = fpm32(ax); nax = alu_one(op - 32, ax, fpm32(imm)); }
        else if (mx && op >= 66 && op <= 81) { wr = true; wa = sp - 8.0; wv = fpm32(ax); nax = alu_one(op - 52, ax, fpm32(v3)); }
        else if (op >= (mx ? NUM_OPS_MX : NUM_OPS) || op < 0) { npc = 0.0; nsp = 0.0; nbp = 0.0; nax = 0.0; }
    }
    if (wr) mem.write(wa, wv, wbyte);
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

// ---------------------------------------------------------------- llmvm-fp32 / llmvm-mixed (DOOM_REALTIME_2 §C)
// Port of src/limb.rs (itself a port of hf_release/c4-vm-minflop-fp32 Fp32LimbFullISAVM and
// c4_min/mixed_precision MixedFullISAVM).  Every float op on the fp32 path is on integers < 2^24
// (exact, order-free).  Registers stay u32-valued doubles in LaneRegs; they are converted to and
// from u32 with integer bit operations only (no fp64 instruction), so the fp32 machine issues no
// fp64 arithmetic in its step; the mixed machine issues fp64 only in its MUL/SHL/SHR/DIV/MOD cells.
struct Hv { float hi, lo; };
__device__ __forceinline__ float f16fold(float x) { return x - 65536.f * floorf(x * (1.f / 65536.f)); }
__device__ __forceinline__ Hv hsplit(uint32_t v) { Hv h; h.hi = (float)(v >> 16); h.lo = (float)(v & 0xffffu); return h; }
__device__ __forceinline__ uint32_t hjoin(Hv h) { return ((uint32_t)h.hi << 16) | (uint32_t)h.lo; }
// u32 -> the exact double, by integer ops only
__device__ __forceinline__ double u32_to_d(uint32_t v) {
    if (v == 0) return 0.0;
    int lz = __clz(v);
    unsigned long long m = ((unsigned long long)v << (lz + 21)) & ((1ull << 52) - 1);
    unsigned long long e = (unsigned long long)(1023 + 31 - lz) << 52;
    return __longlong_as_double((long long)(m | e));
}
__device__ __forceinline__ Hv hadd(Hv a, Hv b) {
    float lo = a.lo + b.lo; float c = floorf(lo * (1.f / 65536.f)); lo = lo - c * 65536.f;
    Hv r; r.hi = f16fold(a.hi + b.hi + c); r.lo = lo; return r;
}
__device__ __forceinline__ Hv hsub(Hv a, Hv b) {
    float lo = a.lo - b.lo; float br = lo < 0.f ? 1.f : 0.f; lo = lo + br * 65536.f;
    Hv r; r.hi = f16fold(a.hi - b.hi - br); r.lo = lo; return r;
}
__device__ __forceinline__ Hv hk(uint32_t v) { return hsplit(v); }
__device__ __forceinline__ Hv hm32(Hv a) { Hv r; r.hi = f16fold(a.hi); r.lo = f16fold(a.lo); return r; }
__device__ __forceinline__ Hv hm8(Hv a) { Hv r; r.hi = 0.f; r.lo = a.lo - 256.f * floorf(a.lo * (1.f / 256.f)); return r; }
__device__ __forceinline__ bool hge_u(Hv a, Hv b) { return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo); }
__device__ __forceinline__ bool hge_s(Hv a, Hv b) { bool an = a.hi >= 32768.f, bn = b.hi >= 32768.f; return an != bn ? !an : hge_u(a, b); }
__device__ __forceinline__ Hv hfour(Hv x) { Hv t = hadd(x, x); return hadd(t, t); }
__device__ __forceinline__ float hpeel(float x, int k) { float f = floorf(x * __int_as_float((127 - k) << 23)); return f - 2.f * floorf(f * 0.5f); }
__device__ __noinline__ float hbit16(float a, float b, float c1, float c2, float c3) {
    a = f16fold(a); b = f16fold(b);
    float r = 0.f;
#pragma unroll 4
    for (int k = 0; k < 16; k++) {
        float ak = hpeel(a, k), bk = hpeel(b, k);
        r += (c1 * ak + c2 * bk + c3 * (ak * bk)) * __int_as_float((127 + k) << 23);
    }
    return r;
}
__device__ __forceinline__ Hv hpow2(float n) {
    float e = n > 31.f ? 31.f : n;
    float p = __int_as_float((127 + (int)e) << 23);
    if (n >= 32.f) p = 0.f;
    Hv r; r.hi = f16fold(floorf(p * (1.f / 65536.f))); r.lo = f16fold(p); return r;
}
__device__ __noinline__ Hv hmul(Hv a, Hv b) {
    float alo = f16fold(a.lo), ahi = f16fold(a.hi), blo = f16fold(b.lo), bhi = f16fold(b.hi);
    float al[4] = { alo - 256.f * floorf(alo * (1.f / 256.f)), floorf(alo * (1.f / 256.f)), ahi - 256.f * floorf(ahi * (1.f / 256.f)), floorf(ahi * (1.f / 256.f)) };
    float bl[4] = { blo - 256.f * floorf(blo * (1.f / 256.f)), floorf(blo * (1.f / 256.f)), bhi - 256.f * floorf(bhi * (1.f / 256.f)), floorf(bhi * (1.f / 256.f)) };
    float cols[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) cols[i + j] += al[i] * bl[j];
    float out[4]; float carry = 0.f;
#pragma unroll
    for (int p = 0; p < 4; p++) { float v = cols[p] + carry; carry = floorf(v * (1.f / 256.f)); out[p] = v - 256.f * carry; }
    // (output limbs 4..7 do not reach the low 32 bits)
    Hv r; r.hi = out[2] + 256.f * out[3]; r.lo = out[0] + 256.f * out[1]; return hm32(r);
}
__device__ __forceinline__ Hv hshl1(Hv a, float bit) {
    float lo2 = a.lo * 2.f + bit; float c = floorf(lo2 * (1.f / 65536.f)); float lo = lo2 - c * 65536.f;
    float hi2 = a.hi * 2.f + c; Hv r; r.hi = hi2 - floorf(hi2 * (1.f / 65536.f)) * 65536.f; r.lo = lo; return r;
}
__device__ __noinline__ void hdivmod(Hv v, Hv d, Hv* qo, Hv* ro) {
    v.hi = f16fold(v.hi); v.lo = f16fold(v.lo);
    Hv q; q.hi = 0.f; q.lo = 0.f; Hv r = q;
    for (int i = 31; i >= 0; i--) {
        float src = i >= 16 ? v.hi : v.lo; int k = i >= 16 ? i - 16 : i;
        float bit = hpeel(src, k);
        r = hshl1(r, bit); q = hshl1(q, 0.f);
        if (hge_u(r, d)) {
            float lo = r.lo - d.lo; float br = lo < 0.f ? 1.f : 0.f;
            r.hi = r.hi - d.hi - br; r.lo = lo + br * 65536.f; q.lo += 1.f;
        }
    }
    if (d.hi == 0.f && d.lo == 0.f) { q.hi = q.lo = r.hi = r.lo = 0.f; }
    *qo = hm32(q); *ro = hm32(r);
}
__device__ __noinline__ Hv hshr(Hv v, float n) {
    v.hi = f16fold(v.hi); v.lo = f16fold(v.lo);
    bool neg = v.hi >= 32768.f;
    Hv z; z.hi = 0.f; z.lo = 0.f;
    Hv mag = neg ? hsub(z, v) : v;
    Hv d = hpow2(n), q, rr, qn;
    hdivmod(mag, d, &q, &rr);
    Hv adj = hadd(mag, hsub(d, hk(1)));
    hdivmod(adj, d, &qn, &rr);
    Hv out = neg ? hsub(z, qn) : q;
    if (n >= 32.f && neg) out = hk(0xffffffffu);
    return hm32(out);
}
template <bool MIXED, class M>
__device__ __forceinline__ void step_limb(LaneRegs& L, const Ins* __restrict__ P, int n, M& mem) {
    if (L.halted || !(is_u32(L.pc) && u32_of(L.pc) < (uint32_t)n)) {
        // (registers of a live lane are u32-valued here; an out-of-range pc halts, as step_sel)
        double idx = rhe(L.pc);
        bool in_range = idx >= 0.0 && idx < (double)n;
        L.op = in_range ? P[(int)idx].op : -1;
        L.alive = false; L.halted = true; return;
    }
    Ins ins = P[u32_of(L.pc)];
    int op = ins.op;
    L.op = op; L.alive = true;
    Hv imm = hsplit(u32_of(ins.imm));
    Hv pc = hsplit(u32_of(L.pc)), sp = hsplit(u32_of(L.sp)), bp = hsplit(u32_of(L.bp)), ax = hsplit(u32_of(L.ax));
    Hv pcn = hadd(pc, hk(1));
    Hv npc = pcn, nsp = sp, nbp = bp, nax = ax;
    // reads (hoisted, as step_conv)
    bool r1 = op == 8 || op == 9 || op == 10 || op == 11 || op == 12 || (op >= 14 && op <= 29);
    uint32_t v1 = 0, v2 = 0;
    if (r1) v1 = mem.read_u(hjoin(op == 8 ? bp : ((op == 9 || op == 10) ? ax : sp)));
    if (op == 8) v2 = mem.read_u(hjoin(hadd(bp, hk(4))));
    bool wr = false, wb = false; Hv wa, wv; wa.hi = wa.lo = wv.hi = wv.lo = 0.f;
    Hv axm = hm32(ax);
    switch (op) {
    case 0: nax = hm32(hadd(bp, hfour(imm))); break;
    case 1: nax = hm32(imm); break;
    case 2: npc = imm; break;
    case 3: nsp = hsub(sp, hk(4)); npc = imm; wr = true; wa = nsp; wv = hm32(pcn); break;
    case 4: npc = (ax.hi == 0.f && ax.lo == 0.f) ? imm : pcn; break;
    case 5: npc = !(ax.hi == 0.f && ax.lo == 0.f) ? imm : pcn; break;
    case 6: { Hv e = hsub(sp, hk(4)); nbp = e; nsp = hsub(e, hfour(imm)); wr = true; wa = e; wv = hm32(bp); } break;
    case 7: nsp = hadd(sp, hfour(imm)); break;
    case 8: nbp = hsplit(v1); npc = hsplit(v2); nsp = hadd(bp, hk(8)); break;
    case 9: nax = hm32(hsplit(v1)); break;
    case 10: { Hv b = hm8(hsplit(v1)); nax = hm32(b.lo >= 128.f ? hsub(b, hk(256)) : b); } break;
    case 11: case 12: nsp = hadd(sp, hk(4)); wr = true; wb = op == 12; wa = hsplit(v1); wv = op == 11 ? hm32(ax) : hm8(ax); break;
    case 13: nsp = hsub(sp, hk(4)); wr = true; wa = nsp; wv = axm; break;
    default:
        if (op >= 14 && op <= 29) {
            nsp = hadd(sp, hk(4));
            Hv v = hm32(hsplit(v1));
            if (op == 14) { nax.hi = hbit16(v.hi, axm.hi, 1.f, 1.f, -1.f); nax.lo = hbit16(v.lo, axm.lo, 1.f, 1.f, -1.f); }
            else if (op == 15) { nax.hi = hbit16(v.hi, axm.hi, 1.f, 1.f, -2.f); nax.lo = hbit16(v.lo, axm.lo, 1.f, 1.f, -2.f); }
            else if (op == 16) { nax.hi = hbit16(v.hi, axm.hi, 0.f, 0.f, 1.f); nax.lo = hbit16(v.lo, axm.lo, 0.f, 0.f, 1.f); }
            else if (op <= 22) {
                bool eq = v.hi == axm.hi && v.lo == axm.lo, ge = hge_s(v, axm);
                bool r = op == 17 ? eq : op == 18 ? !eq : op == 19 ? !ge : op == 20 ? (ge && !eq) : op == 21 ? (!ge || eq) : ge;
                nax.hi = 0.f; nax.lo = r ? 1.f : 0.f;
            } else if (op == 23 || op == 24) {
                float sh = axm.hi > 0.f ? 63.f : fminf(f16fold(axm.lo), 63.f);
                if (MIXED) {
                    // SHL = the MUL island on (v, 2^n); SHR = the fp64 shift cell (count n)
                    double vf = u32_to_d(hjoin(v));
                    nax = hsplit(u32_of(op == 23 ? mul_candidate(vf, u32_to_d(hjoin(hpow2(sh)))) : shr_candidate(vf, (double)sh)));
                } else {
                    nax = op == 23 ? hmul(v, hpow2(sh)) : hshr(v, sh);
                }
            } else if (op == 25) nax = hm32(hadd(v, axm));
            else if (op == 26) nax = hm32(hsub(v, axm));
            else if (op == 27) {
                if (MIXED) nax = hsplit(u32_of(mul_candidate(u32_to_d(hjoin(v)), u32_to_d(hjoin(axm)))));
                else nax = hmul(v, axm);
            } else {
                if (MIXED) {
                    double q, r;
                    divmod_candidates(u32_to_d(hjoin(v)), u32_to_d(hjoin(axm)), &q, &r);
                    nax = hsplit(u32_of(op == 28 ? q : r));
                } else {
                    Hv q, r; hdivmod(v, axm, &q, &r); nax = op == 28 ? q : r;
                }
            }
        } else if (op >= NUM_OPS || op < 0) { npc.hi = npc.lo = nsp.hi = nsp.lo = nbp.hi = nbp.lo = nax.hi = nax.lo = 0.f; }
    }
    if (wr) mem.write_u(hjoin(wa), hjoin(wv), wb);
    L.pc = u32_to_d(hjoin(npc)); L.sp = u32_to_d(hjoin(nsp)); L.bp = u32_to_d(hjoin(nbp)); L.ax = u32_to_d(hjoin(nax));
    if (op == 38) L.halted = true;
}


// ---------------------------------------------------------------- battery memory (word map)
struct BatMem {
    double a[5], w[5];
    int nw;
    bool wrote; double wa, wv; bool wb;
    __device__ double read(double q) {
        double r = rhe(q);
        r = r - T32 * floor(r * INV_T32);
        for (int j = 0; j < nw; j++) if (a[j] >= 0.0 && a[j] == r) return w[j];
        return 0.0;
    }
    __device__ void write(double addr, double val, bool b) { wrote = true; wa = addr; wv = val; wb = b; }
    __device__ uint32_t read_u(uint32_t q) { return u32_of(read(u32_to_d(q))); }
    __device__ void write_u(uint32_t a, uint32_t v, bool b) { write(u32_to_d(a), u32_to_d(v), b); }
};

// inp: 6 per case (op, imm, pc, ax, sp, bp); words: 8 per case (addr, word) x4
// out: 9 per case (pc, ax, sp, bp, wa, wv, wrote, wbyte, halted)
__global__ void k_battery(const double* inp, const double* words, double* out, const int* ops, const double* imms, const Ins* P, int n, int mode_all) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    BatMem m;
    // first match wins in a HashMap insert-overwrite (later keys overwrite): emulate by
    // filling in order and letting the LAST equal key win
    int wpc = (mode_all >> 8) ? (mode_all >> 8) : 4;   // (addr, word) pairs per case: 4, or 5 (mx)
    mode_all &= 0xff;
    m.nw = wpc;
    for (int j = 0; j < wpc; j++) { m.a[j] = words[2 * wpc * b + 2 * j]; m.w[j] = words[2 * wpc * b + 2 * j + 1]; }
    for (int j = 0; j < wpc; j++) for (int k = j + 1; k < wpc; k++) if (m.a[j] >= 0.0 && m.a[j] == m.a[k]) m.w[j] = m.w[k];
    m.wrote = false; m.wa = m.wv = 0; m.wb = false;
    LaneRegs L; L.pc = inp[6 * b + 2]; L.ax = inp[6 * b + 3]; L.sp = inp[6 * b + 4]; L.bp = inp[6 * b + 5];
    L.halted = false; L.op = -1; L.alive = false;
    // each case is its own one-instruction program: ops[b], imms[b] -- but the lane's PC
    // indexes the program, so the battery program is the n-instruction list (as battery.rs)
    if (mode_all == 1) step_all(L, ops, imms, n, m); else if (mode_all == 2) step_conv(L, P, n, m);
    else if (mode_all == 3) step_limb<false>(L, P, n, m); else if (mode_all == 4) step_limb<true>(L, P, n, m);
    else step_sel(L, ops, imms, n, m);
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
    const int* ops; const double* imms; const Ins* prog; const uint8_t* pc_ok; int n;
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

__constant__ Dev cD;   // the verifier context (constant cache; never on the thread stack)

__device__ __forceinline__ uint32_t ohash(uint32_t a, uint32_t mask) {
    uint32_t h = a * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return h & mask;
}

// own table entry (u64): bits 63..37 word index + 1 (0 = empty); bit 36 CACHED (the bytes not
// written by the lane hold the segment-start view, filled once); bits 35..32 WRITTEN byte
// mask; bits 31..0 the 4 bytes (little-endian).  Only WRITTEN bytes are the lane's stores (C3).
#define E_KEY_SHIFT 37
#define E_CACHED (1ull << 36)
// view of byte a before segment `lim` (base (+) claimed deltas of segments < lim)
__device__ __noinline__ uint32_t ovl_view(uint32_t a, uint32_t lim) {
    uint32_t w = a >> 2;
    if (cD.obits[w >> 5] & (1u << (w & 31))) {
        CNT(1, 1);
        uint32_t h = ohash(a, cD.omask);
        while (true) {
            CNT(4, 1);
            uint32_t k = cD.okeys[h];
            if (k == 0xFFFFFFFFu) break;
            if (k == a) {
                uint32_t u = cD.oidx[h];
                uint32_t lo = cD.ooff[u], hi = cD.ooff[u + 1];
                uint32_t L = lo, R = hi;
                while (L < R) { uint32_t m = (L + R) >> 1; if ((cD.oent[m] >> 8) < lim) L = m + 1; else R = m; }
                if (L > lo) return cD.oent[L - 1] & 0xff;
                break;
            }
            h = (h + 1) & cD.omask;
        }
    }
    return cD.base[a];
}
__device__ __noinline__ uint32_t ovl_view_word(uint32_t w, uint32_t lim) {
    uint32_t a = 4 * w;
    return ovl_view(a, lim) | (ovl_view(a + 1, lim) << 8) | (ovl_view(a + 2, lim) << 16) | (ovl_view(a + 3, lim) << 24);
}
__device__ __noinline__ double canon_slow(double q) { return u32i(rhe(q)); }

struct LaneMemG {
    unsigned long long* tab; uint16_t* used; uint32_t nused; uint32_t tmask, tcap, tbits;
    uint32_t seg;
    bool bad, host;

    __device__ __forceinline__ uint32_t hslot(uint32_t w) const { return (w * 2654435761u) >> (32 - tbits); }
    __device__ __forceinline__ uint8_t view(uint32_t a, uint32_t lim) const { return (uint8_t)ovl_view(a, lim); }
    __device__ __forceinline__ bool ovl_word(uint32_t w) const { return (cD.obits[w >> 5] >> (w & 31)) & 1u; }
    // slot of word w, or -1 - (empty slot) if absent
    __device__ __forceinline__ int find(uint32_t w) const {
        uint32_t h = hslot(w);
        unsigned long long key = (unsigned long long)(w + 1);
        while (true) {
            CNT(3, 1);
            unsigned long long k = tab[h] >> E_KEY_SHIFT;
            if (k == 0) return -1 - (int)h;
            if (k == key) return (int)h;
            h = (h + 1) & tmask;
        }
    }
    // the 4 view bytes of word w at the segment start, as a u32
    __device__ __forceinline__ uint32_t view_word(uint32_t w) const {
        uint32_t a = 4 * w;
        if (!ovl_word(w)) return *(const uint32_t*)(cD.base + a);
        return ovl_view_word(w, seg);
    }
    // current word w (own writes over the segment-start view); caches overlay-derived words
    __device__ __forceinline__ uint32_t cur_word(uint32_t w) {
        int s = find(w);
        if (s >= 0) {
            unsigned long long e = tab[s];
            uint32_t m = (uint32_t)(e >> 32) & 0xf;
            if ((e & E_CACHED) || m == 0xf) return (uint32_t)e;
            // partially written, not cached: fill the other bytes from the view and cache
            uint32_t v = view_word(w);
            uint32_t own = (uint32_t)e;
            uint32_t bm = (m & 1 ? 0xffu : 0) | (m & 2 ? 0xff00u : 0) | (m & 4 ? 0xff0000u : 0) | (m & 8 ? 0xff000000u : 0);
            uint32_t r = (own & bm) | (v & ~bm);
            tab[s] = (e & ~0xffffffffull) | E_CACHED | r;
            return r;
        }
        if (!ovl_word(w)) return *(const uint32_t*)(cD.base + 4 * w);
        uint32_t v = view_word(w);
        if (nused < tcap) {  // cache it (a read-only entry: WRITTEN mask 0)
            int h = -1 - s;
            used[nused++] = (uint16_t)h;
            tab[h] = ((unsigned long long)(w + 1) << E_KEY_SHIFT) | E_CACHED | v;
        }
        return v;
    }
    __device__ __forceinline__ uint8_t cur(uint32_t a) { return (uint8_t)(cur_word(a >> 2) >> (8 * (a & 3))); }
    // write bytes of word w under byte mask m (value bytes in v, positioned)
    __device__ __forceinline__ void setw(uint32_t w, uint32_t m, uint32_t v) {
        int s = find(w);
        unsigned long long e;
        if (s < 0) {
            if (nused >= tcap) { host = true; return; }
            s = -1 - s;
            used[nused++] = (uint16_t)s;
            e = (unsigned long long)(w + 1) << E_KEY_SHIFT;
        } else e = tab[s];
        uint32_t bm = (m & 1 ? 0xffu : 0) | (m & 2 ? 0xff00u : 0) | (m & 4 ? 0xff0000u : 0) | (m & 8 ? 0xff000000u : 0);
        uint32_t val = ((uint32_t)e & ~bm) | (v & bm);
        e = (e & ~0xffffffffull) | val | ((unsigned long long)m << 32);
        tab[s] = e;
    }
    __device__ __forceinline__ double word_at(uint32_t a) {
        if ((uint64_t)a + 4 > cD.flat_len) { host = true; return 0.0; }
        uint32_t w = a >> 2, o = a & 3;
        if (o == 0) return (double)cur_word(w);
        uint64_t lo = cur_word(w), hi = cur_word(w + 1);
        return (double)(uint32_t)(((hi << 32) | lo) >> (8 * o));
    }
    // the address/value as a u32: x is is_u32 here (or NaN -> 0, as ToUint32)
    __device__ __forceinline__ uint32_t to_idx(double x) const { return is_u32(x) ? u32_of(x) : (isnan(x) ? 0u : (uint32_t)x); }
    __device__ __forceinline__ double read(double q) {
        double a = is_u32(q) ? q : canon_slow(q);
        return word_at(to_idx(a));
    }
    __device__ __forceinline__ void write(double addr, double val, bool is_byte) {
        double a = is_u32(addr) ? addr : canon_slow(addr);
        double v = is_u32(val) ? val : canon_slow(val);
        if (a > HI_OK) bad = true;
        uint32_t ai = to_idx(a), vi = to_idx(v);
        uint32_t w = ai >> 2, o = ai & 3;
        if (is_byte) {
            if ((uint64_t)ai + 1 > cD.flat_len) { host = true; return; }
            setw(w, 1u << o, (vi & 0xff) << (8 * o));
            return;
        }
        if ((uint64_t)ai + 4 > cD.flat_len) { host = true; return; }
        if (o == 0) { setw(w, 0xf, vi); return; }
        uint64_t x = (uint64_t)vi << (8 * o);
        setw(w, (0xfu << o) & 0xf, (uint32_t)x);
        setw(w + 1, (0xfu << o) >> 4, (uint32_t)(x >> 32));
    }
    // u32 interface (limb machines): same semantics as read/write on a u32-valued address/value
    __device__ __forceinline__ uint32_t read_u(uint32_t a) {
        if ((uint64_t)a + 4 > cD.flat_len) { host = true; return 0u; }
        uint32_t w = a >> 2, o = a & 3;
        if (o == 0) return cur_word(w);
        uint64_t lo = cur_word(w), hi = cur_word(w + 1);
        return (uint32_t)(((hi << 32) | lo) >> (8 * o));
    }
    __device__ __forceinline__ void write_u(uint32_t ai, uint32_t vi, bool is_byte) {
        if (ai > 4294967287u) bad = true;
        uint32_t w = ai >> 2, o = ai & 3;
        if (is_byte) {
            if ((uint64_t)ai + 1 > cD.flat_len) { host = true; return; }
            setw(w, 1u << o, (vi & 0xff) << (8 * o));
            return;
        }
        if ((uint64_t)ai + 4 > cD.flat_len) { host = true; return; }
        if (o == 0) { setw(w, 0xf, vi); return; }
        uint64_t x = (uint64_t)vi << (8 * o);
        setw(w, (0xfu << o) & 0xf, (uint32_t)x);
        setw(w + 1, (0xfu << o) >> 4, (uint32_t)(x >> 32));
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

template <int USE_ALL>
__global__ void __launch_bounds__(128, KV_MINB) k_verify(Dev D, const LaneIn* __restrict__ lin, LaneOut* __restrict__ lout, const uint32_t* __restrict__ states,
                         const uint32_t* __restrict__ d_addr, const uint8_t* __restrict__ d_val, uint32_t* put_t, uint8_t* put_b,
                         uint32_t put_cap, uint32_t* cput_t, uint8_t* cput_b, uint32_t* cput_n, int nlanes, int abl) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nlanes) return;
    LaneIn in = lin[i];
    if (in.pad & 1) {  // a segment of a round verified on a CPU verifier thread: only its claimed delta (overlay) is used here
        LaneOut o; o.status = ST_OK; o.fail_t = in.len; o.nput = 0; o.put_off = 0; o.last_op = -1; o.halted = 0;
        lout[i] = o;
        return;
    }
    if (abl) {  // ablation timing only (GV_ABL): 1 = states loop, 2 = + instruction fetch, 3 = + one base read per step
        const uint32_t* sp_ = states + 4ull * in.st_off;
        uint32_t acc = 0; double dacc = 0;
        for (uint32_t t = 0; t < in.len; t++) {
            uint4 q = *(const uint4*)(sp_ + 4ull * t);
            acc ^= q.x + q.y + q.z + q.w;
            if (abl >= 2 && q.x < (uint32_t)D.n) { acc += D.ops[q.x]; dacc += D.imms[q.x]; }
            if (abl >= 3 && (uint64_t)q.z + 4 <= D.flat_len) acc += *(const uint32_t*)(D.base + (q.z & ~3u));
        }
        LaneOut o; o.status = (acc == 0x12345678u && dacc == 1.5) ? 7 : 0; o.fail_t = in.len; o.nput = 0; o.put_off = 0; o.last_op = 0; o.halted = 0;
        lout[i] = o;
        return;
    }
    LaneMemG M;

    M.tab = D.tab + ((size_t)i << D.tbits);
    M.used = D.used + ((size_t)i << D.tbits);
    M.nused = 0; M.tmask = (1u << D.tbits) - 1; M.tbits = D.tbits; M.tcap = D.tcap; M.seg = (uint32_t)i; M.bad = false; M.host = false;
    LaneRegs L; L.pc = in.seed[0]; L.ax = in.seed[1]; L.sp = in.seed[2]; L.bp = in.seed[3]; L.halted = false; L.op = -1; L.alive = false;
    const double n = (double)D.n;
    const uint32_t* stp = states + 4ull * in.st_off;
    int status = ST_OK;
    uint32_t fail_t = in.len;
    uint32_t nput = 0;
    CNT(0, in.len);
    for (uint32_t t = 0; t < in.len; t++) {
        double ppc = L.pc, pax = L.ax, psp = L.sp, pbp = L.bp;
        bool pre_halted = L.halted;
        M.bad = false;
#ifdef GV_COUNT
        long long c0 = clock64();
#endif
        if (USE_ALL == 1) step_all(L, D.ops, D.imms, D.n, M); else if (USE_ALL == 2) step_sel(L, D.ops, D.imms, D.n, M);
        else if (USE_ALL == 3) step_limb<false>(L, D.prog, D.n, M); else if (USE_ALL == 4) step_limb<true>(L, D.prog, D.n, M);
        else step_conv(L, D.prog, D.n, M);
#ifdef GV_COUNT
        long long c1_ = clock64();
        if ((threadIdx.x & 31) == 0) { CNT(5, c1_ - c0); CNT(7, 1); }
        if ((threadIdx.x & 31) == 0 && L.op >= 0 && L.op < 64) atomicAdd(&g_opcyc[L.op], (unsigned long long)(c1_ - c0));
        if ((threadIdx.x & 31) == 0 && L.op >= 0 && L.op < 64) atomicAdd(&g_opn[L.op], 1ull);
#endif
        if (M.host) { status = ST_HOST; fail_t = t; break; }
        int op = L.op;
        bool bad = M.bad;
        if (op >= 0 && is_io_op(op) && !pre_halted && L.alive) {
            if (op != 65) { status = ST_HOST; fail_t = t; break; }
            // PUTCHAR (io.rs dispatch_inner): argc = u32i(imms[rhe(ppc)]), sp = rhe(psp)
            double argc = u32i(D.imms[(int)rhe(ppc)]);
            double sp = rhe(psp);
            M.bad = false;
            double a0 = M.load_word(sp + cSlot * (argc - 1.0 - 0.0));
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
        bool u_pc = is_u32(pc), u_ax = is_u32(ax), u_sp = is_u32(sp), u_bp = is_u32(bp);
        uint32_t i_pc = u_pc ? u32_of(pc) : 0, i_ax = u_ax ? u32_of(ax) : 0, i_sp = u_sp ? u32_of(sp) : 0, i_bp = u_bp ? u32_of(bp) : 0;
        const uint32_t HI_OKU = 4294967287u;
        bool c6 = u_pc && u_ax && u_sp && u_bp && i_sp <= HI_OKU && i_bp <= HI_OKU;
        if (opc >= 0) {
            if (opc < 64 && pop_op(opc) && !dom(psp)) c6 = false;
            else if ((opc == 9 || opc == 10) && !dom(pax)) c6 = false;
            else if (opc == 8 && !(dom(pbp) && dom(pbp + 4.0))) c6 = false;
            else if (cMX && (opc == 43 || opc == 45 || (opc >= 66 && opc <= 81)) && !dom(u32i(pbp + 4.0 * D.imms[(int)ppc]))) c6 = false;
        }
        if (bad) c6 = false;
        uint4 s = cC1P ? make_uint4(0, 0, 0, 0) : *(const uint4*)(stp + 4ull * t);
        // pc == (double)s.x  <=>  pc is a u32-valued double equal to s.x (a non-u32 double never equals one)
        bool c1 = cC1P ? true : (u_pc && u_ax && u_sp && u_bp && i_pc == s.x && i_ax == s.y && i_sp == s.z && i_bp == s.w);
#ifdef GV_COUNT
        if ((threadIdx.x & 31) == 0) CNT(6, clock64() - c1_);
#endif
        if (!(c1 && c4 && c6)) {
            status = !c4 ? ST_C4 : (!c6 ? ST_C6 : ST_C1);
            fail_t = t;
            break;
        }
    }
    if (status == ST_OK && cC1P) {
        // rule C1': the lane's end registers == the segment's claimed end state
        uint4 s = *(const uint4*)stp;
        bool u_pc = is_u32(L.pc), u_ax = is_u32(L.ax), u_sp = is_u32(L.sp), u_bp = is_u32(L.bp);
        bool eq = u_pc && u_ax && u_sp && u_bp && u32_of(L.pc) == s.x && u32_of(L.ax) == s.y && u32_of(L.sp) == s.z && u32_of(L.bp) == s.w;
        if (!eq) { status = ST_C1; fail_t = in.len; }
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
                uint32_t w = (uint32_t)(e >> E_KEY_SHIFT) - 1;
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
extern "C" int gv_set_slot(double v) { CK(cudaMemcpyToSymbol(cSlot, &v, sizeof v)); return 0; }
extern "C" int gv_set_c1p(int v) { CK(cudaMemcpyToSymbol(cC1P, &v, sizeof v)); return 0; }

static int upload_consts() {
    double p2[64], p16[8], ip2[64], ip16[8];
    double v = 1.0; for (int i = 0; i < 64; i++) { p2[i] = v; v *= 2.0; }
    v = 1.0; for (int i = 0; i < 8; i++) { p16[i] = v; v *= 16.0; }
    for (int i = 0; i < 64; i++) ip2[i] = 1.0 / p2[i];   // exact: powers of two
    for (int i = 0; i < 8; i++) ip16[i] = 1.0 / p16[i];
    CK(cudaMemcpyToSymbol(POW2, p2, sizeof p2)); CK(cudaMemcpyToSymbol(POW16, p16, sizeof p16));
    CK(cudaMemcpyToSymbol(INV_POW2, ip2, sizeof ip2)); CK(cudaMemcpyToSymbol(INV_POW16, ip16, sizeof ip16));
    double* ds; double hs[2];
    CK(cudaMalloc(&ds, 16)); k_silu<<<1, 1>>>(ds); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hs, ds, 16, cudaMemcpyDeviceToHost)); cudaFree(ds);
    CK(cudaMemcpyToSymbol(SILU01, hs, sizeof hs));
    const char* e = getenv("LLMVM_MX");
    int mx = (e && e[0] == '1') ? 1 : 0;
    CK(cudaMemcpyToSymbol(cMX, &mx, sizeof mx));
    return 0;
}

// battery: n cases; mode_all 0/1; writes out (9n doubles)
extern "C" int gv_battery(const double* inp, const double* words, double* out, int n, int mode_all) {
    if (upload_consts()) return -1;
    int* ops; double* imms; double *dinp, *dw, *dout;
    int* hops = (int*)malloc(sizeof(int) * n); double* himm = (double*)malloc(sizeof(double) * n);
    for (int b = 0; b < n; b++) { hops[b] = (int)inp[6 * b]; himm[b] = inp[6 * b + 1]; }
    CK(cudaMalloc(&ops, sizeof(int) * n)); CK(cudaMalloc(&imms, sizeof(double) * n));
    int wpc = (mode_all >> 8) ? (mode_all >> 8) : 4;
    CK(cudaMalloc(&dinp, sizeof(double) * 6 * n)); CK(cudaMalloc(&dw, sizeof(double) * 2 * wpc * n)); CK(cudaMalloc(&dout, sizeof(double) * 9 * n));
    CK(cudaMemcpy(ops, hops, sizeof(int) * n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(imms, himm, sizeof(double) * n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dinp, inp, sizeof(double) * 6 * n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, words, sizeof(double) * 2 * wpc * n, cudaMemcpyHostToDevice));
    Ins* hp = (Ins*)malloc(sizeof(Ins) * n); Ins* dp;
    for (int b = 0; b < n; b++) { hp[b].op = hops[b]; hp[b].pad = 0; hp[b].imm = himm[b]; }
    CK(cudaMalloc(&dp, sizeof(Ins) * n)); CK(cudaMemcpy(dp, hp, sizeof(Ins) * n, cudaMemcpyHostToDevice));
    k_battery<<<(n + 127) / 128, 128>>>(dinp, dw, dout, ops, imms, dp, n, mode_all);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out, dout, sizeof(double) * 9 * n, cudaMemcpyDeviceToHost));
    cudaFree(ops); cudaFree(imms); cudaFree(dinp); cudaFree(dw); cudaFree(dout); cudaFree(dp); free(hops); free(himm); free(hp);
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
    if (flat_len >= (1ull << 29)) { fprintf(stderr, "flat too large\n"); return -1; }
    memset(&C, 0, sizeof C);
    Dev& D = C.D;
    D.n = n; D.flat_len = flat_len;
    CK(cudaMalloc(&D.ops, sizeof(int) * n)); CK(cudaMemcpy((void*)D.ops, ops, sizeof(int) * n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&D.imms, sizeof(double) * n)); CK(cudaMemcpy((void*)D.imms, imms, sizeof(double) * n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&D.pc_ok, n)); CK(cudaMemcpy((void*)D.pc_ok, pc_ok, n, cudaMemcpyHostToDevice));
    {
        Ins* hp = (Ins*)malloc(sizeof(Ins) * n);
        for (int b = 0; b < n; b++) { hp[b].op = ops[b]; hp[b].pad = 0; hp[b].imm = imms[b]; }
        CK(cudaMalloc((void**)&D.prog, sizeof(Ins) * n)); CK(cudaMemcpy((void*)D.prog, hp, sizeof(Ins) * n, cudaMemcpyHostToDevice));
        free(hp);
    }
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
    CK(cudaMemcpyToSymbol(cD, &C.D, sizeof(Dev)));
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
    static int timing = getenv("GV_TIMING") != nullptr;
    static int abl = getenv("GV_ABL") ? atoi(getenv("GV_ABL")) : 0;
    cudaEvent_t te[4];
    if (timing) { for (int q = 0; q < 4; q++) cudaEventCreate(&te[q]); cudaEventRecord(te[0], st); }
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
    if (timing) cudaEventRecord(te[1], st);
    if (block > 128) block = 128;
    if (use_all == 3)
        k_verify<3><<<(nlanes + block - 1) / block, block, 0, st>>>(D, S.lin, S.lout, S.states, S.d_addr, S.d_val, C.put_t, C.put_b, C.put_cap,
                                                                   S.cput_t, S.cput_b, S.cput_n, nlanes, abl);
    else if (use_all == 4)
        k_verify<4><<<(nlanes + block - 1) / block, block, 0, st>>>(D, S.lin, S.lout, S.states, S.d_addr, S.d_val, C.put_t, C.put_b, C.put_cap,
                                                                   S.cput_t, S.cput_b, S.cput_n, nlanes, abl);
    else if (use_all == 2)
        k_verify<2><<<(nlanes + block - 1) / block, block, 0, st>>>(D, S.lin, S.lout, S.states, S.d_addr, S.d_val, C.put_t, C.put_b, C.put_cap,
                                                                   S.cput_t, S.cput_b, S.cput_n, nlanes, abl);
    else if (use_all)
        k_verify<1><<<(nlanes + block - 1) / block, block, 0, st>>>(D, S.lin, S.lout, S.states, S.d_addr, S.d_val, C.put_t, C.put_b, C.put_cap,
                                                                   S.cput_t, S.cput_b, S.cput_n, nlanes, abl);
    else
        k_verify<0><<<(nlanes + block - 1) / block, block, 0, st>>>(D, S.lin, S.lout, S.states, S.d_addr, S.d_val, C.put_t, C.put_b, C.put_cap,
                                                                   S.cput_t, S.cput_b, S.cput_n, nlanes, abl);
    CK(cudaGetLastError());
    if (timing) cudaEventRecord(te[2], st);
    if (nd > 0) {
        // base <- base (+) the batch's claimed deltas (last writer); clear the overlay
        k_ovl_apply_clear<<<(nd1 + 255) / 256, 256, 0, st>>>(D, D.ouniq, C.nuniq);
        k_fill_u32<<<(C.ohash_size + 255) / 256, 256, 0, st>>>(D.okeys, 0xFFFFFFFFu, C.ohash_size);
    }
    CK(cudaEventRecord(S.done, st));
    if (timing) {
        cudaEventRecord(te[3], st); cudaEventSynchronize(te[3]);
        float a, b, c; cudaEventElapsedTime(&a, te[0], te[1]); cudaEventElapsedTime(&b, te[1], te[2]); cudaEventElapsedTime(&c, te[2], te[3]);
        fprintf(stderr, "GV_TIMING lanes %d steps %llu nd %u: overlay build %.2f ms, verify %.2f ms, apply+clear %.2f ms\n", nlanes, nsteps, nd, a, b, c);
        for (int q = 0; q < 4; q++) cudaEventDestroy(te[q]);
    }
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

// calibration: achieved fp64 add rate and dependent global-load latency on this (shared) GPU
__global__ void k_calib_fp64(double* out, int iters) {
    double a = threadIdx.x * 1e-3, b = 1.0000001, c = 0.5, d = 0.25;
    for (int i = 0; i < iters; i++) { a = a * b + c; c = c * b + d; d = d * b + a; }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a + c + d;
}
__global__ void k_calib_chase(const uint32_t* nxt, uint32_t* out, int iters, uint32_t n) {
    uint32_t p = (blockIdx.x * blockDim.x + threadIdx.x) * 7919u % n;
    for (int i = 0; i < iters; i++) p = nxt[p];
    out[blockIdx.x * blockDim.x + threadIdx.x] = p;
}
extern "C" int gv_calib(double* gflops, double* chase_ns, double* chase_gloads) {
    double* o; CK(cudaMalloc(&o, 8ull * 64 * 1024));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    int iters = 20000;
    k_calib_fp64<<<64 * 4, 256>>>(o, 10); cudaDeviceSynchronize();
    cudaEventRecord(a); k_calib_fp64<<<64 * 4, 256>>>(o, iters); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    // 3 FMAs (6 flops) per iteration (compiled with --fmad=false: 3 mul + 3 add = 6 ops)
    *gflops = 64.0 * 4 * 256 * iters * 6.0 / (ms * 1e6);
    uint32_t n = 1u << 25;  // 128 MB random permutation-ish chain
    uint32_t* h = (uint32_t*)malloc(4ull * n);
    uint64_t x = 88172645463325252ull;
    for (uint32_t i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; h[i] = (uint32_t)(x % n); }
    uint32_t *dn, *dout; CK(cudaMalloc(&dn, 4ull * n)); CK(cudaMalloc(&dout, 4ull * 65536));
    CK(cudaMemcpy(dn, h, 4ull * n, cudaMemcpyHostToDevice));
    int ci = 2000;
    cudaEventRecord(a); k_calib_chase<<<1, 32>>>(dn, dout, ci, n); cudaEventRecord(b); cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    *chase_ns = ms * 1e6 / ci;
    cudaEventRecord(a); k_calib_chase<<<256, 256>>>(dn, dout, ci, n); cudaEventRecord(b); cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    *chase_gloads = 256.0 * 256 * ci / (ms * 1e6);
    cudaFree(dn); cudaFree(dout); cudaFree(o); free(h);
    return 0;
}

extern "C" int gv_counts(unsigned long long* out) {
#ifdef GV_COUNT
    CK(cudaMemcpyFromSymbol(out, g_cnt, sizeof(unsigned long long) * 8));
    unsigned long long oc[64], on[64];
    CK(cudaMemcpyFromSymbol(oc, g_opcyc, sizeof oc)); CK(cudaMemcpyFromSymbol(on, g_opn, sizeof on));
    fprintf(stderr, "per-op mean cycles (warp lane 0): ");
    for (int o = 0; o < 64; o++) if (on[o]) fprintf(stderr, "%d:%.0f(n%llu) ", o, (double)oc[o] / on[o], on[o]);
    fprintf(stderr, "\n");
    return 0;
#else
    return 1;
#endif
}

// release everything (tests that build several verifier contexts in one process)
extern "C" int gv_shutdown() { CK(cudaDeviceReset()); memset(&C, 0, sizeof C); return 0; }
