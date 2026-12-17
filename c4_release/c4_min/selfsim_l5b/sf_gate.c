/* sf_gate.c -- native gate: softfloat.c (c4-subset soft float) vs the CPU's IEEE-754
 * hardware (x86-64 SSE2, round-to-nearest-even, no FTZ/DAZ).
 * *[draft -- AI-written, pending review]*
 *
 *   gcc -O2 -fwrapv -ffp-contract=off -o sf_gate sf_gate.c && ./sf_gate random N
 *   ./sf_gate f32grid        (exhaustive over a 65,536-value grid squared, 4 binary32 ops)
 *   ./sf_gate f32unary       (exhaustive over all 2^32 patterns: f32->f64, int->f32)
 * NaN results compare as "both NaN" (the soft library returns the default quiet NaN).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "softfloat.c"

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static double d_of(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static uint64_t u_of(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static float f_of(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t uf_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int isnan64(uint64_t u) { return ((u >> 52) & 2047) == 2047 && (u & 0xFFFFFFFFFFFFFull); }
static int isnan32(uint32_t u) { return ((u >> 23) & 255) == 255 && (u & 0x7FFFFF); }

static const uint64_t SPEC64[] = {
    0, 0x8000000000000000ull, 0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000000000ull,
    1, 0x8000000000000001ull, 0x000FFFFFFFFFFFFFull, 0x0010000000000000ull, 0x7FEFFFFFFFFFFFFFull,
    0x3FF0000000000000ull, 0xBFF0000000000000ull, 0x4000000000000000ull, 0x3FE0000000000000ull,
    0x0000000000000002ull, 0x0008000000000000ull, 0x001FFFFFFFFFFFFFull, 0x3FEFFFFFFFFFFFFFull,
    0x3FF0000000000001ull, 0x4338000000000000ull, 0xC338000000000000ull, 0x7FE0000000000000ull,
    0x0010000000000001ull, 0x3CA0000000000000ull, 0x3C90000000000000ull, 0x433FFFFFFFFFFFFFull};
#define NSPEC64 (sizeof(SPEC64) / sizeof(SPEC64[0]))

/* operand generator: classes chosen so that every code path is hit often */
static uint64_t gen64(uint64_t near, int k) {
    uint64_t r = rnd(), m = rnd() & 0xFFFFFFFFFFFFFull, s = (rnd() & 1) << 63;
    int e;
    switch (k % 9) {
    case 0: return r;                                        /* any pattern */
    case 1: return SPEC64[r % NSPEC64] ^ ((rnd() & 1) << 63);
    case 2: return s | m;                                    /* subnormal */
    case 3: e = (int)((near >> 52) & 2047) + (int)(r % 121) - 60;   /* close exponent */
            if (e < 0) e = 0; if (e > 2046) e = 2046;
            return s | ((uint64_t)e << 52) | m;
    case 4: e = (int)((near >> 52) & 2047) + (int)(r % 5) - 2;      /* cancellation */
            if (e < 0) e = 0; if (e > 2046) e = 2046;
            return (near & 0x8000000000000000ull) ^ ((rnd() & 1) << 63) | ((uint64_t)e << 52) |
                   ((near & 0xFFFFFFFFFFFFFull) ^ (rnd() & ((1ull << (rnd() % 53)) - 1)));
    case 5: e = 1023 + (int)(r % 80) - 40;                    /* moderate, sparse mantissa */
            return s | ((uint64_t)e << 52) | (m & (m >> 7) & (m >> 13));
    case 6: e = (int)(r % 2047); return s | ((uint64_t)e << 52) | m;
    case 7: e = 2046 - (int)(r % 4); return s | ((uint64_t)e << 52) | m;     /* near overflow */
    default: e = 1 + (int)(r % 60); return s | ((uint64_t)e << 52) | m;     /* near underflow */
    }
}

static long nfail = 0;
static void fail64(const char *op, uint64_t a, uint64_t b, uint64_t got, uint64_t want) {
    if (nfail++ < 20)
        printf("FAIL %s a=%016llx b=%016llx got=%016llx want=%016llx\n", op,
               (unsigned long long)a, (unsigned long long)b, (unsigned long long)got,
               (unsigned long long)want);
}

static int A[2], B[2], R[2];
static void put(int *p, uint64_t u) { p[0] = (int)(uint32_t)u; p[1] = (int)(uint32_t)(u >> 32); }
static uint64_t get(int *p) { return (uint64_t)(uint32_t)p[0] | ((uint64_t)(uint32_t)p[1] << 32); }

static void check64(uint64_t a, uint64_t b, long *cnt) {
    double x = d_of(a), y = d_of(b);
    uint64_t w, g;
    put(A, a); put(B, b);
    f64_add(R, A, B); g = get(R); w = u_of(x + y);
    if (!(g == w || (isnan64(g) && isnan64(w)))) fail64("add", a, b, g, w);
    f64_sub(R, A, B); g = get(R); w = u_of(x - y);
    if (!(g == w || (isnan64(g) && isnan64(w)))) fail64("sub", a, b, g, w);
    f64_mul(R, A, B); g = get(R); w = u_of(x * y);
    if (!(g == w || (isnan64(g) && isnan64(w)))) fail64("mul", a, b, g, w);
    f64_div(R, A, B); g = get(R); w = u_of(x / y);
    if (!(g == w || (isnan64(g) && isnan64(w)))) fail64("div", a, b, g, w);
    if (f64_lt(A, B) != (x < y)) fail64("lt", a, b, f64_lt(A, B), x < y);
    if (f64_eq(A, B) != (x == y)) fail64("eq", a, b, f64_eq(A, B), x == y);
    {   /* binary64 -> binary32 */
        uint32_t gg = (uint32_t)f64_to_f32(A), ww = uf_of((float)x);
        if (!(gg == ww || (isnan32(gg) && isnan32(ww)))) fail64("f64_to_f32", a, 0, gg, ww);
    }
    if (x > -2147483648.0 && x < 2147483648.0) {
        int gi = f64_to_int(A), wi = (int)x;
        if (gi != wi) fail64("to_int", a, 0, (uint64_t)gi, (uint64_t)wi);
    }
    *cnt += 1;
}

static void check32(uint32_t a, uint32_t b) {
    float x = f_of(a), y = f_of(b);
    uint32_t g, w;
    g = f32_add(a, b); w = uf_of(x + y);
    if (!(g == w || (isnan32(g) && isnan32(w)))) fail64("f32add", a, b, g, w);
    g = f32_sub(a, b); w = uf_of(x - y);
    if (!(g == w || (isnan32(g) && isnan32(w)))) fail64("f32sub", a, b, g, w);
    g = f32_mul(a, b); w = uf_of(x * y);
    if (!(g == w || (isnan32(g) && isnan32(w)))) fail64("f32mul", a, b, g, w);
    g = f32_div(a, b); w = uf_of(x / y);
    if (!(g == w || (isnan32(g) && isnan32(w)))) fail64("f32div", a, b, g, w);
    if (f32_lt(a, b) != (x < y)) fail64("f32lt", a, b, f32_lt(a, b), x < y);
    if (f32_eq(a, b) != (x == y)) fail64("f32eq", a, b, f32_eq(a, b), x == y);
}

static uint32_t gen32(uint32_t near, int k) {
    uint32_t r = (uint32_t)rnd(), m = (uint32_t)rnd() & 0x7FFFFF, s = ((uint32_t)rnd() & 1) << 31;
    int e;
    switch (k % 7) {
    case 0: return r;
    case 1: return s | m;
    case 2: e = (int)((near >> 23) & 255) + (int)(r % 61) - 30; if (e < 0) e = 0; if (e > 254) e = 254;
            return s | ((uint32_t)e << 23) | m;
    case 3: e = (int)((near >> 23) & 255) + (int)(r % 5) - 2; if (e < 0) e = 0; if (e > 254) e = 254;
            return (near & 0x80000000u) ^ s | ((uint32_t)e << 23) |
                   ((near & 0x7FFFFF) ^ ((uint32_t)rnd() & ((1u << (rnd() % 24)) - 1)));
    case 4: e = 254 - (int)(r % 3); return s | ((uint32_t)e << 23) | m;
    case 5: e = 1 + (int)(r % 30); return s | ((uint32_t)e << 23) | m;
    default: e = 127 + (int)(r % 40) - 20; return s | ((uint32_t)e << 23) | (m & (m >> 5));
    }
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "random";
    if (!strcmp(mode, "random")) {
        long n = argc > 2 ? atol(argv[2]) : 10000000, cnt = 0, i;
        uint64_t prev = 0x3FF0000000000000ull;
        for (i = 0; i < n; i++) {
            uint64_t a = gen64(prev, (int)(rnd() % 9)), b = gen64(a, (int)(rnd() % 9));
            check64(a, b, &cnt);
            check64(b, a, &cnt);
            prev = a;
        }
        for (i = 0; i < (long)NSPEC64; i++) {
            long j;
            for (j = 0; j < (long)NSPEC64; j++) {
                check64(SPEC64[i], SPEC64[j], &cnt);
                check64(SPEC64[i] ^ 0x8000000000000000ull, SPEC64[j], &cnt);
            }
        }
        {   uint32_t pv = 0x3F800000u;
            for (i = 0; i < n; i++) {
                uint32_t a = gen32(pv, (int)(rnd() % 7)), b = gen32(a, (int)(rnd() % 7));
                check32(a, b); check32(b, a);
                pv = a;
            }
        }
        for (i = 0; i < n; i++) {           /* int -> double / float */
            int v = (int)rnd();
            if (i & 1) v >>= (rnd() % 31);
            f64_from_int(R, v);
            if (get(R) != u_of((double)v)) fail64("from_int", (uint64_t)(uint32_t)v, 0, get(R), u_of((double)v));
            if ((uint32_t)f32_from_int(v) != uf_of((float)v))
                fail64("f32_from_int", (uint64_t)(uint32_t)v, 0, (uint32_t)f32_from_int(v), uf_of((float)v));
        }
        printf("random: %ld binary64 operand pairs (x6 ops + f64->f32 + to_int), %ld binary32 pairs "
               "(x6 ops, both orders), %ld int conversions; failures %ld\n", cnt, 2 * n, n, nfail);
    } else if (!strcmp(mode, "f32grid")) {
        /* grid: sign x 256 exponents x 128 mantissa patterns = 65,536 values; all ordered pairs */
        static uint32_t G[65536];
        static const uint32_t MP[8] = {0, 1, 0x7FFFFF, 0x400000, 0x3FFFFF, 0x555555, 0x2AAAAA, 0x7FFFFE};
        int i, j, k = 0;
        long pairs = 0;
        for (i = 0; i < 512; i++)
            for (j = 0; j < 128; j++) {
                uint32_t m = j < 8 ? MP[j] : ((uint32_t)rnd() & 0x7FFFFF) >> (rnd() % 20);
                G[k++] = ((uint32_t)(i >> 8) << 31) | ((uint32_t)(i & 255) << 23) | m;
            }
        for (i = 0; i < 65536; i++) {
            for (j = 0; j < 65536; j++) check32(G[i], G[j]);
            pairs += 65536;
            if ((i & 4095) == 4095) { printf("  %d/65536 rows, failures %ld\n", i + 1, nfail); fflush(stdout); }
        }
        printf("f32grid: %ld ordered pairs x 6 ops; failures %ld\n", pairs, nfail);
    } else if (!strcmp(mode, "f32unary")) {
        uint64_t u = 0;
        for (u = 0; u < 0x100000000ull; u++) {
            uint32_t a = (uint32_t)u;
            float x = f_of(a);
            f32_to_f64(R, (int)a);
            if (!(get(R) == u_of((double)x) || (isnan64(get(R)) && isnan32(a))))
                fail64("f32_to_f64", a, 0, get(R), u_of((double)x));
            if ((uint32_t)f32_from_int((int)a) != uf_of((float)(int)a))
                fail64("f32_from_int", a, 0, (uint32_t)f32_from_int((int)a), uf_of((float)(int)a));
        }
        printf("f32unary: all 2^32 patterns (f32->f64 exact, int32->f32 RNE); failures %ld\n", nfail);
    }
    return nfail != 0;
}
