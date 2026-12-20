/* fdiv_check.c -- battery: the `fdiv` rewrite of FixedDiv2 (hot_patches.py) == the port's FixedDiv2,
 * both evaluated with the c4vm32 machine's semantics (32-bit wrap-around values, arithmetic >>,
 * signed compares, DIV truncating toward zero).  A BATTERY, not a proof: random 32-bit pairs plus
 * structured cases around every tier boundary and the special values.
 * *[draft -- AI-written, pending review]*  docs/DOOM_STEPS_OPT.md
 *   gcc -O2 -o /tmp/fdiv_check fdiv_check.c && /tmp/fdiv_check 200000000
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int32_t i32; typedef uint32_t u32;
static i32 W(int64_t v) { return (i32)(u32)(uint64_t)v; }          /* wrap to 32 bits */
static i32 SHL(i32 a, i32 s) { return (i32)((u32)a << (s & 31)); }
static i32 SHR(i32 a, i32 s) { return a >> (s & 31); }             /* arithmetic */
static i32 DIV(i32 a, i32 b) { if (!b) return 0; if (a == INT32_MIN && b == -1) return INT32_MIN; return a / b; }
#define M ((i32)0xFFFFFFFF)

/* the original loop (after the sign handling) */
static i32 core(i32 a, i32 b) {
    i32 q, rem, i, bit, bb, fr, fb;
    bb = b & M;
    q = 0; rem = 0; i = 47;
    while (i >= 0) {
        if (i >= 16) { bit = SHR(a, i - 16) & 1; } else { bit = 0; }
        rem = (SHL(rem, 1) | bit) & M;
        q = SHL(q, 1) & M;
        fr = (rem ^ (i32)0x80000000) & M;
        fb = (bb ^ (i32)0x80000000) & M;
        if (fr >= fb) { rem = W((int64_t)rem - bb) & M; q = (q | 1) & M; }
        i = i - 1;
    }
    return q;
}

static i32 orig(i32 a, i32 b) {
    i32 neg = 0, q;
    if (a < 0) { a = W(0 - (int64_t)a); neg = neg + 1; }
    if (b < 0) { b = W(0 - (int64_t)b); neg = neg + 1; }
    q = core(a, b);
    q = q & M;
    if ((neg & 1) == 1) { q = W(0 - (int64_t)q) & M; }
    return q;
}

static i32 fast(i32 a, i32 b) {
    i32 neg = 0, q, rem, i, bit, fr;
    if (a < 0) { a = W(0 - (int64_t)a); neg = neg + 1; }
    if (b < 0) { b = W(0 - (int64_t)b); neg = neg + 1; }
    if (a >= 0 && b > 0 && b < 1073741824) {
        q = DIV(a, b); rem = W((int64_t)a - W((int64_t)q * b));
#ifdef BUG                  /* negative control: a wrong tier bound (rem << 16 overflows) */
        if (b < 65536) { i = 1; bit = 16; }
#else
        if (b < 32768) { i = 1; bit = 16; }
#endif
        else if (b < 8388608) { i = 2; bit = 8; }
        else if (b < 134217728) { i = 4; bit = 4; }
        else if (b < 536870912) { i = 8; bit = 2; }
        else { i = 16; bit = 1; }
        while (i) {
            rem = SHL(rem, bit); fr = DIV(rem, b);
            q = W((int64_t)SHL(q, bit) + fr); rem = W((int64_t)rem - W((int64_t)fr * b));
            i = i - 1;
        }
    } else {
        q = core(a, b);
    }
    q = q & M;
    if ((neg & 1) == 1) { q = W(0 - (int64_t)q) & M; }
    return q;
}

static uint64_t s = 0x9E3779B97F4A7C15ull;
static u32 rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (u32)(s >> 11); }

static long n_tests, n_bad;
static void t(i32 a, i32 b) {
    n_tests++;
    i32 x = orig(a, b), y = fast(a, b);
    if (x != y) { if (n_bad < 10) printf("MISMATCH a=%d b=%d orig=%d fast=%d\n", a, b, x, y); n_bad++; }
}

int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 10000000;
    i32 sp[] = {0, 1, -1, 2, -2, 3, 65535, 65536, 65537, -65536, INT32_MAX, INT32_MIN, INT32_MIN + 1,
                0x3FFFFFFF, 0x40000000, 0x40000001, 0x7FFF, 0x8000, 0x7FFFFF, 0x800000, 0x7FFFFFF,
                0x8000000, 0x1FFFFFFF, 0x20000000};
    int ns = sizeof sp / sizeof sp[0];
    for (int i = 0; i < ns; i++) for (int j = 0; j < ns; j++) { t(sp[i], sp[j]); t(-sp[i], sp[j]); t(sp[i], -sp[j]); }
    /* every tier boundary b = 2^k + d, d in [-64, 64], against special and random a */
    int ks[] = {15, 23, 27, 29, 30, 31};
    for (int k = 0; k < 6; k++)
        for (int d = -64; d <= 64; d++) {
            i32 b = W(((int64_t)1 << ks[k]) + d);
            for (int i = 0; i < ns; i++) { t(sp[i], b); t(sp[i], -b); }
            for (int r = 0; r < 2000; r++) { i32 a = (i32)rnd(); t(a, b); t(a, -b); t(a >> (rnd() & 31), b); }
        }
    /* random pairs: uniform 32-bit, and with random magnitudes (log-uniform) */
    for (long r = 0; r < n; r++) {
        i32 a = (i32)rnd(), b = (i32)rnd();
        t(a, b);
        t(a >> (rnd() & 31), b >> (rnd() & 31));
        /* the FixedDiv caller's domain: (|a| >> 14) < |b| */
        i32 bb = (i32)(rnd() >> (rnd() & 31)) | 1, aa = (i32)(((int64_t)bb << 14) - 1 - (rnd() % ((u32)bb << 1 | 1)));
        t(aa, bb); t(-aa, bb);
    }
    printf("fdiv_check: %ld cases, %ld mismatches\n", n_tests, n_bad);
    return n_bad != 0;
}
