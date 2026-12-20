/* Round-3 arithmetic rewrites, checked under c4vm32 semantics (32-bit wrap, arithmetic >>, signed
 * DIV truncating toward zero, x / 0 == 0).  *[draft — AI-written, pending review]*  DOOM_STEPS_OPT.md §9
 *
 *   udiv  seg3: dc_iscale for rw_scale = b >= 0:  q = (0x7fffffff / b) << 1;
 *         if (((-1 - q*b) ^ 0x80000000) >= (b ^ 0x80000000)) q++   ==  __udiv32(0xffffffff, b)
 *         -- EXHAUSTIVE over all 2^31 b >= 0 (and b < 0 keeps the call).
 *   frot  span x term: ((x + d) >> 16) & 63  ==  ((x << 10) + (d << 10)) >> 26, taken & 63, and the
 *         rotated-row read (C + 32)[s] with C[j] = F[(j + 32) & 63] returns F[u]: s + 32 in [0, 63]
 *         and ((s + 32 + 32) & 63) == u.  Depends only on the low 22 bits of x and d: EXHAUSTIVE over
 *         x mod 2^22 for each of `ND` d values (all d mod 2^22 when ND == 0: 2^44, too long; the
 *         default is a battery of d) plus a random battery over full 32-bit x, d.
 *   fmseg seg3's inlined FixedMul(a, b) with b's halves hoisted == round 2's fmul == the original
 *         FixedMul: random battery + structured windows.
 *   negative controls: udiv without the +1 correction; frot with >> 25.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int32_t sdiv(int32_t a, int32_t b) {
    if (b == 0) return 0;
    int64_t q = (int64_t)(a < 0 ? -(int64_t)a : a) / (b < 0 ? -(int64_t)b : b);
    if ((a < 0) != (b < 0)) q = -q;
    return (int32_t)(uint32_t)q;
}
static int32_t sar(int32_t v, int s) { return (int32_t)(v >> s); } /* gcc: arithmetic */
static int32_t shl(int32_t v, int s) { return (int32_t)((uint32_t)v << s); }
static int32_t add(int32_t a, int32_t b) { return (int32_t)((uint32_t)a + (uint32_t)b); }
static int32_t sub(int32_t a, int32_t b) { return (int32_t)((uint32_t)a - (uint32_t)b); }
static int32_t mul(int32_t a, int32_t b) { return (int32_t)((uint32_t)a * (uint32_t)b); }
static int ge(int32_t a, int32_t b) { return a >= b; }

/* the port's __udiv32 (src: fidelity patches), c4vm32 semantics */
static int32_t udiv32(int32_t a, int32_t b) {
    int32_t q, r;
    if (b < 0) { if (ge(a ^ (int32_t)0x80000000, b ^ (int32_t)0x80000000)) return 1; return 0; }
    if (a >= 0) return sdiv(a, b);
    q = shl(sdiv(sar(a, 1) & 0x7fffffff, b), 1);
    r = sub(a, mul(q, b));
    if (ge(r ^ (int32_t)0x80000000, b ^ (int32_t)0x80000000)) q = add(q, 1);
    return q;
}
static int32_t udiv_inl(int32_t b, int neg) {
    int32_t q = shl(sdiv(0x7fffffff, b), 1);
    if (!neg && ge(sub(-1, mul(q, b)) ^ (int32_t)0x80000000, b ^ (int32_t)0x80000000)) q = add(q, 1);
    return q;
}

static int32_t fm_orig(int32_t a, int32_t b) {
    int32_t ah = sar(a, 16), al = a & 65535, bh = sar(b, 16), bl = b & 65535, r;
    r = shl(mul(ah, bh), 16);
    r = add(add(r, mul(ah, bl)), mul(bh, al));
    r = add(r, sar(mul(al, bl), 16) & 65535);
    return r;
}
static int32_t fm_seg(int32_t al, int32_t b) {     /* seg3: al = finetangent[angle], b = rw_distance */
    int32_t bh = sar(b, 16), bl = b & 65535;
    return add(add(mul(sar(al, 16), b), mul(bh, al & 65535)), sar(mul(al & 65535, bl), 16) & 65535);
}

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)rs; }

static int frot_ok(int32_t x, int32_t d, int sh) {
    int u = sar(add(x, d), 16) & 63;
    int32_t s = sar(add(shl(x, 10), shl(d, 10)), sh);
    if (sh == 26 && (s + 32 < 0 || s + 32 > 63)) return 0;
    return ((s + 32 + 32) & 63) == u;
}

int main(int argc, char **argv) {
    long nd = argc > 1 ? atol(argv[1]) : 64;          /* frot: d values for the exhaustive-x sweep */
    long nr = argc > 2 ? atol(argv[2]) : 200000000;   /* random battery size */
    uint64_t n = 0, bad = 0, neg = 0;
    /* udiv: exhaustive b in [0, 2^31) */
    for (int64_t b = 0; b <= 0x7fffffff; b++) {
        int32_t ref = udiv32(-1, (int32_t)b);
        n++;
        if (udiv_inl((int32_t)b, 0) != ref) bad++;
        if (udiv_inl((int32_t)b, 1) != ref) neg++;
    }
    printf("{\"udiv\": {\"cases\": %llu, \"mismatches\": %llu, \"negctl_mismatches\": %llu, \"exhaustive\": \"all b in [0, 2^31)\"},\n",
           (unsigned long long)n, (unsigned long long)bad, (unsigned long long)neg);
    /* frot: exhaustive over x mod 2^22 for nd values of d (d = 0, 1, edge values, random) + random */
    n = bad = neg = 0;
    for (long j = 0; j < nd; j++) {
        int32_t d = j == 0 ? 0 : j == 1 ? 1 : j == 2 ? 0xffff : j == 3 ? 0x3fffff : j == 4 ? -1 : (int32_t)rnd();
        for (int32_t x = 0; x < (1 << 22); x++) {
            int32_t xx = x | (int32_t)(rnd() & 0xffc00000u);   /* random high bits */
            n++;
            if (!frot_ok(xx, d, 26)) bad++;
            if (!frot_ok(xx, d, 25)) neg++;
        }
    }
    for (long i = 0; i < nr; i++) {
        int32_t x = (int32_t)rnd(), d = (int32_t)rnd();
        n++;
        if (!frot_ok(x, d, 26)) bad++;
    }
    printf("\"frot\": {\"cases\": %llu, \"mismatches\": %llu, \"negctl_mismatches_first_sweep\": %llu, \"d_values_exhaustive_x22\": %ld, \"random\": %ld},\n",
           (unsigned long long)n, (unsigned long long)bad, (unsigned long long)neg, nd, nr);
    /* fmseg: random + windows */
    n = bad = 0;
    for (long i = 0; i < nr; i++) {
        int32_t a = (int32_t)rnd(), b = (int32_t)rnd();
        if (i & 1) b = sar(b, rnd() % 31);
        n++;
        if (fm_seg(a, b) != fm_orig(a, b)) bad++;
    }
    for (int32_t a = -65536; a <= 65536; a++)
        for (int k = 0; k < 64; k++) {
            int32_t b = (int32_t)rnd() >> (k % 31);
            n++;
            if (fm_seg(a, b) != fm_orig(a, b)) bad++;
        }
    printf("\"fmseg\": {\"cases\": %llu, \"mismatches\": %llu}}\n", (unsigned long long)n, (unsigned long long)bad);
    return 0;
}
