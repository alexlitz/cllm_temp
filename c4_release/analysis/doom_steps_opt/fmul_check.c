/* fmul_check.c -- battery: the `fmul` rewrite of FixedMul (hot_patches.py) == the port's FixedMul,
 * in c4vm32 semantics (32-bit wrap-around, arithmetic >>), plus a negative control (a wrong rewrite
 * that drops the low partial product must be caught).  BATTERY, not proof (fmul_z3.py is the proof
 * attempt).  Cases: every a in a 2^17-wide window around each of 0, +-2^16, +-2^31 against 64 special
 * b values, and N random 32-bit pairs.  *[draft -- AI-written, pending review]*  docs/DOOM_STEPS_OPT.md
 *   gcc -O2 -o /tmp/fmul_check fmul_check.c && /tmp/fmul_check 2000000000
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef int32_t i32; typedef uint32_t u32;
static i32 MUL(i32 a, i32 b) { return (i32)((u32)a * (u32)b); }
static i32 ADD(i32 a, i32 b) { return (i32)((u32)a + (u32)b); }
static i32 SHL(i32 a, int s) { return (i32)((u32)a << s); }
static i32 SHR(i32 a, int s) { return a >> s; }
static i32 orig(i32 a, i32 b) {
    i32 ah = SHR(a, 16), al = a & 65535, bh = SHR(b, 16), bl = b & 65535, r;
    r = SHL(MUL(ah, bh), 16);
    r = ADD(ADD(r, MUL(ah, bl)), MUL(bh, al));
    return ADD(r, SHR(MUL(al, bl), 16) & 65535);
}
static i32 fast(i32 a, i32 b) {
    i32 al = a & 65535;
    return ADD(ADD(MUL(SHR(a, 16), b), MUL(SHR(b, 16), al)), SHR(MUL(al, b & 65535), 16) & 65535);
}
static i32 wrong(i32 a, i32 b) { i32 al = a & 65535; return ADD(MUL(SHR(a, 16), b), MUL(SHR(b, 16), al)); }
static uint64_t s = 0x9E3779B97F4A7C15ull;
static u32 rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (u32)(s >> 11); }
int main(int argc, char **argv) {
    uint64_t n = argc > 1 ? strtoull(argv[1], 0, 10) : 100000000ull, cases = 0, bad = 0, badw = 0;
    i32 sb[64]; int k = 0;
    i32 base[] = {0, 1, -1, 65535, 65536, -65536, 65537, 0x7FFFFFFF, (i32)0x80000000, 0x7FFF0000,
                  (i32)0xFFFF0000, 0x00010001, 0x12345678, (i32)0x87654321, 3, -3};
    for (int i = 0; i < 16; i++) { sb[k++] = base[i]; sb[k++] = base[i] + 1; sb[k++] = base[i] - 1; sb[k++] = ~base[i]; }
    i32 centers[] = {0, 65536, -65536, (i32)0x80000000, 0x7FFF8000};
    for (int c = 0; c < 5; c++)
        for (int64_t d = -65536; d < 65536; d++) {
            i32 a = (i32)(u32)((int64_t)centers[c] + d);
            for (int j = 0; j < 64; j++) {
                cases++; if (orig(a, sb[j]) != fast(a, sb[j])) bad++;
                if (orig(a, sb[j]) != wrong(a, sb[j])) badw++;
                cases++; if (orig(sb[j], a) != fast(sb[j], a)) bad++;
            }
        }
    for (uint64_t i = 0; i < n; i++) {
        i32 a = (i32)rnd(), b = (i32)rnd();
        if (i & 1) b = (i32)((u32)b >> (rnd() & 31));
        cases++; if (orig(a, b) != fast(a, b)) bad++;
        if (orig(a, b) != wrong(a, b)) badw++;
    }
    printf("{\"cases\": %llu, \"mismatches\": %llu, \"negctl_wrong_mismatches\": %llu}\n",
           (unsigned long long)cases, (unsigned long long)bad, (unsigned long long)badw);
    return bad != 0 || badw == 0;
}
