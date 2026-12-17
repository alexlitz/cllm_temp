/* exp_gate.c -- reads (x, StrictMath.exp(x)) pairs from stdin (ExpRef.java) and checks
 * exp64 / exp32 over the SOFT ops (softfloat.c) and over the HARDWARE ops (hwfloat.c,
 * compiled into a separate object with renamed symbols) bit for bit.
 * *[draft -- AI-written, pending review]*  Also reports agreement with glibc exp / expf. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "softfloat.c"
#include "exp64.c"
int hw_exp64(int *r, int *x, int *T);
int hw_exp32(int x, int *T);
int main(int argc, char **argv) {
    int mode = argv[1][0] == '6' ? 64 : 32;
    long n = 0, bad_soft = 0, bad_hw = 0, libm_diff = 0;
    int T[32], X[2], R[2], R2[2];
    if (mode == 64) {
        double p[2];
        while (fread(p, 8, 2, stdin) == 2) {
            uint64_t want; memcpy(&want, &p[1], 8);
            memcpy(X, &p[0], 8);
            exp64(R, X, T); hw_exp64(R2, X, T);
            uint64_t g1, g2; memcpy(&g1, R, 8); memcpy(&g2, R2, 8);
            int nanw = isnan(p[1]);
            if (!(g1 == want || (nanw && isnan(*(double *)R)))) { if (bad_soft++ < 10) printf("SOFT x=%a got %016llx want %016llx\n", p[0], (unsigned long long)g1, (unsigned long long)want); }
            if (!(g2 == want || (nanw && isnan(*(double *)R2)))) { if (bad_hw++ < 10) printf("HW x=%a got %016llx want %016llx\n", p[0], (unsigned long long)g2, (unsigned long long)want); }
            double lm = exp(p[0]); if (memcmp(&lm, &p[1], 8) && !(nanw && isnan(lm))) libm_diff++;
            n++;
        }
    } else {
        float p[2];
        while (fread(p, 4, 2, stdin) == 2) {
            int x, want; memcpy(&x, &p[0], 4); memcpy(&want, &p[1], 4);
            int g1 = exp32(x, T), g2 = hw_exp32(x, T);
            int nanw = isnan(p[1]);
            float f1, f2; memcpy(&f1, &g1, 4); memcpy(&f2, &g2, 4);
            if (!(g1 == want || (nanw && isnan(f1)))) { if (bad_soft++ < 10) printf("SOFT x=%a got %08x want %08x\n", p[0], g1, want); }
            if (!(g2 == want || (nanw && isnan(f2)))) { if (bad_hw++ < 10) printf("HW x=%a got %08x want %08x\n", p[0], g2, want); }
            float lm = expf(p[0]); if (memcmp(&lm, &p[1], 4) && !(nanw && isnan(lm))) libm_diff++;
            n++;
        }
    }
    printf("exp%d: %ld args; soft != StrictMath: %ld; hw-ops != StrictMath: %ld; glibc exp%s != named: %ld\n",
           mode, n, bad_soft, bad_hw, mode == 64 ? "" : "f", libm_diff);
    return bad_soft || bad_hw;
}
