/* harness_native.c -- native (gcc) driver for the generated L5b source.
 * *[draft -- AI-written, pending review]*
 * stdin: per program "n max" then n local token ids.  stdout: per program
 * "E k t1 .. tk" (emitted local ids) and "H <fnv64 of every sublayer residual of every row>".
 * env L5B_DUMP=<file>: append the final residual (D values, raw words) of every row.
 * The generated source is #included as GEN (gcc -DGEN='"x.c"'). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <sys/mman.h>
#include GEN
static uint64_t fnv = 1469598103934665603ull;
static FILE *dumpf;
int hook(int li) {
    int *x = (int *)(intptr_t)0x30000; int i;
    for (i = 0; i < NAT_D * NAT_VW; i++) { fnv ^= (uint32_t)x[i]; fnv *= 1099511628211ull; }
    return 0;
}
int hookf(int best) {
    if (dumpf) fwrite((int *)(intptr_t)0x30000, 4, NAT_D * NAT_VW, dumpf);
    return 0;
}
int main(void) {
    void *m = mmap((void *)0x20000, (size_t)NAT_MAP_END - 0x20000, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
    if (m != (void *)0x20000) { perror("mmap"); return 2; }
    if (getenv("L5B_DUMP")) dumpf = fopen(getenv("L5B_DUMP"), "ab");
    net_init();
    int n, mx;
    static int pr[1 << 20];
    while (scanf("%d %d", &n, &mx) == 2) {
        int i, pos = 0, nxt = 0, k = 0;
        for (i = 0; i < n; i++) scanf("%d", &pr[i]);
        reset_caches();
        fnv = 1469598103934665603ull;
        for (pos = 0; pos < n; pos++) nxt = forward(pr[pos], pos);
        printf("E");
        static int em[1 << 23];
        while (k < mx) {
            em[k++] = nxt;
            if (nxt == 307) break;
            if (k < mx) { nxt = forward(nxt, pos); pos++; }
        }
        printf(" %d", k);
        for (i = 0; i < k; i++) printf(" %d", em[i]);
        printf("\nH %016llx\n", (unsigned long long)fnv);
        fflush(stdout);
    }
    return 0;
}
