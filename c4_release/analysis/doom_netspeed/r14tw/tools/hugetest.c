/* hugetest.c: DRAM dependent-load latency and streaming read over a 2 MB-aligned anonymous region backed by huge pages
 * (MADV_HUGEPAGE, confirmed in /proc/self/smaps: AnonHugePages kB) or by 4 KB pages (MADV_NOHUGEPAGE).
 * usage: hugetest chase MIB huge|small DURATION_S [CPUS]      -> per line: {t, ns_per_load, anonhuge_kb, rss_kb}
 *        hugetest read  MIB huge|small DURATION_S              -> one line: {gbps, anonhuge_kb} */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

/* parse /proc/self/smaps for the VMA containing addr: AnonHugePages and Rss in kB */
static void smaps_of(void *addr, long *ahp, long *rss) {
    FILE *f = fopen("/proc/self/smaps", "r");
    char line[256]; unsigned long lo = 0, hi = 0; int in = 0; *ahp = *rss = -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] >= '0' && line[0] <= 'f' && strchr(line, '-')) {
            sscanf(line, "%lx-%lx", &lo, &hi);
            in = (unsigned long)addr >= lo && (unsigned long)addr < hi;
        } else if (in) {
            if (!strncmp(line, "AnonHugePages:", 14)) *ahp = atol(line + 14);
            if (!strncmp(line, "Rss:", 4)) *rss = atol(line + 4);
        }
    }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: hugetest chase|read MIB huge|small DURATION_S [CPU]\n"); return 2; }
    int chase = !strcmp(argv[1], "chase"); long mib = atol(argv[2]); int huge = !strcmp(argv[3], "huge"); double dur = atof(argv[4]);
    if (argc > 5) { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[5]), &cs); sched_setaffinity(0, sizeof cs, &cs); }
    size_t sz = (size_t)mib << 20;
    const uintptr_t HP = (uintptr_t)1 << 21;
    char *base = mmap(NULL, sz + HP, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    uintptr_t a = ((uintptr_t)base + HP - 1) & ~(HP - 1);
    if (madvise((void *)a, sz, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE) != 0) perror("madvise");
    for (size_t i = 0; i < sz; i += 4096) ((char *)a)[i] = 1;          /* touch every page: faults it in */
    long ahp = 0, rss = 0; smaps_of((void *)a, &ahp, &rss);
    if (!chase) {
        uint64_t *p = (uint64_t *)a; size_t n = sz / 8; double t0 = now(), t1; uint64_t s = 0; double passes = 0;
        while ((t1 = now()) - t0 < dur) { for (size_t i = 0; i < n; i++) s += p[i]; passes++; }
        printf("{\"mode\": \"read\", \"pages\": \"%s\", \"gbps\": %.2f, \"anonhuge_kb\": %ld, \"rss_kb\": %ld, \"sum\": %llu}\n", huge ? "huge" : "4K", passes * sz / (t1 - t0) / 1e9, ahp, rss, (unsigned long long)s);
        return 0;
    }
    size_t cnt = sz / 64; uint64_t *arr = (uint64_t *)a;
    size_t *perm = malloc(cnt * sizeof(size_t)); for (size_t i = 0; i < cnt; i++) perm[i] = i;
    unsigned r = 12345; for (size_t i = cnt - 1; i > 0; i--) { r = r * 1103515245u + 12345u; size_t j = r % (i + 1); size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    for (size_t i = 0; i < cnt; i++) *(uint64_t *)(arr + perm[i] * 8) = (uint64_t)(arr + perm[(i + 1) % cnt] * 8);
    uint64_t *p = arr; size_t iters = 0; double t0 = now(), tw = t0; double tend = t0 + dur;
    while (now() < tend) {
        for (int k = 0; k < 4000000; k++) { asm volatile("mov (%0), %0" : "+r"(p)); } iters += 4000000;
        double t1 = now();
        printf("{\"t\": %.6f, \"mode\": \"chase\", \"pages\": \"%s\", \"ns_per_load\": %.1f, \"anonhuge_kb\": %ld}\n", t1, huge ? "huge" : "4K", (t1 - tw) * 1e9 / iters, ahp); fflush(stdout); iters = 0; tw = t1;
    }
    return 0;
}
