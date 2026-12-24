/* memprobe: a streaming read-bandwidth probe / burner and a dependent-load latency probe (no root).
 * usage: memprobe read  CPU[,CPU...] MIB DURATION_S [GBPS_LIMIT]   each thread sums a MIB array (uint64) repeatedly
 *        memprobe copy  CPU[,CPU...] MIB DURATION_S [GBPS_LIMIT]   each thread copies its MIB array (read + write)
 *        memprobe chase CPU[,CPU...] MIB DURATION_S                one thread: pointer chasing over a MIB array (64 B stride)
 * prints JSON lines {t, cpu, gbps | ns_per_load, ...}.  GBPS_LIMIT: sleep so that the thread's average rate <= limit. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
static int mode; static size_t n; static double dur; static double limit; static int ncpu; static int cpus[64];
static volatile uint64_t sink;

static void *reader(void *arg) {
    long id = (long)arg; cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[id % ncpu], &cs); sched_setaffinity(0, sizeof cs, &cs);
    uint64_t *a = aligned_alloc(4096, n * 8); for (size_t i = 0; i < n; i++) a[i] = i;
    double t_end = now() + dur, tw = now(), tp = tw; size_t passes = 0, passes_p = 0;
    while (now() < t_end) {
        uint64_t s = 0;
        for (size_t i = 0; i < n; i++) s += a[i];
        sink += s; passes++;
        double tn = now();
        if (tn - tp > 1.0) { printf("{\"t\": %.6f, \"cpu\": %d, \"mode\": \"read1s\", \"gbps\": %.3f}\n", tn, cpus[id % ncpu], (passes - passes_p) * n * 8.0 / (tn - tp) / 1e9); fflush(stdout); tp = tn; passes_p = passes; }
        if (limit > 0) { double want = (passes * n * 8.0) / (limit * 1e9 / ncpu); double have = now() - tw; if (have < want) { struct timespec ts = {0, (long)((want - have) * 1e9)}; nanosleep(&ts, 0); } }
    }
    double t1 = now();
    printf("{\"t\": %.6f, \"cpu\": %d, \"mode\": \"read\", \"gbps\": %.3f}\n", t1, cpus[id % ncpu], passes * n * 8.0 / (t1 - tw) / 1e9); fflush(stdout);
    return 0;
}
static void *copier(void *arg) {
    long id = (long)arg; cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[id % ncpu], &cs); sched_setaffinity(0, sizeof cs, &cs);
    uint64_t *a = aligned_alloc(4096, n * 8), *b = aligned_alloc(4096, n * 8); for (size_t i = 0; i < n; i++) a[i] = i;
    double t_end = now() + dur, tw = now(), tp = tw; size_t passes = 0, passes_p = 0;
    while (now() < t_end) {
        memcpy(b, a, n * 8); sink += b[7]; passes++;
        double tn = now();
        if (tn - tp > 1.0) { printf("{\"t\": %.6f, \"cpu\": %d, \"mode\": \"copy1s\", \"gbps\": %.3f}\n", tn, cpus[id % ncpu], (passes - passes_p) * n * 16.0 / (tn - tp) / 1e9); fflush(stdout); tp = tn; passes_p = passes; }
        if (limit > 0) { double want = (passes * n * 16.0) / (limit * 1e9 / ncpu); double have = now() - tw; if (have < want) { struct timespec ts = {0, (long)((want - have) * 1e9)}; nanosleep(&ts, 0); } }
    }
    double t1 = now();
    printf("{\"t\": %.6f, \"cpu\": %d, \"mode\": \"copy\", \"gbps\": %.3f}\n", t1, cpus[id % ncpu], passes * n * 16.0 / (t1 - tw) / 1e9); fflush(stdout);
    return 0;
}
static void *chaser(void *arg) {
    long id = (long)arg; cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[0], &cs); sched_setaffinity(0, sizeof cs, &cs);
    size_t cnt = n / 8; uint64_t *a = aligned_alloc(4096, cnt * 64);
    /* a random permutation cycle over the 64-byte slots */
    size_t *perm = malloc(cnt * sizeof(size_t)); for (size_t i = 0; i < cnt; i++) perm[i] = i;
    unsigned r = 12345; for (size_t i = cnt - 1; i > 0; i--) { r = r * 1103515245u + 12345u; size_t j = r % (i + 1); size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    for (size_t i = 0; i < cnt; i++) *(uint64_t *)(a + perm[i] * 8) = (uint64_t)(a + perm[(i + 1) % cnt] * 8);
    double t_end = now() + dur; size_t iters = 0; uint64_t *p = a; double tw = now();
    while (now() < t_end) {
        for (int k = 0; k < 2000000; k++) { asm volatile("mov (%0), %0" : "+r"(p)); } iters += 2000000;
        double t1 = now(); printf("{\"t\": %.6f, \"cpu\": %d, \"mode\": \"chase\", \"ns_per_load\": %.2f}\n", t1, cpus[0], (t1 - tw) * 1e9 / iters); fflush(stdout); iters = 0; tw = t1;
    }
    return 0;
}
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: memprobe read|copy|chase CPU[,CPU..] MIB DURATION_S [GBPS_LIMIT]\n"); return 2; }
    mode = !strcmp(argv[1], "read") ? 0 : (!strcmp(argv[1], "copy") ? 1 : 2);
    char *p_ = argv[2]; ncpu = 0;
    while (*p_ && ncpu < 64) { cpus[ncpu++] = (int)strtol(p_, &p_, 10); if (*p_ == ',') p_++; }
    n = (size_t)atof(argv[3]) * 1024 * 1024 / 8; dur = atof(argv[4]); limit = argc > 5 ? atof(argv[5]) : 0;
    pthread_t th[64];
    if (mode == 2) { chaser((void *)0); return 0; }
    for (long i = 0; i < ncpu; i++) pthread_create(&th[i], 0, mode == 0 ? reader : copier, (void *)i);
    for (int i = 0; i < ncpu; i++) pthread_join(th[i], 0);
    return 0;
}
