/* clkprobe: effective core-clock probe (no root, no MSRs).  A dependent dec/jns chain (1 cycle per iteration on Zen 3,
 * macro-fused) is run in windows; per window the wall time per iteration is printed.  ns_per_iter ~ 1/f_clock when the
 * SMT sibling of the core is idle; a busy sibling roughly doubles it.  Also a pure-CPU burner (no memory traffic).
 * usage: clkprobe CPU WINDOW_MS DURATION_S      -> JSON lines {t, cpu, ns_per_iter, iters} */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sched.h>

static inline void spin(long n) { asm volatile("1: dec %0; jns 1b" : "+r"(n) :: "cc", "memory"); }
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: clkprobe CPU WINDOW_MS DURATION_S\n"); return 2; }
    int cpu = atoi(argv[1]); double win = atof(argv[2]) / 1e3; double dur = atof(argv[3]);
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs);
    if (sched_setaffinity(0, sizeof cs, &cs) != 0) { perror("setaffinity"); }
    double t_end = now() + dur; long chunk = 100000;
    while (now() < t_end) {
        double tw = now(); long iters = 0;
        while (now() - tw < win) { spin(chunk); iters += chunk; }
        double t1 = now();
        printf("{\"t\": %.6f, \"cpu\": %d, \"ns_per_iter\": %.4f, \"iters\": %ld}\n", t1, cpu, (t1 - tw) / iters * 1e9, iters);
        fflush(stdout);
    }
    return 0;
}
