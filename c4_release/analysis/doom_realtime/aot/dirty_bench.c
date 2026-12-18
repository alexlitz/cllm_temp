// Dirty-page tracking mechanisms for the mirror fast pass's checkpoints: ns per store and
// us per checkpoint.  *[draft -- AI-written, pending review]*
//
// Synthetic round shaped like E1M1 gameplay (measured: 262,144 steps per round, 36% store
// ops -> ~95K word stores, dirty pages per round median 7 / p90 25 / max 40) over a
// 269,484,032-byte arena.  Each round stores into P hot pages, then takes a checkpoint =
// the set of pages dirtied since the last one, copied out (4 KiB each).
//   (a) soft-dirty: /proc/self/clear_refs "4" + /proc/self/pagemap bit 55
//   (b) userfaultfd write-protect, async mode (UFFD_FEATURE_WP_ASYNC) + PAGEMAP_SCAN
//       (get written pages and re-protect them in one ioctl)
//   (c) mprotect + SIGSEGV handler (record the page, unprotect it)
//   (d) one dirty byte per page set by every store (no branch); scan + clear at checkpoint
//   (0) plain stores, no tracking (baseline)
//  gcc -O2 -o dirty_bench dirty_bench.c && ./dirty_bench [P] [rounds]
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define ARENA 269484032ul
#define PG 4096ul
#define NPG (ARENA / PG)
#define STORES 95000

static uint8_t *arena;
static uint8_t dirty_map[NPG];
static uint32_t pages_hit[NPG];
static uint32_t npages_hit;
static uint8_t outbuf[64 * PG];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint64_t rng = 88172645463325252ull;
static inline uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

// the store stream of one round: STORES word stores over P hot pages (fixed per round)
static uint32_t *stream;
static void make_stream(int P, uint32_t *hot) {
  for (int i = 0; i < STORES; i++) stream[i] = hot[xr() % P] * PG + ((xr() % (PG / 4)) * 4);
}

// (c) SIGSEGV handler
static void segv(int sig, siginfo_t *si, void *ctx) {
  (void)sig; (void)ctx;
  uintptr_t a = (uintptr_t)si->si_addr & ~(PG - 1);
  pages_hit[npages_hit++] = (uint32_t)((a - (uintptr_t)arena) / PG);
  mprotect((void *)a, PG, PROT_READ | PROT_WRITE);
}

int main(int argc, char **argv) {
  int P = argc > 1 ? atoi(argv[1]) : 25;
  int R = argc > 2 ? atoi(argv[2]) : 400;
  arena = mmap(NULL, ARENA, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  stream = malloc(STORES * 4);
  uint32_t hot[64];
  // 1000 pages touched once (like boot), hot pages drawn from them
  uint32_t touched[1000];
  for (int i = 0; i < 1000; i++) { touched[i] = 4096 + (xr() % (NPG - 8192)); arena[touched[i] * PG] = 1; }
  for (int i = 0; i < P; i++) hot[i] = touched[xr() % 1000];
  make_stream(P, hot);
  const char *names[] = {"(0) plain stores", "(d) dirty byte map", "(c) mprotect+SIGSEGV", "(a) soft-dirty pagemap", "(b) uffd-wp async + PAGEMAP_SCAN"};
  for (int mech = 0; mech < 5; mech++) {
    double ts = 0, tc = 0; long ndirty = 0; int ok = 1;
    int pm = -1, uffd = -1;
    if (mech == 2) {
      struct sigaction sa = {0}; sa.sa_sigaction = segv; sa.sa_flags = SA_SIGINFO; sigaction(SIGSEGV, &sa, NULL);
      for (int i = 0; i < 1000; i++) mprotect(arena + touched[i] * PG, PG, PROT_READ);
    }
    if (mech == 3) {
      pm = open("/proc/self/pagemap", O_RDONLY);
      int cr = open("/proc/self/clear_refs", O_WRONLY); if (cr < 0 || write(cr, "4", 1) != 1) ok = 0; if (cr >= 0) close(cr);
    }
    if (mech == 4) {
      uffd = syscall(SYS_userfaultfd, O_CLOEXEC | UFFD_USER_MODE_ONLY);
      struct uffdio_api api = {.api = UFFD_API, .features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED};
      if (uffd < 0 || ioctl(uffd, UFFDIO_API, &api)) { ok = 0; fprintf(stderr, "uffd: %s\n", strerror(errno)); }
      else {
        struct uffdio_register reg = {.range = {.start = (uintptr_t)arena, .len = ARENA}, .mode = UFFDIO_REGISTER_MODE_WP};
        if (ioctl(uffd, UFFDIO_REGISTER, &reg)) { ok = 0; fprintf(stderr, "uffd register: %s\n", strerror(errno)); }
        struct uffdio_writeprotect wp = {.range = {.start = (uintptr_t)arena, .len = ARENA}, .mode = UFFDIO_WRITEPROTECT_MODE_WP};
        if (ok && ioctl(uffd, UFFDIO_WRITEPROTECT, &wp)) { ok = 0; fprintf(stderr, "uffd wp: %s\n", strerror(errno)); }
      }
      pm = open("/proc/self/pagemap", O_RDONLY);
    }
    if (!ok) { printf("%-34s unavailable\n", names[mech]); continue; }
    for (int r = 0; r < R; r++) {
      if (r % 8 == 0) { for (int i = 0; i < P; i++) hot[i] = touched[xr() % 1000]; make_stream(P, hot); }
      double t0 = now();
      if (mech == 1) {
        for (int i = 0; i < STORES; i++) { uint32_t a = stream[i]; *(uint32_t *)(arena + a) = (uint32_t)i; dirty_map[a >> 12] = 1; }
      } else {
        for (int i = 0; i < STORES; i++) { uint32_t a = stream[i]; *(volatile uint32_t *)(arena + a) = (uint32_t)i; }
      }
      double t1 = now();
      int nd = 0;
      if (mech == 0) {
      } else if (mech == 1) {
        const uint64_t *w = (const uint64_t *)dirty_map;
        for (size_t i = 0; i < NPG / 8; i++) if (w[i]) for (int b = 0; b < 8; b++) if (dirty_map[i * 8 + b]) { dirty_map[i * 8 + b] = 0; memcpy(outbuf + (nd % 64) * PG, arena + (i * 8 + b) * PG, PG); nd++; }
      } else if (mech == 2) {
        for (uint32_t i = 0; i < npages_hit; i++) { memcpy(outbuf + (nd % 64) * PG, arena + pages_hit[i] * PG, PG); mprotect(arena + pages_hit[i] * PG, PG, PROT_READ); nd++; }
        npages_hit = 0;
      } else if (mech == 3) {
        static uint64_t ent[NPG];
        if (pread(pm, ent, NPG * 8, ((uintptr_t)arena / PG) * 8) != (ssize_t)(NPG * 8)) { ok = 0; break; }
        for (size_t i = 0; i < NPG; i++) if (ent[i] & (1ull << 55)) { memcpy(outbuf + (nd % 64) * PG, arena + i * PG, PG); nd++; }
        int cr = open("/proc/self/clear_refs", O_WRONLY); if (write(cr, "4", 1) != 1) ok = 0; close(cr);
      } else if (mech == 4) {
        struct page_region regs[64];
        struct pm_scan_arg arg = {.size = sizeof(arg), .flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC, .start = (uintptr_t)arena, .end = (uintptr_t)arena + ARENA,
                                  .vec = (uintptr_t)regs, .vec_len = 64, .category_mask = PAGE_IS_WRITTEN, .return_mask = PAGE_IS_WRITTEN};
        long n = ioctl(pm, PAGEMAP_SCAN, &arg);
        if (n < 0) { ok = 0; fprintf(stderr, "PAGEMAP_SCAN: %s\n", strerror(errno)); break; }
        for (long j = 0; j < n; j++) for (uint64_t a = regs[j].start; a < regs[j].end; a += PG) { memcpy(outbuf + (nd % 64) * PG, (void *)a, PG); nd++; }
      }
      double t2 = now();
      if (r >= 8) { ts += t1 - t0; tc += t2 - t1; ndirty += nd; }
    }
    int Rm = R - 8;
    if (!ok) { printf("%-34s failed\n", names[mech]); continue; }
    printf("%-34s %6.2f ns/store  %8.1f us/checkpoint  %5.1f dirty pages/round (P=%d)\n", names[mech], ts / Rm / STORES * 1e9, tc / Rm * 1e6, (double)ndirty / Rm, P);
    if (mech == 2) { for (int i = 0; i < 1000; i++) mprotect(arena + touched[i] * PG, PG, PROT_READ | PROT_WRITE); signal(SIGSEGV, SIG_DFL); }
    if (mech == 3) close(pm);
  }
  return 0;
}
