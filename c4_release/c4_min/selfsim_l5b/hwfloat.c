/* hwfloat.c -- the f64_* / f32_* interface of softfloat.c implemented with the CPU's
 * IEEE-754 hardware (native builds only; x86-64 SSE2, RNE, compiled -ffp-contract=off).
 * *[draft -- AI-written, pending review]*  Used for the named reference forward (S0) and
 * as the oracle the soft build is compared with. */
#include <string.h>
static double hd_(int *p) { double d; memcpy(&d, p, 8); return d; }
static void hs_(int *p, double d) { memcpy(p, &d, 8); }
static float hf_(int a) { float f; memcpy(&f, &a, 4); return f; }
static int hi_(float f) { int a; memcpy(&a, &f, 4); return a; }
int lsr(int a, int n) { if (n == 0) return a; return (int)((unsigned)a >> n); }
int f64_add(int *r, int *a, int *b) { hs_(r, hd_(a) + hd_(b)); return 0; }
int f64_sub(int *r, int *a, int *b) { hs_(r, hd_(a) - hd_(b)); return 0; }
int f64_mul(int *r, int *a, int *b) { hs_(r, hd_(a) * hd_(b)); return 0; }
int f64_div(int *r, int *a, int *b) { hs_(r, hd_(a) / hd_(b)); return 0; }
int f64_lt(int *a, int *b) { return hd_(a) < hd_(b); }
int f64_eq(int *a, int *b) { return hd_(a) == hd_(b); }
int f64_iszero(int *a) { return hd_(a) == 0.0; }
int f64_from_int(int *r, int i) { hs_(r, (double)i); return 0; }
int f64_to_int(int *a) { return (int)hd_(a); }
int f32_add(int a, int b) { return hi_(hf_(a) + hf_(b)); }
int f32_sub(int a, int b) { return hi_(hf_(a) - hf_(b)); }
int f32_mul(int a, int b) { return hi_(hf_(a) * hf_(b)); }
int f32_div(int a, int b) { return hi_(hf_(a) / hf_(b)); }
int f32_lt(int a, int b) { return hf_(a) < hf_(b); }
int f32_eq(int a, int b) { return hf_(a) == hf_(b); }
int f32_from_int(int i) { return hi_((float)i); }
int f64_to_f32(int *a) { return hi_((float)hd_(a)); }
int f32_to_f64(int *r, int a) { hs_(r, (double)hf_(a)); return 0; }
