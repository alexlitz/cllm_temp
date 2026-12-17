/* softfloat.h -- prototypes of softfloat.c / exp64.c for NATIVE (gcc) users.
 * *[draft -- AI-written, pending review]*
 * c4 / compiler32 has no prototypes and ignores '#' lines: c4 users concatenate
 * softfloat.c (then exp64.c if exp is needed) in front of their own source.
 * Native users: #include "softfloat.c" (and "exp64.c") directly, compile with -fwrapv.
 * binary64 value = int[2] {low word, high word}; binary32 value = one int (bit pattern). */
#ifndef C4_SOFTFLOAT_H
#define C4_SOFTFLOAT_H
int lsr(int a, int n); int ult(int a, int b); int clz32(int x);
int f64_add(int *r, int *a, int *b); int f64_sub(int *r, int *a, int *b);
int f64_mul(int *r, int *a, int *b); int f64_div(int *r, int *a, int *b);
int f64_lt(int *a, int *b); int f64_eq(int *a, int *b); int f64_iszero(int *a); int f64_isnan(int *a);
int f64_from_int(int *r, int i); int f64_to_int(int *a);
int f64_to_f32(int *a); int f32_to_f64(int *r, int a);
int f32_add(int a, int b); int f32_sub(int a, int b); int f32_mul(int a, int b); int f32_div(int a, int b);
int f32_lt(int a, int b); int f32_eq(int a, int b); int f32_isnan(int a); int f32_from_int(int i);
int f64_set(int *p, int lo, int hi); int exp64(int *r, int *x, int *T); int exp32(int x, int *T);
#endif
