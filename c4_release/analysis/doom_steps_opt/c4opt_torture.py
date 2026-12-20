"""Targeted programs for the c4opt rules the 1,096 corpus exercises little or not at all: stores
through pointers that alias a remembered local or global, char stores into int words, constants
kept across branches, loops the rotation rule rewrites, folded constants at 32-bit edges.
Each returns a checksum; corpus_gate.py --suite torture runs them like the corpus (expected
value = the unoptimized program's result on the reference VM).
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md
"""

PROGRAMS = [
    # aliasing through a pointer to a local
    ("alias_local", """int main() { int x; int *p; p = &x; x = 1; *p = 2; return x; }"""),
    ("alias_local_reload", """int main() { int x; int y; int *p; p = &x; x = 5; y = x; *p = y + 1; y = x; return y * 10 + x; }"""),
    ("alias_char_into_int", """int main() { int x; char *c; c = (char *) &x; x = 258; *c = 7; return x; }"""),
    ("alias_char_hi", """int main() { int x; char *c; c = (char *) &x; x = 0; *(c + 1) = 1; return x; }"""),
    ("alias_global", """int g; int h; int main() { int *p; p = &g; g = 3; *p = 9; h = g; return h + g; }"""),
    ("alias_global_neighbour", """int g; int h; int main() { int *p; p = &g; g = 3; h = 4; *(p + 1) = 11; return g * 100 + h; }"""),
    ("alias_through_call", """int g; int set(int *p, int v) { *p = v; return 0; }
int main() { int x; x = 1; g = 2; set(&x, 40); set(&g, 2); return x + g; }"""),
    ("alias_array_local", """int main() { int *a; int i; a = malloc(64); i = 0; while (i < 8) { a[i] = i * i; i = i + 1; }
i = a[3]; a[3] = 100; return i + a[3]; }"""),
    # constants / reloads across control flow
    ("const_join", """int main() { int x; int r; r = 0; x = 1; if (r) x = 2; r = x; return r; }"""),
    ("const_loop", """int main() { int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }"""),
    ("const_brk", """int main() { int b; int c; int s; b = 0; c = 0; s = 0;
while (b == 0) { if (c == 0) { s = s + 1; } if (s > 4) { b = 1; } } return s; }"""),
    ("store_reload_chain", """int main() { int a; int b; int c; a = 7; b = a; c = b; a = c + b; b = a * a; return b - c; }"""),
    ("self_assign", """int main() { int a; a = 3; a = a; a = a + a; return a; }"""),
    # folding at the 32-bit edges
    ("fold_wrap", """int main() { int x; x = 2147483647 + 1; return x == (0 - 2147483647 - 1); }"""),
    ("fold_shr_neg", """int main() { return (0 - 256) >> 4; }"""),
    ("fold_mul_wrap", """int main() { int x; x = 65536 * 65536; return x + 5; }"""),
    ("ident_and_all", """int main() { int x; x = 0 - 5; return (x & 0xFFFFFFFF) == x; }"""),
    ("addc_chain", """int main() { int *p; int *q; p = malloc(80); q = p + 3; q = q + 4; return (q - p); }"""),
    # loops for the rotation rule
    ("rot_nested", """int main() { int i; int j; int s; s = 0; i = 0;
while (i < 5) { j = 0; while (j < i) { s = s + j; j = j + 1; } i = i + 1; } return s; }"""),
    ("rot_continue_like", """int main() { int i; int s; s = 0; i = 0;
while (i < 20) { i = i + 1; if (i & 1) { s = s + 1; } else { s = s + 10; } } return s; }"""),
    ("rot_zero_trip", """int main() { int i; i = 5; while (i < 3) { i = i + 100; } return i; }"""),
    ("rot_cond_load", """int g; int main() { int s; s = 0; g = 6; while (g) { s = s + g; g = g - 1; } return s; }"""),
    # char values
    ("char_signext", """int main() { char *c; int x; c = malloc(8); *c = 200; x = *c; return x; }"""),
    ("char_store_reload", """int main() { char *c; c = malloc(8); *c = 300; *c = *c + 1; return *c; }"""),
    # recursion / calls keep nothing across the call
    ("call_clobber", """int g; int f(int n) { g = g + n; return g; }
int main() { int x; g = 1; x = f(2); x = x + g; x = x + f(3); return x + g; }"""),
    ("fib", """int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } int main() { return fib(15); }"""),

    # ---- round 3: kconst (level 3) -- slot constants across blocks and calls
    ("kc_flag_loop", """int main() { int i; int s; int brk; int cont; s = 0; i = 0; brk = 0;
while (i < 50 && brk == 0) { cont = 0;
  if (brk == 0 && cont == 0) { if (i * i > 300) { brk = 1; } }
  if (brk == 0 && cont == 0) { if (i & 1) { cont = 1; } }
  if (brk == 0 && cont == 0) { s = s + i; }
  if (brk == 0) { i = i + 1; } }
return s * 100 + i; }"""),
    ("kc_escape_call", """int set(int *p, int v) { *p = v; return 0; }
int main() { int f; int r; f = 0; r = 0; set(&f, 3); if (f == 0) { r = 1; } else { r = 2; } return r * 10 + f; }"""),
    ("kc_escape_ptr", """int main() { int f; int *p; f = 0; p = &f; *p = 5; if (f == 0) return 1; return f; }"""),
    ("kc_loop_meet", """int main() { int f; int i; int s; f = 0; s = 0; i = 0;
while (i < 4) { if (f) { s = s + 10; } else { s = s + 1; } f = 1; i = i + 1; } return s; }"""),
    ("kc_join_two", """int main() { int f; int g; int x; x = 3; f = 0; g = 7; if (x > 2) { f = 1; } else { g = 8; }
if (f) { x = x + g; } if (g == 7) { x = x * 2; } return x; }"""),
    ("kc_call_keeps", """int g; int h(int a) { g = g + a; return g; }
int main() { int x; int y; x = 3; y = 0; g = 1; h(4); if (x == 3) { y = h(x); } return y * 100 + x * 10 + g; }"""),
    ("kc_ternary", """int main() { int c; int x; int y; c = 1; x = c ? 11 : 22; c = 0; y = c ? 33 : 44; return x * 100 + y; }"""),
    ("kc_char_slot", """int main() { char c; int r; c = 300; r = c; c = 200; return r * 1000 + c; }"""),
    ("kc_recursion", """int f(int n) { int done; done = 0; if (n <= 0) { done = 1; } if (done) { return 1; } return n * f(n - 1); }
int main() { return f(10); }"""),
    ("kc_neighbor_ptr", """int main() { int a; int b; int *p; b = 1; a = 2; p = &a; *(p + 1) = 7; *(p - 1) = 9; return a * 100 + b; }"""),
    ("kc_arg_slot", """int f(int a, int b) { if (b == 0) { a = a + 1; } b = 5; if (b == 5) { a = a * 3; } return a; }
int main() { return f(4, 0) * 100 + f(4, 1); }"""),
    ("kc_while_flag_set_in_call_arg", """int g; int t(int v) { g = v; return v; }
int main() { int k; int s; k = 0; s = 0; while (k == 0) { s = s + t(s + 1); if (s > 20) { k = 1; } } return s * 10 + g; }"""),
]
