/* c4onnx.c -- an ONNX runtime written in the C4 subset of C.
 * *[draft -- AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md
 *
 * Reads a real .onnx file (protobuf: ModelProto / GraphProto / NodeProto / TensorProto /
 * SparseTensorProto) and executes its graph with the operators the frame-network step graph
 * uses: Add Sub Mul Div Max Min Mod Neg Exp Sigmoid Relu MatMul Transpose Gather Concat
 * Unsqueeze Cast Where GreaterOrEqual ReduceMax ReduceSum ArgMax Identity.
 * Floats are IEEE binary32 or binary64 (per tensor; a graph may mix both, with Cast between them),
 * computed in software with integers only (C4 has no float type):
 * add / sub / mul / div are correctly rounded (round to nearest even, subnormals handled);
 * exp is a fixed-point evaluation (about 1 ulp); sigmoid = 1 / (1 + exp(-x)).
 * Tensors have rank <= 2.  int64 values are held in 32 bits (saturated when they do not fit).
 *
 * Grammar: Swierczek's c4 subset as src/compiler32.py implements it -- int / char / pointers,
 * if / while / return, no for / break / struct / float, no initialisers, no immediate wider
 * than 24 bits (wide constants are built with shifts at start-up).  The same file compiles
 * with gcc -m32 -fwrapv (the #include lines are skipped by the c4 lexer).
 *
 * Input (one byte stream, from stdin or from a bundle's embedded string):
 *   "C4OB" u32 version(1) u32 flags u32 max_tokens
 *   u32 onnx_len, onnx bytes
 *   u32 n_code, n_code x (u32 op, u32 imm)
 *   u32 n_data, n_data data-segment bytes          (input-section rows T_IB, io builds only)
 *   u32 n_stdin, n_stdin stdin bytes               (input-section rows T_IS + T_IEOF, neural io)
 *   u32 n_meta, n_meta x (i32 flag lane, i32 dominance gap)   per head, for row selection (flag 64)
 * flags: 1 fetch24 (3 instruction-index bytes), 2 io build (input section present),
 *        4 print emitted token ids, 8 print the visible bytes (</think> BYTE <think>),
 *        16 progress, 32 print and return the exit code (AX of the last frame), 64 row selection,
 *        128 end the input section with T_IEOF
 *        2048 print the prompt's token ids (a PROMPT line)
 * 0.5B driver only: an optional trailing block "Q5X1" (code paging, input-section tokens, stdin deliveries),
 * see run_payload.
 * The runtime builds the prompt (BOS, program, input section, SEED, seed frame), then decodes
 * greedily, one token per graph run, carrying the KV cache from present_* to past_*.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

/* Float arithmetic: the shared soft-float library c4_min/selfsim_l5b/softfloat.c + exp64.c, concatenated
 * in front of this file by build.py.  A float tensor is binary32 (one word per element) or binary64
 * (two words per element: low word, high word).  The fe_* layer below operates on element pointers in
 * the CURRENT width: FD = 0 (binary32) or 1 (binary64), W = 1 + FD words per element.  A graph may hold
 * both widths (the llmvm-mixed plan graph: FLOAT fp32 cells, DOUBLE everything else): run_graph sets
 * the width per node from the node's float inputs (setfd), Cast converts between the widths
 * (f64_to_f32 round to nearest even, f32_to_f64 exact), and after the run the graph width GFD
 * (binary64 if any tensor is DOUBLE; the KV cache's width) is restored for the driver.
 * binary32: f32_add / f32_sub / f32_mul / f32_div / f32_from_int, exp32 = (float) exp64((double) x).
 * binary64: f64_add / f64_sub / f64_mul / f64_div / f64_from_int / f64_lt, exp64 (fdlibm e_exp).
 * sigmoid(x) = 1 / (1 + exp(-x)) in the graph's precision. */
int F_SIGN; int F_INF; int F_NINF; int F_ONE; int *EXP_T; int FD; int W; int *FT; int *FONE;
int GFD; int *FONE32; int *FONE64;
int setfd(int d) { FD = d; W = 1 + d; if (d) FONE = FONE64; else FONE = FONE32; return 0; }

int f_key(int a) { if (a < 0) return -(a & ~F_SIGN); return a; }   /* binary32 total order, -0 == +0 */

int fe_iszero(int *a) {
  if (FD) return a[0] == 0 && (a[1] & ~F_SIGN) == 0;
  return (a[0] & ~F_SIGN) == 0;
}
int fe_copy(int *r, int *a) { r[0] = a[0]; if (FD) r[1] = a[1]; return 0; }
int fe_zero(int *r) { r[0] = 0; if (FD) r[1] = 0; return 0; }
int fe_ninf(int *r) { if (FD) { r[0] = 0; r[1] = -1048576; } else r[0] = F_NINF; return 0; }  /* 0xFFF00000 */
int fe_ge(int *a, int *b) {         /* a >= b (no NaNs in these graphs) */
  if (FD) return !f64_lt(a, b);
  return f_key(a[0]) >= f_key(b[0]);
}
int fe_gt(int *a, int *b) {
  if (FD) return f64_lt(b, a);
  return f_key(a[0]) > f_key(b[0]);
}
int fe_add(int *r, int *a, int *b) {
  if (FD) { if (fe_iszero(b) && b[1] < 0) return fe_copy(r, a); return f64_add(r, a, b); }
  if (b[0] == F_SIGN) r[0] = a[0];
  else if (b[0] == 0 && a[0] != F_SIGN) r[0] = a[0];
  else if (a[0] == F_SIGN) r[0] = b[0];
  else if (a[0] == 0 && b[0] != F_SIGN) r[0] = b[0];
  else r[0] = f32_add(a[0], b[0]);
  return 0;
}
int fe_sub(int *r, int *a, int *b) { if (FD) return f64_sub(r, a, b); r[0] = f32_sub(a[0], b[0]); return 0; }
int fe_mul(int *r, int *a, int *b) { if (FD) return f64_mul(r, a, b); r[0] = f32_mul(a[0], b[0]); return 0; }
int fe_div(int *r, int *a, int *b) { if (FD) return f64_div(r, a, b); r[0] = f32_div(a[0], b[0]); return 0; }
int fe_neg(int *r, int *a) { r[0] = a[0]; if (FD) r[1] = a[1] ^ F_SIGN; else r[0] = a[0] ^ F_SIGN; return 0; }
int fe_exp(int *r, int *a) {
  if (FD) { FT[0] = a[0]; FT[1] = a[1]; exp64(FT + 2, FT, EXP_T); r[0] = FT[2]; r[1] = FT[3]; return 0; }
  r[0] = exp32(a[0], EXP_T); return 0;
}
int fe_sig(int *r, int *a) {        /* 1 / (1 + exp(-x)) */
  fe_neg(FT + 4, a); fe_exp(FT + 6, FT + 4); fe_add(FT + 8, FONE, FT + 6); return fe_div(r, FONE, FT + 8);
}
int fe_relu(int *r, int *a) {
  if (FD) { if (!f64_isnan(a) && a[1] >= 0 && !fe_iszero(a)) return fe_copy(r, a); return fe_zero(r); }
  if (a[0] > 0 && !f32_isnan(a[0])) r[0] = a[0]; else r[0] = 0;
  return 0;
}
int fe_from_int(int *r, int i) { if (FD) return f64_from_int(r, i); r[0] = f32_from_int(i); return 0; }


/* ------------------------------------------------------------------ Sqrt / Cos / Sin -------- */
/* For the llmvm-qwen2.5-0.5b step graph (export_qwen05b.py): RMSNorm's Sqrt and RoPE's Cos / Sin.
 * f32_sqrt: correctly rounded binary32 square root (bit-by-bit integer root of the scaled
 *   significand, remainder as sticky bit, then the library's round-to-nearest-even pack).
 * f32_trig: (float) cos / sin computed in binary64 with fdlibm 5.3's argument reduction
 *   (e_rem_pio2.c, the medium path: three-part pi/2, valid for |x| < 2^19 * pi/2) and kernels
 *   (k_sin.c, k_cos.c), every operation one f64_* call in the source's order, then rounded to
 *   binary32.  Larger |x| (positions past ~823,000 in the RoPE angle) stop the runtime. */
int *TRIG; int *TW;
int init_trig() {
  TRIG = malloc(4 * 48); TW = malloc(4 * 64);
  f64_set(TRIG + 0, 1841940611, 1071931184);   /* invpio2 = 0.6366197723675814 */
  f64_set(TRIG + 2, 1413480448, 1073291771);   /* pio2_1 = 1.5707963267341256 */
  f64_set(TRIG + 4, 442655537, 1037087841);    /* pio2_1t = 6.077100506506192e-11 */
  f64_set(TRIG + 6, 442499072, 1037087841);    /* pio2_2 = 6.077100506303966e-11 */
  f64_set(TRIG + 8, 771977331, 1000544650);    /* pio2_2t = 2.0222662487959506e-21 */
  f64_set(TRIG + 10, 771751936, 1000544650);   /* pio2_3 = 2.0222662487111665e-21 */
  f64_set(TRIG + 12, 622873025, 964395930);    /* pio2_3t = 8.4784276603689e-32 */
  f64_set(TRIG + 14, 1431655753, -1077586603); /* S1 = -0.16666666666666632 */
  f64_set(TRIG + 16, 286324902, 1065423121);   /* S2 = 0.00833333333332249 */
  f64_set(TRIG + 18, 432103893, -1087766112);  /* S3 = -0.0001984126982985795 */
  f64_set(TRIG + 20, 1471282813, 1053236707);  /* S4 = 2.7557313707070068e-06 */
  f64_set(TRIG + 22, -1976853269, -1101339162);/* S5 = -2.5050760253406863e-08 */
  f64_set(TRIG + 24, 1523570044, 1038473530);  /* S6 = 1.58969099521155e-10 */
  f64_set(TRIG + 26, 1431655756, 1067799893);  /* C1 = 0.0416666666666666 */
  f64_set(TRIG + 28, 381768055, -1084833428);  /* C2 = -0.001388888888887411 */
  f64_set(TRIG + 30, 432739728, 1056571808);   /* C3 = 2.480158728947673e-05 */
  f64_set(TRIG + 32, -2137238867, -1097695665);/* C4 = -2.7557314351390663e-07 */
  f64_set(TRIG + 34, -1112231484, 1042411166); /* C5 = 2.087572321298175e-09 */
  f64_set(TRIG + 36, -1098368812, -1112999191);/* C6 = -1.1359647557788195e-11 */
  f64_set(TRIG + 38, 0, 1071644672);           /* half = 0.5 */
  f64_set(TRIG + 40, 0, 1072693248);           /* one = 1.0 */
  f64_set(TRIG + 42, 0, 1070727168);           /* 0.28125 */
  return 0;
}

int f32_sqrt(int a) {
  int s; int e; int f; int m; int E; int hi; int lo; int rem; int root; int b; int pr; int p; int sd; int tr;
  s = lsr(a, 31); e = (a >> 23) & 255; f = a & 8388607;
  if (e == 255) { if (f || s) return 2143289344; return a; }     /* NaN, sqrt(-inf); +inf */
  if ((a & 2147483647) == 0) return a;                           /* +-0 */
  if (s) return 2143289344;                                      /* negative: NaN */
  if (e == 0) { sd = clz32(f) - 8; e = 1 - sd; f = (f << sd) & 8388607; }
  m = f | 8388608;                                               /* value = m * 2^(e - 150) */
  E = e - 150;
  if (E & 1) { m = m << 1; E = E - 1; }
  hi = m >> 4; lo = m << 28;                                     /* R = m * 2^28, < 2^54 */
  rem = 0; root = 0; b = 26;
  while (b >= 0) {
    if (2 * b >= 32) pr = (hi >> (2 * b - 32)) & 3; else pr = lsr(lo, 2 * b) & 3;
    rem = (rem << 2) | pr;
    tr = (root << 2) | 1;
    if (rem >= tr) { rem = rem - tr; root = (root << 1) | 1; } else root = root << 1;
    b = b - 1;
  }
  p = 26; if (root < (1 << 26)) p = 25;                          /* root = floor(sqrt(R)) in [2^25, 2^27) */
  /* exponent p + (E - 28) / 2 + 126, written with a non-negative dividend (E >= -174): the c4 VM divides
   * as unsigned 32-bit, so a negative '/' operand gives a different quotient than C (wave-8 refvm REFUTED). */
  return f32_rp(0, p + (E + 224) / 2, (root << (30 - p)) | (rem != 0));
}

int dk_sin(int *r, int *x, int *y, int iy) {    /* fdlibm __kernel_sin(x, y, iy) */
  int *z; int *v; int *q; int *t; int *u;
  z = TW + 20; v = TW + 22; q = TW + 24; t = TW + 26; u = TW + 28;
  if ((x[1] & 2147483647) < 1044381696) { if (f64_to_int(x) == 0) { r[0] = x[0]; r[1] = x[1]; return 0; } }
  f64_mul(z, x, x); f64_mul(v, z, x);
  f64_mul(q, z, TRIG + 24); f64_add(q, TRIG + 22, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 20, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 18, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 16, q);                   /* r = S2+z*(S3+z*(S4+z*(S5+z*S6))) */
  if (iy == 0) { f64_mul(t, z, q); f64_add(t, TRIG + 14, t); f64_mul(t, v, t); return f64_add(r, x, t); }
  f64_mul(t, TRIG + 38, y); f64_mul(u, v, q); f64_sub(t, t, u);  /* half*y - v*r */
  f64_mul(t, z, t); f64_sub(t, t, y);                            /* z*(..) - y */
  f64_mul(u, v, TRIG + 14); f64_sub(t, t, u);                    /* (..) - v*S1 */
  return f64_sub(r, x, t);
}

int dk_cos(int *r, int *x, int *y) {            /* fdlibm __kernel_cos(x, y) */
  int *z; int *q; int *t; int *u; int *hz; int *qx; int ix;
  z = TW + 30; q = TW + 32; t = TW + 34; u = TW + 36; hz = TW + 38; qx = TW + 40;
  ix = x[1] & 2147483647;
  if (ix < 1044381696) { if (f64_to_int(x) == 0) { r[0] = TRIG[40]; r[1] = TRIG[41]; return 0; } }
  f64_mul(z, x, x);
  f64_mul(q, z, TRIG + 36); f64_add(q, TRIG + 34, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 32, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 30, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 28, q);
  f64_mul(q, z, q); f64_add(q, TRIG + 26, q);
  f64_mul(q, z, q);                                              /* r = z*(C1+z*(C2+...+z*C6)) */
  f64_mul(t, z, q); f64_mul(u, x, y); f64_sub(t, t, u);          /* z*r - x*y */
  if (ix < 1070805811) {                                         /* |x| < 0.3 (0x3FD33333) */
    f64_mul(u, TRIG + 38, z); f64_sub(u, u, t); return f64_sub(r, TRIG + 40, u);
  }
  if (ix > 1072234496) { qx[0] = TRIG[42]; qx[1] = TRIG[43]; }  /* 0x3fe90000: qx = 0.28125 */
  else { qx[0] = 0; qx[1] = ix - 2097152; }                     /* x/4 */
  f64_mul(hz, TRIG + 38, z); f64_sub(hz, hz, qx);
  f64_sub(u, TRIG + 40, qx);                                     /* a = one - qx */
  f64_sub(hz, hz, t);
  return f64_sub(r, u, hz);
}

int f32_trig(int a, int want_cos) {             /* (float) cos(a) or sin(a), a binary32 */
  int *x; int *y0; int *y1; int *r; int *w; int *fn; int *t; int *o; int hx; int ix; int n; int j; int i; int neg;
  x = TW; y0 = TW + 2; y1 = TW + 4; r = TW + 6; w = TW + 8; fn = TW + 10; t = TW + 12; o = TW + 14;
  f32_to_f64(x, a);
  hx = x[1]; ix = hx & 2147483647;
  if (ix >= 2146435072) return 2143289344;                       /* inf, NaN: NaN */
  if (ix <= 1072243195) {                                        /* |x| <= pi/4 (0x3fe921fb) */
    y1[0] = 0; y1[1] = 0;
    if (want_cos) dk_cos(o, x, y1); else dk_sin(o, x, y1, 0);
    return f64_to_f32(o);
  }
  if (ix > 1094263291) { printf("Cos/Sin: |x| >= 2^19 * pi/2 not supported\n"); exit(8); }   /* 0x413921fb */
  neg = hx < 0;
  t[0] = x[0]; t[1] = ix;                                        /* |x| */
  f64_mul(w, t, TRIG + 0); f64_add(w, w, TRIG + 38); n = f64_to_int(w);
  f64_from_int(fn, n);
  f64_mul(w, fn, TRIG + 2); f64_sub(r, t, w);                    /* r = t - fn*pio2_1 (exact) */
  f64_mul(w, fn, TRIG + 4);                                      /* w = fn*pio2_1t */
  j = ix >> 20;
  f64_sub(y0, r, w);
  i = j - ((y0[1] >> 20) & 2047);
  if (i > 16) {                                                  /* 2nd iteration, good to 118 bits */
    t[0] = r[0]; t[1] = r[1];
    f64_mul(w, fn, TRIG + 6); f64_sub(r, t, w);
    f64_sub(o, t, r); f64_sub(o, o, w); f64_mul(w, fn, TRIG + 8); f64_sub(w, w, o);
    f64_sub(y0, r, w);
    i = j - ((y0[1] >> 20) & 2047);
    if (i > 49) {                                                /* 3rd iteration, 151 bits */
      t[0] = r[0]; t[1] = r[1];
      f64_mul(w, fn, TRIG + 10); f64_sub(r, t, w);
      f64_sub(o, t, r); f64_sub(o, o, w); f64_mul(w, fn, TRIG + 12); f64_sub(w, w, o);
      f64_sub(y0, r, w);
    }
  }
  f64_sub(y1, r, y0); f64_sub(y1, y1, w);
  if (neg) { y0[1] = y0[1] ^ F_SIGN; y1[1] = y1[1] ^ F_SIGN; n = 0 - n; }
  n = n & 3;
  if (want_cos) {
    if (n == 0) dk_cos(o, y0, y1);
    else if (n == 1) { dk_sin(o, y0, y1, 1); o[1] = o[1] ^ F_SIGN; }
    else if (n == 2) { dk_cos(o, y0, y1); o[1] = o[1] ^ F_SIGN; }
    else dk_sin(o, y0, y1, 1);
  } else {
    if (n == 0) dk_sin(o, y0, y1, 1);
    else if (n == 1) dk_cos(o, y0, y1);
    else if (n == 2) { dk_sin(o, y0, y1, 1); o[1] = o[1] ^ F_SIGN; }
    else { dk_cos(o, y0, y1); o[1] = o[1] ^ F_SIGN; }
  }
  return f64_to_f32(o);
}

/* ------------------------------------------------------------------ input bytes ----- */
char *IN; int IN_LEN;
int rd_u32(int p) {
  return (IN[p] & 255) | ((IN[p + 1] & 255) << 8) | ((IN[p + 2] & 255) << 16) | ((IN[p + 3] & 255) << 24);
}

/* protobuf reader over IN[PB_POS .. end) */
int PB_POS; int VAR_HI;
int pb_varint() {
  int v; int sh; int b; int more;
  v = 0; sh = 0; more = 1; VAR_HI = 0;
  while (more) {
    b = IN[PB_POS] & 255; PB_POS = PB_POS + 1;
    if (sh < 32) v = v | ((b & 127) << sh);
    if (sh >= 28 && (b & 127) >> (32 - sh)) VAR_HI = 1;
    if (sh > 28 && (b & 127)) VAR_HI = 1;
    sh = sh + 7;
    more = b & 128;
  }
  return v;
}

/* ------------------------------------------------------------------ tensors --------- */
int TF; int TI; int TB; int TD;
int MAXT; int NT;
int *t_nptr; int *t_nlen;          /* name: pointer into IN (as int) and length */
int *t_dtype; int *t_rank; int *t_d0; int *t_d1; int *t_data;
int *t_sp; int *t_nnz; int *t_spk; int *t_spj; int *t_spv;  /* sparse constant: row k, col j, value */
int *t_sorted;                     /* sparse constant whose entries are in row-major order (row lookup by bisection) */
int *t_const;
int HB; int *hash_t;

int name_hash(int p, int n) {
  int h; int i;
  h = 5381; i = 0;
  while (i < n) { h = (h * 33 + (IN[p + i] & 255)) & 1048575; i = i + 1; }
  return h & (HB - 1);
}

int name_eq(int p1, int n1, int p2, int n2) {
  int i;
  if (n1 != n2) return 0;
  i = 0;
  while (i < n1) { if (IN[p1 + i] != IN[p2 + i]) return 0; i = i + 1; }
  return 1;
}

int find_tensor(int p, int n) {    /* -1 if absent */
  int h; int t;
  h = name_hash(p, n);
  while (hash_t[h] >= 0) {
    t = hash_t[h];
    if (name_eq(t_nptr[t], t_nlen[t], p, n)) return t;
    h = (h + 1) & (HB - 1);
  }
  return -1;
}

int get_tensor(int p, int n) {
  int h; int t;
  t = find_tensor(p, n);
  if (t >= 0) return t;
  if (NT >= MAXT) { printf("too many tensors\n"); exit(2); }
  t = NT; NT = NT + 1;
  t_nptr[t] = p; t_nlen[t] = n; t_dtype[t] = TF; t_rank[t] = 0; t_d0[t] = 1; t_d1[t] = 1;
  t_data[t] = 0; t_sp[t] = 0; t_const[t] = 0;
  h = name_hash(p, n);
  while (hash_t[h] >= 0) h = (h + 1) & (HB - 1);
  hash_t[h] = t;
  return t;
}

int find_cstr(char *s) {           /* look up a C string name (copied into a scratch area of IN) */
  int n; int t;
  n = 0;
  while (s[n]) { IN[IN_LEN + 8 + n] = s[n]; n = n + 1; }
  t = find_tensor(IN_LEN + 8, n);
  return t;
}

/* arena for per-run intermediates */
int *AR; int AR_TOP; int AR_CAP;
int *ar_alloc(int n) {
  int *p;
  if (AR_TOP + n > AR_CAP) { printf("arena full\n"); exit(3); }
  p = AR + AR_TOP; AR_TOP = AR_TOP + n;
  return p;
}

int numel(int t) { return t_d0[t] * t_d1[t]; }

int set_shape(int t, int rank, int a, int b) {
  t_rank[t] = rank;
  if (rank == 0) { t_d0[t] = 1; t_d1[t] = 1; }
  else if (rank == 1) { t_d0[t] = 1; t_d1[t] = a; }
  else { t_d0[t] = a; t_d1[t] = b; }
}

/* ------------------------------------------------------------------ graph ----------- */
int MAXN; int NN;
int *n_op; int *n_nin; int *n_in; int *n_out; int *n_axis; int *n_keep; int *n_to; int *n_axes;
int OP_ADD; int OP_SUB; int OP_MUL; int OP_DIV; int OP_MAX; int OP_MIN; int OP_MOD; int OP_NEG;
int OP_EXP; int OP_SIG; int OP_RELU; int OP_MATMUL; int OP_TRANS; int OP_GATHER; int OP_CONCAT;
int OP_UNSQ; int OP_CAST; int OP_WHERE; int OP_GE; int OP_RMAX; int OP_RSUM; int OP_ARGMAX; int OP_ID;
int OP_SQRT; int OP_COS; int OP_SIN;

int streq_in(int p, int n, char *s) {
  int i;
  i = 0;
  while (i < n) { if (s[i] == 0 || IN[p + i] != s[i]) return 0; i = i + 1; }
  return s[n] == 0;
}

int op_code(int p, int n) {
  if (streq_in(p, n, "Add")) return OP_ADD;
  if (streq_in(p, n, "Sub")) return OP_SUB;
  if (streq_in(p, n, "Mul")) return OP_MUL;
  if (streq_in(p, n, "Div")) return OP_DIV;
  if (streq_in(p, n, "Max")) return OP_MAX;
  if (streq_in(p, n, "Min")) return OP_MIN;
  if (streq_in(p, n, "Mod")) return OP_MOD;
  if (streq_in(p, n, "Neg")) return OP_NEG;
  if (streq_in(p, n, "Exp")) return OP_EXP;
  if (streq_in(p, n, "Sigmoid")) return OP_SIG;
  if (streq_in(p, n, "Relu")) return OP_RELU;
  if (streq_in(p, n, "MatMul")) return OP_MATMUL;
  if (streq_in(p, n, "Transpose")) return OP_TRANS;
  if (streq_in(p, n, "Gather")) return OP_GATHER;
  if (streq_in(p, n, "Concat")) return OP_CONCAT;
  if (streq_in(p, n, "Unsqueeze")) return OP_UNSQ;
  if (streq_in(p, n, "Cast")) return OP_CAST;
  if (streq_in(p, n, "Where")) return OP_WHERE;
  if (streq_in(p, n, "GreaterOrEqual")) return OP_GE;
  if (streq_in(p, n, "ReduceMax")) return OP_RMAX;
  if (streq_in(p, n, "ReduceSum")) return OP_RSUM;
  if (streq_in(p, n, "ArgMax")) return OP_ARGMAX;
  if (streq_in(p, n, "Identity")) return OP_ID;
  if (streq_in(p, n, "Sqrt")) return OP_SQRT;
  if (streq_in(p, n, "Cos")) return OP_COS;
  if (streq_in(p, n, "Sin")) return OP_SIN;
  printf("unsupported op: ");
  while (n > 0) { printf("%c", IN[p]); p = p + 1; n = n - 1; }
  printf("\n");
  exit(4);
  return -1;
}

int i64_at(int p) {                /* little-endian int64 at IN[p], saturated to 32 bits */
  int lo; int hi;
  lo = rd_u32(p); hi = rd_u32(p + 4);
  if (hi == 0 && lo >= 0) return lo;
  if (hi == -1 && lo < 0) return lo;
  if (hi >= 0) return ~F_SIGN;
  return F_SIGN;
}

/* TensorProto -> tensor t (dims, data_type, raw_data, name).  Returns the tensor id. */
int T_DIMS0; int T_DIMS1; int T_RANK;
int parse_tensor(int end, int want_t) {
  int f; int wt; int len; int dt; int rawp; int rawn; int namep; int namen; int t; int n; int i; int *d;
  dt = 0; rawp = 0; rawn = 0; namep = 0; namen = 0; T_RANK = 0; T_DIMS0 = 1; T_DIMS1 = 1;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 0) {
      n = pb_varint();
      if (f == 1) { if (T_RANK == 0) T_DIMS0 = n; else T_DIMS1 = n; T_RANK = T_RANK + 1; }
      else if (f == 2) dt = n;
    } else if (wt == 2) {
      len = pb_varint();
      if (f == 9) { rawp = PB_POS; rawn = len; }
      else if (f == 8) { namep = PB_POS; namen = len; }
      else if (f == 1) {            /* packed dims */
        i = PB_POS + len;
        while (PB_POS < i) { n = pb_varint(); if (T_RANK == 0) T_DIMS0 = n; else T_DIMS1 = n; T_RANK = T_RANK + 1; }
      }
      PB_POS = PB_POS + len;
    } else if (wt == 5) PB_POS = PB_POS + 4;
    else if (wt == 1) PB_POS = PB_POS + 8;
  }
  if (want_t >= 0) t = want_t; else t = get_tensor(namep, namen);
  t_dtype[t] = dt; t_const[t] = 1;
  set_shape(t, T_RANK, T_DIMS0, T_DIMS1);
  n = numel(t);
  if (T_RANK == 1 && n == 0) n = 0;
  if (T_RANK > 2) { printf("rank > 2 initializer\n"); exit(5); }
  d = malloc(8 * (n + 1));
  i = 0;
  while (i < n) {
    if (dt == TF) d[i] = rd_u32(rawp + 4 * i);
    else if (dt == TD) { d[2 * i] = rd_u32(rawp + 8 * i); d[2 * i + 1] = rd_u32(rawp + 8 * i + 4); }
    else if (dt == TI) d[i] = i64_at(rawp + 8 * i);
    else if (dt == TB) d[i] = IN[rawp + i] & 255;
    else { printf("unsupported dtype %d\n", dt); exit(5); }
    i = i + 1;
  }
  t_data[t] = (int)d;
  return t;
}

int parse_sparse(int end) {
  int f; int wt; int len; int vals; int inds; int nd; int d0; int d1; int sub; int n; int i; int idx; int *vd; int *id;
  vals = -1; inds = -1; nd = 0; d0 = 1; d1 = 1;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 0) { n = pb_varint(); if (f == 3) { if (nd == 0) d0 = n; else d1 = n; nd = nd + 1; } }
    else if (wt == 2) {
      len = pb_varint(); sub = PB_POS + len;
      if (f == 1) { vals = parse_tensor(sub, -1); }
      else if (f == 2) { inds = get_tensor(0, 0); parse_tensor(sub, inds); }
      else if (f == 3) { while (PB_POS < sub) { n = pb_varint(); if (nd == 0) d0 = n; else d1 = n; nd = nd + 1; } }
      PB_POS = sub;
    } else if (wt == 5) PB_POS = PB_POS + 4;
    else if (wt == 1) PB_POS = PB_POS + 8;
  }
  if (nd != 2 || t_rank[inds] != 1) { printf("sparse initializer: only rank 2, linear indices\n"); exit(6); }
  n = t_d1[vals];
  t_sp[vals] = 1; t_nnz[vals] = n;
  set_shape(vals, 2, d0, d1);
  vd = (int *)t_data[vals]; id = (int *)t_data[inds];
  t_spk[vals] = (int)malloc(4 * (n + 1)); t_spj[vals] = (int)malloc(4 * (n + 1)); t_spv[vals] = (int)vd;
  i = 0;
  while (i < n) {
    idx = id[i];
    ((int *)t_spk[vals])[i] = idx / d1;
    ((int *)t_spj[vals])[i] = idx - (idx / d1) * d1;
    i = i + 1;
  }
  t_data[vals] = 0;
  t_sorted[vals] = 1; i = 1;
  while (i < n) { if (((int *)t_spk[vals])[i] < ((int *)t_spk[vals])[i - 1]) t_sorted[vals] = 0; i = i + 1; }
}

int *NODE_IN_POOL; int NIP;
int parse_node(int end) {
  int f; int wt; int len; int sub; int k; int nm; int ai; int nn; int af; int awt; int ap; int al; int t;
  k = NN; NN = NN + 1;
  n_nin[k] = 0; n_in[k] = NIP; n_axis[k] = 0; n_keep[k] = 1; n_to[k] = 0; n_axes[k] = 0; n_out[k] = -1;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 2) {
      len = pb_varint(); sub = PB_POS + len;
      if (f == 1) { NODE_IN_POOL[NIP] = get_tensor(PB_POS, len); NIP = NIP + 1; n_nin[k] = n_nin[k] + 1; }
      else if (f == 2) { n_out[k] = get_tensor(PB_POS, len); }
      else if (f == 4) { n_op[k] = op_code(PB_POS, len); }
      else if (f == 5) {            /* AttributeProto */
        nm = 0; nn = 0; ai = 0;
        while (PB_POS < sub) {
          af = pb_varint(); awt = af & 7; af = lsr(af, 3);
          if (awt == 0) { t = pb_varint(); if (af == 3 || af == 8) ai = t; }
          else if (awt == 2) {
            al = pb_varint(); ap = PB_POS;
            if (af == 1) { nm = ap; nn = al; }
            if (af == 8) { PB_POS = ap; ai = pb_varint(); }   /* packed ints: first */
            PB_POS = ap + al;
          } else if (awt == 5) PB_POS = PB_POS + 4;
          else if (awt == 1) PB_POS = PB_POS + 8;
        }
        if (streq_in(nm, nn, "axis")) n_axis[k] = ai;
        else if (streq_in(nm, nn, "keepdims")) n_keep[k] = ai;
        else if (streq_in(nm, nn, "to")) n_to[k] = ai;
        else if (streq_in(nm, nn, "axes")) n_axes[k] = ai;
      }
      PB_POS = sub;
    } else if (wt == 0) pb_varint();
    else if (wt == 5) PB_POS = PB_POS + 4;
    else if (wt == 1) PB_POS = PB_POS + 8;
  }
  if (n_op[k] == OP_ARGMAX) { if (n_keep[k] == 1) { printf("ArgMax keepdims=1 unsupported\n"); exit(6); } }
}

int parse_input(int end) {          /* GraphProto.input ValueInfoProto: register the name (an input no node reads) */
  int f; int wt; int len;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 2) { len = pb_varint(); if (f == 1) get_tensor(PB_POS, len); PB_POS = PB_POS + len; }
    else if (wt == 0) pb_varint();
    else if (wt == 5) PB_POS = PB_POS + 4;
    else if (wt == 1) PB_POS = PB_POS + 8;
  }
}

int parse_graph(int end) {
  int f; int wt; int len; int sub;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 2) {
      len = pb_varint(); sub = PB_POS + len;
      if (f == 1) parse_node(sub);
      else if (f == 11) parse_input(sub);
      else if (f == 5) parse_tensor(sub, -1);
      else if (f == 15) parse_sparse(sub);
      PB_POS = sub;
    } else if (wt == 0) pb_varint();
    else if (wt == 5) PB_POS = PB_POS + 4;
    else if (wt == 1) PB_POS = PB_POS + 8;
  }
}

/* metadata_props "c4onnx.head_select" = "f0 g0 f1 g1 ..." (decimal; flag lane and dominance gap
 * per head, graph order): the host-side row-selection data, carried in the model file. */
int MD_N; int *MD_V;
/* metadata_props "c4onnx.qwen05b" = "readout_layer readout_group vbase anchor_base n_anchors w_tail":
 * the step graph is llmvm-qwen2.5-0.5b (export_qwen05b.py); the driver then builds the v5 prompt and
 * applies the v5 eviction policy (q5_* below). */
int Q5N; int *Q5V;
int parse_ints(int vp, int vn, int *out) {
  int q; int n; int neg; int v; int c;
  n = 0; q = 0;
  while (q < vn) {
    while (q < vn && IN[vp + q] == ' ') q = q + 1;
    if (q < vn) {
      neg = 0; v = 0;
      if (IN[vp + q] == '-') { neg = 1; q = q + 1; }
      c = IN[vp + q];
      while (q < vn && c >= '0' && c <= '9') { v = v * 10 + (c - '0'); q = q + 1; if (q < vn) c = IN[vp + q]; }
      if (neg) v = -v;
      out[n] = v; n = n + 1;
    }
  }
  return n;
}
int parse_meta(int end) {
  int f; int wt; int len; int kp; int kn; int vp; int vn;
  kp = 0; kn = 0; vp = 0; vn = 0;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 2) {
      len = pb_varint();
      if (f == 1) { kp = PB_POS; kn = len; }
      if (f == 2) { vp = PB_POS; vn = len; }
      PB_POS = PB_POS + len;
    } else if (wt == 0) pb_varint();
  }
  if (streq_in(kp, kn, "c4onnx.head_select")) { MD_V = malloc(4 * vn + 4); MD_N = parse_ints(vp, vn, MD_V); }
  if (streq_in(kp, kn, "c4onnx.qwen05b")) { Q5V = malloc(4 * vn + 4); Q5N = parse_ints(vp, vn, Q5V); }
  return 0;
}

int parse_model(int start, int end) {
  int f; int wt; int len; int sub;
  PB_POS = start; MD_N = 0; Q5N = 0;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 2) {
      len = pb_varint(); sub = PB_POS + len;
      if (f == 7) parse_graph(sub);
      else if (f == 14) parse_meta(sub);
      PB_POS = sub;
    } else if (wt == 0) pb_varint();
    else if (wt == 5) PB_POS = PB_POS + 4;
    else if (wt == 1) PB_POS = PB_POS + 8;
  }
}

/* ------------------------------------------------------------------ kernels --------- */
int cpy(int *d, int *s, int n) { int i; i = 0; while (i < n) { d[i] = s[i]; i = i + 1; } return 0; }
int ew(int t) { if (t_dtype[t] == TD) return 2; return 1; }      /* words per element */
int isfl(int t) { return t_dtype[t] == TF || t_dtype[t] == TD; }

int ibin(int op, int a, int b) {
  if (op == OP_ADD) return a + b;
  if (op == OP_SUB) return a - b;
  if (op == OP_MUL) return a * b;
  if (op == OP_MAX) { if (a >= b) return a; return b; }
  if (op == OP_MIN) { if (a <= b) return a; return b; }
  if (op == OP_MOD) { if (a < 0 || b <= 0) { printf("Mod: negative operand\n"); exit(7); } return a % b; }
  if (op == OP_GE) return a >= b;
  printf("bad int binary op\n"); exit(7);
  return 0;
}

int fbin(int op, int *r, int *a, int *b) {
  if (op == OP_ADD) return fe_add(r, a, b);
  if (op == OP_SUB) return fe_sub(r, a, b);
  if (op == OP_MUL) return fe_mul(r, a, b);
  if (op == OP_DIV) return fe_div(r, a, b);
  if (op == OP_MAX) { if (fe_ge(a, b)) return fe_copy(r, a); return fe_copy(r, b); }
  if (op == OP_MIN) { if (fe_ge(b, a)) return fe_copy(r, a); return fe_copy(r, b); }
  printf("bad float binary op\n"); exit(7);
  return 0;
}

int run_binary(int k, int a, int b, int o) {
  int r0; int r1; int i; int j; int *A; int *B; int *O; int ai; int bj; int isf; int op; int rk; int w; int wo;
  op = n_op[k];
  r0 = t_d0[a]; if (t_d0[b] > r0) r0 = t_d0[b];
  r1 = t_d1[a]; if (t_d1[b] > r1) r1 = t_d1[b];
  if (t_d0[a] == 0 || t_d0[b] == 0) r0 = 0;
  if (t_d1[a] == 0 || t_d1[b] == 0) r1 = 0;
  rk = t_rank[a]; if (t_rank[b] > rk) rk = t_rank[b];
  if (rk == 2) set_shape(o, 2, r0, r1); else if (rk == 1) set_shape(o, 1, r1, 0); else set_shape(o, 0, 0, 0);
  isf = isfl(a); w = ew(a);
  if (op == OP_GE) t_dtype[o] = TB; else t_dtype[o] = t_dtype[a];
  wo = ew(o);
  A = (int *)t_data[a]; B = (int *)t_data[b];
  O = ar_alloc(r0 * r1 * wo + 1); t_data[o] = (int)O;
  i = 0;
  while (i < r0) {
    j = 0;
    while (j < r1) {
      ai = 0; if (t_d0[a] > 1) ai = i * t_d1[a]; if (t_d1[a] > 1) ai = ai + j;
      bj = 0; if (t_d0[b] > 1) bj = i * t_d1[b]; if (t_d1[b] > 1) bj = bj + j;
      if (isf) {
        if (op == OP_GE) O[i * r1 + j] = fe_ge(A + ai * w, B + bj * w);
        else fbin(op, O + (i * r1 + j) * w, A + ai * w, B + bj * w);
      }
      else O[i * r1 + j] = ibin(op, A[ai], B[bj]);
      j = j + 1;
    }
    i = i + 1;
  }
}

int run_unary(int k, int a, int o) {
  int n; int i; int *A; int *O; int op; int w;
  op = n_op[k];
  t_rank[o] = t_rank[a]; t_d0[o] = t_d0[a]; t_d1[o] = t_d1[a]; t_dtype[o] = t_dtype[a];
  n = numel(a); A = (int *)t_data[a];
  if (op == OP_ID) { t_data[o] = (int)A; return 0; }
  if (op == OP_CAST) {
    if (n_to[k] != TF && n_to[k] != TD) { printf("Cast to %d unsupported\n", n_to[k]); exit(8); }
    t_dtype[o] = n_to[k]; w = ew(o);
    O = ar_alloc(n * w + 1); t_data[o] = (int)O;
    i = 0;
    if (!isfl(a)) { setfd(w - 1); while (i < n) { fe_from_int(O + i * w, A[i]); i = i + 1; } return 0; }
    if (ew(a) == w) { while (i < n) { cpy(O + i * w, A + i * w, w); i = i + 1; } return 0; }
    if (w == 1) { while (i < n) { O[i] = f64_to_f32(A + 2 * i); i = i + 1; } return 0; }
    while (i < n) { f32_to_f64(O + 2 * i, A[i]); i = i + 1; }
    return 0;
  }
  w = ew(a);
  O = ar_alloc(n * w + 1); t_data[o] = (int)O;
  i = 0;
  while (i < n) {
    if (op == OP_NEG) { if (isfl(a)) fe_neg(O + i * w, A + i * w); else O[i] = -A[i]; }
    else if (op == OP_EXP) fe_exp(O + i * w, A + i * w);
    else if (op == OP_SIG) fe_sig(O + i * w, A + i * w);
    else if (op == OP_RELU) fe_relu(O + i * w, A + i * w);
    else if (op == OP_SQRT || op == OP_COS || op == OP_SIN) {
      if (FD) { printf("Sqrt/Cos/Sin: binary32 graphs only\n"); exit(8); }
      if (op == OP_SQRT) O[i] = f32_sqrt(A[i]); else O[i] = f32_trig(A[i], op == OP_COS);
    }
    else { printf("bad unary\n"); exit(8); }
    i = i + 1;
  }
}

int run_matmul(int a, int b, int o) {
  int n; int kk; int m; int i; int j; int q; int *A; int *B; int *O; int *av; int nz; int *SK; int *SJ; int *SV; int *row; int *P;
  n = t_d0[a]; kk = t_d1[a]; m = t_d1[b];
  if (t_rank[a] != 2 || t_rank[b] != 2 || t_d0[b] != kk) { printf("MatMul shape\n"); exit(9); }
  set_shape(o, 2, n, m); t_dtype[o] = t_dtype[a];
  O = ar_alloc(n * m * W + 1); t_data[o] = (int)O;
  A = (int *)t_data[a]; P = FT + 10;
  i = 0; while (i < n * m * W) { O[i] = 0; i = i + 1; }
  if (t_sp[b]) {
    SK = (int *)t_spk[b]; SJ = (int *)t_spj[b]; SV = (int *)t_spv[b]; nz = t_nnz[b];
    i = 0;
    while (i < n) {
      row = O + i * m * W;
      q = 0;
      while (q < nz) {
        av = A + (i * kk + SK[q]) * W;
        if (!fe_iszero(av)) { fe_mul(P, av, SV + q * W); fe_add(row + SJ[q] * W, row + SJ[q] * W, P); }
        q = q + 1;
      }
      i = i + 1;
    }
    return 0;
  }
  B = (int *)t_data[b];
  i = 0;
  while (i < n) {
    q = 0;
    while (q < kk) {
      av = A + (i * kk + q) * W;
      if (!fe_iszero(av)) {
        j = 0;
        while (j < m) { fe_mul(P, av, B + (q * m + j) * W); fe_add(O + (i * m + j) * W, O + (i * m + j) * W, P); j = j + 1; }
      }
      q = q + 1;
    }
    i = i + 1;
  }
}

int run_transpose(int a, int o) {
  int i; int j; int r; int c; int *A; int *O; int w;
  r = t_d0[a]; c = t_d1[a]; w = ew(a);
  set_shape(o, 2, c, r); t_dtype[o] = t_dtype[a];
  A = (int *)t_data[a]; O = ar_alloc(r * c * w + 1); t_data[o] = (int)O;
  i = 0; while (i < r) { j = 0; while (j < c) { cpy(O + (j * r + i) * w, A + (i * c + j) * w, w); j = j + 1; } i = i + 1; }
}

int run_gather(int k, int a, int b, int o) {
  int ni; int i; int c; int r; int *A; int *I; int *O; int q; int *SK; int *SJ; int *SV; int w; int j;
  I = (int *)t_data[b]; ni = t_d1[b]; w = ew(a);
  if (t_rank[b] != 1) { printf("Gather: rank-1 indices only\n"); exit(10); }
  t_dtype[o] = t_dtype[a];
  if (n_axis[k] == 0 && t_rank[a] == 1) {
    A = (int *)t_data[a];
    set_shape(o, 1, ni, 0); O = ar_alloc(ni * w + 1); t_data[o] = (int)O;
    i = 0; while (i < ni) { cpy(O + i * w, A + I[i] * w, w); i = i + 1; }
    return 0;
  }
  if (n_axis[k] == 0) {
    c = t_d1[a];
    set_shape(o, 2, ni, c); O = ar_alloc(ni * c * w + 1); t_data[o] = (int)O;
    if (t_sp[a]) {
      i = 0; while (i < ni * c * w) { O[i] = 0; i = i + 1; }
      SK = (int *)t_spk[a]; SJ = (int *)t_spj[a]; SV = (int *)t_spv[a];
      i = 0;
      while (i < ni) {
        if (t_sorted[a]) {          /* first entry of row I[i] by bisection; same entries, same result */
          q = 0; j = t_nnz[a];
          while (q < j) { r = (q + j) / 2; if (SK[r] < I[i]) q = r + 1; else j = r; }
          while (q < t_nnz[a] && SK[q] == I[i]) { cpy(O + (i * c + SJ[q]) * w, SV + q * w, w); q = q + 1; }
        } else {
          q = 0;
          while (q < t_nnz[a]) { if (SK[q] == I[i]) cpy(O + (i * c + SJ[q]) * w, SV + q * w, w); q = q + 1; }
        }
        i = i + 1;
      }
      return 0;
    }
    A = (int *)t_data[a];
    i = 0; while (i < ni) { cpy(O + i * c * w, A + I[i] * c * w, c * w); i = i + 1; }
    return 0;
  }
  if (n_axis[k] == 1 && t_rank[a] == 2 && !t_sp[a]) {
    r = t_d0[a]; c = t_d1[a]; A = (int *)t_data[a];
    set_shape(o, 2, r, ni); O = ar_alloc(r * ni * w + 1); t_data[o] = (int)O;
    i = 0; while (i < r) { j = 0; while (j < ni) { cpy(O + (i * ni + j) * w, A + (i * c + I[j]) * w, w); j = j + 1; } i = i + 1; }
    return 0;
  }
  printf("Gather: unsupported case\n"); exit(10);
}

int run_concat(int k, int o) {
  int ax; int q; int t; int tot; int r; int c; int off; int i; int *O; int *A; int ni; int w;
  ax = n_axis[k]; ni = n_nin[k];
  t = NODE_IN_POOL[n_in[k]];
  t_dtype[o] = t_dtype[NODE_IN_POOL[n_in[k] + ni - 1]];
  w = ew(o);
  if (t_rank[t] == 1) {
    tot = 0; q = 0; while (q < ni) { tot = tot + t_d1[NODE_IN_POOL[n_in[k] + q]]; q = q + 1; }
    set_shape(o, 1, tot, 0); O = ar_alloc(tot * w + 1); t_data[o] = (int)O;
    off = 0; q = 0;
    while (q < ni) {
      t = NODE_IN_POOL[n_in[k] + q]; A = (int *)t_data[t];
      cpy(O + off * w, A, t_d1[t] * w);
      off = off + t_d1[t]; q = q + 1;
    }
    return 0;
  }
  if (ax == 0) {
    tot = 0; q = 0; while (q < ni) { tot = tot + t_d0[NODE_IN_POOL[n_in[k] + q]]; q = q + 1; }
    c = t_d1[NODE_IN_POOL[n_in[k] + ni - 1]];        /* an empty cache may carry width 0 */
    set_shape(o, 2, tot, c); O = ar_alloc(tot * c * w + 1); t_data[o] = (int)O;
    off = 0; q = 0;
    while (q < ni) {
      t = NODE_IN_POOL[n_in[k] + q]; A = (int *)t_data[t];
      cpy(O + off * w, A, t_d0[t] * c * w);
      off = off + t_d0[t] * c; q = q + 1;
    }
    return 0;
  }
  r = t_d0[t];
  tot = 0; q = 0; while (q < ni) { tot = tot + t_d1[NODE_IN_POOL[n_in[k] + q]]; q = q + 1; }
  set_shape(o, 2, r, tot); O = ar_alloc(r * tot * w + 1); t_data[o] = (int)O;
  off = 0; q = 0;
  while (q < ni) {
    t = NODE_IN_POOL[n_in[k] + q]; A = (int *)t_data[t]; c = t_d1[t];
    i = 0; while (i < r) { cpy(O + (i * tot + off) * w, A + i * c * w, c * w); i = i + 1; }
    off = off + c; q = q + 1;
  }
}

int run_reduce(int k, int a, int o) {
  int r; int c; int i; int j; int *A; int *O; int ax; int *acc;
  ax = n_axes[k];
  if (n_op[k] == OP_RSUM) ax = ((int *)t_data[NODE_IN_POOL[n_in[k] + 1]])[0];
  if (t_rank[a] != 2 || ax != 1 || n_keep[k] != 1) { printf("Reduce: only axis 1 keepdims\n"); exit(11); }
  r = t_d0[a]; c = t_d1[a]; A = (int *)t_data[a];
  set_shape(o, 2, r, 1); t_dtype[o] = t_dtype[a]; O = ar_alloc(r * W + 1); t_data[o] = (int)O;
  i = 0;
  while (i < r) {
    acc = O + i * W;
    if (n_op[k] == OP_RMAX) { fe_ninf(acc); j = 0; while (j < c) { if (!fe_ge(acc, A + (i * c + j) * W)) fe_copy(acc, A + (i * c + j) * W); j = j + 1; } }
    else { fe_zero(acc); j = 0; while (j < c) { fe_add(acc, acc, A + (i * c + j) * W); j = j + 1; } }
    i = i + 1;
  }
}

int run_where(int c, int a, int b, int o) {
  int r0; int r1; int i; int j; int *C; int *A; int *B; int *O; int ci; int ai; int bi; int w;
  r0 = t_d0[c]; if (t_d0[a] > r0) r0 = t_d0[a]; if (t_d0[b] > r0) r0 = t_d0[b];
  r1 = t_d1[c]; if (t_d1[a] > r1) r1 = t_d1[a]; if (t_d1[b] > r1) r1 = t_d1[b];
  set_shape(o, 2, r0, r1); t_dtype[o] = t_dtype[a]; w = ew(a);
  C = (int *)t_data[c]; A = (int *)t_data[a]; B = (int *)t_data[b];
  O = ar_alloc(r0 * r1 * w + 1); t_data[o] = (int)O;
  i = 0;
  while (i < r0) {
    j = 0;
    while (j < r1) {
      ci = 0; if (t_d0[c] > 1) ci = i * t_d1[c]; if (t_d1[c] > 1) ci = ci + j;
      ai = 0; if (t_d0[a] > 1) ai = i * t_d1[a]; if (t_d1[a] > 1) ai = ai + j;
      bi = 0; if (t_d0[b] > 1) bi = i * t_d1[b]; if (t_d1[b] > 1) bi = bi + j;
      if (C[ci]) cpy(O + (i * r1 + j) * w, A + ai * w, w); else cpy(O + (i * r1 + j) * w, B + bi * w, w);
      j = j + 1;
    }
    i = i + 1;
  }
}

int run_argmax(int a, int o) {
  int r; int c; int i; int j; int best; int *A; int *O;
  r = t_d0[a]; c = t_d1[a]; A = (int *)t_data[a];
  set_shape(o, 1, r, 0); t_dtype[o] = TI; O = ar_alloc(r + 1); t_data[o] = (int)O;
  i = 0;
  while (i < r) {
    best = 0; j = 1;
    while (j < c) { if (fe_gt(A + (i * c + j) * W, A + (i * c + best) * W)) best = j; j = j + 1; }
    O[i] = best; i = i + 1;
  }
}

int run_unsqueeze(int k, int a, int o) {
  int ax;
  ax = ((int *)t_data[NODE_IN_POOL[n_in[k] + 1]])[0];
  if (t_rank[a] != 1) { printf("Unsqueeze: rank-1 input only\n"); exit(12); }
  t_dtype[o] = t_dtype[a]; t_data[o] = t_data[a];
  if (ax == 0) set_shape(o, 2, 1, t_d1[a]); else set_shape(o, 2, t_d1[a], 1);
}

int densify(int t) {              /* a sparse constant read by an op without a sparse kernel */
  int n; int i; int *d; int *SK; int *SJ; int *SV; int w;
  if (!t_sp[t] || t_data[t]) return 0;
  n = numel(t); w = ew(t); d = malloc(4 * n * w + 4);
  i = 0; while (i < n * w) { d[i] = 0; i = i + 1; }
  SK = (int *)t_spk[t]; SJ = (int *)t_spj[t]; SV = (int *)t_spv[t];
  i = 0; while (i < t_nnz[t]) { cpy(d + (SK[i] * t_d1[t] + SJ[i]) * w, SV + i * w, w); i = i + 1; }
  t_data[t] = (int)d;
  return 0;
}

int run_graph() {
  int k; int op; int a; int b; int o; int q; int fd;
  k = 0;
  while (k < NN) {
    op = n_op[k]; o = n_out[k];
    a = NODE_IN_POOL[n_in[k]];
    if (n_nin[k] > 1) b = NODE_IN_POOL[n_in[k] + 1]; else b = -1;
    q = 0; fd = -1;
    while (q < n_nin[k]) {
      if (fd < 0 && isfl(NODE_IN_POOL[n_in[k] + q])) fd = t_dtype[NODE_IN_POOL[n_in[k] + q]] == TD;
      q = q + 1;
    }
    if (fd < 0) fd = GFD;
    setfd(fd);
    q = 0;
    while (q < n_nin[k]) {
      if (!(op == OP_MATMUL && q == 1) && !(op == OP_GATHER && q == 0)) densify(NODE_IN_POOL[n_in[k] + q]);
      q = q + 1;
    }
    if (op == OP_MATMUL) run_matmul(a, b, o);
    else if (op == OP_GATHER) run_gather(k, a, b, o);
    else if (op == OP_CONCAT) run_concat(k, o);
    else if (op == OP_TRANS) run_transpose(a, o);
    else if (op == OP_UNSQ) run_unsqueeze(k, a, o);
    else if (op == OP_WHERE) run_where(a, b, NODE_IN_POOL[n_in[k] + 2], o);
    else if (op == OP_RMAX || op == OP_RSUM) run_reduce(k, a, o);
    else if (op == OP_ARGMAX) run_argmax(a, o);
    else if (op == OP_NEG || op == OP_EXP || op == OP_SIG || op == OP_RELU || op == OP_CAST || op == OP_ID
             || op == OP_SQRT || op == OP_COS || op == OP_SIN) run_unary(k, a, o);
    else run_binary(k, a, b, o);
    k = k + 1;
  }
  setfd(GFD);
}

/* ------------------------------------------------------------------ driver ---------- */
/* Streaming KV interface (onnx_export.export(kv=True), the canonical step graph): per head i
 * inputs pp<i> int64 [P_i], pk<i> [P_i, dk], pv<i> [P_i, dv]; outputs ko<i>, vo<i> = the chunk's
 * own keys / values.  The host side (this driver) only chooses which rows stay cached; here it
 * keeps every row (the dense evaluator's semantics). */
int NH; int *h_pp; int *h_pk; int *h_pv; int *h_ko; int *h_vo; int *h_dk; int *h_dv;
int *c_pos; int *c_k; int *c_v; int *c_cap; int *c_row; int ROW;
int POLICY; int *h_flag; int *h_gap; int *c_n;
int T_TOK; int T_POS; int T_NEXT; int POS;
int *tokbuf; int *posbuf;
char *NAMEBUF;

int find_idx(char *pre, int i) {   /* tensor named <pre><i>, -1 if absent */
  int n; int d; int q; int t;
  n = 0;
  while (pre[n]) { IN[IN_LEN + 8 + n] = pre[n]; n = n + 1; }
  d = 1; while (d * 10 <= i) d = d * 10;
  while (d > 0) { q = i / d; IN[IN_LEN + 8 + n] = '0' + q; n = n + 1; i = i - q * d; d = d / 10; }
  t = find_tensor(IN_LEN + 8, n);
  return t;
}

int setup_io() {
  int i; int CAP;
  T_TOK = find_cstr("tokens"); T_POS = find_cstr("positions"); T_NEXT = find_cstr("next");
  if (T_TOK < 0 || T_POS < 0 || T_NEXT < 0) { printf("graph lacks tokens/positions/next\n"); exit(13); }
  h_pp = malloc(4 * 1024); h_pk = malloc(4 * 1024); h_pv = malloc(4 * 1024); h_ko = malloc(4 * 1024);
  h_vo = malloc(4 * 1024); h_dk = malloc(4 * 1024); h_dv = malloc(4 * 1024);
  c_pos = malloc(4 * 1024); c_k = malloc(4 * 1024); c_v = malloc(4 * 1024); c_cap = malloc(4 * 1024);
  c_n = malloc(4 * 1024); h_flag = malloc(4 * 1024); h_gap = malloc(4 * 1024); c_row = malloc(4 * 1024); ROW = 0;
  NH = 0;
  while (NH < 1024 && find_idx("pk", NH) >= 0) {
    i = NH;
    h_pp[i] = find_idx("pp", i); h_pk[i] = find_idx("pk", i); h_pv[i] = find_idx("pv", i);
    h_ko[i] = find_idx("ko", i); h_vo[i] = find_idx("vo", i);
    if (h_pp[i] < 0 || h_pv[i] < 0 || h_ko[i] < 0 || h_vo[i] < 0) { printf("incomplete KV interface\n"); exit(13); }
    NH = NH + 1;
  }
  tokbuf = malloc(8); posbuf = malloc(8);
  t_dtype[T_TOK] = TI; set_shape(T_TOK, 1, 1, 0); t_data[T_TOK] = (int)tokbuf;
  t_dtype[T_POS] = TI; set_shape(T_POS, 1, 1, 0); t_data[T_POS] = (int)posbuf;
  CAP = 256;
  i = 0;
  while (i < NH) {
    c_cap[i] = CAP; h_dk[i] = 0; h_dv[i] = 0;
    c_pos[i] = (int)malloc(4 * CAP); c_row[i] = (int)malloc(4 * CAP); c_k[i] = 0; c_v[i] = 0; c_n[i] = 0;
    t_dtype[h_pp[i]] = TI; t_dtype[h_pk[i]] = TF + FD * (TD - TF); t_dtype[h_pv[i]] = TF + FD * (TD - TF);
    i = i + 1;
  }
}

int *grow(int p, int nw_old, int nw_new) {
  int *a; int *s; int j;
  a = malloc(4 * nw_new + 4); s = (int *)p; j = 0;
  while (j < nw_old) { a[j] = s[j]; j = j + 1; }
  return a;
}

/* Row selection (the host's only power over the cache).  Policy 0: keep every row (dense).
 * Policy 1 (flag 64 + per-head metadata): keep only support rows (the head's flag lane of the key
 * is non-zero; every other row has softmax1 weight exactly 0), and on heads with a dominance gap g
 * drop a cached row x once a row e with a bit-identical key arrives with e - x >= g -- the proven
 * (D) rule of evict.py / batch_u.HC (cam heads: support only, no (D)/(Z) here). */

int keep_row(int i, int *k, int dk) {
  if (!POLICY || h_flag[i] < 0) return 1;
  return !fe_iszero(k + h_flag[i] * W);
}

int dominate(int i, int *k, int dk, int dv) {   /* (D): drop rows dominated by the new key */
  int r; int w; int j; int same; int *K; int *V; int *P;
  if (!POLICY || h_gap[i] <= 0) return 0;
  K = (int *)c_k[i]; V = (int *)c_v[i]; P = (int *)c_pos[i];
  r = 0; w = 0;
  while (r < c_n[i]) {
    same = POS - P[r] >= h_gap[i];
    j = 0; while (same && j < dk) { if (K[r * dk + j] != k[j]) same = 0; j = j + 1; }
    if (!same) {
      if (w != r) {
        P[w] = P[r];
        j = 0; while (j < dk) { K[w * dk + j] = K[r * dk + j]; j = j + 1; }
        j = 0; while (j < dv) { V[w * dv + j] = V[r * dv + j]; j = j + 1; }
      }
      w = w + 1;
    }
    r = r + 1;
  }
  c_n[i] = w;
  return 0;
}

int step(int tok) {                /* one graph run on one token; returns the next local id */
  int i; int j; int dk; int dv; int *src; int *dst; int n;
  tokbuf[0] = tok; posbuf[0] = POS;
  i = 0;
  while (i < NH) {
    set_shape(h_pp[i], 1, c_n[i], 0); t_data[h_pp[i]] = c_pos[i];
    set_shape(h_pk[i], 2, c_n[i], h_dk[i]); t_data[h_pk[i]] = c_k[i];
    set_shape(h_pv[i], 2, c_n[i], h_dv[i]); t_data[h_pv[i]] = c_v[i];
    i = i + 1;
  }
  AR_TOP = 0;
  run_graph();
  i = 0;
  while (i < NH) {
    dk = t_d1[h_ko[i]] * W; dv = t_d1[h_vo[i]] * W;          /* words per cached row */
    if (c_k[i] == 0) { h_dk[i] = t_d1[h_ko[i]]; h_dv[i] = t_d1[h_vo[i]]; c_k[i] = (int)malloc(4 * dk * c_cap[i] + 4); c_v[i] = (int)malloc(4 * dv * c_cap[i] + 4); }
    src = (int *)t_data[h_ko[i]];
    if (keep_row(i, src, dk)) {
      dominate(i, src, dk, dv);
      n = c_n[i];
      if (n + 1 > c_cap[i]) {
        c_pos[i] = (int)grow(c_pos[i], n, 2 * c_cap[i]);
        c_row[i] = (int)grow(c_row[i], n, 2 * c_cap[i]);
        c_k[i] = (int)grow(c_k[i], n * dk, 2 * c_cap[i] * dk);
        c_v[i] = (int)grow(c_v[i], n * dv, 2 * c_cap[i] * dv);
        c_cap[i] = 2 * c_cap[i];
      }
      ((int *)c_pos[i])[n] = POS;
      ((int *)c_row[i])[n] = ROW;      /* row id (== position except for the 0.5B driver's host-placed rows) */
      dst = (int *)c_k[i];
      j = 0; while (j < dk) { dst[n * dk + j] = src[j]; j = j + 1; }
      src = (int *)t_data[h_vo[i]]; dst = (int *)c_v[i];
      j = 0; while (j < dv) { dst[n * dv + j] = src[j]; j = j + 1; }
      c_n[i] = n + 1;
    }
    i = i + 1;
  }
  POS = POS + 1; ROW = ROW + 1;
  return ((int *)t_data[T_NEXT])[0];
}

int op_tok(int op) {
  if (op < 40) return 266 + op;
  if (op == 40) return 581; if (op == 41) return 582; if (op == 64) return 583; if (op == 65) return 584;
  printf("opcode %d has no token\n", op); exit(14);
  return 0;
}

int *PR; int NPR; int *EM;
char *XD; int XDN;               /* extra data rows supplied by the caller (the quine) */
int emit(int t) { PR[NPR] = t; NPR = NPR + 1; }

int init_consts() {
  F_SIGN = 1 << 31; F_INF = 255 << 23; F_NINF = F_INF | F_SIGN; F_ONE = 127 << 23;
  EXP_T = malloc(4 * 32); FT = malloc(4 * 16); FONE32 = malloc(8); FONE64 = malloc(8); FD = 0; W = 1; GFD = 0;
  FONE32[0] = F_ONE; FONE32[1] = 0; FONE64[0] = 0; FONE64[1] = 1072693248;     /* 0x3FF00000 */
  FONE = FONE32;
  TF = 1; TI = 7; TB = 9; TD = 11;
  OP_ADD = 1; OP_SUB = 2; OP_MUL = 3; OP_DIV = 4; OP_MAX = 5; OP_MIN = 6; OP_MOD = 7; OP_NEG = 8;
  OP_EXP = 9; OP_SIG = 10; OP_RELU = 11; OP_MATMUL = 12; OP_TRANS = 13; OP_GATHER = 14; OP_CONCAT = 15;
  OP_UNSQ = 16; OP_CAST = 17; OP_WHERE = 18; OP_GE = 19; OP_RMAX = 20; OP_RSUM = 21; OP_ARGMAX = 22; OP_ID = 23;
  OP_SQRT = 24; OP_COS = 25; OP_SIN = 26;
  init_trig();
}

/* ------------------------------------------------------------------ the 0.5B v5 driver -------- */
/* llmvm-qwen2.5-0.5b (export_qwen05b.py; metadata c4onnx.qwen05b).  Vocabulary ids are VB + the frame
 * networks' local ids (BOS 256, END 257, markers 258..262, MEM store 263 / no store 264, MIN 265, opcode
 * 266 + op, SEED 306, HALT 307).  The v5 prompt adds the 32 anchor tokens VB + ABASE + j after BOS.
 * Row selection is the v5 eviction policy of c4_min/unbounded_qwen05b.BoundedVM (plain greedy loop),
 * applied after every frame END row and, for the memory CAM group L22 g1, at the SI / SC early-key rows:
 *   every group: rows at most W_TAIL positions behind the newest prompt / generated row (host-appended
 *                input rows never count as tail); BOS while the run is within 70 rows of the prompt;
 *   L9 g0: the anchors only; readout group: + the anchors; L2: + the instruction entry rows;
 *   L22 g1: (tail rows that are not superseded store keys) + the latest store key of every written byte;
 *   L0 g0 (I/O payloads): + every input-section row and BOS (the input counter).
 * The latest-writer map is kept from the emitted tokens (store frames' address and value rows) and from
 * the input-section tokens (row i of the section is the key of 0x10000 + i / 0xC00000 + i / 0xE00000 + i),
 * as the Python host does.  The host computes no value; it only chooses which cached rows stay and where
 * host-supplied tokens are placed.
 *
 * A row has a row id (its index in the order the rows were fed) and a position (the graph's `positions`
 * input; the graph masks causally by position).  Prompt and generated rows: position = the count of such
 * rows before it (+ the seed gap from the seed frame on, paging mode only).  Host-placed rows:
 *   I/O (wave 14; BoundedVM.append_input, append mode as the v5i neural gates run it): when the model emits
 *     the READ request (a frame whose END is T_TOOL_CALL, VB + 580), the next stdin block of the payload
 *     (or the single token T_IEOF when none is left) is fed before that END row at positions
 *     input_start + n_input + j, the end of the input section; the rows become store keys.
 *   code paging (wave 14; BoundedVM._ensure_page, REBUILD_05B_V5_UNBOUNDED section 12.5): the prompt holds the
 *     first page only; before a row that fetches code[pc] is fed, the page holding pc is fed at its
 *     natural slots (positions 1 + 32 + 8 (i & 65535) + k), and the entry rows it replaces leave L2.
 * Not here: delivery-relative input, tool mode, rebasing. */
int VB; int Q5; int Q5_P; int Q5_SEED0; int *Q5_OP; int Q5_NCODE; int *Q5_ST; int Q5_NA; int Q5_WT; int Q5_RL; int Q5_RG;
int *HM_K; int *HM_V; int *HM_U; int HM_CAP; int HM_N;
int *R_POS; int *R_FL; int R_CAP;      /* per row id: position; flags 1 input row, 2 host-appended input row, 4 L2 entry row */
int *GROW;                             /* generated row g -> row id */
int Q5_IO; int Q5_INSTART; int Q5_NIN; int Q5_GENHI; int Q5_GAP; int Q5_PAGE; int Q5_CODE0; int Q5_NPC;
int *SL_I; int *SL_R; int Q5_PLOADS; int Q5_REQ; int Q5_BP; int Q5_NB; int Q5_MAXC;

int q5_rows(int n) {               /* make the row tables hold n rows */
  int cap; int i;
  if (n <= R_CAP) return 0;
  cap = R_CAP; if (cap < 1024) cap = 1024;
  while (cap < n) cap = 2 * cap;
  R_POS = grow((int)R_POS, R_CAP, cap); R_FL = grow((int)R_FL, R_CAP, cap); Q5_ST = grow((int)Q5_ST, R_CAP, cap);
  i = R_CAP; while (i < cap) { R_POS[i] = 0; R_FL[i] = 0; Q5_ST[i] = 0; i = i + 1; }
  R_CAP = cap;
  return 0;
}

int q5_ftok(int f, int k) {        /* token k of generated frame f (1-based); f <= 0: the seed frame */
  if (f <= 0) return PR[Q5_SEED0 + 1 + k];
  return EM[(f - 1) * 35 + k];
}
int q5_fword(int f, int k) {
  return (q5_ftok(f, k) - VB) | ((q5_ftok(f, k + 1) - VB) << 8) | ((q5_ftok(f, k + 2) - VB) << 16) | ((q5_ftok(f, k + 3) - VB) << 24);
}
int q5_op(int f) {                 /* opcode frame f executes: code[PC of frame f - 1 (or the seed)] */
  int pc;
  pc = q5_fword(f - 1, 1);
  if (!Q5_PAGE) pc = pc & 65535;
  if (pc >= 0 && pc < Q5_NCODE) return Q5_OP[pc];
  return -1;
}

int hm_find(int a) {               /* slot of address a, or -1 - (free slot) */
  int h;
  h = lsr(a * 1640531527, 7) & (HM_CAP - 1);
  while (HM_U[h]) { if (HM_K[h] == a) return h; h = (h + 1) & (HM_CAP - 1); }
  return -1 - h;
}
int hm_init(int cap) {
  int i;
  HM_CAP = cap; HM_N = 0;
  HM_K = malloc(4 * cap); HM_V = malloc(4 * cap); HM_U = malloc(4 * cap);
  i = 0; while (i < cap) { HM_U[i] = 0; i = i + 1; }
}
int hm_put(int a, int r) {         /* map a -> r; returns the previous row or -1 */
  int h; int *K; int *V; int *U; int cap; int i;
  if (2 * (HM_N + 1) > HM_CAP) {
    K = HM_K; V = HM_V; U = HM_U; cap = HM_CAP;
    hm_init(2 * cap);
    i = 0;
    while (i < cap) { if (U[i]) { h = -1 - hm_find(K[i]); HM_U[h] = 1; HM_K[h] = K[i]; HM_V[h] = V[i]; HM_N = HM_N + 1; } i = i + 1; }
  }
  h = hm_find(a);
  if (h >= 0) { i = HM_V[h]; HM_V[h] = r; return i; }
  h = -1 - h; HM_U[h] = 1; HM_K[h] = a; HM_V[h] = r; HM_N = HM_N + 1;
  return -1;
}
int q5_key(int a, int r) {         /* row r becomes the latest key of byte a; the previous one is superseded */
  int old;
  old = hm_put(a, r);
  if (old >= 0) Q5_ST[old] = 2;
  Q5_ST[r] = 1;
}

int q5_keep(int i, int r, int p, int now, int mode) {
  int L; int g; int k; int st; int fl;
  L = i / 2; g = i - 2 * L; st = Q5_ST[r]; fl = R_FL[r];
  if (mode == 1) return (now - r <= Q5_WT && st != 2) || st == 1;   /* early-key prune of L22 g1 (by row id) */
  k = Q5_GENHI - p <= Q5_WT && !(fl & 2);
  if (now <= Q5_P + 70) k = k || r == 0;
  if (L == 9 && g == 0) return r >= 1 && r <= Q5_NA;
  if (L == Q5_RL && g == Q5_RG) return k || (r >= 1 && r <= Q5_NA);
  if (L == 2) return k || (fl & 4) != 0;
  if (L == 0 && g == 0 && Q5_IO) return k || (fl & 1) != 0 || r == 0;
  if (L == 22 && g == 1) return (k && st != 2) || st == 1;
  return k;
}
int q5_compact(int i, int now, int mode) {
  int r; int w; int j; int dk; int dv; int *K; int *V; int *P; int *RW;
  K = (int *)c_k[i]; V = (int *)c_v[i]; P = (int *)c_pos[i]; RW = (int *)c_row[i];
  dk = h_dk[i] * W; dv = h_dv[i] * W;
  r = 0; w = 0;
  while (r < c_n[i]) {
    if (q5_keep(i, RW[r], P[r], now, mode)) {
      if (w != r) {
        P[w] = P[r]; RW[w] = RW[r];
        j = 0; while (j < dk) { K[w * dk + j] = K[r * dk + j]; j = j + 1; }
        j = 0; while (j < dv) { V[w * dv + j] = V[r * dv + j]; j = j + 1; }
      }
      w = w + 1;
    }
    r = r + 1;
  }
  c_n[i] = w;
}
int q5_evict() {                   /* BoundedVM.evict(): every group, now = the newest row id */
  int i;
  i = 0; while (i < NH) { q5_compact(i, ROW - 1, 0); i = i + 1; }
  return 0;
}
int q5_host_row(int tok, int pos, int fl) {   /* a host-placed row: fed at `pos`, not a generated row */
  int save;
  q5_rows(ROW + 1);
  R_POS[ROW] = pos; R_FL[ROW] = fl;
  save = POS; POS = pos;
  step(tok);
  POS = save;
  return 0;
}
int q5_in_addr(int lt, int i) {    /* the byte an input-section row (local token lt, section index i) is the key of */
  if (lt >= 320 && lt < 576) return 65536 + i;            /* T_IB: data segment, 0x10000 + i */
  if (lt >= 600 && lt < 856) return 12582912 + i;         /* T_IS: stdin, 0xC00000 + i */
  if (lt == 576 || lt == 577) return 14680064 + i;        /* T_IE / T_IEOF: flags, 0xE00000 + i */
  printf("0.5B: token %d is not an input-section token\n", lt); exit(14);
  return 0;
}
int q5_deliver() {                 /* answer a READ request: the next stdin block (or [T_IEOF]) at the end of the input section */
  int n; int j; int lt; int t0; int first;
  n = 1;
  if (Q5_NB > 0) { n = rd_u32(Q5_BP); Q5_BP = Q5_BP + 4; }
  first = Q5_NIN; t0 = ROW;
  if (first + n > 1024) { printf("0.5B: input section beyond the 1,024-row bank\n"); exit(14); }
  j = 0;
  while (j < n) {
    lt = 577; if (Q5_NB > 0) lt = rd_u32(Q5_BP + 4 * j);
    q5_in_addr(lt, 0);
    q5_host_row(VB + lt, Q5_INSTART + first + j, 3);
    j = j + 1;
  }
  j = 0;
  while (j < n) {
    lt = 577; if (Q5_NB > 0) lt = rd_u32(Q5_BP + 4 * j);
    q5_key(q5_in_addr(lt, first + j), t0 + j);
    j = j + 1;
  }
  if (Q5_NB > 0) { Q5_BP = Q5_BP + 4 * n; Q5_NB = Q5_NB - 1; }
  Q5_NIN = Q5_NIN + n; Q5_REQ = Q5_REQ + 1;
  q5_evict();
  return 0;
}
int q5_page(int pc, int hasprot, int prot) {   /* BoundedVM._ensure_page */
  int j; int i; int i0; int i1; int s; int any; int k; int t0; int imm; int skip;
  if (pc < 0 || pc >= Q5_NCODE) return 0;
  j = pc & 65535;
  if (SL_I[j] == pc) return 0;
  i0 = pc - pc % Q5_PAGE; i1 = i0 + Q5_PAGE; if (i1 > Q5_NCODE) i1 = Q5_NCODE;
  if (hasprot && (prot & 65535) == j && prot != pc) {
    printf("0.5B: consecutive instructions %d and %d share code slot %d: not pageable\n", prot, pc, j); exit(14);
  }
  any = 0; i = i0;
  while (i < i1) {                 /* the replaced entries leave L2 before the page is fed */
    skip = hasprot && (i & 65535) == (prot & 65535) && i != prot;
    s = i & 65535;
    if (!skip && SL_R[s] >= 0) { R_FL[SL_R[s] + 7] = R_FL[SL_R[s] + 7] & ~4; any = 1; }
    i = i + 1;
  }
  if (any) q5_evict();
  i = i0;
  while (i < i1) {
    skip = hasprot && (i & 65535) == (prot & 65535) && i != prot;
    if (!skip) {
      s = i & 65535; t0 = ROW; imm = rd_u32(Q5_CODE0 + 8 * i + 4);
      k = 1 + Q5_NA + 8 * s;
      q5_host_row(VB + 265, k, 0);
      q5_host_row(VB + (i & 255), k + 1, 0);
      q5_host_row(VB + (lsr(i, 8) & 255), k + 2, 0);
      q5_host_row(VB + 266 + Q5_OP[i], k + 3, 0);
      q5_host_row(VB + (imm & 255), k + 4, 0);
      q5_host_row(VB + (lsr(imm, 8) & 255), k + 5, 0);
      q5_host_row(VB + (lsr(imm, 16) & 255), k + 6, 0);
      q5_host_row(VB + (lsr(imm, 24) & 255), k + 7, 4);
      SL_I[s] = i; SL_R[s] = t0;
    }
    i = i + 1;
  }
  Q5_PLOADS = Q5_PLOADS + 1;
  q5_evict();
  return 0;
}
int q5_after_row(int g) {          /* generated row g (0-based) has just been fed */
  int f; int off; int op; int width; int k; int stk; int i; int tot; int g0;
  if (g < 0) return 0;
  f = g / 35 + 1; g0 = (f - 1) * 35; off = g - g0;
  op = q5_op(f);
  if ((op == 11 && off == 9) || (op == 12 && off == 6)) {   /* SI / SC early keys: rows 6.. carry STK + k */
    width = 4; if (op == 12) width = 1;
    stk = q5_fword(f - 1, 21);
    k = 0; while (k < width) { q5_key(stk + k, GROW[g0 + 6 + k]); k = k + 1; }
    q5_compact(45, ROW - 1, 1);
  }
  if (Q5_PAGE && off == 4) q5_page(q5_fword(f, 1), 1, q5_fword(f - 1, 1));   /* the rows that follow fetch code[PC] */
  if (off == 34) {                                          /* frame END: latest-writer map, then evict */
    if (q5_ftok(f, 25) == VB + 263) {
      width = 4; if (op == 12) width = 1;
      stk = q5_fword(f, 26);
      k = 0; while (k < width) { q5_key(stk + k, GROW[g0 + 30 + k]); k = k + 1; }
    }
    q5_evict();
    if (Q5_PAGE) q5_page(q5_fword(f, 1), 0, 0);
    i = 0; tot = 0;
    while (i < NH) { tot = tot + c_n[i]; i = i + 1; }
    if (tot > Q5_MAXC) Q5_MAXC = tot;
  }
  return 0;
}

int node_hash(int t) {             /* debug (flag 512): order-dependent hash of a tensor's words */
  int n; int i; int h; int *d;
  if (t_data[t] == 0) return -1;
  n = numel(t) * ew(t); d = (int *)t_data[t]; h = n;
  i = 0; while (i < n) { h = h * 31 + d[i]; i = i + 1; }
  return h;
}

int run_payload(int max_override) {
  int flags; int maxtok; int olen; int p; int ncode; int i; int j; int nb; int op; int imm; int ndata; int nstd;
  int tok; int nxt; int n_emit; int vis; int halted; int sp; int q; int xin; int nxin; int lt;
  if (IN[0] != 'C' || IN[1] != '4' || IN[2] != 'O' || IN[3] != 'B') { printf("bad payload magic\n"); return 1; }
  flags = rd_u32(8); maxtok = rd_u32(12);
  if (max_override > 0) maxtok = max_override;
  olen = rd_u32(16);
  MAXT = 32768; MAXN = 16384; HB = 65536;
  t_nptr = malloc(4 * MAXT); t_nlen = malloc(4 * MAXT); t_dtype = malloc(4 * MAXT); t_rank = malloc(4 * MAXT);
  t_d0 = malloc(4 * MAXT); t_d1 = malloc(4 * MAXT); t_data = malloc(4 * MAXT); t_sp = malloc(4 * MAXT);
  t_nnz = malloc(4 * MAXT); t_spk = malloc(4 * MAXT); t_spj = malloc(4 * MAXT); t_spv = malloc(4 * MAXT);
  t_const = malloc(4 * MAXT); t_sorted = malloc(4 * MAXT);
  i = 0; while (i < MAXT) { t_sorted[i] = 0; i = i + 1; }
  hash_t = malloc(4 * HB); i = 0; while (i < HB) { hash_t[i] = -1; i = i + 1; }
  n_op = malloc(4 * MAXN); n_nin = malloc(4 * MAXN); n_in = malloc(4 * MAXN); n_out = malloc(4 * MAXN);
  n_axis = malloc(4 * MAXN); n_keep = malloc(4 * MAXN); n_to = malloc(4 * MAXN); n_axes = malloc(4 * MAXN);
  NODE_IN_POOL = malloc(4 * MAXN * 4); NIP = 0; NT = 0; NN = 0;
  parse_model(20, 20 + olen);
  GFD = 0; i = 0;
  while (i < NT) { if (t_dtype[i] == TD) GFD = 1; i = i + 1; }
  setfd(GFD);
  if (flags & 16) printf("PARSED tensors=%d nodes=%d\n", NT, NN);
  setup_io();
  AR_CAP = 1 << 26; AR = malloc(4 * AR_CAP); AR_TOP = 0;
  /* prompt: BOS, (0.5B: 32 anchors,) program, input section, SEED, seed frame */
  PR = malloc(4 * (4194304 + XDN)); NPR = 0;
  p = 20 + olen; ncode = rd_u32(p); p = p + 4;
  nb = 2; if (flags & 1) nb = 3;
  Q5 = Q5N >= 6; VB = 0;
  if (Q5) {
    Q5_RL = Q5V[0]; Q5_RG = Q5V[1]; VB = Q5V[2]; Q5_NA = Q5V[4]; Q5_WT = Q5V[5];
    if (flags & 1) { printf("0.5B: 16-bit instruction index only\n"); exit(14); }
    Q5_NCODE = ncode; Q5_OP = malloc(4 * ncode + 4); Q5_CODE0 = p;
    R_CAP = 0; R_POS = 0; R_FL = 0; Q5_ST = 0; q5_rows(65536); hm_init(1024);
    Q5_IO = (flags & 2) != 0; Q5_PAGE = 0; Q5_NB = 0; Q5_BP = 0; Q5_GAP = 0; Q5_NIN = 0; Q5_PLOADS = 0; Q5_REQ = 0; Q5_MAXC = 0;
    /* optional trailing block (after the n_meta block): "Q5X1" u32 page (0 = no paging), u32 n_in, n_in x u32
     * input-section tokens (local ids: 320 + b data, 600 + b stdin, 576 T_IE, 577 T_IEOF), u32 n_blocks,
     * n_blocks x (u32 len, len x u32 tokens): the deliveries answering the READ requests, in order */
    xin = 0; nxin = 0;
    q = p + 8 * ncode; q = q + 4 + rd_u32(q); q = q + 4 + rd_u32(q);
    if (q + 4 <= IN_LEN) q = q + 4 + 8 * rd_u32(q);
    if (q + 12 <= IN_LEN && IN[q] == 'Q' && IN[q + 1] == '5' && IN[q + 2] == 'X' && IN[q + 3] == '1') {
      Q5_PAGE = rd_u32(q + 4); nxin = rd_u32(q + 8); xin = q + 12;
      q = xin + 4 * nxin; Q5_NB = rd_u32(q); Q5_BP = q + 4;
    }
    if (ncode > 65536 && !Q5_PAGE) { printf("0.5B: more than 65,536 instructions needs code paging (payload block Q5X1, page > 0)\n"); exit(14); }
    if (Q5_PAGE < 0 || (Q5_PAGE > 0 && 65536 % Q5_PAGE != 0)) { printf("0.5B: the page size must divide 65,536\n"); exit(14); }
    if (!Q5_IO && (nxin || Q5_NB)) { printf("0.5B: an input section needs flag 2 (I/O build)\n"); exit(14); }
    Q5_NPC = ncode; if (Q5_PAGE && Q5_PAGE < ncode) Q5_NPC = Q5_PAGE;   /* paging: the prompt holds the first page */
  }
  emit(VB + 256);
  if (Q5) { i = 0; while (i < Q5_NA) { emit(VB + Q5V[3] + i); i = i + 1; } }
  i = 0;
  while (i < ncode) {
    op = rd_u32(p); imm = rd_u32(p + 4); p = p + 8;
    if (Q5) {
      if (op < 0 || op >= 40) { printf("0.5B: opcode %d has no token in this driver\n", op); exit(14); }
      Q5_OP[i] = op;
      if (i < Q5_NPC) {
        emit(VB + 265);
        j = 0; while (j < nb) { emit(VB + (lsr(i, 8 * j) & 255)); j = j + 1; }
        emit(VB + 266 + op);
        j = 0; while (j < 4) { emit(VB + (lsr(imm, 8 * j) & 255)); j = j + 1; }
        q5_rows(NPR + 16); R_FL[NPR - 1] = 4;               /* the instruction's entry row (fetch key, L2) */
      }
    } else {
      emit(VB + 265);
      j = 0; while (j < nb) { emit(VB + (lsr(i, 8 * j) & 255)); j = j + 1; }
      emit(op_tok(op));
      j = 0; while (j < 4) { emit(VB + (lsr(imm, 8 * j) & 255)); j = j + 1; }
    }
    i = i + 1;
  }
  ndata = rd_u32(p); p = p + 4;
  if (Q5) {
    Q5_INSTART = NPR;
    if (Q5_PAGE) {                 /* code region = the 65,536 natural slots; the input window follows it */
      Q5_INSTART = 1 + Q5_NA + 8 * 65536;
      SL_I = malloc(4 * 65536); SL_R = malloc(4 * 65536);
      i = 0; while (i < 65536) { SL_I[i] = -1; SL_R[i] = -1; i = i + 1; }
      i = 0; while (i < Q5_NPC) { SL_I[i] = i; SL_R[i] = 1 + Q5_NA + 8 * i; i = i + 1; }
    }
    if (!Q5_IO && (ndata || XDN)) { printf("0.5B: an input section needs flag 2 (I/O build)\n"); exit(14); }
    nstd = rd_u32(p + ndata);
    i = ndata + XDN + nxin; if (Q5_IO) { i = i + nstd; if (flags & 128) i = i + 1; }
    if (i > 1024) { printf("0.5B: input section of %d rows is beyond the 1,024-row bank\n", i); exit(14); }
    if (i && Q5_PAGE) { printf("0.5B: paging mode takes no input section in the prompt\n"); exit(14); }
    q5_rows(NPR + i + 64);
    while (Q5_NIN < i) {           /* row Q5_NIN of the section: data bytes, stdin bytes (+ T_IEOF), then the Q5X1 tokens */
      j = Q5_NIN;
      if (j < ndata) lt = 320 + (IN[p + j] & 255);
      else if (j < ndata + XDN) lt = 320 + (XD[j - ndata] & 255);
      else if (j < ndata + XDN + nstd) lt = 600 + (IN[p + 4 + j - XDN] & 255);
      else if ((flags & 128) && j == ndata + XDN + nstd) lt = 577;
      else lt = rd_u32(xin + 4 * (j - (i - nxin)));
      R_FL[NPR] = 1; q5_key(q5_in_addr(lt, j), NPR);
      emit(VB + lt);
      Q5_NIN = Q5_NIN + 1;
    }
    p = p + ndata + 4;
  } else {
    i = 0; while (i < ndata) { emit(320 + (IN[p + i] & 255)); i = i + 1; }
    p = p + ndata;
    i = 0; while (i < XDN) { emit(320 + (XD[i] & 255)); i = i + 1; }
    nstd = rd_u32(p); p = p + 4;
    if (flags & 2) {
      i = 0; while (i < nstd) { emit(600 + (IN[p + i] & 255)); i = i + 1; }
      if (flags & 128) emit(577);
    }
  }
  p = p + nstd;
  POLICY = 0;
  if (p + 4 <= IN_LEN) {
    i = rd_u32(p); p = p + 4;
    if (i == NH && (flags & 64)) POLICY = 1;
    j = 0;
    while (j < i) { if (j < NH) { h_flag[j] = rd_u32(p); h_gap[j] = rd_u32(p + 4); } p = p + 8; j = j + 1; }
  }
  if (!POLICY && (flags & 64) && MD_N == 2 * NH) {
    POLICY = 1;
    j = 0; while (j < NH) { h_flag[j] = MD_V[2 * j]; h_gap[j] = MD_V[2 * j + 1]; j = j + 1; }
  }
  if (flags & 16) printf("POLICY %d heads %d\n", POLICY, NH);
  Q5_SEED0 = NPR;
  emit(VB + 306);
  sp = 65536;
  i = 0;
  while (i < 5) {
    emit(VB + 258 + i);
    if (i == 2 || i == 3) { emit(VB); emit(VB); emit(VB + 1); emit(VB); }
    else { emit(VB); emit(VB); emit(VB); emit(VB); }
    i = i + 1;
  }
  emit(VB + 264); i = 0; while (i < 8) { emit(VB); i = i + 1; } emit(VB + 306);
  if (Q5) {
    if (POLICY) { printf("0.5B: head_select row selection does not apply\n"); exit(14); }
    Q5_P = NPR;
    if (Q5_PAGE) Q5_GAP = Q5_INSTART + 1024 - Q5_SEED0;     /* the seed frame and every later row sit behind the input window */
    q5_rows(NPR + maxtok + 64);
    GROW = malloc(4 * maxtok + 16);
  }
  if (flags & 2048) { printf("PROMPT"); i = 0; while (i < NPR) { printf(" %d", PR[i]); i = i + 1; } printf("\n"); }
  /* prefill, then greedy decode */
  POS = 0; i = 0; nxt = 0;
  while (i < NPR) {
    if (Q5) { if (i == Q5_SEED0) POS = POS + Q5_GAP; R_POS[ROW] = POS; Q5_GENHI = POS; }
    nxt = step(PR[i]); i = i + 1; if (flags & 16) printf("P%d ", i);
    if ((flags & 512) && i == 1) {  /* debug: one graph run, then a word hash of every node output */
      j = 0;
      while (j < NN) { printf("H %d %d\n", j, node_hash(n_out[j])); j = j + 1; }
      printf("NEXT %d\n", nxt);
      return 0;
    }
  }
  n_emit = 0; vis = 0; halted = 0; EM = malloc(4 * maxtok + 4);
  if (flags & 4) printf("TOKENS");
  while (n_emit < maxtok && !halted) {
    tok = nxt;
    EM[n_emit] = tok;
    n_emit = n_emit + 1;
    if (flags & 4) printf(" %d", tok);
    if (flags & 8) {
      if (tok - VB == 578) vis = 1;
      else if (tok - VB == 579) vis = 0;
      else if (vis && tok >= VB && tok - VB < 256) printf("%c", tok - VB);
    }
    if (tok == VB + 307) halted = 1;
    else {
      if (Q5) {
        if (Q5_IO && tok == VB + 580) q5_deliver();           /* READ request: the input goes in before its END row */
        q5_rows(ROW + 1); R_POS[ROW] = POS; Q5_GENHI = POS; GROW[n_emit - 1] = ROW;
      }
      nxt = step(tok);
      if (Q5) q5_after_row(n_emit - 1);
    }
  }
  if (flags & 4) printf("\nEND prompt=%d emitted=%d halted=%d\n", NPR, n_emit, halted);
  if (Q5 && (flags & 4)) printf("Q5 max_cached_rows=%d live_bytes=%d requests=%d input_rows=%d page_loads=%d rows=%d last_position=%d\n",
                                Q5_MAXC, HM_N, Q5_REQ, Q5_NIN, Q5_PLOADS, ROW, POS - 1);
  if (halted && n_emit >= 36 && (flags & 32)) {
    j = n_emit - 36;
    j = (EM[j + 6] - VB) | ((EM[j + 7] - VB) << 8) | ((EM[j + 8] - VB) << 16) | ((EM[j + 9] - VB) << 24);
    printf("EXIT %d\n", j);
    return j;
  }
  return 0;
}

int load_bytes(char *src, int n) {   /* an embedded payload (bundle): copy, leaving scratch room */
  int i;
  IN = malloc(n + 65536);
  i = 0; while (i < n) { IN[i] = src[i]; i = i + 1; }
  IN_LEN = n;
  return n;
}

int load_stdin() {
  int cap; int n; int r;
  cap = 1 << 24;
  IN = malloc(cap + 65536);
  n = 0; r = 1;
  while (r > 0 && n < cap) { r = read(0, IN + n, 65536); if (r > 0) n = n + r; }
  IN_LEN = n;
  return n;
}

