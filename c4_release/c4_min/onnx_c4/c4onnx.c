/* c4onnx.c -- an ONNX runtime written in the C4 subset of C.
 * *[draft -- AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md
 *
 * Reads a real .onnx file (protobuf: ModelProto / GraphProto / NodeProto / TensorProto /
 * SparseTensorProto) and executes its graph with the operators the frame-network step graph
 * uses: Add Sub Mul Div Max Min Mod Neg Exp Sigmoid Relu MatMul Transpose Gather Concat
 * Unsqueeze Cast Where GreaterOrEqual ReduceMax ReduceSum ArgMax Identity.
 * Floats are IEEE binary32, computed in software with integers only (C4 has no float type):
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
 * The runtime builds the prompt (BOS, program, input section, SEED, seed frame), then decodes
 * greedily, one token per graph run, carrying the KV cache from present_* to past_*.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

/* Float arithmetic: the shared soft-float library c4_min/selfsim_l5b/softfloat.c + exp64.c, concatenated
 * in front of this file by build.py.  A graph's float tensors are all binary32 (FD = 0, one word per
 * element) or all binary64 (FD = 1, two words per element: low word, high word).  The fe_* layer
 * below operates on element pointers; W = 1 + FD words per float element.
 * binary32: f32_add / f32_sub / f32_mul / f32_div / f32_from_int, exp32 = (float) exp64((double) x).
 * binary64: f64_add / f64_sub / f64_mul / f64_div / f64_from_int / f64_lt, exp64 (fdlibm e_exp).
 * sigmoid(x) = 1 / (1 + exp(-x)) in the graph's precision. */
int F_SIGN; int F_INF; int F_NINF; int F_ONE; int *EXP_T; int FD; int W; int *FT; int *FONE;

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

int parse_graph(int end) {
  int f; int wt; int len; int sub;
  while (PB_POS < end) {
    f = pb_varint(); wt = f & 7; f = lsr(f, 3);
    if (wt == 2) {
      len = pb_varint(); sub = PB_POS + len;
      if (f == 1) parse_node(sub);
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
int parse_meta(int end) {
  int f; int wt; int len; int kp; int kn; int vp; int vn; int q; int neg; int v; int c;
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
  if (!streq_in(kp, kn, "c4onnx.head_select")) return 0;
  MD_V = malloc(4 * vn + 4); MD_N = 0; q = 0;
  while (q < vn) {
    while (q < vn && IN[vp + q] == ' ') q = q + 1;
    if (q < vn) {
      neg = 0; v = 0;
      if (IN[vp + q] == '-') { neg = 1; q = q + 1; }
      c = IN[vp + q];
      while (q < vn && c >= '0' && c <= '9') { v = v * 10 + (c - '0'); q = q + 1; if (q < vn) c = IN[vp + q]; }
      if (neg) v = -v;
      MD_V[MD_N] = v; MD_N = MD_N + 1;
    }
  }
  return 0;
}

int parse_model(int start, int end) {
  int f; int wt; int len; int sub;
  PB_POS = start; MD_N = 0;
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
    if ((n_to[k] == TD) != FD) { printf("Cast to the other float width unsupported\n"); exit(8); }
    t_dtype[o] = n_to[k];
    O = ar_alloc(n * W + 1); t_data[o] = (int)O;
    i = 0;
    while (i < n) { if (isfl(a)) fe_copy(O + i * W, A + i * W); else fe_from_int(O + i * W, A[i]); i = i + 1; }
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

int cpy(int *d, int *s, int n) { int i; i = 0; while (i < n) { d[i] = s[i]; i = i + 1; } return 0; }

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
        q = 0;
        while (q < t_nnz[a]) { if (SK[q] == I[i]) cpy(O + (i * c + SJ[q]) * w, SV + q * w, w); q = q + 1; }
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
  int k; int op; int a; int b; int o; int q;
  k = 0;
  while (k < NN) {
    op = n_op[k]; o = n_out[k];
    a = NODE_IN_POOL[n_in[k]];
    if (n_nin[k] > 1) b = NODE_IN_POOL[n_in[k] + 1]; else b = -1;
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
    else if (op == OP_NEG || op == OP_EXP || op == OP_SIG || op == OP_RELU || op == OP_CAST || op == OP_ID) run_unary(k, a, o);
    else run_binary(k, a, b, o);
    k = k + 1;
  }
}

/* ------------------------------------------------------------------ driver ---------- */
/* Streaming KV interface (onnx_export.export(kv=True), the canonical step graph): per head i
 * inputs pp<i> int64 [P_i], pk<i> [P_i, dk], pv<i> [P_i, dv]; outputs ko<i>, vo<i> = the chunk's
 * own keys / values.  The host side (this driver) only chooses which rows stay cached; here it
 * keeps every row (the dense evaluator's semantics). */
int NH; int *h_pp; int *h_pk; int *h_pv; int *h_ko; int *h_vo; int *h_dk; int *h_dv;
int *c_pos; int *c_k; int *c_v; int *c_cap;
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
  c_n = malloc(4 * 1024); h_flag = malloc(4 * 1024); h_gap = malloc(4 * 1024);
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
    c_pos[i] = (int)malloc(4 * CAP); c_k[i] = 0; c_v[i] = 0; c_n[i] = 0;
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
        c_k[i] = (int)grow(c_k[i], n * dk, 2 * c_cap[i] * dk);
        c_v[i] = (int)grow(c_v[i], n * dv, 2 * c_cap[i] * dv);
        c_cap[i] = 2 * c_cap[i];
      }
      ((int *)c_pos[i])[n] = POS;
      dst = (int *)c_k[i];
      j = 0; while (j < dk) { dst[n * dk + j] = src[j]; j = j + 1; }
      src = (int *)t_data[h_vo[i]]; dst = (int *)c_v[i];
      j = 0; while (j < dv) { dst[n * dv + j] = src[j]; j = j + 1; }
      c_n[i] = n + 1;
    }
    i = i + 1;
  }
  POS = POS + 1;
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
  EXP_T = malloc(4 * 32); FT = malloc(4 * 16); FONE = malloc(8); FD = 0; W = 1;
  TF = 1; TI = 7; TB = 9; TD = 11;
  OP_ADD = 1; OP_SUB = 2; OP_MUL = 3; OP_DIV = 4; OP_MAX = 5; OP_MIN = 6; OP_MOD = 7; OP_NEG = 8;
  OP_EXP = 9; OP_SIG = 10; OP_RELU = 11; OP_MATMUL = 12; OP_TRANS = 13; OP_GATHER = 14; OP_CONCAT = 15;
  OP_UNSQ = 16; OP_CAST = 17; OP_WHERE = 18; OP_GE = 19; OP_RMAX = 20; OP_RSUM = 21; OP_ARGMAX = 22; OP_ID = 23;
}

int run_payload(int max_override) {
  int flags; int maxtok; int olen; int p; int ncode; int i; int j; int nb; int op; int imm; int ndata; int nstd;
  int tok; int nxt; int n_emit; int vis; int halted; int sp;
  if (IN[0] != 'C' || IN[1] != '4' || IN[2] != 'O' || IN[3] != 'B') { printf("bad payload magic\n"); return 1; }
  flags = rd_u32(8); maxtok = rd_u32(12);
  if (max_override > 0) maxtok = max_override;
  olen = rd_u32(16);
  MAXT = 32768; MAXN = 16384; HB = 65536;
  t_nptr = malloc(4 * MAXT); t_nlen = malloc(4 * MAXT); t_dtype = malloc(4 * MAXT); t_rank = malloc(4 * MAXT);
  t_d0 = malloc(4 * MAXT); t_d1 = malloc(4 * MAXT); t_data = malloc(4 * MAXT); t_sp = malloc(4 * MAXT);
  t_nnz = malloc(4 * MAXT); t_spk = malloc(4 * MAXT); t_spj = malloc(4 * MAXT); t_spv = malloc(4 * MAXT);
  t_const = malloc(4 * MAXT);
  hash_t = malloc(4 * HB); i = 0; while (i < HB) { hash_t[i] = -1; i = i + 1; }
  n_op = malloc(4 * MAXN); n_nin = malloc(4 * MAXN); n_in = malloc(4 * MAXN); n_out = malloc(4 * MAXN);
  n_axis = malloc(4 * MAXN); n_keep = malloc(4 * MAXN); n_to = malloc(4 * MAXN); n_axes = malloc(4 * MAXN);
  NODE_IN_POOL = malloc(4 * MAXN * 4); NIP = 0; NT = 0; NN = 0;
  parse_model(20, 20 + olen);
  FD = 0; i = 0;
  while (i < NT) { if (t_dtype[i] == TD) FD = 1; i = i + 1; }
  W = 1 + FD;
  if (FD) { FONE[0] = 0; FONE[1] = 1072693248; } else FONE[0] = F_ONE;     /* 0x3FF00000 */
  if (flags & 16) printf("PARSED tensors=%d nodes=%d\n", NT, NN);
  setup_io();
  AR_CAP = 1 << 26; AR = malloc(4 * AR_CAP); AR_TOP = 0;
  /* prompt: BOS, program, input section, SEED, seed frame */
  PR = malloc(4 * (4194304 + XDN)); NPR = 0;
  p = 20 + olen; ncode = rd_u32(p); p = p + 4;
  nb = 2; if (flags & 1) nb = 3;
  emit(256);
  i = 0;
  while (i < ncode) {
    op = rd_u32(p); imm = rd_u32(p + 4); p = p + 8;
    emit(265);
    j = 0; while (j < nb) { emit(lsr(i, 8 * j) & 255); j = j + 1; }
    emit(op_tok(op));
    j = 0; while (j < 4) { emit(lsr(imm, 8 * j) & 255); j = j + 1; }
    i = i + 1;
  }
  ndata = rd_u32(p); p = p + 4;
  i = 0; while (i < ndata) { emit(320 + (IN[p + i] & 255)); i = i + 1; }
  p = p + ndata;
  i = 0; while (i < XDN) { emit(320 + (XD[i] & 255)); i = i + 1; }
  nstd = rd_u32(p); p = p + 4;
  if (flags & 2) {
    i = 0; while (i < nstd) { emit(600 + (IN[p + i] & 255)); i = i + 1; }
    if (flags & 128) emit(577);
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
  emit(306);
  sp = 65536;
  i = 0;
  while (i < 5) {
    emit(258 + i);
    if (i == 2 || i == 3) { emit(0); emit(0); emit(1); emit(0); }
    else { emit(0); emit(0); emit(0); emit(0); }
    i = i + 1;
  }
  emit(264); i = 0; while (i < 8) { emit(0); i = i + 1; } emit(306);
  /* prefill, then greedy decode */
  POS = 0; i = 0; nxt = 0;
  while (i < NPR) { nxt = step(PR[i]); i = i + 1; if (flags & 16) printf("P%d ", i); }
  n_emit = 0; vis = 0; halted = 0; EM = malloc(4 * maxtok + 4);
  if (flags & 4) printf("TOKENS");
  while (n_emit < maxtok && !halted) {
    tok = nxt;
    EM[n_emit] = tok;
    n_emit = n_emit + 1;
    if (flags & 4) printf(" %d", tok);
    if (flags & 8) {
      if (tok == 578) vis = 1;
      else if (tok == 579) vis = 0;
      else if (vis && tok < 256) printf("%c", tok);
    }
    if (tok == 307) halted = 1;
    else nxt = step(tok);
  }
  if (flags & 4) printf("\nEND prompt=%d emitted=%d halted=%d\n", NPR, n_emit, halted);
  if (halted && n_emit >= 36 && (flags & 32)) {
    j = n_emit - 36;
    j = EM[j + 6] | (EM[j + 7] << 8) | (EM[j + 8] << 16) | (EM[j + 9] << 24);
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

