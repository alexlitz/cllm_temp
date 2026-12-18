/* exp64.c -- the named exp: fdlibm 5.3 e_exp.c (__ieee754_exp; = Java StrictMath.exp),
 * written over the f64_* operations (soft: softfloat.c; native hardware: hwfloat.c).
 * *[draft -- AI-written, pending review]*
 * Every float operation of the fdlibm source is one f64_* call, in the source's order,
 * no contraction.  T: 24 words of scratch.  r may not alias x.
 *
 * exp32 (the named binary32 exp of the fp32 network): (float) exp64((double) x).
 */

int f64_set(int *p, int lo, int hi) { p[0] = lo; p[1] = hi; return 0; }

int exp64(int *r, int *x, int *T) {
    int hx; int lx; int xsb; int k; int *hi; int *lo; int *t; int *c; int *u; int *v; int *K; int *xx;
    hi = T; lo = T + 2; t = T + 4; c = T + 6; u = T + 8; v = T + 10; K = T + 12; xx = T + 14;
    hx = x[1]; lx = x[0];
    xsb = lsr(hx, 31);
    hx = hx & 2147483647;
    if (hx >= 1082535490) {                                     /* |x| >= 709.78 */
        if (hx >= 2146435072) {
            if ((hx & 1048575) | lx) return f64_add(r, x, x);     /* NaN */
            if (xsb == 0) { r[0] = lx; r[1] = x[1]; } else { r[0] = 0; r[1] = 0; }
            return 0;
        }
        f64_set(K, -17155601, 1082535490);                      /* o_threshold */
        if (f64_lt(K, x)) { r[0] = 0; r[1] = 2146435072; return 0; }   /* huge*huge = +inf */
        f64_set(K, -718458799, -1064875760);                    /* u_threshold */
        if (f64_lt(x, K)) { r[0] = 0; r[1] = 0; return 0; }     /* twom1000^2 = +0 */
    }
    k = 0;
    if (hx > 1071001154) {                                      /* |x| > 0.5 ln2 */
        if (hx < 1072734898) {                                  /* and |x| < 1.5 ln2 */
            if (xsb) f64_set(K, -18874368, -1075433918); else f64_set(K, -18874368, 1072049730);
            f64_sub(hi, x, K);
            if (xsb) f64_set(lo, 897137782, -1108723217); else f64_set(lo, 897137782, 1038760431);
            k = 1 - xsb - xsb;
        } else {
            f64_set(K, 1697350398, 1073157447);                 /* invln2 */
            f64_mul(u, K, x);
            if (xsb) f64_set(K, 0, -1075838976); else f64_set(K, 0, 1071644672);   /* halF */
            f64_add(v, u, K);
            k = f64_to_int(v);
            f64_from_int(t, k);
            f64_set(K, -18874368, 1072049730);                  /* ln2HI[0] */
            f64_mul(u, t, K);
            f64_sub(hi, x, u);
            f64_set(K, 897137782, 1038760431);                  /* ln2LO[0] */
            f64_mul(lo, t, K);
        }
        f64_sub(xx, hi, lo);
    } else if (hx < 1043333120) {                               /* |x| < 2^-28: one + x */
        f64_set(K, 0, 1072693248);
        return f64_add(r, K, x);
    } else {
        xx[0] = lx; xx[1] = x[1];
    }
    f64_mul(t, xx, xx);
    f64_set(K, 1925096656, 1046886249); f64_mul(u, t, K);       /* t*P5 */
    f64_set(K, -976065551, -1094992575); f64_add(u, K, u);      /* P4+ */
    f64_mul(u, t, u);
    f64_set(K, -1356472788, 1058100842); f64_add(u, K, u);      /* P3+ */
    f64_mul(u, t, u);
    f64_set(K, 381599123, -1083784852); f64_add(u, K, u);       /* P2+ */
    f64_mul(u, t, u);
    f64_set(K, 1431655742, 1069897045); f64_add(u, K, u);       /* P1+ */
    f64_mul(u, t, u);
    f64_sub(c, xx, u);                                          /* c = x - t*(...) */
    f64_mul(u, xx, c);                                          /* x*c */
    f64_set(K, 0, 1073741824);                                  /* 2.0 */
    if (k == 0) {
        f64_sub(v, c, K);                                       /* c-2.0 */
        f64_div(u, u, v);
        f64_sub(u, u, xx);
        f64_set(K, 0, 1072693248);
        return f64_sub(r, K, u);                                /* one-((x*c)/(c-2.0)-x) */
    }
    f64_sub(v, K, c);                                           /* 2.0-c */
    f64_div(u, u, v);
    f64_sub(u, lo, u);
    f64_sub(u, u, hi);
    f64_set(K, 0, 1072693248);
    f64_sub(r, K, u);                                           /* y */
    if (k >= -1021) { r[1] = r[1] + (k << 20); return 0; }
    r[1] = r[1] + ((k + 1000) << 20);
    f64_set(K, 0, 24117248);                                    /* twom1000 */
    return f64_mul(r, r, K);
}

int exp32(int x, int *T) {
    /* equal-result shortcuts (checked exhaustively over all binary32 x, exp_gate f32all):
       x <= -104 -> (float) exp64 = +0;  x >= 89 -> +inf */
    if (x < 0 && (x & 2147483647) >= 1120927744 && (x & 2147483647) <= 2139095040) return 0;
    if (x >= 1118961664 && x <= 2139095040) return 2139095040;
    f32_to_f64(T + 16, x);
    exp64(T + 18, T + 16, T);
    return f64_to_f32(T + 18);
}
