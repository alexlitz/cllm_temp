/* softfloat.c -- IEEE-754 binary64 / binary32 arithmetic in the c4 C subset.
 * *[draft -- AI-written, pending review]*
 *
 * Only 32-bit `int` (two's complement, wrapping), no unsigned, no globals, no
 * division (the frame ABI's DIV is unsigned), no char.  SHR is arithmetic.
 * Algorithms follow Berkeley SoftFloat 3 (roundPack / normRoundPack / addMags /
 * subMags), round-to-nearest-even only, subnormals and infinities exact, NaN
 * results are the default quiet NaN (0x7FF80000:00000000 / 0x7FC00000).
 *
 * binary64 value at pointer p: p[0] = low word, p[1] = high word (sign, 11-bit
 * exponent, top 20 fraction bits) -- the little-endian memory layout of a double.
 * binary32 value: one int.
 */

int lsr(int a, int n) {
    if (n == 0) return a;
    return (a >> n) & ((1 << (32 - n)) - 1);
}

int ult(int a, int b) {
    return (a ^ (int)0x80000000) < (b ^ (int)0x80000000);
}

int clz32(int x) {
    int n;
    if (x == 0) return 32;
    n = 0;
    if ((x & (int)0xFFFF0000) == 0) { n = n + 16; x = x << 16; }
    if ((x & (int)0xFF000000) == 0) { n = n + 8; x = x << 8; }
    if ((x & (int)0xF0000000) == 0) { n = n + 4; x = x << 4; }
    if ((x & (int)0xC0000000) == 0) { n = n + 2; x = x << 2; }
    if (x >= 0) n = n + 1;
    return n;
}

/* ---------------------------------------------------------------- binary64 -- */

int f64_nan(int *r) { r[0] = 0; r[1] = 2146959360; return 0; }       /* 0x7FF80000 */

/* 64-bit right shift with jamming (sticky) of s = (h:l) by n >= 1; result in t[0..1]. */
int jam64(int *t, int h, int l, int n) {
    int st;
    if (n < 32) {
        st = (l << (32 - n)) != 0;
        t[0] = lsr(l, n) | (h << (32 - n)) | st;
        t[1] = lsr(h, n);
        return 0;
    }
    if (n < 64) {
        st = l != 0;
        if (n == 32) { t[0] = h | st; t[1] = 0; return 0; }
        if ((h << (64 - n)) != 0) st = 1;
        t[0] = lsr(h, n - 32) | st;
        t[1] = 0;
        return 0;
    }
    t[0] = (h | l) != 0;
    t[1] = 0;
    return 0;
}

/* roundPackToF64: sig = (sh:sl) with its integer bit at bit 62. */
int f64_rp(int *r, int sign, int exp, int sh, int sl) {
    int rb; int t;
    if (exp < 0 || exp >= 2045) {
        if (exp < 0) {
            jam64(r, sh, sl, 0 - exp);
            sl = r[0]; sh = r[1];
            exp = 0;
        } else {
            if (exp > 2045 || (sh == 2147483647 && (((int)0xFFFFFDFF ^ (int)0x80000000) < (sl ^ (int)0x80000000)))) {
                r[0] = 0; r[1] = (sign << 31) | 2146435072;            /* inf */
                return 0;
            }
        }
    }
    rb = sl & 1023;
    t = sl + 512;
    if (((t ^ (int)0x80000000) < (sl ^ (int)0x80000000))) sh = sh + 1;
    sl = ((t >> 10) & 4194303) | (sh << 22);
    sh = ((sh >> 10) & 4194303);
    if (rb == 512) sl = sl & (int)0xFFFFFFFE;
    if (sh == 0 && sl == 0) exp = 0;
    r[0] = sl;
    r[1] = (sign << 31) + (exp << 20) + sh;
    return 0;
}

int f64_nrp(int *r, int sign, int exp, int sh, int sl) {
    int sd; int n;
    if (sh != 0) sd = clz32(sh) - 1; else sd = 31 + clz32(sl);
    exp = exp - sd;
    if (sd >= 10 && exp >= 0 && exp < 2045) {
        n = sd - 10;
        if (n >= 32) { sh = sl << (n - 32); sl = 0; }
        else if (n > 0) { sh = (sh << n) | lsr(sl, 32 - n); sl = sl << n; }
        if (sh == 0 && sl == 0) exp = 0;
        r[0] = sl;
        r[1] = (sign << 31) + (exp << 20) + sh;
        return 0;
    }
    if (sd >= 32) { sh = sl << (sd - 32); sl = 0; }
    else if (sd > 0) { sh = (sh << sd) | lsr(sl, 32 - sd); sl = sl << sd; }
    return f64_rp(r, sign, exp, sh, sl);
}

int f64_addmags(int *r, int *a, int *b, int sz) {
    int ea; int eb; int ha; int la; int hb; int lb; int d; int ez; int lo; int hi; int c;
    ha = a[1]; la = a[0]; hb = b[1]; lb = b[0];
    ea = (ha >> 20) & 2047; eb = (hb >> 20) & 2047;
    ha = ha & 1048575; hb = hb & 1048575;
    d = ea - eb;
    if (d == 0) {
        if (ea == 0) {
            lo = la + lb; hi = ha + hb;
            if (((lo ^ (int)0x80000000) < (la ^ (int)0x80000000))) hi = hi + 1;
            r[0] = lo; r[1] = (sz << 31) + hi;
            return 0;
        }
        if (ea == 2047) {
            if (ha | la | hb | lb) return f64_nan(r);
            r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
        }
        lo = la + lb; hi = ha + hb + 2097152;
        if (((lo ^ (int)0x80000000) < (la ^ (int)0x80000000))) hi = hi + 1;
        hi = (hi << 9) | ((lo >> 23) & 511); lo = lo << 9;
        return f64_rp(r, sz, ea, hi, lo);
    }
    /* sig <<= 9 */
    ha = (ha << 9) | ((la >> 23) & 511); la = la << 9;
    hb = (hb << 9) | ((lb >> 23) & 511); lb = lb << 9;
    if (d < 0) {
        if (eb == 2047) {
            if (hb | lb) return f64_nan(r);
            r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
        }
        ez = eb;
        if (ea) ha = ha + 536870912;
        else { ha = (ha << 1) | ((la >> 31) & 1); la = la << 1; }
        jam64(r, ha, la, 0 - d); la = r[0]; ha = r[1];
    } else {
        if (ea == 2047) {
            if (ha | la) return f64_nan(r);
            r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
        }
        ez = ea;
        if (eb) hb = hb + 536870912;
        else { hb = (hb << 1) | ((lb >> 31) & 1); lb = lb << 1; }
        jam64(r, hb, lb, d); lb = r[0]; hb = r[1];
    }
    lo = la + lb; hi = ha + hb + 536870912;
    if (((lo ^ (int)0x80000000) < (la ^ (int)0x80000000))) hi = hi + 1;
    if (hi < 1073741824) {
        ez = ez - 1;
        hi = (hi << 1) | ((lo >> 31) & 1); lo = lo << 1;
    }
    return f64_rp(r, sz, ez, hi, lo);
}

int f64_submags(int *r, int *a, int *b, int sz) {
    int ea; int eb; int ha; int la; int hb; int lb; int d; int ez; int lo; int hi; int sd; int n;
    ha = a[1]; la = a[0]; hb = b[1]; lb = b[0];
    ea = (ha >> 20) & 2047; eb = (hb >> 20) & 2047;
    ha = ha & 1048575; hb = hb & 1048575;
    d = ea - eb;
    if (d == 0) {
        if (ea == 2047) return f64_nan(r);
        lo = la - lb; hi = ha - hb;
        if (((la ^ (int)0x80000000) < (lb ^ (int)0x80000000))) hi = hi - 1;
        if (hi == 0 && lo == 0) { r[0] = 0; r[1] = 0; return 0; }
        if (ea) ea = ea - 1;
        if (hi < 0) {
            sz = 1 - sz;
            lo = 0 - lo; hi = 0 - hi;
            if (lo != 0) hi = hi - 1;
        }
        if (hi != 0) sd = clz32(hi) - 11; else sd = 21 + clz32(lo);
        ez = ea - sd;
        if (ez < 0) { sd = ea; ez = 0; }
        if (sd >= 32) { hi = lo << (sd - 32); lo = 0; }
        else if (sd > 0) { hi = (hi << sd) | lsr(lo, 32 - sd); lo = lo << sd; }
        r[0] = lo; r[1] = (sz << 31) + (ez << 20) + hi;
        return 0;
    }
    /* sig <<= 10 */
    ha = (ha << 10) | ((la >> 22) & 1023); la = la << 10;
    hb = (hb << 10) | ((lb >> 22) & 1023); lb = lb << 10;
    if (d < 0) {
        sz = 1 - sz;
        if (eb == 2047) {
            if (hb | lb) return f64_nan(r);
            r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
        }
        if (ea) ha = ha + 1073741824;
        else { ha = (ha << 1) | ((la >> 31) & 1); la = la << 1; }
        jam64(r, ha, la, 0 - d); la = r[0]; ha = r[1];
        hb = hb | 1073741824;
        ez = eb;
        lo = lb - la; hi = hb - ha;
        if (((lb ^ (int)0x80000000) < (la ^ (int)0x80000000))) hi = hi - 1;
    } else {
        if (ea == 2047) {
            if (ha | la) return f64_nan(r);
            r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
        }
        if (eb) hb = hb + 1073741824;
        else { hb = (hb << 1) | ((lb >> 31) & 1); lb = lb << 1; }
        jam64(r, hb, lb, d); lb = r[0]; hb = r[1];
        ha = ha | 1073741824;
        ez = ea;
        lo = la - lb; hi = ha - hb;
        if (((la ^ (int)0x80000000) < (lb ^ (int)0x80000000))) hi = hi - 1;
    }
    return f64_nrp(r, sz, ez - 1, hi, lo);
}

int f64_add(int *r, int *a, int *b) {
    int sa; int sb; int ha; int hb;
    ha = a[1]; hb = b[1];
    if (((hb & 2147483647) | b[0]) == 0) {                /* b = +-0 */
        if (((ha & 2147483647) | a[0]) == 0) { r[0] = 0; r[1] = ha & hb; return 0; }
        r[0] = a[0]; r[1] = ha; return 0;
    }
    if (((ha & 2147483647) | a[0]) == 0) { r[0] = b[0]; r[1] = hb; return 0; }   /* a = +-0 */
    sa = ((ha >> 31) & 1); sb = ((hb >> 31) & 1);
    if (sa == sb) return f64_addmags(r, a, b, sa);
    return f64_submags(r, a, b, sa);
}

/* r = a - b */
int f64_sub(int *r, int *a, int *b) {
    int sa; int sb; int ha; int hb;
    ha = a[1]; hb = b[1];
    if (((hb & 2147483647) | b[0]) == 0) {                /* b = +-0: a - b */
        if (((ha & 2147483647) | a[0]) == 0) { r[0] = 0; r[1] = ha & (hb ^ (int)0x80000000); return 0; }
        r[0] = a[0]; r[1] = ha; return 0;
    }
    if (((ha & 2147483647) | a[0]) == 0) { r[0] = b[0]; r[1] = hb ^ (int)0x80000000; return 0; }
    sa = ((ha >> 31) & 1); sb = ((hb >> 31) & 1);
    if (sa != sb) return f64_addmags(r, a, b, sa);
    return f64_submags(r, a, b, sa);
}

int f64_mul(int *r, int *a, int *b) {
    int sz; int ea; int eb; int ha; int la; int hb; int lb; int ez; int sd;
    int a0; int a1; int a2; int a3; int b0; int b1; int b2; int b3;
    int c; int d0; int d1; int d2; int d3; int d4; int d5; int d6; int d7; int hi; int lo; int st;
    ha = a[1]; la = a[0]; hb = b[1]; lb = b[0];
    if (((ha & 2147483647) | la) == 0 || ((hb & 2147483647) | lb) == 0) {
        if (((ha | hb) & 2146435072) != 2146435072) { r[0] = 0; r[1] = (ha ^ hb) & (int)0x80000000; return 0; }
    }
    sz = (((ha ^ hb) >> 31) & 1);
    ea = (ha >> 20) & 2047; eb = (hb >> 20) & 2047;
    ha = ha & 1048575; hb = hb & 1048575;
    if (ea == 2047) {
        if (ha | la) return f64_nan(r);
        if (eb == 2047 && (hb | lb)) return f64_nan(r);
        if ((eb | hb | lb) == 0) return f64_nan(r);
        r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
    }
    if (eb == 2047) {
        if (hb | lb) return f64_nan(r);
        if ((ea | ha | la) == 0) return f64_nan(r);
        r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
    }
    if (ea != 0 && eb != 0) {                 /* both normal: a power-of-two factor only scales */
        if ((hb | lb) == 0) {
            ez = ea + eb - 1023;
            if (ez > 0 && ez < 2047) { r[0] = la; r[1] = (sz << 31) | (ez << 20) | ha; return 0; }
        } else if ((ha | la) == 0) {
            ez = ea + eb - 1023;
            if (ez > 0 && ez < 2047) { r[0] = lb; r[1] = (sz << 31) | (ez << 20) | hb; return 0; }
        }
    }
    if (ea == 0) {
        if ((ha | la) == 0) { r[0] = 0; r[1] = sz << 31; return 0; }
        if (ha != 0) sd = clz32(ha) - 11; else sd = 21 + clz32(la);
        ea = 1 - sd;
        if (sd >= 32) { ha = la << (sd - 32); la = 0; }
        else { ha = (ha << sd) | lsr(la, 32 - sd); la = la << sd; }
    } else ha = ha | 1048576;
    if (eb == 0) {
        if ((hb | lb) == 0) { r[0] = 0; r[1] = sz << 31; return 0; }
        if (hb != 0) sd = clz32(hb) - 11; else sd = 21 + clz32(lb);
        eb = 1 - sd;
        if (sd >= 32) { hb = lb << (sd - 32); lb = 0; }
        else { hb = (hb << sd) | lsr(lb, 32 - sd); lb = lb << sd; }
    } else hb = hb | 1048576;
    ez = ea + eb - 1023;
    a0 = la & 16383; a1 = (la >> 14) & 16383; a2 = (((la >> 28) & 15) | (ha << 4)) & 16383; a3 = ha >> 10;
    b0 = lb & 16383; b1 = (lb >> 14) & 16383; b2 = (((lb >> 28) & 15) | (hb << 4)) & 16383; b3 = hb >> 10;
    c = a0 * b0;                                         d0 = c & 16383;
    c = (c >> 14) + a0 * b1 + a1 * b0;                   d1 = c & 16383;
    c = (c >> 14) + a0 * b2 + a1 * b1 + a2 * b0;         d2 = c & 16383;
    c = (c >> 14) + a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0; d3 = c & 16383;
    c = (c >> 14) + a1 * b3 + a2 * b2 + a3 * b1;         d4 = c & 16383;
    c = (c >> 14) + a2 * b3 + a3 * b2;                   d5 = c & 16383;
    c = (c >> 14) + a3 * b3;                             d6 = c & 16383;
    d7 = c >> 14;
    st = (d0 | d1 | d2) != 0;
    lo = d3 | (d4 << 14) | (d5 << 28);
    hi = (d5 >> 4) | (d6 << 10) | (d7 << 24);
    if (hi < 0) {                       /* P >= 2^105: shift right by one, jam */
        st = st | (lo & 1);
        lo = ((lo >> 1) & 2147483647) | (hi << 31);
        hi = ((hi >> 1) & 2147483647);
    } else ez = ez - 1;
    return f64_rp(r, sz, ez, hi, lo | st);
}

int f64_div(int *r, int *a, int *b) {
    int sz; int ea; int eb; int ha; int la; int hb; int lb; int ez; int sd; int i; int qh; int ql; int t;
    ha = a[1]; la = a[0]; hb = b[1]; lb = b[0];
    sz = (((ha ^ hb) >> 31) & 1);
    ea = (ha >> 20) & 2047; eb = (hb >> 20) & 2047;
    ha = ha & 1048575; hb = hb & 1048575;
    if (ea == 2047) {
        if (ha | la) return f64_nan(r);
        if (eb == 2047) return f64_nan(r);
        r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
    }
    if (eb == 2047) {
        if (hb | lb) return f64_nan(r);
        r[0] = 0; r[1] = sz << 31; return 0;
    }
    if (ea != 0 && eb != 0 && (hb | lb) == 0) {   /* divisor a normal power of two: scale */
        ez = ea - eb + 1023;
        if (ez > 0 && ez < 2047) { r[0] = la; r[1] = (sz << 31) | (ez << 20) | ha; return 0; }
    }
    if (eb == 0) {
        if ((hb | lb) == 0) {
            if ((ea | ha | la) == 0) return f64_nan(r);
            r[0] = 0; r[1] = (sz << 31) | 2146435072; return 0;
        }
        if (hb != 0) sd = clz32(hb) - 11; else sd = 21 + clz32(lb);
        eb = 1 - sd;
        if (sd >= 32) { hb = lb << (sd - 32); lb = 0; }
        else { hb = (hb << sd) | lsr(lb, 32 - sd); lb = lb << sd; }
    } else hb = hb | 1048576;
    if (ea == 0) {
        if ((ha | la) == 0) { r[0] = 0; r[1] = sz << 31; return 0; }
        if (ha != 0) sd = clz32(ha) - 11; else sd = 21 + clz32(la);
        ea = 1 - sd;
        if (sd >= 32) { ha = la << (sd - 32); la = 0; }
        else { ha = (ha << sd) | lsr(la, 32 - sd); la = la << sd; }
    } else ha = ha | 1048576;
    ez = ea - eb + 1022;
    if (ha < hb || (ha == hb && ((la ^ (int)0x80000000) < (lb ^ (int)0x80000000)))) {
        ha = (ha << 1) | ((la >> 31) & 1); la = la << 1;
        ez = ez - 1;
    }
    /* 54 quotient bits: q = floor(A * 2^53 / B) */
    qh = 0; ql = 0; i = 0;
    while (i < 54) {
        qh = (qh << 1) | ((ql >> 31) & 1); ql = ql << 1;
        if (ha > hb || (ha == hb && !((la ^ (int)0x80000000) < (lb ^ (int)0x80000000)))) {
            t = la - lb; ha = ha - hb;
            if (((la ^ (int)0x80000000) < (lb ^ (int)0x80000000))) ha = ha - 1;
            la = t;
            ql = ql | 1;
        }
        ha = (ha << 1) | ((la >> 31) & 1); la = la << 1;
        i = i + 1;
    }
    t = (ha | la) != 0;
    qh = (qh << 9) | ((ql >> 23) & 511); ql = (ql << 9) | t;
    return f64_rp(r, sz, ez, qh, ql);
}

int f64_isnan(int *a) {
    return ((a[1] >> 20) & 2047) == 2047 && ((a[1] & 1048575) | a[0]) != 0;
}

/* a < b */
int f64_lt(int *a, int *b) {
    int ha; int hb; int la; int lb; int ma; int mb; int lt;
    ha = a[1]; hb = b[1]; la = a[0]; lb = b[0];
    ma = ha & 2147483647; mb = hb & 2147483647;
    if (ma >= 2146435072 && (ma > 2146435072 || la)) return 0;      /* a is NaN */
    if (mb >= 2146435072 && (mb > 2146435072 || lb)) return 0;      /* b is NaN */
    if ((ma | la | mb | lb) == 0) return 0;
    if ((ha ^ hb) < 0) return ha < 0;
    if (ma == mb && la == lb) return 0;
    lt = ma < mb || (ma == mb && ((la ^ (int)0x80000000) < (lb ^ (int)0x80000000)));
    if (ha < 0) return !lt;
    return lt;
}

int f64_eq(int *a, int *b) {
    int ha; int hb; int la; int lb; int ma; int mb;
    ha = a[1]; hb = b[1]; la = a[0]; lb = b[0];
    ma = ha & 2147483647; mb = hb & 2147483647;
    if (ma >= 2146435072 && (ma > 2146435072 || la)) return 0;
    if (mb >= 2146435072 && (mb > 2146435072 || lb)) return 0;
    if ((ma | la | mb | lb) == 0) return 1;
    return ha == hb && la == lb;
}

int f64_iszero(int *a) {
    return ((a[1] & 2147483647) | a[0]) == 0;
}

/* r = (double) i, exact */
int f64_from_int(int *r, int i) {
    int s; int sd; int m;
    if (i == 0) { r[0] = 0; r[1] = 0; return 0; }
    s = 0; m = i;
    if (i < 0) { s = 1; m = 0 - i; }
    sd = clz32(m);
    m = m << sd;                        /* leading 1 at bit 31 */
    r[0] = m << 21;
    r[1] = (s << 31) | ((1054 - sd) << 20) | (((m >> 11) & 2097151) & 1048575);
    return 0;
}

/* (int) a, truncation toward zero; |a| < 2^31 assumed */
int f64_to_int(int *a) {
    int e; int sh; int mh; int v;
    e = (a[1] >> 20) & 2047;
    if (e < 1023) return 0;
    sh = e - 1023;
    mh = (a[1] & 1048575) | 1048576;
    if (sh <= 20) v = mh >> (20 - sh);
    else v = (mh << (sh - 20)) | lsr(a[0], 52 - sh);
    if (a[1] < 0) return 0 - v;
    return v;
}

/* ---------------------------------------------------------------- binary32 -- */

int jam32(int s, int n) {
    if (n < 31) return ((s >> n) & ((1 << (32 - n)) - 1)) | ((s << (32 - n)) != 0);
    return s != 0;
}

/* roundPackToF32: sig integer bit at bit 30 */
int f32_rp(int sign, int exp, int sig) {
    int rb;
    if (exp < 0 || exp >= 253) {
        if (exp < 0) { sig = jam32(sig, 0 - exp); exp = 0; }
        else if (exp > 253 || sig + 64 < 0) return (sign << 31) | 2139095040;
    }
    rb = sig & 127;
    sig = ((sig + 64) >> 7) & 33554431;
    if (rb == 64) sig = sig & (int)0xFFFFFFFE;
    if (sig == 0) exp = 0;
    return (sign << 31) + (exp << 23) + sig;
}

int f32_nrp(int sign, int exp, int sig) {
    int sd;
    sd = clz32(sig) - 1;
    exp = exp - sd;
    if (sd >= 7 && exp >= 0 && exp < 253) {
        if (sig == 0) exp = 0;
        return (sign << 31) + (exp << 23) + (sig << (sd - 7));
    }
    return f32_rp(sign, exp, sig << sd);
}

int f32_addmags(int a, int b, int sz) {
    int ea; int eb; int fa; int fb; int d; int ez; int s;
    ea = (a >> 23) & 255; eb = (b >> 23) & 255;
    fa = a & 8388607; fb = b & 8388607;
    d = ea - eb;
    if (d == 0) {
        if (ea == 0) return (sz << 31) + fa + fb;
        if (ea == 255) {
            if (fa | fb) return 2143289344;
            return (sz << 31) | 2139095040;
        }
        s = (16777216 + fa + fb) << 6;
        return f32_rp(sz, ea, s);
    }
    fa = fa << 6; fb = fb << 6;
    if (d < 0) {
        if (eb == 255) {
            if (fb) return 2143289344;
            return (sz << 31) | 2139095040;
        }
        ez = eb;
        if (ea) fa = fa + 536870912; else fa = fa + fa;
        fa = jam32(fa, 0 - d);
    } else {
        if (ea == 255) {
            if (fa) return 2143289344;
            return (sz << 31) | 2139095040;
        }
        ez = ea;
        if (eb) fb = fb + 536870912; else fb = fb + fb;
        fb = jam32(fb, d);
    }
    s = 536870912 + fa + fb;
    if (s < 1073741824) { ez = ez - 1; s = s << 1; }
    return f32_rp(sz, ez, s);
}

int f32_submags(int a, int b, int sz) {
    int ea; int eb; int fa; int fb; int d; int ez; int s; int sd;
    ea = (a >> 23) & 255; eb = (b >> 23) & 255;
    fa = a & 8388607; fb = b & 8388607;
    d = ea - eb;
    if (d == 0) {
        if (ea == 255) return 2143289344;
        s = fa - fb;
        if (s == 0) return 0;
        if (ea) ea = ea - 1;
        if (s < 0) { sz = 1 - sz; s = 0 - s; }
        sd = clz32(s) - 8;
        ez = ea - sd;
        if (ez < 0) { sd = ea; ez = 0; }
        return (sz << 31) + (ez << 23) + (s << sd);
    }
    fa = fa << 7; fb = fb << 7;
    if (d < 0) {
        sz = 1 - sz;
        if (eb == 255) {
            if (fb) return 2143289344;
            return (sz << 31) | 2139095040;
        }
        if (ea) fa = fa + 1073741824; else fa = fa + fa;
        fa = jam32(fa, 0 - d);
        fb = fb | 1073741824;
        ez = eb; s = fb - fa;
    } else {
        if (ea == 255) {
            if (fa) return 2143289344;
            return (sz << 31) | 2139095040;
        }
        if (eb) fb = fb + 1073741824; else fb = fb + fb;
        fb = jam32(fb, d);
        fa = fa | 1073741824;
        ez = ea; s = fa - fb;
    }
    return f32_nrp(sz, ez - 1, s);
}

int f32_add(int a, int b) {
    int sa;
    if ((b & 2147483647) == 0) { if ((a & 2147483647) == 0) return a & b; return a; }
    if ((a & 2147483647) == 0) return b;
    sa = ((a >> 31) & 1);
    if (sa == ((b >> 31) & 1)) return f32_addmags(a, b, sa);
    return f32_submags(a, b, sa);
}

int f32_sub(int a, int b) {
    int sa;
    if ((b & 2147483647) == 0) { if ((a & 2147483647) == 0) return a & (b ^ (int)0x80000000); return a; }
    if ((a & 2147483647) == 0) return b ^ (int)0x80000000;
    sa = ((a >> 31) & 1);
    if (sa != ((b >> 31) & 1)) return f32_addmags(a, b, sa);
    return f32_submags(a, b, sa);
}

int f32_mul(int a, int b) {
    int sz; int ea; int eb; int fa; int fb; int ez; int sd; int a0; int a1; int b0; int b1;
    int lo; int hi; int m; int s;
    if ((a & 2147483647) == 0 || (b & 2147483647) == 0) {
        if (((a | b) & 2139095040) != 2139095040) return (a ^ b) & (int)0x80000000;
    }
    sz = (((a ^ b) >> 31) & 1);
    ea = (a >> 23) & 255; eb = (b >> 23) & 255;
    fa = a & 8388607; fb = b & 8388607;
    if (ea != 0 && eb != 0 && ea != 255 && eb != 255) {   /* power-of-two factor: scale */
        if (fb == 0) { ez = ea + eb - 127; if (ez > 0 && ez < 255) return (sz << 31) | (ez << 23) | fa; }
        else if (fa == 0) { ez = ea + eb - 127; if (ez > 0 && ez < 255) return (sz << 31) | (ez << 23) | fb; }
    }
    if (ea == 255) {
        if (fa) return 2143289344;
        if (eb == 255 && fb) return 2143289344;
        if ((eb | fb) == 0) return 2143289344;
        return (sz << 31) | 2139095040;
    }
    if (eb == 255) {
        if (fb) return 2143289344;
        if ((ea | fa) == 0) return 2143289344;
        return (sz << 31) | 2139095040;
    }
    if (ea == 0) {
        if (fa == 0) return sz << 31;
        sd = clz32(fa) - 8; ea = 1 - sd; fa = fa << sd;
    } else fa = fa | 8388608;
    if (eb == 0) {
        if (fb == 0) return sz << 31;
        sd = clz32(fb) - 8; eb = 1 - sd; fb = fb << sd;
    } else fb = fb | 8388608;
    ez = ea + eb - 127;
    a0 = fa & 4095; a1 = fa >> 12; b0 = fb & 4095; b1 = fb >> 12;
    m = a0 * b1 + a1 * b0;
    lo = a0 * b0 + ((m & 4095) << 12);
    hi = a1 * b1 + (m >> 12) + (lo >> 24);
    lo = lo & 16777215;
    if (hi >= 8388608) {
        s = (hi << 7) | (lo >> 17);
        if (lo & 131071) s = s | 1;
    } else {
        s = (hi << 8) | (lo >> 16);
        if (lo & 65535) s = s | 1;
        ez = ez - 1;
    }
    return f32_rp(sz, ez, s);
}

int f32_div(int a, int b) {
    int sz; int ea; int eb; int fa; int fb; int ez; int sd; int q; int i;
    sz = (((a ^ b) >> 31) & 1);
    ea = (a >> 23) & 255; eb = (b >> 23) & 255;
    fa = a & 8388607; fb = b & 8388607;
    if (ea == 255) {
        if (fa) return 2143289344;
        if (eb == 255) return 2143289344;
        return (sz << 31) | 2139095040;
    }
    if (eb == 255) {
        if (fb) return 2143289344;
        return sz << 31;
    }
    if (eb == 0) {
        if (fb == 0) {
            if ((ea | fa) == 0) return 2143289344;
            return (sz << 31) | 2139095040;
        }
        sd = clz32(fb) - 8; eb = 1 - sd; fb = fb << sd;
    } else fb = fb | 8388608;
    if (ea == 0) {
        if (fa == 0) return sz << 31;
        sd = clz32(fa) - 8; ea = 1 - sd; fa = fa << sd;
    } else fa = fa | 8388608;
    ez = ea - eb + 126;
    if (fa < fb) { fa = fa << 1; ez = ez - 1; }
    q = 0; i = 0;
    while (i < 25) {
        q = q << 1;
        if (fa >= fb) { fa = fa - fb; q = q | 1; }
        fa = fa << 1;
        i = i + 1;
    }
    q = q << 6;
    if (fa) q = q | 1;
    return f32_rp(sz, ez, q);
}

int f32_isnan(int a) {
    return ((a >> 23) & 255) == 255 && (a & 8388607) != 0;
}

int f32_lt(int a, int b) {
    int sa; int sb; int ma; int mb;
    if (f32_isnan(a) || f32_isnan(b)) return 0;
    ma = a & 2147483647; mb = b & 2147483647;
    if ((ma | mb) == 0) return 0;
    sa = ((a >> 31) & 1); sb = ((b >> 31) & 1);
    if (sa != sb) return sa;
    if (sa) return mb < ma;
    return ma < mb;
}

int f32_eq(int a, int b) {
    if (f32_isnan(a) || f32_isnan(b)) return 0;
    if (((a | b) & 2147483647) == 0) return 1;
    return a == b;
}

int f32_from_int(int i) {
    int s; int m;
    if (i == 0) return 0;
    s = 0; m = i;
    if (i < 0) { s = 1; m = 0 - i; }
    if (m < 0) return (s << 31) | 1325400064;        /* (int)0xFFFFFFFE^31 */
    return f32_nrp(s, 156, m);
}

/* binary64 -> binary32, round to nearest even */
int f64_to_f32(int *a) {
    int s; int e; int h; int l; int f;
    h = a[1]; l = a[0];
    s = ((h >> 31) & 1);
    e = (h >> 20) & 2047;
    h = h & 1048575;
    if (e == 2047) {
        if (h | l) return 2143289344;
        return (s << 31) | 2139095040;
    }
    f = (h << 10) | ((l >> 22) & 1023);
    if (l & 4194303) f = f | 1;
    if ((e | f) == 0) return s << 31;
    return f32_rp(s, e - 897, f | 1073741824);
}

/* binary32 -> binary64, exact */
int f32_to_f64(int *r, int a) {
    int s; int e; int f; int sd;
    s = ((a >> 31) & 1);
    e = (a >> 23) & 255;
    f = a & 8388607;
    if (e == 255) {
        if (f) return f64_nan(r);
        r[0] = 0; r[1] = (s << 31) | 2146435072; return 0;
    }
    if (e == 0) {
        if (f == 0) { r[0] = 0; r[1] = s << 31; return 0; }
        sd = clz32(f) - 8; e = 1 - sd; f = (f << sd) & 8388607;
    }
    r[0] = f << 29;
    r[1] = (s << 31) | ((e + 896) << 20) | (f >> 3);
    return 0;
}
