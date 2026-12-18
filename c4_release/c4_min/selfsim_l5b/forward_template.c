/* forward_template.c -- the frame network's named forward (docs/SELFSIM_L5B.md §2), as an
 * interpreter over the network's stored weights (tables written by gen.py), in the c4 C
 * subset.  *[draft -- AI-written, pending review]*
 *
 * Template parameters (substituted by gen.py): VW = words per value (2 binary64, 1 binary32),
 * FADD FSUB FMUL FDIV FLT FISZ FFROMI FEXP FCPY FZERO FNEG = the value operations
 * (pointer arguments), plus the memory-map constants @NAME@.
 *
 * Memory map (byte addresses; word memory):  SCR scratch, G cells, TAB table words,
 * POOL weight values, X residual, H unit outputs, TMP temporaries, DL/DV pending attention
 * deltas, CACHE per-head KV entries, OUT emitted tokens.
 */

/* dot record at t: [n, (pool byte offset << 14 | lane byte offset) * n, bias byte offset + 1 (0: none)];
 * out = sum_i w_i x_lane (terms in table order, the first term initialises, one FMUL + one FADD
 * per later term; a zero input gives the IEEE signed-zero product inline), then + bias.
 * Returns the record length in words. */
int dot(int *t, int *out) {
    int n; int tb; int te; int w; int Xb; int Pb; int *tmp; int b; int *xp; int *wp; int first; int zs;
    Xb = @X@; Pb = @POOL@; tmp = ((int *)@TMP@);
    n = t[0];
    tb = (int)(t + 1); te = tb + 4 * n;
    first = 1;
    while (tb < te) {
        w = *(int *)tb; tb = tb + 4;
        xp = (int *)(Xb + (w & 16383)); wp = (int *)(Pb + (w >> 14));
        if (ZT(xp)) {                          /* w * (+-0) = +-0 (w finite): inline IEEE */
            zs = (xp[HW] ^ wp[HW]) & (int)0x80000000;
            if (first) { FZERO(out); out[HW] = zs; first = 0; }
            else if (ZT(out)) out[HW] = out[HW] & zs;
        } else if (first) { FMUL(out, wp, xp); first = 0; }
        else { FMUL(tmp, wp, xp); FADD(out, out, tmp); }
    }
    if (first) FZERO(out);
    b = *(int *)te;
    if (b) FADD(out, out, (int *)(Pb + b - 1));
    return n + 2;
}

/* one attention head; t = head record; pos = row; isstep = step-row flag (-1: not yet known) */
int head(int *t, int pos, int isstep) {
    int step; int sup; int flagd; int ncam; int *camd; int *camq; int qsc; int rho; int win;
    int dk; int dv; int *cache; int ne; int es; int *kv; int *q; int *u; int i; int j; int c;
    int *sel; int ns; int *e; int lim; int lo; int *lg; int *mx; int *m; int *den; int *s;
    int *out; int no; int *tt; int n; int w; int *X; int *P; int ok; int *dl; int *dvv; int nd;
    int *G; int dcap; int lat; int Ob; int Pb;
    X = ((int *)@X@); P = ((int *)@POOL@); G = ((int *)@G@);
    step = t[1]; sup = t[2]; flagd = t[3]; ncam = t[4];
    camd = t + 5; camq = t + 5 + ncam;
    qsc = t[5 + 2 * ncam]; rho = t[6 + 2 * ncam]; win = t[7 + 2 * ncam];
    dk = t[8 + 2 * ncam]; dv = t[9 + 2 * ncam];
    cache = ((int *)@CACHE@) + t[10 + 2 * ncam];         /* [0] = entry count, entries from [1] */
    dcap = t[11 + 2 * ncam];
    tt = t + 12 + 2 * ncam;
    es = 1 + VW * (dk + dv);
    ne = cache[0];
    kv = cache + 1 + ne * es + 1;              /* write k, v straight into the next entry */
    i = 0;
    while (i < dk + dv) { tt = tt + dot(tt, kv + VW * i); i = i + 1; }
    if (!FISZ(kv + VW * flagd)) {
        kv[0 - 1] = pos;
        cache[0] = ne + 1;
        ne = ne + 1;
    }
    if (step) {
        if (isstep < 0) isstep = !FISZ(X + VW * G[0]);
        if (!isstep) return isstep;
    }
    q = ((int *)@TMP@) + 2 * VW;
    i = 0;
    while (i < dk) { tt = tt + dot(tt, q + VW * i); i = i + 1; }
    /* support selection: flag heads -> the entries inside the window (a suffix);
       cam heads -> entries whose cam key equals q[camq] * qscale, then the window */
    sel = ((int *)@SEL@); ns = 0;
    if (sup == 0) {
        if (ne == 0) return isstep;
        lo = 0;
        lat = cache[1 + (ne - 1) * es];
        if (win >= 0 && ne > 1 && !(dcap && pos - lat > dcap - win - 1)) {
            lim = lat - win - 1;
            lo = ne - 1;
            while (lo > 0 && cache[1 + (lo - 1) * es] >= lim) lo = lo - 1;
        }
        while (lo < ne) { sel[ns] = lo; ns = ns + 1; lo = lo + 1; }
    } else {
        u = ((int *)@TMP@) + (2 + dk) * VW;              /* cam query key (ncam values) */
        i = 0;
        while (i < ncam) { FMUL(u + VW * i, q + VW * camq[i], P + VW * qsc); i = i + 1; }
        i = 0;
        while (i < ne) {
            e = cache + 1 + i * es;
            ok = 1; j = 0;
            while (j < ncam && ok) {
                if (!FEQ(e + 1 + VW * camd[j], u + VW * j)) ok = 0;
                j = j + 1;
            }
            if (ok) { sel[ns] = i; ns = ns + 1; }
            i = i + 1;
        }
        if (ns == 0) return isstep;            /* softmax1: only the sink -> output exactly 0 */
        lat = cache[1 + sel[ns - 1] * es];
        if (win >= 0 && ns > 1 && !(dcap && pos - lat > dcap - win - 1)) {
            lim = lat - win - 1;
            lo = ns - 1;
            while (lo > 0 && cache[1 + sel[lo - 1] * es] >= lim) lo = lo - 1;
            sel = sel + lo; ns = ns - lo;
        }
    }
    /* logits_i = k_i . q - rho * d_i */
    lg = ((int *)@LG@); s = ((int *)@TMP@) + (2 + dk + ncam) * VW; mx = s + VW; m = s + 2 * VW; den = s + 3 * VW;
    i = 0;
    while (i < ns) {
        e = cache + 1 + sel[i] * es;
        FMUL(lg + VW * i, e + 1, q);
        j = 1;
        while (j < dk) {
            FMUL(s, e + 1 + VW * j, q + VW * j);
            FADD(lg + VW * i, lg + VW * i, s);
            j = j + 1;
        }
        if (rho >= 0) {
            n = pos - e[0];
            if (dcap && n > dcap) n = dcap;
            FFROMI(s, n);
            FMUL(s, P + VW * rho, s);
            FSUB(lg + VW * i, lg + VW * i, s);
        }
        i = i + 1;
    }
    /* m = max(0, max_i logits_i) */
    FCPY(mx, lg);
    i = 1;
    while (i < ns) { if (FLT(mx, lg + VW * i)) FCPY(mx, lg + VW * i); i = i + 1; }
    FZERO(m);
    if (FLT(m, mx)) FCPY(m, mx);
    /* e_i = exp(logits_i - m); den = exp(-m) + sum_i e_i; w_i = e_i / den */
    i = 0;
    while (i < ns) {
        FSUB(s, lg + VW * i, m);
        FEXP(lg + VW * i, s);
        i = i + 1;
    }
    FCPY(s, lg);
    i = 1;
    while (i < ns) { FADD(s, s, lg + VW * i); i = i + 1; }
    FNEG(mx, m);
    FEXP(den, mx);
    FADD(den, den, s);
    i = 0;
    while (i < ns) { FDIV(lg + VW * i, lg + VW * i, den); i = i + 1; }
    /* out_j = sum_i w_i v_ij */
    out = ((int *)@OUTV@);
    j = 0;
    while (j < dv) {
        e = cache + 1 + sel[0] * es;
        FMUL(out + VW * j, lg, e + 1 + VW * (dk + j));
        i = 1;
        while (i < ns) {
            e = cache + 1 + sel[i] * es;
            FMUL(s, lg + VW * i, e + 1 + VW * (dk + j));
            FADD(out + VW * j, out + VW * j, s);
            i = i + 1;
        }
        j = j + 1;
    }
    /* O: per lane c_l = sum_j O_lj out_j, kept pending until the layer ends */
    dl = ((int *)@DL@); dvv = ((int *)@DV@); nd = G[1];
    no = tt[0]; tt = tt + 1;
    Ob = (int)out; Pb = (int)P;
    i = 0;
    while (i < no) {
        n = tt[1];
        w = tt[2];
        FMUL(dvv + VW * nd, (int *)(Pb + (w >> 14)), (int *)(Ob + (w & 16383)));
        j = 1;
        while (j < n) {
            w = tt[2 + j];
            FMUL(s, (int *)(Pb + (w >> 14)), (int *)(Ob + (w & 16383)));
            FADD(dvv + VW * nd, dvv + VW * nd, s);
            j = j + 1;
        }
        dl[nd] = tt[0];
        nd = nd + 1;
        tt = tt + 2 + n;
        i = i + 1;
    }
    G[1] = nd;
    return isstep;
}

/* one FFN unit; h = unit output slot; returns record length */
int unit(int *t, int *h) {
    int kind; int *s; int *g; int *P; int nk; int i; int *tt; int *lg; int *mx; int *m; int *a;
    P = ((int *)@POOL@);
    kind = t[0];
    s = ((int *)@TMP@) + 40 * VW; g = s + VW; mx = s + 2 * VW; m = s + 3 * VW; a = s + 4 * VW;
    tt = t + 3;
    if (kind == 4) {                           /* sink: exp(-m) / (exp(-m) + sum_j exp(lg_j - m)) */
        nk = tt[0]; tt = tt + 1;
        lg = ((int *)@LG@);
        i = 0;
        while (i < nk) { tt = tt + dot(tt, lg + VW * i); i = i + 1; }
        FCPY(mx, lg);
        i = 1;
        while (i < nk) { if (FLT(mx, lg + VW * i)) FCPY(mx, lg + VW * i); i = i + 1; }
        FZERO(m);
        if (FLT(m, mx)) FCPY(m, mx);
        i = 0;
        while (i < nk) { FSUB(s, lg + VW * i, m); FEXP(lg + VW * i, s); i = i + 1; }
        FCPY(s, lg);
        i = 1;
        while (i < nk) { FADD(s, s, lg + VW * i); i = i + 1; }
        FNEG(g, m);
        FEXP(a, g);
        FADD(s, a, s);
        FDIV(h, a, s);
        return t[2];
    }
    tt = tt + dot(tt, h);                      /* pre */
    if (kind == 0) { FZERO(s); if (!FLT(s, h)) FZERO(h); }      /* relu: max(pre, 0) */
    else if (kind == 2) { FADD(s, h, P + VW * @ROUNDC@); FSUB(h, s, P + VW * @ROUNDC@); }
    else if (kind == 3) {                      /* swiglu: silu(g) * pre, silu(g) = g / (1 + exp(-g)) */
        tt = tt + dot(tt, g);
        FNEG(s, g);
        FEXP(a, s);
        FADD(a, P + VW * 1, a);
        FDIV(a, g, a);
        FMUL(h, a, h);
    }
    return t[2];
}

/* one forward: token tok at row pos; returns the argmax local id */
int forward(int tok, int pos) {
    int *T; int *X; int *P; int *G; int *t; int nsub; int li; int kind; int nh; int i; int n; int w;
    int isstep; int *H; int nu; int *s; int nl; int lane; int j; int *dl; int *dv; int first; int best; int *bv;
    int *xp; int *wp; int zs; int Xb; int Pb; int Hb; int tb; int te; int *ut;
    T = ((int *)@TAB@); X = ((int *)@X@); P = ((int *)@POOL@); G = ((int *)@G@); H = ((int *)@H@); s = ((int *)@TMP@) + 60 * VW;
    /* embedding: x = E[tok]; x[P] += pos */
    i = 0;
    while (i < @D@ * VW) { X[i] = 0; X[i + 1] = 0; X[i + 2] = 0; X[i + 3] = 0; i = i + 4; }
    t = T + T[@EMB@ + tok];
    n = t[0]; i = 0;
    Xb = (int)X; Pb = (int)P; Hb = (int)H;
    while (i < n) { w = t[1 + i]; FCPY((int *)(Xb + (w & 16383)), (int *)(Pb + (w >> 14))); i = i + 1; }
    if (@POSL@ >= 0) {
        if (@PMASK@ >= 0) FFROMI(s, pos & @PMASK@); else FFROMI(s, pos);
        FADD(X + VW * @POSL@, X + VW * @POSL@, s);
    }
    t = T + @LAYERS@;
    nsub = @NSUB@;
    li = 0;
    while (li < nsub) {
        kind = t[0];
        if (kind == 1) {                       /* attention sublayer */
            nh = t[1]; t = t + 2;
            G[1] = 0; isstep = -1;
            i = 0;
            while (i < nh) { isstep = head(t, pos, isstep); t = t + t[0]; i = i + 1; }
            dl = ((int *)@DL@); dv = ((int *)@DV@);              /* x = x + delta (heads write disjoint lanes) */
            i = 0;
            while (i < G[1]) { xp = (int *)(Xb + dl[i]); FADD(xp, xp, dv + VW * i); i = i + 1; }
        } else {                               /* FFN sublayer: units of the row's pack (all / non-step) */
            isstep = !FISZ(X + VW * G[0]);
            if (isstep) ut = t + t[1]; else ut = t + t[2];
            nu = ut[0];
            i = 0;
            while (i < nu) { w = ut[1 + i]; unit(t + (w >> 14), (int *)(Hb + (w & 16383))); i = i + 1; }
            if (isstep) ut = t + t[3]; else ut = t + t[4];
            nl = ut[0]; ut = ut + 1;           /* x_l = x_l + sum_i Wout_li h_i (pack units, unit order) */
            i = 0;
            while (i < nl) {
                lane = ut[0]; n = ut[1];
                first = 1;
                tb = (int)(ut + 2); te = tb + 4 * n;
                while (tb < te) {
                    w = *(int *)tb; tb = tb + 4;
                    xp = (int *)(Hb + (w & 16383)); wp = (int *)(Pb + (w >> 15));
                    if (ZT(xp)) {
                        zs = (xp[HW] ^ wp[HW]) & (int)0x80000000;
                        if (first) { FZERO(s); s[HW] = zs; first = 0; }
                        else if (ZT(s)) s[HW] = s[HW] & zs;
                    } else if (first) { FMUL(s, wp, xp); first = 0; }
                    else { FMUL(s + VW, wp, xp); FADD(s, s, s + VW); }
                }
                if (!first) { xp = (int *)(Xb + lane); FADD(xp, xp, s); }
                ut = ut + 2 + n;
                i = i + 1;
            }
            t = t + t[5];
        }
        @HOOK@
        li = li + 1;
    }
    /* unembedding + argmax (first maximum) */
    t = T + @UNEMB@;
    n = t[0]; t = t + 1;
    bv = s + 2 * VW;
    best = 0; i = 0;
    while (i < n) {
        t = t + dot(t, s);
        if (i == 0 || FGT(s, bv)) { FCPY(bv, s); best = i; }
        i = i + 1;
    }
    @HOOKF@
    return T[@OUTIDS@ + best];
}
