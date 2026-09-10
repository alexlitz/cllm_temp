/* c4-subset stdio: the INTEGER/STRING core of printf (the stream-util path).
 *
 * Task #958.  This is the byte-exact proof substrate for the transpile.py
 * VARARGS lowering: printf / fprintf / vfprintf / eprintf / weprintf are REAL
 * user functions (they go through the varargs pass -- `...`, va_list, va_start,
 * va_arg, va_end), and ALL formatting (integer->decimal/hex, string copy, %c,
 * field width, zero-pad) runs in transformer-executed c4 bytecode.  The ONLY
 * host escape is the single raw-byte emit `__c4_prtf("%c", c)` -> PRTF, so
 * op64/op65 (putchar/getchar) stay 0.
 *
 * Conversions handled (what cat/echo/wc + sbase eprintf actually use):
 *   %s  %d/%i  %u  %x/%X  %c  %zu  %%   with optional field WIDTH and 0-pad.
 * OOB (documented): %f/%e/%g (soft-double) and true 64-bit (long long).  These
 * are not on the stream-util hot path.
 */

/* __c4_prtf is a built-in Sys alias to PRTF (compiler32); no prototype needed. */

int __pc(int c) {
    return __c4_prtf("%c", c);
}

int __puts_n(char *s, int n) {
    int i;
    i = 0;
    while (i < n) {
        __pc(s[i]);
        i = i + 1;
    }
    return n;
}

/* emit the decimal digits of an UNSIGNED 32-bit value (already range-reduced) */
int __emit_udec(int v, int base, int upper) {
    char buf[16];
    int i;
    int d;
    char *digs;
    if (upper) digs = "0123456789ABCDEF";
    else       digs = "0123456789abcdef";
    i = 0;
    if (v == 0) {
        buf[0] = '0';
        i = 1;
    }
    while (v != 0) {
        /* unsigned divide by base via the c4 DIV/MOD (values here fit; base<=16) */
        d = v - (v / base) * base;
        buf[i] = digs[d];
        i = i + 1;
        v = v / base;
    }
    /* buf holds the digits reversed; emit in order, return count */
    d = i;
    while (i > 0) {
        i = i - 1;
        __pc(buf[i]);
    }
    return d;
}

/* signed decimal */
int __emit_dec(int v) {
    int n;
    n = 0;
    if (v < 0) {
        __pc('-');
        n = 1;
        /* negate; INT_MIN wraps but the stream utils never hit it */
        v = 0 - v;
    }
    return n + __emit_udec(v, 10, 0);
}

/* pad `w - have` copies of `pad` before the value has been emitted */
int __pad(int have, int w, int pad) {
    int n;
    n = 0;
    while (have + n < w) {
        __pc(pad);
        n = n + 1;
    }
    return n;
}

/* count decimal / base digits WITHOUT emitting (for right-justify width) */
int __ndig(int v, int base) {
    int n;
    n = 0;
    if (v == 0) return 1;
    while (v != 0) {
        n = n + 1;
        v = v / base;
    }
    return n;
}

int vfprintf(int stream, char *fmt, int ap) {
    int i;
    int total;
    int c;
    int width;
    int zero;
    int neg;
    int have;
    int argi;
    int argu;
    char *args;
    total = 0;
    i = 0;
    while (fmt[i] != 0) {
        c = fmt[i];
        if (c != '%') {
            __pc(c);
            total = total + 1;
            i = i + 1;
        } else {
            i = i + 1;
            /* flags: 0-pad */
            zero = 0;
            if (fmt[i] == '0') {
                zero = 1;
                i = i + 1;
            }
            /* field width: `*` takes the width from the next int arg (nl's
               "%*ld"), else parse decimal digits. */
            width = 0;
            if (fmt[i] == '*') {
                width = va_arg(ap, int);
                i = i + 1;
            } else {
                while (fmt[i] >= '0' && fmt[i] <= '9') {
                    width = width * 10 + (fmt[i] - '0');
                    i = i + 1;
                }
            }
            /* length modifiers we ignore (l, z, h) -- 32-bit anyway */
            while (fmt[i] == 'l' || fmt[i] == 'z' || fmt[i] == 'h') {
                i = i + 1;
            }
            c = fmt[i];
            i = i + 1;
            if (c == '%') {
                __pc('%');
                total = total + 1;
            } else if (c == 'c') {
                argi = va_arg(ap, int);
                total = total + __pad(1, width, ' ');
                __pc(argi);
                total = total + 1;
            } else if (c == 's') {
                args = (char *)va_arg(ap, char *);
                have = 0;
                while (args[have] != 0) have = have + 1;
                total = total + __pad(have, width, ' ');
                total = total + __puts_n(args, have);
            } else if (c == 'd' || c == 'i') {
                argi = va_arg(ap, int);
                neg = 0;
                if (argi < 0) neg = 1;
                if (neg) have = 1 + __ndig(0 - argi, 10);
                else     have = __ndig(argi, 10);
                if (zero) {
                    if (neg) { __pc('-'); total = total + 1; argi = 0 - argi; }
                    total = total + __pad(have - neg, width - neg, '0');
                    total = total + __emit_udec(argi, 10, 0);
                } else {
                    total = total + __pad(have, width, ' ');
                    total = total + __emit_dec(argi);
                }
            } else if (c == 'u') {
                argu = va_arg(ap, int);
                have = __ndig(argu, 10);
                total = total + __pad(have, width, zero ? '0' : ' ');
                total = total + __emit_udec(argu, 10, 0);
            } else if (c == 'x' || c == 'X') {
                argu = va_arg(ap, int);
                have = __ndig(argu, 16);
                total = total + __pad(have, width, zero ? '0' : ' ');
                total = total + __emit_udec(argu, 16, c == 'X');
            } else {
                /* unknown conversion: emit literally */
                __pc('%');
                __pc(c);
                total = total + 2;
            }
        }
    }
    return total;
}

int vprintf(char *fmt, int ap) {
    return vfprintf(1, fmt, ap);
}

int printf(char *fmt, ...) {
    int r;
    int ap;
    va_start(ap, fmt);
    r = vfprintf(1, fmt, ap);
    va_end(ap);
    return r;
}

int fprintf(int stream, char *fmt, ...) {
    int r;
    int ap;
    va_start(ap, fmt);
    r = vfprintf(stream, fmt, ap);
    va_end(ap);
    return r;
}

int fputc(int c, int stream) {
    __pc(c);
    return c;
}

int fputs(char *s, int stream) {
    int i;
    i = 0;
    while (s[i] != 0) { __pc(s[i]); i = i + 1; }
    return i;
}
