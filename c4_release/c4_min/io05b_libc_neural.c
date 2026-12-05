// llmvm-qwen2.5-0.5b I/O build, NEURAL mode C library (docs/IO_05B.md).
// Linked by c4_min/io05b_link.py after the user's program; compiled by compiler32 and
// executed by the transformer like any other code.  Only two primitives are not C:
//   __c4_prtf(c)   -> PSH; PRTF; ADJ  (compiler32's raw-PRTF alias; inside this library the
//                     linker keeps PRTF raw: one visible output byte = AX & 255)
//   __raw_inreq()  -> [ENT 0; READ 0; LEV]             (frame ends with TOOL_CALL: need stdin)
// The linker retargets every call of __raw_inreq to that stub, and rewrites the
// program's printf/read/open/close/getchar/putchar call sites to the __lib_* functions.
// Input section row i: data byte at 0x10000 + i (T_IB), stdin byte at 0xC00000 + i (T_IS), flag at 0xE00000 + i (1 = T_IE, 2 = T_IEOF).
// Rows 0 .. DLEN-1 are the data segment; stdin starts at DLEN (patched constant 0x7E1DA7A0).

//@sec core
int __io_cur;
int __io_ready;

int __raw_inreq() { return 0; }

int __io_start() {
    if (__io_ready == 0) { __io_cur = 0x7E1DA7A0; __io_ready = 1; }
    return 0;
}

//@sec getchar
// next stdin byte, -1 at EOF; a boundary row (T_IE) requests more input.
int __lib_getchar() {
    int i; int f; int r;
    __io_start();
    r = 0 - 2;
    while (r == 0 - 2) {
        i = __io_cur;
        f = *(char *)(0xE00000 + i);
        if (f == 2) { r = 0 - 1; }
        else if (f == 1) { __io_cur = i + 1; __raw_inreq(); }
        else { __io_cur = i + 1; r = *(char *)(0xC00000 + i) & 255; }
    }
    return r;
}

//@sec putchar
int __lib_putchar(int c) { __c4_prtf(c & 255); return c & 255; }

//@sec read
// read(0, buf, n): the bytes already delivered (at least one, requesting more if none),
// 0 at EOF; other fds -1.
int __lib_read(int fd, char *buf, int n) {
    int k; int i; int f; int go;
    if (fd != 0) return 0 - 1;
    __io_start();
    k = 0; go = 1;
    while (go && k < n) {
        i = __io_cur;
        f = *(char *)(0xE00000 + i);
        if (f == 2) { go = 0; }
        else if (f == 1) {
            if (k > 0) { go = 0; }
            else { __io_cur = i + 1; __raw_inreq(); }
        }
        else { *(buf + k) = *(char *)(0xC00000 + i); __io_cur = i + 1; k = k + 1; }
    }
    return k;
}

//@sec open
int __lib_open(char *path, int flags) { return 0 - 1; }
//@sec close
int __lib_close(int fd) { return 0 - 1; }

//@sec printf
// ---- printf ---------------------------------------------------------------------------
// %[-0][width][.prec][l|h]{d,i,u,x,X,c,s,%}.  Digits are signed-safe (unsigned or signed DIV/MOD); the digit
// buffer is a fixed scratch address (no arrays in c4).  Literal runs take a short loop.
int __pf_pad(int c, int n) { int k; k = n; while (k > 0) { __c4_prtf(c); k = k - 1; } if (n > 0) return n; return 0; }

// fl: 1 = left, 2 = zero; sign: 1 = '-'
int __pf_num(int v, int base, int alpha, int sign, int fl, int width, int prec) {
    char *buf; int len; int d; int pad; int zp; int t;
    buf = (char *)0xD00000;
    len = 0;
    while (v) {
        // a word >= 2^31 is negative under signed DIV/MOD: take one digit as an unsigned step,
        // floor(v / base) = floor((v >> 1 & INT_MAX) / (base / 2)); identical on unsigned builds
        if (v < 0) { t = ((v >> 1) & 2147483647) / (base >> 1); d = v - t * base; v = t; }
        else { d = v % base; v = v / base; }
        if (d < 10) *(buf + len) = d + 48; else *(buf + len) = d + alpha;
        len = len + 1;
    }
    if (len == 0) { if (prec < 0) { *buf = 48; len = 1; } }
    zp = 0; if (prec > len) zp = prec - len;
    pad = width - len - zp - sign;
    if (pad < 0) pad = 0;
    if (fl == 2) { if (prec < 0) { zp = zp + pad; pad = 0; } }
    t = len + zp + sign + pad;
    if ((fl & 1) == 0) __pf_pad(32, pad);
    if (sign) __c4_prtf(45);
    __pf_pad(48, zp);
    while (len) { len = len - 1; __c4_prtf(*(buf + len)); }
    if (fl & 1) __pf_pad(32, pad);
    return t;
}

int __lib_printf(int argc) {
    int *ap; char *f; char *s; int c; int n; int fl; int width; int prec; int v; int len;
    ap = &argc;
    ap = ap + 3 + argc - 2;           // first vararg; later ones at lower addresses
    f = (char *)*(ap + 1);
    n = 0;
    c = *f;
    while (c) {
        if (c != 37) {
            s = f;
            while (c && c != 37) { __c4_prtf(c); f = f + 1; c = *f; }
            n = n + (f - s);
        } else {
            f = f + 1; c = *f;
            fl = 0; width = 0; prec = 0 - 1;
            while (c == 45 || c == 48) { if (c == 45) fl = fl | 1; else fl = fl | 2; f = f + 1; c = *f; }
            while (c >= 48 && c <= 57) { width = width * 10 + c - 48; f = f + 1; c = *f; }
            if (c == 46) {
                prec = 0; f = f + 1; c = *f;
                while (c >= 48 && c <= 57) { prec = prec * 10 + c - 48; f = f + 1; c = *f; }
            }
            while (c == 108 || c == 104) { f = f + 1; c = *f; }
            if (c == 100 || c == 105) {
                v = *ap; ap = ap - 1;
                if (v < 0) n = n + __pf_num(0 - v, 10, 87, 1, fl, width, prec);
                else n = n + __pf_num(v, 10, 87, 0, fl, width, prec);
            }
            else if (c == 120) { v = *ap; ap = ap - 1; n = n + __pf_num(v, 16, 87, 0, fl, width, prec); }
            else if (c == 117) { v = *ap; ap = ap - 1; n = n + __pf_num(v, 10, 87, 0, fl, width, prec); }
            else if (c == 88) { v = *ap; ap = ap - 1; n = n + __pf_num(v, 16, 55, 0, fl, width, prec); }
            else if (c == 99) {
                v = *ap; ap = ap - 1;
                if ((fl & 1) == 0) n = n + __pf_pad(32, width - 1);
                __c4_prtf(v); n = n + 1;
                if (fl & 1) n = n + __pf_pad(32, width - 1);
            }
            else if (c == 115) {
                s = (char *)*ap; ap = ap - 1;
                len = 0;
                if (prec < 0) { while (*(s + len)) len = len + 1; }
                else { while (len < prec && *(s + len)) len = len + 1; }
                if ((fl & 1) == 0) n = n + __pf_pad(32, width - len);
                v = 0;
                while (v < len) { __c4_prtf(*(s + v)); v = v + 1; }
                n = n + len;
                if (fl & 1) n = n + __pf_pad(32, width - len);
            }
            else if (c == 37) { __c4_prtf(37); n = n + 1; }
            else if (c == 0) { f = f - 1; }
            else { __c4_prtf(37); __c4_prtf(c); n = n + 2; }
            f = f + 1; c = *f;
        }
    }
    return n;
}

//@sec printf_lite
// printf without flags/width/precision (linked when no format string in the program has any):
// %d %i %u %x %X %c %s %%.
int __pf_u(int v, int base, int alpha) {
    char *buf; int len; int d; int t;
    buf = (char *)0xD00000;
    len = 0;
    while (v) { if (v < 0) { t = ((v >> 1) & 2147483647) / (base >> 1); d = v - t * base; v = t; } else { d = v % base; v = v / base; } if (d < 10) *(buf + len) = d + 48; else *(buf + len) = d + alpha; len = len + 1; }
    if (len == 0) { __c4_prtf(48); return 1; }
    t = len;
    while (len) { len = len - 1; __c4_prtf(*(buf + len)); }
    return t;
}

int __lib_printf(int argc) {
    int *ap; char *f; char *s; int c; int n; int v;
    ap = &argc;
    ap = ap + 3 + argc - 2;
    f = (char *)*(ap + 1);
    n = 0;
    c = *f;
    while (c) {
        if (c != 37) {
            s = f;
            while (c && c != 37) { __c4_prtf(c); f = f + 1; c = *f; }
            n = n + (f - s);
        } else {
            f = f + 1; c = *f;
            while (c == 108 || c == 104) { f = f + 1; c = *f; }
            if (c == 100 || c == 105) {
                v = *ap; ap = ap - 1;
                if (v < 0) { __c4_prtf(45); n = n + 1 + __pf_u(0 - v, 10, 87); }
                else n = n + __pf_u(v, 10, 87);
            }
            else if (c == 99) { __c4_prtf(*ap); ap = ap - 1; n = n + 1; }
            else if (c == 115) { s = (char *)*ap; ap = ap - 1; while (*s) { __c4_prtf(*s); s = s + 1; n = n + 1; } }
            else if (c == 120) { n = n + __pf_u(*ap, 16, 87); ap = ap - 1; }
            else if (c == 117) { n = n + __pf_u(*ap, 10, 87); ap = ap - 1; }
            else if (c == 88) { n = n + __pf_u(*ap, 16, 55); ap = ap - 1; }
            else if (c == 37) { __c4_prtf(37); n = n + 1; }
            else if (c == 0) { f = f - 1; }
            else { __c4_prtf(37); __c4_prtf(c); n = n + 2; }
            f = f + 1; c = *f;
        }
    }
    return n;
}
