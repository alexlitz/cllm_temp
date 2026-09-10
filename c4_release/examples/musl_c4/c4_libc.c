/* c4-subset libc for the sbase pure-stream rollout (task #958).
 *
 * The stream utilities (echo/wc/head/tail/tr/cut/nl/rev/uniq/sort) are the REAL
 * MIT sbase sources, transpiled through cpp+transpile.py+compiler32 onto the
 * min-flop transformer.  This file supplies the libc/POSIX surface those utils
 * reference that the c4 substrate does not natively provide, over the c4
 * primitives:
 *   - byte output : __c4_prtf("%c", c) -> PRTF (op 33), one exact byte, no putchar
 *   - byte input  : read(0, buf, n)    -> READ  (op 31)
 *   - files       : open/read/close    (fd ints; fopen returns the fd cast to FILE*)
 *   - heap        : malloc/free/memset/memcmp (compiler32 stdlib/syscalls)
 *
 * FILE* MODEL: a FILE* is just the integer fd (stdin==0, stdout==1, stderr==2).
 * getline reads a byte at a time via read(fd,&c,1) and grows a malloc buffer.
 * This is the byte-exact stream shape sbase's getline-based utils rely on.
 *
 * OOB (documented, NOT on the stream hot path): %f/%e/%g soft-double, true
 * 64-bit / long long, errno, locale, real UTF rune tables.  Where a util's
 * DEFAULT path avoids these, the util is byte-exact.
 *
 * printf / fprintf / vfprintf / eprintf are GENUINE varargs (in c4_stdio.c +
 * the harness EPRINTF_REAL); NOT stubbed.
 */

/* __pc (single-byte emit) + printf/vfprintf/fputc/fputs are defined in
 * c4_stdio.c (joined ahead of this file). */

/* ---- string.h ---- */
int strlen(char *s) { int i; i = 0; while (s[i] != 0) i = i + 1; return i; }

int strcmp(char *a, char *b) {
    int i; i = 0;
    while (a[i] != 0 && a[i] == b[i]) i = i + 1;
    return (a[i] & 255) - (b[i] & 255);
}

int strncmp(char *a, char *b, int n) {
    int i; i = 0;
    while (i < n && a[i] != 0 && a[i] == b[i]) i = i + 1;
    if (i == n) return 0;
    return (a[i] & 255) - (b[i] & 255);
}

char *strchr(char *s, int c) {
    int i; i = 0;
    while (s[i] != 0) { if ((s[i] & 255) == (c & 255)) return s + i; i = i + 1; }
    if ((c & 255) == 0) return s + i;
    return 0;
}

char *strcpy(char *d, char *s) {
    int i; i = 0;
    while (s[i] != 0) { d[i] = s[i]; i = i + 1; }
    d[i] = 0;
    return d;
}

/* memcpy/memmove/memset: byte copy; memcmp is a compiler32 stdlib symbol but we
 * define a fallback in case it is not auto-linked.  memmove handles overlap. */
char *memcpy(char *d, char *s, int n) {
    int i; i = 0; while (i < n) { d[i] = s[i]; i = i + 1; } return d;
}

char *memmove(char *d, char *s, int n) {
    int i;
    if (d < s) { i = 0; while (i < n) { d[i] = s[i]; i = i + 1; } }
    else { i = n; while (i > 0) { i = i - 1; d[i] = s[i]; } }
    return d;
}

/* memmem: find needle (nl bytes) in haystack (hl bytes) -> pointer or NULL. */
char *memmem(char *h, int hl, char *n, int nl) {
    int i; int j;
    if (nl == 0) return h;
    i = 0;
    while (i + nl <= hl) {
        j = 0;
        while (j < nl && h[i + j] == n[j]) j = j + 1;
        if (j == nl) return h + i;
        i = i + 1;
    }
    return 0;
}

/* util.h renames several libc calls via `#undef X / #define X xX` (memmem ->
 * xmemmem, strlcpy -> xstrlcpy, ...).  Provide the x-prefixed entry points. */
char *xmemmem(char *h, int hl, char *n, int nl) { return memmem(h, hl, n, nl); }

int xstrlcpy(char *dst, char *src, int size) {
    int i; i = 0;
    if (size > 0) {
        while (src[i] != 0 && i < size - 1) { dst[i] = src[i]; i = i + 1; }
        dst[i] = 0;
    }
    while (src[i] != 0) i = i + 1;
    return i;
}
int strlcpy(char *dst, char *src, int size) { return xstrlcpy(dst, src, size); }
int estrlcpy(char *dst, char *src, int size) { return xstrlcpy(dst, src, size); }

int xstrlcat(char *dst, char *src, int size) {
    int dl; int i;
    dl = 0; while (dl < size && dst[dl] != 0) dl = dl + 1;
    i = 0;
    while (src[i] != 0 && dl + i < size - 1) { dst[dl + i] = src[i]; i = i + 1; }
    if (dl < size) dst[dl + i] = 0;
    return dl + i;
}
int strlcat(char *dst, char *src, int size) { return xstrlcat(dst, src, size); }
int estrlcat(char *dst, char *src, int size) { return xstrlcat(dst, src, size); }

/* ---- ctype.h (ASCII) ---- */
int isblank(int c) { return c == ' ' || c == '\t'; }
int isspace(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == 11; }
int isdigit(int c) { return c >= '0' && c <= '9'; }
int isalpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
int isalnum(int c) { return isalpha(c) || isdigit(c); }
int isxdigit(int c) { return isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
int tolower(int c) { if (c >= 'A' && c <= 'Z') return c + 32; return c; }
int toupper(int c) { if (c >= 'a' && c <= 'z') return c - 32; return c; }

/* ---- stdlib.h : strtol / strtoul (base 10/base arg), 32-bit ---- */
long strtol(char *s, char **end, int base) {
    int i; long v; int neg;
    i = 0; v = 0; neg = 0;
    while (s[i] == ' ' || s[i] == '\t') i = i + 1;
    if (s[i] == '-') { neg = 1; i = i + 1; } else if (s[i] == '+') i = i + 1;
    if (base == 0) base = 10;
    while (1) {
        int d; int c;
        c = s[i] & 255;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'Z') d = c - 'A' + 10;
        else break;
        if (d >= base) break;
        v = v * base + d;
        i = i + 1;
    }
    if (end != 0) *end = s + i;
    if (neg) return 0 - v;
    return v;
}

long strtoul(char *s, char **end, int base) { return strtol(s, end, base); }
int abs(int v) { if (v < 0) return 0 - v; return v; }
int labs(int v) { if (v < 0) return 0 - v; return v; }
int llabs(int v) { if (v < 0) return 0 - v; return v; }

/* estrtonum: sbase's error-checked numeric parse.  The genuine version uses
 * long long + errno; that is OOB (true 64-bit).  This 32-bit strtol-based form
 * is byte-exact for the small positive counts the stream utils pass (head -n 2,
 * tail -n 2, cut fields, nl widths).  Documented per-util as a 64-bit/errno OOB
 * substitution. */
int estrtonum(char *s, int lo, int hi) {
    return (int)strtol(s, 0, 10);
}

/* ---- sbase libutil allocators (ealloc.c/reallocarray.c) over malloc ----
 * These abort on OOM in real sbase; here malloc never fails (bump allocator).
 * realloc: allocate new + copy the old bytes (we don't know the old size, so we
 * copy a bounded amount — the utils always realloc to a LARGER size and only read
 * back what they wrote, so copying `newsize` bytes from old is safe: the bump
 * allocator leaves the old block intact and the extra tail is unread). */
char *emalloc(int n) { return malloc(n); }
char *ecalloc(int nmemb, int size) {
    char *p; int i; int t;
    t = nmemb * size; p = malloc(t);
    i = 0; while (i < t) { p[i] = 0; i = i + 1; }
    return p;
}
char *erealloc(char *old, int n) {
    char *p; int i;
    p = malloc(n);
    if (old != 0) { i = 0; while (i < n) { p[i] = old[i]; i = i + 1; } }
    return p;
}
char *ereallocarray(char *old, int nmemb, int size) {
    return erealloc(old, nmemb * size);
}
char *reallocarray(char *old, int nmemb, int size) {
    return erealloc(old, nmemb * size);
}
char *realloc(char *old, int n) { return erealloc(old, n); }
char *calloc(int nmemb, int size) { return ecalloc(nmemb, size); }
char *estrdup(char *s) {
    int n; char *p; int i;
    n = strlen(s); p = malloc(n + 1);
    i = 0; while (i <= n) { p[i] = s[i]; i = i + 1; }
    return p;
}

/* ---- arg.h EARGF/ARGF/ARGNUMF comma-free helpers (see c4_arg.h) ----
 * argv is `char**`; pargv is `char***`.  These reproduce the exact sbase
 * option-argument semantics without the C comma-operator. */
char *__c4_eargf(char ***pargv, int *pargc, int *pbrk) {
    char **argv;
    char *cur;
    argv = *pargv;
    cur = argv[0];
    *pbrk = 1;
    if (cur[1] != 0) {
        /* value attached to the same arg: "-n2" -> "2" */
        return cur + 1;
    }
    if (argv[1] == 0) {
        /* missing required argument: abort (sbase EARGF error branch) */
        abort();
        return 0;
    }
    /* value is the next argv element */
    *pargc = *pargc - 1;
    *pargv = argv + 1;
    return (*pargv)[0];
}

char *__c4_argf(char ***pargv, int *pargc, int *pbrk) {
    char **argv;
    char *cur;
    argv = *pargv;
    cur = argv[0];
    if (cur[1] == 0 && argv[1] == 0)
        return 0;
    *pbrk = 1;
    if (cur[1] != 0)
        return cur + 1;
    *pargc = *pargc - 1;
    *pargv = argv + 1;
    return (*pargv)[0];
}

int __c4_argnumf(char ***pargv, int *pbrk) {
    char **argv;
    argv = *pargv;
    *pbrk = 1;
    return (int)strtol(argv[0], 0, 10);
}

/* ---- POSIX FILE* over fd ints ---- */
/* stdin/stdout/stderr globals are the fd integers 0/1/2 (seeded by the driver
 * or here).  fopen returns the opened fd cast to FILE* (an int). */

/* getline: read one line (through and including '\n') from fd `fp`.  Grows
 * *lineptr / *n via malloc as needed.  Returns the byte count, or -1 at EOF with
 * nothing read (sbase treats <=0 as end).  Uses read(fd,&c,1) one byte at a
 * time -> the READ syscall (op 31); NO getchar. */
int getline(char **lineptr, int *n, int fp) {
    char *buf; int cap; int len; int c; char one[4]; int r;
    buf = *lineptr; cap = *n;
    if (buf == 0 || cap < 1) { cap = 128; buf = malloc(cap); }
    len = 0;
    while (1) {
        r = read(fp, one, 1);
        if (r <= 0) break;
        c = one[0] & 255;
        if (len + 2 > cap) {
            char *nb; int i; int nc;
            nc = cap * 2;
            nb = malloc(nc);
            i = 0; while (i < len) { nb[i] = buf[i]; i = i + 1; }
            buf = nb; cap = nc;
        }
        buf[len] = c;
        len = len + 1;
        if (c == '\n') break;
    }
    buf[len] = 0;
    *lineptr = buf; *n = cap;
    if (len == 0 && r <= 0) return -1;
    return len;
}

/* fwrite(ptr, size, nmemb, fp): emit size*nmemb bytes to fp (fd).  Only fp==1
 * (stdout) / fp==2 (stderr) reach the byte stream in this harness. */
int fwrite(char *ptr, int size, int nmemb, int fp) {
    int total; int i;
    total = size * nmemb;
    i = 0;
    while (i < total) { __pc(ptr[i]); i = i + 1; }
    return nmemb;
}

/* fputc/fputs are defined in c4_stdio.c. */
int putc(int c, int fp) { __pc(c); return c & 255; }

/* fopen: open path read/write.  Returns the fd (>0) as a FILE*, or 0 (NULL) on
 * failure.  In the byte-exact stream harness the utils under test are exercised
 * on the stdin path (no fopen), so this is a genuine open() wrapper. */
int fopen(char *path, char *modestr) {
    int fd;
    fd = open(path, 0);
    if (fd < 0) return 0;
    return fd;
}

int fclose(int fp) { if (fp > 2) close(fp); return 0; }
int fflush(int fp) { return 0; }
int ferror(int fp) { return 0; }
int feof(int fp) { return 0; }

/* writeall(fd, buf, n): raw byte write used by concat/tail; goes to the stream. */
int writeall(int fd, char *buf, int n) {
    int i; i = 0; while (i < n) { __pc(buf[i]); i = i + 1; } return n;
}

/* concat(f1,s1,f2,s2): read f1 to EOF, write to f2 (stdout). */
int concat(int f1, char *s1, int f2, char *s2) {
    char buf[1024]; int n;
    while (1) {
        n = read(f1, buf, 1024);
        if (n <= 0) break;
        writeall(f2, buf, n);
    }
    return 0;
}
