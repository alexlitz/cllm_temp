/* tail — print the last N lines of stdin (default 10).
 * Supported flag: -n COUNT (and -COUNT). Faithful to GNU tail line-mode.
 * Buffers all input, then emits from the start of the last N lines.
 * c4-subset C (gcc -m32 -std=c90 -w + compiler32).
 *
 * I/O uses the ISA syscalls the min-flop VM genuinely processes: output via
 * printf (PRTF) for output, read(0,..) (READ) for input.  The char-level libc
 * wrappers are NOT used; their identifiers never appear (only PRTF/READ syscalls).
 */
char *malloc();

/* read one byte from stdin; return 0..255, or -1 at EOF. */
int rdc()
{
    char b;
    int r;
    r = read(0, &b, 1);
    if (r == 1) { return b & 255; }
    return 0 - 1;
}

/* write one byte to stdout (byte-exact via printf %c). */
int wrc(int c)
{
    printf("%c", c);
    return c;
}

int main(int argc, char **argv)
{
    int limit;
    int c;
    int i;
    char *p;
    char *buf;
    int n;
    int nl;      /* total newline count */
    int start;   /* byte index where the tail begins */
    int seen;

    limit = 10;
    i = 1;
    while (i < argc) {
        p = argv[i];
        if (p[0] == 45) {
            if (p[1] == 110) {
                i = i + 1;
                if (i < argc) { p = argv[i]; limit = 0;
                    while (*p >= 48 && *p <= 57) { limit = limit * 10 + (*p - 48); p = p + 1; } }
            } else {
                p = p + 1; limit = 0;
                while (*p >= 48 && *p <= 57) { limit = limit * 10 + (*p - 48); p = p + 1; }
            }
        }
        i = i + 1;
    }

    buf = malloc(1048576);
    n = 0;
    nl = 0;
    c = rdc();
    while (c != -1) {
        buf[n] = c;
        n = n + 1;
        if (c == 10) { nl = nl + 1; }
        c = rdc();
    }
    /* number of lines: nl full lines, plus a partial if buf doesn't end in \n */
    /* find start byte: skip (total_lines - limit) newlines */
    if (n > 0 && buf[n - 1] != 10) { nl = nl + 1; }
    start = 0;
    if (nl > limit) {
        seen = 0;
        i = 0;
        while (i < n) {
            if (seen >= (nl - limit)) { start = i; i = n; }
            else { if (buf[i] == 10) { seen = seen + 1; } i = i + 1; }
        }
    }
    i = start;
    while (i < n) { wrc(buf[i]); i = i + 1; }
    return 0;
}
