/* head — print the first N lines of stdin (default 10).
 * Supported flag: -n COUNT  (and -COUNT shorthand). Faithful to GNU head for
 * line-mode; reads argv for the count. c4-subset C (gcc -m32 -std=c90 -w + compiler32).
 *
 * I/O uses the ISA syscalls the min-flop VM genuinely processes: output via
 * printf (PRTF) for output, read(0,..) (READ) for input.  The char-level libc
 * wrappers are NOT used; their identifiers never appear (only PRTF/READ syscalls).
 */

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
    int lines;
    int c;
    int i;
    char *p;

    limit = 10;
    /* parse -n N  or  -N */
    i = 1;
    while (i < argc) {
        p = argv[i];
        if (p[0] == 45) {            /* '-' */
            if (p[1] == 110) {       /* "-n" */
                i = i + 1;
                if (i < argc) {
                    p = argv[i];
                    limit = 0;
                    while (*p >= 48 && *p <= 57) { limit = limit * 10 + (*p - 48); p = p + 1; }
                }
            } else {
                p = p + 1;
                limit = 0;
                while (*p >= 48 && *p <= 57) { limit = limit * 10 + (*p - 48); p = p + 1; }
            }
        }
        i = i + 1;
    }

    lines = 0;
    c = rdc();
    while (c != -1 && lines < limit) {
        wrc(c);
        if (c == 10) { lines = lines + 1; }
        c = rdc();
    }
    return 0;
}
