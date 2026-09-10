/* uniq — collapse ADJACENT identical lines of stdin to a single line.
 * Faithful to GNU `uniq` default (no flags): only consecutive duplicate
 * lines are merged; the FIRST of each run is printed.  Comparison is over
 * the full line content (the bytes up to, but not including, the newline).
 * A final line with no trailing newline is still treated as a line and
 * printed (with its missing newline NOT invented — GNU uniq preserves the
 * absence of a trailing newline on the last line; here each emitted line is
 * followed by a newline, matching GNU uniq which terminates every output
 * line with a newline).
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

/* 1 if the n1-byte line a equals the n2-byte line b, else 0. */
int lineeq(char *a, int n1, char *b, int n2)
{
    int i;
    if (n1 != n2) { return 0; }
    i = 0;
    while (i < n1) {
        if ((a[i] & 255) != (b[i] & 255)) { return 0; }
        i = i + 1;
    }
    return 1;
}

int main(int argc, char **argv)
{
    char *cur;
    char *prev;
    int ncur;
    int nprev;
    int have_prev;
    int c;
    int i;
    char *tmp;
    int tn;

    cur = malloc(65536);
    prev = malloc(65536);
    have_prev = 0;
    nprev = 0;
    ncur = 0;

    c = rdc();
    while (c != -1) {
        if (c == 10) {
            /* cur[0..ncur) is a complete line */
            if (have_prev == 0 || lineeq(cur, ncur, prev, nprev) == 0) {
                i = 0;
                while (i < ncur) { wrc(cur[i] & 255); i = i + 1; }
                wrc(10);
                /* swap cur <-> prev so prev holds the just-emitted line */
                tmp = prev; prev = cur; cur = tmp;
                nprev = ncur;
                have_prev = 1;
            }
            ncur = 0;
        } else {
            cur[ncur] = c; ncur = ncur + 1;
        }
        c = rdc();
    }
    /* trailing line with no newline */
    if (ncur > 0) {
        if (have_prev == 0 || lineeq(cur, ncur, prev, nprev) == 0) {
            i = 0;
            while (i < ncur) { wrc(cur[i] & 255); i = i + 1; }
            wrc(10);
        }
    }
    return 0;
}
