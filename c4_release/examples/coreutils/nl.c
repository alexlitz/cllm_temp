/* nl — number the lines of stdin.  Faithful to GNU `nl` defaults:
 *   - body numbering style "t": number only NON-EMPTY lines (empty lines
 *     get blank number-field padding but no number);
 *   - line-number field width 6, right-justified, followed by a TAB (the
 *     GNU default separator), matching the default "%6d\t" layout;
 *   - an unnumbered (empty) line still emits the 6-space field + TAB, so
 *     the body text stays column-aligned (matches GNU nl byte-for-byte);
 *   - the running counter only advances on numbered (non-empty) lines.
 * A final line with no trailing newline is still processed (printed, and
 * numbered if non-empty), matching GNU nl.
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

/* write a non-negative int right-justified in a field of `width` spaces. */
int wrfield(int v, int width)
{
    char *buf;
    int n;
    int i;

    buf = malloc(32);
    n = 0;
    if (v == 0) { buf[n] = 48; n = n + 1; }
    while (v > 0) { buf[n] = 48 + (v % 10); n = n + 1; v = v / 10; }
    i = width - n;
    while (i > 0) { wrc(32); i = i - 1; }
    i = n - 1;
    while (i >= 0) { wrc(buf[i] & 255); i = i - 1; }
    return 0;
}

int main(int argc, char **argv)
{
    char *buf;
    int n;
    int c;
    int count;
    int i;

    buf = malloc(65536);
    count = 0;
    n = 0;
    c = rdc();
    while (c != -1) {
        if (c == 10) {
            /* a complete line (buf[0..n), empty if n==0) */
            if (n > 0) {
                count = count + 1;
                wrfield(count, 6);
                wrc(9);               /* TAB separator after the number */
                i = 0;
                while (i < n) { wrc(buf[i] & 255); i = i + 1; }
            } else {
                /* GNU nl unnumbered (empty) line: 6-wide blank field + one
                 * blank separator column = 7 spaces, no TAB, no content. */
                i = 0; while (i < 7) { wrc(32); i = i + 1; }
            }
            wrc(10);
            n = 0;
        } else {
            buf[n] = c; n = n + 1;
        }
        c = rdc();
    }
    /* trailing line with no newline: GNU nl still numbers it and supplies
     * the missing terminating newline. */
    if (n > 0) {
        count = count + 1;
        wrfield(count, 6);
        wrc(9);
        i = 0;
        while (i < n) { wrc(buf[i] & 255); i = i + 1; }
        wrc(10);
    }
    return 0;
}
