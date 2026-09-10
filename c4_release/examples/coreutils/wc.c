/* wc — count lines, words, and bytes of stdin, then print the three counts
 * followed by a newline, in the GNU `wc` default field format:
 *     "%7d%7d%7d\n"   (lines, words, bytes; each right-justified in width 7)
 * Faithful to GNU wc's default (no filename argument -> counts stdin, no name
 * printed).  A "word" is a maximal run of non-whitespace; whitespace is space
 * (32), tab (9), newline (10), CR (13), VT (11), FF (12) — matching isspace().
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

/* is c a whitespace character (isspace subset)? */
int isws(int c)
{
    if (c == 32) { return 1; }   /* space */
    if (c == 9)  { return 1; }   /* \t */
    if (c == 10) { return 1; }   /* \n */
    if (c == 13) { return 1; }   /* \r */
    if (c == 11) { return 1; }   /* \v */
    if (c == 12) { return 1; }   /* \f */
    return 0;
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
    /* leading pad */
    i = width - n;
    while (i > 0) { wrc(32); i = i - 1; }
    /* digits are in buf reversed */
    i = n - 1;
    while (i >= 0) { wrc(buf[i] & 255); i = i - 1; }
    return 0;
}

int main(int argc, char **argv)
{
    int lines;
    int words;
    int bytes;
    int inword;
    int c;

    lines = 0;
    words = 0;
    bytes = 0;
    inword = 0;

    c = rdc();
    while (c != -1) {
        bytes = bytes + 1;
        if (c == 10) { lines = lines + 1; }
        if (isws(c)) {
            inword = 0;
        } else {
            if (inword == 0) { words = words + 1; }
            inword = 1;
        }
        c = rdc();
    }

    wrfield(lines, 7);
    wrfield(words, 7);
    wrfield(bytes, 7);
    wrc(10);
    return 0;
}
