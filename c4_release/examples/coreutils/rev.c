/* rev — reverse the characters of each line of stdin.
 * c4-subset C: compiles with BOTH gcc -m32 -std=c90 -w AND src/compiler32.py.
 * Faithful to GNU rev's default: reverse each line; a final line without a
 * trailing newline is still reversed (newline positions are preserved).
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

int main()
{
    char *buf;
    int n;
    int c;
    int i;

    buf = malloc(65536);
    n = 0;
    c = rdc();
    while (c != -1) {
        if (c == 10) {
            i = n - 1;
            while (i >= 0) { wrc(buf[i]); i = i - 1; }
            wrc(10);
            n = 0;
        } else {
            buf[n] = c;
            n = n + 1;
        }
        c = rdc();
    }
    if (n > 0) {
        i = n - 1;
        while (i >= 0) { wrc(buf[i]); i = i - 1; }
    }
    return 0;
}
