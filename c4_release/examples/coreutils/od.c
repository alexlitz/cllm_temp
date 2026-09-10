/* od — dump stdin as hex bytes.  Implements the  od -An -tx1  form: each input
 * byte printed as two lowercase hex digits, 16 per line, space-separated, with a
 * leading space before each byte and a trailing newline per line (byte-exact to
 * GNU `od -An -tx1`).  (Documented subset: only -An -tx1 is emulated; it is the
 * default output shape this program always produces.)
 * c4-subset C (gcc -m32 -std=c90 -w + compiler32).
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

int hexd(int v)
{
    if (v < 10) { return 48 + v; }     /* '0'..'9' */
    return 97 + (v - 10);              /* 'a'..'f' */
}

int main(int argc, char **argv)
{
    int c;
    int col;
    col = 0;
    c = rdc();
    while (c != -1) {
        wrc(32);                   /* leading space */
        wrc(hexd((c / 16) & 15));
        wrc(hexd(c & 15));
        col = col + 1;
        if (col == 16) { wrc(10); col = 0; }
        c = rdc();
    }
    if (col > 0) { wrc(10); }
    return 0;
}
