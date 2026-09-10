/* base64 — encode stdin to base64 (RFC 4648), wrapping at 76 columns like GNU
 * base64's default.  (Documented subset: encode only; no -d decode, no -w flag.)
 * Byte-exact to `base64` on the same input.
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

int enc(int v)
{
    /* 0..25 -> A-Z, 26..51 -> a-z, 52..61 -> 0-9, 62 -> '+', 63 -> '/' */
    if (v < 26) { return 65 + v; }
    if (v < 52) { return 97 + (v - 26); }
    if (v < 62) { return 48 + (v - 52); }
    if (v == 62) { return 43; }
    return 47;
}

int main(int argc, char **argv)
{
    int b0;
    int b1;
    int b2;
    int n;        /* bytes read into the current triple */
    int col;      /* output column for 76-wrap */
    int o;

    col = 0;
    b0 = rdc();
    while (b0 != -1) {
        b1 = rdc();
        b2 = rdc();
        n = 1;
        if (b1 != -1) { n = 2; }
        if (b2 != -1) { n = 3; }
        if (b1 == -1) { b1 = 0; }
        if (b2 == -1) { b2 = 0; }

        o = (b0 / 4) & 63;               wrc(enc(o)); col = col + 1; if (col == 76) { wrc(10); col = 0; }
        o = ((b0 * 16) + (b1 / 16)) & 63; wrc(enc(o)); col = col + 1; if (col == 76) { wrc(10); col = 0; }
        if (n > 1) { o = ((b1 * 4) + (b2 / 64)) & 63; wrc(enc(o)); }
        else { wrc(61); }            /* '=' */
        col = col + 1; if (col == 76) { wrc(10); col = 0; }
        if (n > 2) { o = b2 & 63; wrc(enc(o)); }
        else { wrc(61); }
        col = col + 1; if (col == 76) { wrc(10); col = 0; }

        b0 = rdc();
    }
    wrc(10);                         /* GNU base64 ends output with a newline */
    return 0;
}
