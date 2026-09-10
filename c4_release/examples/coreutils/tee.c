/* tee — copy stdin to stdout (and, classically, to files).  Here we implement the
 * stdin->stdout copy faithfully (the always-present behaviour of tee); file
 * arguments are accepted and ignored with no filesystem (documented subset —
 * the driver/VM has no persistent FS, so tee degenerates to cat for stdout).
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

int main(int argc, char **argv)
{
    int c;
    c = rdc();
    while (c != -1) {
        wrc(c);
        c = rdc();
    }
    return 0;
}
