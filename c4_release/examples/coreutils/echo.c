/* echo — write its arguments to stdout, separated by single spaces, followed by a
 * newline.  Supported flag: -n (suppress the trailing newline).  Faithful to the
 * POSIX/GNU echo core behaviour (no backslash-escape interpretation, matching
 * `gcc -m32 -std=c90` echo without -e).  Reads argv.  c4-subset C.
 *
 * I/O uses the ISA syscalls the min-flop VM genuinely processes: output via
 * printf (PRTF).  The char-level libc wrappers are NOT used; their identifiers
 * never appear (only the PRTF syscall).  echo reads no stdin.
 */

/* write one byte to stdout (byte-exact via printf %c). */
int wrc(int c)
{
    printf("%c", c);
    return c;
}

/* write a NUL-terminated string, byte by byte. */
int wrs(char *s)
{
    while (*s != 0) { wrc(*s & 255); s = s + 1; }
    return 0;
}

int main(int argc, char **argv)
{
    int i;
    int nflag;
    char *p;

    i = 1;
    nflag = 0;
    /* leading -n suppresses the trailing newline (single-flag, GNU-core subset) */
    if (i < argc) {
        p = argv[i];
        if (p[0] == 45 && p[1] == 110 && p[2] == 0) {   /* exactly "-n" */
            nflag = 1;
            i = i + 1;
        }
    }

    while (i < argc) {
        if (i > 1 + nflag) { wrc(32); }   /* space between args (not before first) */
        wrs(argv[i]);
        i = i + 1;
    }
    if (nflag == 0) { wrc(10); }          /* trailing newline unless -n */
    return 0;
}
