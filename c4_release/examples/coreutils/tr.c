/* tr — translate or delete characters.  tr SET1 SET2  (translate), tr -d SET1 (delete).
 * SETs are literal character lists (no ranges/classes — documented subset).
 * Faithful to GNU tr for the literal-set translate and -d delete modes.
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
    char *set1;
    char *set2;
    int del;
    int c;
    int i;
    int found;
    char *a;
    char *b;

    del = 0;
    set1 = 0;
    set2 = 0;
    i = 1;
    while (i < argc) {
        a = argv[i];
        if (a[0] == 45 && a[1] == 100 && a[2] == 0) {   /* "-d" */
            del = 1;
        } else if (set1 == 0) {
            set1 = a;
        } else {
            set2 = a;
        }
        i = i + 1;
    }

    c = rdc();
    while (c != -1) {
        /* find c in set1 */
        found = -1;
        a = set1;
        i = 0;
        while (a != 0 && a[i] != 0) {
            if (a[i] == c) { found = i; }
            i = i + 1;
        }
        if (del) {
            if (found < 0) { wrc(c); }
        } else {
            if (found >= 0 && set2 != 0) {
                /* map to set2[found], clamped to the last char of set2 (GNU behaviour) */
                b = set2;
                i = 0;
                while (b[i] != 0 && i < found) { i = i + 1; }
                /* if set2 shorter, i stopped at last index; find last */
                if (b[i] == 0) { i = 0; while (b[i] != 0) { i = i + 1; } i = i - 1; }
                wrc(b[i]);
            } else {
                wrc(c);
            }
        }
        c = rdc();
    }
    return 0;
}
