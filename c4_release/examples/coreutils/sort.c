/* sort — sort lines of stdin in ascending byte (C-locale) order.
 * Default GNU sort under LC_ALL=C: lexicographic UNSIGNED-byte comparison.
 * Reads all lines into a pool, records each line start in a pointer array, then
 * sorts with a BOTTOM-UP STABLE MERGESORT -- O(n log n).  (Sorted output is
 * unique for a total byte order, and equal lines are byte-identical, so the
 * output bytes are identical to any correct sort incl. GNU sort / gcc.)
 * A final line with no trailing newline is still treated as a line and printed
 * with a newline (matches GNU sort).
 * c4-subset C (gcc -m32 -std=c90 -w + compiler32).
 *
 * I/O uses the ISA syscalls the min-flop VM genuinely processes: printf (PRTF)
 * for output, read(0,..) (READ) for input.  No char-wrapper builtins appear.
 */
char *malloc();

int rdc()
{
    char b;
    int r;
    r = read(0, &b, 1);
    if (r == 1) { return b & 255; }
    return 0 - 1;
}

int wrc(int c)
{
    printf("%c", c);
    return c;
}

int scmp(char *a, char *b)
{
    int x;
    int y;
    while (1) {
        x = *a & 255;
        y = *b & 255;
        if (x != y) { return x - y; }
        if (x == 0) { return 0; }
        a = a + 1;
        b = b + 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    char *pool;
    int ppos;
    int *lines;
    int *aux;
    int nlines;
    int c;
    char *cur;
    int width;
    int lo;
    int mid;
    int hi;
    int i;
    int j;
    int k;
    char *lp;

    pool = malloc(1048576);
    lines = malloc(262144);
    aux = malloc(262144);
    ppos = 0;
    nlines = 0;

    c = rdc();
    while (c != -1) {
        cur = pool + ppos;
        while (c != -1 && c != 10) { pool[ppos] = c; ppos = ppos + 1; c = rdc(); }
        pool[ppos] = 0; ppos = ppos + 1;
        if (c == 10) { c = rdc(); }
        lines[nlines] = (int)cur;
        nlines = nlines + 1;
    }

    /* bottom-up stable mergesort on the line-pointer array -- O(n log n) */
    width = 1;
    while (width < nlines) {
        lo = 0;
        while (lo < nlines) {
            mid = lo + width;
            hi = lo + width + width;
            if (mid > nlines) { mid = nlines; }
            if (hi > nlines) { hi = nlines; }
            i = lo; j = mid; k = lo;
            while (i < mid && j < hi) {
                if (scmp((char *)lines[j], (char *)lines[i]) < 0) {
                    aux[k] = lines[j]; j = j + 1;
                } else {
                    aux[k] = lines[i]; i = i + 1;   /* ties: left first -> stable */
                }
                k = k + 1;
            }
            while (i < mid) { aux[k] = lines[i]; i = i + 1; k = k + 1; }
            while (j < hi)  { aux[k] = lines[j]; j = j + 1; k = k + 1; }
            lo = lo + width + width;
        }
        i = 0;
        while (i < nlines) { lines[i] = aux[i]; i = i + 1; }
        width = width + width;
    }

    i = 0;
    while (i < nlines) {
        lp = (char *)lines[i];
        while (*lp != 0) { wrc(*lp); lp = lp + 1; }
        wrc(10);
        i = i + 1;
    }
    return 0;
}
