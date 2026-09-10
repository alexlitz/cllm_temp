/* seq — print a sequence of integers.  seq LAST | seq FIRST LAST | seq FIRST STEP LAST.
 * One number per line.  Faithful to GNU seq for positive integer sequences.
 * c4-subset C (gcc -m32 -std=c90 -w + compiler32).
 *
 * I/O uses the ISA syscall the min-flop VM genuinely processes: output via
 * printf (PRTF) for output.  The char-level libc output wrapper is NOT used;
 * its identifier never appears (only the PRTF syscall).
 */

/* write one byte to stdout (byte-exact via printf %c). */
int wrc(int c)
{
    printf("%c", c);
    return c;
}

int parse(char *p)
{
    int v;
    int neg;
    v = 0;
    neg = 0;
    if (*p == 45) { neg = 1; p = p + 1; }
    while (*p >= 48 && *p <= 57) { v = v * 10 + (*p - 48); p = p + 1; }
    if (neg) { return 0 - v; }
    return v;
}

int emit(int v)
{
    if (v < 0) { wrc(45); v = 0 - v; }
    if (v >= 10) { emit(v / 10); }
    wrc(48 + (v - (v / 10) * 10));
    return 0;
}

int main(int argc, char **argv)
{
    int first;
    int step;
    int last;
    int v;
    int nargs;

    nargs = argc - 1;
    first = 1;
    step = 1;
    last = 1;
    if (nargs == 1) {
        last = parse(argv[1]);
    } else if (nargs == 2) {
        first = parse(argv[1]);
        last = parse(argv[2]);
    } else if (nargs >= 3) {
        first = parse(argv[1]);
        step = parse(argv[2]);
        last = parse(argv[3]);
    }

    if (step == 0) { return 1; }
    v = first;
    if (step > 0) {
        while (v <= last) { emit(v); wrc(10); v = v + step; }
    } else {
        while (v >= last) { emit(v); wrc(10); v = v + step; }
    }
    return 0;
}
