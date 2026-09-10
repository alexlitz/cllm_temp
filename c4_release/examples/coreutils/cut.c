/* cut — select fields from each line.  cut -f N -d DELIM   (1-based single field).
 * Default delimiter is TAB.  Faithful to GNU cut -f for a single field: a line
 * with no delimiter is passed through unchanged (GNU default).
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

int main(int argc, char **argv)
{
    int field;
    int delim;
    int c;
    int i;
    char *p;
    char *line;
    int n;
    int cur;        /* current field number (1-based) */
    int j;
    int has_delim;

    field = 1;
    delim = 9;      /* TAB */
    i = 1;
    while (i < argc) {
        p = argv[i];
        if (p[0] == 45 && p[1] == 102) {     /* -f */
            i = i + 1;
            if (i < argc) { p = argv[i]; field = 0;
                while (*p >= 48 && *p <= 57) { field = field * 10 + (*p - 48); p = p + 1; } }
        } else if (p[0] == 45 && p[1] == 100) {   /* -d */
            i = i + 1;
            if (i < argc) { delim = argv[i][0]; }
        }
        i = i + 1;
    }

    line = malloc(65536);
    n = 0;
    c = rdc();
    while (c != -1) {
        if (c == 10) {
            /* process the buffered line */
            has_delim = 0;
            j = 0;
            while (j < n) { if (line[j] == delim) { has_delim = 1; } j = j + 1; }
            if (has_delim == 0) {
                j = 0; while (j < n) { wrc(line[j]); j = j + 1; }
            } else {
                cur = 1;
                j = 0;
                while (j < n) {
                    if (line[j] == delim) { cur = cur + 1; }
                    else { if (cur == field) { wrc(line[j]); } }
                    j = j + 1;
                }
            }
            wrc(10);
            n = 0;
        } else {
            line[n] = c; n = n + 1;
        }
        c = rdc();
    }
    return 0;
}
