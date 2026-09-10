/* exprlower.c -- the SMALLEST meaningful C->c4 lowering component: a genuine
 * expression -> c4-bytecode lowerer, WRITTEN IN the c4 subset so it compiles
 * with BOTH gcc -m32 -std=c90 -w AND src/compiler32.py, and RUNS byte-exact on
 * the min-flop transformer (the fp64-whole GPU-fused path, like the coreutils).
 *
 * This is the heart of a C->c4 compiler's code generator: the precedence-
 * climbing expr() from c4 (Bellard's four-function compiler), which parses an
 * integer arithmetic expression and emits the c4 stack-machine opcode listing
 * that evaluates it.  Grammar (c4-faithful precedence):
 *
 *     expr := term  ( ('+'|'-') term )*
 *     term := fact  ( ('*'|'/'|'%') fact )*
 *     fact := NUMBER | '(' expr ')' | '-' fact
 *
 * Codegen model (exactly c4's): the current subexpression's value lives in AX.
 * To combine two operands, the lowerer PSHes the left value, evaluates the
 * right into AX, then emits the binary op (which pops the left operand off the
 * stack and combines it with AX).  Emitted opcodes: IMM/PSH/ADD/SUB/MUL/DIV/MOD.
 *
 * I/O uses ONLY the syscalls the min-flop VM genuinely FETCHES + DECODES +
 * DISPATCHES: input via read(0,..) (READ, op 31), output via printf (PRTF, op
 * 33).  No char-level libc I/O (op 64/65) anywhere.  All locals at the top of
 * each function; no local arrays (scratch via malloc); int is one 32-bit word.
 *
 * The lowered listing is deterministic text: one "OP" or "OP imm" per line.
 * The Python reference (exprlower_ref.py) runs the IDENTICAL algorithm and must
 * produce byte-identical output for the byte-exact gate.
 */

char *malloc();

/* ---- globals: the shared parse cursor + input buffer (native c4 has no
 * static/global arrays, so the buffer is a malloc'd char* pointed to here). ---- */
char *SRC;      /* the input expression text (NUL-terminated) */
int   POS;      /* current parse cursor into SRC */
char *OUT;      /* the grow-on-append output listing buffer */
int   OLEN;     /* current output length */
int   OCAP;     /* current output capacity */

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

int slen(char *s)
{
    int n;
    n = 0;
    while (s[n]) { n = n + 1; }
    return n;
}

/* grow-on-append: append n bytes of src to the OUT buffer (char** reallocated). */
int out_append(char *src, int n)
{
    char *nb;
    int nc;
    int i;
    if (OLEN + n + 1 > OCAP) {
        nc = OCAP * 2;
        if (nc < OLEN + n + 1) { nc = OLEN + n + 16; }
        nb = malloc(nc);
        i = 0;
        while (i < OLEN) { nb[i] = OUT[i]; i = i + 1; }
        OUT = nb;
        OCAP = nc;
    }
    i = 0;
    while (i < n) { OUT[OLEN + i] = src[i]; i = i + 1; }
    OLEN = OLEN + n;
    OUT[OLEN] = 0;
    return OLEN;
}

int out_puts(char *s)
{
    return out_append(s, slen(s));
}

/* append the decimal text of a non-negative int to OUT. */
int out_int(int v)
{
    char *t;
    int i;
    int j;
    t = malloc(32);
    i = 0;
    if (v == 0) { t[0] = '0'; i = 1; }
    while (v > 0) { t[i] = '0' + (v % 10); v = v / 10; i = i + 1; }
    /* digits are reversed in t; append in correct order */
    j = i;
    while (j > 0) { j = j - 1; out_append(&t[j], 1); }
    return i;
}

/* emit one opcode with no operand, e.g. "PSH\n". */
int emit0(char *op)
{
    out_puts(op);
    out_puts("\n");
    return 0;
}

/* emit one opcode with an integer operand, e.g. "IMM 42\n". */
int emit1(char *op, int v)
{
    out_puts(op);
    out_puts(" ");
    out_int(v);
    out_puts("\n");
    return 0;
}

int is_space(int c)
{
    if (c == ' ') { return 1; }
    if (c == 9) { return 1; }
    if (c == 13) { return 1; }
    if (c == 10) { return 1; }
    return 0;
}

int is_digit(int c)
{
    if (c >= '0' && c <= '9') { return 1; }
    return 0;
}

/* skip whitespace at the cursor. */
int skip_ws()
{
    while (SRC[POS] && is_space(SRC[POS])) { POS = POS + 1; }
    return POS;
}

/* peek the current non-ws char (0 at end). */
int peek()
{
    skip_ws();
    return SRC[POS];
}

/* forward declarations are not allowed in the native c4 subset (callee must be
 * defined before caller), so the recursive grammar is hand-ordered: fact calls
 * expr, so expr must be reachable.  c4's own compiler resolves forward refs, so
 * we route the recursion through a single global function-pointer-free trick:
 * expr/term/fact are mutually recursive; we order them fact-last and let the
 * compiler32 (which DOES resolve forward references, like real c4) link them.
 * gcc also resolves them via the implicit-declaration C90 rule.  So we simply
 * declare expr() early with a prototype-free forward call inside fact(). */
int expr();

/* fact := NUMBER | '(' expr ')' | '-' fact ; emits code leaving value in AX. */
int fact()
{
    int c;
    int v;
    c = peek();
    if (c == '(') {
        POS = POS + 1;          /* consume '(' */
        expr();
        peek();                 /* skip ws before ')' */
        if (SRC[POS] == ')') { POS = POS + 1; }
        return 0;
    }
    if (c == '-') {
        POS = POS + 1;          /* unary minus: 0 - fact */
        emit1("IMM", 0);
        emit0("PSH");
        fact();
        emit0("SUB");
        return 0;
    }
    /* NUMBER */
    v = 0;
    while (is_digit(SRC[POS])) {
        v = v * 10 + (SRC[POS] - '0');
        POS = POS + 1;
    }
    emit1("IMM", v);
    return 0;
}

/* term := fact ( ('*'|'/'|'%') fact )* ; emits multiplicative chain. */
int term()
{
    int c;
    fact();
    c = peek();
    while (c == '*' || c == '/' || c == '%') {
        POS = POS + 1;
        emit0("PSH");           /* push the left operand (currently in AX) */
        fact();                 /* right operand into AX */
        if (c == '*') { emit0("MUL"); }
        if (c == '/') { emit0("DIV"); }
        if (c == '%') { emit0("MOD"); }
        c = peek();
    }
    return 0;
}

/* expr := term ( ('+'|'-') term )* ; emits additive chain. */
int expr()
{
    int c;
    term();
    c = peek();
    while (c == '+' || c == '-') {
        POS = POS + 1;
        emit0("PSH");
        term();
        if (c == '+') { emit0("ADD"); }
        if (c == '-') { emit0("SUB"); }
        c = peek();
    }
    return 0;
}

int main()
{
    int c;
    int i;

    /* slurp stdin into SRC (the expression text) */
    SRC = malloc(65536);
    i = 0;
    c = rdc();
    while (c != -1) {
        SRC[i] = c;
        i = i + 1;
        c = rdc();
    }
    SRC[i] = 0;

    POS = 0;
    OUT = malloc(64);
    OUT[0] = 0;
    OLEN = 0;
    OCAP = 64;

    /* lower the expression to a c4 opcode listing */
    if (peek()) {
        expr();
    }

    /* the c4 stack machine would EXIT after evaluating main's expression */
    emit0("EXIT");

    /* flush the listing to stdout, one byte at a time (PRTF %c) */
    i = 0;
    while (i < OLEN) {
        wrc(OUT[i]);
        i = i + 1;
    }
    return 0;
}
