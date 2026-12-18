/* system_prompt.c -- the c4 compiler that the min-flop machine runs as its
 * system prompt.  Identical to examples/transpiler_m5/selfhost.c except that
 * the output also carries the data segment.
 *
 * selfhost.c -- MILESTONE 5: a COMPLETE C->c4 bytecode compiler for the c4
 * SELF-HOST subset, WRITTEN IN that subset so it compiles with BOTH
 * gcc -m32 -std=gnu89 -w AND src/compiler32.py, RUNS byte-exact on the
 * min-flop transformer (the fp64-whole GPU-fused path, like the coreutils and
 * the M1 expr-lowerer), and -- the M5 capstone -- can compile ITS OWN SOURCE.
 *
 * M4 was the complete statement/declaration/function code generator for the
 * INT-subset (int-only types).  M5 extends that emit core with exactly the C
 * features selfhost.c's own source uses, so it is now self-hosting:
 *   - TYPES: char / int base type + pointer stars (char*, int*, int**), tracked
 *     per symbol (SYMTYPE) and per expression (EXPR_TYPE); LI for int/ptr, LC
 *     for a char rvalue;
 *   - GLOBALS: `int X;` / `char *X;` / `int *X;` reserve a WORD-sized DATA slot
 *     (class Glo, typed); a global reference emits IMM addr; LI/LC;
 *   - FUNCTION PROTOTYPES: `int f();` / `char *malloc();` (empty-param decl
 *     closed by `;`) register a Fun symbol with no body;
 *   - ARRAY INDEXING p[k]: PSH base; eval index; scale by sizeof(*p) (1 for
 *     char*, WORD otherwise); ADD; LI/LC.  Assignment to p[k] rewrites the
 *     trailing LI/LC to PSH and emits SI/SC;
 *   - POINTER ARITHMETIC p+i / p-i: the int operand is scaled by sizeof(*p);
 *   - CASTS (char*)e / (int)e: parse the type, set EXPR_TYPE (no code);
 *   - STRING PRE-PASS: all string-literal bytes are collected into DATA up front
 *     (matching compiler32's lex-everything-first data layout), so globals get
 *     addresses AFTER the full string region -- byte-identical to compiler32.
 *
 * Codegen model = EXACTLY compiler32 (which is c4.c at WORD=4).  The emitter
 * WRITES the packed c4 instruction words (op | (imm<<8), 24-bit signed imm
 * field, 32-bit word) as one UNSIGNED decimal integer per line; the driver
 * parses them back to isa.Instr (24-bit sign extend) and runs them on the
 * transformer.  See selfhost_ref.py for the byte-exact Python oracle.
 *
 * I/O uses ONLY read(0,..) (op 31) for input and printf (op 33) for output --
 * NO char-level libc I/O (op 64/65).  All locals at the top of each function; the
 * grow-on-append buffers live in malloc'd pointers (native c4 has no global
 * arrays).  int is one 32-bit word.
 */

char *malloc();

/* c4 opcodes (mirror compiler32.Op / c4_min.isa) */
int LEA; int IMM; int JMP; int JSR; int BZ; int BNZ; int ENT; int ADJ;
int LEV; int LI; int LC; int SI; int SC; int PSH;
int OR; int XOR; int AND; int EQ; int NE; int LT; int GT; int LE; int GE;
int SHL; int SHR; int ADD; int SUB; int MUL; int DIV; int MOD;
int OPEN; int READ; int CLOS; int PRTF; int EXIT; int NOP;

int WORD;        /* machine word = 4 */
int FRAME_BASE;  /* 2*WORD = 8 */
int DATA_BASE;   /* 0x10000 */
int IMM24;       /* 0xFFFFFF */

/* c4 type codes (mirror compiler32 CHAR/INT/PTR): a pointer adds PTR per star */
int TCHAR;       /* 0 */
int TINT;        /* 1 */
int TPTR;        /* 2 */
int EXPR_TYPE;   /* type of the value most recently emitted (in AX) */

/* ---- lexer state ---- */
char *SRC; int SN; int SP; /* source text, length, cursor */
int TK;    /* token kind: 0 eof, 1 num, 2 id, 3 str, 4 punct */
int TVAL;  /* numeric value (num), str offset (str), or punct code (punct) */
char *TID; /* identifier text (interned into a fresh buffer) */
int TIDLEN;

/* ---- code + data output ---- */
int *CODE; int NCODE; int CCAP;   /* emitted packed words */
char *DATA; int NDATA; int DCAP;  /* string-literal bytes THEN global slots */

/* ---- string pre-pass replay (M5): start offset per string, in source order */
int *STRSTART; int NSTR; int STRIDX; int STRCAP;

/* ---- symbol table: parallel arrays ---- */
char *SYMNAME; int *SYMNAMEOFF; int *SYMNAMELEN; /* names packed in a byte pool */
int  SYMNAMEPOOL;                                 /* current pool length */
int *SYMCLASS; /* 0 Fun, 1 Loc, 2 Glo, 3 Sys */
int *SYMTYPE;  /* c4 type code per symbol (CHAR/INT/PTR-scaled) */
int *SYMVAL;
int  NSYM; int SYMCAP;

/* ---- call patches (idx, symbol-index) ---- */
int *CPIDX; int *CPSYM; int NCP; int CPCAP;

int CURFN_IS_MAIN;   /* 1 if compiling main (return -> EXIT), else 0 */
int NDEFINED;        /* number of functions defined so far */
int MAIN_IS_ONLY;    /* tracks defined==[main] for leaf strip */
int MAIN_ADDR;
int MAIN_PARAMS;
int MAIN_LOCALS;

/* forward prototypes (compiler32 resolves fwd refs; gcc needs these) */
int e_assign();
int e_lor();
int e_land();
int e_or();
int e_xor();
int e_and();
int e_eq();
int e_rel();
int e_shift();
int e_add();
int e_mul();
int e_unary();
int e_primary();
int postfix_index();
int stmt();

/* ================= helpers ================= */
int slen(char *s) { int n; n = 0; while (s[n]) { n = n + 1; } return n; }

int streq_n(char *a, int alen, char *b, int blen) {
    int i;
    if (alen != blen) { return 0; }
    i = 0;
    while (i < alen) { if (a[i] != b[i]) { return 0; } i = i + 1; }
    return 1;
}

int is_space(int c) {
    if (c == 32) { return 1; }
    if (c == 9)  { return 1; }
    if (c == 13) { return 1; }
    if (c == 10) { return 1; }
    return 0;
}
int is_digit(int c) { if (c >= '0' && c <= '9') { return 1; } return 0; }
int is_alpha(int c) {
    if (c == '_') { return 1; }
    if (c >= 'a' && c <= 'z') { return 1; }
    if (c >= 'A' && c <= 'Z') { return 1; }
    return 0;
}
int is_alnum(int c) { if (is_alpha(c)) { return 1; } return is_digit(c); }

/* ================= code/data emit ================= */
int grow_code() {
    int *nb; int nc; int i;
    nc = CCAP * 2;
    nb = malloc(nc * 4);
    i = 0; while (i < NCODE) { nb[i] = CODE[i]; i = i + 1; }
    CODE = nb; CCAP = nc;
    return 0;
}

/* word = op | ((imm & 0xFFFFFF) << 8), truncated to 32 bits */
int emit(int op, int imm) {
    int w;
    if (NCODE + 1 > CCAP) { grow_code(); }
    w = op | ((imm & IMM24) * 256);
    CODE[NCODE] = w;
    NCODE = NCODE + 1;
    return 0;
}

int cur_addr() { return NCODE; }

int patch(int addr, int target) {
    int op;
    op = CODE[addr] & 255;
    CODE[addr] = op | ((target & IMM24) * 256);
    return 0;
}

int last_op() {
    if (NCODE == 0) { return 0 - 1; }
    return CODE[NCODE - 1] & 255;
}

int data_push(int b) {
    char *nb; int nc; int i;
    if (NDATA + 1 > DCAP) {
        nc = DCAP * 2;
        nb = malloc(nc);
        i = 0; while (i < NDATA) { nb[i] = DATA[i]; i = i + 1; }
        DATA = nb; DCAP = nc;
    }
    DATA[NDATA] = b;
    NDATA = NDATA + 1;
    return 0;
}

/* ================= symbol table ================= */
int sym_name_push(char *s, int n) {
    /* append name bytes to the SYMNAME pool, return the start offset */
    int start; int i;
    /* the pool is generously pre-allocated; assume capacity */
    start = SYMNAMEPOOL;
    i = 0; while (i < n) { SYMNAME[SYMNAMEPOOL] = s[i]; SYMNAMEPOOL = SYMNAMEPOOL + 1; i = i + 1; }
    return start;
}

int sym_find(char *name, int nlen) {
    /* scan from the MOST-RECENTLY-added entry backward so a re-declared name
     * (a later function's local/param) shadows an earlier one -- matching
     * compiler32's dict-overwrite ("most recent binding wins").  selfhost's
     * globals/funcs are all uppercase and locals/params lowercase, so this only
     * ever matters for local names reused across functions. */
    int i;
    i = NSYM - 1;
    while (i >= 0) {
        if (streq_n(SYMNAME + SYMNAMEOFF[i], SYMNAMELEN[i], name, nlen)) { return i; }
        i = i - 1;
    }
    return 0 - 1;
}

int sym_add(char *name, int nlen, int sclass, int stype, int val) {
    int off;
    off = sym_name_push(name, nlen);
    SYMNAMEOFF[NSYM] = off;
    SYMNAMELEN[NSYM] = nlen;
    SYMCLASS[NSYM] = sclass;
    SYMTYPE[NSYM] = stype;
    SYMVAL[NSYM] = val;
    NSYM = NSYM + 1;
    return NSYM - 1;
}

/* ================= lexer ================= */
int esc_val(int e) {
    if (e == 'n')  { return 10; }
    if (e == 't')  { return 9; }
    if (e == 'r')  { return 13; }
    if (e == '0')  { return 0; }
    if (e == 92)   { return 92; }   /* backslash */
    if (e == '"')  { return 34; }
    if (e == 39)   { return 39; }   /* single quote */
    return e;
}

/* M5 STRING PRE-PASS: scan SRC once, appending EVERY string-literal's decoded
 * bytes (NUL-terminated, WORD-padded) to DATA and recording its start offset in
 * source order.  This reproduces compiler32's lex-the-whole-source-first data
 * layout (string region occupies the low offsets, globals reserve slots after
 * it), so the emitted global/string addresses are byte-identical.  Comments,
 * '#' lines and char literals are skipped so a '"' inside them is not mistaken
 * for a string. */
int prescan_strings() {
    int p; int e; int done;
    p = 0;
    while (p < SN) {
        done = 0;
        /* // line comment */
        if (done == 0 && p + 1 < SN && SRC[p] == '/' && SRC[p + 1] == '/') {
            while (p < SN && SRC[p] != 10) { p = p + 1; }
            done = 1;
        }
        /* block comment */
        if (done == 0 && p + 1 < SN && SRC[p] == '/' && SRC[p + 1] == '*') {
            p = p + 2;
            while (p + 1 < SN && !(SRC[p] == '*' && SRC[p + 1] == '/')) { p = p + 1; }
            p = p + 2;
            done = 1;
        }
        /* # line */
        if (done == 0 && SRC[p] == '#') {
            while (p < SN && SRC[p] != 10) { p = p + 1; }
            done = 1;
        }
        /* char literal (skip whole; may hold an escaped quote) */
        if (done == 0 && SRC[p] == 39) {
            p = p + 1;
            if (p < SN && SRC[p] == 92) { p = p + 2; } else { p = p + 1; }
            if (p < SN && SRC[p] == 39) { p = p + 1; }
            done = 1;
        }
        /* string literal: decode bytes into DATA, record the start offset */
        if (done == 0 && SRC[p] == '"') {
            STRSTART[NSTR] = NDATA; NSTR = NSTR + 1;
            p = p + 1;
            while (p < SN && SRC[p] != '"') {
                if (SRC[p] == 92) {
                    p = p + 1; e = SRC[p]; p = p + 1;
                    data_push(esc_val(e) & 255);
                } else {
                    data_push(SRC[p] & 255); p = p + 1;
                }
            }
            p = p + 1;               /* closing quote */
            data_push(0);
            while ((NDATA % WORD) != 0) { data_push(0); }
            done = 1;
        }
        if (done == 0) { p = p + 1; }
    }
    return 0;
}

int next_tok() {
    int c; int j; int v; int e; int start; int prog; int hd;
    /* skip whitespace + //, block comments, and # lines (loop until nothing
     * more can be skipped; no 'break' -- compiler32 has no break keyword). */
    prog = 1;
    while (prog) {
        prog = 0;
        while (SP < SN && is_space(SRC[SP])) { SP = SP + 1; prog = 1; }
        if (SP + 1 < SN && SRC[SP] == '/' && SRC[SP + 1] == '/') {
            while (SP < SN && SRC[SP] != 10) { SP = SP + 1; }
            prog = 1;
        }
        if (SP + 1 < SN && SRC[SP] == '/' && SRC[SP + 1] == '*') {
            SP = SP + 2;
            while (SP + 1 < SN && !(SRC[SP] == '*' && SRC[SP + 1] == '/')) { SP = SP + 1; }
            SP = SP + 2;
            prog = 1;
        }
        if (SP < SN && SRC[SP] == '#') {
            while (SP < SN && SRC[SP] != 10) { SP = SP + 1; }
            prog = 1;
        }
    }
    if (SP >= SN) { TK = 0; return 0; }
    c = SRC[SP];
    if (is_digit(c)) {
        v = 0;
        if (c == '0' && SP + 1 < SN && (SRC[SP + 1] == 'x' || SRC[SP + 1] == 'X')) {
            SP = SP + 2;
            hd = 1;
            while (SP < SN && hd) {
                c = SRC[SP];
                if (c >= '0' && c <= '9') { v = v * 16 + (c - '0'); SP = SP + 1; }
                else { if (c >= 'a' && c <= 'f') { v = v * 16 + (c - 'a' + 10); SP = SP + 1; }
                       else { if (c >= 'A' && c <= 'F') { v = v * 16 + (c - 'A' + 10); SP = SP + 1; }
                              else { hd = 0; } } }
            }
        } else {
            while (SP < SN && is_digit(SRC[SP])) { v = v * 10 + (SRC[SP] - '0'); SP = SP + 1; }
        }
        TK = 1; TVAL = v; return 0;
    }
    if (is_alpha(c)) {
        j = SP;
        while (SP < SN && is_alnum(SRC[SP])) { SP = SP + 1; }
        TK = 2; TID = SRC + j; TIDLEN = SP - j; return 0;
    }
    if (c == '"') {
        /* M5: replay the pre-scanned start offset (bytes already in DATA from
         * prescan_strings); skip the source without re-appending. */
        start = STRSTART[STRIDX];
        STRIDX = STRIDX + 1;
        SP = SP + 1;
        while (SP < SN && SRC[SP] != '"') {
            if (SRC[SP] == 92) { SP = SP + 2; } else { SP = SP + 1; }
        }
        SP = SP + 1;         /* closing quote */
        TK = 3; TVAL = start; return 0;
    }
    if (c == 39) {           /* char literal */
        SP = SP + 1;
        if (SRC[SP] == 92) { SP = SP + 1; e = SRC[SP]; SP = SP + 1; v = esc_val(e); }
        else { v = SRC[SP]; SP = SP + 1; }
        SP = SP + 1;         /* closing ' */
        TK = 1; TVAL = v & 255; return 0;
    }
    /* punctuation: 2-char then 1-char.  Encode punct as its own scheme:
     * single char -> the char code; two-char ops -> a distinct code >= 256. */
    if (SP + 1 < SN) {
        e = SRC[SP]; v = SRC[SP + 1];
        if (e == '=' && v == '=') { SP = SP + 2; TK = 4; TVAL = 256; return 0; } /* == */
        if (e == '!' && v == '=') { SP = SP + 2; TK = 4; TVAL = 257; return 0; } /* != */
        if (e == '<' && v == '=') { SP = SP + 2; TK = 4; TVAL = 258; return 0; } /* <= */
        if (e == '>' && v == '=') { SP = SP + 2; TK = 4; TVAL = 259; return 0; } /* >= */
        if (e == '&' && v == '&') { SP = SP + 2; TK = 4; TVAL = 260; return 0; } /* && */
        if (e == '|' && v == '|') { SP = SP + 2; TK = 4; TVAL = 261; return 0; } /* || */
        if (e == '<' && v == '<') { SP = SP + 2; TK = 4; TVAL = 262; return 0; } /* << */
        if (e == '>' && v == '>') { SP = SP + 2; TK = 4; TVAL = 263; return 0; } /* >> */
    }
    SP = SP + 1;
    TK = 4; TVAL = c; return 0;
}

int is_kw(char *kw) {
    if (TK != 2) { return 0; }
    return streq_n(TID, TIDLEN, kw, slen(kw));
}
int is_punct(int code) { if (TK == 4 && TVAL == code) { return 1; } return 0; }
int expect_punct(int code) {
    /* if (!is_punct(code)) { it's a bug in the input program } */
    next_tok();
    return 0;
}

/* ================= expression ladder ================= */
/* Each level SETS EXPR_TYPE (the type of the value now in AX), exactly as
 * compiler32.parse_expression does, so pointer +/-, [] indexing and assignment
 * scale / pick SI-vs-SC correctly (M5 type tracking). */
int e_assign() {
    int lo; int saved_type;
    e_lor();
    if (is_punct('=')) {
        saved_type = EXPR_TYPE;
        next_tok();
        lo = last_op();
        if (lo == LI || lo == LC) { CODE[NCODE - 1] = PSH; }
        else { if (lo == LEA) { emit(PSH, 0); } }
        e_assign();
        if (saved_type == TCHAR) { emit(SC, 0); } else { emit(SI, 0); }
        EXPR_TYPE = saved_type;
    }
    return 0;
}

int e_lor() {
    int a;
    e_land();
    while (is_punct(261)) {
        next_tok();
        a = cur_addr(); emit(BNZ, 0);
        e_land();
        patch(a, cur_addr());
        EXPR_TYPE = TINT;
    }
    return 0;
}

int e_land() {
    int a;
    e_or();
    while (is_punct(260)) {
        next_tok();
        a = cur_addr(); emit(BZ, 0);
        e_or();
        patch(a, cur_addr());
        EXPR_TYPE = TINT;
    }
    return 0;
}

int e_or() {
    e_xor();
    while (is_punct('|')) { next_tok(); emit(PSH, 0); e_xor(); emit(OR, 0); EXPR_TYPE = TINT; }
    return 0;
}
int e_xor() {
    e_and();
    while (is_punct('^')) { next_tok(); emit(PSH, 0); e_and(); emit(XOR, 0); EXPR_TYPE = TINT; }
    return 0;
}
int e_and() {
    e_eq();
    while (is_punct('&')) { next_tok(); emit(PSH, 0); e_eq(); emit(AND, 0); EXPR_TYPE = TINT; }
    return 0;
}
int e_eq() {
    int o;
    e_rel();
    while (is_punct(256) || is_punct(257)) {
        o = TVAL; next_tok(); emit(PSH, 0); e_rel();
        if (o == 256) { emit(EQ, 0); } else { emit(NE, 0); }
        EXPR_TYPE = TINT;
    }
    return 0;
}
int e_rel() {
    int o;
    e_shift();
    while (is_punct('<') || is_punct('>') || is_punct(258) || is_punct(259)) {
        o = TVAL; next_tok(); emit(PSH, 0); e_shift();
        if (o == '<') { emit(LT, 0); }
        if (o == '>') { emit(GT, 0); }
        if (o == 258) { emit(LE, 0); }
        if (o == 259) { emit(GE, 0); }
        EXPR_TYPE = TINT;
    }
    return 0;
}
int e_shift() {
    int o;
    e_add();
    while (is_punct(262) || is_punct(263)) {
        o = TVAL; next_tok(); emit(PSH, 0); e_add();
        if (o == 262) { emit(SHL, 0); } else { emit(SHR, 0); }
        EXPR_TYPE = TINT;
    }
    return 0;
}
int e_add() {
    int o; int saved_type; int base_type; int elem_size;
    e_mul();
    while (is_punct('+') || is_punct('-')) {
        o = TVAL; saved_type = EXPR_TYPE; next_tok(); emit(PSH, 0); e_mul();
        if (o == '+') {
            /* pointer + int: scale the int by sizeof(*p) */
            if (saved_type >= TPTR) {
                base_type = saved_type - TPTR;
                if (base_type == TCHAR) { elem_size = 1; } else { elem_size = WORD; }
                if (elem_size > 1) { emit(PSH, 0); emit(IMM, elem_size); emit(MUL, 0); }
            }
            emit(ADD, 0);
            EXPR_TYPE = saved_type;
        } else {
            if (saved_type >= TPTR && EXPR_TYPE >= TPTR) {
                base_type = saved_type - TPTR;
                if (base_type == TCHAR) { elem_size = 1; } else { elem_size = WORD; }
                emit(SUB, 0);
                if (elem_size > 1) { emit(PSH, 0); emit(IMM, elem_size); emit(DIV, 0); }
                EXPR_TYPE = TINT;
            } else { if (saved_type >= TPTR) {
                base_type = saved_type - TPTR;
                if (base_type == TCHAR) { elem_size = 1; } else { elem_size = WORD; }
                if (elem_size > 1) { emit(PSH, 0); emit(IMM, elem_size); emit(MUL, 0); }
                emit(SUB, 0);
                EXPR_TYPE = saved_type;
            } else {
                emit(SUB, 0);
                EXPR_TYPE = TINT;
            } }
        }
    }
    return 0;
}
int e_mul() {
    int o;
    e_unary();
    while (is_punct('*') || is_punct('/') || is_punct('%')) {
        o = TVAL; next_tok(); emit(PSH, 0); e_unary();
        if (o == '*') { emit(MUL, 0); }
        if (o == '/') { emit(DIV, 0); }
        if (o == '%') { emit(MOD, 0); }
        EXPR_TYPE = TINT;
    }
    return 0;
}
int e_unary() {
    if (is_punct('-')) {
        next_tok();
        emit(IMM, 0 - 1);
        emit(PSH, 0);
        e_unary();
        emit(MUL, 0);
        EXPR_TYPE = TINT;
        return 0;
    }
    if (is_punct('!')) {
        next_tok();
        e_unary();
        emit(PSH, 0);
        emit(IMM, 0);
        emit(EQ, 0);
        EXPR_TYPE = TINT;
        return 0;
    }
    /* the unary operators below are the system-prompt additions, lowered exactly
     * as compiler32 (== c4.c) does */
    if (is_punct('*')) {                      /* dereference */
        next_tok();
        e_unary();
        if (EXPR_TYPE >= TPTR) { EXPR_TYPE = EXPR_TYPE - TPTR; }
        if (EXPR_TYPE == TCHAR) { emit(LC, 0); } else { emit(LI, 0); }
        return 0;
    }
    if (is_punct('&')) {                      /* address-of: drop the trailing load */
        next_tok();
        e_unary();
        if (last_op() == LI || last_op() == LC) { NCODE = NCODE - 1; }
        EXPR_TYPE = EXPR_TYPE + TPTR;
        return 0;
    }
    if (is_punct('~')) {                      /* bitwise not: x ^ -1 */
        next_tok();
        e_unary();
        emit(PSH, 0);
        emit(IMM, 0 - 1);
        emit(XOR, 0);
        EXPR_TYPE = TINT;
        return 0;
    }
    if (is_punct('+')) {                      /* unary plus */
        next_tok();
        e_unary();
        EXPR_TYPE = TINT;
        return 0;
    }
    e_primary();
    return 0;
}

/* the [k] postfix (compiler32 Brak): PSH base; eval index; scale by sizeof(*p);
 * ADD; LI/LC.  Binds tighter than every binary op (selfhost only indexes a
 * resolved primary). */
int postfix_index() {
    int saved_type; int base_type; int elem_size;
    while (is_punct('[')) {
        saved_type = EXPR_TYPE;
        next_tok();
        emit(PSH, 0);
        e_assign();
        expect_punct(']');
        if (saved_type >= TPTR) {
            base_type = saved_type - TPTR;
            if (base_type == TCHAR) { elem_size = 1; } else { elem_size = WORD; }
            if (elem_size > 1) { emit(PSH, 0); emit(IMM, elem_size); emit(MUL, 0); }
            emit(ADD, 0);
            EXPR_TYPE = saved_type - TPTR;
            if (EXPR_TYPE == TCHAR) { emit(LC, 0); } else { emit(LI, 0); }
        } else {
            emit(ADD, 0);
            EXPR_TYPE = TINT;
            emit(LI, 0);
        }
    }
    return 0;
}

int e_primary() {
    int v; int argc; int si; int cls; int t;
    char *nm; int nlen;
    if (TK == 1) { v = TVAL; next_tok(); emit(IMM, v); EXPR_TYPE = TINT; postfix_index(); return 0; }
    if (TK == 3) { v = DATA_BASE + TVAL; next_tok(); emit(IMM, v); EXPR_TYPE = TPTR + TCHAR; postfix_index(); return 0; }
    if (is_punct('(')) {
        next_tok();
        /* cast: '(' ('int'|'char') '*'* ')' unary */
        if (is_kw("int") || is_kw("char")) {
            if (is_kw("int")) { t = TINT; } else { t = TCHAR; }
            next_tok();
            while (is_punct('*')) { next_tok(); t = t + TPTR; }
            expect_punct(')');
            e_unary();
            EXPR_TYPE = t;
            return 0;
        }
        e_assign();
        expect_punct(')');
        postfix_index();
        return 0;
    }
    if (TK == 2) {
        nm = TID; nlen = TIDLEN;
        next_tok();
        if (is_punct('(')) {
            /* function call */
            next_tok();
            argc = 0;
            while (!is_punct(')')) {
                e_assign();
                emit(PSH, 0);
                argc = argc + 1;
                if (is_punct(',')) { next_tok(); }
            }
            expect_punct(')');
            si = sym_find(nm, nlen);
            if (si < 0) { si = sym_add(nm, nlen, 0, TINT, 0); }   /* Fun, addr 0 */
            cls = SYMCLASS[si];
            if (cls == 3) { emit(SYMVAL[si], 0); }          /* Sys: emit opcode */
            else {
                /* Fun: record a call-patch, emit JSR placeholder */
                CPIDX[NCP] = NCODE; CPSYM[NCP] = si; NCP = NCP + 1;
                emit(JSR, SYMVAL[si]);
            }
            if (argc) { emit(ADJ, argc * WORD); }
            EXPR_TYPE = SYMTYPE[si];
            postfix_index();
            return 0;
        }
        /* variable reference */
        si = sym_find(nm, nlen);
        cls = SYMCLASS[si];
        if (cls == 1) {                                /* Loc */
            emit(LEA, SYMVAL[si]);
            EXPR_TYPE = SYMTYPE[si];
            if (EXPR_TYPE == TCHAR) { emit(LC, 0); } else { emit(LI, 0); }
        } else { if (cls == 2) {                       /* Glo */
            emit(IMM, SYMVAL[si]);
            EXPR_TYPE = SYMTYPE[si];
            if (EXPR_TYPE == TCHAR) { emit(LC, 0); } else { emit(LI, 0); }
        } }
        postfix_index();
        return 0;
    }
    return 0;
}

int expr() { e_assign(); return 0; }

/* ================= statements ================= */
int stmt() {
    int bz; int jmp; int loop; int then_ret; int else_ret; int r;
    if (is_kw("if")) {
        next_tok();
        expect_punct('(');
        expr();
        expect_punct(')');
        bz = cur_addr(); emit(BZ, 0);
        then_ret = stmt();
        if (is_kw("else")) {
            next_tok();
            jmp = cur_addr(); emit(JMP, 0);
            patch(bz, cur_addr());
            else_ret = stmt();
            patch(jmp, cur_addr());
            if (then_ret && else_ret) { return 1; }
            return 0;
        }
        patch(bz, cur_addr());
        return 0;
    }
    if (is_kw("while")) {
        next_tok();
        loop = cur_addr();
        expect_punct('(');
        expr();
        expect_punct(')');
        bz = cur_addr(); emit(BZ, 0);
        stmt();
        emit(JMP, loop);
        patch(bz, cur_addr());
        return 0;
    }
    if (is_kw("return")) {
        next_tok();
        if (!is_punct(';')) { expr(); }
        expect_punct(';');
        if (CURFN_IS_MAIN) { emit(EXIT, 0); } else { emit(LEV, 0); }
        return 1;
    }
    if (is_punct('{')) {
        next_tok();
        r = 0;
        while (!is_punct('}')) { if (stmt()) { r = 1; } }
        expect_punct('}');
        return r;
    }
    if (is_punct(';')) { next_tok(); return 0; }
    /* expression statement */
    expr();
    expect_punct(';');
    return 0;
}

/* ================= functions ================= */
/* parse a param list ')' terminated; store name-ptr/len/type into parallel
 * arrays, return the count.  Each param = (int|char) '*'* NAME . */
int parse_params(int *pname_off, int *pname_len, int *pname_type) {
    int pcount; int ptype;
    pcount = 0;
    while (!is_punct(')')) {
        if (is_kw("int")) { ptype = TINT; } else { ptype = TCHAR; }
        next_tok();               /* consume 'int'/'char' */
        while (is_punct('*')) { next_tok(); ptype = ptype + TPTR; }
        pname_off[pcount] = (int)(TID);   /* stash pointer as int (WORD) */
        pname_len[pcount] = TIDLEN;
        pname_type[pcount] = ptype;
        next_tok();               /* consume id */
        pcount = pcount + 1;
        if (is_punct(',')) { next_tok(); }
    }
    expect_punct(')');
    return pcount;
}

int parse_function(char *name, int nlen, int ret_type) {
    /* '(' already consumed by caller.  parse params, ENT, locals, body. */
    int pcount; int i; int fnaddr; int fnsym;
    int ent_addr; int local_off; int body_ret;
    int is_main; int more; int ltype_base; int ltype;
    char *pnames_ptr; int *pname_off; int *pname_len; int *pname_type;
    /* collect param names first (need count for offset math) */
    pname_off = malloc(64 * 4);
    pname_len = malloc(64 * 4);
    pname_type = malloc(64 * 4);
    pcount = parse_params(pname_off, pname_len, pname_type);

    /* prototype: 'int f();' -- register a Fun symbol, no body, no code */
    if (is_punct(';')) {
        next_tok();
        fnsym = sym_find(name, nlen);
        if (fnsym < 0) { sym_add(name, nlen, 0, ret_type, 0); }
        return 0;
    }

    /* body must open with '{' */
    next_tok();                   /* consume '{' */

    fnaddr = cur_addr();
    /* register the function symbol (Fun, addr) BEFORE the body so recursion
     * resolves; if a forward-call/prototype created a placeholder Fun sym,
     * UPDATE it in place so the ONE symbol per function name carries the real
     * address (call-patches captured its index and read SYMVAL at the end). */
    fnsym = sym_find(name, nlen);
    if (fnsym < 0) { sym_add(name, nlen, 0, ret_type, fnaddr); }
    else { SYMCLASS[fnsym] = 0; SYMTYPE[fnsym] = ret_type; SYMVAL[fnsym] = fnaddr; }
    is_main = streq_n(name, nlen, "main", 4);
    CURFN_IS_MAIN = is_main;
    NDEFINED = NDEFINED + 1;
    if (is_main) { MAIN_ADDR = fnaddr; }

    /* bind params: value = FRAME_BASE + (pcount-1-i)*WORD, typed */
    i = 0;
    while (i < pcount) {
        pnames_ptr = (char*)(pname_off[i]);
        sym_add(pnames_ptr, pname_len[i], 1, pname_type[i],
                FRAME_BASE + (pcount - 1 - i) * WORD);
        i = i + 1;
    }
    ent_addr = cur_addr();
    emit(ENT, 0);
    /* local declarations: (int|char) *? a, *? b, ... ; ... */
    local_off = 0;
    while (is_kw("int") || is_kw("char")) {
        if (is_kw("int")) { ltype_base = TINT; } else { ltype_base = TCHAR; }
        next_tok();               /* consume 'int'/'char' */
        while (is_punct('*')) { next_tok(); ltype_base = ltype_base + TPTR; }
        more = 1;
        while (more) {
            ltype = ltype_base;
            while (is_punct('*')) { next_tok(); ltype = ltype + TPTR; }
            /* TID is the local name */
            local_off = local_off + WORD;
            sym_add(TID, TIDLEN, 1, ltype, 0 - local_off);
            next_tok();           /* consume id */
            if (is_punct(',')) { next_tok(); } else { more = 0; }
        }
        expect_punct(';');
    }
    patch(ent_addr, local_off);
    if (is_main) { MAIN_PARAMS = pcount; MAIN_LOCALS = local_off; }

    body_ret = 0;
    while (!is_punct('}')) { if (stmt()) { body_ret = 1; } }
    expect_punct('}');
    if (!body_ret) {
        if (is_main) { emit(EXIT, 0); } else { emit(LEV, 0); }
    }
    return 0;
}

/* a top-level GLOBAL variable declaration continuation: after the first
 * declarator (already installed by the program loop) and a following ',', parse
 * the rest of the comma-declarator list, each reserving a WORD-sized DATA slot
 * (class Glo, typed).  Ends by consuming the ';'. */
int parse_global_rest(int base_type) {
    int gtype; int more;
    more = 1;
    while (more) {
        gtype = base_type;
        while (is_punct('*')) { next_tok(); gtype = gtype + TPTR; }
        sym_add(TID, TIDLEN, 2, gtype, DATA_BASE + NDATA * WORD);
        data_push(0); data_push(0); data_push(0); data_push(0);
        next_tok();               /* consume id */
        if (is_punct(',')) { next_tok(); } else { more = 0; }
    }
    expect_punct(';');
    return 0;
}

/* emit one packed word as its UNSIGNED 32-bit decimal + newline (the listing).
 *
 * Word-size portability is the M4 subtlety: the stored ``int CODE[]`` word (e.g.
 * LEA -4 = 0xFFFFFC00) is NEGATIVE as a signed int, and the c4 VM computes
 * DIV/MOD as UNSIGNED (so ``w / 10`` on a negative w diverges from gcc's SIGNED
 * division).  To emit a listing that is byte-identical on BOTH the transformer
 * (c4 VM, unsigned div) AND gcc -m32 (signed div), out_word works purely on the
 * two NON-NEGATIVE 16-bit halves of the word (hi = bits 16..31, lo = bits
 * 0..15), for which unsigned and signed arithmetic AGREE, and prints the
 * unsigned 32-bit value ``hi*65536 + lo``.  The driver parses it as an unsigned
 * 32-bit word, then decodes op + 24-bit-signed imm field. */
int out_word(int w) {
    char *t; int i; int j; int hi; int lo; int rem; int cell;
    t = malloc(16);
    /* split into the two NON-NEGATIVE 16-bit halves.  Both ``w & 65535`` and
     * ``(w >> 16) & 65535`` agree on the c4 VM (logical shift) AND gcc -m32
     * (arithmetic shift, sign bits masked off), even for a negative w -- unlike
     * ``w / 65536`` which the VM does unsigned and gcc does signed. */
    hi = (w >> 16) & 65535;
    lo = w & 65535;
    i = 0;
    /* long-division by 10 over the (hi,lo) unsigned pair, MSB half first. */
    if (hi == 0 && lo == 0) { t[0] = '0'; i = 1; }
    while (hi != 0 || lo != 0) {
        rem = hi % 10; hi = hi / 10;         /* high half */
        cell = rem * 65536 + lo;             /* fold remainder into low half */
        lo = cell / 10;
        rem = cell % 10;
        t[i] = '0' + rem;
        i = i + 1;
    }
    j = i;
    while (j > 0) { j = j - 1; printf(t[j]); }
    printf(10);
    return 0;
}

int main() {
    int c; int i; int r;
    char *name; int nlen;
    int prologue_width; int idx; int op; int imm;
    int base_type; int decl_type;

    /* opcode constants */
    LEA = 0; IMM = 1; JMP = 2; JSR = 3; BZ = 4; BNZ = 5; ENT = 6; ADJ = 7;
    LEV = 8; LI = 9; LC = 10; SI = 11; SC = 12; PSH = 13;
    OR = 14; XOR = 15; AND = 16; EQ = 17; NE = 18; LT = 19; GT = 20; LE = 21;
    GE = 22; SHL = 23; SHR = 24; ADD = 25; SUB = 26; MUL = 27; DIV = 28; MOD = 29;
    OPEN = 30; READ = 31; CLOS = 32; PRTF = 33; EXIT = 38; NOP = 39;
    WORD = 4; FRAME_BASE = 8; DATA_BASE = 65536; IMM24 = 65535 * 256 + 255;

    /* type codes (mirror compiler32 CHAR/INT/PTR) */
    TCHAR = 0; TINT = 1; TPTR = 2; EXPR_TYPE = 1;

    /* allocate buffers */
    SRC = malloc(65536);
    CODE = malloc(8192 * 4); CCAP = 8192; NCODE = 0;
    DATA = malloc(8192); DCAP = 8192; NDATA = 0;
    STRSTART = malloc(2048 * 4); NSTR = 0; STRIDX = 0; STRCAP = 2048;
    SYMNAME = malloc(65536); SYMNAMEPOOL = 0;
    SYMNAMEOFF = malloc(2048 * 4);
    SYMNAMELEN = malloc(2048 * 4);
    SYMCLASS = malloc(2048 * 4);
    SYMTYPE = malloc(2048 * 4);
    SYMVAL = malloc(2048 * 4);
    NSYM = 0;
    CPIDX = malloc(2048 * 4); CPSYM = malloc(2048 * 4); NCP = 0;
    NDEFINED = 0; MAIN_ADDR = 0 - 1; MAIN_PARAMS = 0; MAIN_LOCALS = 0;

    /* slurp stdin -> SRC */
    i = 0;
    r = __lib_read(0, SRC + i, 65535);
    while (r > 0) { i = i + r; r = __lib_read(0, SRC + i, 65535 - i); }
    SN = i; SRC[SN] = 0;
    SP = 0;

    /* M5 STRING PRE-PASS: collect all string-literal bytes into DATA up front
     * (compiler32 lex-everything-first layout) so globals reserve slots AFTER
     * the full string region -- byte-identical addresses. */
    prescan_strings();

    /* register syscalls (Sys, opcode) */
    sym_add("open",   4, 3, TINT, OPEN);
    sym_add("read",   4, 3, TINT, READ);
    sym_add("close",  5, 3, TINT, CLOS);
    sym_add("printf", 6, 3, TINT, PRTF);
    sym_add("exit",   4, 3, TINT, EXIT);

    /* prologue: JSR 0 ; EXIT ; NOP */
    emit(JSR, 0);
    emit(EXIT, 0);
    emit(NOP, 0);

    next_tok();
    /* program := ( (int|char) '*'* IDENT ( '(' ... )  |  ';' | ',' ... ) )*
     * i.e. a sequence of function definitions/prototypes and global decls. */
    while (TK != 0) {
        /* base type: 'int' or 'char' */
        if (is_kw("int")) { base_type = TINT; } else { base_type = TCHAR; }
        next_tok();               /* consume 'int'/'char' */
        decl_type = base_type;
        while (is_punct('*')) { next_tok(); decl_type = decl_type + TPTR; }
        name = TID; nlen = TIDLEN;
        next_tok();               /* consume the declarator name */
        if (is_punct('(')) {
            next_tok();           /* consume '(' */
            parse_function(name, nlen, decl_type);
        } else {
            /* a GLOBAL variable declaration.  Install the first declarator, then
             * the comma-list (parse_global_rest) or close with ';'. */
            sym_add(name, nlen, 2, decl_type, DATA_BASE + NDATA * WORD);
            data_push(0); data_push(0); data_push(0); data_push(0);
            if (is_punct(',')) { next_tok(); parse_global_rest(base_type); }
            else { expect_punct(';'); }
        }
    }

    /* patch main entry into slot 0 */
    i = sym_find("main", 4);
    if (i >= 0) { patch(0, SYMVAL[i]); }

    /* patch pending calls: JSR <fn addr> */
    i = 0;
    while (i < NCP) {
        patch(CPIDX[i], SYMVAL[CPSYM[i]]);
        i = i + 1;
    }

    /* strip leaf-main startup (compiler32._strip_leaf_main_startup):
     * if the ONLY defined function is main, with no params and no locals,
     * drop the (JSR;EXIT;NOP;...prologue) up to main's body and rebase the
     * branch targets. */
    if (NDEFINED == 1 && MAIN_PARAMS == 0 && MAIN_LOCALS == 0 && MAIN_ADDR >= 0) {
        prologue_width = MAIN_ADDR + 1;
        if (MAIN_ADDR < NCODE) {
            /* shift code left by prologue_width */
            idx = 0;
            while (idx + prologue_width < NCODE) {
                CODE[idx] = CODE[idx + prologue_width];
                idx = idx + 1;
            }
            NCODE = NCODE - prologue_width;
            /* rebase branch/call targets >= prologue_width */
            idx = 0;
            while (idx < NCODE) {
                op = CODE[idx] & 255;
                imm = (CODE[idx] / 256) & IMM24;   /* 24-bit field */
                if (op == JMP || op == JSR || op == BZ || op == BNZ) {
                    if (imm >= prologue_width) {
                        CODE[idx] = op | (((imm - prologue_width) & IMM24) * 256);
                    }
                }
                idx = idx + 1;
            }
        }
    }

    /* emit the program: NCODE, the packed code words, NDATA, the data bytes
     * (one unsigned decimal per line).  The data section is the only change
     * from selfhost.c, so the loader needs nothing from a host compiler. */
    out_word(NCODE);
    i = 0;
    while (i < NCODE) { out_word(CODE[i]); i = i + 1; }
    out_word(NDATA);
    i = 0;
    while (i < NDATA) { out_word(DATA[i] & 255); i = i + 1; }
    return 0;
}

// ---- neural-mode input library (io05b_libc_neural.c, read section), host-link free --------------
// Input section row i: data byte at 0x10000 + i (T_IB), stdin byte at 0xC00000 + i (T_IS),
// flag at 0xE00000 + i (1 = T_IE, 2 = T_IEOF).  Rows 0 .. DLEN-1 are the data segment.
int __io_cur;
int __io_ready;

// the input request: READ on the frame network ends the frame with TOOL_CALL
int __raw_inreq() { read(0, 0, 0); return 0; }

// DLEN = __dlen(), from the address of the last global (end of the source)
int __io_start() {
    if (__io_ready == 0) { __io_cur = __dlen(); __io_ready = 1; }
    return 0;
}

// read(0, buf, n): the bytes already delivered (at least one, requesting more if none),
// 0 at EOF; other fds -1.
int __lib_read(int fd, char *buf, int n) {
    int k; int i; int f; int go;
    if (fd != 0) return 0 - 1;
    __io_start();
    k = 0; go = 1;
    while (go && k < n) {
        i = __io_cur;
        f = *(char *)((7 << 21) + i);
        if (f == 2) { go = 0; }
        else if (f == 1) {
            if (k > 0) { go = 0; }
            else { __io_cur = i + 1; __raw_inreq(); }
        }
        else { *(buf + k) = *(char *)((3 << 22) + i); __io_cur = i + 1; k = k + 1; }
    }
    return k;
}

// C4 Standard Library - Memory Management
// Auto-linked by compiler

// Global heap pointer
int __heap_ptr;

// malloc - Allocate memory, return address (or 0 on failure)
int malloc(int size) {
    int aligned_size;
    int ptr;

    if (size <= 0) {
        return 0;
    }

    // Initialize heap on first call
    if (__heap_ptr == 0) {
        __heap_ptr = 0x20000;
    }

    // Align to 8 bytes (round up to next multiple of 8)
    aligned_size = ((size + 7) / 8) * 8;

    // Allocate
    ptr = __heap_ptr;
    __heap_ptr = __heap_ptr + aligned_size;

    return ptr;
}

// free - Deallocate memory (no-op in bump allocator)
int free(int ptr) {
    return 0;
}

// memset - Fill memory with byte value, return ptr
int memset(int ptr, int val, int size) {
    char *p;
    int i;

    if (ptr == 0 || size <= 0) {
        return ptr;
    }

    p = (char *)ptr;
    i = 0;

    while (i < size) {
        *p = val;
        p = p + 1;
        i = i + 1;
    }

    return ptr;
}

// memcmp - Compare memory regions
// Returns: 0 if equal, != 0 if different
int memcmp(int ptr1, int ptr2, int size) {
    char *p1;
    char *p2;
    int i;
    int diff;

    if (size <= 0) {
        return 0;
    }

    if (ptr1 == ptr2) {
        return 0;
    }

    p1 = (char *)ptr1;
    p2 = (char *)ptr2;
    i = 0;

    while (i < size) {
        if (*p1 != *p2) {
            diff = *p1 - *p2;
            return diff;
        }
        p1 = p1 + 1;
        p2 = p2 + 1;
        i = i + 1;
    }

    return 0;
}

// ---- the last global: its address gives the data length (selfhost_hostfree.py) ------------------
int __data_end;
int __dlen() { return (((int)&__data_end - 65536) >> 2) + 4; }
