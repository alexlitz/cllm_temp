#!/usr/bin/env python3
r"""selfhost_ref.py -- the Python REFERENCE for selfhost.c: a COMPLETE C->c4
bytecode compiler for the c4 SELF-HOST subset, written to emit bytecode
BYTE-IDENTICAL to src/compiler32.py's own codegen for the same input.  This is
the byte-exact oracle for the transformer run of selfhost.c (Milestone 5, the
self-compile).

Milestone 5 = M4's statement/declaration/function emitter EXTENDED with exactly
the C features selfhost.c's OWN source uses (so it can compile itself):

  * TYPES: ``char`` / ``int`` base type + pointer stars (``char*``, ``int*``,
    ``int**``, ...).  A symbol / expression carries a type = CHAR(0) / INT(1) /
    PTR-per-star (INT+2, +2 per ``*``).  ``LI`` for int/ptr rvalues, ``LC`` for
    a ``char`` rvalue.
  * GLOBALS: ``int X;`` / ``char *X;`` / ``int *X;`` (+ comma-declarators)
    reserve a WORD-sized DATA slot (class Glo, typed); a bare ``X`` global
    reference emits ``IMM addr; LI/LC``.
  * FUNCTION PROTOTYPES: ``int f();`` / ``char *malloc();`` -- an empty-param
    decl closed by ``;`` registers a Fun symbol (no body).
  * ARRAY INDEXING ``p[k]``: pointer + (index scaled by sizeof(*p): 1 for
    char*, WORD otherwise) + ADD + LI/LC.  Assignment to ``p[k]`` rewrites the
    trailing LI/LC to PSH and emits SI/SC.
  * POINTER ARITHMETIC ``p + i`` / ``p - i``: the int operand is scaled by
    sizeof(*p) (WORD for int*, 1 for char*).
  * CASTS ``(char*)e`` / ``(int)e``: parse the parenthesised type, set the
    result type (no code -- a c4 reinterpret).

All of the above mirror ``src/compiler32.py`` (== c4.c at WORD=4) EXACTLY, so
the emitted bytecode is byte-identical to compiler32's for the same source --
including selfhost.c compiling ITS OWN source.

The M4 int-subset (statements if/else/while/return/blocks; the full expression
precedence ladder assign < || < && < | ^ & < == != < rel < shift < +- < */% <
unary < primary; the JSR/ADJ calling convention; leaf-main strip) is retained
byte-identically.

Codegen model (EXACTLY src/compiler32.py, which is c4.c at WORD=4):
  * value-in-AX; combine by PSH left, eval right into AX, then the binary op;
  * a lvalue reference emits ``LEA off; LI`` (or ``LC``); assignment rewrites the
    trailing LI/LC to PSH (so the address is on the stack), evals RHS, then
    ``SI``/``SC``;
  * function frame: ``ENT nlocals*WORD`` at entry, params at positive frame
    offset ``8 + (nparams-1-i)*WORD``, locals at negative ``-(k+1)*WORD``;
  * call: push args left-to-right, ``JSR addr``, ``ADJ argc*WORD``;
  * program prologue: ``JSR main; EXIT; NOP`` then function bodies (main's addr
    patched into slot 0); a LEAF main (no params, no locals, no other funcs) has
    its prologue stripped by compiler32 -- we replicate that too.

The emitter WRITES the packed c4 instruction words (``op | imm<<8``) as one
decimal integer per line (the driver parses them back into isa.Instr and runs
them on the transformer).  This matches the c4-subset ``selfhost.c`` output.
"""
from __future__ import annotations

# --- c4 opcodes (mirrors compiler32.Op / c4_min.isa) ---
LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH = range(14)
OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD = range(14, 30)
OPEN, READ, CLOS, PRTF, MALC, FREE, MSET, MCMP, EXIT, NOP = range(30, 40)

WORD = 4
FRAME_BASE = 2 * WORD  # 8
DATA_BASE = 0x10000
MASK32 = (1 << 32) - 1
IMM24 = (1 << 24) - 1  # the packed immediate field is 24 bits (signed)

# c4 type codes (mirror compiler32 CHAR / INT / PTR): a pointer adds PTR per
# star, so char*=CHAR+PTR, int*=INT+PTR, int**=INT+2*PTR, ...
CHAR = 0
INT = 1
PTR = 2

# syscalls compiler32 registers (name -> opcode)
SYS = {"open": OPEN, "read": READ, "close": CLOS, "printf": PRTF, "exit": EXIT}


class Compiler:
    def __init__(self, src: str):
        self.src = src
        self.n = len(src)
        self.p = 0
        self.line = 1
        # token: (kind, value)  kind in {"num","id","str","punct","eof"}
        self.tk = None
        self.tv = None
        self.code = []            # list of packed words
        self.data = []            # string-literal bytes THEN global slots
        # name -> (sclass, stype, value)   sclass: Fun/Loc/Glo/Sys
        self.syms = {}
        self.call_patches = []    # (code_idx, name)
        self.defined = []         # function names in definition order
        self.cur_fn = None
        self.expr_type = INT      # type of the value most recently emitted
        # STRING PRE-PASS (M5): compiler32 lexes the WHOLE source first, so every
        # string-literal byte is in `data` BEFORE any global reserves its slot;
        # thus the string region occupies the low data offsets and globals come
        # after (global address = data_base + len(data)*WORD, where len(data) =
        # the full string region + prior global slots).  Our lexer runs
        # on-demand (interleaved with parsing), so to reproduce that EXACT layout
        # we pre-scan all strings into `data` up front and record each string's
        # start offset in source order; the on-demand lexer then just replays
        # those offsets (skipping the source, NOT re-appending).
        self._str_starts = []     # start offset per string, in source order
        self._str_idx = 0         # replay cursor
        self._prescan_strings()
        self.next_tok()

    def _prescan_strings(self):
        """Scan the source once, appending EVERY string-literal's decoded bytes
        (NUL-terminated, WORD-padded) to `self.data` and recording its start
        offset -- matching compiler32's lex-everything-first data layout."""
        s, n = self.src, self.n
        p = 0
        in_line_comment = False
        while p < n:
            c = s[p]
            # skip // and /* */ comments and # lines so a '"' inside them is not
            # mistaken for a string literal (matches next_tok's skip logic).
            if c == "/" and p + 1 < n and s[p + 1] == "/":
                p += 2
                while p < n and s[p] != "\n":
                    p += 1
                continue
            if c == "/" and p + 1 < n and s[p + 1] == "*":
                p += 2
                while p + 1 < n and not (s[p] == "*" and s[p + 1] == "/"):
                    p += 1
                p += 2
                continue
            if c == "#":
                while p < n and s[p] != "\n":
                    p += 1
                continue
            if c == "'":
                # a char literal: skip it whole (may contain an escaped quote)
                p += 1
                if p < n and s[p] == "\\":
                    p += 2
                else:
                    p += 1
                if p < n and s[p] == "'":
                    p += 1
                continue
            if c == '"':
                p += 1
                start = len(self.data)
                self._str_starts.append(start)
                while p < n and s[p] != '"':
                    if s[p] == "\\":
                        p += 1
                        e = s[p]
                        p += 1
                        m = {"n": 10, "t": 9, "r": 13, "0": 0, "\\": 92,
                             '"': 34, "'": 39}
                        self.data.append(m.get(e, ord(e)) & 0xFF)
                    else:
                        self.data.append(ord(s[p]) & 0xFF)
                        p += 1
                p += 1  # closing quote
                self.data.append(0)
                while len(self.data) % WORD != 0:
                    self.data.append(0)
                continue
            p += 1

    # ---------------- lexer ----------------
    def _isdigit(self, c):
        return "0" <= c <= "9"

    def _isalpha(self, c):
        return c == "_" or ("a" <= c <= "z") or ("A" <= c <= "Z")

    def _isalnum(self, c):
        return self._isalpha(c) or self._isdigit(c)

    def next_tok(self):
        s, n = self.src, self.n
        while True:
            while self.p < n and s[self.p] in " \t\r\n":
                self.p += 1
            if self.p + 1 < n and s[self.p] == "/" and s[self.p + 1] == "/":
                while self.p < n and s[self.p] != "\n":
                    self.p += 1
                continue
            if self.p + 1 < n and s[self.p] == "/" and s[self.p + 1] == "*":
                self.p += 2
                while self.p + 1 < n and not (s[self.p] == "*" and s[self.p + 1] == "/"):
                    self.p += 1
                self.p += 2
                continue
            if self.p < n and s[self.p] == "#":
                while self.p < n and s[self.p] != "\n":
                    self.p += 1
                continue
            break
        if self.p >= n:
            self.tk, self.tv = "eof", None
            return
        c = s[self.p]
        if self._isdigit(c):
            v = 0
            if c == "0" and self.p + 1 < n and s[self.p + 1] in "xX":
                self.p += 2
                while self.p < n and s[self.p] in "0123456789abcdefABCDEF":
                    v = v * 16 + int(s[self.p], 16)
                    self.p += 1
            else:
                while self.p < n and self._isdigit(s[self.p]):
                    v = v * 10 + (ord(s[self.p]) - 48)
                    self.p += 1
            self.tk, self.tv = "num", v
            return
        if self._isalpha(c):
            j = self.p
            while self.p < n and self._isalnum(s[self.p]):
                self.p += 1
            self.tk, self.tv = "id", s[j:self.p]
            return
        if c == '"':
            # replay the pre-scanned start offset; skip source, do NOT re-append
            # (the bytes are already in `data` from _prescan_strings).
            start = self._str_starts[self._str_idx]
            self._str_idx += 1
            self.p += 1
            while self.p < n and s[self.p] != '"':
                if s[self.p] == "\\":
                    self.p += 2
                else:
                    self.p += 1
            self.p += 1  # closing quote
            self.tk, self.tv = "str", start
            return
        if c == "'":
            self.p += 1
            if s[self.p] == "\\":
                self.p += 1
                e = s[self.p]
                self.p += 1
                m = {"n": 10, "t": 9, "r": 13, "0": 0, "\\": 92, '"': 34, "'": 39}
                v = m.get(e, ord(e))
            else:
                v = ord(s[self.p])
                self.p += 1
            self.p += 1  # closing '
            self.tk, self.tv = "num", v & 0xFF
            return
        # two-char and one-char punctuation
        two = s[self.p:self.p + 2]
        if two in ("==", "!=", "<=", ">=", "&&", "||", "<<", ">>"):
            self.p += 2
            self.tk, self.tv = "punct", two
            return
        self.p += 1
        self.tk, self.tv = "punct", c

    def is_kw(self, kw):
        return self.tk == "id" and self.tv == kw

    def expect_punct(self, p):
        assert self.tk == "punct" and self.tv == p, f"expected {p!r} got {self.tk}:{self.tv}"
        self.next_tok()

    # ---------------- emit ----------------
    # Packed word: op in the low byte, a 24-bit SIGNED immediate in the top 24
    # bits.  This is exactly what a 32-bit C emitter produces with
    # ``word = op | (imm << 8)`` truncated to 32 bits, and every immediate in
    # this int-subset (frame offsets, instruction-index branch targets, ADJ
    # argc*WORD, IMM literals incl. -1, string addrs = 0x10000+small) fits in
    # signed 24-bit.  The driver decodes with a 24-bit sign extension.
    def emit(self, op, imm=0):
        self.code.append((int(op) | ((imm & IMM24) << 8)) & MASK32)

    def cur_addr(self):
        return len(self.code)

    def patch(self, addr, target):
        op = self.code[addr] & 0xFF
        self.code[addr] = (op | ((target & IMM24) << 8)) & MASK32

    def last_op(self):
        return (self.code[-1] & 0xFF) if self.code else None

    # ---------------- expressions (precedence ladder) ----------------
    # levels, from loosest to tightest, mirroring compiler32.parse_expression's
    # while (peek >= level) ladder.  We implement it with named recursive levels.
    # Each level SETS self.expr_type (the type of the value now in AX), exactly
    # as compiler32.parse_expression does, so pointer +/-, [] indexing and
    # assignment scale / pick SI-vs-SC correctly (M5 type tracking).
    def e_assign(self):
        self.e_lor()
        if self.tk == "punct" and self.tv == "=":
            saved_type = self.expr_type
            self.next_tok()
            if self.last_op() in (LI, LC):
                self.code[-1] = int(PSH)
            elif self.last_op() == LEA:
                self.emit(PSH)
            self.e_assign()
            self.emit(SC if saved_type == CHAR else SI)
            self.expr_type = saved_type

    def e_lor(self):
        self.e_land()
        while self.tk == "punct" and self.tv == "||":
            self.next_tok()
            a = self.cur_addr()
            self.emit(BNZ, 0)
            self.e_land()
            self.patch(a, self.cur_addr())
            self.expr_type = INT

    def e_land(self):
        self.e_or()
        while self.tk == "punct" and self.tv == "&&":
            self.next_tok()
            a = self.cur_addr()
            self.emit(BZ, 0)
            self.e_or()
            self.patch(a, self.cur_addr())
            self.expr_type = INT

    def e_or(self):
        self.e_xor()
        while self.tk == "punct" and self.tv == "|":
            self.next_tok()
            self.emit(PSH)
            self.e_xor()
            self.emit(OR)
            self.expr_type = INT

    def e_xor(self):
        self.e_and()
        while self.tk == "punct" and self.tv == "^":
            self.next_tok()
            self.emit(PSH)
            self.e_and()
            self.emit(XOR)
            self.expr_type = INT

    def e_and(self):
        self.e_eq()
        while self.tk == "punct" and self.tv == "&":
            self.next_tok()
            self.emit(PSH)
            self.e_eq()
            self.emit(AND)
            self.expr_type = INT

    def e_eq(self):
        self.e_rel()
        while self.tk == "punct" and self.tv in ("==", "!="):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_rel()
            self.emit(EQ if o == "==" else NE)
            self.expr_type = INT

    def e_rel(self):
        self.e_shift()
        while self.tk == "punct" and self.tv in ("<", ">", "<=", ">="):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_shift()
            self.emit({"<": LT, ">": GT, "<=": LE, ">=": GE}[o])
            self.expr_type = INT

    def e_shift(self):
        self.e_add()
        while self.tk == "punct" and self.tv in ("<<", ">>"):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_add()
            self.emit(SHL if o == "<<" else SHR)
            self.expr_type = INT

    def e_add(self):
        self.e_mul()
        while self.tk == "punct" and self.tv in ("+", "-"):
            o = self.tv
            saved_type = self.expr_type
            self.next_tok()
            self.emit(PSH)
            self.e_mul()
            if o == "+":
                # pointer + int: scale the int by sizeof(*p) (WORD for int*,
                # 1 for char*).  compiler32 parse_expression ADD branch.
                if saved_type >= PTR:
                    base_type = saved_type - PTR
                    elem_size = 1 if base_type == CHAR else WORD
                    if elem_size > 1:
                        self.emit(PSH)
                        self.emit(IMM, elem_size)
                        self.emit(MUL)
                self.emit(ADD)
                self.expr_type = saved_type
            else:
                # subtraction: ptr-ptr / ptr-int / int-int, compiler32 SUB branch
                if saved_type >= PTR and self.expr_type >= PTR:
                    base_type = saved_type - PTR
                    elem_size = 1 if base_type == CHAR else WORD
                    self.emit(SUB)
                    if elem_size > 1:
                        self.emit(PSH)
                        self.emit(IMM, elem_size)
                        self.emit(DIV)
                    self.expr_type = INT
                elif saved_type >= PTR:
                    base_type = saved_type - PTR
                    elem_size = 1 if base_type == CHAR else WORD
                    if elem_size > 1:
                        self.emit(PSH)
                        self.emit(IMM, elem_size)
                        self.emit(MUL)
                    self.emit(SUB)
                    self.expr_type = saved_type
                else:
                    self.emit(SUB)
                    self.expr_type = INT

    def e_mul(self):
        self.e_unary()
        while self.tk == "punct" and self.tv in ("*", "/", "%"):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_unary()
            self.emit({"*": MUL, "/": DIV, "%": MOD}[o])
            self.expr_type = INT

    def e_unary(self):
        if self.tk == "punct" and self.tv == "-":
            # compiler32: IMM -1; PSH; expr(Inc); MUL
            self.next_tok()
            self.emit(IMM, (-1) & MASK32)
            self.emit(PSH)
            self.e_unary()
            self.emit(MUL)
            self.expr_type = INT
            return
        if self.tk == "punct" and self.tv == "!":
            self.next_tok()
            self.e_unary()
            self.emit(PSH)
            self.emit(IMM, 0)
            self.emit(EQ)
            self.expr_type = INT
            return
        self.e_primary()

    def e_primary(self):
        if self.tk == "num":
            v = self.tv
            self.next_tok()
            self.emit(IMM, v & MASK32)
            self.expr_type = INT
            self._postfix_index()
            return
        if self.tk == "str":
            addr = DATA_BASE + self.tv
            self.next_tok()
            self.emit(IMM, addr & MASK32)
            self.expr_type = PTR + CHAR
            self._postfix_index()
            return
        if self.tk == "punct" and self.tv == "(":
            self.next_tok()
            # cast: '(' ('int'|'char') '*'* ')' unary
            if self.tk == "id" and self.tv in ("int", "char"):
                t = INT if self.tv == "int" else CHAR
                self.next_tok()
                while self.tk == "punct" and self.tv == "*":
                    self.next_tok()
                    t += PTR
                self.expect_punct(")")
                self.e_unary()          # compiler32 casts bind to expr(Inc)
                self.expr_type = t      # reinterpret; no code
                return
            self.e_assign()
            self.expect_punct(")")
            self._postfix_index()
            return
        if self.tk == "id":
            name = self.tv
            self.next_tok()
            if self.tk == "punct" and self.tv == "(":
                # function call
                self.next_tok()
                argc = 0
                while not (self.tk == "punct" and self.tv == ")"):
                    self.e_assign()
                    self.emit(PSH)
                    argc += 1
                    if self.tk == "punct" and self.tv == ",":
                        self.next_tok()
                self.expect_punct(")")
                sc = self.syms.get(name)
                if sc is None:
                    self.syms[name] = ("Fun", INT, 0)
                    sc = self.syms[name]
                if sc[0] == "Sys":
                    self.emit(sc[2])
                elif sc[0] == "Fun":
                    self.call_patches.append((len(self.code), name))
                    self.emit(JSR, sc[2] & MASK32)
                else:
                    raise SyntaxError(f"not a function: {name}")
                if argc:
                    self.emit(ADJ, (argc * WORD) & MASK32)
                self.expr_type = sc[1]
                self._postfix_index()
                return
            # variable reference
            sc = self.syms.get(name)
            if sc is None:
                raise SyntaxError(f"undefined: {name}")
            if sc[0] == "Loc":
                self.emit(LEA, sc[2] & MASK32)
                self.expr_type = sc[1]
                self.emit(LI if self.expr_type != CHAR else LC)
            elif sc[0] == "Glo":
                self.emit(IMM, sc[2] & MASK32)
                self.expr_type = sc[1]
                self.emit(LI if self.expr_type != CHAR else LC)
            else:
                raise SyntaxError(f"bad id: {name}")
            self._postfix_index()
            return
        raise SyntaxError(f"unexpected token {self.tk}:{self.tv}")

    def _postfix_index(self):
        """The ``[k]`` postfix (compiler32 Brak branch).  In the selfhost subset
        it always applies to a resolved primary (identifier / call / paren), so
        this loop binds tighter than every binary op -- byte-identical to the
        c4.c/compiler32 Brak lowering: PSH base; eval index; scale by sizeof(*p);
        ADD; LI/LC."""
        while self.tk == "punct" and self.tv == "[":
            saved_type = self.expr_type
            self.next_tok()
            self.emit(PSH)
            self.e_assign()
            self.expect_punct("]")
            if saved_type >= PTR:
                base_type = saved_type - PTR
                elem_size = 1 if base_type == CHAR else WORD
                if elem_size > 1:
                    self.emit(PSH)
                    self.emit(IMM, elem_size)
                    self.emit(MUL)
                self.emit(ADD)
                self.expr_type = saved_type - PTR
                self.emit(LI if self.expr_type != CHAR else LC)
            else:
                # non-pointer v[k]: byte-stride ADD then LI (compiler32 bare
                # branch, single index).  selfhost never uses this, but keep it
                # faithful for completeness.
                self.emit(ADD)
                self.expr_type = INT
                self.emit(LI)

    def expr(self):
        self.e_assign()

    # ---------------- statements ----------------
    def stmt(self):
        """Returns True if the statement is a guaranteed return (for the
        trailing implicit LEV/EXIT elision, mirroring compiler32)."""
        if self.is_kw("if"):
            self.next_tok()
            self.expect_punct("(")
            self.expr()
            self.expect_punct(")")
            bz = self.cur_addr()
            self.emit(BZ, 0)
            then_ret = self.stmt()
            if self.is_kw("else"):
                self.next_tok()
                jmp = self.cur_addr()
                self.emit(JMP, 0)
                self.patch(bz, self.cur_addr())
                else_ret = self.stmt()
                self.patch(jmp, self.cur_addr())
                return then_ret and else_ret
            self.patch(bz, self.cur_addr())
            return False
        if self.is_kw("while"):
            self.next_tok()
            loop = self.cur_addr()
            self.expect_punct("(")
            self.expr()
            self.expect_punct(")")
            bz = self.cur_addr()
            self.emit(BZ, 0)
            self.stmt()
            self.emit(JMP, loop & MASK32)
            self.patch(bz, self.cur_addr())
            return False
        if self.is_kw("return"):
            self.next_tok()
            if not (self.tk == "punct" and self.tv == ";"):
                self.expr()
            self.expect_punct(";")
            self.emit(EXIT if self.cur_fn == "main" else LEV)
            return True
        if self.tk == "punct" and self.tv == "{":
            self.next_tok()
            r = False
            while not (self.tk == "punct" and self.tv == "}"):
                r = self.stmt() or r
            self.expect_punct("}")
            return r
        if self.tk == "punct" and self.tv == ";":
            self.next_tok()
            return False
        # expression statement
        self.expr()
        self.expect_punct(";")
        return False

    # ---------------- declarations / functions ----------------
    def _read_base_type(self):
        """Consume 'int' or 'char' at the current token and return its base type
        code (INT / CHAR).  Assumes the caller has verified we're at one."""
        t = INT if self.tv == "int" else CHAR
        self.next_tok()
        return t

    def parse_params(self):
        # returns [(pname, ptype), ...]
        params = []
        while not (self.tk == "punct" and self.tv == ")"):
            assert self.tk == "id" and self.tv in ("int", "char"), "int/char params"
            ptype = self._read_base_type()
            while self.tk == "punct" and self.tv == "*":
                self.next_tok()
                ptype += PTR
            pname = self.tv
            assert self.tk == "id"
            self.next_tok()
            params.append((pname, ptype))
            if self.tk == "punct" and self.tv == ",":
                self.next_tok()
        self.expect_punct(")")
        return params

    def parse_function(self, name, ret_type):
        # '(' already consumed by caller
        params = self.parse_params()
        # prototype: 'int f();' — declares Fun (no body), no code
        if self.tk == "punct" and self.tv == ";":
            self.next_tok()
            if name not in self.syms:
                self.syms[name] = ("Fun", ret_type, 0)
            return
        assert self.tk == "punct" and self.tv == "{", "expected function body"
        self.next_tok()
        func_addr = self.cur_addr()
        self.syms[name] = ("Fun", ret_type, func_addr)
        self.defined.append(name)
        self.function_defined[name] = True
        prev = self.cur_fn
        self.cur_fn = name
        # bind params: value = FRAME_BASE + (nparams-1-i)*WORD, typed.
        # compiler32 model: save shadowed symbol into `saved`, install Loc; at
        # function end restore ONLY previously-existing symbols (a fresh Loc is
        # left in the table with no prior — harmless in the selfhost subset since
        # local/param names never collide with globals).
        pc = len(params)
        saved = {}
        for i, (pn, ptype) in enumerate(params):
            if pn not in saved:
                saved[pn] = self.syms.get(pn)
            self.syms[pn] = ("Loc", ptype, FRAME_BASE + (pc - 1 - i) * WORD)
        ent_addr = self.cur_addr()
        self.emit(ENT, 0)
        # local declarations: (int|char) *? name (, *? name)* ;
        local_off = 0
        while self.tk == "id" and self.tv in ("int", "char"):
            ltype_base = self._read_base_type()
            while self.tk == "punct" and self.tv == "*":
                self.next_tok()
                ltype_base += PTR
            while True:
                ltype = ltype_base
                while self.tk == "punct" and self.tv == "*":
                    self.next_tok()
                    ltype += PTR
                lname = self.tv
                assert self.tk == "id"
                self.next_tok()
                local_off += WORD
                if lname not in saved:
                    saved[lname] = self.syms.get(lname)
                self.syms[lname] = ("Loc", ltype, (-local_off) & MASK32)
                if self.tk == "punct" and self.tv == ",":
                    self.next_tok()
                else:
                    break
            self.expect_punct(";")
        self.patch(ent_addr, local_off)
        self.func_params[name] = pc
        self.func_locals[name] = local_off
        body_ret = False
        while not (self.tk == "punct" and self.tv == "}"):
            body_ret = self.stmt() or body_ret
        self.expect_punct("}")
        if not body_ret:
            self.emit(EXIT if name == "main" else LEV)
        self.cur_fn = prev
        # restore shadowed symbols (compiler32: only those that had a prior sym;
        # a fresh Loc with no prior is LEFT in the table, matching c4.c)
        for k, v in saved.items():
            if v is not None:
                self.syms[k] = v

    def parse_global_decl(self, base_type):
        """A top-level variable declaration: (int|char) *? name (, *? name)* ;
        Each declarator reserves a WORD-sized data slot (class Glo, typed).
        Mirrors compiler32.parse_global_decl."""
        while True:
            gtype = base_type
            while self.tk == "punct" and self.tv == "*":
                self.next_tok()
                gtype += PTR
            gname = self.tv
            assert self.tk == "id"
            self.next_tok()
            self.syms[gname] = ("Glo", gtype, DATA_BASE + len(self.data) * WORD)
            for _ in range(WORD):
                self.data.append(0)
            if self.tk == "punct" and self.tv == ",":
                self.next_tok()
            else:
                break
        self.expect_punct(";")

    def compile(self):
        self.func_params = {}
        self.func_locals = {}
        self.function_defined = {}
        # register syscalls
        for k, v in SYS.items():
            self.syms[k] = ("Sys", INT, v)
        # prologue
        self.emit(JSR, 0)
        self.emit(EXIT, 0)
        self.emit(NOP, 0)
        # program: sequence of global declarations, function prototypes, and
        # function definitions (compiler32.parse_program / parse_global_decl).
        while self.tk != "eof":
            assert self.tk == "id" and self.tv in ("int", "char"), \
                "only 'int'/'char' declarations"
            base_type = self._read_base_type()
            # per-declarator pointer stars precede the first name
            decl_type = base_type
            while self.tk == "punct" and self.tv == "*":
                self.next_tok()
                decl_type += PTR
            name = self.tv
            assert self.tk == "id"
            self.next_tok()
            if self.tk == "punct" and self.tv == "(":
                self.next_tok()
                self.parse_function(name, decl_type)
            else:
                # a GLOBAL variable declaration.  Re-install the first name here
                # (parse_global_decl handles the rest of the declarator list) —
                # rewind by treating `name`/`decl_type` as the first declarator.
                self.syms[name] = ("Glo", decl_type,
                                   DATA_BASE + len(self.data) * WORD)
                for _ in range(WORD):
                    self.data.append(0)
                if self.tk == "punct" and self.tv == ",":
                    self.next_tok()
                    self.parse_global_decl(base_type)
                else:
                    self.expect_punct(";")
        # patch main entry
        if "main" in self.syms:
            self.patch(0, self.syms["main"][2])
        # patch pending calls
        for idx, nm in self.call_patches:
            sc = self.syms.get(nm)
            if sc is None or sc[0] != "Fun":
                raise SyntaxError(f"undefined function: {nm}")
            self.patch(idx, sc[2])
        # strip leaf-main startup (compiler32._strip_leaf_main_startup)
        self._strip_leaf_main()
        return self.code, self.data

    def _strip_leaf_main(self):
        if self.defined != ["main"]:
            return
        if self.func_params.get("main", 0) != 0:
            return
        if self.func_locals.get("main", 0) != 0:
            return
        main_addr = self.syms["main"][2]
        prologue_width = main_addr + 1
        if main_addr < 0 or main_addr >= len(self.code):
            return
        self.code = self.code[prologue_width:]
        branch_ops = {JMP, JSR, BZ, BNZ}
        for idx, instr in enumerate(self.code):
            op = instr & 0xFF
            imm = (instr >> 8) & IMM24
            if op in branch_ops and imm >= prologue_width:
                self.code[idx] = (op | (((imm - prologue_width) & IMM24) << 8)) & MASK32


def compile_c(src: str):
    return Compiler(src).compile()


def listing(code) -> str:
    """The emitter's textual output: one UNSIGNED-32-bit decimal packed word per
    line (matches stmtlower.c's out_word, which prints the word's unsigned 32-bit
    value via its two non-negative 16-bit halves -- the word-size-portable form
    that is byte-identical on the c4 VM (unsigned div) AND gcc -m32)."""
    return "".join(str(int(w) & MASK32) + "\n" for w in code)


if __name__ == "__main__":
    import sys as _s
    txt = _s.stdin.read()
    code, data = compile_c(txt)
    _s.stdout.write(listing(code))
