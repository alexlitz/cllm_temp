#!/usr/bin/env python3
r"""stmtlower_ref.py -- the Python REFERENCE for stmtlower.c: a COMPLETE C->c4
bytecode compiler for the c4 int-subset, written to emit bytecode BYTE-IDENTICAL
to src/compiler32.py's own codegen for the same input.  This is the byte-exact
oracle for the transformer run of stmtlower.c (Milestone 4).

Milestone 4 = the bytecode EMITTER for statements/declarations/functions at
WORD=4 (M1 was the expression emit core only).  Grammar covered (the int-subset
that a complete iterative fn -- factorial / gcd -- needs):

    program   := ( funcdef )*
    funcdef   := 'int' IDENT '(' params ')' '{' local-decls stmt* '}'
    params    := ( 'int' IDENT (',' 'int' IDENT)* )?
    local-decls := ( 'int' IDENT (',' IDENT)* ';' )*
    stmt      := 'if' '(' expr ')' stmt ('else' stmt)?
               | 'while' '(' expr ')' stmt
               | 'return' expr? ';'
               | '{' stmt* '}'
               | ';'
               | expr ';'
    expr      := precedence ladder (assign < || < && < | < ^ & < == != <
                 < > <= >= < << >> < + - < * / % < unary < primary)
    primary   := NUMBER | STRING | '(' expr ')' | '-'unary | '!'unary
               | IDENT | IDENT '(' args ')'

Codegen model (EXACTLY src/compiler32.py, which is c4.c at WORD=4):
  * value-in-AX; combine by PSH left, eval right into AX, then the binary op;
  * a lvalue reference emits ``LEA off; LI``; assignment rewrites the trailing
    LI to PSH (so the address is on the stack), evals RHS, then ``SI``;
  * function frame: ``ENT nlocals*WORD`` at entry, params at positive frame
    offset ``8 + (nparams-1-i)*WORD``, locals at negative ``-(k+1)*WORD``;
  * call: push args left-to-right, ``JSR addr``, ``ADJ argc*WORD``;
  * program prologue: ``JSR main; EXIT; NOP`` then function bodies (main's addr
    patched into slot 0); a LEAF main (no params, no locals, no other funcs) has
    its prologue stripped by compiler32 -- we replicate that too.

The emitter WRITES the packed c4 instruction words (``op | imm<<8``) as one
decimal integer per line (the driver parses them back into isa.Instr and runs
them on the transformer).  This matches the c4-subset ``stmtlower.c`` output.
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
        self.data = []            # string-literal bytes
        self.syms = {}            # name -> (sclass, value)   sclass: Fun/Loc/Glo
        self.call_patches = []    # (code_idx, name)
        self.defined = []         # function names in definition order
        self.cur_fn = None
        self.next_tok()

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
            self.p += 1
            start = len(self.data)
            while self.p < n and s[self.p] != '"':
                if s[self.p] == "\\":
                    self.p += 1
                    e = s[self.p]
                    self.p += 1
                    m = {"n": 10, "t": 9, "r": 13, "0": 0, "\\": 92,
                         '"': 34, "'": 39}
                    self.data.append(m.get(e, ord(e)) & 0xFF)
                else:
                    self.data.append(ord(s[self.p]) & 0xFF)
                    self.p += 1
            self.p += 1  # closing quote
            self.data.append(0)
            while len(self.data) % WORD != 0:
                self.data.append(0)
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
    def e_assign(self):
        self.e_lor()
        if self.tk == "punct" and self.tv == "=":
            self.next_tok()
            if self.last_op() == LI:
                self.code[-1] = int(PSH)
            elif self.last_op() == LEA:
                self.emit(PSH)
            self.e_assign()
            self.emit(SI)

    def e_lor(self):
        self.e_land()
        while self.tk == "punct" and self.tv == "||":
            self.next_tok()
            a = self.cur_addr()
            self.emit(BNZ, 0)
            self.e_land()
            self.patch(a, self.cur_addr())

    def e_land(self):
        self.e_or()
        while self.tk == "punct" and self.tv == "&&":
            self.next_tok()
            a = self.cur_addr()
            self.emit(BZ, 0)
            self.e_or()
            self.patch(a, self.cur_addr())

    def e_or(self):
        self.e_xor()
        while self.tk == "punct" and self.tv == "|":
            self.next_tok()
            self.emit(PSH)
            self.e_xor()
            self.emit(OR)

    def e_xor(self):
        self.e_and()
        while self.tk == "punct" and self.tv == "^":
            self.next_tok()
            self.emit(PSH)
            self.e_and()
            self.emit(XOR)

    def e_and(self):
        self.e_eq()
        while self.tk == "punct" and self.tv == "&":
            self.next_tok()
            self.emit(PSH)
            self.e_eq()
            self.emit(AND)

    def e_eq(self):
        self.e_rel()
        while self.tk == "punct" and self.tv in ("==", "!="):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_rel()
            self.emit(EQ if o == "==" else NE)

    def e_rel(self):
        self.e_shift()
        while self.tk == "punct" and self.tv in ("<", ">", "<=", ">="):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_shift()
            self.emit({"<": LT, ">": GT, "<=": LE, ">=": GE}[o])

    def e_shift(self):
        self.e_add()
        while self.tk == "punct" and self.tv in ("<<", ">>"):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_add()
            self.emit(SHL if o == "<<" else SHR)

    def e_add(self):
        self.e_mul()
        while self.tk == "punct" and self.tv in ("+", "-"):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_mul()
            self.emit(ADD if o == "+" else SUB)

    def e_mul(self):
        self.e_unary()
        while self.tk == "punct" and self.tv in ("*", "/", "%"):
            o = self.tv
            self.next_tok()
            self.emit(PSH)
            self.e_unary()
            self.emit({"*": MUL, "/": DIV, "%": MOD}[o])

    def e_unary(self):
        if self.tk == "punct" and self.tv == "-":
            # compiler32: IMM -1; PSH; expr(Inc); MUL
            self.next_tok()
            self.emit(IMM, (-1) & MASK32)
            self.emit(PSH)
            self.e_unary()
            self.emit(MUL)
            return
        if self.tk == "punct" and self.tv == "!":
            self.next_tok()
            self.e_unary()
            self.emit(PSH)
            self.emit(IMM, 0)
            self.emit(EQ)
            return
        self.e_primary()

    def e_primary(self):
        if self.tk == "num":
            v = self.tv
            self.next_tok()
            self.emit(IMM, v & MASK32)
            return
        if self.tk == "str":
            addr = DATA_BASE + self.tv
            self.next_tok()
            self.emit(IMM, addr & MASK32)
            return
        if self.tk == "punct" and self.tv == "(":
            self.next_tok()
            self.e_assign()
            self.expect_punct(")")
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
                    self.syms[name] = ("Fun", 0)
                    sc = self.syms[name]
                if sc[0] == "Sys":
                    self.emit(sc[1])
                elif sc[0] == "Fun":
                    self.call_patches.append((len(self.code), name))
                    self.emit(JSR, sc[1] & MASK32)
                else:
                    raise SyntaxError(f"not a function: {name}")
                if argc:
                    self.emit(ADJ, (argc * WORD) & MASK32)
                return
            # variable reference
            sc = self.syms.get(name)
            if sc is None:
                raise SyntaxError(f"undefined: {name}")
            if sc[0] == "Loc":
                self.emit(LEA, sc[1] & MASK32)
                self.emit(LI)
            elif sc[0] == "Glo":
                self.emit(IMM, sc[1] & MASK32)
                self.emit(LI)
            else:
                raise SyntaxError(f"bad id: {name}")
            return
        raise SyntaxError(f"unexpected token {self.tk}:{self.tv}")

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
    def parse_params(self):
        params = []
        while not (self.tk == "punct" and self.tv == ")"):
            assert self.is_kw("int"), "only int params"
            self.next_tok()
            pname = self.tv
            assert self.tk == "id"
            self.next_tok()
            params.append(pname)
            if self.tk == "punct" and self.tv == ",":
                self.next_tok()
        self.expect_punct(")")
        return params

    def parse_function(self, name):
        # at '(' already consumed by caller
        params = self.parse_params()
        assert self.tk == "punct" and self.tv == "{", "expected function body"
        self.next_tok()
        func_addr = self.cur_addr()
        self.syms[name] = ("Fun", func_addr)
        self.defined.append(name)
        prev = self.cur_fn
        self.cur_fn = name
        # bind params: value = FRAME_BASE + (nparams-1-i)*WORD
        pc = len(params)
        saved = {}
        for i, pn in enumerate(params):
            saved[pn] = self.syms.get(pn)
            self.syms[pn] = ("Loc", FRAME_BASE + (pc - 1 - i) * WORD)
        ent_addr = self.cur_addr()
        self.emit(ENT, 0)
        # local declarations
        local_off = 0
        while self.is_kw("int"):
            self.next_tok()
            while True:
                lname = self.tv
                assert self.tk == "id"
                self.next_tok()
                local_off += WORD
                saved.setdefault(lname, self.syms.get(lname))
                self.syms[lname] = ("Loc", (-local_off) & MASK32)
                if self.tk == "punct" and self.tv == ",":
                    self.next_tok()
                else:
                    break
            self.expect_punct(";")
        self.patch(ent_addr, local_off)
        self.pinfo = (pc, local_off)
        self.func_params[name] = pc
        self.func_locals[name] = local_off
        body_ret = False
        while not (self.tk == "punct" and self.tv == "}"):
            body_ret = self.stmt() or body_ret
        self.expect_punct("}")
        if not body_ret:
            self.emit(EXIT if name == "main" else LEV)
        self.cur_fn = prev
        # restore shadowed symbols
        for k, v in saved.items():
            if v is None:
                self.syms.pop(k, None)
            else:
                self.syms[k] = v

    def compile(self):
        self.func_params = {}
        self.func_locals = {}
        # register syscalls
        for k, v in SYS.items():
            self.syms[k] = ("Sys", v)
        # prologue
        self.emit(JSR, 0)
        self.emit(EXIT, 0)
        self.emit(NOP, 0)
        # program: sequence of function definitions
        while self.tk != "eof":
            assert self.is_kw("int"), "only 'int' return type"
            self.next_tok()
            name = self.tv
            assert self.tk == "id"
            self.next_tok()
            assert self.tk == "punct" and self.tv == "(", "only functions"
            self.next_tok()
            self.parse_function(name)
        # patch main entry
        if "main" in self.syms:
            self.patch(0, self.syms["main"][1])
        # patch pending calls
        for idx, nm in self.call_patches:
            sc = self.syms.get(nm)
            if sc is None or sc[0] != "Fun":
                raise SyntaxError(f"undefined function: {nm}")
            self.patch(idx, sc[1])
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
        main_addr = self.syms["main"][1]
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
