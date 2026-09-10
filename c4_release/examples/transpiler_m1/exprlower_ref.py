#!/usr/bin/env python3
r"""exprlower_ref.py -- the Python reference for exprlower.c: the IDENTICAL
precedence-climbing expression -> c4-bytecode lowerer.  ``lower(expr)`` returns
the exact opcode listing (one "OP" / "OP imm" per line, trailing '\n', then
"EXIT\n") that exprlower.c emits for the same input.  This is the byte-exact
oracle for the transformer run.

Grammar (c4-faithful precedence):
    expr := term  ( ('+'|'-') term )*
    term := fact  ( ('*'|'/'|'%') fact )*
    fact := NUMBER | '(' expr ')' | '-' fact

Codegen model (exactly c4's): value-in-AX; combine by PSH left, eval right into
AX, then the binary op (which pops left and combines with AX).
"""
from __future__ import annotations


def lower(expr: str) -> str:
    src = expr
    n = len(src)
    pos = 0
    out = []

    def is_space(c):
        return c in (" ", "\t", "\r", "\n")

    def is_digit(c):
        return "0" <= c <= "9"

    def cur():
        return src[pos] if pos < n else "\x00"

    def skip_ws():
        nonlocal pos
        while pos < n and is_space(src[pos]):
            pos += 1

    def peek():
        skip_ws()
        return cur()

    def emit0(op):
        out.append(op + "\n")

    def emit1(op, v):
        out.append(op + " " + str(v) + "\n")

    def fact():
        nonlocal pos
        c = peek()
        if c == "(":
            pos += 1
            expr_()
            peek()
            if cur() == ")":
                pos += 1
            return
        if c == "-":
            pos += 1
            emit1("IMM", 0)
            emit0("PSH")
            fact()
            emit0("SUB")
            return
        v = 0
        while is_digit(cur()):
            v = v * 10 + (ord(src[pos]) - ord("0"))
            pos += 1
        emit1("IMM", v)

    def term():
        nonlocal pos
        fact()
        c = peek()
        while c in ("*", "/", "%"):
            pos += 1
            emit0("PSH")
            fact()
            if c == "*":
                emit0("MUL")
            if c == "/":
                emit0("DIV")
            if c == "%":
                emit0("MOD")
            c = peek()

    def expr_():
        nonlocal pos
        term()
        c = peek()
        while c in ("+", "-"):
            pos += 1
            emit0("PSH")
            term()
            if c == "+":
                emit0("ADD")
            if c == "-":
                emit0("SUB")
            c = peek()

    if peek() != "\x00":
        expr_()
    emit0("EXIT")
    return "".join(out)


if __name__ == "__main__":
    import sys
    e = sys.argv[1] if len(sys.argv) > 1 else "1 + 2 * 3"
    sys.stdout.write(lower(e))
