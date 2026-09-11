#!/usr/bin/env python3
r"""make_self_input.py -- build the SELF-COMPILE input for Milestone 5.

The self-compile input is selfhost.c's OWN source made fully self-contained (so
NO stdlib linking is needed and the four oracles -- selfhost.c-the-emitter,
selfhost_ref.py, src/compiler32.py, gcc -m32 -- all compile the IDENTICAL
program and agree byte-for-byte):

  * the ``char *malloc();`` prototype is replaced by an in-subset inline
    ``int malloc(int size) { ... }`` definition (bump allocator, mirrors
    src/stdlib/memory.c4) plus its ``int __heap_ptr;`` global.

Everything else is selfhost.c verbatim, so the input EXERCISES every feature the
emit-core was extended with (globals, char*/int* types, [] indexing, pointer
arithmetic, casts, prototypes are still present for the e_* forward decls).

The inline malloc is placed at the top (after the header comment) so that its
Fun symbol is defined BEFORE any call site is patched, exactly as a normal
user function -- no forward reference, no stdlib append, no ``*p`` deref (which
memory.c4's malloc-free path avoids; only its memset/memcmp use ``*p``, and we
do not need those).
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# In-subset bump allocator: int params/locals/globals, if, arithmetic only.
# Matches src/stdlib/memory.c4's malloc semantics (8-byte-aligned bump from
# 0x20000).  Returns an int address; the emitter assigns it to char*/int* vars,
# and the assignment lowering uses the LHS type, so the int return is fine.
_INLINE_MALLOC = """int __heap_ptr;

int malloc(int size) {
    int aligned_size; int ptr;
    if (size <= 0) { return 0; }
    if (__heap_ptr == 0) { __heap_ptr = 131072; }
    aligned_size = ((size + 7) / 8) * 8;
    ptr = __heap_ptr;
    __heap_ptr = __heap_ptr + aligned_size;
    return ptr;
}
"""


def build_self_input(selfhost_path=None):
    if selfhost_path is None:
        selfhost_path = os.path.join(_HERE, "selfhost.c")
    src = open(selfhost_path).read()
    # Target the REAL prototype (a line on its own), not the one that appears
    # inside the header comment as documentation.
    marker = "\nchar *malloc();\n"
    assert marker in src, "expected the malloc prototype line in selfhost.c"
    out = src.replace(marker, "\n" + _INLINE_MALLOC, 1)
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.write(build_self_input())
