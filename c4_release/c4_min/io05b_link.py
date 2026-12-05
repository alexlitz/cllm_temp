"""Compile + link a C program for the 0.5B I/O build (docs/IO_05B.md).

compiler32 (the canonical c4 compiler) compiles ``user source + mode libc (+ stdlib if
used)``.  Then, on the instruction list:

* every syscall site (OPEN/READ/CLOS/PRTF = 30..33 with the following ADJ's argc folded in by
  ``abi.tag_syscalls``, GETCHAR = 64, PUTCHAR = 65) becomes ``JSR <target>``;
* neural targets: the C functions ``__lib_*`` of io05b_libc_neural.c (printf via a per-argc
  stub ``ENT 0; IMM argc; PSH; JSR __lib_printf; ADJ 1; LEV``); PRTF sites inside the libc
  (``__c4_prtf(c)``) stay raw (imm 0) = the output primitive; ``__raw_inreq`` calls are
  retargeted to the stub ``ENT 0; READ 0; LEV``;
* only the libc sections the program names are linked (``//@sec``);
* tool targets: per-(op, argc) stubs ``ENT 0; <op argc>; JSR __lib_tres; LEV`` (READ: copy the
  returned bytes into buf through ``__lib_tread``); getchar/putchar -> C wrappers that call
  read/printf, whose own sites are rewritten the same way.

The data segment (strings + globals, compiler32 layout at 0x10000) becomes the first rows of
the input section.  The constant 0x7E1DA7A0 in the libc is patched to the data length.
Stubs are appended after the program, so no existing address moves.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / 'hf_release/c4-vm-minflop',):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from c4vm_minflop import compiler32 as C32, abi as ABI   # noqa: E402

from . import isa                                         # noqa: E402
from . import autonomous_qwen05b_io as IO                 # noqa: E402

HERE = Path(__file__).resolve().parent
LIBC = {"neural": HERE / "io05b_libc_neural.c", "tool": HERE / "io05b_libc_tool.c"}
DLEN_MAGIC = 0x7E1DA7A0
GETCHAR, PUTCHAR = 64, 65
SYSCALLS = {isa.OPEN, isa.READ, isa.CLOS, isa.PRTF, GETCHAR, PUTCHAR}
I = isa.Instr


def _compile(src: str):
    if C32._source_calls_any(src, C32.STDLIB_SYMBOLS):
        src = src + "\n" + (Path(C32.__file__).parent / "stdlib" / "memory.c4").read_text()
    comp = C32.Compiler32()
    words, data = comp.compile(src)
    return words, list(data or []), comp


def libc_source(mode: str, user_src: str) -> str:
    """the libc sections the program can reach (core + one per I/O call it names)."""
    text = LIBC[mode].read_text()
    parts = text.split("//@sec ")
    head, secs = parts[0], {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1] for p in parts[1:]}
    want = ["core"] + [n for n in ("getchar", "putchar", "read", "open", "close", "printf")
                       if re.search(r"\b%s\s*\(" % n, user_src) and n in secs]
    # formats with flags / width / precision need the full printf; else the lite one
    if "printf" in want and "printf_lite" in secs and not re.search(r'%[-0-9.]', user_src):
        want[want.index("printf")] = "printf_lite"
    return head + "".join(secs[n] for n in want)


def _relative_libc(text: str, mode: str) -> str:
    """delivery-relative input (io05b_oracle.RELATIVE_DEFAULT, §12 of REBUILD_05B_V5_UNBOUNDED): the
    cursor rewinds to DLEN after every request, because each delivery replaces the previous one."""
    if mode == "neural":
        assert text.count("__raw_inreq();") >= 2
        return text.replace("__raw_inreq();", "__raw_inreq(); __io_cur = 0x7E1DA7A0;")
    old = "int __lib_tres() {\n    int r;\n"
    assert text.count(old) == 1
    return text.replace(old, old + "    __io_start(); __io_cur = 0x7E1DA7A0;\n")


def compile_io(user_src: str, mode: str = "neural", link_libc=None, argv=None, relative=None):
    """-> dict(code, data, input_tokens (data rows), symbols, sites).

    ``argv`` (list of bytes) or a ``main`` with parameters: the c4 compiler ABI's main(argc, argv).
    compiler32 places globals up to 0x10000 + 4*len(data), so the data rows are zero-padded to
    that length (the zeros ARE the globals' initial values), then the argv strings, then the
    word-aligned pointer array (argv[argc] = 0).  code[0] (JSR main) becomes JMP to an appended
    start stub ``IMM argc; PSH; IMM argv; PSH; JSR main; ADJ 2; HALT``.  No address moves."""
    assert mode in IO.MODES
    uses_io = link_libc if link_libc is not None else bool(re.search(
        r"\b(printf|getchar|putchar|read|open|close)\s*\(", user_src))
    if relative is None:
        from . import io05b_oracle as _O
        relative = _O.RELATIVE_DEFAULT
    lib = libc_source(mode, user_src) if uses_io else ""
    if uses_io and relative:
        lib = _relative_libc(lib, mode)
    src = user_src + ("\n" + lib if uses_io else "")
    words, data, comp = _compile(src)
    main_params = comp.function_param_counts.get('main', 0)
    if argv is None and main_params:
        argv = [b"prog"]
    argv_ptr = None
    if argv is not None:
        data = list(data) + [0] * (3 * len(data) + 4)          # cover every global slot
        ptrs = []
        for a_ in argv:
            ptrs.append(0x10000 + len(data))
            data += list(a_) + [0]
        while len(data) % 4:
            data.append(0)
        argv_ptr = 0x10000 + len(data)
        for p_ in ptrs + [0]:
            data += [(p_ >> (8 * j)) & 255 for j in range(4)]
    n = len(words)
    code = ABI.tag_syscalls([int(w) & 255 for w in words], [int(w) >> 8 for w in words], n)
    code = [I(i.op, i.imm) for i in code]
    sym = {k: s.value for k, s in comp.symbols.items() if s.sclass == 'Fun'}
    sites = []
    lib_start = min((v for k, v in sym.items() if k.startswith("__") and k in comp.symbols
                     and k not in C32.STDLIB_SYMBOLS), default=n)
    for idx, ins in enumerate(code):
        if mode == "neural" and ins.op == isa.PRTF and idx >= lib_start:
            code[idx] = I(isa.PRTF, 0)          # the libc's __c4_prtf: the raw output primitive
            continue
        if ins.op in SYSCALLS:
            argc = {GETCHAR: 0, PUTCHAR: 1}.get(ins.op, ins.imm)
            sites.append((idx, ins.op, argc))
    if sites and not uses_io:
        raise ValueError("syscall sites without libc")
    stubs: Dict[tuple, int] = {}

    def stub(key, body):
        if key not in stubs:
            stubs[key] = len(code)
            code.extend(body)
        return stubs[key]

    if uses_io:
        for idx, op, argc in sites:
            if mode == "neural":
                if op == isa.PRTF:
                    t = stub(("printf", argc), [I(isa.ENT, 0), I(isa.IMM, argc), I(isa.PSH, 0),
                                                 I(isa.JSR, sym["__lib_printf"]), I(isa.ADJ, 1), I(isa.LEV, 0)])
                else:
                    name, want = {isa.READ: ("__lib_read", 3), isa.OPEN: ("__lib_open", 2),
                                  isa.CLOS: ("__lib_close", 1), GETCHAR: ("__lib_getchar", 0),
                                  PUTCHAR: ("__lib_putchar", 1)}[op]
                    assert argc == want, (isa.NAMES.get(op, op), argc)
                    t = sym[name]
            else:
                if op in (GETCHAR, PUTCHAR):
                    t = sym["__lib_tgetchar" if op == GETCHAR else "__lib_tputchar"]
                else:
                    tail = ([I(isa.LEA, argc), I(isa.LI, 0), I(isa.PSH, 0), I(isa.JSR, sym["__lib_tread"]),
                             I(isa.ADJ, 1)] if op == isa.READ else [I(isa.JSR, sym["__lib_tres"])])
                    t = stub(("tool", op, argc), [I(isa.ENT, 0), I(op, argc)] + tail + [I(isa.LEV, 0)])
            code[idx] = I(isa.JSR, t)
        if mode == "neural":
            raw = {sym["__raw_inreq"]: stub("raw_inreq", [I(isa.ENT, 0), I(isa.READ, 0), I(isa.LEV, 0)])}
            for idx in range(n):
                if code[idx].op == isa.JSR and code[idx].imm in raw:
                    code[idx] = I(isa.JSR, raw[code[idx].imm])
        hits = [k for k in range(n) if code[k].op == isa.IMM and code[k].imm == DLEN_MAGIC]
        assert len(hits) == 1 or (relative and len(hits) >= 1), hits
        for h_ in hits:
            code[h_] = I(isa.IMM, len(data))
    if argv is not None:
        assert code[0].op == isa.JSR and code[0].imm == sym["main"]
        start = len(code)
        code += [I(isa.IMM, len(argv)), I(isa.PSH, 0), I(isa.IMM, argv_ptr), I(isa.PSH, 0),
                 I(isa.JSR, sym["main"]), I(isa.ADJ, 2), I(isa.HALT, 0)]
        code[0] = I(isa.JMP, start)
    return dict(argv=argv, argv_ptr=argv_ptr, code=code, data=data, input_tokens=IO.data_tokens(data), symbols=sym,
                sites=sites, stubs={str(k): v for k, v in stubs.items()}, uses_io=uses_io, relative=bool(relative))


def stdin_tokens(stdin: bytes, eof: bool = True) -> List[int]:
    """a neural stdin block: the bytes then T_IEOF (eof) or T_IE (more may follow)."""
    return [IO.T_IS(b) for b in stdin] + [IO.T_IEOF if eof else IO.T_IE]
