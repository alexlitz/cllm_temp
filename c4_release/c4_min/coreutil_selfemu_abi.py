#!/usr/bin/env python3
r"""coreutil_selfemu_abi.py — the PUTCHAR/GETCHAR OS-boundary bridge that lets the
coreutils (compiled by ``compiler32``, which lowers ``putchar``/``getchar`` to the
direct syscall opcodes 65 / 64) run on the CANONICAL self-emulation runtime
(``draft_pf_program`` + ``verify_blocks`` — generic-runtime-v2).

WHY THIS EXISTS (honest)
========================
The c4_min MODEL ISA services I/O ONLY through the blogspec §Tool-Use boundary
opcodes OPEN/READ/CLOS/PRTF (30-33) — the transformer never *decodes* an I/O op;
the driver services it via the TOOL_CALL runner (``fio.runner``), exactly like
JSR/SI/SC.  Doom's C uses ``printf`` (PRTF), so it runs out of the box.  The 10
coreutils instead use ``putchar``/``getchar``, which ``compiler32`` emits as the
direct opcodes 65 / 64 — OUTSIDE the model's opcode band, so ``draft_pf_program``
raises ``NotImplementedError`` on them.

This bridge does NOT re-author the utils and does NOT touch the model weights.  It
only GROWS the driver's OS-boundary syscall set by two, servicing PUTCHAR/GETCHAR
through the SAME ``fio.runner.stdout`` / neural input-KV channel PRTF/READ already
use.  The genuine transformer still computes EVERY ALU/cmp/branch/PSH/LI/SI/LC op
byte-exact (that is what ``verify_blocks(all_matched)`` proves); the driver merely
moves the already-computed output byte to stdout and feeds the input byte back — the
computation/outside-world boundary the blogspec explicitly carves out for the driver.

CALLING CONVENTION (compiler32, matches the compiler-ABI dispatcher)
====================================================================
  putchar(c):  ``PSH c ; PUTCHAR ; ADJ 4``  — the char rides the stack top at SP;
               the syscall does NOT pop (the following ADJ reclaims it).  Returns
               the written char in AX (C ``putchar`` returns the char).
  getchar():   ``GETCHAR``                   — no args, no ADJ.  Returns the next
               stdin byte in AX, or -1 (0xFFFFFFFF) at EOF.

Install once with :func:`install_coreutil_selfemu_abi` (after
``install_compiler_abi_file_dispatcher`` so PRTF/OPEN/READ/CLOS still work).
"""
from __future__ import annotations

from c4_min import isa as _ISA
from c4_min import nibble_filesys as _FS

PUTCHAR = 65
GETCHAR = 64


_INSTALLED = {"compiler_abi": False, "selfemu": False}


def install_compiler_abi_file_dispatcher():
    """Vendored copy of the doom-path ``run_c4_min.install_compiler_abi_file_dispatcher``
    (so this runs with NO dependency on the c4_doom sibling repo).

    The c4 compiler uses the classic c4 syscall ABI: push every arg, execute the
    syscall, then ``ADJ argc`` to clean the stack.  c4_min's default dispatcher uses
    the hand-authored tool-call ABI (READ/PRTF consume only what they need).  This
    dispatcher reads the compiler stack layout WITHOUT consuming it (``tag_compiler
    _syscalls`` carries the following ADJ's argc in the syscall ``imm``), leaving the
    ADJ to do the cleanup.  Idempotent (guarded so repeated calls don't stack)."""
    FS = _FS
    if _INSTALLED["compiler_abi"]:
        return FS
    _INSTALLED["compiler_abi"] = True
    old_dispatch = FS.dispatch_file_op_driver

    def compiler_abi_dispatch(op, ax, imm, cur_sp, store_log, fio,
                              data_seg=None, slot=4):
        argc = int(imm or 0)
        if argc <= 0:
            return old_dispatch(op, ax, imm, cur_sp, store_log, fio,
                                data_seg=data_seg, slot=slot)
        mem = FS.StoreLogMem(store_log, data_seg)

        def arg(index: int) -> int:
            # Compiler call order is arg0..argN-1, but the stack top is argN-1.
            return mem.load_int(cur_sp + slot * (argc - 1 - index), 4)

        if op == FS.isa.OPEN:
            name_ptr = arg(0)
            flags = arg(1) if argc > 1 else 0
            call = FS.ToolCall(fio._new_id(), FS.TOOL_TYPE[op], {
                "path": FS.read_cstring(mem, name_ptr), "name_ptr": name_ptr,
                "flags": flags})
        elif op == FS.isa.READ:
            fd = arg(0)
            buf = arg(1) if argc > 1 else 0
            n = arg(2) if argc > 2 else ax
            call = FS.ToolCall(fio._new_id(), FS.TOOL_TYPE[op],
                               {"fd": fd, "buf": buf, "n": n})
        elif op == FS.isa.CLOS:
            fd = arg(0) if argc else ax
            call = FS.ToolCall(fio._new_id(), FS.TOOL_TYPE[op], {"fd": fd})
        elif op == FS.isa.PRTF:
            fmt_ptr = arg(0)
            args = [arg(i) for i in range(1, argc)]
            strings = {str(a): FS.read_cstring(mem, a) for a in args}
            call = FS.ToolCall(fio._new_id(), FS.TOOL_TYPE[op], {
                "fmt": FS.read_cstring(mem, fmt_ptr), "fmt_ptr": fmt_ptr,
                "args": args, "strings": strings})
        else:
            return old_dispatch(op, ax, imm, cur_sp, store_log, fio,
                                data_seg=data_seg, slot=slot)
        fio.calls.append(call)
        response = fio.runner.handle(call)
        new_ax = fio.runner.apply(call, response, mem)
        # Compiler ABI: syscall does not pop; the following ADJ cleans up.
        return new_ax, cur_sp, list(mem.pending)

    FS.dispatch_file_op_driver = compiler_abi_dispatch
    return FS


def install_coreutil_selfemu_abi():
    """Register PUTCHAR/GETCHAR as driver-serviced OS-boundary opcodes on the
    pure-forward driver + the block verifier.  Idempotent.  Returns the ``_FS``
    module (like ``install_compiler_abi_file_dispatcher``)."""
    if _INSTALLED["selfemu"]:
        return _FS
    _INSTALLED["selfemu"] = True
    # 1) Teach the ISA name table so drafted frames / stats can print the op names
    #    (``isa.NAMES.get(op, op)`` already falls back, so this is cosmetic-but-nice
    #    and lets any op-name filter recognise them).
    _ISA.NAMES.setdefault(PUTCHAR, "PUTCHAR")
    _ISA.NAMES.setdefault(GETCHAR, "GETCHAR")

    # 2) Add them to FILE_OPCODES so ``draft_pf_program`` routes them through the
    #    driver's file-op branch (``op in _FS.FILE_OPCODES`` -> dispatch, mark the
    #    row is_file, so verify_blocks does NOT check the model's registers there —
    #    the driver owns the outside-world effect, identical to PRTF/READ).
    _FS.FILE_OPCODES = frozenset(_FS.FILE_OPCODES | {PUTCHAR, GETCHAR})

    # 3) Wrap the CURRENT dispatcher (the compiler-ABI PRTF/OPEN/READ/CLOS one) so
    #    PUTCHAR/GETCHAR are serviced and everything else delegates unchanged.
    prev = _FS.dispatch_file_op_driver

    def selfemu_dispatch(op, ax, imm, cur_sp, store_log, fio,
                         data_seg=None, slot=4):
        if op == PUTCHAR:
            # char arg rides the stack top (SP); read it off the SAME KV store log
            # the model attends to.  Emit the byte to stdout via the runner.
            mem = _FS.StoreLogMem(store_log, data_seg)
            ch = mem.load_int(cur_sp, 4) & 0xFF
            fio.runner.stdout.append(ch)
            # C putchar returns the char written; the syscall does NOT pop (ADJ
            # follows).  No memory writes re-enter the stream.
            return ch, cur_sp, []
        if op == GETCHAR:
            # one stdin byte via the neural input-KV runner (the §Printing-and-
            # Reading-Input channel).  EOF -> -1 (0xFFFFFFFF), matching C.
            chunk = fio.runner.stdin.read(1)
            if not chunk:
                return 0xFFFFFFFF, cur_sp, []
            return int(chunk[0]) & 0xFF, cur_sp, []
        return prev(op, ax, imm, cur_sp, store_log, fio,
                    data_seg=data_seg, slot=slot)

    _FS.dispatch_file_op_driver = selfemu_dispatch
    return _FS
