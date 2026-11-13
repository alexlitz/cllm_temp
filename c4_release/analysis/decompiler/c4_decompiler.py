#!/usr/bin/env python3
r"""c4_decompiler.py — the PROGRAM DECOMPILER: c4 bytecode -> readable C source.

The inverse of ``src/compiler32.py`` (``compile_c``).  Deterministic three-phase
design (no search, no backtracking — linear in program size):

  PHASE 1  SIMULATE.  Every basic block is run through an abstract STACK MACHINE
  that mirrors the c4 datapath exactly (PSH = push a copy of AX; a binop pops
  its lhs; SI/SC pops the store address; JSR+ADJ pops argc args).  Stack slots
  hold C EXPRESSION TEXTS, so the simulation is at the same time the expression
  reconstruction: every value the machine computes becomes a parenthesized C
  subexpression.  Per block we record: the statements (assignments flushed when
  the abstract stack is empty and a new statement starts), the final abstract
  stack, the final AX expression, and the terminating branch.

  PHASE 2  FOLD expression-level branches (``&&`` / ``||`` / ``?:``).  A branch
  whose fall-through region is statement-free and expression-valued is a
  short-circuit/ternary site, not an if: it is folded (innermost span first)
  into a single expression ``(c && r)``, ``(c ? a : b)`` and installed as the
  ENTRY AX of the join block.

  PHASE 3  STRUCTURE statements.  Back-edges are ``while`` loops (loop heads
  precomputed from backward branch targets); remaining statement-level BZ are
  if/if-else (else detected by the forward JMP before the BZ target); LEV/EXIT
  is return.  Functions: JSR targets = ENT entries, argc from the callers' ADJ,
  locals from the ENT imm, leaf-main (compiler-stripped startup) handled.

TYPES ARE ERASED to int/char with EXPLICIT CASTS on every deref
(``*(int*)(e)`` / ``*(char*)(e)``), so the emitted C recompiles through
compiler32 with identical semantics WITHOUT type inference.  Array indexing is
recovered as pointer arithmetic (``a[i]`` on int* lowers to ``a + i*4`` — the
same ADD the compiler emits), pointer scaling folds are recovered literally.

Lvalue recovery: the compiler's ASSIGN replaces the lhs load (LI/LC) with PSH,
so ``LEA v; PSH; rhs; SI`` (var), ``IMM gaddr; PSH; rhs; SI`` (global) and
``e; PSH; rhs; SI`` (deref ``*(T*)(e) = rhs``) are disambiguated by the KIND
of the pushed address node.

Known limitations (docs/DECOMPILER.md):
  * only the c4 subset exists on either side (no for/do/switch/break/continue).
  * names synthesized (v1.., p0.., fN by entry pc); globals gN by address.
  * data-segment ABSOLUTE addresses change on recompile; programs doing pointer
    arithmetic ACROSS distinct globals would not round-trip behaviorally.
  * a global that is only ever WRITTEN (never LI-read) is invisible to the
    globals scan and its store is emitted as a raw deref (still correct).

W-Dec fixes (2026-11-13, INTERP_TRANSPILE_PROOF R1..R5 close-out):
  * FOLD composition on SHARED joins: ``A && (x || y)`` and nested ``?:``
    whose inner fold's join IS the outer branch's target (flat convergence)
    now compose — ``_region_expr`` returns the join's SEEDED entry value when
    the region's folded chain lands exactly on the region end (join_seed).
  * ternary then-arm recovery when the arm and its terminating JMP share one
    basic block (every plain-arm ``c ? a : b`` shape — the arm used to be
    dropped and the join emitted ``<ax?>`` / ``?``).
  * ``_region_expr`` accepts the INHERITED pending stack (an assignment
    target or printf argument pushed before the whole short-circuit
    expression) instead of demanding an empty stack-out.
  * SI/SC store VALUES that are data-segment addresses render as string
    literals (``g = "hey"``) so global string pointers stay position-
    independent across the recompiled data layout.
"""
from __future__ import annotations

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_REPO, os.path.join(_REPO, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.compiler32 import Op, WORD  # noqa: E402

DATA_BASE = 0x10000
FRAME_BASE = 2 * WORD
JMP, JSR, BZ, BNZ = int(Op.JMP), int(Op.JSR), int(Op.BZ), int(Op.BNZ)
ENT, ADJ, LEV, LI, LC, SI, SC, PSH, IMM, LEA, EXIT = (
    int(Op.ENT), int(Op.ADJ), int(Op.LEV), int(Op.LI), int(Op.LC), int(Op.SI),
    int(Op.SC), int(Op.PSH), int(Op.IMM), int(Op.LEA), int(Op.EXIT))
BRANCH_OPS = {JMP, JSR, BZ, BNZ}
SYSCALL_OPS = {int(Op.OPEN): "open", int(Op.READ): "read", int(Op.CLOS): "close",
               int(Op.PRTF): "printf", int(Op.EXIT): "exit",
               int(Op.MALC): "malloc", int(Op.FREE): "free",
               int(Op.MSET): "memset", int(Op.MCMP): "memcmp",
               int(Op.GETCHAR): "getchar", int(Op.PUTCHAR): "putchar"}
_BIN = {int(Op.OR): "|", int(Op.XOR): "^", int(Op.AND): "&",
        int(Op.EQ): "==", int(Op.NE): "!=", int(Op.LT): "<", int(Op.GT): ">",
        int(Op.LE): "<=", int(Op.GE): ">=", int(Op.SHL): "<<", int(Op.SHR): ">>",
        int(Op.ADD): "+", int(Op.SUB): "-", int(Op.MUL): "*",
        int(Op.DIV): "/", int(Op.MOD): "%"}
STRIPE = {int(Op.SI), int(Op.SC)}
ADDOP = int(Op.ADD)
PRTFOP = int(Op.PRTF)

# node kinds
ADDR, GADDR, VAL, CONST = "addr", "gaddr", "val", "const"


def _c_escape(bs: bytes) -> str:
    out = []
    for b in bs:
        c = chr(b)
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        elif c == "\r":
            out.append("\\r")
        elif 32 <= b < 127:
            out.append(c)
        else:
            out.append(f"\\{b}")
    return "".join(out)


class Block:
    __slots__ = ("start", "end", "kind", "target", "stmts", "stack_out",
                 "ax_out", "ax_in", "stack_in", "has_ret", "folded", "fold_next", "fjoin", "propagated",
                 "join_seed")

    def __init__(self, start):
        self.start = start
        self.end = None
        self.kind = None          # 'bz','bnz','jmp','ret','fall'
        self.target = None
        self.stmts = []
        self.stack_out = []
        self.ax_out = None
        self.ax_in = None         # folded entry AX (phase 2)
        self.stack_in = None      # inherited entry stack (phase 2 && / ||)
        self.has_ret = False
        self.folded = False       # branch consumed by an expression fold
        self.fold_next = None     # emit resumes here (the join)
        self.fjoin = False        # this block IS a fold's join (seeded)
        self.propagated = False   # fall-state handed to the next block
        self.join_seed = None     # last value tuple seeded INTO this join
                                 # (persists after _sim_entry consumes ax_in;
                                 # the value a folded chain delivers here)


class C4Decompiler:
    def __init__(self, ops, imms, data_bytes=b"", main_argc=0, data_top=None):
        self.ops = list(ops)
        self.imms = list(imms)
        self.n = len(ops)
        self.data = bytes(data_bytes)
        self.data_top = data_top if data_top is not None else DATA_BASE + len(self.data)
        self.main_addr = None
        self.body_start = 0
        if self.n >= 2 and self.ops[0] == JSR and self.ops[1] == EXIT:
            self.main_addr = self.imms[0]
            self.body_start = 3 if (self.n > 2 and self.ops[2] == int(Op.NOP)) else 2
        self.funcs = {}
        for i in range(self.body_start, self.n):
            if self.ops[i] == ENT:
                self.funcs[i] = {"name": f"f{i}"}
        if self.main_addr is not None and self.main_addr not in self.funcs:
            self.funcs[self.main_addr] = {"name": "main", "leaf": True}
        if self.main_addr is not None:
            self.funcs[self.main_addr]["name"] = "main"
        self.argc = {e: 0 for e in self.funcs}
        for i in range(self.body_start, self.n):
            if self.ops[i] == JSR and i + 1 < self.n and self.ops[i + 1] == ADJ:
                t = self.imms[i]
                if t in self.argc:
                    self.argc[t] = max(self.argc[t], self.imms[i + 1] // WORD)
        if self.main_addr is not None and main_argc:
            self.argc[self.main_addr] = max(self.argc[self.main_addr], 2)
        entries = sorted(self.funcs)
        self.ends = {e: (entries[k + 1] if k + 1 < len(entries) else self.n)
                     for k, e in enumerate(entries)}
        self.loop_heads = {self.imms[i] for i in range(self.body_start, self.n)
                           if self.ops[i] in (JMP, BZ, BNZ) and self.imms[i] <= i}
        self.slot_char = {}          # (func_entry, slot_off) -> char?
        for fe in self.funcs:
            b0 = fe + 1 if self.op_at(fe) == ENT else fe
            for i in range(b0, self.ends[fe]):
                if self.ops[i] == LEA and i + 1 < self.n and \
                   self.ops[i + 1] in (LC, SC):
                    self.slot_char[(fe, self.imms[i])] = True
        self.globals = {}          # filled by _detect_globals (simulation-based)
        self.strings = {}
        self._strptr_globals = set()   # globals read through char derefs /
                                       # string args (filled by _analyze)
        self._analyzed = False
        self.numeric_vals = set()   # CONST values used as arithmetic operands
        self.argc_f = 0
        self._main_params = []
        self.stats = {"blocks": 0, "folds": 0}

    # ------------- helpers ------------- #
    def cstring_at(self, addr):
        if not (DATA_BASE <= addr < self.data_top):
            return None
        off = addr - DATA_BASE
        if off >= len(self.data):
            return None
        end = self.data.find(b"\x00", off)
        if end < 0:
            end = len(self.data)
        s = self.data[off:end]
        return s if s else b""

    def slot_name(self, off):
        if off > 0:
            i = self.argc_f - 1 - (off - FRAME_BASE) // WORD
            if self._main_params and i < len(self._main_params):
                return self._main_params[i]
            return f"p{i}"
        return f"v{-off // WORD}"

    def op_at(self, pc):
        return self.ops[pc] if 0 <= pc < self.n else None

    # ------------------------------------------------------------------ #
    # PHASE 1: block discovery + abstract-stack simulation
    # ------------------------------------------------------------------ #
    def build_function(self, entry, rebuild=False):
        self.argc_f = self.argc.get(entry, 0)
        body_start = entry + 1 if self.op_at(entry) == ENT else entry
        end = self.ends[entry]
        # block starts: body_start, branch targets, instrs after branches
        starts = {body_start}
        for i in range(body_start, end):
            if self.ops[i] in (JMP, BZ, BNZ):
                t = self.imms[i]
                if body_start <= t < end:
                    starts.add(t)
                if i + 1 < end:
                    starts.add(i + 1)
        blocks = {}
        order = sorted(starts)
        for k, s in enumerate(order):
            b = Block(s)
            b.end = order[k + 1] if k + 1 < len(order) else end
            blocks[s] = b
        self.stats["blocks"] += len(blocks)
        self._blocks = blocks
        self._fbody = (body_start, end)
        for s in order:
            self._sim_loop(blocks[s], [], blocks[s].ax_in, [], s)
        self._seed_branch_targets(order)
        self._fold_all(order)
        self._propagate(order)
        self._seed_branch_targets(order)
        self._fold_all(order)
        self._propagate(order)
        return blocks, body_start, end

    def _seed_branch_targets(self, order):
        """Seed the entry STACK of single-predecessor branch targets.  The
        abstract per-block simulation starts every block with an empty stack,
        but on the real machine a short-circuit's arm blocks (branch targets
        INSIDE a pending-stack region — a printf argument or assignment target
        pushed before the whole expression) run with that stack live.  A block
        whose ONLY predecessor is one branch/fall edge inherits that edge's
        exit stack (ambiguous merges and fold-owned joins are left to the fold
        machinery).  Forward edges cascade because `order` is pc-sorted."""
        preds_map = {s: [] for s in order}
        for s2 in order:
            bb = self._blocks[s2]
            if bb.folded:
                continue
            if bb.kind == "jmp":
                if bb.target in preds_map:
                    preds_map[bb.target].append(bb)
            elif bb.kind in ("bz", "bnz"):
                if bb.target in preds_map:
                    preds_map[bb.target].append(bb)
                if bb.end in preds_map:
                    preds_map[bb.end].append(bb)
            elif bb.kind == "fall" and not bb.propagated:
                if bb.end in preds_map:
                    preds_map[bb.end].append(bb)
        for s in order:
            b = self._blocks[s]
            if b.fjoin or b.folded:
                continue
            preds = preds_map.get(s, [])
            if len(preds) != 1:
                continue
            p = preds[0]
            if s <= p.start:
                continue          # back edge: loop-entry state may differ
            if p.stack_out and [t[0] for t in b.stack_out or []] != \
                    [t[0] for t in p.stack_out]:
                b.stack_in = list(p.stack_out)
                self._sim_entry(b)

    def _propagate(self, order):
        """Fall-through state propagation: a block whose predecessor falls
        into it (and has no explicit folded entry) inherits the pred's exit
        (stack, AX).  Needed when a branch TARGET splits a block mid-statement
        (e.g. ``a && b`` joins that are themselves branch targets)."""
        for s in order:
            b = self._blocks[s]
            if b.fjoin or b.folded:
                continue
            p = None
            branch_pred = False
            for s2 in order:
                bb = self._blocks[s2]
                if bb.end == s and bb.kind == "fall" and not bb.folded:
                    p = bb
                if bb.kind in ("bz", "bnz", "jmp") and bb.target == s:
                    branch_pred = True
            if branch_pred:
                continue      # the join's value comes from the fold machinery
            if p is not None and (p.ax_out is not None or p.stack_out):
                b.ax_in = p.ax_out
                b.stack_in = list(p.stack_out)
                self._sim_entry(b)
                p.propagated = True   # pred's trailing AX now lives in b

    def _lit(self, node, force=False):
        """Render a node as a string literal if it is a data-range constant
        with a C-string (pointer-USE sites only) and NOT a value that is also
        used as an arithmetic operand somewhere (that makes it an integer —
        e.g. ``malloc(65536)`` colliding with the first string's address)."""
        if node is not None and node[1] == CONST and node[2] is not None \
                and node[2] in self.strings:
            return f'"{_c_escape(self.strings[node[2]])}"'
        return node[0] if node else "?"

    def _global_name(self, addr):
        if addr not in self.globals:
            self._new_globals.add(addr)
            self.globals[addr] = f"g{len(self.globals)}"
        return self.globals[addr]

    def _analyze(self):
        """One simulation pass over every function to (a) register globals
        (LI word-reads + SI/SC store addresses of data-range constants) and
        (b) collect string literals (data-range IMMs with a printable
        C-string that are NOT globals).  Runs once, before any emission."""
        if self._analyzed:
            return
        self._analyzed = True
        self._new_globals = set()
        for e in sorted(self.funcs):
            self.build_function(e)
        # strings: any data-range IMM, not a global, with a nonempty
        # printable cstring
        for i in range(self.body_start, self.n):
            if self.ops[i] == IMM:
                a = self.imms[i]
                if a in self.globals or not (DATA_BASE <= a < self.data_top):
                    continue
                s = self.cstring_at(a)
                if s and all(32 <= c < 127 or c in (9, 10, 13) for c in s):
                    self.strings[a] = s
        self._strptr_globals = self._scan_string_ptr_globals()
        # re-simulate everything once globals/strings are final
        for e in sorted(self.funcs):
            self.build_function(e, rebuild=True)

    # ------------- string-pointer global discrimination ------------- #
    _GLOBAL_CAP = 0x100000       # data pool + globals region; heap is above

    def _scan_minipass(self, si_addrs=None):
        """Linear per-function mini-simulation.  si_addrs=None: collect the
        CONST addresses SI/SC stores pop (pass A).  Else: track which of
        those globals' LOADED values flow into a char deref (LC) or a
        syscall string argument (pass B -> string-pointer globals)."""
        strptr = set()
        for fe in sorted(self.funcs):
            b0 = fe + 1 if self.op_at(fe) == ENT else fe
            stack, ax = [], None
            for i in range(b0, self.ends[fe]):
                op, imm = self.ops[i], self.imms[i]
                if op == IMM:
                    ax = imm if DATA_BASE <= imm < self._GLOBAL_CAP else ("v",)
                elif op == LEA:
                    ax = ("v",)      # &local (LEA;LI is a local read)
                elif op == PSH:
                    stack.append(ax)
                    ax = None
                elif op == LI:
                    ax = ("g", ax) if si_addrs is not None and \
                        isinstance(ax, int) and ax in si_addrs else ("v",)
                elif op == LC:
                    if isinstance(ax, tuple) and ax[0] == "g":
                        strptr.add(ax[1])
                    ax = ("v",)
                elif op == ADDOP:
                    ln = stack.pop() if stack else ("v",)
                    if isinstance(ax, tuple) and ax[0] == "g":
                        pass                      # ptr + int keeps the tag
                    elif isinstance(ln, tuple) and ln[0] == "g":
                        ax = ln
                    else:
                        ax = ("v",)
                elif op in _BIN:
                    if stack:
                        stack.pop()
                    ax = ("v",)
                elif op in STRIPE:
                    a = stack.pop() if stack else ("v",)
                    if si_addrs is None and isinstance(a, int):
                        strptr.add(a)             # pass A: a store target
                    ax = ("v",)
                elif op == JSR:
                    k = 0
                    if self.op_at(i + 1) == ADJ:
                        k = self.imms[i + 1] // WORD
                    if k:
                        del stack[len(stack) - k:]
                    ax = ("v",)
                elif op in SYSCALL_OPS and not (op == EXIT and
                                                self.op_at(i + 1) != ADJ):
                    k = 0
                    if self.op_at(i + 1) == ADJ:
                        k = self.imms[i + 1] // WORD
                    args = stack[len(stack) - k:] if k else []
                    if k:
                        del stack[len(stack) - k:]
                    for a in args:
                        if isinstance(a, tuple) and a[0] == "g":
                            strptr.add(a[1])     # string-argument use
                    ax = ("v",)
                elif op in BRANCH_OPS or op == LEV:
                    stack, ax = [], None
        return strptr

    def _scan_string_ptr_globals(self):
        """Globals whose stored value is READ as a string (char deref or a
        syscall string argument) — the ``char *gs = "hey"`` shape.  ONLY
        these get a stored data-segment address re-emitted as a string
        literal; the same numeric value stored into a global used as an
        INTEGER base (e.g. the selfhost compiler's DATA_BASE = 65536, which
        aliases its first string literal) stays numeric."""
        si_addrs = self._scan_minipass(None)
        if not si_addrs:
            return set()
        return self._scan_minipass(si_addrs)

    def _sim_loop(self, b, stack, ax, stmts, pc):
        while pc < b.end:
            op = self.ops[pc]
            imm = self.imms[pc]
            _starts_stmt = op in (IMM, LEA, JSR) or \
                (op in SYSCALL_OPS and not (op == EXIT and self.op_at(pc + 1) != ADJ))
            if _starts_stmt:
                if not stack and ax is not None:
                    # a new statement starts and would overwrite AX: flush
                    stmts.append(self._stmt_text(ax))
                    ax = None
            if op == IMM:
                ax = self._imm_node(imm)
                pc += 1
            elif op == LEA:
                nxt = self.op_at(pc + 1)
                name = self.slot_name(imm)
                if nxt in (LI, LC):
                    ax = (name, VAL, None)
                    pc += 2
                else:
                    ax = (f"&{name}", ADDR, None)
                    pc += 1
            elif op == PSH:
                stack.append(ax if ax is not None else ("<ax?>", VAL, None))
                pc += 1
            elif op == LI:
                if ax is not None and ax[1] == CONST and \
                        DATA_BASE <= ax[2] < self.data_top and ax[2] % WORD == 0:
                    ax = (self._global_name(ax[2]), VAL, None)  # global word read
                else:
                    ax = (f"(*(int*)({ax[0] if ax else '?'}))", VAL, None)
                pc += 1
            elif op == LC:
                ax = (f"(*(char*)({self._lit(ax)}))", VAL, None)
                pc += 1
            elif op in _BIN:
                ln = stack.pop() if stack else None
                if op != ADDOP:
                    # arithmetic/bitwise operand use: a data-range constant
                    # used HERE is an integer (e.g. ``rem * 65536``), never a
                    # string literal
                    for n in (ln, ax):
                        if n is not None and n[1] == CONST and n[2] is not None:
                            self.numeric_vals.add(n[2])
                lt = self._lit(ln) if op == ADDOP else (ln[0] if ln else "?")
                ax = (f"({lt} {_BIN[op]} {ax[0] if ax else '?'})", VAL, None)
                pc += 1
            elif op in STRIPE:
                addr = stack.pop() if stack else ("?", VAL, None)
                if addr[1] == CONST and addr[2] is not None and \
                        DATA_BASE <= addr[2] < self.data_top and addr[2] % WORD == 0:
                    addr = (self._global_name(addr[2]), GADDR, addr[2])
                # a data-segment address stored AS A VALUE into a global the
                # program READS as a string (char *gs = "hey") renders as the
                # literal so the recompiled unit uses its own consistent
                # layout; the same value into an integer-use global (e.g. a
                # DATA_BASE constant aliasing a string) stays numeric
                val = self._lit(ax) if (
                    addr[1] == CONST and addr[2] in self._strptr_globals
                    and ax is not None and ax[1] == CONST
                    and ax[2] in self.strings) else (ax[0] if ax else "?")
                ax = (self._assign_text(addr, val, op), VAL, None)
                pc += 1
            elif op == JSR:
                argc = 0
                if self.op_at(pc + 1) == ADJ:
                    argc = self.imms[pc + 1] // WORD
                    pc += 1
                args = [self._lit(t) for t in stack[len(stack) - argc:]] if argc else []
                del stack[len(stack) - argc:]
                name = self.funcs.get(imm, {}).get("name", f"f{imm}")
                ax = (f"{name}({', '.join(args)})", VAL, None)
                pc += 1
            elif op in SYSCALL_OPS and not (op == EXIT and
                                             self.op_at(pc + 1) != ADJ):
                argc = 0
                if self.op_at(pc + 1) == ADJ:
                    argc = self.imms[pc + 1] // WORD
                    pc += 1
                aa = stack[len(stack) - argc:] if argc else []
                del stack[len(stack) - argc:]
                args = []
                for k, t in enumerate(aa):
                    if op == PRTFOP and k == 0:
                        args.append(self._lit(t, force=True))
                    else:
                        args.append(self._lit(t))
                ax = (f"{SYSCALL_OPS[op]}({', '.join(args)})", VAL, None)
                pc += 1
            elif op in (BZ, BNZ):
                b.kind = "bz" if op == BZ else "bnz"
                b.target = imm
                b.stmts = stmts
                b.stack_out = stack
                b.ax_out = ax
                return
            elif op == JMP:
                b.kind = "jmp"
                b.target = imm
                if not stack and ax is not None:
                    stmts.append(f"{ax[0]};")   # trailing expr-stmt (loop tail)
                    ax = None
                b.stmts = stmts
                b.stack_out = stack
                b.ax_out = ax
                return
            elif op in (LEV, EXIT):
                stmts.append(f"return {ax[0]};" if ax else "return;")
                b.has_ret = True
                b.kind = "ret"
                b.stmts = stmts
                b.stack_out = []
                b.ax_out = None
                return
            else:
                stmts.append(f"/* @@@ op {op} @{pc} */")
                pc += 1
        b.kind = "fall"
        b.stmts = stmts
        b.stack_out = stack
        b.ax_out = ax

    def _imm_node(self, v):
        # numeric text ALWAYS; a data-segment constant is rendered as a string
        # LITERAL only at pointer-use sites (see _lit helper) — the bare value
        # could equally be a source constant (e.g. ``rem * 65536``)
        return (str(v), CONST, v)

    def _assign_text(self, addr, val, store_op):
        cast = "char" if store_op == SC else "int"
        t, k = addr[0], addr[1]
        if k == ADDR:
            return f"({t[1:]} = {val})"
        if k == GADDR:
            return f"({t} = {val})"
        return f"(*({cast}*)({t}) = {val})"

    def _stmt_text(self, ax):
        t = ax[0]
        if t.startswith("(") and t.endswith(")"):
            t = t[1:-1]
        return f"{t};"

    # ------------------------------------------------------------------ #
    # PHASE 2: fold expression-level branches (&& / || / ?:)
    # ------------------------------------------------------------------ #
    def _fold_all(self, order):
        for _pass in range(8):
            n_folds = self.stats["folds"]
            self._fold_pass(order)
            if self.stats["folds"] == n_folds:
                break
        # UNDO statement-level folds: if the join merely flushed the folded
        # expr as its first statement, prefer an `if` (same bytecode, more
        # readable).  Re-simulate the join RAW.  A join can be seeded by
        # SEVERAL composed folds (flat &&/||/?: convergence — every member of
        # the chain folds into the same convergence block): it is
        # statement-level for ALL of them, and undoing only the first would
        # leave the others folded (their regions skipped at emission, the
        # statements dropped).  Mark every such join, then undo every fold
        # into a marked join.
        marked = set()
        for s in order:
            b = self._blocks[s]
            if b.folded and b.target in self._blocks and not b.stack_out:
                j = self._blocks.get(b.fold_next)
                if j is not None and not j.stack_in and j.stmts and \
                   j.stmts[0].startswith("(") and j.stmts[0].endswith(");"):
                    marked.add(b.fold_next)
        for s in order:
            b = self._blocks[s]
            if b.folded and b.fold_next in marked and not b.stack_out:
                j = self._blocks[b.fold_next]
                b.folded = False
                b.fold_next = None
                j.ax_in = None
                self._sim_entry(j)
        self._validate_fold_joins(order)

    def _validate_fold_joins(self, order):
        """JOIN-UNIFORMITY validation.  A fold's seeded join value is sound
        only if every branch that reaches the join delivers that value.
        Branches from inside the fold's span are its own operands; a branch
        from OUTSIDE the span is sound exactly when it is itself part of a
        composition over the same join — an outer && / || / ?: fold whose
        span covers it, or a fold into the same join (its BZ delivers 0 ==
        the composed condition's false value, e.g. ``A && (x || y)`` where
        the outer BZ and the inner BNZ share one convergence block).
        A foreign branch with NO such covering fold delivers an uncontrolled
        value at the join (a statement-level ``if`` whose target the inner
        fold hijacked): undo EVERY fold into that join — their seeded texts
        compose into one expression and must be re-emitted as nested ifs."""
        while True:
            bad_join = None
            for s in order:
                b = self._blocks[s]
                if not b.folded or b.fold_next not in self._blocks:
                    continue
                J = b.fold_next
                for s2 in order:
                    p = self._blocks[s2]
                    if p is b or p.folded or p.kind not in ("bz", "bnz", "jmp"):
                        continue
                    if p.target != J or s <= s2 < J:
                        continue
                    # foreign branch: covered by a fold spanning it?
                    covered = any(
                        f.folded and f.fold_next == J and f.start <= s2 < f.fold_next
                        for f in self._blocks.values())
                    if not covered:
                        bad_join = J
                        break
                if bad_join is not None:
                    break
            if bad_join is None:
                return
            for s2 in order:
                b2 = self._blocks[s2]
                if b2.folded and b2.fold_next == bad_join:
                    b2.folded = False
                    b2.fold_next = None
            j = self._blocks[bad_join]
            j.ax_in = None
            self._sim_entry(j)

    def _fold_pass(self, order):
        cands = []
        for s in order:
            b = self._blocks[s]
            if b.kind in ("bz", "bnz") and b.target in self._blocks \
               and not b.folded:
                cands.append((b.target - b.start, s))
        cands.sort()
        for _, s in cands:
            b = self._blocks[s]
            T = b.target
            if T not in self._blocks or T <= s:
                continue
            # if T lands inside an already-folded region, the real join is
            # that fold's join (flat && chains share one convergence point)
            T = self._effective_join(T)
            if T <= s:
                continue
            # the forward jmp ending at T: the ternary else-jump, whose block
            # also CARRIES the then-arm when the arm is plain (arm + JMP in
            # one basic block — no branch inside the arm to split it)
            jb = None
            for s2 in order:
                bb = self._blocks[s2]
                if bb.kind == "jmp" and bb.end == T and bb.target >= T \
                   and bb.start >= b.end:
                    jb = bb
                    break
            if self._region_has_stmts(b.end, T) and not (
                    jb is not None and jb.start == b.end
                    and not self._region_has_stmts(b.end, T, exclude=jb)):
                continue
            cond = b.ax_out[0] if b.ax_out else None
            if cond is None or "<ax?>" in cond:
                # no reconstructed condition (or the branch block has not
                # been seeded by the fold that feeds it yet) — folding now
                # would bake ``<ax?>`` into the join.  Defer to a later pass.
                continue
            if any(t[0] == "<ax?>" for t in b.stack_out):
                # the branch's pending stack is not materialized yet — an
                # EARLIER-in-program fold (a ternary/short-circuit whose join
                # IS this branch block) seeds it; folding now would bake
                # ``<ax?>`` into the join.  Defer to a later pass.
                continue
            if b.kind == "bnz":
                if not self._region_resim(b.end, T, b.stack_out):
                    continue
                rhs = self._region_expr(b.end, T, b.stack_out)
                if rhs is not None:
                    j = self._blocks[T]
                    j.ax_in = (f"({cond} || {rhs})", VAL)
                    j.fjoin = True
                    j.stack_in = list(b.stack_out)
                    self._sim_entry(j)
                    b.folded = True
                    b.fold_next = T
                    self.stats["folds"] += 1
                continue
            # BZ: either && or ?:
            jm = self._blocks.get(T - 1) if T - 1 in self._blocks else None
            if jb is not None and jb.target in self._blocks:
                J = jb.target
                a = self._region_expr(b.end, jb.start, b.stack_out)
                if a is None and jb.start == b.end:
                    # the then-arm and its terminating JMP share ONE block
                    # (the plain-arm ``c ? a : b`` shape): re-simulate the jmp
                    # block with the branch's pending stack and read the arm
                    # out of its live AX (or its flushed single statement).
                    a = self._arm_from_jmp_block(jb, b)
                if a is not None:
                    if not self._region_resim(T, J, b.stack_out):
                        continue
                    c2 = self._region_expr(T, J, b.stack_out)
                    if c2 is not None and not self._region_has_stmts(T, J):
                        j = self._blocks[J]
                        j.ax_in = (f"({cond} ? {a} : {c2})", VAL)
                        j.fjoin = True
                        j.stack_in = list(b.stack_out)
                        self._sim_entry(j)
                        b.folded = True
                        b.fold_next = J
                        self.stats["folds"] += 1
                        continue
            if not self._region_resim(b.end, T, b.stack_out):
                continue
            rhs = self._region_expr(b.end, T, b.stack_out)
            if rhs is not None:
                j = self._blocks[T]
                j.ax_in = (f"({cond} && {rhs})", VAL)
                j.fjoin = True
                j.stack_in = list(b.stack_out)
                self._sim_entry(j)
                b.folded = True
                b.fold_next = T
                self.stats["folds"] += 1

    def _sim_entry(self, b):
        ax_in, stack_in = b.ax_in, b.stack_in
        b.ax_in = b.stack_in = None
        if ax_in is not None:
            b.join_seed = ax_in
        self._sim_loop(b, list(stack_in) if stack_in else [], ax_in, [], b.start)

    def _effective_join(self, T):
        seen = set()
        while True:
            for s2, b2 in self._blocks.items():
                if b2.folded and b2.fold_next is not None and \
                   b2.end <= T < b2.fold_next and s2 not in seen:
                    seen.add(s2)
                    T = b2.fold_next
                    break
            else:
                return T

    def _arm_from_jmp_block(self, jb, b):
        """Ternary then-arm recovery when the arm and its terminating JMP are
        one block (the compiler emits ``[arm instrs][JMP end]`` with no branch
        inside a plain arm, so the arm never forms its own block).  Re-simulate
        the jmp block with the branch's pending entry stack; the arm is the
        block's live AX (unflushed, pending stack non-empty) or its single
        flushed expression statement (pending stack empty).  Returns None when
        the block is not a pure value producer."""
        jb.stack_in = list(b.stack_out)
        self._sim_entry(jb)
        if jb.has_ret or jb.stack_out != b.stack_out:
            return None
        if jb.ax_out is not None and not jb.stmts:
            return jb.ax_out[0]
        if jb.ax_out is None and len(jb.stmts) == 1 and jb.stmts[0].endswith(";"):
            return jb.stmts[0][:-1]
        return None

    def _region_resim(self, start, end, stack):
        """Re-simulate the rhs chain blocks with the branch's pending stack.
        Returns False if the region is not a pure expression chain (statements,
        returns).  Folded terminal blocks are allowed (their value lives at
        their fold_next join)."""
        for s2 in sorted(self._blocks):
            bb = self._blocks[s2]
            if start <= s2 < end:
                if bb.folded:
                    continue
                if bb.stmts or bb.has_ret or bb.kind in ("bz", "bnz", "ret"):
                    return False
                if stack:
                    bb.stack_in = list(stack)
                    self._sim_entry(bb)
        return True

    def _region_has_stmts(self, start, end, exclude=None):
        for s2, b in self._blocks.items():
            if b is exclude:
                continue
            if start <= s2 < end and not b.folded and (b.stmts or b.has_ret):
                return True
        return False

    def _region_expr(self, start, end, stack=None):
        """The single AX expression produced by the block chain [start, end).
        A folded block contributes its folded value (at its fold_next join) and
        the walk continues from there.  When the folded chain's join IS the
        region end (flat convergence: ``A && (x || y)`` / nested ``?:`` share
        one join), the value delivered at `end` is the join's SEEDED entry —
        returned so the outer fold can compose with it.

        `stack` is the entry stack the chain inherits from the branch block
        (an assignment target / call argument pushed before the whole
        short-circuit expression): a block may leave exactly that stack (it
        consumed nothing of it, produced nothing) — only NEW residue rejects
        the chain."""
        ax = None
        keys = sorted(self._blocks)
        import bisect
        i = bisect.bisect_left(keys, start)
        while i < len(keys) and keys[i] < end:
            bb = self._blocks[keys[i]]
            if bb.folded:
                if bb.fold_next not in self._blocks:
                    return None
                i = bisect.bisect_left(keys, bb.fold_next)
                if bb.fold_next == end:
                    j = self._blocks[end]
                    if j.fjoin and j.join_seed is not None:
                        seed = j.join_seed[0] if isinstance(j.join_seed, tuple) \
                            else j.join_seed
                        if "<ax?>" not in seed:
                            ax = seed      # never compose on an unseeded value
                continue
            if bb.stmts or bb.has_ret or bb.kind in ("bz", "bnz", "ret"):
                return None
            if bb.stack_out:
                if stack is None or \
                        [t[0] for t in bb.stack_out] != [t[0] for t in stack]:
                    return None
            if bb.ax_out is not None:
                ax = bb.ax_out[0]
            i += 1
        return ax

    # ------------------------------------------------------------------ #
    # PHASE 3: structural emission
    # ------------------------------------------------------------------ #
    def emit_region(self, pc, end, depth, head=None):
        """Returns (lines, stop_pc, kind): kind 'end'|'jmp'|'loop'."""
        out = []
        ind = "    " * depth
        while pc < end:
            b = self._blocks.get(pc)
            if b is None:
                out.append(f"{ind}/* @@@ no block @{pc} */")
                pc += 1
                continue
            # a fall-through entry ax = a folded expr mid-statement: flush as
            # stmt when the block consumed nothing? handled inside simulation
            # (entry ax becomes the stmt's head) — here blocks start clean.
            if pc in self.loop_heads:
                r = self._emit_while(pc, depth)
                if r is not None:
                    lines, pc2 = r
                    out.extend(lines)
                    pc = pc2
                    continue
            if b.folded:
                # expression-level branch: consumed by the fold; the join
                # block (b.fold_next) carries the folded value
                out.extend(f"{ind}{st}" for st in b.stmts)
                pc = b.fold_next
                continue
            if b.kind in ("bz", "bnz"):
                r = self._emit_if(b, depth)
                if r is not None:
                    lines, pc2 = r
                    out.extend(lines)
                    pc = pc2
                    continue
                out.append(f"{ind}/* @@@ branch fail @{pc} */")
                pc = b.end
                continue
            if b.kind == "jmp":
                out.extend(f"{ind}{s}" for s in b.stmts)
                if head is not None and b.target == head:
                    return out, b.end, "loop"
                if b.end >= end:
                    # the region TERMINATES at this forward jmp (an else-jump)
                    return out, b.end, "end"
                return out, pc, "jmp"
            # fall / ret
            out.extend(f"{ind}{s}" for s in b.stmts)
            if b.kind == "ret":
                pc = b.end
                continue
            # 'fall' with trailing ax_out? ax flushed only when a new stmt
            # follows; a fall-block ending with a live ax at depth 0 that is
            # NOT consumed = expression statement — flushed by the NEXT block's
            # first IMM/LEA... which belongs to the next block. Flush here:
            if b.kind == "fall" and b.ax_out is not None and not b.stack_out \
                    and not b.propagated:
                out.append(f"{ind}{b.ax_out[0]};")
            pc = b.end
        return out, pc, "end"

    def _emit_while(self, pc, depth):
        b = self._blocks.get(pc)
        ind = "    " * depth
        if b is None or b.kind not in ("bz", "bnz") or b.target is None \
                or b.target <= pc:
            return None
        # the loop's condition test may live at a folded && / || join
        # (while (a&&b) emits ``a; BZ T; b; T: BZ exit`` and while (a||b)
        # ``a; BNZ T; b; T: BZ exit`` — T is the while's BZ itself)
        cb = b
        seen = {pc}
        while cb.folded and cb.fold_next in self._blocks and \
                cb.fold_next not in seen:
            nb = self._blocks[cb.fold_next]
            if nb.kind in ("bz", "bnz") and nb.target is not None and \
                    nb.target > nb.start:
                seen.add(cb.fold_next)
                cb = nb
            else:
                break
        if cb.kind != "bz":
            return None
        cond = cb.ax_out[0] if cb.ax_out else "1"
        body, pc2, kind = self.emit_region(cb.end, cb.target, depth + 1, head=pc)
        if kind != "loop":
            return None
        lines = [f"{ind}{s}" for s in b.stmts]
        lines.append(f"{ind}while ({cond}) {{")
        lines.extend(body)
        lines.append(f"{ind}}}")
        return lines, pc2

    def _emit_if(self, b, depth):
        ind = "    " * depth
        pre = [f"{ind}{s}" for s in b.stmts]
        T = b.target
        cond = b.ax_out[0] if b.ax_out else "1"
        if b.kind == "bnz":
            cond = f"!({cond})"
        then_lines, pc3, kind = self.emit_region(b.end, T, depth + 1)
        if pc3 != T and kind != "end":
            return None
        # else: then ended with forward JMP at the last block before T
        jb = None
        for s2 in sorted(self._blocks, reverse=True):
            bb = self._blocks[s2]
            if bb.kind == "jmp" and bb.end == T and bb.target > s2 and bb.start >= b.end:
                jb = bb
                break
        if jb is not None and kind == "end":
            J = jb.target
            else_lines, pc4, _ = self.emit_region(T, J, depth + 1)
            lines = pre + [f"{ind}if ({cond}) {{"]
            lines.extend(then_lines)
            lines.append(f"{ind}}} else {{")
            lines.extend(else_lines)
            lines.append(f"{ind}}}")
            return lines, max(pc4, J)
        lines = pre + [f"{ind}if ({cond}) {{"]
        lines.extend(then_lines)
        lines.append(f"{ind}}}")
        return lines, T

    # ------------------------------------------------------------------ #
    def decompile(self) -> str:
        self._analyze()
        lines = ["/* decompiled from c4 bytecode by "
                 "analysis/decompiler/c4_decompiler.py */"]
        for addr in sorted(self.globals):
            lines.append(f"int {self.globals[addr]}; /* @ 0x{addr:x} */")
        if self.globals:
            lines.append("")
        for e in sorted(self.funcs):
            argc = self.argc.get(e, 0)
            end = self.ends[e]
            is_main = (e == self.main_addr)
            if not is_main:
                # dead / never-called functions (linked stdlib): recover argc
                # from the positive LEA slots actually referenced
                body0 = e + 1 if self.op_at(e) == ENT else e
                mx = 0
                for i in range(body0, end):
                    if self.ops[i] == LEA and self.imms[i] >= FRAME_BASE:
                        mx = max(mx, self.imms[i])
                argc = max(argc, (mx - FRAME_BASE) // WORD + 1 if mx else 0)
                self.argc[e] = argc
            self._main_params = ["argc", "argv"] if (is_main and argc >= 2) else []
            name = self.funcs[e]["name"]
            blocks, body_start, fend = self.build_function(e)
            used = {self.imms[i] for i in range(body_start, fend)
                    if self.ops[i] == LEA and self.imms[i] < 0}
            decls = []
            for off in sorted(used, reverse=True):
                want = -off // WORD
                while len(decls) < want - 1:
                    decls.append(f"int _pad{len(decls)};")
                t = "char" if (e, off) in self.slot_char else "int"
                decls.append(f"{t} v{want};")
            param_char = {self.imms[i] for i in range(body_start, fend)
                          if self.ops[i] == LEA and self.imms[i] > 0 and
                          self.op_at(i + 1) in (LC, SC)}
            if is_main and argc:
                params = "int argc, int argv"
            elif argc == 0:
                params = ""
            else:
                params = ", ".join(
                    ("char" if FRAME_BASE + (argc - 1 - i) * WORD in param_char
                     else "int") + f" p{i}" for i in range(argc))
            lines.append(f"int {name}({params})")
            lines.append("{")
            lines.extend(f"    {d}" for d in decls)
            body, _, _ = self.emit_region(body_start, fend, 1)
            lines.extend(body)
            lines.append("}")
            lines.append("")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# tagged-VM-code <-> raw-bytecode conversion
# --------------------------------------------------------------------------- #
def untag_code(tagged_code):
    """isa.Instr list (slot units, driver argv-prologue prefixed) -> raw
    compiler32 bytecode (ops, imms), prologue stripped + branch reloc.
    Returns (ops, imms, argc, argv_ptr)."""
    import c4_min.isa as isa
    PRO = 4
    hdr = [(int(i.op), int(i.imm)) for i in tagged_code[:PRO]]
    is_pro = (hdr[0][0] == IMM and hdr[1][0] == PSH and
              hdr[2][0] == IMM and hdr[3][0] == PSH)
    argc = argv_ptr = None
    if is_pro:
        argc, argv_ptr = hdr[0][1], hdr[2][1]
    ops, imms = [], []
    for ins in tagged_code[(PRO if is_pro else 0):]:
        op, imm = int(ins.op), int(ins.imm)
        if imm >= (1 << 31):
            imm -= (1 << 32)          # VM stores imms as u32 (e.g. CodeCAM)
        if op in (LEA, ENT, ADJ):
            imm *= WORD
        elif op in BRANCH_OPS:
            imm = imm - PRO if is_pro else imm
        if op in (int(isa.OPEN), int(isa.READ), int(isa.CLOS), int(isa.PRTF)):
            imm = 0
        ops.append(op)
        imms.append(imm)
    return ops, imms, argc, argv_ptr


def decompile_tagged(tagged_code, data_bytes=b"", data_top=None) -> str:
    ops, imms, argc, _ = untag_code(tagged_code)
    return C4Decompiler(ops, imms, data_bytes=data_bytes, main_argc=argc or 0,
                        data_top=data_top).decompile()


def decompile_raw(ops, imms, data_bytes=b"", data_top=None) -> str:
    return C4Decompiler(ops, imms, data_bytes=data_bytes, data_top=data_top).decompile()


if __name__ == "__main__":
    import compiler32 as C
    src_path = sys.argv[1] if len(sys.argv) > 1 else None
    if src_path:
        src = open(src_path).read()
    else:
        src = ('int main(int argc, int argv)\n{\n int i;\n i = 0;\n'
               ' while (i < 3) { printf("%d ", i); i = i + 1; }\n'
               ' printf("\\n");\n return 0;\n}\n')
    bytecode, data = C.compile_c(src)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    print(C4Decompiler(ops, imms, data_bytes=bytes(data)).decompile())
