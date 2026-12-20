"""c4opt -- an opt-in bytecode optimizer for the c4 compilers' output that stays in the BASE ISA.
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

Input and output are plain c4 bytecode (the packed ``op | imm << 8`` words of src/compiler.py and
compiler32.py, or (op, imm) pairs).  No new opcode, no macro-instruction: every model that runs the
compiler's output runs the optimized output unchanged.  Nothing calls this by default; the
compilers' default output is untouched.

The compilers have no function pointers and no computed jumps: the only code addresses are the
immediates of JMP / BZ / BNZ / JSR, so instructions can be deleted and every branch relocated.

Rules (all block-local; a "leader" is a branch/call target or index 0; nothing that is a leader is
deleted unless it is a no-op on every path):

  ax      symbolic AX tracking.  AX is known to be a constant, a local address (LEA k), or the
          current contents of a known word (after SI to a known address, or LI from one).
          IMM c / LEA k that would reload the value AX already holds are deleted;
          `LEA k ; LI` / `IMM g ; LI` whose word AX already holds are deleted;
          `LEA k ; LI` of a word known to hold the constant c becomes `IMM c`.
  fold    `IMM a ; PSH ; IMM b ; op` -> `IMM (a op b)` (32-bit wrap; ADD SUB MUL AND OR XOR SHL
          SHR EQ NE LT GT LE GE).
  ident   `PSH ; IMM 0 ; ADD|SUB|OR|XOR|SHL|SHR`, `PSH ; IMM 1 ; MUL|DIV`, `PSH ; IMM -1 ; AND`
          (32-bit machines: AND 0xFFFFFFFF is the identity) are deleted.
  addc    `PSH ; IMM a ; ADD ; PSH ; IMM b ; ADD` -> `PSH ; IMM a+b ; ADD` (also SUB forms).
  branch  BZ/BNZ on a known AX becomes JMP or is deleted; JMP to the next instruction is deleted;
          jumps to a JMP are threaded; `BZ a ; JMP b ; a:` -> `BNZ b` (and BNZ/BZ swapped).
  kconst  (level 3, round 3) constants of non-escaping stack slots carried across basic blocks and
          calls (see pass_kconst); `LEA k ; LI` of a slot known to hold c on every path -> `IMM c`.
  rotate  (level 2) `L: cond ; BZ E ; body ; JMP L ; E:` with a straight-line cond (no branch, no
          call, no store, <= 12 instructions, no branch into it except to L) -> the body's back
          edge becomes `cond ; BNZ body` (one JMP less per iteration).

Memory model (what the "ax" rule assumes): locals (bp-relative) and constant addresses below
0x08000000 (globals / data) are disjoint; two distinct LEA immediates are distinct 8-byte (or
4-byte) slots; any store through an unknown address, any call, syscall, ENT/LEV/ADJ and any
leader forget everything.  The 1,096-program corpus gate (analysis/doom_steps_opt/corpus_gate.py)
checks the whole optimizer against the reference VM.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH = range(14)
OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD = range(14, 30)
EXIT = 38
BIN = set(range(14, 30))
BRANCH = {JMP, BZ, BNZ, JSR}
M32 = 0xFFFFFFFF
STACK_REGION = 0x08000000      # constant addresses at or above this are not treated as data

RULES = ("ax", "constload", "fold", "ident", "addc", "branch", "rotate", "kconst")


def _s32(v):
    v &= M32
    return v - (1 << 32) if v & 0x80000000 else v


def _fold(op, a, b):
    """a op b on the 32-bit machine (a = stack operand, b = AX); None if not folded."""
    a &= M32
    b &= M32
    sa, sb = _s32(a), _s32(b)
    if op == ADD: return (a + b) & M32
    if op == SUB: return (a - b) & M32
    if op == MUL: return (sa * sb) & M32
    if op == AND: return a & b
    if op == OR: return a | b
    if op == XOR: return a ^ b
    if op == EQ: return int(a == b)
    if op == NE: return int(a != b)
    if op == LT: return int(sa < sb)
    if op == GT: return int(sa > sb)
    if op == LE: return int(sa <= sb)
    if op == GE: return int(sa >= sb)
    if op == SHL and b < 32: return (a << b) & M32
    if op == SHR and b < 32: return (sa >> b) & M32
    return None


def _imm_out(v):
    """a folded constant as an IMM immediate (signed 32-bit, like the compiler's literals)."""
    return _s32(v)


def leaders(code) -> set:
    L = {0}
    for op, imm in code:
        if op in BRANCH:
            L.add(imm)
    return L


# ------------------------------------------------------------------------------------------
# relocation
def compact(code, keep: List[bool]) -> Tuple[list, List[int]]:
    """drop instructions with keep[i] False; old index -> new index of the next kept one."""
    n = len(code)
    new_of = [0] * (n + 1)
    k = 0
    for i in range(n):
        new_of[i] = k
        if keep[i]:
            k += 1
    new_of[n] = k
    out = []
    for i in range(n):
        if keep[i]:
            op, imm = code[i]
            if op in BRANCH:
                imm = new_of[imm]
            out.append([op, imm])
    return out, new_of


# ------------------------------------------------------------------------------------------
# symbolic values: ('c', v) constant; ('a', k) local address; ('g', c) constant address (== const);
# ('m', addr, w) the current contents of word/byte at addr (w 'i' or 'c')
def _overlap(a1, w1, a2, w2):
    """may stores/loads at a1 (width w1 bytes) and a2 (width w2) overlap?  addresses are ('a', k) or
    ('c', v); None = unknown."""
    if a1 is None or a2 is None:
        return True
    if a1[0] != a2[0]:
        return False                       # stack slot vs data address
    x, y = a1[1], a2[1]
    return x < y + w2 and y < x + w1


def _addr(sym):
    """the address a symbolic AX value denotes, if it is a known one."""
    if sym is None:
        return None
    if sym[0] == 'a':
        return sym
    if sym[0] == 'c' and sym[1] < STACK_REGION:
        return ('c', sym[1])
    return None


def pass_ax(code, L, rules, stats):
    """symbolic AX / known-memory pass.  Returns keep flags; rewrites code in place."""
    n = len(code)
    keep = [True] * n
    ax = None
    stack: List = []
    mem: Dict = {}                 # (addr, w) -> value sym (constants only)
    prev = -1                      # index of the previous kept instruction in this block
    ax_before_prev = None

    def reset():
        nonlocal ax, stack, mem, prev, ax_before_prev
        ax, stack, mem, prev, ax_before_prev = None, [], {}, -1, None

    def forget_mem(addr, width):
        nonlocal ax, stack, mem
        for key in [k for k in mem if _overlap(k[0], 8, addr, width)]:
            del mem[key]
        if ax is not None and ax[0] == 'm' and _overlap(ax[1], 8, addr, width):
            ax = None
        stack = [None if (s is not None and s[0] == 'm' and _overlap(s[1], 8, addr, width)) else s
                 for s in stack]

    for i in range(n):
        if i in L:
            reset()
        op, imm = code[i]
        cur_ax = ax
        if op == IMM and "ax" in rules:
            v = imm & M32
            if ax == ('c', v) and i not in L:
                keep[i] = False
                stats["ax.imm"] += 1
                continue
            ax = ('c', v)
        elif op == IMM:
            ax = ('c', imm & M32)
        elif op == LEA:
            if "ax" in rules and ax == ('a', imm) and i not in L:
                keep[i] = False
                stats["ax.lea"] += 1
                continue
            ax = ('a', imm)
        elif op in (LI, LC):
            w = 'i' if op == LI else 'c'
            A = _addr(ax)
            p = prev
            pair = (p >= 0 and keep[p] and code[p][0] in (LEA, IMM) and p not in L and i not in L
                    and _addr(('a', code[p][1]) if code[p][0] == LEA else ('c', code[p][1] & M32)) == A
                    and A is not None)
            if pair and "ax" in rules and ax_before_prev == ('m', A, w):
                keep[p] = keep[i] = False
                stats["ax.reload"] += 1
                ax = ('m', A, w)
                prev = -2                  # no pair can be formed with what precedes
                continue
            if pair and "constload" in rules and (A, w) in mem:
                v = mem[(A, w)]
                if ax_before_prev == v:
                    keep[p] = keep[i] = False
                    stats["constload.del"] += 1
                    ax = v
                    prev = -2
                    continue
                code[p] = [IMM, _imm_out(v[1])]
                keep[i] = False
                stats["constload.imm"] += 1
                ax = v
                continue
            ax = ('m', A, w) if A is not None else None
        elif op == PSH:
            stack.append(ax)
        elif op in (SI, SC):
            A = _addr(stack.pop()) if stack else None
            width = 4 if op == SI else 1
            if A is None:
                if "neg_alias" not in rules:       # negative control only: a WRONG optimizer
                    forget_mem(None, 8)
                ax = ax if (ax is not None and ax[0] in ('c', 'a')) else None
            else:
                forget_mem(A, width)
                if op == SI:
                    if ax is not None and ax[0] == 'c':
                        mem[(A, 'i')] = ax
                    else:
                        ax = ('m', A, 'i')
                else:
                    if ax is not None and ax[0] == 'c':
                        b = ax[1] & 255
                        mem[(A, 'c')] = ('c', (b - 256) & M32 if b & 128 else b)
        elif op in BIN:
            s = stack.pop() if stack else None
            v = None
            if s is not None and ax is not None and s[0] == 'c' and ax[0] == 'c':
                v = _fold(op, s[1], ax[1])
            ax = ('c', v) if v is not None else None
        elif op in (BZ, BNZ) and "branch" in rules and ax is not None and ax[0] == 'c' and i not in L:
            taken = (ax[1] == 0) == (op == BZ)
            if taken:
                code[i] = [JMP, imm]
                stats["branch.const_taken"] += 1
                reset()
                prev = i
                continue
            keep[i] = False
            stats["branch.const_fall"] += 1
            continue
        elif op in (BZ, BNZ):
            pass                           # fall-through keeps the state (AX unchanged)
        else:
            # JMP, JSR, ENT, ADJ, LEV, syscalls, EXIT, ...: forget everything
            reset()
            prev = i
            continue
        ax_before_prev = cur_ax
        prev = i
    return keep


def pass_patterns(code, L, rules, stats):
    n = len(code)
    keep = [True] * n
    i = 0
    nl = lambda *js: all(j not in L for j in js)
    while i < n:
        op, imm = code[i]
        # fold: IMM a ; PSH ; IMM b ; op
        if ("fold" in rules and op == IMM and i + 3 < n and code[i + 1][0] == PSH and code[i + 2][0] == IMM
                and code[i + 3][0] in BIN and nl(i + 1, i + 2, i + 3)):
            v = _fold(code[i + 3][0], imm, code[i + 2][1])
            if v is not None:
                code[i] = [IMM, _imm_out(v)]
                keep[i + 1] = keep[i + 2] = keep[i + 3] = False
                stats["fold"] += 1
                i += 4
                continue
        if op == PSH and i + 2 < n and code[i + 1][0] == IMM and nl(i, i + 1, i + 2):
            c = code[i + 1][1] & M32
            o2 = code[i + 2][0]
            if "ident" in rules and ((c == 0 and o2 in (ADD, SUB, OR, XOR, SHL, SHR)) or
                                     (c == 1 and o2 in (MUL, DIV)) or (c == M32 and o2 == AND) or
                                     ("neg_bad_ident" in rules and c == 1 and o2 == ADD)):
                keep[i] = keep[i + 1] = keep[i + 2] = False
                stats["ident"] += 1
                i += 3
                continue
            if ("addc" in rules and o2 in (ADD, SUB) and i + 5 < n and code[i + 3][0] == PSH
                    and code[i + 4][0] == IMM and code[i + 5][0] in (ADD, SUB) and nl(i + 3, i + 4, i + 5)):
                a = c if o2 == ADD else (-c) & M32
                b = code[i + 4][1] & M32
                b = b if code[i + 5][0] == ADD else (-b) & M32
                code[i + 1] = [IMM, _imm_out(a + b)]
                code[i + 2] = [ADD, 0]
                keep[i + 3] = keep[i + 4] = keep[i + 5] = False
                stats["addc"] += 1
                i += 6
                continue
        i += 1
    return keep


def pass_branches(code, L, rules, stats):
    if "branch" not in rules:
        return [True] * len(code)
    n = len(code)
    keep = [True] * n

    def final(t):
        seen = set()
        while t < n and code[t][0] == JMP and t not in seen:
            seen.add(t)
            t = code[t][1]
        return t
    for i in range(n):
        op, imm = code[i]
        if op in (JMP, BZ, BNZ):
            t = final(imm)
            if t != imm:
                code[i] = [op, t]
                stats["branch.thread"] += 1
    for i in range(n):
        op, imm = code[i]
        # BZ a ; JMP b ; a:   ->   BNZ b
        if (op in (BZ, BNZ) and i + 2 <= n - 1 and imm == i + 2 and code[i + 1][0] == JMP
                and (i + 1) not in L and keep[i] and keep[i + 1]):
            code[i] = [BNZ if op == BZ else BZ, code[i + 1][1]]
            keep[i + 1] = False
            stats["branch.invert"] += 1
    for i in range(n):
        op, imm = code[i]
        if op == JMP and keep[i]:
            # JMP to the next kept instruction (a no-op on every path, so even a leader may go)
            j = i + 1
            while j < n and not keep[j]:
                j += 1
            if imm == j or (imm > i and all(not keep[x] for x in range(i + 1, imm))):
                keep[i] = False
                stats["branch.jmp_next"] += 1
    return keep


_STRAIGHT = {LEA, IMM, LI, LC, PSH} | BIN


def pass_rotate(code, L, rules, stats, max_cond=12):
    """while-loop rotation (see module docstring).  Returns (new code, changed)."""
    if "rotate" not in rules:
        return code, False
    n = len(code)
    # all branch sources per target
    srcs: Dict[int, List[int]] = {}
    for i, (op, imm) in enumerate(code):
        if op in BRANCH:
            srcs.setdefault(imm, []).append(i)
    plan = {}                              # index of the back-edge JMP -> (cond start, bz index)
    for j, (op, imm) in enumerate(code):
        if op != JMP or imm >= j:
            continue
        top = imm
        # cond = [top, b) straight line, then BZ E with E == j + 1
        b = top
        while b < j and b - top <= max_cond and code[b][0] in _STRAIGHT:
            b += 1
        if b >= j or code[b][0] != BZ or code[b][1] != j + 1 or b == top:
            continue
        if any(x in L for x in range(top + 1, b + 1)):
            continue                       # something jumps into the middle of the condition
        # the loop must be a pure stack-neutral condition: PSH count == BIN count
        depth = 0
        ok = True
        for x in range(top, b):
            o = code[x][0]
            depth += 1 if o == PSH else -1 if o in BIN else 0
            if depth < 0:
                ok = False
        if not ok or depth != 0:
            continue
        plan[j] = (top, b)
    if not plan:
        return code, None
    # emit: the JMP at j becomes cond copy + BNZ (b + 1)
    out, new_of = [], []
    fix = []                               # (out index, old target) for branches
    for i, (op, imm) in enumerate(code):
        new_of.append(len(out))
        if i in plan:
            top, b = plan[i]
            for x in range(top, b):
                out.append(list(code[x]))
            fix.append((len(out), b + 1))
            out.append([BNZ, b + 1])
            stats["rotate"] += 1
            continue
        if op in BRANCH:
            fix.append((len(out), imm))
        out.append([op, imm])
    new_of.append(len(out))
    for k, t in fix:
        out[k][1] = new_of[t]
    return out, new_of


# ------------------------------------------------------------------------------------------
# kconst (level 3): constants of a function's stack slots carried across basic blocks and calls.
#
# Per function (ENT .. the next ENT), a forward abstract interpretation over the instructions with
# state (slot -> constant, AX, operand stack); AX / stack entries are a constant ('c', v), a slot
# address ('L', k) (the value of LEA k) or unknown (None).  The meet at a join keeps a slot's constant
# only if every incoming path has the same one.
#
# A function takes part only if no slot address ESCAPES: a LEA value may only be the address of an
# LI / LC (AX) or of an SI / SC (popped), or be pushed (as the operand of such a store).  Anything else
# -- arithmetic on it, storing it as a value, passing it to a call or syscall, branching on it, a join
# of two different addresses, unequal stack depths at a join, a branch out of the function -- excludes
# the whole function.  In such a function no pointer can point into its frame (a C object whose
# address is never taken cannot be named through a pointer), so stores through unknown pointers and
# calls (which run in frames below this one) leave its slots unchanged; only its own direct stores
# change them.  This is what round 1's `ax` rule does not assume (it forgets at every leader and call).
#
# Rewrite: `LEA k ; LI` (or LC) where slot k holds the known constant c on every path becomes `IMM c`
# (the LI / LC must not be a branch target).  The existing fold / branch rules then fold the tests on
# it (e.g. the lean port's `__brk == 0 && __cont == 0` flags) in the following rounds.
SYS_OPS = set(range(30, 40)) | {64, 65, 66}


def _functions(code):
    ents = [i for i, (op, _) in enumerate(code) if op == ENT]
    for j, s in enumerate(ents):
        yield s, (ents[j + 1] if j + 1 < len(ents) else len(code))


def _kconst_function(code, s, e, rules, unit):
    """IN states for instructions [s, e) of one function, or None if the function is excluded."""
    bad = [False]
    noesc = "neg_kconst_escape" in rules      # negative control: ignore escapes (WRONG)
    badmeet = "neg_kconst_meet" in rules      # negative control: keep the first path's facts (WRONG)

    def esc(*vals):
        if not noesc and any(v is not None and v[0] == 'L' for v in vals):
            bad[0] = True

    def meet(a, b):
        if a is None:
            return b
        sa, axa, sta = a
        sb, axb, stb = b
        if len(sta) != len(stb):
            bad[0] = True
            return a
        if badmeet:
            return a
        slots = {k: v for k, v in sa.items() if sb.get(k) == v}

        def mv(x, y):
            if x == y:
                return x
            if (x is not None and x[0] == 'L') or (y is not None and y[0] == 'L'):
                if not noesc:
                    bad[0] = True
            return None
        return (slots, mv(axa, axb), tuple(mv(x, y) for x, y in zip(sta, stb)))

    IN = {s: ({}, None, ())}
    work = [s]
    while work and not bad[0]:
        i = work.pop()
        slots, ax, st = IN[i]
        slots = dict(slots)
        st = list(st)
        op, imm = code[i]
        succ = [i + 1]
        if op == IMM:
            ax = ('c', imm & M32)
        elif op == LEA:
            ax = ('L', imm)
        elif op in (LI, LC):
            if ax is not None and ax[0] == 'L':
                v = slots.get(ax[1])
                if v is None:
                    ax = None
                elif op == LI:
                    ax = ('c', v)
                else:
                    b = v & 255
                    ax = ('c', (b - 256) & M32 if b & 128 else b)
            else:
                ax = None
        elif op == PSH:
            st.append(ax)
        elif op in (SI, SC):
            a = st.pop() if st else None
            esc(ax)
            if a is not None and a[0] == 'L':
                k = a[1]
                if op == SI and ax is not None and ax[0] == 'c':
                    slots[k] = ax[1]
                elif op == SC and ax is not None and ax[0] == 'c' and k in slots:
                    slots[k] = (slots[k] & ~255 | ax[1] & 255) & M32
                else:
                    slots.pop(k, None)
        elif op in BIN:
            b = st.pop() if st else None
            esc(ax, b)
            v = _fold(op, b[1], ax[1]) if (b is not None and ax is not None and b[0] == 'c'
                                            and ax[0] == 'c') else None
            ax = ('c', v) if v is not None else None
        elif op == JMP:
            succ = [imm]
        elif op in (BZ, BNZ):
            esc(ax)
            succ = [imm, i + 1]
        elif op == JSR:
            nargs = code[i + 1][1] // unit if i + 1 < e and code[i + 1][0] == ADJ else 0
            if nargs > len(st):
                bad[0] = True
            elif nargs:
                esc(*st[len(st) - nargs:])
            ax = None
        elif op == ADJ:
            if imm % unit or imm < 0 or imm // unit > len(st):
                bad[0] = True
            else:
                for _ in range(imm // unit):
                    st.pop()
        elif op == ENT:
            if i != s:
                bad[0] = True
            ax = None
        elif op == LEV or op == EXIT:
            succ = []
        elif op in SYS_OPS:
            esc(ax, *st)
            ax = None
        else:
            bad[0] = True
        if bad[0]:
            break
        out = (slots, ax, tuple(st))
        for t in succ:
            if not (s <= t < e):
                bad[0] = True
                break
            old = IN.get(t)
            new = meet(old, out)
            if old is None or new[0] != old[0] or new[1] != old[1] or new[2] != old[2]:
                IN[t] = new
                work.append(t)
    return None if bad[0] else IN


def pass_kconst(code, L, rules, stats, unit):
    """unit = bytes per pushed argument in ADJ immediates (src/compiler.py 8, compiler32 4)."""
    n = len(code)
    keep = [True] * n
    for s, e in _functions(code):
        IN = _kconst_function(code, s, e, rules, unit)
        if IN is None:
            stats["kconst.excluded_fn"] += 1
            continue
        for i in range(s, e - 1):
            op, imm = code[i]
            if (op == LEA and code[i + 1][0] in (LI, LC) and (i + 1) not in L and keep[i]
                    and i in IN and imm in IN[i][0]):
                v = IN[i][0][imm]
                if code[i + 1][0] == LC:
                    b = v & 255
                    v = (b - 256) & M32 if b & 128 else b
                code[i] = [IMM, _imm_out(v)]
                keep[i + 1] = False
                stats["kconst"] += 1
    return keep


# ------------------------------------------------------------------------------------------
def optimize(code: Sequence[Tuple[int, int]], level: int = 2, disable: Iterable[str] = (),
             max_rounds: int = 8, negctl: str = "", adj_unit: Optional[int] = None):
    """(op, imm) list -> (optimized (op, imm) list, old->new index map, stats)."""
    from collections import Counter
    rules = set(RULES) - set(disable)
    # negative controls (deliberately WRONG rules, for the gates only): "bad_ident" deletes
    # `PSH ; IMM 1 ; ADD`; "alias" keeps known memory across stores through unknown pointers
    rules |= {"neg_" + x for x in negctl.split(",") if x}
    if level < 2:
        rules.discard("rotate")
    if level < 3 or not adj_unit:
        rules.discard("kconst")            # level 2's output is unchanged by round 3; kconst needs
                                           # the compiler's ADJ unit (bytes per argument)
    stats = Counter()
    cur = [[int(op), int(imm)] for op, imm in code]
    n0 = len(cur)
    omap = list(range(n0 + 1))            # original index -> current index

    def apply(keep):
        nonlocal cur, omap
        if all(keep):
            return False
        cur, new_of = compact(cur, keep)
        omap = [new_of[x] for x in omap]
        return True
    rotated = False
    for _ in range(max_rounds):
        changed = False
        L = leaders(cur)
        if "kconst" in rules:
            changed |= apply(pass_kconst(cur, L, rules, stats, adj_unit))
            L = leaders(cur)
        changed |= apply(pass_ax(cur, L, rules, stats))
        L = leaders(cur)
        changed |= apply(pass_patterns(cur, L, rules, stats))
        L = leaders(cur)
        changed |= apply(pass_branches(cur, L, rules, stats))
        if not changed:
            if rotated or "rotate" not in rules:
                break
            L = leaders(cur)
            new, new_of = pass_rotate(cur, L, rules, stats)
            rotated = True
            if new_of is None:
                break
            omap = [new_of[x] for x in omap]
            cur = new
    stats["n_in"] = n0
    stats["n_out"] = len(cur)
    return [(op, imm) for op, imm in cur], omap, dict(stats)


def optimize_words(words: Sequence[int], level: int = 2, disable: Iterable[str] = (),
                   return_map: bool = False, negctl: str = "", adj_unit: Optional[int] = None):
    """packed compiler words (op | imm << 8) -> optimized packed words."""
    code = [(w & 0xFF, w >> 8) for w in words]
    out, omap, stats = optimize(code, level, disable, negctl=negctl, adj_unit=adj_unit)
    ws = [int(op) + (int(imm) << 8) for op, imm in out]
    if return_map:
        return ws, omap, stats
    return ws
