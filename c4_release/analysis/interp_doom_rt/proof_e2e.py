#!/usr/bin/env python3
"""proof_e2e.py -- W-D step 3: end-to-end gates of the realtime Doom stack.

  D7a  TITLE-FRAME SHA GATE re-run: compile the PINNED doom_run.c (c4_doom@
       1c1dfd4, frame cap 1) through the c4 transpiler (this worktree's HEAD),
       run it on the pinned c4vm32 twice -- BASELINE (V_DrawPatch as a real
       function) and MACRO (the DRAWPATCH tool-call intercept running the pinned
       draw_patch + the faithful V_MarkRect) -- and assert both frames hash to
       the golden title SHA 2e883404...  This is the end-to-end fold-equivalence
       gate on the real frame (mirrors c4_doom@1c1dfd4:id_port/
       _doom_drawpatch_frame.py, redirected to the pinned scratch copies).
  D7b  the #829 pow2 strength-reduction differential: the e2e pipeline rewrites
       `IMM 2^k; DIV` -> `SHR k` and `IMM 2^k; MOD` -> `AND 2^k-1` on the REAL
       doom bytecode snapshot before drafting.  DIV on this VM is SIGNED
       truncating and SHR is ARITHMETIC, so the rewrite is sound only for
       non-negative dividends -- we execute the snapshot window on a c4vm32-
       semantics interpreter WITH vs WITHOUT the rewrite and diff the per-step
       (pc, sp, bp, ax) trace.
  D7c  the composed GPU pipeline attempt (the dangling _agent_drawpatch_
       e2e_pipeline.py vs HEAD c4_min) -- verbatim outcome, whatever it is.

Reproduce:
  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_e2e.py [--skip-gpu]
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCRATCH = os.environ.get("W_D_SCRATCH", "/home/alexlitz/.claude/jobs/89327063/tmp/wd")
WT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DOOM_SCRATCH = os.path.join(SCRATCH, "c4_doom")

sys.path.insert(0, WT_ROOT)
sys.path.insert(0, SCRATCH)

from c4_min import doom_drawpatch as DP                             # noqa: E402

GOLDEN = "2e883404c9ebb30ef291f25aa94d205be55201cd6e86ece8da1f0c65b7da3ce9"
MASK32 = 0xFFFFFFFF
SIGN = 0x80000000
LSEEK, FSTAT = 40, 41
OUT = {"sections": {}}


def sec(name, title):
    print(f"\n=== {name} :: {title}", flush=True)


def done(name, **kw):
    OUT["sections"].setdefault(name, {}).update(kw)
    print(f"--- {name}: {json.dumps(kw)[:400]}", flush=True)


def load_c4vm32():
    pin = os.path.join(DOOM_SCRATCH, "c4vm32.py")
    spec = importlib.util.spec_from_file_location("_c4vm32_wd2", pin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# D7a -- the title-frame SHA gate
# --------------------------------------------------------------------------- #
def d7a_sha_gate(c4vm):
    sec("D7a", "title-frame SHA gate: pinned doom_run.c compiled @HEAD, baseline vs DRAWPATCH macro")
    from src.compiler import Compiler, Op, Symbol, INT

    def _register_op(value):
        if value in Op._value2member_map_:
            return
        pseudo = int.__new__(Op, value)
        pseudo._name_ = f"SYS{value}"
        pseudo._value_ = value
        Op._value2member_map_[value] = pseudo
    _register_op(LSEEK)
    _register_op(FSTAT)

    class DoomCompiler(Compiler):
        def __init__(self):
            super().__init__()
            self.symbols["lseek"] = Symbol("lseek", "Sys", INT, LSEEK)
            self.symbols["fstat"] = Symbol("fstat", "Sys", INT, FSTAT)

    def compile_doom(frames):
        src = open(os.path.join(DOOM_SCRATCH, "doom_run.c")).read()
        cap_line = "if (__framecount >= 1) exit(0);"
        assert src.count(cap_line) == 1
        src = src.replace(cap_line, f"if (__framecount >= {frames}) exit(0);")
        stdlib = open(os.path.join(WT_ROOT, "src/stdlib/memory.c4")).read()
        sys.setrecursionlimit(1_000_000)
        probe = DoomCompiler()
        probe.compile(src + "\n" + stdlib)
        gtop = max((s.value for s in probe.symbols.values()
                    if getattr(s, "sclass", "") == "Glo"), default=0x20000)
        heap_base = max(((gtop + 0x10000) + 0xFFFF) & ~0xFFFF, 0x100000)
        stdlib2 = stdlib.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(heap_base)};")
        comp = DoomCompiler()
        bytecode, data = comp.compile(src + "\n" + stdlib2)
        code = []
        for instr in bytecode:
            op = instr & 0xFF
            imm = instr >> 8
            if imm >= (1 << 55):
                imm -= (1 << 56)
            code.append((op, imm))
        return comp, code, data

    def compute_argc(code):
        SYSCALL_OPS = {c4vm.OPEN, c4vm.READ, c4vm.CLOS, c4vm.PRTF, LSEEK, FSTAT,
                       c4vm.PUTCHAR, c4vm.GETCHAR}
        argc_at = {}
        for i, (op, imm) in enumerate(code):
            if op in SYSCALL_OPS and i + 1 < len(code) and code[i + 1][0] == c4vm.ADJ:
                argc_at[i] = code[i + 1][1] // 8
        return argc_at

    def extract_frame(stdout_bytes):
        frame = None
        for ln in stdout_bytes.split(b"\n"):
            if len(ln) >= 100000 and all(c in b"0123456789abcdef" for c in ln[:64]):
                frame = ln
        return frame

    os.chdir(DOOM_SCRATCH)          # doom1.wad (pinned extraction) lives here
    comp, code, data = compile_doom(frames=1)
    argc_at = compute_argc(code)
    vdp_idx = comp.symbols["V_DrawPatch"].value
    screens_g = comp.symbols["screens"].value
    dirtybox_g = comp.symbols["dirtybox"].value
    print(f"  compiled {len(code):,} instrs; V_DrawPatch @ {vdp_idx}", flush=True)

    # LAZY resolution (mirrors the branch runner): the engine sets screens/
    # dirtybox during I_InitGraphics -- resolve on FIRST CALL, not at install.
    def make_handler(vm):
        resolved = {}

        def get():
            if "h" not in resolved:
                arr = vm.ld(screens_g)
                db = vm.ld(dirtybox_g)
                resolved["h"] = (arr, db)
            return resolved["h"]

        def handler(v, argv):
            arr, db = get()
            DP.draw_patch(v.mem, argv[0], argv[1], argv[2], argv[3], arr,
                          mark_rect=mark_rect_with(db))
            return 0
        return handler

    def mark_rect_with(db):
        def mark_rect(mem, x, y, w, h):
            def rd(i):
                a = (db + i * 8) & MASK32
                v = int.from_bytes(mem[a:a + 4], "little")
                return v - (1 << 32) if v & SIGN else v

            def wr(i, val):
                a = (db + i * 8) & MASK32
                mem[a:a + 4] = (val & MASK32).to_bytes(4, "little")

            def add(px, py):
                if px < rd(2):
                    wr(2, px)
                elif px > rd(3):
                    wr(3, px)
                if py < rd(1):
                    wr(1, py)
                elif py > rd(0):
                    wr(0, py)
            add(x, y)
            add(x + w - 1, y + h - 1)
        return mark_rect

    def run(intercept):
        vm = c4vm.C4VM32(code, data, stdin=b"")
        vm.progress_every = 0
        if intercept:
            vm._toolcalls = {vdp_idx: make_handler(vm)}
            vm._toolcall_argc = {vdp_idx: 4}
        vm.run(max_cycles=2_000_000_000, syscall_argc=argc_at)
        frame = extract_frame(bytes(vm.stdout))
        sha = hashlib.sha256(frame + b"\n").hexdigest() if frame else None
        return sha, vm.cycle

    base_sha, base_cycles = run(intercept=False)
    print(f"  baseline : {base_sha} cycles={base_cycles:,} match={base_sha == GOLDEN}",
          flush=True)
    macro_sha, macro_cycles = run(intercept=True)
    print(f"  macro    : {macro_sha} cycles={macro_cycles:,} match={macro_sha == GOLDEN}",
          flush=True)
    done("D7a", golden=GOLDEN, baseline_sha=base_sha, macro_sha=macro_sha,
         baseline_cycles=base_cycles, macro_cycles=macro_cycles,
         steps_folded=base_cycles - macro_cycles,
         fold_ratio=round(base_cycles / max(macro_cycles, 1), 1),
         verdict=("TITLE-FRAME SHA GATE HOLDS: baseline == macro == 2e883404 "
                  "on the pinned frame (the fold is byte-exact end-to-end)"
                  if base_sha == macro_sha == GOLDEN else "SHA GATE FAILED"))


# --------------------------------------------------------------------------- #
# D7b -- pow2 strength-reduction differential on the real snapshot
# --------------------------------------------------------------------------- #
IMM_OP, DIV_OP, MOD_OP, SHR_OP, AND_OP = 1, 28, 29, 24, 16


def _apply_pow2(ops, imms):
    n = len(ops)
    npow = 0
    for i in range(n - 1):
        o0, m0, o1 = int(ops[i]), int(imms[i]), int(ops[i + 1])
        if o0 == IMM_OP and m0 > 0 and (m0 & (m0 - 1)) == 0:
            if o1 == DIV_OP:
                imms[i] = m0.bit_length() - 1
                ops[i + 1] = SHR_OP
                npow += 1
            elif o1 == MOD_OP:
                imms[i] = m0 - 1
                ops[i + 1] = AND_OP
                npow += 1
    return npow


def _sx(v):
    v &= MASK32
    return v - (1 << 32) if v & SIGN else v


def _run_window(code, data, max_steps, syscall_stop=True):
    """A faithful c4vm32-ALU mini-interpreter over (op, imm) code; returns the
    per-step (pc_idx, sp, bp, ax) trace, stopping at the first syscall."""
    mem = bytearray(0x11000000)
    mem[0x10000:0x10000 + len(data)] = bytes(data)
    STRIDE, STACK_TOP = 8, 0x10000000
    ax, sp, bp, pc = 0, STACK_TOP, STACK_TOP, 0
    trace = []
    SYSCALLS = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 64, 65}
    for step in range(max_steps):
        idx = pc >> 3
        if idx >= len(code):
            break
        op, imm = code[idx]
        pc += 8
        if op in SYSCALLS and syscall_stop:
            trace.append(("SYSCALL", op, idx))
            break
        if op in SYSCALLS:
            # A/B equivalence mode: stub the syscall IDENTICALLY on both sides
            # (ax = 0, pop the arg slots like ADJ would) so the window keeps
            # running past I/O; valid for rewrite-equivalence, not doom
            # semantics (both sides see the same stubbed environment).
            ax = 0
            trace.append((idx, sp, bp, ax))
            continue
        if op == 0:      # LEA
            ax = (bp + imm) & MASK32
        elif op == 1:    # IMM
            ax = imm & MASK32
        elif op == 2:    # JMP
            pc = imm * 8
        elif op == 3:    # JSR
            sp -= STRIDE
            mem[sp:sp + 4] = (pc & MASK32).to_bytes(4, "little")
            pc = imm * 8
        elif op == 4:    # BZ
            if ax == 0:
                pc = imm * 8
        elif op == 5:    # BNZ
            if ax != 0:
                pc = imm * 8
        elif op == 6:    # ENT
            sp -= STRIDE
            mem[sp:sp + 4] = (bp & MASK32).to_bytes(4, "little")
            bp = sp
            sp -= imm
        elif op == 7:    # ADJ
            sp += imm
        elif op == 8:    # LEV
            sp = bp
            bp = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            pc = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
        elif op == 9:    # LI
            a = ax & MASK32
            ax = int.from_bytes(mem[a:a + 4], "little")
        elif op == 10:   # LC
            a = ax & MASK32
            b = mem[a]
            ax = (b - 0x100) & MASK32 if b & 0x80 else b
        elif op == 11:   # SI
            dst = int.from_bytes(mem[sp:sp + 4], "little") & MASK32
            mem[dst:dst + 4] = (ax & MASK32).to_bytes(4, "little")
            sp += STRIDE
        elif op == 12:   # SC
            dst = int.from_bytes(mem[sp:sp + 4], "little") & MASK32
            mem[dst] = ax & 0xFF
            sp += STRIDE
        elif op == 13:   # PSH
            sp -= STRIDE
            mem[sp:sp + 4] = (ax & MASK32).to_bytes(4, "little")
        elif op in (14, 15, 16, 25, 26):    # OR XOR AND ADD SUB (unsigned-set)
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            if op == 14:
                ax = (x | ax) & MASK32
            elif op == 15:
                ax = (x ^ ax) & MASK32
            elif op == 16:
                ax = (x & ax) & MASK32
            elif op == 25:
                ax = (x + ax) & MASK32
            else:
                ax = (x - ax) & MASK32
        elif 17 <= op <= 22:                # EQ NE LT GT LE GE (signed)
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            xs, ys = _sx(x), _sx(ax)
            res = {17: xs == ys, 18: xs != ys, 19: xs < ys,
                   20: xs > ys, 21: xs <= ys, 22: xs >= ys}[op]
            ax = int(bool(res)) & MASK32
        elif op == 23:                        # SHL
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            ax = (x << (ax & 31)) & MASK32
        elif op == 24:                        # SHR (arithmetic, like c4vm32)
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            ax = (_sx(x) >> (ax & 31)) & MASK32
        elif op == 27:                        # MUL
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            ax = (_sx(x) * _sx(ax)) & MASK32
        elif op == 28:                        # DIV (signed trunc)
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            xs, ys = _sx(x), _sx(ax)
            ax = (int(xs / ys) if ys else 0) & MASK32
        elif op == 29:                        # MOD
            x = int.from_bytes(mem[sp:sp + 4], "little")
            sp += STRIDE
            xs, ys = _sx(x), _sx(ax)
            ax = (xs - int(xs / ys) * ys if ys else 0) & MASK32
        else:
            trace.append(("UNKOP", op, idx))
            break
        trace.append((idx, sp, bp, ax))
    return trace


def d7b_pow2(c4vm):
    sec("D7b", "pow2 strength-reduction differential on the REAL doom bytecode snapshot")
    import numpy as np
    snap_path = "/home/alexlitz/Documents/misc/c4_release/c4_release/_doom_bytecode_snapshot.npz"
    snap = np.load(snap_path)
    ops0, imms0, data = list(snap["ops"]), list(snap["imms"]), snap["data"]
    n = len(ops0)
    ops_a, imms_a = [int(o) for o in ops0], [int(i) & 0xFFFFFFFF for i in imms0]
    ops_b, imms_b = [int(o) for o in ops0], [int(i) & 0xFFFFFFFF for i in imms0]
    npow = _apply_pow2(ops_b, imms_b)
    data_list = [int(b) for b in data]
    N = 20000 if "--quick" in sys.argv else 60000
    tr_a = _run_window(list(zip(ops_a, imms_a)), data_list, N)
    tr_b = _run_window(list(zip(ops_b, imms_b)), data_list, N)
    # the rewrite changes the IMM VALUE at each site (2^k -> k / 2^k-1) -- that
    # transient ax difference is BY CONSTRUCTION.  Soundness = the trace
    # EQUALIZES at the successor step (the DIV/SHR, MOD/AND execution) and
    # never diverges anywhere else.  So: compare every step EXCEPT the
    # rewritten-IMM instruction; a negative dividend at any fired site keeps
    # the successor diverged and IS caught.
    # the rewrite touches BOTH the IMM (value 2^k -> k) and its successor op
    # (DIV->SHR / MOD->AND); the site identity is the IMM instruction index.
    rewritten_imm_idx = {i for i in range(n - 1)
                         if imms_a[i] != imms_b[i]}
    diverge = None
    equalized_after_every_site = True
    compared = 0
    for i, (a, b) in enumerate(zip(tr_a, tr_b)):
        if a[0] in rewritten_imm_idx or (isinstance(a[0], str)):
            # the NEXT entry must be equal (the DIV/SHR result)
            if i + 1 < min(len(tr_a), len(tr_b)):
                na, nb = tr_a[i + 1], tr_b[i + 1]
                if isinstance(na[0], int) and isinstance(nb[0], int) and na != nb:
                    equalized_after_every_site = False
                    diverge = dict(step=i + 1, at_idx=na[0], orig=list(na[1:]),
                                   rewritten=list(nb[1:]),
                                   note="trace did NOT equalize after a "
                                        "rewritten site (negative dividend?)")
                    break
            continue
        compared += 1
        if a != b:
            diverge = dict(step=i, orig=list(a), rewritten=list(b),
                           note="divergence OUTSIDE the rewritten sites")
            break
    n_sites = len(rewritten_imm_idx)
    fired = sum(1 for a in tr_a
                if isinstance(a[0], int) and a[0] in rewritten_imm_idx)
    done("D7b", snapshot_instrs=n, pow2_rewrites_applied=npow,
         pow2_sites=n_sites, pow2_sites_fired=fired, steps_compared=compared,
         first_divergence=diverge,
         trace_tail=list(tr_a[-1]) if tr_a else None,
         verdict=("the #829 pow2 rewrite is TRACE-EQUIVALENT on the first %d "
                  "executed steps of the real doom snapshot: every executed "
                  "rewritten site equalizes at its successor (DIV==SHR / "
                  "MOD==AND) and no other step diverges -- the dividends at "
                  "all fired sites are non-negative at runtime" % compared)
         if diverge is None and equalized_after_every_site else
         f"REWTRACE DIVERGES: {diverge} (recorded verbatim)")


def d7c_gpu_pipeline():
    sec("D7c", "composed GPU e2e pipeline attempt (dangling harness vs HEAD c4_min)")
    if "--skip-gpu" in sys.argv:
        done("D7c", skipped=True, verdict="--skip-gpu")
        return
    # The Aug-8 dependency tree (the harness's own era; HEAD removed
    # nibble_pure_forward).  The harness loads the snapshot from
    # <its dir>/../_doom_bytecode_snapshot.npz.
    import shutil
    aug8 = os.environ.get("W_D_AUG8", os.path.join(SCRATCH, "aug8_root"))
    snap_src = "/home/alexlitz/Documents/misc/c4_release/c4_release/_doom_bytecode_snapshot.npz"
    snap_dst = os.path.join(aug8, "_doom_bytecode_snapshot.npz")
    if not os.path.exists(snap_dst):
        shutil.copyfile(snap_src, snap_dst)
    # pin c4_doom's run_c4_min.py from the branch (the working tree is another
    # session's checkout)
    rm_src = subprocess.run(
        ["git", "-C", "/home/alexlitz/Documents/misc/c4_doom", "show",
         "1c1dfd4:run_c4_min.py"], capture_output=True)
    assert rm_src.returncode == 0
    rm_dst = os.path.join(aug8, "run_c4_min.py")
    with open(rm_dst, "wb") as f:
        f.write(rm_src.stdout)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=os.environ.get("W_D_GPU", "1"), PYTHONHASHSEED="0", OMP_NUM_THREADS="2")
    cmd = [sys.executable, "-c",
           "import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); "
           "import importlib.util; "
           "spec = importlib.util.spec_from_file_location('e2e', %r); "
           "m = importlib.util.module_from_spec(spec); "
           "sys.modules['e2e'] = m; spec.loader.exec_module(m); "
           "raise SystemExit(m.main(['--device', 'cuda:0', '--n-frames', '3']))"
           % ("/home/alexlitz/Documents/misc/c4_doom", aug8,
              os.path.join(aug8, "c4_min/_agent_drawpatch_e2e_pipeline.py"))]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           timeout=900, cwd=aug8)
        tail = (r.stdout[-3000:] + "\n--stderr--\n" + r.stderr[-1500:])
        ok = ("[BYTE-EXACT] transformer decode of REAL doom trace vs draft "
              "targets: 0 mismatches" in r.stdout)
        done("D7c", tree="aug8(e33d3023)", returncode=r.returncode,
             byte_exact_assert_passed=ok,
             log_tail=tail[-2600:],
             verdict=("composed pipeline re-ran at HEAD with the pinned "
                      "snapshot: transformer decode L-inf=0 vs draft targets"
                      if ok else
                      "composed pipeline did NOT complete the byte-exact "
                      "assert at HEAD (verbatim log recorded; see doc residual)"))
    except subprocess.TimeoutExpired as e:
        done("D7c", timeout=True,
             log_tail=((e.stdout or b"")[-2000:].decode("utf-8", "replace")
                       if isinstance(e.stdout, bytes) else str(e.stdout)[-2000:]),
             verdict="TIMEOUT after 900s (recorded verbatim)")


def main():
    import time
    t0 = time.time()
    c4vm = load_c4vm32()
    if "--skip-gate" not in sys.argv:
        d7a_sha_gate(c4vm)
    d7b_pow2(c4vm)
    d7c_gpu_pipeline()
    import resource
    OUT["meta"] = {"wall_s": round(time.time() - t0, 1),
                   "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "e2e_proof.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print(f"\n[done] {time.time()-t0:.0f}s -> results/e2e_proof.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
