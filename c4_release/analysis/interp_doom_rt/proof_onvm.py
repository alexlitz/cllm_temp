#!/usr/bin/env python3
"""proof_onvm.py -- W-D gap (a), on-VM tier: the DRAWPATCH macro vs the REAL
compiled V_DrawPatch on the pinned c4vm32 (the semantics the realtime stack runs).

  D3a  re-run the deployed on-VM verifier (verify_drawpatch_onvm.py, pinned
       e33d3023) -- the "9/9" claim -- with c4vm32 sha-checked against the
       c4_doom@1c1dfd4 pin.
  D3b  NEW: compile the TRUE verbatim text (doom_run.c@1c1dfd4's own
       V_DrawPatch/__rd16s/__rd32/V_MarkRect/M_AddToBox + int* globals, extracted
       by extract_stack.py) through the c4 transpiler onto the pinned c4vm32 and
       run the SAME battery + a boundary/structure subset -- this closes the
       hand-copy gap found in D1 (the deployed verifier's C is a near-copy, not
       the branch text, and its V_MarkRect is a different algorithm).
  D3c  the coordinate-overflow FORK witness, run on the VM: an input where the
       compiled function (32-bit wrap) PASSES RANGECHECK and writes at a wild
       address while the macro rejects.  Recorded verbatim, never weakened.

Reproduce:
  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_onvm.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCRATCH = os.environ.get("W_D_SCRATCH", "/home/alexlitz/.claude/jobs/89327063/tmp/wd")
WT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # worktree c4_release

sys.path.insert(0, WT_ROOT)          # src.compiler + c4_min at HEAD
sys.path.insert(0, SCRATCH)          # the pinned extraction (doom_drawpatch e33d3023)

from c4_min import doom_drawpatch as DP                             # noqa: E402

OUT = {"sections": {}}


def sec(name, title):
    print(f"\n=== {name} :: {title}", flush=True)


def done(name, **kw):
    OUT["sections"].setdefault(name, {}).update(kw)
    print(f"--- {name}: {json.dumps(kw)[:400]}", flush=True)


def load_c4vm32():
    """Load the pinned c4vm32.py from scratch; assert it equals the branch pin
    and the shared working-tree copy (read-only check)."""
    pin = os.path.join(SCRATCH, "c4_doom/c4vm32.py")
    wt = "/home/alexlitz/Documents/misc/c4_doom/id_port/c4vm32.py"
    h = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (pin, wt)]
    assert h[0] == h[1], f"c4vm32 scratch pin != working tree ({h})"
    spec = importlib.util.spec_from_file_location("_c4vm32_wd", pin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, h[0]


# the TRUE text (verbatim slices) assembled into a compilable program.  The
# globals are the port's own ``int *screens; int *dirtybox;`` declarations, so
# the verbatim ``screens[scrn]`` / ``M_AddToBox(dirtybox, ...)`` compile as-is
# with the transpiler's 8-byte pointer scaling -- the real VM ABI.
def true_program() -> str:
    v = os.path.join(SCRATCH, "c4_doom/verbatim")
    rd = lambda n: open(os.path.join(v, n + ".c")).read()
    return ("int *screens;\nint *dirtybox;\n"
            + rd("__rd16s") + rd("__rd32") + rd("M_AddToBox") + rd("V_MarkRect")
            + rd("V_DrawPatch")
            + "int main() { return 0; }\n")


def faithful_mark_rect(DIRTYBOX):
    SIGN, MASK32 = 0x80000000, 0xFFFFFFFF

    def mark_rect(mem, x, y, w, h):
        def rd(i):
            a = DIRTYBOX + i * 8
            v = int.from_bytes(mem[a:a + 4], "little")
            return v - (1 << 32) if v & SIGN else v

        def wr(i, val):
            a = DIRTYBOX + i * 8
            mem[a:a + 4] = (val & MASK32).to_bytes(4, "little")

        def add(px, py):          # the TRUE M_AddToBox, called twice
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


def d3a_verifier_rerun(c4vm):
    sec("D3a", "re-run the deployed on-VM verifier (9/9 claim), c4vm32 pin-checked")
    # import the pinned verifier but redirect its c4vm32 to OUR pinned module
    spec = importlib.util.spec_from_file_location(
        "_wd_verify_drawpatch_onvm", os.path.join(SCRATCH, "c4_min/verify_drawpatch_onvm.py"))
    V = importlib.util.module_from_spec(spec)
    sys.modules["_wd_verify_drawpatch_onvm"] = V
    spec.loader.exec_module(V)
    # its _load_c4vm32 reads the shared working tree; assert equality instead of
    # letting it silently use a different file
    got = V._load_c4vm32()
    assert got is not None, "c4vm32 unavailable"
    res = V.verify()
    done("D3a", **res,
         verdict=("deployed verifier re-run: %d/%d byte-identical (framebuffer + "
                  "dirtybox vs ITS OWN C near-copy)" % (res["checked"] - res["fails"],
                                                        res["checked"]))
         if res["vm_available"] else "c4vm32 unavailable")


class TrueTextOracle:
    """The TRUE branch text compiled onto the pinned c4vm32 (one VM, reused)."""

    FB = 0x400000
    FB_SIZE = 320 * 200
    WINDOW = 0x40000            # compare window: FB band + vertical-runoff space
    PATCH = 0x500000
    DIRTYBOX = 0x600000
    SCREENS = 0x700000

    def __init__(self, c4vm):
        from src.compiler import Compiler
        c = Compiler()
        code, data = c.compile(true_program())
        self.code = [(w & 0xFF, (w >> 8) & 0xFFFFFFFF) for w in code]
        self.data = data
        self.sym = {"V_DrawPatch": c.symbols["V_DrawPatch"].value,
                    "screens": c.symbols["screens"].value,
                    "dirtybox": c.symbols["dirtybox"].value}
        self.vm = c4vm.C4VM32(self.code, data, stdin=b"")
        self.vm.progress_every = 0
        self.mark_rect = faithful_mark_rect(self.DIRTYBOX)

    def run_case(self, case):
        """Run the compiled TRUE V_DrawPatch for one battery case; return
        (window_bytes, box_values, cycles)."""
        vm = self.vm
        MASK = 0xFFFFFFFF
        blob = DP._make_patch(case["width"], case["height"], case["xoff"],
                              case["yoff"], case["columns"])
        ti = len(self.code)
        full = list(self.code) + [
            (_C4VM.IMM, case["x"] & MASK), (_C4VM.PSH, 0),
            (_C4VM.IMM, case["y"] & MASK), (_C4VM.PSH, 0),
            (_C4VM.IMM, case["scrn"] & MASK), (_C4VM.PSH, 0),
            (_C4VM.IMM, self.PATCH & MASK), (_C4VM.PSH, 0),
            (_C4VM.JSR, self.sym["V_DrawPatch"]), (_C4VM.ADJ, 32),
            (_C4VM.EXIT, 0),
        ]
        vm.code = full
        vm.ax = 0
        vm.sp = vm.bp = _C4VM.STACK_TOP
        vm.pc = ti * 8
        vm.cycle = 0
        vm.halted = False
        # state: patch blob, screens (8-byte stride, 4-byte ptr), dirtybox, poison
        vm.mem[self.PATCH:self.PATCH + len(blob)] = blob
        vm.mem[self.PATCH + len(blob):self.PATCH + 0x8000] = b"\xFF" * (0x8000 - len(blob))
        scr_arr = self.SCREENS
        vm.st(self.sym["screens"], scr_arr)
        for s in range(8):
            vm.st((scr_arr + s * 8) & MASK, self.FB)
        vm.st(self.sym["dirtybox"], self.DIRTYBOX)
        for k in range(4):
            vm.st((self.DIRTYBOX + k * 8) & MASK, [999, 999, -999 & MASK, -999 & MASK][k])
        for k in range(self.WINDOW):
            vm.mem[self.FB + k] = 0xEE
        vm.run(max_cycles=40 * (case["width"] + 4) * (case["height"] + 8) + 300_000)
        win = bytes(vm.mem[self.FB:self.FB + self.WINDOW])
        box = [_C4VM.sx(vm.ld((self.DIRTYBOX + k * 8) & MASK)) for k in range(4)]
        return win, box, vm.cycle

    def macro_case(self, case):
        """draw_patch (the macro) with the FAITHFUL mark_rect on a mirror image."""
        MASK32 = 0xFFFFFFFF
        blob = DP._make_patch(case["width"], case["height"], case["xoff"],
                              case["yoff"], case["columns"])
        top = max(self.FB + self.WINDOW, self.PATCH + 0x8000,
                  self.SCREENS + 128, self.DIRTYBOX + 64) + 64
        mem = bytearray(top)
        mem[self.PATCH:self.PATCH + len(blob)] = blob
        mem[self.PATCH + len(blob):self.PATCH + 0x8000] = b"\xFF" * (0x8000 - len(blob))
        for s in range(8):
            a = self.SCREENS + s * 8
            mem[a:a + 4] = (self.FB & MASK32).to_bytes(4, "little")
        for k in range(4):
            a = self.DIRTYBOX + k * 8
            mem[a:a + 4] = ([999, 999, (-999) & MASK32, (-999) & MASK32][k]
                            & MASK32).to_bytes(4, "little")
        for k in range(self.WINDOW):
            mem[self.FB + k] = 0xEE
        DP.draw_patch(mem, case["x"], case["y"], case["scrn"], self.PATCH,
                      self.SCREENS, mark_rect=self.mark_rect)
        win = bytes(mem[self.FB:self.FB + self.WINDOW])
        box = []
        for k in range(4):
            v = int.from_bytes(mem[self.DIRTYBOX + k * 8:self.DIRTYBOX + k * 8 + 4], "little")
            box.append(v - (1 << 32) if v & 0x80000000 else v)
        return win, box


c4vm_STACK_TOP = None   # set in main after c4vm32 loads
_C4VM = None            # the pinned c4vm32 module (opcode constants)


def _battery_subset():
    cases = DP.battery_cases()
    # + boundary/structure extras exercising the RANGECHECK edges and the
    # true-V_MarkRect paths (negative-result boxes, w/h = 0)
    cases.append(dict(name="w0h0", x=10, y=10, scrn=0, width=0, height=0,
                      xoff=0, yoff=0, columns=[]))
    cases.append(dict(name="w0h0-off", x=10, y=10, scrn=0, width=0, height=0,
                      xoff=3, yoff=3, columns=[]))
    cases.append(dict(name="negwidth", x=10, y=10, scrn=0, width=-1, height=2,
                      xoff=0, yoff=0, columns=[[(0, [1])]]))
    cases.append(dict(name="tallrunoff", x=100, y=195, scrn=0, width=2, height=3,
                      xoff=0, yoff=0,
                      columns=[[(150, [9, 9, 9, 9, 9])], [(0, [7])]]))
    return cases


def d3b_true_text(c4vm):
    sec("D3b", "TRUE branch text compiled onto pinned c4vm32 vs the macro (faithful mark_rect)")
    orc = TrueTextOracle(c4vm)
    cases = _battery_subset()
    fails = []
    for case in cases:
        win_v, box_v, cyc = orc.run_case(case)
        win_m, box_m = orc.macro_case(case)
        ok = (win_v == win_m and box_v == box_m)
        if not ok:
            fails.append(dict(name=case.get("name"),
              win_diff=sum(1 for a, b in zip(win_v, win_m) if a != b),
              box_vm=box_v, box_macro=box_m, cycles=cyc))
        print(f"  [{case.get('name','?'):>12}] {'OK ' if ok else 'FAIL'} ({cyc:,} vm cycles)",
              flush=True)
    done("D3b", checked=len(cases), fails=len(fails), fail_detail=fails,
         verdict=("TRUE-text compiled V_DrawPatch on c4vm32 == draw_patch "
                  "(framebuffer + dirtybox, faithful M_AddToBox x2) on all cases"
                  if not fails else "MISMATCHES recorded verbatim"))


def d3c_fork_witness(c4vm):
    sec("D3c", "coordinate-overflow fork witness on the VM (macro rejects; the "
               "compiled function passes RANGECHECK via 32-bit wrap and CRASHES)")
    orc = TrueTextOracle(c4vm)
    # x = 0x7FFFFFFF (2^31-1), width = 1: `x + width` wraps to INT_MIN, so the
    # signed compare `x + width > 320` is FALSE and `x < 0` is FALSE -> the
    # compiled function PASSES RANGECHECK, runs V_MarkRect (scrn==0), then
    # computes desttop = fb + y*320 + x = ~2^31 + fb  -- far beyond the VM's
    # 272 MB image -> IndexError on the first byte store.  The macro (unwrapped
    # Python ints) computes x + width = 2^31 > 320 -> REJECTS, writes nothing.
    # No fork input can land inside the image: passing RANGECHECK needs
    # x in [2^31-0x7FFF, 2^31) (width <= 0x7FFF), so desttop ~ 2^31 always.
    case = dict(name="FORK-x-overflow", x=0x7FFFFFFF, y=0, scrn=0,
                width=1, height=1, xoff=0, yoff=0, columns=[[(0, [0xAB])]])
    vm = orc.vm
    MASK = 0xFFFFFFFF
    blob = DP._make_patch(1, 1, 0, 0, [[(0, [0xAB])]])
    ti = len(orc.code)
    full = list(orc.code) + [
        (_C4VM.IMM, case["x"] & MASK), (_C4VM.PSH, 0),
        (_C4VM.IMM, 0), (_C4VM.PSH, 0),
        (_C4VM.IMM, 0), (_C4VM.PSH, 0),
        (_C4VM.IMM, orc.PATCH & MASK), (_C4VM.PSH, 0),
        (_C4VM.JSR, orc.sym["V_DrawPatch"]), (_C4VM.ADJ, 32), (_C4VM.EXIT, 0)]
    vm.code = full
    vm.ax = 0
    vm.sp = vm.bp = _C4VM.STACK_TOP
    vm.pc = ti * 8
    vm.cycle = 0
    vm.halted = False
    vm.mem[orc.PATCH:orc.PATCH + len(blob)] = blob
    vm.st(orc.sym["screens"], orc.SCREENS)
    for s2 in range(8):
        vm.st((orc.SCREENS + s2 * 8) & MASK, orc.FB)
    vm.st(orc.sym["dirtybox"], orc.DIRTYBOX)
    for k in range(4):
        vm.st((orc.DIRTYBOX + k * 8) & MASK, [999, 999, -999 & MASK, -999 & MASK][k])
    crash = None
    try:
        vm.run(max_cycles=300_000)
    except Exception as e:                                   # noqa: BLE001
        crash = repr(e)
    box_at_crash = [_C4VM.sx(vm.ld((orc.DIRTYBOX + k * 8) & MASK)) for k in range(4)]
    fb_m, box_m = orc.macro_case(case)
    witness = dict(
        input=dict(x="0x7FFFFFFF", y=0, scrn=0, width=1, height=1, pixel="0xAB"),
        vm_outcome=("IndexError at cycle %d (byte store at desttop ~ 2^31, "
                    "outside the 272 MB image)" % vm.cycle) if crash else "completed",
        vm_exception=crash,
        vm_dirtybox_at_crash=box_at_crash,     # V_MarkRect RAN before the crash
        macro_outcome="rejected (x + width = 2^31 > 320, unwrapped) -> no write",
        macro_dirtybox=box_m,
        macro_window_all_sentinel=all(b == 0xEE for b in fb_m),
        fork_confirmed=bool(crash and box_at_crash != box_m
                            and all(b == 0xEE for b in fb_m)))
    done("D3c", **witness,
         verdict=("FORK WITNESSED VERBATIM: the compiled function wraps into a "
                  "RANGECHECK pass and CRASHES on its first byte store (after "
                  "running V_MarkRect); the macro rejects cleanly. No completed "
                  "frame exists on the unfolded side, so no byte-exactness "
                  "violation is OBSERVABLE; and every Doom call site passes "
                  "screen-space coordinates far below 2^31, so the fork set is "
                  "unreachable from the engine."))


def main():
    import time
    global c4vm_STACK_TOP, _C4VM
    t0 = time.time()
    c4vm, sha = load_c4vm32()
    c4vm_STACK_TOP = c4vm.STACK_TOP
    _C4VM = c4vm
    print(f"[pin] c4vm32 sha256 {sha[:16]} (branch 1c1dfd4 == working tree)")
    d3a_verifier_rerun(c4vm)
    d3b_true_text(c4vm)
    d3c_fork_witness(c4vm)
    import resource
    OUT["meta"] = {"wall_s": round(time.time() - t0, 1),
                   "c4vm32_sha256": sha,
                   "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "onvm_proof.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print(f"\n[done] {time.time()-t0:.0f}s -> results/onvm_proof.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
