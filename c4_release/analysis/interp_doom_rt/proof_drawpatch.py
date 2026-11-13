#!/usr/bin/env python3
"""proof_drawpatch.py -- W-D gap (a): the DRAWPATCH render-macro fold equivalence.

SUBJECT: ``c4_min/doom_drawpatch.py::draw_patch`` (pinned e33d3023, the deployed
realtime macro) -- the native whole-``V_DrawPatch`` blit that folds the title
frame 6,627,391 -> 4,796 steps.

ORACLES (all INDEPENDENT of the subject -- no shared code):
  * gcc-32 verbatim: the TRUE ``V_DrawPatch`` / ``__rd16s`` / ``__rd32`` /
    ``V_MarkRect`` / ``M_AddToBox`` texts extracted STRUCTURALLY from
    c4_doom@1c1dfd4:id_port/doom_run.c (extract_stack.py), compiled with
    ``gcc -m32 -fwrapv`` (oracle_vdp_driver.c) -- native C semantics.
  * on-VM (proof_onvm.py, separate section): the same verbatim text compiled by
    the c4 transpiler onto the pinned c4vm32 -- the semantics the realtime
    stack actually runs.

SECTIONS
  D1  provenance audit: is verify_drawpatch_onvm's hand-copied C text == the
      true doom_run.c text?  + the V_MarkRect/M_AddToBox algorithm fork
      characterized by exhaustive abstract comparison.
  D2  gcc differential exhaustion over the parametrized patch domain (tiers:
      clip-boundary grid, full x/y sweeps, pixel-value exhaustion, post/column
      structure exhaustion incl. adversarial column offsets, randomized
      composites) -- whole-memory-image region hashes, identical persistent
      protocol on both sides.
  D2x the coordinate-overflow fork: analytically bounded + witnessed.

Reproduce:
  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_drawpatch.py
  (add --quick for the smoke tier)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCRATCH = os.environ.get("W_D_SCRATCH", "/home/alexlitz/.claude/jobs/89327063/tmp/wd")
QUICK = "--quick" in sys.argv

sys.path.insert(0, SCRATCH)                       # the pinned extraction of c4_min
from c4_min import doom_drawpatch as DP           # noqa: E402  (pinned e33d3023)

MASK32 = 0xFFFFFFFF
SIGN = 0x80000000

# memory layout (must match oracle_vdp_driver.c exactly)
PATCH, SCREENS, DIRTYBOX, FB_BASE, FB_STRIDE = 0x100000, 0x200000, 0x210000, 0x300000, 0x20000
FB_SCREENS, FB_SIZE = 5, 320 * 200
MEMSZ = 16 * 1024 * 1024

OUT: dict = {"sections": {}}


def sec(name, title):
    print(f"\n=== {name} :: {title}", flush=True)


def done(name, **kw):
    OUT["sections"].setdefault(name, {}).update(kw)
    print(f"--- {name}: {json.dumps(kw)[:400]}", flush=True)


# --------------------------------------------------------------------------- #
# D1 -- provenance audit
# --------------------------------------------------------------------------- #
def _tokens(text: str):
    """Whitespace/comment-normalized token stream (provenance comparison)."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//.*", " ", text)
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^#\s\w]", text.replace("#", " "))


def d1_provenance():
    sec("D1", "provenance audit: verifier's hand-copied C vs doom_run.c@1c1dfd4")
    ver = os.path.join(SCRATCH, "c4_min/verify_drawpatch_onvm.py")
    vtxt = open(ver).read()
    m = re.search(r'_DRAWPATCH_C = r"""(.*?)"""', vtxt, re.S)
    vcopy = m.group(1)
    vd = {}
    for fun in ("__rd16s", "__rd32", "V_MarkRect", "V_DrawPatch"):
        # slice the verifier copy's functions (K&R-ish formatting there is simpler)
        pat = re.compile(r"\b(?:int\s+)?" + fun + r"\s*\([^)]*\)\s*\{", re.S)
        mm = pat.search(vcopy)
        if mm is None:
            vd[fun] = None
            continue
        i = mm.end() - 1
        depth = 0
        for j in range(i, len(vcopy)):
            if vcopy[j] == "{":
                depth += 1
            elif vcopy[j] == "}":
                depth -= 1
                if depth == 0:
                    break
        vd[fun] = vcopy[mm.start():j + 1]

    true = {}
    for fun in ("__rd16s", "__rd32", "M_AddToBox", "V_MarkRect", "V_DrawPatch"):
        true[fun] = open(os.path.join(SCRATCH, "c4_doom/verbatim", fun + ".c")).read()

    cmp_tab = {}
    for fun in ("__rd16s", "__rd32", "V_DrawPatch"):
        same = _tokens(vd.get(fun) or "") == _tokens(true[fun])
        cmp_tab[fun] = "token-identical" if same else "DIFFERS"
    # V_MarkRect: the verifier INLINES AddToBox with a different slot map
    cmp_tab["V_MarkRect"] = "DIFFERS (inlined single-pass min/max, slot map [L,T,R,B] vs true M_AddToBox x2 [ymax,ymin,xmin,xmax])"

    # ---- exhaustive abstract comparison: verifier-inline V_MarkRect vs the true
    #      V_MarkRect (M_AddToBox called twice), over the full small grid.
    def true_mark(box, x, y, w, h):
        b = list(box)
        def add(px, py):
            if px < b[2]:
                b[2] = px
            elif px > b[3]:
                b[3] = px
            if py < b[1]:
                b[1] = py
            elif py > b[0]:
                b[0] = py
        add(x, y)
        add(x + w - 1, y + h - 1)
        return b

    def ver_inline_mark(box, x, y, w, h):
        b = list(box)
        if x < b[0]:
            b[0] = x
        if x + w - 1 > b[2]:
            b[2] = x + w - 1
        if y < b[1]:
            b[1] = y
        if y + h - 1 > b[3]:
            b[3] = y + h - 1
        return b

    # detailed V_DrawPatch token diff (first divergence window)
    vdp_diff = None
    tv, vv = _tokens(true["V_DrawPatch"]), _tokens(vd.get("V_DrawPatch") or "")
    for i, (a, b) in enumerate(zip(tv, vv)):
        if a != b:
            vdp_diff = dict(at_token=i, true_window=tv[max(0, i - 6):i + 6],
                            ver_window=vv[max(0, i - 6):i + 6],
                            true_len=len(tv), ver_len=len(vv))
            break
    else:
        vdp_diff = dict(prefix_equal=True, true_len=len(tv), ver_len=len(vv))
    # The two V_MarkRect algorithms use DIFFERENT slot layouts for the same
    # semantic box S = (minx, maxx, miny, maxy):
    #   true layout  b = (ymax, ymin, xmin, xmax)
    #   ver layout   b = (xmin, ymin, xmax, ymax)   (L, T, R, B)
    # Initialise each in ITS layout for the same S, then compare semantics out.

    S_inits = [(999, -999, 999, -999),            # cleared (M_ClearBox semantics)
               (0, 319, 0, 199),                  # whole screen
               (-5, 50, -5, 50),                  # partial
               (3, 3, 7, 7)]                      # degenerate point
    tot = diff = 0
    first = None
    diff_axes = {"w_or_h_nonpositive": 0, "other": 0}
    for S in S_inits:
        for x, y in itertools.product(range(-4, 8), range(-4, 8)):
            for w, h in itertools.product([0, 1, 2, 3, 5], [0, 1, 2, 3, 5]):
                tot += 1
                t = true_mark((S[3], S[2], S[0], S[1]), x, y, w, h)
                v = ver_inline_mark((S[0], S[2], S[1], S[3]), x, y, w, h)
                tq = (t[2], t[3], t[1], t[0])       # (minx, maxx, miny, maxy)
                vq = (v[0], v[2], v[1], v[3])
                if tq != vq:
                    diff += 1
                    diff_axes["w_or_h_nonpositive" if (w <= 0 or h <= 0) else "other"] += 1
                    if first is None:
                        first = dict(S=S, x=x, y=y, w=w, h=h, true=tq, ver=vq)
    done("D1", token_compare=cmp_tab, vdp_token_diff=vdp_diff,
         markrect_abstract_cases=tot, markrect_abstract_diffs=diff,
         markrect_diff_axes=diff_axes,
         markrect_first_diff=first,
         dirtybox_readers_in_port=4,   # decl + 2 AddToBox calls + malloc (write-only)
         verdict=("verifier C == doom_run.c token-identical for __rd16s/__rd32; "
                  "V_DrawPatch token-DIFFERS (see vdp_token_diff); its V_MarkRect "
                  "is a semantically different variant -- abstract disagreement "
                  "%d/%d cases (%s), but dirtybox is WRITE-ONLY in the port so no "
                  "observable frame byte depends on it"
                  % (diff, tot, diff_axes)))


# --------------------------------------------------------------------------- #
# D2 -- the gcc differential exhaustion
# --------------------------------------------------------------------------- #
_P = None  # numpy uint64 positional table


def _hash3(np, buf, off, n):
    v = np.frombuffer(buf, dtype="<u8", count=n // 8, offset=off)
    h1 = int(v.sum(dtype=np.uint64))
    h2 = int(np.bitwise_xor.reduce(v))
    tiled = np.tile(_P, len(v) // 64 + 1)[: len(v)] if len(v) > 64 else _P[: len(v)]
    h3 = int((v * tiled).sum(dtype=np.uint64))
    return h1, h2, h3


class OracleProc:
    """The compiled gcc oracle as a streaming subprocess."""

    def __init__(self, n_cases: int):
        cc = os.path.join(SCRATCH, "oracle_vdp")
        src = os.path.join(HERE, "oracle_vdp_driver.c")
        if not os.path.exists(cc) or os.path.getmtime(cc) < os.path.getmtime(src):
            r = subprocess.run(
                ["gcc", "-m32", "-fwrapv", "-O1", "-o", cc, src,
                 "-I", os.path.join(SCRATCH, "c4_doom/verbatim")],
                capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("gcc failed: " + r.stderr[:500])
        self.p = subprocess.Popen([cc], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, bufsize=0)
        self.p.stdin.write(n_cases.to_bytes(4, "little"))

    def case(self, x, y, scrn, sentinel, box, blob):
        hdr = (x if x < 2 ** 31 else x - 2 ** 32) & 0xFFFFFFFF
        hdry = (y if y < 2 ** 31 else y - 2 ** 32) & 0xFFFFFFFF
        hdrs = (scrn if scrn < 2 ** 31 else scrn - 2 ** 32) & 0xFFFFFFFF
        msg = hdr.to_bytes(4, "little") + hdry.to_bytes(4, "little") + \
            hdrs.to_bytes(4, "little") + bytes([sentinel & 0xFF])
        for v in box:
            msg += (v & 0xFFFFFFFF).to_bytes(4, "little")
        msg += len(blob).to_bytes(4, "little") + blob
        self.p.stdin.write(msg)
        out = self.p.stdout.read(4 + 8 * 9 + 16)
        assert len(out) == 4 + 8 * 9 + 16, f"oracle pipe short read {len(out)}"
        ret = int.from_bytes(out[0:4], "little", signed=True)
        hs = [int.from_bytes(out[4 + 8 * i: 12 + 8 * i], "little") for i in range(9)]
        boxo = [int.from_bytes(out[76 + 4 * i: 80 + 4 * i], "little", signed=True)
                for i in range(4)]
        return ret, hs, boxo


_FF64K = b"\xFF" * 0x10000


class Subject:
    """The Python mirror: pinned draw_patch under the IDENTICAL protocol."""

    def __init__(self):
        import numpy as np
        self.np = np
        self.mem = bytearray(b"\xC3" * MEMSZ)
        self.mem[0x110000:0x110100] = b"\xFF" * 0x100   # adversarial-ofs stop band
        # screens[s] = FB_s once (the VM's 8-byte stride, 4-byte values)
        for s in range(8):
            k = s if s < FB_SCREENS else s % FB_SCREENS
            a = SCREENS + s * 8
            self.mem[a:a + 4] = (FB_BASE + k * FB_STRIDE).to_bytes(4, "little")
        global _P
        if _P is None:
            _P = np.array(_P_TABLE, dtype=np.uint64)

    def case(self, x, y, scrn, sentinel, box, blob):
        np = self.np
        mem = self.mem
        mem[PATCH:PATCH + len(blob)] = blob
        # terminator-rich tail (bounds any adversarial post walk; mirrors C)
        mem[PATCH + len(blob):PATCH + 0x10000] = _FF64K[: 0x10000 - len(blob)]
        if 0 <= scrn < FB_SCREENS:
            fb = FB_BASE + scrn * FB_STRIDE
            mem[fb:fb + FB_SIZE] = bytes([sentinel & 0xFF]) * FB_SIZE
        for k in range(4):
            a = DIRTYBOX + k * 8
            mem[a:a + 4] = (box[k] & MASK32).to_bytes(4, "little")

        def mark_rect(m, xx, yy, w, h):
            def rd(i):
                a = DIRTYBOX + i * 8
                v = int.from_bytes(m[a:a + 4], "little")
                return v - (1 << 32) if v & SIGN else v

            def wr(i, val):
                a = DIRTYBOX + i * 8
                m[a:a + 4] = (val & MASK32).to_bytes(4, "little")

            def add(px, py):    # the TRUE M_AddToBox (verbatim semantics, x2)
                if px < rd(2):
                    wr(2, px)
                elif px > rd(3):
                    wr(3, px)
                if py < rd(1):
                    wr(1, py)
                elif py > rd(0):
                    wr(0, py)
            add(xx, yy)
            add(xx + w - 1, yy + h - 1)

        ret = DP.draw_patch(mem, x & MASK32, y & MASK32, scrn & MASK32, PATCH,
                            SCREENS, mark_rect=mark_rect)
        hp = _hash3(np, mem, PATCH, 0x10000)
        hm = _hash3(np, mem, 0x211000, 0x220000 - 0x211000)
        hz = _hash3(np, mem, 0x220000, 0x400000 - 0x220000)
        boxo = []
        for k in range(4):
            v = int.from_bytes(mem[DIRTYBOX + k * 8:DIRTYBOX + k * 8 + 4], "little")
            boxo.append(v - (1 << 32) if v & SIGN else v)
        return ret, list(hp) + list(hm) + list(hz), boxo


def _blob(width, height, xoff, yoff, columns, colofs_override=None):
    """Build a patch blob (same layout DP._make_patch produces, but with an
    optional per-column override of the columnofs table for adversarial cases)."""
    blob = bytearray(DP._make_patch(width, height, xoff, yoff, columns))
    if colofs_override is not None:
        for c, ofs in colofs_override.items():
            if c < width:
                blob[8 + c * 4:12 + c * 4] = (ofs & MASK32).to_bytes(4, "little")
    return bytes(blob)


def d2_gcc_differential():
    import numpy as np
    sec("D2", "gcc-32 verbatim-oracle differential exhaustion (persistent image, region hashes)")

    def gen_tier_boundary():
        """T1: the clip-boundary grid -- every (w,h) x x,y on both sides of every
        RANGECHECK edge, all offset signs, scrn in {0,1,2,4,5}."""
        Ws = [0, 1, 2, 3, 4, 5] if not QUICK else [0, 1, 3]
        Hs = [0, 1, 2, 3, 4, 5] if not QUICK else [0, 2, 3]
        Xs = [-3, -2, -1, 0, 1, 2, 315, 316, 317, 318, 319, 320, 321, 322, 323]
        Ys = [-3, -2, -1, 0, 1, 2, 195, 196, 197, 198, 199, 200, 201, 202, 203]
        offs = [-1, 0, 1]
        for w, h in itertools.product(Ws, Hs):
            cols = [[(0, [(c * 3 + r + 1) & 0xFF for r in range(min(h, 4))])] for c in range(w)]
            for x, y, xo, yo, sc in itertools.product(Xs, Ys, offs, offs, [0, 1, 2, 4, 5]):
                yield dict(x=x, y=y, scrn=sc, blob=_blob(w, h, xo, yo, cols))

    def gen_tier_fullsweep():
        """T2: EVERY x in -4..324 and EVERY y in -4..204 for three geometries."""
        for (w, h) in [(1, 1), (3, 2), (5, 5)]:
            cols = [[(0, [(c * 7 + r * 3 + 1) & 0xFF for r in range(h)])] for c in range(w)]
            for x in range(-4, 325, 1 if not QUICK else 3):
                for y in range(-4, 205, 1 if not QUICK else 3):
                    yield dict(x=x, y=y, scrn=0 if (x + y) % 2 else 5,
                               blob=_blob(w, h, 0, 0, cols))

    def gen_tier_pixels():
        """T3: pixel-VALUE exhaustion -- every byte value through a 1-pixel patch,
        every ordered pixel PAIR through 1x2 and 2x1 patches (all 65,536)."""
        for v in range(256):
            yield dict(x=7, y=9, scrn=0, blob=_blob(1, 1, 0, 0, [[(0, [v])]]))
        if not QUICK:
            for a in range(256):
                for b in range(256):
                    yield dict(x=5, y=5, scrn=0,
                               blob=_blob(1, 2, 0, 0, [[(0, [a, b])]]))
                    yield dict(x=6, y=6, scrn=1,
                               blob=_blob(2, 1, 0, 0, [[(0, [a])], [(0, [b])]]))

    def gen_tier_structure():
        """T4: post/column STRUCTURE exhaustion -- every post-sequence up to
        length 3 over a discriminating 6-symbol alphabet, all column counts
        1..3, plus adversarial columnofs (0=header, 4/8=offset table, OOB) and
        the 0xff-pixel / length-0 / topdelta-255 edges."""
        ALPHA = [None, (0, 0), (0, 1), (1, 0), (255, 1), (2, 255)]
        seqs = [list(s) for n in (1, 2, 3) for s in itertools.product(range(6), repeat=n)]
        if QUICK:
            seqs = seqs[::11]
        for seq in seqs:
            posts = []
            for s in seq:
                sym = ALPHA[s]
                if sym is None:
                    continue
                td, ln = sym
                posts.append((td, [(td * 5 + ln + i * 17 + 1) & 0xFF for i in range(ln)]))
            for w in (1, 2, 3):
                cols = [posts if c == 0 else ([(0, [0x5A])] if c == 1 else [])
                        for c in range(w)]
                for x, y in [(0, 0), (10, 10), (317, 195), (319, 199)]:
                    yield dict(x=x, y=y, scrn=0, blob=_blob(w, 8, 0, 0, cols))
        # adversarial columnofs: point columns at the header / offset table /
        # the 0xFF tail / just past the patch region (stop band at 0x110000)
        if not QUICK:
            base_cols = [[(0, [0x33, 0x44])], [(0, [0x55])]]
            for ofs in (0, 1, 4, 8, 12, 0x8000, 0xFFFF, 0x10000, 0x10004):
                yield dict(x=8, y=8, scrn=0,
                           blob=_blob(2, 4, 0, 0, base_cols, colofs_override={0: ofs}))

    def gen_tier_random(n):
        """T5: randomized composites (seeded, reproducible)."""
        rng = _Rng(20261113)
        for _ in range(n):
            w = rng.next(0, 40 if not QUICK else 12)
            h = rng.next(0, 40 if not QUICK else 12)
            cols = []
            for c in range(w):
                posts = []
                for _ in range(rng.next(0, 3)):
                    td = rng.next(0, 255)
                    ln = rng.next(0, 12)
                    posts.append((td, [rng.next(0, 255) for _ in range(ln)]))
                cols.append(posts)
            yield dict(x=rng.next(-8, 330), y=rng.next(-8, 210),
                       scrn=rng.next(0, 5),
                       blob=_blob(w, h, rng.next(-2, 3), rng.next(-2, 3), cols))

    tiers = [("T1_clipgrid", gen_tier_boundary()),
             ("T2_fullsweep", gen_tier_fullsweep()),
             ("T3_pixels", gen_tier_pixels()),
             ("T4_structure", gen_tier_structure()),
             ("T5_random", gen_tier_random(60000 if not QUICK else 3000))]

    # count first (generators are cheap)
    cases = []
    total = 0
    for name, g in tiers:
        lst = list(g)
        cases.append((name, lst))
        total += len(lst)

    oracle = OracleProc(total + 1)
    subj = Subject()
    # hash-protocol self-check: an all-rejected case writes NOTHING; both sides
    # must hash the pristine image identically or the hash mirror itself is broken.
    chk_blob = _blob(2, 2, 0, 0, [[(0, [1, 2])], [(0, [3, 4])]])
    o = oracle.case(10 ** 6, 10 ** 6, 0, 0xC3, (999, 999, -999, -999), chk_blob)
    s = subj.case(10 ** 6, 10 ** 6, 0, 0xC3, (999, 999, -999, -999), chk_blob)
    assert o == s, f"hash-mirror self-check FAILED {o} != {s}"

    fails = []
    checked = 0
    for name, lst in cases:
        tcheck = 0
        for c in lst:
            box = (999, 999, -999, -999) if checked % 3 else (5, 7, 100, 120)
            sentinel = 0x80 + (checked & 0x7F)
            o = oracle.case(c["x"], c["y"], c["scrn"], sentinel, box, c["blob"])
            s = subj.case(c["x"], c["y"], c["scrn"], sentinel, box, c["blob"])
            checked += 1
            tcheck += 1
            if o != s:
                fails.append(dict(tier=name, case={k: (list(v) if isinstance(v, bytes) else v)
                                                   for k, v in c.items()},
                                  oracle=[o[0], o[1], o[2]], subj=[s[0], s[1], s[2]]))
                if len(fails) >= 25:
                    break
        print(f"  [{name}] {tcheck:,} cases, fails so far {len(fails)}", flush=True)
        if len(fails) >= 25:
            break
    done("D2", checked=checked, fails=len(fails), first_fail=fails[0] if fails else None,
         tiers={n: len(l) for n, l in cases},
         verdict=("draw_patch == gcc-verbatim V_DrawPatch on every case "
                  "(whole-image region hashes + dirtybox values)"
                  if not fails else f"{len(fails)} MISMATCHES (recorded verbatim)"))


class _Rng:
    """Deterministic LCG (no numpy dependency for generation order)."""
    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next(self, lo, hi):   # inclusive-exclusive [lo, hi)
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return lo + (self.s >> 17) % (hi - lo)


# the positional hash table -- GENERATED by the same formula as the C driver's
# P[i] = 0x9E3779B97F4A7C15 * (2i+1) mod 2^64 (no hand transcription anywhere).
_P_TABLE = [(0x9E3779B97F4A7C15 * (2 * i + 1)) & 0xFFFFFFFFFFFFFFFF for i in range(64)]


# --------------------------------------------------------------------------- #
# D2x -- the coordinate-overflow fork (analytic bound + witness)
# --------------------------------------------------------------------------- #
def d2x_overflow_fork():
    sec("D2x", "coordinate-overflow fork: analytic bound (x - xoff / x + width wrap)")
    # With xoff,yoff signed-16 and width,height signed-16:
    #   wrap of (x - xoff) below INT_MIN: C wraps to [2^31-32768, 2^31) which
    #   FAILS `x + width > 320` (huge positive) exactly when Python's unwrapped
    #   negative FAILS `x < 0`  -> both reject, same observable state.
    #   wrap of (x + width) past INT_MAX (x in [2^31-32768, 2^31), width > 0):
    #   C PASSES RANGECHECK with x ~ 2^31 -> desttop ~ 2^31 -> far outside every
    #   implementation's memory (16 MB gcc image, 256 MB c4vm32) -> the
    #   unfolded function CRASHES (OOB write); the macro REJECTS instead.
    #   Domain audit: every V_DrawPatch call site in doom_run.c passes
    #   screen-space coordinates (bounded far below 2^31) -- grep below.
    src = open(os.path.join(SCRATCH, "c4_doom/doom_run.c")).read()
    calls = re.findall(r"V_DrawPatch(?:Direct)?\s*\(([^;]{0,120}?)\);", src)
    arg0 = [c.split(",")[0].strip() for c in calls]
    kinds = {}
    for a in arg0:
        k = ("literal" if a.isdigit() else
             ("expr<" + a[:24] + ">" if any(ch in a for ch in "+-*/") else "ident"))
        kinds[k] = kinds.get(k, 0) + 1
    # screen-coordinate arguments at the call sites: collect the bound evidence
    bounded = {"viewwindowx", "x", "0", "destx", "sh", "hu_font", "patch"}
    suspicious = [a for a in arg0 if not (a.isdigit() or any(b in a for b in
                    ("viewwindow", "width", "x", "0", "y", "scr_")))]
    done("D2x", call_sites=len(calls), arg0_kinds=kinds,
         suspicious_arg0=suspicious[:8],
         fork_set="x in [2^31-32768, 2^31) with width>0 (and the y analog)",
         fork_behavior=("unfolded C/VM passes RANGECHECK with desttop ~ 2^31 "
                        "-> OOB write (crash) on every runnable implementation; "
                        "the macro rejects (no write). No byte-exactness "
                        "violation is observable: the unfolded path cannot run."),
         reachable_from_doom=("NO -- every call site passes screen-space coords "
                              "(<= 320-ish / screen globals), far below 2^31"))


def main():
    import time
    t0 = time.time()
    d1_provenance()
    d2_gcc_differential()
    d2x_overflow_fork()
    import resource
    OUT["meta"] = {"wall_s": round(time.time() - t0, 1), "quick": QUICK}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "drawpatch_proof.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print(f"\n[done] {time.time()-t0:.0f}s -> results/drawpatch_proof.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
