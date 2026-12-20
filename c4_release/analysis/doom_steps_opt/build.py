#!/usr/bin/env python3
"""Build E1M1 images (faithful / lean), optionally through the base-ISA bytecode optimizer.
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

Same source, same compiler (src/compiler.py via build_interactive_image.DoomCompiler), same
stdlib and heap-base rule as build_fidelity_image.sh / build_lean.py.  `--opt LEVEL` runs
src/c4opt.py on the compiler output before the image is written (opt-in; with no --opt the
image is byte-identical to the existing builders' output).  A sidecar JSON records the function
start indices (for the profiler) and the optimizer's statistics.

    python analysis/doom_steps_opt/build.py --src ~/c4_runs/steps_opt/doom_fidelity.c \
        --patches out,mem,loop --opt 2 --out X.c4img
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis" / "browser_doom"))
sys.path.insert(0, str(REPO / "analysis" / "frames_e1m1" / "lean"))
sys.path.insert(0, str(REPO))
import src.compiler  # noqa: E402,F401  (this checkout's compiler, before build_interactive_image
                     # puts the main checkout's c4_release first on sys.path)
from src import c4opt  # noqa: E402


def compile_src(src_text, stdlib_text):
    import build_interactive_image as B
    sys.setrecursionlimit(1_000_000)
    probe = B.DoomCompiler()
    probe.compile(src_text + "\n" + stdlib_text)
    gtop = max((s.value for s in probe.symbols.values()
                if getattr(s, "sclass", "") == "Glo"), default=0x20000)
    heap_base = max(((gtop + 0x10000) + 0xFFFF) & ~0xFFFF, 0x100000)
    stdlib2 = stdlib_text.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(heap_base)};")
    comp = B.DoomCompiler()
    bytecode, data = comp.compile(src_text + "\n" + stdlib2)
    funcs = {name: s.value for name, s in comp.symbols.items() if getattr(s, "sclass", "") == "Fun"
             and comp.function_defined.get(name, False)}
    glob = {name: s.value for name, s in comp.symbols.items() if getattr(s, "sclass", "") == "Glo"
            and name in ("screens",)}
    compile_src.globals = glob
    return bytecode, data, funcs, heap_base


def build(src_path, patches, out_path, opt=0, opt_disable=(), hot=(), negctl=""):
    import build_interactive_image as B
    import build_lean as BL
    src = Path(src_path).read_text()
    stdlib = (REPO / "src" / "stdlib" / "memory.c4").read_text()
    for p in patches:
        if p == "loop":
            src = BL.patch_loops(src)
            continue
        src = BL.apply(src, BL.PATCHES.get(p, []), p)
        stdlib = BL.apply(stdlib, BL.STDLIB_PATCHES.get(p, []), p + "/stdlib")
    if hot:
        sys.path.insert(0, str(HERE))
        import hot_patches as H
        src = H.apply_hot(src, hot)
    bytecode, data, funcs, heap_base = compile_src(src, stdlib)
    stats = None
    if opt:
        bytecode, fmap, stats = c4opt.optimize_words(bytecode, level=opt, disable=opt_disable,
                                                    return_map=True, negctl=negctl, adj_unit=8)
        funcs = {k: fmap[v] for k, v in funcs.items()}
    code = B.decode(bytecode)
    argc_at = B.compute_argc(code)
    B.write_image(str(out_path), code, data, argc_at)
    sha = hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
    side = dict(patches=list(patches), hot=list(hot), opt=opt, globals=getattr(compile_src, "globals", {}), negctl=negctl, opt_disable=list(opt_disable), image=str(out_path),
                sha256=sha, n_code=len(code), n_data=len(data), heap_base=hex(heap_base),
                source=str(src_path), source_sha256=hashlib.sha256(Path(src_path).read_bytes()).hexdigest(),
                opt_stats=stats, funcs=funcs)
    Path(str(out_path) + ".json").write_text(json.dumps(side, indent=0))
    return side


def screens0(img, compact=True):
    """screens[0] of an image: run the frame reference to the fd-0 read that detects frame 0 and read
    the global `screens` (address from the sidecar).  Deterministic: same image, same heap."""
    sys.path.insert(0, str(REPO))
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames import frref as FR
    side = json.loads(Path(str(img) + ".json").read_text())
    prog = EF.load_program(str(img), None, compact)
    tool = EF.make_tool("script", "word")
    fr = FR.FastRef(prog, tool)
    while not tool.frames:
        _, _, halted = fr.run(1 << 20)
        assert not halted
    return fr.mem.rw(fr.mem.rw(side["globals"]["screens"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="fidelity-patched port source")
    ap.add_argument("--patches", default="")
    ap.add_argument("--opt", type=int, default=0)
    ap.add_argument("--hot", default="", help="hot-loop source rewrites (hot_patches.py): span,col,fin,fdiv")
    ap.add_argument("--disable", default="", help="comma list of optimizer rules to switch off")
    ap.add_argument("--negctl", default="", help="negative control only: a deliberately WRONG optimizer rule")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    hot = tuple(x for x in a.hot.split(",") if x)
    if "finc=auto" in hot:
        # pass 1 without finc gives the (layout-identical) heap, hence screens[0]; pass 2 bakes it in
        build(a.src, [p for p in a.patches.split(",") if p], a.out, a.opt,
              tuple(x for x in a.disable.split(",") if x), tuple(x for x in hot if x != "finc=auto"), a.negctl)
        fb = screens0(a.out)
        hot = tuple(("finc=%d" % fb) if x == "finc=auto" else x for x in hot)
    r = build(a.src, [p for p in a.patches.split(",") if p], a.out, a.opt,
              tuple(x for x in a.disable.split(",") if x), hot, a.negctl)
    r = dict(r)
    r.pop("funcs")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
