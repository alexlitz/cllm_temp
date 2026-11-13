#!/usr/bin/env python3
"""extract_stack.py -- W-D step 1: inventory + PINNED extraction of the realtime
Doom stack (analysis-only; NEVER modifies c4_doom or c4_release sources).

Every artifact of the realtime title-frame stack is pinned to an exact sha and
extracted (``git show``) into a job-scratch directory, hashed, and recorded in
``results/stack_inventory.json`` -- the machine-generated stack table the proof
doc's layer table cites.  The two repos' WORKING TREES are never touched.

Pins (found by the audit recorded in the doc):
  c4_doom   @ 1c1dfd4 task-doom-drawpatch-render-macro  (the DRAWPATCH frame pipeline)
  c4_release@ e33d3023 (dangling)  the DRAWPATCH op itself (doom_drawpatch.py, isa band)
            @ 07ba1985 (dangling)  the single-pipeline e2e harness
            @ 667984ba (dangling)  the fps harness
            @ 37908d7d (dangling)  the C4_FFN_FUSED_DOUT megachain kernels
            @ HEAD (minflop-canonical)  the composed kernels / sorted-KV read at HEAD

Reproduce:  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/extract_stack.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

C4_DOOM = "/home/alexlitz/Documents/misc/c4_doom"
C4_RELEASE_WT = os.path.abspath(os.path.join(HERE, "..", ".."))   # this worktree's c4_release

# job-scratch (per the campaign rules: code from branches is extracted to scratch,
# never written into either repo's working tree)
SCRATCH = os.environ.get("W_D_SCRATCH", "/home/alexlitz/.claude/jobs/89327063/tmp/wd")

DOOM_PIN = "1c1dfd4"                                            # c4_doom branch head
REL_PINS = {                                                     # c4_release dangling/HEAD
    "drawpatch_op": "e33d30231f53091c87cafee9ac528bcef8ff58db",
    "e2e_pipeline": "07ba1985b5f952bd0d91fa1135d44f4183bb6bf7",
    "fps_harness": "667984ba6c2a3f8c9d9dae5c479f5f73a76e40be",
    "fused_dout": "37908d7db658da36eeb9c0394be1f9ba9db6e8a2",
}

# what to extract:  (pin-key, repo, rev, in-repo path, scratch relpath)
EXTRACT = [
    ("doom_head",  C4_DOOM,        DOOM_PIN, "id_port/_doom_drawpatch_frame.py", "c4_doom/_doom_drawpatch_frame.py"),
    ("doom_head",  C4_DOOM,        DOOM_PIN, "id_port/c4vm32.py",                "c4_doom/c4vm32.py"),
    ("doom_head",  C4_DOOM,        DOOM_PIN, "id_port/doom_run.c",               "c4_doom/doom_run.c"),
    ("drawpatch_op", C4_RELEASE_WT, REL_PINS["drawpatch_op"],
     "c4_release/c4_min/doom_drawpatch.py",     "c4_min/doom_drawpatch.py"),
    ("drawpatch_op", C4_RELEASE_WT, REL_PINS["drawpatch_op"],
     "c4_release/c4_min/test_doom_drawpatch.py", "c4_min/test_doom_drawpatch.py"),
    ("drawpatch_op", C4_RELEASE_WT, REL_PINS["drawpatch_op"],
     "c4_release/c4_min/verify_drawpatch_onvm.py", "c4_min/verify_drawpatch_onvm.py"),
    ("drawpatch_op", C4_RELEASE_WT, REL_PINS["drawpatch_op"],
     "c4_release/c4_min/isa.py",                 "c4_min/isa_drawpatch.py"),
    ("e2e_pipeline", C4_RELEASE_WT, REL_PINS["e2e_pipeline"],
     "c4_release/c4_min/_agent_drawpatch_e2e_pipeline.py", "c4_min/_agent_drawpatch_e2e_pipeline.py"),
    ("fps_harness", C4_RELEASE_WT, REL_PINS["fps_harness"],
     "c4_release/c4_min/_agent_drawpatch_frame_fps.py",     "c4_min/_agent_drawpatch_frame_fps.py"),
    ("fused_dout", C4_RELEASE_WT, REL_PINS["fused_dout"],
     "c4_release/c4_min/fused_sparse_ffn.py", "c4_min/fused_sparse_ffn_dangling.py"),
    ("fused_dout", C4_RELEASE_WT, REL_PINS["fused_dout"],
     "c4_release/c4_min/fused_megablock.py",  "c4_min/fused_megablock_dangling.py"),
]

# HEAD (this worktree) files on the realtime path -- hashed in place, not extracted.
HEAD_FILES = [
    "c4_min/fused_sparse_ffn.py",
    "c4_min/fused_megablock.py",
    "c4_min/precomputed_schedule.py",
    "c4_min/pf_speculative.py",
    "c4_min/direct_cam_batched.py",
    "c4_min/direct_cam_read.py",
    "c4_min/hash_cam.py",
    "c4_min/faithful_single_dispatch.py",
    "c4_min/tight_attn_compose.py",
    "c4_min/lib_neural.py",
    "examples/clever_minflop_fp32_runtime.py",
    "examples/test_sorted_kv_read_equiv.py",
]


def _git_show(repo: str, rev: str, path: str) -> bytes:
    r = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"git show {rev}:{path} in {repo}: {r.stderr.decode()[:200]}")
    return r.stdout


def _rev_sha(repo: str, rev: str) -> str:
    r = subprocess.run(["git", "-C", repo, "rev-parse", rev], capture_output=True, text=True)
    return r.stdout.strip()


def extract_verbatim_c_functions(doom_run_c: bytes) -> dict:
    """Slice the TRUE function texts out of doom_run.c@pin by function name.

    Returns {name: text}.  The slicer is structural (name at a line start, take
    through the first balanced close at column 0), so the extracted text is
    verbatim -- provenance is machine-checked, not hand-copied."""
    lines = doom_run_c.decode("latin-1").splitlines()
    def slice_fun(name: str) -> str:
        # definition = a 'name' line whose parameter list is followed by '{'
        # (prototypes end in ');' -- skipped).
        starts = [i for i, ln in enumerate(lines) if ln.strip() == name]
        def_start = None
        for i in starts:
            j = i + 1
            saw_open = False
            saw_semi = False
            while j < len(lines) and j < i + 12:
                st = lines[j].strip()
                if st.endswith(");"):
                    saw_semi = True
                    break
                if "{" in st:
                    saw_open = True
                    break
                j += 1
            if saw_open and not saw_semi:
                def_start = i
                break
        assert def_start is not None, f"definition of {name} not found"
        s = def_start
        # include the return-type line above ('int' / 'void' / 'int *')
        if s > 0 and lines[s - 1].strip() in ("int", "void", "int *"):
            s -= 1
        # forward to the first '{', then to the matching '}' (brace count)
        i = s
        while "{" not in lines[i]:
            i += 1
        depth = 0
        j = i
        while True:
            depth += lines[j].count("{") - lines[j].count("}")
            if depth <= 0 and j >= i:
                break
            j += 1
        return "\n".join(lines[s:j + 1]) + "\n"

    out = {}
    for n in ("__rd32", "__rd16s", "__rd16", "M_AddToBox", "M_ClearBox",
              "V_MarkRect", "V_DrawPatch"):
        try:
            out[n] = slice_fun(n)
        except AssertionError:
            pass   # name not a standalone def line (e.g. M_ClearBox is one-line) -> skip
    # one-line defs: 'int M_ClearBox (int *box)' style -- slice by prefix scan
    for n in ("M_ClearBox", "__rd32", "__rd16s", "__rd16"):
        if n in out:
            continue
        for i, ln in enumerate(lines):
            if ln.startswith("int " + n):
                depth = 0
                j = i
                while True:
                    depth += lines[j].count("{") - lines[j].count("}")
                    if depth == 0 and "{" in "".join(lines[i:j + 1]):
                        break
                    j += 1
                out[n] = "\n".join(lines[i:j + 1]) + "\n"
                break
    return out


def main() -> int:
    os.makedirs(os.path.join(SCRATCH, "c4_min"), exist_ok=True)
    os.makedirs(os.path.join(SCRATCH, "c4_doom"), exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    inv = {"pins": {}, "extracted": [], "head_files": [], "verbatim_c": {},
           "verbatim_c_line_ranges": {}}

    inv["pins"]["c4_doom@1c1dfd4"] = _rev_sha(C4_DOOM, DOOM_PIN)
    for k, sha in REL_PINS.items():
        inv["pins"][f"c4_release@{sha[:8]}({k})"] = _rev_sha(C4_RELEASE_WT, sha)
    inv["pins"]["c4_release@HEAD"] = _rev_sha(C4_RELEASE_WT, "HEAD")

    for key, repo, rev, path, rel in EXTRACT:
        data = _git_show(repo, rev, path)
        out = os.path.join(SCRATCH, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(data)
        inv["extracted"].append({"stack_layer": key, "repo": repo, "rev": rev,
                                 "path": path, "scratch": out,
                                 "sha256": hashlib.sha256(data).hexdigest(),
                                 "bytes": len(data)})
    for rel in HEAD_FILES:
        p = os.path.join(C4_RELEASE_WT, rel)
        with open(p, "rb") as f:
            data = f.read()
        inv["head_files"].append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(),
                                  "bytes": len(data)})

    # make the scratch c4_min importable as a package (pinned isa.py -> isa.py)
    with open(os.path.join(SCRATCH, "c4_min/__init__.py"), "w") as f:
        f.write("# pinned-extraction scratch package (W-D)\n")
    isa_pinned = os.path.join(SCRATCH, "c4_min/isa_drawpatch.py")
    isa_dst = os.path.join(SCRATCH, "c4_min/isa.py")
    if os.path.exists(isa_pinned) and not os.path.exists(isa_dst):
        import shutil
        shutil.copyfile(isa_pinned, isa_dst)

    # verbatim C functions from the pinned doom_run.c
    src = open(os.path.join(SCRATCH, "c4_doom/doom_run.c"), "rb").read()
    funs = extract_verbatim_c_functions(src)
    vdir = os.path.join(SCRATCH, "c4_doom/verbatim")
    os.makedirs(vdir, exist_ok=True)
    for name, text in funs.items():
        with open(os.path.join(vdir, f"{name}.c"), "w") as f:
            f.write(text)
        inv["verbatim_c"][name] = {"sha256": hashlib.sha256(text.encode()).hexdigest(),
                                   "lines": len(text.splitlines())}
    # record the line range of V_DrawPatch in the pinned file for the doc
    lines = src.decode("latin-1").splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == "V_DrawPatch" and "(" in lines[i + 1]:
            inv["verbatim_c_line_ranges"]["V_DrawPatch"] = [i + 1, i + 66]
            break

    out_json = os.path.join(RES, "stack_inventory.json")
    with open(out_json, "w") as f:
        json.dump(inv, f, indent=1)
    print(f"[extract] {len(inv['extracted'])} pinned artifacts + "
          f"{len(inv['head_files'])} HEAD files + {len(inv['verbatim_c'])} verbatim C "
          f"functions -> {out_json}")
    print(f"[extract] scratch = {SCRATCH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
