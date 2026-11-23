"""Load the pinned snapshot of the 0.5B lean runner (perf/canonical-fastpaths @ 49bb6372,
c4_min/fast_qwen05b.py) as a module, without touching the other worktree.

The snapshot is byte-identical to the blob at that commit (sha256 checked).  The only
change made at load time is the repository-root line, so that the package paths resolve
inside THIS worktree (same weights file: hf_release/llmvm-qwen2.5-0.5b/weights/
llmvm_qwen05b.sparse.npz, whose sha is checked by the callers)."""
from __future__ import annotations
import hashlib, os, sys, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = HERE / 'vendor/fast_qwen05b_49bb6372.py'
SNAP_SHA = 'b470686bad62a550bcd80ffaa26d2691c5891f04418c546c47e72328e2620ad6'
REPO = HERE.parents[2]                      # worktree root (contains c4_release/, hf_release/)
NPZ = REPO / 'hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz'


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    os.environ['PYTHONHASHSEED'] = '0'      # the snapshot re-execs otherwise; we set it up front
    src = SNAP.read_text()
    assert sha256(SNAP) == SNAP_SHA, 'snapshot changed'
    old = "ROOT = Path(__file__).resolve().parents[2]"
    assert src.count(old) == 1
    src = src.replace(old, f"ROOT = Path({str(REPO)!r})")
    src = src.replace("if os.environ.get('PYTHONHASHSEED') != '0':", "if False:")
    mod = types.ModuleType('fast_qwen05b_snapshot')
    mod.__file__ = str(REPO / 'c4_release/c4_min/fast_qwen05b.py')   # DEFAULT_MODEL resolves next to it
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(SNAP), 'exec'), mod.__dict__)
    return mod
