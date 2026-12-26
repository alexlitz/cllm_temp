"""(wave 16 integration) STATIC gate: on a CUDA build of torch the extension loader of the combined tree
(gpu_frames2.load_ext, which gained the ROCm branch's HIP path) names a module exactly as canonical's loader does -- the
same cache tag (source text + flags + versions) and the same compiler flags -- so every kernel module built and gated on
canonical is the one this tree loads.  Both loaders are called on the tree's static kernel sources (optionally on
generated sources in the extension cache) and on a probe source that contains each construct the HIP path rewrites; the compile itself is replaced by a
recorder (nothing is built).  *[draft -- AI-written, pending review]*
usage: extkey_identity.py --base-file gpu_frames2_base_00e91b029.py [--out X.json]"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
ap = argparse.ArgumentParser()
ap.add_argument("--base-file", required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--cache", type=int, default=0, help="also this many generated sources from the extension cache")
a = ap.parse_args()
real_cache = os.path.expanduser(os.environ.get("RV_EXT_DIR", "~/.cache/torch_extensions/rv_ca"))
tmp = tempfile.mkdtemp(prefix="extkey_", dir="/dev/shm")
os.environ["RV_EXT_DIR"] = tmp                      # (load_ext copies the source beside the build: not into the real cache)
import torch                                        # noqa: E402
import torch.utils.cpp_extension as CE              # noqa: E402

calls = []
CE.load = lambda **kw: calls.append((kw["name"], tuple(kw["extra_cuda_cflags"]), tuple(kw["extra_cflags"]))) or kw["name"]
import c4_min.minparam_frames.gpu_frames2 as NEW    # noqa: E402

spec = importlib.util.spec_from_file_location("c4_min.minparam_frames._gpu_frames2_base", a.base_file)
OLD = importlib.util.module_from_spec(spec)
OLD.__package__ = "c4_min.minparam_frames"
spec.loader.exec_module(OLD)
probe = Path(tmp) / "probe.cu"
probe.write_text("x = __shfl_xor_sync(0xffffffffu, a, b); y = __shfl_sync(0xffffffffu, a, b);\n"
                 "__ballot_sync(0xffffffffu, m); __all_sync(0xffffffffu, !act || g == g0);\n"
                 "unsigned peers = __match_any_sync(0xffffffffu, k);\nf<<<g, b>>>(x); else h<<<g, b>>>(y);\n")
# the probe, the tree's own static kernel sources, and (--cache N) up to N generated sources from the extension cache -- the
# cache sits on a disk that takes minutes to list on the loaded machine (the first submission of this job timed out there)
srcs = [str(probe)] + sorted(glob.glob(str(ROOT / "c4_min/minparam_frames/cuda/*.cu")))
n_tree = len(srcs) - 1
if a.cache:
    for d in sorted(os.listdir(real_cache))[:a.cache]:
        srcs += sorted(glob.glob(f"{real_cache}/{d}/*.cu"))[:1]
bad = []
for s in srcs:
    stem = "m" + str(len(calls))
    n0 = len(calls)
    x, y = NEW.load_ext(stem, s), OLD.load_ext(stem, s)
    if x != y or calls[n0] != calls[n0 + 1]:
        bad.append(dict(src=s, new=calls[n0], base=calls[n0 + 1]))
import shutil                                        # noqa: E402

shutil.rmtree(tmp, ignore_errors=True)
res = dict(torch=torch.__version__, cuda=torch.version.cuda, hip=getattr(torch.version, "hip", None), sources=len(srcs),
           differing=bad[:5], n_differing=len(bad))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res)[:1500])
if res["hip"] or not res["cuda"]:
    print("PROOF_RESULT: INCONCLUSIVE not a CUDA build of torch: the identity is claimed for the CUDA path only")
    raise SystemExit(1)
ok = not bad and len(srcs) >= 1
print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} extension name (cache tag) and compiler flags identical between the combined "
      f"tree's loader and canonical's on {len(srcs)} sources (1 probe with every construct the HIP path rewrites + "
      f"{n_tree} static kernel sources of the tree + {len(srcs) - 1 - n_tree} cached generated sources), torch {torch.__version__} "
      f"cuda {torch.version.cuda}")
raise SystemExit(0 if ok else 1)
