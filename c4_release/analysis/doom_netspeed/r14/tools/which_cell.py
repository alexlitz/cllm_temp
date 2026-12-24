"""which float32 cell does netspeed_gate12.control_list pick for fp32_part_cell_removed_imm, and what is it? (CPU)"""
import os, sys, json
os.environ["PYTHONHASHSEED"] = "0"
os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "hf_release/c4-vm-minflop"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
from c4_min.minparam_frames.core import Head
from c4_min.minparam_frames.proofs import check_roles as CR
from c4_min.minparam_frames.proofs import check_steps as CS

kind = sys.argv[2] if len(sys.argv) > 2 else "mixed-plan"
spec, plan = CR.build(kind)
print("fingerprint", spec.fingerprint()[:16], "dtype", spec.dtype, "plan cells", len(plan) if plan else None)
from c4_min.minparam_frames.gen11 import Plan11, _part_names
from c4_min.minparam_frames.gpu_frames8 import role_classes
from c4_min.minparam_frames.gpu_frames10 import step_classes10
cl, _ = role_classes(spec, plan)
cm, F, forced = step_classes10(spec, plan, noforce=(kind != "fp32"))
P = Plan11(spec_info=(spec, cl, cm, F, plan))
cells = {x.name: (s, x) for s, L in enumerate(spec.sub) for x in L}
print("F (fetch sublayer)", F, "Be (emission sublayer)", P.Be, "step_ready", P.step_ready, "nsub", P.nsub)

imm = next(m for m in P.classes10 if m["name"] == "IMM")
st = P.MT_step[imm["id"]]
incM = sorted(st["incM"])
print("IMM class id", imm["id"], "ops", imm["ops"], "incM", len(incM), "needM", len(st["needM"]), "carry", st["carry"])
f32 = [n for n in incM if plan.get(n) == "fp32"]
f32step = [n for n in f32 if cells[n][1].step]
print("fp32 cells in incM:", len(f32), " step cells among them:", len(f32step))
f32m = next((n for n in incM if plan.get(n) == "fp32" and cells[n][1].step), None)
print("CONTROL PICKS:", f32m)

def describe(n):
    s, x = cells[n]
    print(f"--- cell {n}: sublayer {s}, step={x.step}, kind={getattr(x,'kind',None)}, plan={plan.get(n)}")
    print("   reads :", [(l, float(w)) for l, w in x.w if float(w) != 0.0])
    if getattr(x, "gw", None):
        print("   gate  :", [(l, float(w)) for l, w in x.gw if float(w) != 0.0])
    print("   writes:", [(l, float(w)) for l, w in x.out if float(w) != 0.0])
    print("   writes held in needM:", [(l, float(w)) for l, w in x.out if float(w) != 0.0 and l in st["needM"]])
    # which pack? sublayer's parts
    return s, x

s, x = describe(f32m)
# the sublayer's structure
print("=== sublayer", s, "units in order:")
for u in spec.sub[s]:
    if isinstance(u, Head):
        print("   HEAD", u.name)
    else:
        print(f"   {'f32' if plan.get(u.name)=='fp32' else 'f64'} step={int(u.step)} {u.name}  -> {[l for l, w in u.out if float(w)!=0]}")
# all fp32 step cells of every class, with the sublayer
print("=== fp32 step cells per class (count) and sublayers:")
for c in P.allc:
    stc = P.MT_step[c["id"]]
    fs = [n for n in sorted(stc["incM"]) if plan.get(n) == "fp32" and cells[n][1].step]
    subs = sorted({cells[n][0] for n in fs})
    print(f"   {c['name']:8s} incM={len(stc['incM']):4d} fp32={sum(1 for n in stc['incM'] if plan.get(n)=='fp32'):4d} fp32-step={len(fs):4d} sublayers={subs}")
# who reads the lane(s) the picked cell writes, downstream (in M step IMM: cells in incM at sublayer > s, and T)
wl = [l for l, w in x.out if float(w) != 0.0]
print("=== readers of", wl, "in IMM incM at sublayers > ", s)
for n in incM:
    s2, x2 = cells[n]
    if s2 > s and not isinstance(x2, Head):
        rd = [l for l, w in x2.w if float(w) != 0.0 and l in wl] + [l for l, w in x2.gw if l in wl]
        if rd:
            print(f"   {n} (sub {s2}) reads {rd}")
incT = sorted(st["incT"])
print("=== readers in T incT:")
for n in incT:
    s2, x2 = cells[n]
    if not isinstance(x2, Head):
        rd = [l for l, w in x2.w if float(w) != 0.0 and l in wl] + [l for l, w in x2.gw if l in wl]
        if rd:
            print(f"   {n} (sub {s2}) reads {rd}")
print("carry:", st["carry"], " picked-cell lanes in carry:", [l for l in wl if l in st["carry"]])
# the emission head's V map reads
print("emission head", P.emis, "V4 reads lanes that include picked lanes:", [l for l in P.kv_reads(P.emis, "V4") if l in wl])
