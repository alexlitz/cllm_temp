"""trace the lane chain around the control's cell (CPU).  usage: chain.py ROOT mixed-plan CELLNAME"""
import os, sys
os.environ["PYTHONHASHSEED"] = "0"; os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = sys.argv[1]; kind = sys.argv[2]; cellname = sys.argv[3]
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "..", "hf_release/c4-vm-minflop")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
from c4_min.minparam_frames.core import Head
from c4_min.minparam_frames.proofs import check_roles as CR
from c4_min.minparam_frames.proofs import check_steps as CS
spec, plan = CR.build(kind)
from c4_min.minparam_frames.gen11 import Plan11
from c4_min.minparam_frames.gpu_frames8 import role_classes
from c4_min.minparam_frames.gpu_frames10 import step_classes10
from c4_min.minparam_frames.proofs import check_premise_h as PH
cl, _ = role_classes(spec, plan)
cm, F, forced = step_classes10(spec, plan, noforce=(kind != "fp32"))
P = Plan11(spec_info=(spec, cl, cm, F, plan))
cells = {x.name: x for s, L in enumerate(spec.sub) for x in L}
sli = {x.name: s for s, L in enumerate(spec.sub) for x in L}
skip, _ = PH.skip_fn(spec); fails = []
hb, _, _ = CR.head_bounds(spec, plan, skip, fails)
toks = CR.token_sets(spec)[("END", 0)]
ol = CS.opc_lanes(spec)
per = {}; snaps = {}
for o in ol:
    r, sn = CS.analyse_op(spec, plan, o, ol, F, toks, hb, fails); per[o], snaps[o] = r, sn

def show(n):
    x = cells[n]
    if isinstance(x, Head):
        print(f"   HEAD {n} (sub {sli[n]}) q={[(l, float(w)) for d in x.q for l, w in d[0]][:4]}...")
        return
    b = getattr(x, 'b', None)
    print(f"   {'f32' if plan.get(n)=='fp32' else 'f64'} step={int(x.step)} kind={x.kind} {n} (sub {sli[n]}) reads {[(l, round(float(w),4)) for l, w in x.w if float(w)!=0]} b={[round(float(v),4) for v in np.ravel(b)] if b is not None else None} gw {[(l, round(float(w),4)) for l, w in x.gw if float(w)!=0]} -> {[(l, round(float(w),4)) for l, w in x.out if float(w)!=0]}")

x = cells[cellname]
wl = [l for l, w in x.out if float(w) != 0.0]
rl = [l for l, w in x.w if float(w) != 0.0]
print("=== cell", cellname, "sub", sli[cellname]); show(cellname)
print("=== per-op status of its lanes on IMM (OPC_1): zero? live?")
po = per["OPC_1"]
zl = {l for l in spec.lanes if all(CR.is_zero_iv(st[l]) for st in snaps["OPC_1"])}
for l in wl + rl:
    print(f"   lane {l}: provably-zero-on-IMM={l in zl}  iv at sub {sli[cellname]}: {snaps['OPC_1'][sli[cellname]][l]}  final iv {snaps['OPC_1'][-1][l]}")
print("=== writers of its INPUT lanes:")
for l in rl:
    for s, L in enumerate(spec.sub):
        for c in L:
            if l in CR.writes(c):
                show(c.name) if not isinstance(c, Head) else print(f"   HEAD {c.name} (sub {s}) writes {l}")
print("=== readers of its OUTPUT lanes (all sublayers, M range and T):")
for l in wl:
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                rd = [1 for ll in CR.reads(c) if ll == l]
                if rd: print(f"   HEAD {c.name} (sub {s}) reads {l} (q/k/v)")
            else:
                if any(ll == l and float(w) != 0 for ll, w in list(c.w) + list(c.gw)):
                    show(c.name)
print("=== IMM class: is the cell in computed?", cellname in next(c for c in cm if c["name"] == "IMM")["computed"])
print("=== is its output lane in IMM live?", [l in next(c for c in cm if c["name"] == "IMM")["live"] for l in wl])
print("=== is its output lane an unembedding read?", {t: [l for l, _ in spec.unembed[t][0] if l in wl] for t in spec.out_ids if any(l in wl for l, _ in spec.unembed[t][0])})
print("=== forward trace from the cell's output lanes through IMM's incM / incT cells (depth-limited):")
imm = next(c for c in cm if c["name"] == "IMM")
incM2, incT2 = set(P.MT_step[imm["id"]]["incM"]), set(P.MT_step[imm["id"]]["incT"])
unemb = set(l for t in spec.out_ids for l, _ in spec.unembed[t][0])
emisV = set(P.kv_reads(P.emis, "V4"))
frontier = set(wl); seen = set(); depth = 0
while frontier and depth < 12:
    nxt = set()
    for s, L in enumerate(spec.sub):
        for c in L:
            if c.name in seen: continue
            rd = set(CR.reads(c))
            if not (rd & frontier): continue
            if isinstance(c, Head):
                if c.name in P.hslot: continue
                seen.add(c.name)
                print(f"   d{depth} HEAD {c.name} (sub {s}) reads {sorted(rd & frontier)}  [in IMM incM={c.name in incM2}]")
                continue
            if c.name not in incM2 and c.name not in incT2:
                continue
            seen.add(c.name)
            wr = set(CR.writes(c))
            tag = []
            if wr & unemb: tag.append("UNEMB")
            if wr & emisV: tag.append("EMIS-V")
            print(f"   d{depth} {'f32' if plan.get(c.name)=='fp32' else 'f64'} {c.name} (sub {s}) reads {sorted(rd & frontier)} -> {sorted(wr)} {tag}")
            nxt |= wr
    frontier = nxt - set(wl); depth += 1
print("=== writers of D0_lo / D0_hi:")
for ln in ("D0_lo", "D0_hi"):
    for s, L in enumerate(spec.sub):
        for c in L:
            if ln in CR.writes(c):
                show(c.name) if not isinstance(c, Head) else print(f"   HEAD {c.name} (sub {s}) writes {ln}")
print("=== D0_lo / D0_hi interval on IMM at the writing sublayer and final:")
for ln in ("D0_lo", "D0_hi"):
    for s in range(0, P.nsub, 2):
        iv = snaps["OPC_1"][s][ln]
        if iv != (0.0, 0.0, True): print(f"   {ln} at sub {s}: {iv}"); break
    print(f"   {ln} final: {snaps['OPC_1'][-1][ln]}")
