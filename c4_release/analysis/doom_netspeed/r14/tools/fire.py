"""which float32 cells of each float32 part FIRE (non-zero output) on the gate's rows (mixed, shard 0)?  v2 only (cuda).
For every program of shard 0 (gate order) the stream is run through v2 with its _ffn wrapped: before the original adds the
parts' outputs, the float32 part's unit outputs h are computed from the sublayer's INPUT registers exactly as v2 does, and
(h != 0) recorded per pack ("all" on step rows, "ns" on non-step rows).  Step rows are classed by the OPC lanes; byte rows
by their role lane (local index).  output: MC_OUT (fire.json)"""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, torch
from c4_min.minparam_frames import netspeed_gate11 as G11
from c4_min.minparam_frames.gen11 import _part_names
from c4_min.minparam_frames import codec as C, run as RR
from c4_min.minparam_frames.batch_u_check import get
from c4_min.minparam_frames.doom_gpu import make_runner
from c4_min.minparam_frames.gpu_frames14 import V14Runner
from c4_min.minparam_frames.netspeed_gate import cases
dev = os.environ.get("MC_DEV", "cuda:0")
spec, net = get("mixed-plan", "doom")
G2 = make_runner(net, dev, check=True, ev="v2")
G = V14Runner(net, dev=dev, evict=True, check=False)
P = G._p11
lanes = spec.lanes
opcl = sorted((l for l in spec.lanes if l.startswith("OPC_")), key=lambda l: int(l.split("_")[1]))
cls_of_op = {op: c["name"] for c in P.classes10 for op in c["ops"]}
rolel = P.lay
opc_idx = [lanes[l] for l in opcl]
role_idx = [lanes[l] for l in rolel]
li_of = {id(L): li for li, L in enumerate(G2.L)}
CAP = dict(on=False, chunks=[])
orig_ffn = G2._ffn
orig_feed = G2.feed_chunk


def ffn_wrap(self, L, X):
    if CAP["on"]:
        li = li_of[id(L)]
        stepm = X[self.step_idx] != 0
        for pi, (d, C_, cast) in enumerate(L["parts"]):
            if cast is None:
                continue
            for which, rows in (("all", torch.nonzero(stepm).squeeze(1)), ("ns", torch.nonzero(~stepm).squeeze(1))):
                g = d[which]
                if g is None or rows.numel() == 0:
                    continue
                allrows = rows.shape[0] == X.shape[1]
                Xp = (X[g["inl"]] if allrows else X[g["inl"].unsqueeze(1), rows.unsqueeze(0)]).to(cast).contiguous()
                pre = g["Win"](Xp, None)
                h = torch.zeros_like(pre)
                if g["relu"].numel():
                    h[g["relu"]] = torch.clamp(pre[g["relu"]], min=0.0)
                if g["lin"].numel():
                    h[g["lin"]] = pre[g["lin"]]
                if g["rnd"].numel():
                    h[g["rnd"]] = (pre[g["rnd"]] + C_) - C_
                if g["sw"].numel():
                    gg = g["Wg"](Xp, None)
                    h[g["sw"]] = (gg / (1.0 + torch.exp(-gg))) * pre[g["sw"]]
                CAP["chunks"][-1].setdefault(str(li), {})[which] = dict(fire=(h != 0).cpu().numpy(), rows=rows.cpu().numpy())
    return orig_ffn(L, X)


def feed_wrap(self, toks, positions=None, commit=True, record=False):
    if CAP["on"]:
        CAP["chunks"].append({})
    return orig_feed(toks, positions=positions, commit=commit, record=record)


G2._ffn = ffn_wrap.__get__(G2)
G2.feed_chunk = feed_wrap.__get__(G2)
todo = cases("both", "0/4", 2) + G11.char_micro()
todo = [x for x in todo if not x[0].startswith("c88:")] + [x for x in todo if x[0].startswith("c88:")]   # the controls' order
parts = {}
for li, L in enumerate(G2.L):
    if L is None or L["kind"] != "ffn":
        continue
    d32 = L["parts"][1][0]
    if d32["all"] is None:
        continue
    parts[str(li)] = dict(all=_part_names(spec, P.plan, li, "all", "float"), ns=_part_names(spec, P.plan, li, "ns", "float"),
                          C32=float(L["parts"][1][1]),
                          n_p64_all=int(L["parts"][0][0]["all"]["H"]) if L["parts"][0][0]["all"] is not None else -1,
                          n_p64_ns=int(L["parts"][0][0]["ns"]["H"]) if L["parts"][0][0]["ns"] is not None else -1)
print("fp32 parts (sublayer -> #all / #ns fp32 units):", {k: (len(v["all"]), len(v["ns"])) for k, v in parts.items()}, flush=True)
FIRE, FIRST, PROGROW, STEPS = {}, {}, {}, {}
t0 = time.time()
nprog = 0
for name, code in todo:
    prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
    if name.startswith("mic:"):
        CAP["on"] = False
        want, _ = G11.v2_stream(G2, prompt, C)
    else:
        ref, want = RR.reference_tokens(code)
        if ref["status"] != "halted":
            continue
        want = [t - C.VBASE for t in want]
    seq = prompt + want[:-1]
    CAP["on"] = True; CAP["chunks"] = []
    r2 = G11.run_seq(G2, seq, len(prompt), 280)
    CAP["on"] = False
    nprog += 1
    PROGROW[name] = len(seq)
    for ci, caps in enumerate(CAP["chunks"]):
        X2 = r2[ci][3]
        if ci > 0:
            for r in np.nonzero(X2[:, lanes["ROLE_END_0"]] != 0)[0]:
                hot = [opcl[j] for j in np.nonzero(X2[r, opc_idx] != 0)[0]]
                nm_ = cls_of_op[hot[0]] if len(hot) == 1 else "GENERIC"
                STEPS[nm_] = STEPS.get(nm_, 0) + 1
        opc = X2[:, opc_idx] != 0
        role = X2[:, role_idx] != 0
        for li, packs in caps.items():
            for which, pc in packs.items():
                fire = pc["fire"]; rows = pc["rows"]
                for r_i, r in enumerate(rows):
                    if which == "all":
                        hot = [opcl[j] for j in np.nonzero(opc[r])[0]]
                        key = ("step", cls_of_op[hot[0]] if len(hot) == 1 else "GENERIC", ci > 0)
                    else:
                        rl = [rolel[j] for j in np.nonzero(role[r])[0]]
                        L_ = rolel.index(rl[0]) if len(rl) == 1 else -1
                        key = ("byte", L_, ci > 0)
                    if not key[2]:
                        continue                   # the prompt chunk: no kernel rows
                    for u in np.nonzero(fire[:, r_i])[0]:
                        u = int(u)
                        D_ = FIRE.setdefault(li, {}).setdefault(which, {}).setdefault(key[:2], {})
                        D_[u] = D_.get(u, 0) + 1
                        FIRST.setdefault((li, which, key[0], key[1], u), (name, int(r2[ci][0] + r)))
    print(name, "rows", len(seq), f"{time.time() - t0:.0f}s", flush=True)
out = dict(fingerprint=spec.fingerprint()[:16], dev=dev, n_programs=nprog, parts=parts, prog_rows=PROGROW,
           incM={c["name"]: sorted(P.MT_step[c["id"]]["incM"]) for c in P.allc},
           incT={c["name"]: sorted(P.MT_step[c["id"]]["incT"]) for c in P.allc},
           M_rows={str(L): sorted(P.M_rows[L]["inc"]) for L in range(1, 35)},
           P_rows={str(L): sorted(P.P_rows[L]["inc"]) for L in range(1, 35)},
           P_step=sorted(P.P_step["inc"]), step_ready=P.step_ready, F=P.F, Be=P.Be,
           fire={str(li): {which: {f"{k[0]}:{k[1]}": {str(u): c for u, c in d.items()} for k, d in wh.items()}
                           for which, wh in d.items()} for li, d in FIRE.items()},
           first={"|".join(map(str, k)): v for k, v in FIRST.items()},
           seconds=round(time.time() - t0, 1))
json.dump(out, open(os.environ.get("MC_OUT", "/dev/shm/w14f/mc/fire.json"), "w"), indent=0, default=str)
print("step rows per class (stream chunks):", STEPS)
print("MC_FIRE_DONE", out["n_programs"], "programs", out["seconds"], "s")
