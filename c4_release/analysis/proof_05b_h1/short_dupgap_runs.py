"""BATTERY: latest-wins at the SHORT duplicate gaps the frame grammar allows
(8..14 tokens: a store frame's MEM key followed by the next frame's SI/SC early
key on the same byte), teacher-forced on the real llmvm-qwen2.5-0.5b v2 package
weights (state-dict sha256 asserted from the package manifest), CPU.

For every program: every emitted token is compared with the reference VM
(argmax of the teacher-forced forward == the reference token).  At L22 (the
memory CAM, q head 7 / kv group 1) the post-RMSNorm inputs of every row are
captured; key rows (G_MEME > 0.5) and load-query rows (LMQ > 0.5) are decoded
(address nibbles from the post-RoPE ADRB / MQB phasors, value from MBYTE signs),
and for every load query whose newest exact-match key T has an OLDER exact-match
key D with a different value, we record: the gap pos(T) - pos(D), the age, the
measured score difference s_T - s_D (nats, float64 from the captured fp32
inputs, real fp32 RoPE tables), the measured post-RoPE key phasor difference
max_n |k_D,n - k_T,n| (the quantity the correlated proof bounds by
|dghat| + 2 E_RAW) and the measured |k_n| - 1 amplitude error.

Shapes (A = 0x10000, v = 0x44332211 / 0x55667788, d = 1..3):
  sisi<d>  IMM A+d; PSH; IMM A; PSH; IMM v; SI; SI; loads    gap 11-d (8,9,10)
  sisc<d>  IMM A+d; PSH; IMM A; PSH; IMM v; SI; SC; loads    gap 11-d
  scsi<d>  IMM A; PSH; IMM A+d; PSH; IMM v; SC; SI; loads    gap 11+d (12,13,14)
  entsi    (mem[FFF0] = FFF4 via SI) IMM v; PSH; PSH; ENT 1; SI; loads   gap 11 (ENT value bp vs SI value ax)
then LI / LC loads of the overlapped bytes (gaps 32..38 between the two real keys).

  python analysis/proof_05b_h1/short_dupgap_runs.py [--dry] [--out OUT.json] [names...]
"""
import os, sys, json, time, hashlib
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "proof_05b_memread"))
import numpy as np

A0 = 0x10000
V1, V2 = 0x44332211, 0x55667788


def programs():
    from c4_min import isa
    P = isa.assemble
    out = {}
    tail = lambda addrs: sum(([("IMM", a), ("LC", 0)] for a in addrs), []) + [("IMM", A0), ("LI", 0), ("HALT", 0)]
    for d in (1, 2, 3):
        out[f"sisi{d}"] = P([("IMM", A0 + d), ("PSH", 0), ("IMM", A0), ("PSH", 0), ("IMM", V1),
                             ("SI", 0), ("SI", 0)] + tail([A0 + d, A0 + 3]))
        out[f"sisc{d}"] = P([("IMM", A0 + d), ("PSH", 0), ("IMM", A0), ("PSH", 0), ("IMM", V1),
                             ("SI", 0), ("SC", 0)] + tail([A0 + d]))
        out[f"scsi{d}"] = P([("IMM", A0), ("PSH", 0), ("IMM", A0 + d), ("PSH", 0), ("IMM", V1),
                             ("SC", 0), ("SI", 0)] + tail([A0 + d, A0 + d + 1]))
    out["entsi"] = P([("IMM", 0xFFF0), ("PSH", 0), ("IMM", 0xFFF4), ("SI", 0),
                      ("IMM", V2), ("PSH", 0), ("PSH", 0), ("ENT", 1), ("SI", 0),
                      ("IMM", 0xFFF4), ("LI", 0), ("IMM", 0xFFF5), ("LC", 0), ("HALT", 0)])
    return out


def main():
    args = sys.argv[1:]
    dry = "--dry" in args
    out_path = None
    if "--out" in args:
        i = args.index("--out"); out_path = args[i + 1]; del args[i:i + 2]
    args = [a for a in args if not a.startswith("--")]
    from c4_min import fast_qwen05b as FQ
    from c4_min import validate_autonomous_longrun as LRV
    A, V = FQ.load_A()
    progs = programs()
    names = args or list(progs)
    if dry:
        for nm in names:
            tr = A.ref_steps(progs[nm], max_steps=200)
            print(nm, len(tr), "steps, halted", bool(tr and tr[-1]["halt"]), "ax", [hex(s.get("ax", 0)) for s in tr][-4:])
        print("PROOF_RESULT: INCONCLUSIVE dry run"); return
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    from transformers import DynamicCache
    from memread_lib import W, HALF
    sys.path.insert(0, str(FQ.PKG))
    from llmvm_qwen05b import api
    man = json.loads((FQ.PKG / "build_manifest.json").read_text())
    assert man["state_dict_sha256"].startswith("8306321d"), man["state_dict_sha256"]
    model = api.load_sparse(FQ.NPZ)
    h = hashlib.sha256()
    for k, t in model.state_dict().items():
        h.update(k.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
    sd_sha = h.hexdigest()
    print("loaded package weights; state-dict sha256 (name+bytes order)", sd_sha[:16], "manifest", man["state_dict_sha256"][:16], flush=True)
    w = W(os.path.expanduser("~/c4_runs/rebuild_05b_v2/memread_weights_v2d"))   # band layout + RoPE tables of the v2 dump
    att = model.model.layers[22].self_attn
    Qw = att.q_proj.weight.detach().double().numpy()[7 * 64:8 * 64]
    Kw = att.k_proj.weight.detach().double().numpy()[64:128]
    assert np.array_equal(Qw, w.rows(22, "q_proj", 7 * 64, 8 * 64)) and np.array_equal(Kw, w.rows(22, "k_proj", 64, 128)), \
        "package L22 head-7 Q/K != the v2 dump"
    MEME, LMQ = w.band("G_MEME"), w.band("LMQ")
    ADRB = [w.band("ADRB", i) for i in range(16)]; MQB = [w.band("MQB", i) for i in range(16)]
    MBYTE = [w.band("MBYTE", i) for i in range(8)]
    C = w.z["cos"].astype(np.float64); S_ = w.z["sin"].astype(np.float64)
    grab = []
    hk = att.q_proj.register_forward_pre_hook(lambda m, i: grab.append(i[0][0].detach().double().cpu().numpy()))
    report = []
    t0 = time.time()
    for nm in names:
        code = progs[nm]
        tr = A.ref_steps(code, max_steps=400)
        halted = bool(tr and tr[-1]["halt"])
        prompt = A.build_prompt(code)
        exp = LRV.expected_tokens(A, tr, halted)
        ids = prompt + exp
        grab.clear()
        cache = DynamicCache(); preds = []
        with torch.no_grad():
            for s in range(0, len(ids), 256):
                o = model(input_ids=torch.tensor([ids[s:s + 256]]), past_key_values=cache, use_cache=True)
                preds.append(o.logits[0].argmax(-1).cpu())
        preds = torch.cat(preds).numpy(); idsa = np.array(ids)
        ok = preds[len(prompt) - 1:-1] == idsa[len(prompt):]
        x = np.concatenate(grab)                         # [T, 896] post-RMSNorm L22 input
        T = len(x); pos = np.arange(T)
        def rope(v):                                     # stock rotation, float64 on fp32 tables
            r, i = v[:, :HALF], v[:, HALF:]
            c, s = C[:T, :HALF], S_[:T, :HALF]
            return np.concatenate([r * c - i * s, i * c + r * s], 1)
        q = rope(x @ Qw.T); k = rope(x @ Kw.T)
        kph = k[:, 24:32] + 1j * k[:, 24 + HALF:32 + HALF]  # content phasors x G
        qph = q[:, 24:32] + 1j * q[:, 24 + HALF:32 + HALF]
        G = Qw[24, MQB[0]]
        dig = lambda ph: np.mod(np.round(np.angle(ph) * 16 / (2 * np.pi)), 16).astype(int)
        keys = np.nonzero(x[:, MEME] > 0.5)[0]; loads = np.nonzero(x[:, LMQ] > 0.5)[0]
        kaddr = {int(r): tuple(dig(kph[r])) for r in keys}
        kval = {int(r): tuple((x[r, MBYTE] > 0).astype(int)) for r in keys}
        pairs = []
        for r in loads:
            qa = tuple(dig(qph[r]))
            match = [kk for kk in keys if kk < r and kaddr[int(kk)] == qa]
            if len(match) < 2:
                continue
            t = int(match[-1])
            wrong = [kk for kk in match[:-1] if kval[int(kk)] != kval[t]]
            if not wrong:
                continue
            dpos = int(wrong[-1])
            st, sd = q[r] @ k[t] / 8.0, q[r] @ k[dpos] / 8.0
            scores = (k[:r + 1] @ q[r]) / 8.0
            wv = np.array([kval.get(int(j)) != kval[t] if int(j) in kval else False for j in range(r + 1)])
            pairs.append(dict(query=int(r), frame_row_q=int((r - len(prompt)) % 35), target=t, dup=dpos,
                              gap=t - dpos, age=int(r - t), s_T_minus_s_D_nats=float(st - sd),
                              wrong_key_mass=float(np.exp(scores[wv] - scores.max()).sum() / np.exp(scores - scores.max()).sum()),
                              max_dk=float(np.abs(kph[dpos] - kph[t]).max() / G),
                              max_amp_err=float(max(np.abs(np.abs(kph[t]) / G - 1).max(), np.abs(np.abs(kph[dpos]) / G - 1).max()))))
        rec = dict(name=nm, steps=len(tr), halted=halted, tokens=len(ids), emitted=int(ok.size), exact=int(ok.sum()),
                   first_bad=(int(np.argmin(ok)) if not ok.all() else None), dup_pairs=pairs)
        report.append(rec)
        print(json.dumps(dict(rec, dup_pairs=[(p["gap"], p["age"], round(p["s_T_minus_s_D_nats"], 2), p["max_dk"]) for p in pairs])),
              f"t={time.time() - t0:.0f}s", flush=True)
    hk.remove()
    allok = all(r["exact"] == r["emitted"] for r in report)
    gaps = sorted({p["gap"] for r in report for p in r["dup_pairs"]})
    summ = dict(state_dict_sha256=sd_sha, manifest_sha256=man["state_dict_sha256"], programs=len(report),
                all_exact=allok, gaps_exercised=gaps,
                min_margin_by_gap={str(g): min(p["s_T_minus_s_D_nats"] for r in report for p in r["dup_pairs"] if p["gap"] == g) for g in gaps},
                max_dk=max([p["max_dk"] for r in report for p in r["dup_pairs"]] or [0]),
                max_amp_err=max([p["max_amp_err"] for r in report for p in r["dup_pairs"]] or [0]))
    print(json.dumps(summ, indent=1))
    if out_path:
        json.dump(dict(summary=summ, runs=report), open(out_path, "w"), indent=1)
    if allok:
        print("PROOF_RESULT: INCONCLUSIVE BATTERY (not a proof): %d programs all tokens exact; short dup gaps exercised %s; "
              "min s_T-s_D by gap %s nats; max |k_D-k_T| %.2e" % (len(report), gaps, summ["min_margin_by_gap"], summ["max_dk"]))
    else:
        bad = [(r["name"], r["first_bad"]) for r in report if r["exact"] != r["emitted"]]
        print("PROOF_RESULT: REFUTED wrong token on the real weights: %s" % bad)
        sys.exit(1)


if __name__ == "__main__":
    main()
