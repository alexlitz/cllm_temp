#!/usr/bin/env python3
"""Measured attention margins of a v5 0.5B build on a battery (docs/BLOG_EVIDENCE_2026_12_23.md item 3a).
*[draft — AI-written, pending review]*

Lean sparse load only (fast_qwen05b.LeanVM from the .sparse.npz; nothing is densified), the v5
bounded-KV runner with eviction (unbounded_qwen05b.BoundedVM, as c4_min/run_v5_gate.py), plain
one-token loop, CPU float32.  Every program must stay byte-exact against the reference trace.

While it runs, the pre-softmax scores (nats) of three heads are read at EVERY row:

  memory CAM       L22 q-head 7, kv group 1 (analysis/rebuild_05b_v5/prove_memcam_v5.py)
  fetch readout    L1  q-head 6, kv group 0 (manifest `fetch_readout`)
  memory readout   L9  q-head 0, kv group 0 (manifest `memory_readout`)

Memory CAM, per generated query row.  Cached rows are classed from their pre-RoPE key: SINK (key
lane 22 non-zero: END / SEED / BOS / G_MNPE rows), KEY (content lanes 24..31 / 56..63 non-zero: a
stored byte), plain (zero key).  Sink is tested first (a sink row may
also carry content lanes).  If the top-scoring row is a KEY the row is a HIT: margin = its
score minus the best other row of any class, off_mass = 1 - its weight.  If it is a SINK (a read of
a never-written byte, or a row where the head is idle): margin = best sink minus best non-sink row,
off_mass = weight on non-sink rows.  Scores are the pre-softmax logits in nats.
Readouts, per query row: softmax weight on rows outside the 33-token prompt header (BOS + 32
anchors).

    python analysis/blog_evidence/margins_05b.py --npz ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz \
        --set corpus88 --out analysis/blog_evidence/results/margins_7621d7b1_corpus88.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
for _k, _v in [("USE_TF", "0"), ("USE_FLAX", "0"), ("HF_HUB_OFFLINE", "1")]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

MEMCAM = (22, 7)
N_ANCH = 32


class Stat:
    def __init__(self):
        self.n = 0
        self.min = {}
        self.max = {}
        self.arg = {}
        self.by_off = {}

    def add(self, where, **kv):
        self.n += 1
        if "margin" in kv:                      # per frame offset: [rows, min margin, min margin over mean? no: max off mass]
            o = self.by_off.setdefault(where.get("frame_offset"), [0, float("inf"), 0.0])
            o[0] += 1
            o[1] = min(o[1], float(kv["margin"]))
            o[2] = max(o[2], float(kv.get("max_off_mass", 0.0)))
        for k, v in kv.items():
            v = float(v)
            if k.startswith("max_"):
                if k not in self.max or v > self.max[k]:
                    self.max[k], self.arg[k] = v, where
            else:
                if k not in self.min or v < self.min[k]:
                    self.min[k], self.arg[k] = v, where

    def dump(self):
        return dict(rows=self.n, **{f"min_{k}": v for k, v in self.min.items()}, **self.max,
                    at={k: v for k, v in self.arg.items()},
                    by_frame_offset={str(k): dict(rows=v[0], min_margin=v[1], max_off_mass=v[2])
                                     for k, v in sorted(self.by_off.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--set", default="corpus88")
    ap.add_argument("--specs", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.npz = os.path.expanduser(a.npz)
    os.environ["LLMVM_05B_NPZ"] = a.npz
    torch.set_num_threads(a.threads)
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import run_v2_program_gate as G
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    meta = json.loads(open(a.npz + ".json").read())
    vm = FQ.LeanVM(npz=a.npz, device="cpu")
    bvm = UB.BoundedVM(vm, A, evict=True, jump=0, w_tail=70)
    fr, mr = meta["fetch_readout"], meta["memory_readout"]
    bvm.readout_group = (int(fr["layer"]), int(fr["kv_group"]))
    bvm.readout_layer = bvm.readout_group[0]
    heads = {MEMCAM: "memcam", (int(fr["layer"]), int(fr["q_head"])): "fetch_readout",
             (int(mr["layer"]), int(mr["q_head"])): "memory_readout"}
    layers = {L for L, _ in heads}

    # the scores: keep the last tensor handed to torch.softmax by BoundedVM.forward
    last = {}
    _softmax = torch.softmax

    def softmax(x, dim=-1, **kw):
        last["sc"] = x
        return _softmax(x, dim=dim, **kw)
    UB.torch.softmax = softmax

    stats = {k: Stat() for k in ("memcam_hit", "memcam_sink", "memcam_other", "fetch_readout_generated",
                                 "fetch_readout_prompt", "memory_readout_generated", "memory_readout_prompt")}
    ctx = dict(spec=None, prompt=0)

    class Rec:
        def append(self, item):
            L, g, members, rows, w = item
            if L not in layers:
                return
            hid = np.asarray(vm.layers[L]["heads"])[np.asarray(members)]
            m, S, n = w.shape
            sc = last["sc"].view(m, S, n)
            t0 = len(bvm.tokens)                       # tokens not yet extended: this call's first row
            c = bvm.caches[L][g]
            for j, h in enumerate(hid.tolist()):
                name = heads.get((L, int(h)))
                if name is None:
                    continue
                s = sc[j].to(torch.float64)            # [S, n]
                ww = torch.from_numpy(w[j]).to(torch.float64)
                for r in range(S):
                    row = t0 + r
                    where = dict(spec=ctx["spec"], token=row, frame_offset=(row - ctx["prompt"]) % 35
                                 if row >= ctx["prompt"] else None)
                    sr, wr = s[r], ww[r]
                    vis = torch.isfinite(sr)
                    if name == "memcam":
                        if row < ctx["prompt"]:
                            continue                   # prompt rows never read memory
                        Kp = c.Kp[:n]
                        sink = (Kp[:, 22] != 0) & vis
                        key = ((Kp[:, 24:32] != 0).any(dim=1) | (Kp[:, 56:64] != 0).any(dim=1)) & vis
                        top = int(torch.argmax(sr))
                        if bool(sink[top]):
                            rest = vis & ~sink
                            stats["memcam_sink"].add(where, margin=float(sr[sink].max() - sr[rest].max()) if bool(rest.any()) else float("inf"),
                                                     max_off_mass=float(wr[rest].sum()), max_cached_rows=n,
                                                     max_cached_keys=int((key & ~sink).sum()))
                        elif bool(key[top]):
                            others = vis.clone()
                            others[top] = False
                            best_sink = float(sr[sink].max()) if bool(sink.any()) else float("-inf")
                            best_key = float(sr[others & ~sink].max()) if bool((others & ~sink).any()) else float("-inf")
                            stats["memcam_hit"].add(where, margin=float(sr[top]) - max(best_sink, best_key),
                                                    margin_over_sink=float(sr[top]) - best_sink,
                                                    margin_over_other_keys=float(sr[top]) - best_key,
                                                    top_weight=float(wr[top]), max_off_mass=float(wr[others].sum()),
                                                    max_cached_rows=n, max_cached_keys=int((key & ~sink).sum()))
                        else:
                            stats["memcam_other"].add(where, margin=0.0)
                    else:
                        anch = torch.from_numpy(np.asarray(c.rows[:n]) <= N_ANCH) & vis
                        rest = vis & ~anch
                        key = name + ("_generated" if row >= ctx["prompt"] else "_prompt")
                        stats[key].add(where, header_rows_visible=int(anch.sum()), max_off_mass=float(wr[rest].sum()),
                                       max_other_rows=int(rest.sum()))

    jobs = [(s, G.program(s, A, V)) for s in a.specs]
    if a.set and not a.specs:
        jobs += [(f"{a.set}:{e['id']}", e["code"]) for e in FQ.entries_for(V, a.set, A)]
    if a.limit:
        jobs = jobs[:a.limit]
    rows = []
    t_all = time.time()
    for spec, code in jobs:
        trace = A.ref_steps(code, max_steps=a.max_steps)
        halted = bool(trace and trace[-1]["halt"])
        prompt = FX5.build_prompt(A, code, anchor_base=FX5.anchor_base_for(meta))
        expected = LRV.expected_tokens(A, trace, halted)
        ctx.update(spec=spec, prompt=len(prompt))
        bvm.record = Rec()
        out = bvm.run(prompt, code, len(expected) + 70, A.T_HALT)
        bad = FQ.first_diff(out, expected)
        ops = sorted({A.isa.NAMES[i.op] if hasattr(A, "isa") and hasattr(A.isa, "NAMES") else int(i.op) for i in code}, key=str)
        rows.append(dict(spec=spec, tokens=len(expected), exact=bad is None, first_bad=bad, ops=ops))
        print(json.dumps(rows[-1]), flush=True)
    rep = dict(npz=a.npz, weights_sha256=vm.info["state_dict_sha256"], nonzero=vm.info["nonzero"],
               execution="LeanVM (CSR, CPU float32) + BoundedVM eviction, plain one-token loop",
               battery=a.set if not a.specs else a.specs, programs=len(rows), exact=sum(r["exact"] for r in rows),
               tokens=sum(r["tokens"] for r in rows), seconds=round(time.time() - t_all, 1),
               heads={v: dict(layer=k[0], q_head=k[1]) for k, v in heads.items()},
               stats={k: s.dump() for k, s in stats.items()}, rows=rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
