"""Certified interval forward (proof_complete_all/cif05b.py) on a v5 (bounded-KV) build.

  python cif_v5_run.py NPZ --set divgate --ids chained mul_wrap
  python cif_v5_run.py NPZ --set corpus88 --max-tokens 5000 --shard 0/16 --out R.json
  python cif_v5_run.py NPZ --set corpus88 --ids 425 --no-evict      # control: plain causal cache

What differs from the v2-v4 runner (cif_run.py):
  * the stream is the v5 one: BOS + 32 anchor tokens + program + seed (FX5.build_prompt), then the
    reference VM's trace (LRV.expected_tokens), exactly as c4_min/run_v5_gate.py feeds it;
  * the cache is the v5 bounded cache.  The eviction policy of c4_min/unbounded_qwen05b.BoundedVM is a
    function of the emitted tokens and the program only, so it is replayed here on the reference
    stream with a value-free stub forward (no model arithmetic), recording for every
    (layer, kv group, row j) the last row computed while j was cached.  cif05b.VIS then masks
    evicted keys for every later query.  In the induction of cif05b's theorem the emitted prefix
    equals the reference, so the host's eviction decisions are the replayed ones in every execution;
  * the reduced vocabulary covers every non-generic embedding row (v5 adds anchor rows past
    VBASE+307; I/O builds add more).  Every row outside the range is checked equal to row 0 here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                       # c4_release
CA = REPO / "analysis" / "proof_complete_all"
sys.path.insert(0, str(CA)); sys.path.insert(0, str(REPO / "analysis" / "proof_05b_step")); sys.path.insert(0, str(REPO))
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
BIG = np.iinfo(np.int64).max


def setup_weights(npz):
    import p05b_model as PM
    z = np.load(npz)
    meta = json.loads(bytes(z["meta"]).decode())
    rec = json.loads(Path(str(npz) + ".json").read_text())
    assert rec["sha256"] == meta["state_dict_sha256"], (rec["sha256"], meta["state_dict_sha256"])
    PM.NPZ, PM.SHA, PM.NONZERO = Path(npz), meta["state_dict_sha256"], meta["nonzero"]
    # reduced vocabulary: VBASE .. last non-generic row; every other row must equal row 0 (lemma V)
    m = meta["tensors"]["model.embed_tokens.weight"]
    idx, val = z[f"i{m['slot']}"], z[f"v{m['slot']}"]
    V, D = m["shape"]
    rows, cols = idx // D, idx % D
    ref = {(int(c), np.float32(v)) for r, c, v in zip(rows[rows == 0], cols[rows == 0], val[rows == 0])}
    sig = {}
    for r, c, v in zip(rows.tolist(), cols.tolist(), val.astype(np.float32).tolist()):
        sig.setdefault(r, set()).add((c, np.float32(v)))
    nongen = sorted(r for r, s in sig.items() if s != ref)
    nongen += [r for r in range(V) if r not in sig]          # all-zero rows are non-generic too
    assert min(nongen) >= PM.VBASE, min(nongen)
    nvm = max(nongen) - PM.VBASE + 1
    assert len(sig) + sum(1 for r in range(V) if r not in sig) == V
    PM.NVM, PM.OTHER = nvm, nvm
    return meta, rec, nvm


def rdo_specs(npz, rec, eps_src, k_online, anchor_ids):
    """Lemma RDO specs for both readouts (cif05b.rdo_override).  eps_src: 'eps:<float>' (exploration
    only, NOT a proof input) or 'queue:<tag>' = the PROVEN queue jobs v5mul-<tag>-readout-<which>-{0..3}of4
    (their output JSONs give E_robust; the verdicts and the weight hash in the claims are checked)."""
    import torch
    sys.path.insert(0, str(REPO / "analysis" / "rebuild_05b_v5"))
    import prove_readout as PRR
    import p05b_model as PM
    raw = PM._raw()
    inv = (1.0 / (1e6 ** (torch.arange(0, 64, 2, dtype=torch.int64).to(torch.float) / 64))).numpy().astype(np.float32)
    specs, src = {}, {}
    for which, key in (("fetch", "fetch_readout"), ("memory", "memory_readout")):
        r = rec.get(key) or {}
        if isinstance(r, str):
            import ast
            r = ast.literal_eval(r)
        layer, qh = int(r["layer"]), int(r["q_head"])
        ex = PRR.extract(npz, layer, qh)
        q = ex["q"].astype(np.float64)
        dims = np.nonzero(q)[0]
        sup = np.array(sorted(set(dims.tolist()) | set(((dims + 32) % 64).tolist())))
        K, V = ex["K"][1:33].astype(np.float64), ex["V"][1:33].astype(np.float64)
        Kp = np.abs(K) + np.abs(np.roll(K, 32, axis=1))                       # |k_d| + |k_partner(d)|
        q1 = float(np.abs(q).sum())
        smax = float((np.abs(q)[None, :] * Kp).sum(1).max()) / 8
        O = ex["O"].astype(np.float64)
        out = np.array(ex["out_lanes"])
        # o_proj: the out lanes are written by this head only
        idx, val, shape = raw[f"model.layers.{layer}.self_attn.o_proj.weight"]
        rr, cc = idx // shape[1], idx % shape[1]
        sel = np.isin(rr, out) & (val != 0)
        assert ((cc[sel] >= qh * 64) & (cc[sel] < (qh + 1) * 64)).all(), "another head writes a readout out lane"
        OV = (O @ V.T)[out]                                                    # [16, 32]
        p_up = math.exp(2 * smax) / 32
        lip = 2 * p_up * np.abs(OV).sum(1)
        # Soundness margin of the Lipschitz constant used by cif05b.rdo_override: along any score path with
        # |ds| <= 1e-3 (enforced there) the weights stay <= p_up e^{2e-3}, and |(O v-bar)_l| is the readout
        # output itself (|cos|, |sin| <= 1 + E), so the true constant is <= p_up e^{2e-3} sum_j |(O v_j)_l|
        # + 1 + E.  The constant used (2 p_up sum_j |(O v_j)_l|) must dominate it:
        assert np.all(lip >= p_up * math.exp(2e-3) * np.abs(OV).sum(1) + 1.001), (lip.min(), p_up)
        if eps_src.startswith("eps:"):
            eps, nlo, nhi, s = float(eps_src[4:]), 33, 1 << 24, "exploration value (not a proof input)"
        else:
            tag = eps_src.split(":", 1)[1]
            ids_, es, rngs = [], [], []
            for k in range(4):
                jid = f"v5mul-{tag}-readout-{which}-{k}of4"
                d = json.loads((Path.home() / "c4_runs/proof_queue/done" / f"{jid}.json").read_text())
                assert d["verdict"] == "PROVEN", (jid, d["verdict"])
                assert PM.SHA[:8] in d["claim"], (jid, d["claim"])
                o = json.loads(Path(d["cmd"].split("--out ")[1].split()[0]).read_text())
                es.append(o["E_robust"]); rngs.append(tuple(o["range"])); ids_.append(jid)
            rngs.sort()
            assert rngs[0][0] <= 33 and all(rngs[i][1] == rngs[i + 1][0] for i in range(3)), rngs
            eps, nlo, nhi, s = max(es), max(33, rngs[0][0]), rngs[-1][1], ",".join(ids_)
        specs[layer] = dict(which=which, head=qh, g=qh // 7, sup=sup, vd=np.array(ex["vd"]), out=out, q=q, K=K, V=V,
                            Kna=ex["Kna"].astype(np.float64), q1=q1, kabs=Kp, ds_a6=4 * 2.0 ** -22 * q1 * float(Kp.sum(1).max()) / 8,
                            k_online=k_online, lip=lip, oabs=np.abs(O[out][:, ex["vd"]]).sum(1), eps=eps, nlo=nlo, nhi=nhi, inv=inv[24:32], anchor_ids=anchor_ids)
        src[which] = dict(layer=layer, head=qh, eps=eps, range=[nlo, nhi], source=s, k_online=k_online,
                          lip_max=float(lip.max()), smax=smax)
    return specs, src


class _Cache:
    def __init__(self, key, rec):
        self.key, self.rec = key, rec
        self.rows = np.zeros(0, np.int64)
        self.n = 0
        self.K = np.zeros((0, 1)); self.V = np.zeros((0, 1))

    def append(self, rows):
        self.rows = np.concatenate([self.rows[:self.n], np.asarray(rows, np.int64)])
        self.n = len(self.rows)

    def keep(self, mask):
        idx = np.nonzero(mask[:self.n])[0]
        if len(idx) == self.n:
            return 0
        gone = np.setdiff1d(self.rows[:self.n], self.rows[idx])
        self.rec(self.key, gone)
        self.rows = self.rows[idx]
        d = self.n - len(idx)
        self.n = len(idx)
        return d


def visibility(prompt, code, expected, A, readout_group, evict=True):
    """replay BoundedVM's eviction on prompt + expected; returns {L: int64 [NKV, T]}."""
    from c4_min import unbounded_qwen05b as UB
    T = len(prompt) + len(expected)
    vis = {L: np.full((UB.NKV, T), BIG, np.int64) for L in range(UB.NL)}

    class Stub(UB.BoundedVM):
        def reset(self, prompt, code):
            fake = type("F", (), {})()
            fake.layers = [dict(kd=[[0], [0]], vd=[[0], [0]]) for _ in range(UB.NL)]
            fake.device, fake.dtype = "cpu", None
            self.vm = fake
            orig = UB.GroupCache
            UB.GroupCache = lambda *a, **k: None
            try:
                super().reset(prompt, code)
            finally:
                UB.GroupCache = orig

            def rec(key, gone):
                L, g = key
                vis[L][g, gone] = np.minimum(vis[L][g, gone], len(self.tokens) - 1)
            self.caches = [[_Cache((L, g), rec) for g in range(UB.NKV)] for L in range(UB.NL)]

        def forward(self, ids, all_positions=False):
            t0 = len(self.tokens)
            rows = np.arange(t0, t0 + len(ids))
            self.row_pos.extend(self.position(int(t)) + self.base for t in rows)
            for lay in self.caches:
                for c in lay:
                    c.append(rows)
            self.tokens.extend(int(i) for i in ids)
            return None

        def cached_floats(self):
            return 0

    b = Stub(None, A, evict=evict)
    b.readout_group = readout_group
    b.reset(prompt, code)
    b._prefill(prompt)
    for k in range(len(expected) - 1):          # rows of expected[0..-2]; the HALT row is never fed
        t = len(b.tokens)
        b.forward([expected[k]])
        b._after_row(t, 0)
    assert b.tokens == list(prompt) + list(expected[:-1])
    return vis, dict(max_cached=int(b.max_cached), live_bytes=len(b.latest))


def programs(which, A, V):
    from c4_min import isa
    from c4_min import fast_qwen05b as FQ
    if which == "divgate":
        from c4_min import validate_divmod_integrated as VD
        return [dict(id=n, desc=n, code=c) for n, (c, _) in sorted(VD.cases().items())]
    if which == "divmod":
        vals = [0, 1, 7, 0xFF, 0x100, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
        return [dict(id=f"{op}:{a_:#x}:{b_:#x}", desc=op,
                     code=isa.assemble([("IMM", a_), ("PSH", 0), ("IMM", b_), (op, 0), ("HALT", 0)]))
                for a_ in vals for b_ in vals for op in ("DIV", "MOD")]
    if which == "mem":
        sys.path.insert(0, str(REPO / "analysis" / "proof_05b_h1"))
        import short_dupgap_runs as SD
        out = [dict(id=n, desc=n, code=c) for n, c in SD.programs().items()]
        out.append(dict(id="chained", desc="chained", code=isa.assemble(
            [("IMM", 0xffffffff), ("PSH", 0), ("IMM", 3), ("DIV", 0), ("PSH", 0), ("IMM", 17), ("MOD", 0), ("HALT", 0)])))
        return out
    return [dict(id=str(e["id"]), desc=e["desc"], code=e["code"]) for e in FQ.entries_for(V, which, A)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--set", default="divgate")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--min-tokens", type=int, default=0)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-evict", action="store_true", help="control: plain causal cache (v5 is not exact without eviction)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--rdo", default="", help="lemma RDO: 'queue:<tag>' (PROVEN readout jobs) or 'eps:<E>' (exploration)")
    ap.add_argument("--rdo-online", type=int, default=0, help="A4 online-rescale count k per readout term (0 = exact-max tier)")
    ap.add_argument("--stream", type=int, default=0, help="segment size S: streamed certifier (proof_complete_all/cif_stream.py), "
                    "memory O(S + cached rows) instead of O(T)")
    ap.add_argument("--ckpt-dir", default="", help="--stream: checkpoint directory (a run resumes its own checkpoint)")
    ap.add_argument("--ckpt-every", type=float, default=600.0)
    ap.add_argument("--budget-s", type=float, default=0, help="--stream: stop after this many seconds with a checkpoint (INCONCLUSIVE: resubmit to continue)")
    ap.add_argument("--compare", action="store_true", help="--stream: also run the whole-stream certifier and compare per-position margins (TEST)")
    ap.add_argument("--margins", default="", help="write per-position margins (npz) here")
    a = ap.parse_args()
    npz = str(Path(a.npz).expanduser().resolve())
    os.environ["LLMVM_05B_NPZ"] = npz
    meta, rec, nvm = setup_weights(npz)
    import p05b_model as PM
    import cif05b as C
    from c4_min import fast_qwen05b as FQ
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    fr = rec.get("fetch_readout") or {}
    if isinstance(fr, str):
        import ast
        fr = ast.literal_eval(fr)
    readout_group = (int(fr.get("layer", 1)), int(fr.get("kv_group", 0)))
    abase = FX5.anchor_base_for(rec)
    npz_sha = hashlib.sha256(Path(npz).read_bytes()).hexdigest()
    progs = []
    for e in programs(a.set, A, V):
        trace = A.ref_steps(e["code"], max_steps=a.max_steps)
        if not (trace and trace[-1]["halt"]):
            continue
        prompt = FX5.build_prompt(A, e["code"], anchor_base=abase)
        expected = LRV.expected_tokens(A, trace, True)
        progs.append(dict(e, prompt=prompt, expected=expected, n=len(prompt) + len(expected)))
    progs.sort(key=lambda p: (p["n"], p["id"]))
    if a.ids:
        progs = [p for p in progs if p["id"] in set(a.ids)]
    if a.max_tokens:
        progs = [p for p in progs if p["n"] <= a.max_tokens]
    if a.min_tokens:
        progs = [p for p in progs if p["n"] > a.min_tokens]
    i, n = map(int, a.shard.split("/"))
    progs = progs[i::n]
    t0 = time.time()
    cif = C.CIF()
    rdo_src = None
    if a.rdo and progs:
        C.RDO, rdo_src = rdo_specs(npz, rec, a.rdo, a.rdo_online, progs[0]["prompt"][1:33])
        print(f"[cif-v5] lemma RDO: {json.dumps(rdo_src)}", flush=True)
    print(f"[cif-v5] weights sha256 {PM.SHA} npz {npz_sha[:16]} reduced vocab {nvm}+1 readout {readout_group} "
          f"evict {not a.no_evict} set {a.set} shard {a.shard}: {len(progs)} programs, {sum(p['n'] for p in progs)} tokens", flush=True)
    rows, bad = [], []
    for p in progs:
        t = time.time()
        vis, vinfo = visibility(p["prompt"], p["code"], p["expected"], A, readout_group, evict=not a.no_evict)
        C.VIS = None if a.no_evict else vis
        ids = list(p["prompt"]) + list(p["expected"])
        log = (lambda m: print("   ", m, flush=True)) if a.verbose else None
        cmp_ = None
        if a.stream:
            import cif_stream as CS
            ck = ""
            if a.ckpt_dir:
                Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True)
                ck = str(Path(a.ckpt_dir) / f"{PM.SHA[:8]}_{a.set}_{p['id']}_s{a.stream}.ckpt")
            slog = lambda m: print("   ", m, flush=True)
            r = CS.certify_stream(cif, ids, len(p["prompt"]), seg=a.stream, log=slog, ckpt=ck or None, ckpt_every=a.ckpt_every,
                                  extra=f"rdo={a.rdo}|k={a.rdo_online}|evict={not a.no_evict}", budget_s=a.budget_s or None)
            if not r["complete"]:
                print(f"PROOF_RESULT: INCONCLUSIVE time budget reached: program {p['id']} rows done {r['rows_done']} of {len(ids)} "
                      f"(checkpoint {ck}); resubmit the same command to continue")
                sys.exit(2)
            if a.compare:
                r0 = C.certify(cif, ids, len(p["prompt"]), log=log)
                m1, m0 = r["margins"], r0["margins"]
                fin = np.isfinite(m0) & np.isfinite(m1)
                rel = float(np.max(np.abs(m1[fin] - m0[fin]) / np.maximum(1.0, np.abs(m0[fin])))) if fin.any() else 0.0
                cmp_ = dict(same_bad=r["bad"] == r0["bad"], max_rel_margin_diff=rel,
                            n_nonfinite_mismatch=int((np.isfinite(m0) != np.isfinite(m1)).sum()),
                            whole_min_margin=r0["min_margin"], whole_bad=r0["bad"][:20], whole_snap=r0["stats"].get("snap"),
                            whole_gen=r0["stats"].get("gen"), whole_rdo={k: v for k, v in r0["stats"].items() if k.startswith("rdo")})
        else:
            r = C.certify(cif, ids, len(p["prompt"]), log=log)
        if a.margins:
            np.savez_compressed(a.margins + f".{p['id']}.npz", margins=r["margins"])
        row = dict(id=p["id"], desc=p["desc"], tokens=len(ids), prompt=len(p["prompt"]), positions=r["positions"],
                   n_bad=r["n_bad"], bad=r["bad"], min_margin=r["min_margin"], max_head_radius=r["max_head_radius"],
                   seconds=round(time.time() - t, 1), max_cached=vinfo["max_cached"], live_bytes=vinfo["live_bytes"],
                   attn={k: v for k, v in r["stats"].items() if k.startswith("attn")},
                   snap=r["stats"].get("snap"), gen=r["stats"].get("gen"),
                   rdo={k: v for k, v in r["stats"].items() if k.startswith("rdo")})
        if a.stream:
            row.update(stream=a.stream, max_keys=r["max_keys"], resumed_from=r["resumed_from"], seconds_all_runs=round(r["seconds"], 1))
        if cmp_ is not None:
            row["compare"] = cmp_
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "attn"}, default=float), flush=True)
        if r["n_bad"]:
            bad.append(row)
        if a.out:   # checkpoint after every program
            Path(a.out).write_text(json.dumps(dict(weights_sha256=PM.SHA, rows=rows, partial=True), indent=1, default=float))
    res = dict(weights_sha256=PM.SHA, npz_sha256=npz_sha, set=a.set, shard=a.shard, max_tokens=a.max_tokens,
               min_tokens=a.min_tokens, evict=not a.no_evict, rdo=rdo_src, ids=[p["id"] for p in progs], rows=rows, stream=a.stream,
               seconds=round(time.time() - t0, 1),
               eps=dict(EPS_RS=C.EPS_RS, EPS_EXP=C.EPS_EXP, EPS_SILU=C.EPS_SILU, EPS_TRIG=C.EPS_TRIG, HARD_TINY=C.HARD_TINY))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    pos = sum(r["positions"] for r in rows)
    if a.compare:
        cm = [r["compare"] for r in rows]
        okc = all(c["same_bad"] and c["n_nonfinite_mismatch"] == 0 and c["max_rel_margin_diff"] <= 1e-6 for c in cm)
        print(f"PROOF_RESULT: {'PROVEN TEST PASS' if okc else 'REFUTED'} streamed (segment {a.stream}) vs whole-stream certifier on weights {PM.SHA[:8]}, "
              f"{len(rows)} programs ({' '.join(r['id'] for r in rows)}), {pos} positions: same uncertified sets {all(c['same_bad'] for c in cm)}, "
              f"non-finite mismatches {sum(c['n_nonfinite_mismatch'] for c in cm)}, max relative margin difference {max(c['max_rel_margin_diff'] for c in cm):.3g}")
        sys.exit(0 if okc else 1)
    if bad:
        b = bad[0]
        print(f"PROOF_RESULT: INCONCLUSIVE certification fails at {sum(r['n_bad'] for r in bad)} of {pos} positions in "
              f"{len(bad)} of {len(rows)} programs (first: {b['id']} {b['desc']} positions {b['bad'][:5]}, min margin "
              f"{b['min_margin']}); interval bound too weak or real order-sensitivity there (not a counterexample)")
        sys.exit(2)
    if a.rdo.startswith("eps:") or a.no_evict:
        print(f"PROOF_RESULT: INCONCLUSIVE every position certified, but with an exploration input "
              f"(RDO {a.rdo}, no-evict {a.no_evict}): {len(progs)} programs, {pos} positions, min margin "
              f"{min(r['min_margin'] for r in rows) if rows else None:.4g}")
        sys.exit(2)
    print(f"PROOF_RESULT: PROVEN set {a.set} shard {a.shard} (max_tokens {a.max_tokens}, min_tokens {a.min_tokens}, "
          f"bounded KV {not a.no_evict}{f', streamed in segments of {a.stream} rows' if a.stream else ''}): {len(progs)} programs, {pos} emitted tokens, every token certified for every "
          f"execution in F(A1-A8) with the v5 eviction policy (lemma RDO: {rdo_src}) on weights {PM.SHA[:8]}; min logit margin "
          f"{min(r['min_margin'] for r in rows) if rows else None:.4g}")


if __name__ == "__main__":
    main()
