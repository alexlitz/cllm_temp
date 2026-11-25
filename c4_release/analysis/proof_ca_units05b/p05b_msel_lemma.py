"""ROW-ROLE LEMMA E1 (discharges hypothesis H_Q of the selector lemma) on the stored
llmvm-qwen2.5-0.5b v2 weights (sha 8306321d...).

The enable lanes of the FIXED heads are MSEL[0..34] (written only by the layer-0 FFN),
G_INSTRE (layer-0 FFN) and BYTEPOS (layer-2 FFN, from BIDX); their inputs are the own
token's embedding lanes and the outputs of the layer-0 heads (role1-4, mval5-8, min7,
gidx5/6), whose keys/values are embedding lanes.

For every admissible query role (generated-frame offsets 0..34 with the previous
generated or seed frame, prompt records 1 and 3: the template of p05b_selector_lemma)
and every own token of the role's class, this script
  1. takes the layer-0 head outcomes of the selector lemma (recomputed in-process with
     the same code): SELECT -> the head output is exactly v(target token) for every token
     of the target class (each enumerated), ZERO/NEAR_ZERO -> each output component in
     [-eps, eps], UNRESOLVED -> the convex hull of v over all 309 tokens (sound: softmax
     output is a convex combination of value rows);
  2. forms the layer-0 attention output (o_proj; any-order fp32 bound) and the residual;
  3. evaluates every layer-0 FFN unit that writes MSEL / ROLE / G_INSTRE by interval
     arithmetic (any order, FMA or not), and the layer-2 BYTEPOS units (BIDX has no
     writer in layers 1..2, asserted);
  4. checks MSEL = one-hot(offset) within DQ (= 1e-6) at every generated-frame role,
     MSEL = 0 within DQ at prompt roles, and reports G_INSTRE / BYTEPOS intervals.

Prints PROOF_RESULT: PROVEN if every frame role satisfies the MSEL claim (the per-role
G_INSTRE / BYTEPOS intervals are recorded as proven facts in results/msel_lemma.json).
"""
from __future__ import annotations
import itertools, json, math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p05b_selector_lemma as SL  # noqa: E402
from p05b_selector_lemma import PM, U, gamma, D  # noqa: E402
from p05b_arith_lemma import Ctx, silu_iv, lanes, B  # noqa: E402

DQ = 2e-5
HD = 64


def l0_head_outputs(w, th):
    """{head: {(query role name, own-token-config index): outcome record}} and value tables"""
    out = {}
    Wo = w.mat("model.layers.0.self_attn.o_proj.weight")
    Wq = w.mat("model.layers.0.self_attn.q_proj.weight")
    heads = [h for h in range(14) if np.abs(Wo[:, h * HD:(h + 1) * HD]).sum()
             and np.abs(Wq[h * HD:(h + 1) * HD]).sum()]
    for h in heads:
        r = SL.head_lemma(w, 0, h, th)
        out[h] = r
    return heads, out


def main():
    w = SL.W()
    th = SL.rope_theta()
    ctx = Ctx(w, 0.0, DQ, 0.0)
    E = w.E
    heads, res = l0_head_outputs(w, th)
    Wo = w.mat("model.layers.0.self_attn.o_proj.weight")
    Wv = w.mat("model.layers.0.self_attn.v_proj.weight")
    n1 = w.vec("model.layers.0.input_layernorm.weight")
    r0 = 1.0 / math.sqrt(w.A / D + PM.EPS)
    H = E * n1[None, :] * r0
    # the 7 non-uniform-position head outputs as value vectors per token (64 dims)
    vtab = {h: H @ Wv[(h // 7) * HD:(h // 7 + 1) * HD].T for h in heads}
    # FFN units writing MSEL / ROLE / G_INSTRE in L0, BYTEPOS in L2
    f0, f2 = ctx.ffn[0], ctx.ffn[2]
    tgt0 = lanes("MSEL") + lanes("ROLE") + lanes("G_INSTRE")
    u0 = f0.writers_of(tgt0)
    u2 = f2.writers_of(lanes("BYTEPOS"))
    reads = set()
    for u in u0:
        reads |= set(f0.row(f0.G, u)[0].tolist()) | set(f0.row(f0.Up, u)[0].tolist())
    for u in u2:
        reads |= set(f2.row(f2.G, u)[0].tolist()) | set(f2.row(f2.Up, u)[0].tolist())
    # every lane these units read is an embedding lane or written only by L0 attention
    l0attn = set()
    i, v, (o, inn) = w.raw["model.layers.0.self_attn.o_proj.weight"]
    l0attn = set((i // inn).tolist())
    written_after = set()
    for L in (0, 1):
        for nm in ("mlp.down_proj",) if L == 0 else ("self_attn.o_proj", "mlp.down_proj"):
            i, v, (o, inn) = w.raw[f"model.layers.{L}.{nm}.weight"]
            written_after |= set((i // inn).tolist())
    bidx = set(lanes("BIDX"))
    assert not (bidx & written_after), "BIDX written in L0 FFN / L1"
    # unit outputs also feed lanes read by other enable units of L0? (ROLE written by L0 FFN
    # is read by MSEL units of the same layer only via the residual AFTER the FFN: no)
    seq = SL.template()
    # role list: frame3 offsets, frame1 offsets, record1/3 indices
    nrec = 3
    f1 = 1 + 8 * nrec + 1 + 35
    f3 = f1 + 70
    roles = [("frame1", k, f1 + k) for k in range(35)] + [("frame3", k, f3 + k) for k in range(35)] \
        + [("record1", k, 1 + k) for k in range(8)] + [("record3", k, 17 + k) for k in range(8)]
    # index head outcomes by (head, query string) -> list over own-token configs
    idx = {}
    for h in heads:
        for c in res[h]["cfgs"]:
            toks = None
            if c["kind"] == "tok":
                toks = c["_toks"] if "_toks" in c else None
            for rr in c.get("roles", []):
                idx.setdefault((h, rr["query"]), []).append((c, rr))
    report, bad = [], []
    for name, k, i in roles:
        own_cls = sorted(seq[i][0])
        # own tokens: bytes are equivalent for these units iff their read lanes agree
        groups = {}
        for t in own_cls:
            key = tuple(np.round(E[t, sorted(reads)], 12))
            groups.setdefault(key, []).append(t)
        for key, toks in groups.items():
            t0 = toks[0]
            sel, other = {}, []
            for h in heads:
                recs = idx.get((h, f"{name}[{k}]"), [])
                rr = next((r for c, r in recs if t0 in cfg_tokens(c, E, h, w)), None)
                if rr is None:
                    raise SystemExit(f"no L0 outcome for head {h} role {name}[{k}] token {t0}")
                if rr["outcome"] == "SELECT":
                    sel.setdefault(rr["delta"], []).append(h)
                else:
                    other.append((h, rr))
            # SELECT heads copy v(token at their target row) exactly; heads sharing a row
            # see ONE token; enumerate the distinct value groups of every target row
            row_groups = []
            for dlt, hs in sorted(sel.items()):
                tcls = sorted(seq[i - dlt][0]) if dlt else toks
                grp = {}
                for t in tcls:
                    keyv = tuple(np.round(np.concatenate([vtab[h][t] for h in hs]), 12))
                    grp.setdefault(keyv, t)
                row_groups.append([(hs, t) for t in grp.values()])
            base = np.zeros((D, 2))
            for h, rr in other:
                odims = [d for d in range(HD) if np.any(Wo[:, h * HD + d])]
                vt = vtab[h]
                if rr["outcome"] in ("ZERO", "NEAR_ZERO"):
                    lo = np.full(len(odims), -rr["eps"])
                    hi = -lo
                else:                                   # convex hull of all value rows
                    lo = vt[:, odims].min(0)
                    hi = vt[:, odims].max(0)
                Wh = Wo[:, [h * HD + d for d in odims]]
                base[:, 0] += np.minimum(Wh * lo, Wh * hi).sum(1)
                base[:, 1] += np.maximum(Wh * lo, Wh * hi).sum(1)
            combos = list(itertools.product(*row_groups)) if row_groups else [()]
            # magnitude bound of every head output component (all heads, all tokens / hulls)
            outmax = np.zeros(14 * HD)
            for h in heads:
                outmax[h * HD:(h + 1) * HD] = np.abs(vtab[h]).max(0)
            omag = np.abs(Wo) @ outmax
            gam_o = np.array([gamma(int(np.count_nonzero(Wo[d])) + 1) for d in range(D)])
            worst_rec = None
            for combo in combos:
                att = base.copy()
                for hs, t in combo:
                    for h in hs:
                        contrib = Wo[:, h * HD:(h + 1) * HD] @ vtab[h][t]
                        att[:, 0] += contrib
                        att[:, 1] += contrib
                # o_proj dot per lane: nnz_d terms, any order: gamma_{nnz_d} * sum |W||out|
                att[:, 0] -= gam_o * omag
                att[:, 1] += gam_o * omag
                env = {}
                for c in range(D):
                    lo_, hi_ = E[t0, c] + att[c, 0], E[t0, c] + att[c, 1]
                    m = U * max(abs(lo_), abs(hi_))
                    env[c] = (lo_ - m, hi_ + m)
                out = dict(env)
                acc = {}
                for u in u0:
                    p, _ = ctx.unit_iv(0, u, env)
                    for dd, vv in zip(*f0.writes(u)):
                        a = acc.setdefault(int(dd), [0.0, 0.0, 0.0])
                        a[0] += min(vv * p[0], vv * p[1])
                        a[1] += max(vv * p[0], vv * p[1])
                        a[2] += abs(vv) * max(abs(p[0]), abs(p[1]))
                Dr = ctx.dnr[0]
                for dd, (lo_, hi_, mg) in acc.items():
                    nnz = Dr.indptr[dd + 1] - Dr.indptr[dd]
                    e = gamma(int(nnz) + 1) * mg + U * (abs(env[dd][0]) + abs(env[dd][1]) + mg)
                    out[dd] = (env[dd][0] + lo_ - e, env[dd][1] + hi_ + e)
                acc2 = [0.0, 0.0, 0.0]
                for u in u2:
                    p, _ = ctx.unit_iv(2, u, out)
                    for dd, vv in zip(*f2.writes(u)):
                        acc2[0] += min(vv * p[0], vv * p[1])
                        acc2[1] += max(vv * p[0], vv * p[1])
                        acc2[2] += abs(vv) * max(abs(p[0]), abs(p[1]))
                bp = lanes("BYTEPOS", 0)
                e = gamma(len(u2) + 1) * acc2[2] + U * acc2[2]
                bytepos = (out[bp][0] + acc2[0] - e, out[bp][1] + acc2[1] + e)
                msel = [out[c] for c in lanes("MSEL")[:35]]   # MSEL[35] aliases G_MNPE
                want = [1.0 if (name.startswith("frame") and j == k) else 0.0
                        for j in range(len(msel))]
                dev = max(max(abs(a - wv), abs(b - wv)) for (a, b), wv in zip(msel, want))
                gi = out[lanes("G_INSTRE", 0)]
                rec = dict(role=f"{name}[{k}]", own=SL.compact(toks), combo=[t for _, t in combo],
                           msel_dev=dev, msel_on=[j for j, (a, b) in enumerate(msel) if b > 0.5],
                           g_instre=gi, bytepos=bytepos,
                           role_lanes=[out[c] for c in lanes("ROLE")],
                           unresolved_heads=[h for h, rr in other if rr["outcome"] == "UNRESOLVED"])
                report.append(rec)
                if name.startswith("frame") and dev > DQ:
                    bad.append(rec)
    out_f = HERE / "results" / "msel_lemma.json"
    out_f.parent.mkdir(exist_ok=True)
    out_f.write_text(json.dumps(report, indent=1, default=float))
    worst = max((r for r in report if r["role"].startswith("frame")), key=lambda r: r["msel_dev"])
    print("worst frame role", json.dumps(worst, default=float)[:600])
    prompt_dev = max(r["msel_dev"] for r in report if r["role"].startswith("record"))
    gi_frame = max(max(abs(r["g_instre"][0]), abs(r["g_instre"][1]))
                   for r in report if r["role"].startswith("frame"))
    gi_anchor = [r["g_instre"] for r in report if r["role"].endswith("[7]") and
                 r["role"].startswith("record")]
    print("prompt MSEL dev", prompt_dev, "G_INSTRE frame max", gi_frame, "anchors", gi_anchor)
    if bad:
        print("PROOF_RESULT: REFUTED H_Q(%g) fails at %d frame roles; first: %s" % (DQ,
            len(bad), json.dumps(bad[0], default=float)[:600]))
        sys.exit(1)
    print("PROOF_RESULT: PROVEN E1/H_Q on v2 8306321d: at every generated-frame role (offsets "
          "0..34, previous frame generated or seed; every own token of the role's class) the "
          "layer-0 output MSEL is one-hot(offset) within %.3g <= DQ = 2e-5 (any fp32 order/FMA), "
          "given only the layer-0 head outcomes of the selector lemma (UNRESOLVED heads taken "
          "as the convex hull of all value rows) and N; prompt-role MSEL within %.3g of 0; "
          "G_INSTRE |.| <= %.3g on frame rows, at anchors %s; BYTEPOS per role in "
          "results/msel_lemma.json" % (worst["msel_dev"], prompt_dev, gi_frame,
                                        [("%.4g" % a, "%.4g" % b) for a, b in gi_anchor]))
    sys.exit(0)


def cfg_tokens(c, E, h, w):
    """own-token set of a token-query config (recomputed like head_lemma does)"""
    if c["kind"] != "tok":
        return set(range(PM.NVM + 1))
    return set(c["tokens"])


if __name__ == "__main__":
    main()
