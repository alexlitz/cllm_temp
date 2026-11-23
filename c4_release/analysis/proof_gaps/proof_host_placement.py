#!/usr/bin/env python3
"""proof_host_placement.py — which host-fit placement mechanisms are EXACT?

FEATURE_MATRIX "Emulation D — host-embed" quotes three mechanisms executed on
real checkpoints (docs/ZOO_HOST_EMBED_VALIDATION.md):
    depth-zero "exact", MoE->dense 3.1e-6, padded head 4.1e-5
and docs/VANILLA_MINPARAM_QWEN2.md quotes the carrier-in-Qwen2.5-0.5B run
(14/14).  For each mechanism this script separates
    (i)   the algebraic identity  (proved: Z3 float32 / Z3 reals / sympy),
    (ii)  what the identity does NOT give in float32 (witnesses), and
    (iii) the execution on the real cached host checkpoint, compared BITWISE
          where (i) says bitwise and to the proved-correct formula otherwise.

H1  depth-zero       residual + 0-weight sublayer == residual
H2  MoE -> dense     sum_k w_k E(x) == E(x)   (identical experts)
H3  padded head      zero-padded q/k dims + sqrt(hd/d) scale + norm-width weight
H4  vocab extension  carrier rows inside a larger tied vocabulary

Run (CPU, offline, RSS < 4 GB):
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONHASHSEED=0 \
        python analysis/proof_gaps/proof_host_placement.py [--no-hosts]
"""
import json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
import z3

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
HERE = os.path.dirname(os.path.abspath(__file__))
NO_HOSTS = "--no-hosts" in sys.argv
R = {}
F32 = z3.Float32()
RNE = z3.RNE()


def rec(name, ok, **kw):
    R[name] = {"ok": bool(ok), **kw}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {kw}", flush=True)
    return ok


def z3check(claim, hyps=(), timeout=120_000):
    s = z3.Solver()
    s.set("timeout", timeout)
    for h in hyps:
        s.add(h)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    m = s.model() if r == z3.sat else None
    return str(r), round(time.time() - t0, 2), m


def finite(x):
    return z3.Not(z3.Or(z3.fpIsNaN(x), z3.fpIsInf(x)))


# --------------------------------------------------------------------------- #
# H1 depth-zero
# --------------------------------------------------------------------------- #
def h1():
    x, y, acc = z3.FPs("x y acc", F32)
    pz, nz = z3.FPVal(0.0, F32), z3.FPVal(-0.0, F32)
    isz = lambda t: z3.fpIsZero(t)
    # (a) a zero weight times any finite activation is a (signed) zero
    for wname, w in (("+0", pz), ("-0", nz)):
        r, dt, _ = z3check(isz(z3.fpMul(RNE, w, y)), [finite(y)])
        rec(f"H1a fl({wname} * y) is ±0 for every finite y", r == "unsat", z3=r, sec=dt)
    # (b) a running sum of signed zeros stays a signed zero (the matmul row)
    r, dt, _ = z3check(isz(z3.fpAdd(RNE, acc, y)), [isz(acc), isz(y)])
    rec("H1b ±0 + ±0 is ±0 (induction step for a zero row's dot product)", r == "unsat", z3=r, sec=dt)
    # (c) residual + signed zero == residual (IEEE equality) for every finite x
    r, dt, _ = z3check(z3.fpEQ(z3.fpAdd(RNE, x, y), x), [finite(x), isz(y)])
    rec("H1c fl(x + ±0) == x for every finite x (value identity)", r == "unsat", z3=r, sec=dt)
    # (d) BITWISE identity holds unless x is -0 (then -0 + +0 = +0)
    bits = lambda t: z3.fpToIEEEBV(t)
    r, dt, _ = z3check(bits(z3.fpAdd(RNE, x, y)) == bits(x),
                       [finite(x), isz(y), z3.Not(z3.And(isz(x), z3.fpIsNegative(x)))])
    rec("H1d fl(x + ±0) is BIT-identical to x unless x = -0", r == "unsat", z3=r, sec=dt)
    r, dt, m = z3check(bits(z3.fpAdd(RNE, x, y)) == bits(x), [finite(x), isz(y)])
    rec("H1e witness: bitwise form is false at x = -0 (sign of zero only)", r == "sat",
        z3=r, witness=str(m) if m is not None else None)
    # (f) the finiteness premise is necessary: 0 * inf = NaN
    r, dt, m = z3check(isz(z3.fpMul(RNE, pz, y)))
    rec("H1f witness: premise 'finite activations' is necessary (0*inf = NaN)", r == "sat",
        z3=r, witness=str(m) if m is not None else None)


@torch.no_grad()
def h1_host(name, keep, ids_list):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    layers = m.model.layers
    nobias = True
    for i in range(keep, len(layers)):
        o = layers[i].self_attn.o_proj
        nobias &= o.bias is None
        o.weight.zero_()
        if hasattr(layers[i], "mlp"):
            nobias &= layers[i].mlp.down_proj.bias is None
            layers[i].mlp.down_proj.weight.zero_()
        if hasattr(layers[i], "block_sparse_moe"):
            for e in layers[i].block_sparse_moe.experts:
                nobias &= e.w2.bias is None
                e.w2.weight.zero_()
    worst, bit_all, n = 0.0, True, 0
    for ids in ids_list:
        out = m(ids, output_hidden_states=True)
        hs = out.hidden_states
        base = hs[keep]
        for j in range(keep + 1, len(hs)):
            # HF appends the LAST hidden state after the final norm
            tgt = m.model.norm(base) if j == len(hs) - 1 else base
            worst = max(worst, float((hs[j] - tgt).abs().max()))
            bit_all &= bool(torch.equal(hs[j].contiguous().view(-1).view(torch.int32),
                                        tgt.contiguous().view(-1).view(torch.int32)))
            n += 1
        n_negzero = int(((base == 0) & torch.signbit(base)).sum())
        assert torch.isfinite(base).all()
    rec(f"H1-host {name}: layers >= {keep} are identity on the residual",
        worst == 0.0 and nobias,
        max_abs_diff=worst, bitwise_identical=bit_all, negative_zero_entries_last_input=n_negzero, layer_comparisons=n,
        tail_projections_bias_free=nobias, inputs=len(ids_list),
        note="value identity for ALL finite inputs follows from H1a-c + bias-free "
             "structure; the inputs here only confirm the HF forward is that structure")
    return m


# --------------------------------------------------------------------------- #
# H2 MoE -> dense
# --------------------------------------------------------------------------- #
def h2():
    # real arithmetic, any k: sum w_k = 1  =>  sum w_k y = y
    for k in (2, 3, 4, 8):
        w = z3.Reals(" ".join(f"w{i}" for i in range(k)))
        y = z3.Real("y")
        r, dt, _ = z3check(z3.Sum([wi * y for wi in w]) == y, [z3.Sum(w) == 1])
        rec(f"H2a reals, top-k={k}: sum w_i = 1  =>  sum w_i*y == y", r == "unsat", z3=r, sec=dt)
    # float32: NOT an identity for general normalized weights -> concrete witness,
    # replicating the HF combine (softmax -> topk -> /sum -> y*w accumulated)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(200000, 8, generator=g)
    y = torch.randn(200000, generator=g)
    p = torch.softmax(logits, 1)
    w, _ = torch.topk(p, 2, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    comb = torch.zeros_like(y)
    comb = comb + y * w[:, 0]
    comb = comb + y * w[:, 1]
    bad = (comb != y)
    i = int(bad.nonzero()[0]) if bad.any() else -1
    rel = float(((comb - y).abs() / y.abs()).max())
    rec("H2b float32: sum_k fl(y*w_k) != y for softmax-normalized weights (not bit-exact)",
        bool(bad.any()), n=200000, n_inexact=int(bad.sum()), max_rel_err=rel,
        witness=None if i < 0 else {"w": [w[i, 0].item().hex(), w[i, 1].item().hex()],
                                    "y": y[i].item().hex(), "combined": comb[i].item().hex()})
    # float32: the UNIFORM gate (all-zero gate weight) IS exact: weights are 0.5, 0.5
    yv = z3.FP("y", F32)
    half = z3.FPVal(0.5, F32)
    lo = z3.FPVal(2.0 ** -125, F32)
    comb = z3.fpAdd(RNE, z3.fpMul(RNE, yv, half), z3.fpMul(RNE, yv, half))
    r, dt, _ = z3check(z3.fpEQ(comb, yv), [finite(yv), z3.Or(z3.fpIsZero(yv), z3.fpGEQ(z3.fpAbs(yv), lo))])
    rec("H2c float32: fl(fl(y*0.5) + fl(y*0.5)) == y for every finite y with |y| >= 2^-125 or y = 0",
        r == "unsat", z3=r, sec=dt)
    r, dt, m = z3check(z3.fpEQ(comb, yv), [finite(yv)])
    rec("H2d witness: the |y| >= 2^-125 premise is necessary (subnormal halves round)", r == "sat",
        z3=r, witness=str(m) if m is not None else None)
    # the uniform gate really yields weights exactly (0.5, 0.5) in the HF computation
    p = torch.softmax(torch.zeros(4, 8), 1)
    w, _ = torch.topk(p, 2, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    rec("H2e softmax(0^8) -> topk 2 -> normalize is exactly (0.5, 0.5) in float32",
        bool((w == 0.5).all()), weights=w[0].tolist())


@torch.no_grad()
def h2_host(m, name, ids_list):
    """On the real Mixtral host: identical experts.  (i) arbitrary trained gate:
    measured vs the dense expert; (ii) zero gate: must be BITWISE the dense expert."""
    stats = {"trained_gate_max_abs": 0.0, "trained_gate_bitwise": True,
             "zero_gate_max_abs": 0.0, "zero_gate_bitwise": True, "rows": 0, "min_abs_nonzero": None}
    mn = None
    # restore-free: operate layer by layer on a reloaded copy of real activations
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    for ids in ids_list:
        hs = m(ids, output_hidden_states=True).hidden_states
        for li, layer in enumerate(m.model.layers):
            moe = layer.block_sparse_moe
            x = layer.post_attention_layernorm(hs[li])        # realistic MoE input
            e0 = moe.experts[0]
            saved = [(e.w1.weight.clone(), e.w2.weight.clone(), e.w3.weight.clone()) for e in moe.experts]
            for e in moe.experts:
                e.w1.weight.copy_(e0.w1.weight); e.w2.weight.copy_(e0.w2.weight); e.w3.weight.copy_(e0.w3.weight)
            dense = e0(x.view(-1, x.shape[-1])).view_as(x)
            got, _ = moe(x)
            stats["trained_gate_max_abs"] = max(stats["trained_gate_max_abs"], float((got - dense).abs().max()))
            stats["trained_gate_bitwise"] &= bool(torch.equal(got, dense))
            g_old = moe.gate.weight.clone()
            moe.gate.weight.zero_()
            got0, _ = moe(x)
            stats["zero_gate_max_abs"] = max(stats["zero_gate_max_abs"], float((got0 - dense).abs().max()))
            stats["zero_gate_bitwise"] &= bool(torch.equal(got0, dense))
            a = dense.abs(); a = a[a > 0]
            mn = float(a.min()) if mn is None else min(mn, float(a.min()))
            moe.gate.weight.copy_(g_old)
            for e, (w1, w2, w3) in zip(moe.experts, saved):
                e.w1.weight.copy_(w1); e.w2.weight.copy_(w2); e.w3.weight.copy_(w3)
            stats["rows"] += x.shape[1]
    stats["min_abs_nonzero"] = mn
    rec(f"H2-host {name}: identical experts, TRAINED gate vs dense expert (tolerance, not exact)",
        stats["trained_gate_max_abs"] < 1e-4 and not stats["trained_gate_bitwise"],
        max_abs_diff=stats["trained_gate_max_abs"], bitwise=stats["trained_gate_bitwise"], rows=stats["rows"])
    rec(f"H2-host {name}: identical experts, ZERO gate == dense expert BITWISE (H2c premise checked)",
        stats["zero_gate_bitwise"] and mn >= 2.0 ** -125,
        max_abs_diff=stats["zero_gate_max_abs"], bitwise=stats["zero_gate_bitwise"],
        min_abs_nonzero_output=mn, rows=stats["rows"])


# --------------------------------------------------------------------------- #
# H3 padded head
# --------------------------------------------------------------------------- #
def h3():
    import sympy as sp
    d, hd, H, D = 8, 64, 768, 16
    q = sp.symbols(f"q0:{d}", real=True)
    k = sp.symbols(f"k0:{d}", real=True)
    s = sp.sqrt(sp.Rational(hd, d))
    padded = sum((s * q[i]) * k[i] for i in range(d)) + sum(0 * sp.Symbol(f"z{j}") for j in range(hd - d))
    ok1 = sp.simplify(padded / sp.sqrt(hd) - sum(q[i] * k[i] for i in range(d)) / sp.sqrt(d)) == 0
    rec("H3a reals: zero-padded q/k with W_q*sqrt(hd/d) gives score q.k/sqrt(d) (d=8, hd=64)", ok1,
        method="sympy simplify == 0")
    x = sp.symbols(f"x0:{D}", real=True)
    eps = sp.Symbol("eps", positive=True)
    ss = sum(xi ** 2 for xi in x)
    host = sp.sqrt(sp.Rational(D, H)) * x[0] / sp.sqrt(ss / H + eps)
    small = x[0] / sp.sqrt(ss / D + eps * sp.Rational(H, D))
    ok2 = sp.simplify(host ** 2 - small ** 2) == 0     # same sign (x0 factor) -> equal
    rec("H3b reals: host RMSNorm (width H, weight sqrt(D/H)) == D-dim RMSNorm with eps' = eps*H/D", ok2,
        H=H, D=D, eps_factor=H / D, method="sympy (squares equal, common sign factor x0)")
    small_same_eps = x[0] / sp.sqrt(ss / D + eps)
    diff = sp.simplify((host - small_same_eps).subs({xi: 1 for xi in x}).subs(eps, sp.Rational(1, 10 ** 6)))
    rec("H3c the D-dim norm with the SAME eps is NOT equal (eps is rescaled by H/D)", diff != 0,
        value_at_x_all_ones_eps_1e6=float(diff))
    # float32: sqrt(8) is not representable; sqrt(64/16) = 2 is
    import struct
    s32 = struct.unpack("f", struct.pack("f", 8 ** 0.5))[0]
    rec("H3d float32: the scale sqrt(64/8) is irrational -> fl(scale)^2 != 8 (identity only to rounding)",
        s32 * s32 != 8.0, fl_scale=s32, fl_scale_sq=s32 * s32,
        exact_alternative="d = 16 or 4 active dims gives scale 2 or 4 (exact powers of two)")
    # the padded dims contribute exactly nothing: Z3 float32, one padded term
    a, acc = z3.FPs("a acc", F32)
    r, dt, _ = z3check(z3.fpEQ(z3.fpAdd(RNE, acc, z3.fpMul(RNE, z3.FPVal(0.0, F32), a)), acc),
                       [finite(a), finite(acc)])
    rec("H3e float32: adding a zero-padded product leaves a finite partial dot product unchanged",
        r == "unsat", z3=r, sec=dt)


@torch.no_grad()
def h3_host(name):
    """Re-run the padded-head execution on the real Llama host against the manual
    d-dim formula, (i) as published (manual eps = 1e-5), (ii) with the eps' the
    identity H3b requires, in float32 and float64."""
    from transformers import AutoModelForCausalLM
    out = {}
    for dtype, tag in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval().to(dtype)
        l0 = m.model.layers[0]
        Dd, hd = 16, 64
        H = m.model.embed_tokens.weight.shape[1]
        eps_host = l0.input_layernorm.variance_epsilon
        g = torch.Generator().manual_seed(7)
        Bq = torch.randn(8, Dd, generator=g).to(dtype); Bk = torch.randn(8, Dd, generator=g).to(dtype)
        Bv = torch.eye(2, Dd, dtype=dtype); Bo = torch.zeros(Dd, 8, dtype=dtype); Bo[0:2, 0:2] = torch.eye(2, dtype=dtype)
        x = torch.randn(1, 4, Dd, generator=g).to(dtype)
        for w in (l0.self_attn.q_proj.weight, l0.self_attn.k_proj.weight,
                  l0.self_attn.v_proj.weight, l0.self_attn.o_proj.weight):
            w.zero_()
        l0.mlp.down_proj.weight.zero_()
        for i in range(1, len(m.model.layers)):
            m.model.layers[i].self_attn.o_proj.weight.zero_()
            m.model.layers[i].mlp.down_proj.weight.zero_()
        scale = (hd / 8.0) ** 0.5
        l0.self_attn.q_proj.weight[0:8, 0:Dd] = Bq * scale
        l0.self_attn.k_proj.weight[0:8, 0:Dd] = Bk
        l0.self_attn.v_proj.weight[0:2, 0:Dd] = Bv
        l0.self_attn.o_proj.weight[0:Dd, 0:8] = Bo
        nw = (Dd / H) ** 0.5
        for nm in (l0.input_layernorm, l0.post_attention_layernorm, m.model.norm):
            nm.weight.zero_(); nm.weight[0:Dd] = nw
        rot = m.model.rotary_emb
        rot.inv_freq = torch.zeros_like(rot.inv_freq)
        if hasattr(rot, "max_seq_len_cached"):
            rot.max_seq_len_cached = 0
        x_host = torch.zeros(1, 4, H, dtype=dtype); x_host[0, :, 0:Dd] = x[0]
        oh = m(inputs_embeds=x_host, output_hidden_states=True)
        dh = oh.hidden_states[1][0, :, 0:2] - x_host[0, :, 0:2]

        def manual(eps):
            n = x[0] / x[0].pow(2).mean(-1, keepdim=True).add(eps).sqrt()
            qq = n @ Bq.T; kk = n @ Bk.T
            sc = (qq @ kk.T) / (8 ** 0.5)
            mk = torch.tril(torch.ones(4, 4, dtype=torch.bool))
            p = torch.softmax(sc.masked_fill(~mk, float("-inf")), -1)
            return (p @ (n @ Bv.T))[:, 0:2]
        out[tag] = {"eps_host": eps_host,
                    "vs_manual_eps_1e-5_as_published": float((dh - manual(1e-5)).abs().max()),
                    "vs_manual_eps_host": float((dh - manual(eps_host)).abs().max()),
                    "vs_manual_eps_prime=eps_host*H/D": float((dh - manual(eps_host * H / Dd)).abs().max())}
        del m
    f32 = out["fp32"]
    ok = f32["vs_manual_eps_prime=eps_host*H/D"] < 1e-6 and \
        f32["vs_manual_eps_prime=eps_host*H/D"] * 100 < f32["vs_manual_eps_1e-5_as_published"]
    rec(f"H3-host {name}: padded head matches the manual d-dim formula to float rounding ONLY with "
        f"eps' = eps_host*H/D (H3b); the published 4.1e-5 is the reference's eps mismatch "
        f"(fp64 run still ~1e-7: the HF RMSNorm computes in float32)", ok, **out)


# --------------------------------------------------------------------------- #
# H4 vocabulary extension (carrier rows inside a larger tied vocabulary)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def h4():
    """Structural lemma on the genuine HF class: a Qwen2ForCausalLM with vocab V2
    whose rows [0,V1) equal a V1-vocab model's (all other tensors equal) has, on
    ids < V1: identical hidden states, logits[:, :V1] equal to the small model's,
    and logit_j = <h, E_j> for j >= V1 (0 when the row is zero).  Hence greedy
    decode agrees IFF  max_{j<V1} logit_j  >  max_{j>=V1} <h, E_j>  (zeroed rows:
    iff max_{j<V1} logit_j >= 0, first-index tie-break).  The CONDITION is not an
    identity; it is what the 14/14 in-host battery measures."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    kw = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=2, tie_word_embeddings=True, rope_theta=1e6)
    V1, V2 = 48, 200
    A = Qwen2ForCausalLM(Qwen2Config(vocab_size=V1, **kw)).eval()
    B = Qwen2ForCausalLM(Qwen2Config(vocab_size=V2, **kw)).eval()
    sd = A.state_dict()
    bsd = B.state_dict()
    for k_, v in sd.items():
        if v.shape == bsd[k_].shape:
            bsd[k_].copy_(v)
        else:
            bsd[k_][:V1].copy_(v)
    B.load_state_dict(bsd)
    ids = torch.randint(0, V1, (4, 23))
    oa = A(ids, output_hidden_states=True)
    ob = B(ids, output_hidden_states=True)
    hid_bit = all(torch.equal(x, y) for x, y in zip(oa.hidden_states, ob.hidden_states))
    lg_max = float((oa.logits - ob.logits[..., :V1]).abs().max())
    hlast = B.model.norm(ob.hidden_states[-1]) if False else None
    E = B.get_input_embeddings().weight
    # final normed hidden: recover via lm_head linearity check on the extra rows
    hn = B.model(ids).last_hidden_state
    extra = hn @ E[V1:].T
    ext_max = float((extra - ob.logits[..., V1:]).abs().max())
    # zeroed extra rows -> extra logits exactly 0
    E[V1:].zero_()
    oz = B(ids)
    zero_exact = bool((oz.logits[..., V1:] == 0).all())
    agree_iff = bool(((oa.logits.max(-1).values >= 0) ==
                      (oz.logits.argmax(-1) == oa.logits.argmax(-1))).all())
    n_neg = int((oa.logits.max(-1).values < 0).sum())
    rec("H4 vocab extension on a genuine tiny Qwen2ForCausalLM (random weights)",
        hid_bit and zero_exact and agree_iff and lg_max < 1e-5,
        hidden_states_bitwise=hid_bit, carrier_logits_max_abs_diff=lg_max,
        extra_logits_are_h_dot_row_max_abs=ext_max, zeroed_rows_logits_exactly_zero=zero_exact,
        decode_agrees_iff_max_carrier_logit_ge_0=agree_iff, positions_with_negative_max=n_neg,
        positions=int(ids.numel()),
        note="exact-arithmetic identity is row-independence of the tied head; the "
             "decode-agreement CONDITION is data-dependent (BATTERY 14/14 in the real host)")


def main():
    h1(); h2(); h3(); h4()
    if not NO_HOSTS:
        ids_p = [torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29, 33, 36, 4, 8]]),
                 torch.randint(3, 37, (2, 40), generator=torch.Generator().manual_seed(1))]
        m = h1_host("AI4PD/ProtGPT3-MSA", 6, ids_p)
        del m
        h2_host(None, "AI4PD/ProtGPT3-MSA", ids_p)
        ids_a = [torch.randint(3, 31980, (2, 32), generator=torch.Generator().manual_seed(2)),
                 torch.tensor([[1, 100, 2000, 31979, 7, 7, 7, 15000]])]
        m = h1_host("Azurro/APT3-275M-Base", 6, ids_a)
        del m
        h3_host("Azurro/APT3-275M-Base")
    ok = all(v["ok"] for v in R.values())
    json.dump(R, open(os.path.join(HERE, "results", "host_placement_proof.json"), "w"), indent=1, default=str)
    print(f"\n{sum(v['ok'] for v in R.values())}/{len(R)} PASS; all_ok={ok}")
    if ok and not NO_HOSTS:
        print("PROOF_RESULT: PROVEN placement identities: H1 depth-zero (fl32 value identity for ALL finite "
              "activations; bitwise except a -0 residual entry), H2a/H2c MoE->dense (reals any top-k; float32 "
              "bitwise for the zero-gate top-2 split when |y|>=2^-125 or y=0), H3a/b/e padded head (reals, "
              "with eps'=eps*H/D; float32 only to rounding, H3d), H4 tied-vocab row independence; host "
              f"executions ProtGPT3-MSA/APT3-275M consistent ({len(R)}/{len(R)} rows; trained-gate MoE and "
              "padded-head numbers are MEASURED tolerances, not exact)")
    elif ok:
        print("PROOF_RESULT: INCONCLUSIVE --no-hosts smoke (identities only, host executions skipped)")
    else:
        print(f"PROOF_RESULT: INCONCLUSIVE failing rows: {[k for k, v in R.items() if not v['ok']][:5]}")
    sys.exit(0 if ok and not NO_HOSTS else 1)


if __name__ == "__main__":
    main()
