"""v3 candidate of llmvm-qwen2.5-0.5b: memory-CAM recency re-derivation (docs/REBUILD_05B_V3.md).

Opt-in: ``autonomous_qwen05b_divmod_endpark.build(version=3)`` = v2 + ``apply_memcam_recency_v3``.
No new channels, heads or FFN units; only the L22 memcam head's pair-22 (sink level) and
pair-23 (recency) entries change.

Why (v2 age limit, docs/REBUILD_05B_V2.md section 2, KV_EVICTION_05B section 5).  On a load
row the memcam scores (pre-softmax logits, before the 1/8 scale) are

    exact hit at age a      8 G^2            + R^2 r(a)
    one-nibble mismatch     (7 + cos pi/8) G^2 + R^2 r(a)       (the worst mismatch)
    zero sink at s <= 24    sigma G^2 cos(theta_22 s) + R^2 r(s)

with r(d) = cos(theta_23 d) - c sin(theta_23 d) (q lane 23 = R on load rows; k lane 23 = R
on store keys and sinks, k lane 55 = -c R).  v2 has R = 800, c = 1/4, sigma = 7.96:
r falls from 1 to -0.275 over 32,767 tokens, a drop of 1.275 R^2 = 816,000 logits, larger
than the 0.04 G^2 = 193,600 logits between a hit and the sink.  So an exact hit older than
~12k tokens loses to the newest sink.

Fix (derived, all from G, theta_23 and the horizon; nothing fitted):
  * c = cot(X/2), X = theta_23 * horizon.  Then r(0) = 1, r(X) = -1 and r is strictly
    decreasing on [0, X] with slope magnitude >= c theta_23 R^2 everywhere (the minimum
    of sin x + c cos x on [0, X] is attained at both ends and equals c).  This is the
    most uniform recency one RoPE pair gives over the horizon: the per-token latest-wins
    step is the same at age 1 and at age 32,767.
  * R^2 = KAPPA/2 * (1 - cos pi/8) G^2: the whole recency range 2 R^2 is KAPPA of the
    hit-vs-worst-mismatch content gap.
  * sigma sits in the middle of the remaining window:
        (8 - sigma) G^2 - 2 R^2  ==  (sigma - 7 - cos pi/8) G^2
    so a hit of any age beats the freshest sink and the freshest sink beats every
    mismatch by the same nominal margin, (1 - KAPPA)/2 * (1 - cos pi/8) G^2.
  Implemented as: q lane 22 and k lane 22 (BOS / G_MNPE / END) gain sqrt(sigma) G;
  q lane 23 and k lane 23 rescaled R_v2 -> R; k lane 55 = -c * k lane 23.
"""
from __future__ import annotations

import math

import torch

KAPPA = 0.87          # recency range / content gap (rest: proof slack; see derive_memcam_v3)


def derive_memcam_v3(G: float, theta23: float, horizon: int, kappa: float = KAPPA):
    X = theta23 * horizon
    assert 0.0 < X < math.pi, X                 # one RoPE pair stays monotone on the horizon
    c = 1.0 / math.tan(X / 2.0)
    gap = (1.0 - math.cos(math.pi / 8)) * G * G
    R2 = kappa / 2.0 * gap
    mis = 7.0 + math.cos(math.pi / 8)
    sigma = (8.0 + mis - 2.0 * R2 / (G * G)) / 2.0
    r = lambda d: math.cos(theta23 * d) - c * math.sin(theta23 * d)
    assert abs(r(horizon) + 1.0) < 1e-9
    return dict(c=c, R=math.sqrt(R2), R2=R2, sigma=sigma, X=X, kappa=kappa, gap=gap,
                min_slope=c * theta23 * R2,
                nominal_margin=(1.0 - kappa) / 2.0 * gap)


@torch.no_grad()
def apply_memcam_recency_v3(vm, divmod, kappa: float = KAPPA):
    model, B = vm.model, vm.B
    HD, HALFH = divmod.HD, divmod.HD // 2
    end_sink = vm.end_sink
    L, qh, kv = end_sink['layer'], end_sink['q_head'], end_sink['kv_group']
    att = model.model.layers[L].self_attn
    G = float(divmod.G_MEM)
    GP, RP = divmod.GATE_PAIR, divmod.REC_PAIR
    R_old = float(divmod.R_REC)
    inv_freq = model.model.rotary_emb.inv_freq
    theta23 = float(inv_freq[RP])                 # the fp32 frequency the model rotates with
    horizon = model.config.max_position_embeddings - 1
    P = derive_memcam_v3(G, theta23, horizon, kappa)
    ONE = 0
    LMQ = B.LMQ[0]
    bos = B.MID[0] + divmod.MID_NAMES.index("BOS")
    end = B.MID[0] + divmod.MID_NAMES.index("END")
    sink_cols = [bos, B.G_MNPE[0], end]
    q0, k0 = qh * HD, kv * HD
    Wq, Wk = att.q_proj.weight, att.k_proj.weight
    # ---- structure of v2 (asserted before patching) ---------------------------------
    sg = math.sqrt(7.96) * G
    assert torch.equal(torch.nonzero(Wq[q0 + GP]).flatten(), torch.tensor([ONE]))
    assert abs(float(Wq[q0 + GP, ONE]) - sg) < 1e-2
    for col in sink_cols:
        assert abs(float(Wk[k0 + GP, col]) - sg) < 1e-2, col
    assert set(torch.nonzero(Wk[k0 + GP]).flatten().tolist()) == set(sink_cols)
    assert float(Wq[q0 + RP, ONE]) == -R_old and float(Wq[q0 + RP, LMQ]) == 2 * R_old
    assert set(torch.nonzero(Wq[q0 + RP]).flatten().tolist()) == {ONE, LMQ}
    assert not bool((Wq[q0 + RP + HALFH] != 0).any()) and not bool((Wq[q0 + GP + HALFH] != 0).any())
    assert not bool((Wk[k0 + GP + HALFH] != 0).any())
    k23 = Wk[k0 + RP].clone()
    assert torch.equal(Wk[k0 + RP + HALFH], -0.25 * k23)
    # the other q-heads of the group never read lanes 22/23/54/55 (checked in v2 fix 3 too)
    group = model.config.num_attention_heads // model.config.num_key_value_heads
    for h in range(kv * group, (kv + 1) * group):
        if h != qh:
            for lane in (GP, RP, GP + HALFH, RP + HALFH):
                assert not bool((Wq[h * HD + lane] != 0).any()), (h, lane)
    # ---- patch ----------------------------------------------------------------------
    s = P['R'] / R_old
    gs = math.sqrt(P['sigma']) * G
    Wq[q0 + GP, ONE] = gs
    for col in sink_cols:
        Wk[k0 + GP, col] = gs
    Wq[q0 + RP] *= s
    Wk[k0 + RP] = k23 * s
    # (+ 0.0: the row's zero entries must stay +0.0, not -0.0, so the state dict equals its
    # sparse export bit for bit)
    Wk[k0 + RP + HALFH] = -P['c'] * Wk[k0 + RP] + 0.0
    for W_ in (Wq, Wk):
        assert not bool(torch.signbit(W_[W_ == 0]).any())
    vm.memcam_v3 = dict(P, layer=L, q_head=qh, kv_group=kv, R_v2=R_old, sigma_v2=7.96,
                        c_v2=0.25, theta23=theta23, horizon=horizon,
                        sink_gain=gs, rec_scale=s)
    return vm



# (layer, q-head, name, the one gate-lane input it reads)
PROMPT_RELAYS_UNGATED = ((0, 11, 'min7', 'ONE'), (0, 12, 'gidx5', 'ONE'), (0, 13, 'gidx6', 'ONE'),
                         (1, 9, 'iop', 'G_INSTRE'))


@torch.no_grad()
def apply_prompt_relay_gate_fix(vm, divmod):
    """v3 fix 2: four prompt-entry relays stop reading the shared class-gate lane 22.

    A fetch key (instruction entry row 7) is built by fixed-distance relays: L0 min7 / gidx5 / gidx6
    (G_MIN7, G_IDX5, G_IDX6 -> G_INSTRE) and L1 idx0/idx1/iop/imm0..3 (IDXB, OPB, IMM_ENT).  Their
    selectors use RoPE pairs 0..3, whose bank aliases at relative offsets 12,114 (sum cos =
    3.9577 of 4) and 28,727 (3.9513): an alias key scores 370 / 426 nats below the true key.  Each
    relay also reads the class-gate lane 22, but that K lane is SHARED by every head of its kv
    group and is the sum of all their kflags (L1 g1: -154 ONE + 264 ISBYTE + 44 ISMARK; L0 g1
    likewise mixed with the MEM-marker gates).  For iop (wants the OP marker) and for min7/gidx5/
    gidx6 at the rows where their target is of the disfavoured class, the gate costs the true key
    ~300 nats against a far alias of the favoured class, so the alias wins: from prompt row 12,120
    (iop: the entry key row loses its opcode, the far fetch then reads a wrong op) and from 28,734
    (min7/gidx: G_INSTRE breaks).  feat/05b-emulation probe_prompt_reach: v2/v3 fail from prompt
    12,477.  Fix: zero these four heads' query on lane 22 (one entry each).  With the selector alone
    the true key wins by the selector deficit at every distance (>= 370 nats at the aliases, 5,670
    at near sidelobes): analysis/rebuild_05b_v3/prove_prompt_relays.py proves >= 104.5 nats, i.e.
    exactly one-hot fp32 attention, for every prompt row <= 32,767."""
    model, B = vm.model, vm.B
    HD = divmod.HD
    GP = divmod.GATE_PAIR
    cols = {'ONE': 0, 'G_INSTRE': B.G_INSTRE[0]}
    done = []
    for L, qh, name, src in PROMPT_RELAYS_UNGATED:
        Wq = model.model.layers[L].self_attn.q_proj.weight
        row = Wq[qh * HD + GP]
        nz = torch.nonzero(row).flatten().tolist()
        assert nz == [cols[src]] and float(row[cols[src]]) == divmod.G_GATE, (L, qh, name, nz)
        assert not bool((Wq[qh * HD + GP + HD // 2] != 0).any()), (L, qh)
        row[cols[src]] = 0.0
        done.append((L, qh, name))
    vm.prompt_relay_gate_fix = done
    return vm
