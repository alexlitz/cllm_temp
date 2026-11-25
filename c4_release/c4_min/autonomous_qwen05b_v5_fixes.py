"""v5 candidate of llmvm-qwen2.5-0.5b: no absolute-position counter on generated rows, no
memory-CAM recency (docs/REBUILD_05B_V5_UNBOUNDED.md).

Opt-in: ``autonomous_qwen05b_divmod_endpark.build(version=5, divide='v4b')`` = v3 + v4b + the three
patches below.  Every function checks the structure it patches before changing it.

Why.  v1-v4 compensate the RoPE phase of the two content CAMs (instruction fetch L2, memory L22)
with cos/sin(theta_n p) computed from x = 1/(p+1), the output of the L0 uniform head (Q = 0, V = BOS
bit).  On generated rows that makes every frame depend on the number of cached entries (so L0 g0
can never be evicted) and on a spline compiled to 32,767 positions.

v5 reads the phase from RoPE itself (``apply_anchor_readout``).  A readout head attends, with a
constant query on the eight content pairs 24..31, to 32 fixed prompt rows (positions 1..32, the
"anchors"; every prompt has >= 45 tokens).  Anchor j carries the key e^{i phi_j} on one content pair
and the exact value code (cos phi_j, sin phi_j) on that pair's two value dims; four anchors per pair
with phi = 0, pi/2, 3pi/2, pi.  Every other row (self, tail, other prompt rows) gets a shift key
-m on pair 31 that puts it >= 103 nats below the anchors for every age < 1.471/theta_31 ~ 955k
tokens, so its fp32 softmax weight is exactly 0; BOS has key 0 (score 0).  The anchor scores are
beta cos(theta_n (N - j) - phi_j), so

    w(phi=0) - w(phi=pi)       = 2 sinh(beta cos(x_n - a_n)) / D
    w(phi=pi/2) - w(phi=3pi/2) = 2 sinh(beta sin(x_n - a_n)) / D,   x_n = theta_n N,

with a_n = theta_n (j_n + 1.5) and D = 1 + 32 I0(beta) to O(beta^4 I4).  o_proj applies the fixed
rotation R(a_n) and the gain D/(2 beta): the head writes cos/sin(theta_n N) up to a relative error
(beta c)^2/6 <= 4.1e-5 (beta = 1/64) plus fp32 rounding.  Nothing in this depends on N or on how
many entries are cached, as long as the anchors and BOS are cached and nothing older than ~1.02M
tokens of a non-anchor class is (the eviction protocol keeps exactly BOS + anchors in these groups).

Anchor identification.  Prompt rows are prefilled with a complete cache, so their x = fl(1/(p+1)) is
exact there.  An FFN writes 32 nested single-step lanes AK_l = [x >= t_l] (lane l is on for BOS and
anchors 1..l), each as silu(y) - silu(y - 1) with y = A x - A t_l, A = 2^22, A t_l on the 2^-1 grid:
y and y - 1 are exact in fp32 on every row with x >= t_l, and y <= -89 (silu = -0) on every other
row, so AK in {0, 1} exactly.  K and V are integer linear maps of AK (W e_l = d_l - d_{l+1}), so
every anchor's key and value code is an exact small integer; BOS is cancelled through its MID lane.
On generated rows x = 1/(number of L0 g0 entries) <= 1/36 never reaches t_32, so no generated row
is ever an anchor, whatever the eviction state.

Applications:
  * apply_fetch_readout:  bumps in L0 FFN, readout in L1 q-head 6 (kv group 0), the L1 FFN rotates
    PCB (the fetch query) with the readout instead of the spline.  IDXB (the prompt-side fetch key)
    keeps the 1/N spline: prompt rows are only ever computed during prefill.
  * apply_memory_readout: bumps in L8 FFN, readout in L9 q-head 0, writing QAXB[0:16] in place of the
    L9 spline (removed); the L10 rotation of MQB / ADRB is unchanged.
  * apply_memcam_no_recency: the L22 memory CAM drops its recency lane (pair 23 / 55) and centres the
    zero sink, sigma = (8 + 7 + cos pi/8) / 2.  Latest-write-wins is then the eviction protocol's job:
    it keeps exactly one key per written byte (the latest writer), c4_min/unbounded_qwen05b.py.
"""
from __future__ import annotations

import math

import numpy as np
import torch

N_ANCHORS = 32
PAIRS = tuple(range(24, 32))
BETA = 1.0 / 64            # anchor score amplitude (nats)
Q_GAIN = 8 * BETA          # q on each content pair (real dim), from ONE; |anchor key| = 1
SHIFT_M = 2.0 ** 16        # non-anchor key on pair 31 (real dim): -SHIFT_M -> -1024 nats at age 0
STEP_A = 2.0 ** 22
SLOT_PHI = (0.0, 0.5 * math.pi, 1.5 * math.pi, math.pi)   # anchors j, j+1, j+2, j+3 of a pair
HD = 64


def anchor_plan():
    """anchor j (1..32) -> (pair, slot); pair n = 24 + (j-1)//4."""
    return {j: (PAIRS[(j - 1) // 4], (j - 1) % 4) for j in range(1, N_ANCHORS + 1)}


def step_thresholds():
    """A*t_l on the 2^-1 grid, strictly between A/(l+2) and A/(l+1) (lane l on iff anchor j <= l)."""
    out = []
    for l in range(1, N_ANCHORS + 1):
        lo, hi = STEP_A / (l + 2), STEP_A / (l + 1)
        at = math.floor((lo + hi) / 2 * 2) / 2
        assert lo + 200 < at < hi - 200, (l, lo, at, hi)
        out.append(at)
    return out


def _bessel_i0(b):
    return sum((b / 2) ** (2 * k) / math.factorial(k) ** 2 for k in range(12))


def _channel_free(model, channel, layers):
    """channel is zero in the embedding and untouched (read or written) in the given layers."""
    if bool((model.model.embed_tokens.weight[:, channel] != 0).any()):
        return False
    for L in layers:
        a, f = model.model.layers[L].self_attn, model.model.layers[L].mlp
        for w in (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, f.gate_proj.weight, f.up_proj.weight):
            if bool((w[:, channel] != 0).any()):
                return False
        for w in (a.o_proj.weight, f.down_proj.weight):
            if bool((w[channel] != 0).any()):
                return False
    return True


def _allocate(vm, L, count):
    model = vm.model
    mlp = model.model.layers[L].mlp
    start = vm.ffn_units.get(L, 0)
    assert start + count <= model.config.intermediate_size, (L, start, count)
    assert torch.count_nonzero(mlp.gate_proj.weight[start:start + count]) == 0
    assert torch.count_nonzero(mlp.up_proj.weight[start:start + count]) == 0
    assert torch.count_nonzero(mlp.down_proj.weight[:, start:start + count]) == 0
    vm.ffn_units[L] = start + count
    return mlp, start


def _clear_units(vm, L, channels):
    """silu(32 ONE) * x * (-1/32) = -x exactly: the residual channel becomes 0 after layer L's FFN."""
    mlp, s = _allocate(vm, L, len(channels))
    one = vm.B.ONE[0]
    for i, c in enumerate(channels, s):
        mlp.gate_proj.weight[i, one] = 32.
        mlp.up_proj.weight[i, c] = 1.
        mlp.down_proj.weight[c, i] = -1 / 32


@torch.no_grad()
def write_anchor_steps(vm, L, ak_lanes, x_lane):
    """L FFN: AK_l = [x >= t_l] exactly (two units per lane)."""
    mlp, s = _allocate(vm, L, 2 * N_ANCHORS)
    one = vm.B.ONE[0]
    for l, (lane, at) in enumerate(zip(ak_lanes, step_thresholds())):
        for k, (off, sign) in enumerate(((0.0, 1.0), (-1.0, -1.0))):
            u = s + 2 * l + k
            mlp.gate_proj.weight[u, x_lane] = STEP_A
            mlp.gate_proj.weight[u, one] = -at + off
            mlp.up_proj.weight[u, one] = 1.
            mlp.down_proj.weight[lane, u] = sign
    return s


@torch.no_grad()
def apply_anchor_readout(vm, divmod, L, q_head, ak_lanes, out_lanes, v_dims):
    """Readout head (layer L, q_head) over anchors identified by ak_lanes (written before L).

    out_lanes: 16 residual channels; out_lanes[2n], out_lanes[2n+1] receive cos, sin(theta_{24+n} N)
    (the ordering of autonomous_phase_compensation's coefficient channels).
    v_dims: 16 free value dims of the kv group (v_dims[2n], v_dims[2n+1] = pair n's C and S)."""
    model, B = vm.model, vm.B
    att = model.model.layers[L].self_attn
    nq, nkv = model.config.num_attention_heads, model.config.num_key_value_heads
    g = q_head // (nq // nkv)
    q0, k0 = q_head * HD, g * HD
    Wq, Wk, Wv, Wo = att.q_proj.weight, att.k_proj.weight, att.v_proj.weight, att.o_proj.weight
    one = B.ONE[0]
    bos = B.MID[0] + divmod.MID_NAMES.index("BOS")
    # ---- structure checks ------------------------------------------------------------------------
    assert not bool((Wq[q0:q0 + HD] != 0).any()), (L, q_head, 'q-head not free')
    assert not bool((Wo[:, q0:q0 + HD] != 0).any()), (L, q_head, 'o_proj block not free')
    others = [h for h in range(g * (nq // nkv), (g + 1) * (nq // nkv)) if h != q_head]
    kdims = [p for p in PAIRS] + [p + HD // 2 for p in PAIRS]
    for d in kdims:
        assert not bool((Wk[k0 + d] != 0).any()), (L, g, 'k dim in use', d)
        for h in others:
            assert not bool((Wq[h * HD + d] != 0).any()), (L, h, 'q reads k dim', d)
    for d in v_dims:
        assert not bool((Wv[k0 + d] != 0).any()), (L, g, 'v dim in use', d)
        for h in others:
            assert not bool((Wo[:, h * HD + d] != 0).any()), (L, h, 'o reads v dim', d)
    for c in list(ak_lanes) + list(out_lanes):
        assert not bool((Wq[:, c] != 0).any()) and not bool((Wk[:, c] != 0).any())
        assert not bool((Wv[:, c] != 0).any()) and not bool((Wo[c] != 0).any()), (L, c)
    # ---- anchor codes: key d^K_j (k dims), value d^V_j (v dims) -------------------------------------
    plan = anchor_plan()
    dK = np.zeros((N_ANCHORS + 2, HD))
    dV = np.zeros((N_ANCHORS + 2, HD))
    for j, (p, slot) in plan.items():
        phi = SLOT_PHI[slot]
        c, s = round(math.cos(phi)), round(math.sin(phi))
        dK[j, p], dK[j, p + HD // 2] = c, s
        n = p - PAIRS[0]
        dV[j, v_dims[2 * n]], dV[j, v_dims[2 * n + 1]] = c, s
    # AK_j = sum_{l >= j} e_l  =>  W e_l = d_l - d_{l+1};  BOS (all lanes on) cancelled with -d_1.
    for l, lane in enumerate(ak_lanes, 1):
        for d in range(HD):
            vk, vv = dK[l, d] - dK[l + 1, d], dV[l, d] - dV[l + 1, d]
            if vk:
                Wk[k0 + d, lane] += vk
            if vv:
                Wv[k0 + d, lane] += vv
    for d in range(HD):
        if dK[1, d]:
            Wk[k0 + d, bos] += -dK[1, d]
        if dV[1, d]:
            Wv[k0 + d, bos] += -dV[1, d]
    # shift: every row without AK_32 (= not BOS, not an anchor) gets -SHIFT_M on pair 31 (real dim)
    Wk[k0 + PAIRS[-1], one] += -SHIFT_M
    Wk[k0 + PAIRS[-1], ak_lanes[-1]] += SHIFT_M
    # query: constant Q_GAIN on every content pair's real dim
    for p in PAIRS:
        Wq[q0 + p, one] = Q_GAIN
    # ---- output: (cos, sin)(theta N) = D/(2 beta) R(a_n) (C, S) ----------------------------------------
    inv_freq = model.model.rotary_emb.inv_freq
    D = 1.0 + N_ANCHORS * _bessel_i0(BETA)
    gain = D / (2 * BETA)
    rot = {}
    for n, p in enumerate(PAIRS):
        js = [j for j, (pp, _s) in plan.items() if pp == p]
        a = float(inv_freq[p]) * (min(js) + 1.5)
        ca, sa = math.cos(a), math.sin(a)
        C, S = q0 + v_dims[2 * n], q0 + v_dims[2 * n + 1]
        Wo[out_lanes[2 * n], C] = gain * ca
        Wo[out_lanes[2 * n], S] = -gain * sa
        Wo[out_lanes[2 * n + 1], C] = gain * sa
        Wo[out_lanes[2 * n + 1], S] = gain * ca
        rot[p] = a
    for W_ in (Wq, Wk, Wv, Wo):
        W_.add_(0.0)
        assert not bool(torch.signbit(W_[W_ == 0]).any())
    return dict(layer=L, q_head=q_head, kv_group=g, ak_lanes=list(ak_lanes), out_lanes=list(out_lanes),
                v_dims=list(v_dims), beta=BETA, q_gain=Q_GAIN, shift_m=SHIFT_M, D=D, gain=gain,
                anchor_offsets=rot)


def _pick_lanes(model, count, layers, exclude=()):
    out = []
    for c in range(model.config.hidden_size):
        if c in exclude:
            continue
        if _channel_free(model, c, layers):
            out.append(c)
            if len(out) == count:
                return out
    raise AssertionError('not enough free channels')


@torch.no_grad()
def apply_fetch_readout(vm, divmod):
    """L0 FFN anchor steps -> L1 q-head 6 readout -> L1 FFN rotates PCB with it (not the spline)."""
    model, B = vm.model, vm.B
    x_lane = vm.phase_compensation['reciprocal_channel']
    phases = list(vm.fetch_phase_compensation['coefficient_channels'])
    layers = range(0, 2)
    # lanes untouched in L0..L1 and zero in the embedding; they are cleared again at L1 FFN, so any
    # later user of the channel still sees 0.
    ak = _pick_lanes(model, N_ANCHORS, layers)
    out = _pick_lanes(model, 16, layers, exclude=set(ak))
    # check: no reader of these channels before their first later writer sees a value (cleared at L1)
    write_anchor_steps(vm, 0, ak, x_lane)
    info = apply_anchor_readout(vm, divmod, 1, 6, ak, out, v_dims=list(range(40, 56)))
    # PCB rotation units of the L1 FFN: gate reads phases[k] and up reads PCB -> gate reads out[k].
    mlp = model.model.layers[1].mlp
    G, U = mlp.gate_proj.weight, mlp.up_proj.weight
    pcb = set(range(B.PCB[0], B.PCB[0] + B.PCB[1]))
    moved = 0
    for u in range(G.shape[0]):
        ups = torch.nonzero(U[u]).flatten().tolist()
        if len(ups) != 1 or ups[0] not in pcb:
            continue
        gates = torch.nonzero(G[u]).flatten().tolist()
        if len(gates) != 1 or gates[0] not in phases:
            continue
        k = phases.index(gates[0])
        G[u, out[k]] = G[u, gates[0]]
        G[u, gates[0]] = 0.0
        moved += 1
    assert moved == 64, moved
    _clear_units(vm, 1, ak + out)
    info.update(moved_pcb_units=moved, bump_layer=0)
    vm.fetch_readout = info
    return vm


@torch.no_grad()
def apply_memory_readout(vm, divmod):
    """L8 FFN anchor steps -> L9 q-head 0 readout into QAXB[0:16]; the L9 spline units are removed."""
    model, B = vm.model, vm.B
    pc = vm.phase_compensation
    x_lane, phases = pc['reciprocal_channel'], list(pc['coefficient_channels'])
    # remove the L9 spline: every L9 FFN unit that writes a coefficient channel
    mlp9 = model.model.layers[9].mlp
    units = torch.nonzero((mlp9.down_proj.weight[phases] != 0).any(dim=0)).flatten().tolist()
    assert len(units) == pc['knots'] + 2, (len(units), pc['knots'])
    for u in units:
        gates = set(torch.nonzero(mlp9.gate_proj.weight[u]).flatten().tolist())
        ups = set(torch.nonzero(mlp9.up_proj.weight[u]).flatten().tolist())
        assert gates <= {B.ONE[0], x_lane} and ups <= {B.ONE[0], x_lane}, (u, gates, ups)
        mlp9.gate_proj.weight[u].zero_()
        mlp9.up_proj.weight[u].zero_()
        mlp9.down_proj.weight[:, u].zero_()
    # nothing else at L9 writes or reads the coefficient channels, and they are 0 at L9 input
    for c in phases:
        for L in (9,):
            a = model.model.layers[L].self_attn
            assert not bool((a.o_proj.weight[c] != 0).any())
            assert not bool((model.model.layers[L].mlp.down_proj.weight[c] != 0).any())
    # AK lanes: zero up to L9 (never written before), cleared at L9 FFN
    ak = _pick_lanes(model, N_ANCHORS, range(0, 10))
    write_anchor_steps(vm, 8, ak, x_lane)
    info = apply_anchor_readout(vm, divmod, 9, 0, ak, phases, v_dims=list(range(0, 16)))
    _clear_units(vm, 9, ak)
    info.update(removed_spline_units=len(units), bump_layer=8)
    vm.memory_readout = info
    return vm


@torch.no_grad()
def apply_memcam_no_recency(vm, divmod):
    """L22 memory CAM: recency lanes (pair 23 real/imag) zeroed; sink level sigma = (15 + cos pi/8)/2."""
    model, B = vm.model, vm.B
    es = vm.end_sink
    L, qh, kv = es['layer'], es['q_head'], es['kv_group']
    att = model.model.layers[L].self_attn
    Wq, Wk = att.q_proj.weight, att.k_proj.weight
    GP, RP, HALFH = divmod.GATE_PAIR, divmod.REC_PAIR, HD // 2
    q0, k0 = qh * HD, kv * HD
    G = float(divmod.G_MEM)
    bos = B.MID[0] + divmod.MID_NAMES.index("BOS")
    end = B.MID[0] + divmod.MID_NAMES.index("END")
    sink_cols = [bos, B.G_MNPE[0], end]
    if getattr(vm, 'seed_park_sink', None):
        sink_cols.append(B.MID[0] + divmod.MID_NAMES.index("SEED"))
    assert set(torch.nonzero(Wq[q0 + GP]).flatten().tolist()) == {B.ONE[0]}
    assert set(torch.nonzero(Wk[k0 + GP]).flatten().tolist()) == set(sink_cols)
    assert bool((Wq[q0 + RP] != 0).any()) and bool((Wk[k0 + RP] != 0).any())
    sigma = (8.0 + 7.0 + math.cos(math.pi / 8)) / 2
    sg = math.sqrt(sigma) * G
    Wq[q0 + GP, B.ONE[0]] = sg
    for c in sink_cols:
        Wk[k0 + GP, c] = sg
    for W_, base in ((Wq, q0), (Wk, k0)):
        W_[base + RP].zero_()
        W_[base + RP + HALFH].zero_()
    vm.memcam_v5 = dict(layer=L, q_head=qh, kv_group=kv, sigma=sigma, sink_gain=sg, recency=0.0,
                        nominal_margin_logits=(8.0 - sigma) * G * G)
    return vm


@torch.no_grad()
def apply_seed_park_and_sink(vm, divmod):
    """The seed frame's closing T_SEED row gets the END row's park key (lane 21 of every park group)
    and the END row's memory-CAM zero-sink key/value (L22).  Frame 1 then has a park target and a
    zero sink <= 35 tokens back, as every later frame has (the previous END), instead of relying on
    BOS at distance = prompt length (an anti-park past 13.6k prompt tokens, and absent from the
    jump emulation's geometry).  No other head reads the SEED column of these rows (asserted)."""
    model, B = vm.model, vm.B
    bos = B.MID[0] + divmod.MID_NAMES.index("BOS")
    end = B.MID[0] + divmod.MID_NAMES.index("END")
    seed = B.MID[0] + divmod.MID_NAMES.index("SEED")
    done = []
    for L, lay in enumerate(model.model.layers):
        Wk, Wv = lay.self_attn.k_proj.weight, lay.self_attn.v_proj.weight
        for g in range(Wk.shape[0] // HD):
            for lane in range(HD):
                r = g * HD + lane
                ge = float(Wk[r, end])
                if ge != 0.0:
                    assert float(Wk[r, seed]) == 0.0, (L, g, lane)
                    Wk[r, seed] = ge
                    done.append(('k', L, g, lane, ge))
    es = vm.end_sink
    Wv = model.model.layers[es['layer']].self_attn.v_proj.weight
    for j in range(8):
        r = es['kv_group'] * HD + j
        assert float(Wv[r, end]) == -1.5 and float(Wv[r, seed]) == 0.0
        Wv[r, seed] = -1.5
        done.append(('v', es['layer'], es['kv_group'], j, -1.5))
    vm.seed_park_sink = done
    return vm


def apply_v5(vm, divmod):
    apply_seed_park_and_sink(vm, divmod)
    apply_fetch_readout(vm, divmod)
    apply_memory_readout(vm, divmod)
    apply_memcam_no_recency(vm, divmod)
    return vm
