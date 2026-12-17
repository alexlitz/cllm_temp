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


# ============================================================================================ v5c
# Anchor tokens.  32 constant tokens T_ANCH(j) follow BOS in every v5 prompt.  Their embedding rows
# carry no ONE lane (so every ordinary key built from ONE / marker lanes is exactly 0 on them at L0)
# and an exact code e^{i phi_j} on one content pair's two AK lanes.  The same embedding lanes feed the
# L0 readout (fetch phases, every row) and the L9 readout (memory phases); no layer before L9 writes
# them.  This replaces the x = 1/N anchor steps above (kept for reference, unused by v5c) and removes
# every use of the L0 uniform head.
# Two anchor layouts (both opt-in builds; the layout is a build parameter, never a global switch):
#   'v5c' (plain build(version=5), sha256 b64acf40): T_ANCH(j) = VBASE + 308 + j, fetch readout L0 q-head 5;
#   'v5f' (the I/O-composable layout used by build_io(version=5): v5f/v5g/v5h/v5i): T_ANCH(j) = VBASE + 900 + j
#         (clear of the I/O wrapper's VBASE+320..855), fetch readout L1 q-head 6, plus an exact anchor flag lane.
ANCH_BASE = {'v5c': 308, 'v5f': 900}
ANCH_BASE_OFFSET = ANCH_BASE['v5f']        # default for prompts of I/O builds (callers pass anchor_base otherwise)


def T_ANCH(divmod, j, base=None):
    return divmod.VBASE + (ANCH_BASE_OFFSET if base is None else base) + j


def anchor_base_for(meta):
    """the anchor id base of a sparse export, from its .json metadata (fetch readout at L0 = v5c layout)."""
    fr = (meta or {}).get('fetch_readout') or {}
    if isinstance(fr, str):
        import ast
        fr = ast.literal_eval(fr)
    return ANCH_BASE['v5c'] if int(fr.get('layer', 1)) == 0 else ANCH_BASE['v5f']


def build_prompt(divmod, code, anchor_base=None):
    """v5 prompt: BOS, the 32 anchor tokens, then the v1..v4 prompt body (instructions, seed)."""
    ids = divmod.build_prompt(code)
    assert ids[0] == divmod.T_BOS
    return [ids[0]] + [T_ANCH(divmod, j, anchor_base) for j in range(N_ANCHORS)] + ids[1:]


def _pick_free(model, count, layers, exclude=(), never_written_before=None):
    out = []
    for c in range(model.config.hidden_size):
        if c in exclude or not _channel_free(model, c, layers):
            continue
        if never_written_before is not None:
            lay = model.model.layers
            if any(bool((lay[L].self_attn.o_proj.weight[c] != 0).any()) or
                   bool((lay[L].mlp.down_proj.weight[c] != 0).any()) for L in range(never_written_before)):
                continue
        out.append(c)
        if len(out) == count:
            return out
    raise AssertionError('not enough free channels')


@torch.no_grad()
def _token_anchor_readout(vm, divmod, L, q_head, ak, out_lanes, v_dims):
    """Readout head over the anchor tokens: K = identity(AK) on the content pairs, V = identity(AK)
    on v_dims, shift -SHIFT_M * ONE on pair 31 (anchors have ONE = 0), q = Q_GAIN * ONE."""
    model, B = vm.model, vm.B
    att = model.model.layers[L].self_attn
    nq, nkv = model.config.num_attention_heads, model.config.num_key_value_heads
    g = q_head // (nq // nkv)
    q0, k0 = q_head * HD, g * HD
    Wq, Wk, Wv, Wo = att.q_proj.weight, att.k_proj.weight, att.v_proj.weight, att.o_proj.weight
    one = B.ONE[0]
    assert not bool((Wq[q0:q0 + HD] != 0).any()) and not bool((Wo[:, q0:q0 + HD] != 0).any()), (L, q_head)
    others = [h for h in range(g * (nq // nkv), (g + 1) * (nq // nkv)) if h != q_head]
    for p in PAIRS:
        for d in (p, p + HD // 2):
            assert not bool((Wk[k0 + d] != 0).any()), (L, g, 'k dim in use', d)
            for h in others:
                assert not bool((Wq[h * HD + d] != 0).any()), (L, h, d)
    for d in v_dims:
        assert not bool((Wv[k0 + d] != 0).any()), (L, g, 'v dim in use', d)
        for h in others:
            assert not bool((Wo[:, h * HD + d] != 0).any()), (L, h, d)
    for n, p in enumerate(PAIRS):
        Wk[k0 + p, ak[2 * n]] = 1.0
        Wk[k0 + p + HD // 2, ak[2 * n + 1]] = 1.0
        Wv[k0 + v_dims[2 * n], ak[2 * n]] = 1.0
        Wv[k0 + v_dims[2 * n + 1], ak[2 * n + 1]] = 1.0
        Wq[q0 + p, one] = Q_GAIN
    Wk[k0 + PAIRS[-1], one] += -SHIFT_M
    inv_freq = model.model.rotary_emb.inv_freq
    D = N_ANCHORS * _bessel_i0(BETA)
    gain = D / (2 * BETA)
    plan = anchor_plan()
    rot = {}
    for n, p in enumerate(PAIRS):
        js = [j for j, (pp, _s) in plan.items() if pp == p]
        a = float(inv_freq[p]) * (min(js) + 1.5)       # anchor j sits at position j (BOS is 0)
        ca, sa = math.cos(a), math.sin(a)
        C, S = q0 + v_dims[2 * n], q0 + v_dims[2 * n + 1]
        Wo[out_lanes[2 * n], C] = gain * ca
        Wo[out_lanes[2 * n], S] = -gain * sa
        Wo[out_lanes[2 * n + 1], C] = gain * sa
        Wo[out_lanes[2 * n + 1], S] = gain * ca
        rot[p] = a
    return dict(layer=L, q_head=q_head, kv_group=g, ak_lanes=list(ak), out_lanes=list(out_lanes),
                v_dims=list(v_dims), beta=BETA, q_gain=Q_GAIN, shift_m=SHIFT_M, D=D, gain=gain,
                anchor_offsets=rot)


@torch.no_grad()
def apply_anchor_tokens(vm, divmod, layout='v5c'):
    assert layout in ANCH_BASE, layout
    base = ANCH_BASE[layout]
    model, B = vm.model, vm.B
    E = model.model.embed_tokens.weight
    one = B.ONE[0]
    pc, fpc = vm.phase_compensation, vm.fetch_phase_compensation
    x_lane, phases = pc['reciprocal_channel'], list(pc['coefficient_channels'])
    # -- AK lanes: zero in every embedding row, never read or written in L0..L9 ------------------
    ak = _pick_free(model, 16, range(0, 10))
    generic = E[divmod.T_BYTE(0) + 1000].clone()          # an unused vocab row: the norm anchors only
    assert torch.count_nonzero(generic) == 4, torch.count_nonzero(generic)   # ONE + 3 norm anchors
    plan = anchor_plan()
    for j, (p, slot) in plan.items():
        t = T_ANCH(divmod, j - 1, base)
        assert torch.equal(E[t], generic), t
        E[t, one] = 0.0
        n = p - PAIRS[0]
        phi = SLOT_PHI[slot]
        E[t, ak[2 * n]] = float(round(math.cos(phi)))
        E[t, ak[2 * n + 1]] = float(round(math.sin(phi)))
    # -- the L0 uniform head and both 1/N splines are removed -----------------------------------------
    att0 = model.model.layers[0].self_attn
    uh = pc['uniform_head'][1]
    assert float(att0.o_proj.weight[x_lane, uh * HD + pc['bos_value_lane']]) == 1.0
    att0.o_proj.weight[x_lane, uh * HD + pc['bos_value_lane']] = 0.0
    removed = {}
    for L in (0, 9):
        mlp = model.model.layers[L].mlp
        units = torch.nonzero((mlp.down_proj.weight[phases] != 0).any(dim=0)).flatten().tolist()
        units = [u for u in units if bool((mlp.gate_proj.weight[u, x_lane] != 0) | (mlp.up_proj.weight[u, x_lane] != 0))
                 or set(torch.nonzero(mlp.gate_proj.weight[u]).flatten().tolist()) == {one}]
        for u in units:
            gates = set(torch.nonzero(mlp.gate_proj.weight[u]).flatten().tolist())
            ups = set(torch.nonzero(mlp.up_proj.weight[u]).flatten().tolist())
            assert gates <= {one, x_lane} and ups <= {one, x_lane}, (L, u, gates, ups)
            mlp.gate_proj.weight[u].zero_()
            mlp.up_proj.weight[u].zero_()
            mlp.down_proj.weight[:, u].zero_()
        assert len(units) == pc['knots'] + 2, (L, len(units))
        removed[L] = len(units)
    for L, lay in enumerate(model.model.layers):           # nothing reads x any more
        for w in (lay.self_attn.q_proj.weight, lay.self_attn.k_proj.weight, lay.self_attn.v_proj.weight,
                  lay.mlp.gate_proj.weight, lay.mlp.up_proj.weight):
            assert not bool((w[:, x_lane] != 0).any()), (L, 'x still read')
    out0 = _pick_free(model, 16, range(0, 2), exclude=set(ak))
    if layout == 'v5f':
        # -- L1 readout (q-head 6, kv group 0): fetch phases for every row; the L1 FFN rotates PCB and IDXB
        #    with them.  (L0 q-head 5 and L0 g0's pair-31 lane stay free for the I/O counting head.)
        vfree = [d for d in range(HD) if not bool((model.model.layers[1].self_attn.v_proj.weight[d] != 0).any())][:16]
        info0 = _token_anchor_readout(vm, divmod, 1, 6, ak, out0, vfree)
    else:
        # -- v5c: L0 readout (q-head 5): fetch phases for every row; the L1 FFN rotates PCB and IDXB --------
        vfree = [d for d in range(HD) if not bool((model.model.layers[0].self_attn.v_proj.weight[d] != 0).any())][:16]
        info0 = _token_anchor_readout(vm, divmod, 0, 5, ak, out0, vfree)
    mlp1 = model.model.layers[1].mlp
    G1, U1 = mlp1.gate_proj.weight, mlp1.up_proj.weight
    bands = set(range(B.PCB[0], B.PCB[0] + 16)) | set(range(B.IDXB[0], B.IDXB[0] + 16))
    moved = 0
    for u in range(G1.shape[0]):
        ups = torch.nonzero(U1[u]).flatten().tolist()
        gates = torch.nonzero(G1[u]).flatten().tolist()
        if len(ups) == 1 and ups[0] in bands and len(gates) == 1 and gates[0] in phases:
            k = phases.index(gates[0])
            G1[u, out0[k]] = G1[u, gates[0]]
            G1[u, gates[0]] = 0.0
            moved += 1
    assert moved == 128, moved
    _clear_units(vm, 1, out0)
    # -- L9 readout (head 0): memory phases into QAXB[0:16]; the L10 rotation is unchanged -------------
    vm.fetch_readout = dict(info0, moved_units=moved)
    info9 = _token_anchor_readout(vm, divmod, 9, 0, ak, phases, list(range(0, 16)))
    vm.memory_readout = info9
    flag = None
    if layout == 'v5f':
        # an exact anchor flag (1 on the anchor rows only, read by nothing in the base build): lets a
        # count-based head (the I/O wrapper's input counter) exclude the anchors
        io_channels = {895, 879, 751, 727, 744} | set(range(86, 94))      # autonomous_qwen05b_io's channels
        flag = _pick_free(model, 1, range(0, 24), exclude=set(ak) | set(out0) | io_channels)[0]
        for j in range(N_ANCHORS):
            E[T_ANCH(divmod, j, base), flag] = 1.0
    vm.anchor_tokens = dict(ids=[T_ANCH(divmod, j, base) for j in range(N_ANCHORS)], ak_lanes=ak, flag_lane=flag,
                            layout=layout, base=base, removed_spline_units=removed, uniform_head_removed=(0, uh))
    for W_ in [model.model.embed_tokens.weight] + [w for lay in model.model.layers for w in
               (lay.self_attn.q_proj.weight, lay.self_attn.k_proj.weight, lay.self_attn.v_proj.weight,
                lay.self_attn.o_proj.weight, lay.mlp.gate_proj.weight, lay.mlp.down_proj.weight)]:
        W_.add_(0.0)
    return vm


@torch.no_grad()
def apply_l2_entry_selector_veto(vm, divmod):
    """L2 group 0 shares its K with the fetch-op CAM (which needs the prompt's instruction-entry rows
    forever) and five generated-row FIXED heads.  Entry rows lose their selector-bank key there
    (K[pairs 0..3, G_INSTRE] = -K[pairs 0..3, ONE]), so at any distance those heads score an entry row
    by the bounded class/park lanes only, never by a RoPE alias of the selector bank."""
    model, B = vm.model, vm.B
    Wk = model.model.layers[2].self_attn.k_proj.weight
    gi = B.G_INSTRE[0]
    done = []
    for j in divmod.SEL_PAIRS:
        for d in (j, j + HD // 2):
            v = float(Wk[d, B.ONE[0]])
            if v != 0.0:
                assert float(Wk[d, gi]) == 0.0
                Wk[d, gi] = -v
                done.append((d, v))
    assert done, 'no selector key in L2 g0'
    vm.l2_entry_selector_veto = done
    return vm


# Selector-bank re-weighting (v5d).  Every FIXED head scores sum_j w_j cos(theta_j (delta - d)) over
# pairs 0..3.  Under the stock fp32 RoPE the angle fl32(theta_j fl32(N)) carries an absolute error up to
# ulp/2 of theta_j N: 0 for pair 0 (theta_0 = 1, exact for N < 2^24), up to 0.5 rad per side for pair 1
# near N = 2^24.  w = (4, 1/4, 1, 1) leans on the exact pair and the two slower ones; pair 1 keeps only
# enough weight to break pair 0's near-returns.  Measured EXH (analysis/rebuild_05b_v5/
# prove_selector_bank.py): the bank's positional gap over the tail stays >= 0.087 G^2 up to 2^24
# (w = 1,1,1,1: negative from ~14M on).  Powers of two: the rescale is exact.
SEL_WEIGHTS = (4.0, 0.25, 1.0, 1.0)


@torch.no_grad()
def apply_selector_reweight(vm, divmod, weights=SEL_WEIGHTS):
    model = vm.model
    heads = 0
    for L, lay in enumerate(model.model.layers):
        Wq = lay.self_attn.q_proj.weight
        for h in range(Wq.shape[0] // HD):
            blk = Wq[h * HD:(h + 1) * HD]
            if not bool((blk[list(divmod.SEL_PAIRS) + [j + HD // 2 for j in divmod.SEL_PAIRS]] != 0).any()):
                continue
            heads += 1
            for j, w in zip(divmod.SEL_PAIRS, weights):
                blk[j] *= w
                blk[j + HD // 2] *= w
    assert heads == 77, heads
    vm.selector_reweight = dict(weights=list(weights), heads=heads)
    return vm


def apply_v5(vm, divmod, layout='v5c'):
    apply_seed_park_and_sink(vm, divmod)
    apply_anchor_tokens(vm, divmod, layout)
    apply_l2_entry_selector_veto(vm, divmod)
    apply_memcam_no_recency(vm, divmod)
    import os as _os
    if _os.environ.get('LLMVM_05B_SELW'):          # research switch: selector re-weighting (v5 variants)
        apply_selector_reweight(vm, divmod, tuple(float(x) for x in _os.environ['LLMVM_05B_SELW'].split(',')))
    # apply_selector_reweight is NOT part of v5 (v5d experiment, docs §7): it raises pair 0's near-returns
    # (cos 6 = 0.96) and breaks a prompt relay of instruction 0 next to the anchor block (base:imm token 1).
    return vm
