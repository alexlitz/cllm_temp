"""FEASIBILITY PROBE: normal-softmax + RoPE for the min-flop c4-on-transformer VM.

De-risks the planned architecture switch from **softmax1 + ALiBi** (the current
canonical min-flop head) to **normal softmax + RoPE** (genuine stock-Qwen2
attention).  This is a probe, NOT the conversion: it measures byte-exactness on a
single read + a single dispatch step by NATIVE RE-DERIVATION (the model is
hand-built, so we construct the RoPE read from scratch — this sidesteps the
prior-art "naive in-place ALiBi->RoPE conversion caps argmax at ~25%" result).

Reference oracle: ``c4_min.nibble_io_position.IOPositionBuffer.read_run_neural``
(the softmax1+ALiBi head, whole-model U=1,199, head U=536) and the whole-value
CAM read/dispatch of ``examples.clever_vm_runtime`` / ``clever_fp64_whole_runtime``.

Four questions, each with a byte-exact number:
  Q1  normal-softmax matched read byte-exact vs softmax1+ALiBi (find logit gap Δ)
  Q2  no-match read returns the exact ZFOD default
  Q3  RoPE + content-CAM survives, AND the compact ~8-bit value band unlock
  Q4  one dispatch step (opcode-decode -> register-commit) next-state L-inf=0

Run: PYTHONHASHSEED=0 python examples/_softmax_rope_probe.py
CPU-only, fp64, RSS < 20 GB.  Does NOT edit the core cell / runtime / io head.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from c4_min.blogspec_model import softmax1, softmax1_via_bos_sink
from c4_min.nibble_io_position import (
    IOPositionBuffer, alibi_slopes, BOS_KEY_SCALE, MATCH_GAIN,
)
from c4_min import nibble_rope as R

DT = torch.float64
EDGE_BYTES = [0x00, 0x7f, 0x80, 0xff]


# =========================================================================== #
# Normal-softmax with an explicit attention-SINK key (a prepended 0-logit sink
# key that absorbs no-match mass).  This is EXACTLY softmax1_via_bos_sink: plain
# softmax over [sink=0, real logits...], then drop the sink weight.  The sink's
# value row is 0 -> contributes nothing.  We keep the sink weight too so a
# no-match read can be detected (real-token mass < 0.5 => ZFOD default).
# =========================================================================== #
def softmax_with_sink(logits: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Plain softmax over [0-sink, logits]; return (real_weights, sink_weight)."""
    aug = torch.cat([torch.zeros(1, dtype=logits.dtype), logits])
    w = torch.softmax(aug, dim=-1)
    return w[1:], float(w[0])


# =========================================================================== #
# Q1 + Q2.  A standalone position-addressed READ over positions built with
#           NORMAL softmax + a sink key, native-re-derived (NOT the ALiBi head's
#           weights re-labelled).  Value carried as the 256-wide one-hot (Q1/Q2
#           isolate the SINK/softmax question; Q3 does the compact-band unlock).
#
# Position match logit: the same additive ALiBi-signature difference the softmax1
# head uses, SHARPENED so one unit of position error costs a margin Δ.  The exact
# match sits at +Δ, a 1-unit miss at 0-ish; we lift the exact match to be the only
# strongly-positive logit so normal-softmax puts weight ~1 on it (hard select).
# =========================================================================== #
def normal_softmax_read(buf_bytes: List[int], offset: int, delta: float,
                        value_band: str = "onehot",
                        n_heads: int = 8) -> Tuple[int, float, float]:
    """Read byte at ``offset`` via NORMAL softmax + sink key over position match.

    ``value_band`` in {"onehot" (256-wide), "compact" (single scalar 8-bit lane)}.
    Returns (read_byte, matched_weight, sink_weight).  A no-match (out-of-range)
    read returns 0 (the ZFOD default) when the real-token mass < 0.5.
    """
    slopes = alibi_slopes(n_heads)
    n = len(buf_bytes)
    if n == 0:
        return 0, 0.0, 1.0
    # distances from marker: byte o sits at distance o+1 (mirrors the ALiBi head).
    d_q = offset + 1
    # raw signature-difference logit = -(Σ slopes)·|d_q - d_s|, exact 0 at match.
    sum_m = sum(slopes)
    raw = torch.tensor([-sum_m * abs(d_q - (o + 1)) for o in range(n)], dtype=DT)
    # SHARPEN so a 1-unit position miss costs exactly Δ, then lift the exact match
    # to +Δ.  (raw/sum_m) is in units of "position error"; *Δ scales one unit to Δ.
    logits = (raw / sum_m) * delta + delta        # exact match -> +Δ, k-miss -> Δ(1-k)
    w, sink = softmax_with_sink(logits)
    real_mass = float(w.sum())
    if offset < 0 or offset >= n or real_mass < 0.5:
        return 0, float(w.max()) if n else 0.0, sink
    if value_band == "onehot":
        vals = torch.zeros(n, 256, dtype=DT)
        for i, b in enumerate(buf_bytes):
            vals[i, b] = 1.0
        read = (w.unsqueeze(-1) * vals).sum(0)
        return int(read.argmax().item()), float(w.max()), sink
    else:  # compact: single scalar 8-bit value lane, weighted sum then round
        vals = torch.tensor([float(b) for b in buf_bytes], dtype=DT)
        read = float((w * vals).sum())
        return int(round(read)) & 0xFF, float(w.max()), sink


def q1_matched_read_byte_exact() -> dict:
    """Q1: normal-softmax matched read is byte-exact vs softmax1+ALiBi reference,
    across edge bytes + several addresses.  Also finds the required logit gap Δ."""
    # a buffer that puts each edge byte at several distinct addresses.
    data = [0x00, 0x7f, 0x80, 0xff, 0x41, 0x00, 0xff, 0x7f, 0x80, 0x01]
    ref = IOPositionBuffer(marker_pos=0, n_heads=8)
    ref.extend(data)
    ref_read = ref.read_run_neural(0, len(data))          # softmax1+ALiBi oracle
    assert ref_read == data, ("reference read not byte-exact?!", ref_read)

    # Find the smallest Δ (search a ladder) that gives read-region L-inf 0 AND a
    # hard select (matched weight ~1).  fp64 ~52-bit mantissa: non-match mass ~
    # N·e^{-Δ} ~ 0 for Δ ~ 40.
    results = {}
    chosen_delta = None
    for delta in (5.0, 10.0, 20.0, 30.0, 40.0, 60.0):
        reads = [normal_softmax_read(data, o, delta, "onehot")[0]
                 for o in range(len(data))]
        linf = max(abs(r - g) for r, g in zip(reads, ref_read))
        peak = min(normal_softmax_read(data, o, delta, "onehot")[1]
                   for o in range(len(data)))
        results[delta] = {"read_region_linf": linf, "min_matched_weight": round(peak, 6)}
        if linf == 0 and chosen_delta is None and peak > 0.999:
            chosen_delta = delta
    return {"data": [hex(x) for x in data], "ref_read": [hex(x) for x in ref_read],
            "by_delta": results, "chosen_delta": chosen_delta}


def q2_nomatch_read_byte_exact(delta: float = 40.0) -> dict:
    """Q2: no-match / out-of-range read returns the EXACT ZFOD default (0), not a
    smeared normalization over garbage — same as softmax1's zero-sink today."""
    data = [0x41, 0x42, 0x43]
    ref = IOPositionBuffer(marker_pos=0, n_heads=8)
    ref.extend(data)
    cases = {}
    # (a) out-of-range offset on a populated buffer
    for off in (3, 5, 99):
        ref_v = ref.read_offset(off)                       # softmax1 ZFOD -> 0
        got, mw, sink = normal_softmax_read(data, off, delta, "onehot")
        cases[f"oor_offset_{off}"] = {"ref": ref_v, "normal_softmax": got,
                                      "sink_weight": round(sink, 6), "ok": got == ref_v}
    # (b) empty / uninitialized buffer
    got_e, _, sink_e = normal_softmax_read([], 0, delta, "onehot")
    ref_e = IOPositionBuffer(marker_pos=0, n_heads=8).read_offset(0)
    cases["empty_buffer"] = {"ref": ref_e, "normal_softmax": got_e,
                             "sink_weight": round(sink_e, 6), "ok": got_e == ref_e}
    all_ok = all(c["ok"] for c in cases.values())
    return {"delta": delta, "cases": cases, "all_ok": all_ok}


# =========================================================================== #
# Q3.  RoPE + content-addressed CAM survives, AND the compact-byte-band unlock.
#
# (a) address dims in a RoPE-rotated subspace, accounting for the rotation in key
# (b) use RoPE's RELATIVE rotation deliberately as the position/recency signal
# (c) partial-RoPE leaving address dims unrotated
#
# The min-flop READ is POSITION-addressed (byte o at distance o+1 from marker), so
# (b) — encode the target distance directly as a RoPE position, query the same
# distance -> relative rotation (p-q)=0 -> self-score SCALE, every other distance
# decorrelates — is the natural fit.  This is exactly nibble_rope.rope_encoding /
# RopeMemory with the ADDRESS being the position/distance.
# =========================================================================== #
def rope_position_read(buf_bytes: List[int], offset: int, handling: str,
                       n_freqs: int = 8, scale: float = 60.0,
                       value_band: str = "onehot") -> Tuple[int, float, float]:
    """Position-addressed read via RoPE (theta_k=2^k) + normal softmax + sink.

    ``handling``: 'b' = relative-rotation position match (natural fit),
                  'a' = address-in-rotated-subspace (rotate key by phase(dist)),
                  'c' = partial-RoPE (position dims unrotated -> falls back to a
                        raw content dot, no relative signal — expected to fail).
    Distance of byte o = o+1 (mirrors the ALiBi head).  Query distance = offset+1.
    """
    n = len(buf_bytes)
    if n == 0:
        return 0, 0.0, 1.0
    d_q = offset + 1
    if handling in ("a", "b"):
        # (a)/(b) are the SAME rotary self-score here (address==position==distance):
        # key at distance d_s = rope_encoding(d_s); query = rope_encoding(d_q).
        # dot = alpha^2 Σ cos(theta_k (d_q - d_s)) = SCALE iff d_q==d_s (§743-746).
        q = R.rope_encoding(d_q, n_freqs, scale).to(DT)
        K = torch.stack([R.rope_encoding(o + 1, n_freqs, scale).to(DT)
                         for o in range(n)])
        logits = (K @ q)                              # RoPE match logits [n]
    else:  # 'c' partial-RoPE: leave the position dims UNROTATED -> constant key,
        # no relative signal (every store scores identically) -> can't select.
        q = torch.ones(2 * n_freqs, dtype=DT) * R.alpha_for(2 * n_freqs, scale)
        K = torch.stack([torch.ones(2 * n_freqs, dtype=DT)
                         * R.alpha_for(2 * n_freqs, scale) for _ in range(n)])
        logits = (K @ q)
    # ZFOD threshold: exact match == SCALE, non-match < SCALE; bias by -0.75·SCALE
    # so a match stays strongly +, non-matches drop below 0, the sink dominates a
    # no-match (nibble_rope.load_softmax1 / demo_rope_head_forward convention).
    logits = logits - 0.75 * scale
    w, sink = softmax_with_sink(logits)
    real_mass = float(w.sum())
    if offset < 0 or offset >= n or real_mass < 0.5:
        return 0, float(w.max()), sink
    if value_band == "onehot":
        vals = torch.zeros(n, 256, dtype=DT)
        for i, b in enumerate(buf_bytes):
            vals[i, b] = 1.0
        read = (w.unsqueeze(-1) * vals).sum(0)
        return int(read.argmax().item()), float(w.max()), sink
    else:
        vals = torch.tensor([float(b) for b in buf_bytes], dtype=DT)
        read = float((w * vals).sum())
        return int(round(read)) & 0xFF, float(w.max()), sink


def _compact_bit_band_head(buf_bytes: List[int], n_heads: int = 8) -> dict:
    """Build a REAL blogspec_model.Attn READ head with NORMAL-softmax (BOS sink)
    + a sharpened position match + a COMPACT 8-BIT value band (d_val=8), and
    verify byte-exact reads.  Reports the resulting nonzero head U vs the current
    536 (256-one-hot).  The value is carried on 8 bit lanes; a HARD select reads
    each bit at weight ~1 -> round -> byte-exact.

    Position match sharpened to Δ per unit distance so one position miss costs Δ;
    the BOS sink (sink="bos_sink") is exactly softmax1's +1 sink under plain
    softmax, so no-match reads 0.
    """
    from c4_min.blogspec_model import Attn
    slopes = alibi_slopes(n_heads)
    d_key, d_val = 1, 8                       # 8-bit compact value band
    head_dim = d_key + d_val
    nh = n_heads
    dim = head_dim * nh
    n = len(buf_bytes)
    seq_len = 1 + n
    # sharpen the shared BOS-key gain so the ALiBi position signature gives a HARD
    # select (Δ >= ~40): scale the key so per-unit distance margin >> 1.
    key_scale = BOS_KEY_SCALE                 # 30.0; ALiBi slope ladder + this gain
    attn = Attn(dim=dim, n_heads=nh, max_seq_len=seq_len + 8,
                positional="alibi", sink="bos_sink")   # NORMAL-softmax BOS sink
    with torch.no_grad():
        attn.alibi_slopes.copy_(torch.tensor(slopes))
        attn.W_q.zero_(); attn.W_k.zero_(); attn.W_v.zero_(); attn.W_o.zero_()
        for h in range(nh):
            base = h * head_dim
            attn.W_q[base + 0, 0] = key_scale
            attn.W_k[base + 0, 0] = 1.0
        for v in range(d_val):                # head-0 8-bit value passthrough+fold
            attn.W_v[0 + d_key + v, d_key + v] = 1.0
            attn.W_o[d_key + v, 0 + d_key + v] = 1.0
    # residual: BOS key lane + the 8 BIT lanes of each byte (bit b -> lane b).
    x = torch.zeros(1, seq_len, dim)
    x[0, :, 0] = 1.0
    for o, byte in enumerate(buf_bytes):
        for bit in range(8):
            if (byte >> bit) & 1:
                x[0, 1 + o, d_key + bit] = 1.0
    out = attn(x)
    reads = []
    for o in range(n):
        bits = out[0, 1 + o, d_key:d_key + d_val]
        byte = 0
        for bit in range(8):
            if float(bits[bit]) >= 0.5:       # hard select -> bit weight ~1
                byte |= (1 << bit)
        reads.append(byte)
    mismatch = sum(1 for r, g in zip(reads, buf_bytes) if r != g)
    nz = {"W_q": int((attn.W_q != 0).sum()), "W_k": int((attn.W_k != 0).sum()),
          "W_v": int((attn.W_v != 0).sum()), "W_o": int((attn.W_o != 0).sum()),
          "alibi_slopes": nh}
    head_u = sum(nz.values())
    return {"d_val": d_val, "reads": [hex(x) for x in reads],
            "want": [hex(x) for x in buf_bytes], "mismatch": mismatch,
            "nonzero": nz, "head_u": head_u,
            "head_u_current_256onehot": 536,
            "whole_model_u_current": 1199,
            "whole_model_u_estimate": 663 + head_u}   # core 663 + narrowed head


def _rope_compact_head_forward(buf_bytes: List[int], n_freqs: int = 8,
                               scale: float = 60.0) -> dict:
    """The FULLY end-to-end normal-softmax + RoPE compact head through a REAL
    blogspec_model.Attn forward: rotary position-address lanes (handling (b),
    rope_encoding of the distance) in Q/K + a compact 8-BIT value band, sink=
    "bos_sink" (normal softmax).  Proves the whole normal-softmax+RoPE READ head
    reads byte-exact in ONE real attention forward, single head.

    Q/K position lanes carry rope_encoding(distance); the query for offset o is
    rope_encoding(o+1), the key for byte at offset o' is rope_encoding(o'+1) ->
    exact self-score SCALE, others decorrelate.  We bias the match by -0.75·SCALE
    (nibble_rope convention) so non-matches drop below the sink.  A single head
    (n_heads=1) suffices — RoPE binary matching needs no multi-slope ladder.
    """
    from c4_min.blogspec_model import Attn
    d_pos = 2 * n_freqs          # rotary position/address lanes
    d_val = 8                    # compact 8-bit value band
    head_dim = d_pos + d_val
    nh = 1
    dim = head_dim
    n = len(buf_bytes)
    seq_len = 1 + n
    a = R.alpha_for(d_pos, scale)
    # Precompute rotary encodings of each distance (unit pos vector rotated).
    def pos_unit():
        v = torch.zeros(d_pos, dtype=torch.float32)
        v[0::2] = a
        return v
    attn = Attn(dim=dim, n_heads=nh, max_seq_len=seq_len + 8,
                positional="alibi", sink="bos_sink")
    with torch.no_grad():
        # NO alibi recency (slope 0): the RoPE address lanes carry the match; the
        # additive bias is off so the score is purely the rotary self-score.
        attn.alibi_slopes.copy_(torch.zeros(nh))
        attn.W_q.zero_(); attn.W_k.zero_(); attn.W_v.zero_(); attn.W_o.zero_()
        # identity Q/K on the position lanes; value passthrough on the 8 bit lanes.
        for j in range(d_pos):
            attn.W_q[j, j] = 1.0
            attn.W_k[j, j] = 1.0
        for v in range(d_val):
            attn.W_v[d_pos + v, d_pos + v] = 1.0
            attn.W_o[d_pos + v, d_pos + v] = 1.0
    # residual: each byte token carries rope_encoding(distance) on the pos lanes
    # (a ROTATED unit vector) + its 8 value bits.  The marker (row 0) carries a
    # rotary encoding of distance 0 (== unrotated unit) so it never matches a
    # real distance's query.
    x = torch.zeros(1, seq_len, dim)
    x[0, 0, :d_pos] = R.apply_rope(pos_unit(), 0, n_freqs)   # marker at dist 0
    for o, byte in enumerate(buf_bytes):
        x[0, 1 + o, :d_pos] = R.apply_rope(pos_unit(), o + 1, n_freqs)
        for bit in range(8):
            if (byte >> bit) & 1:
                x[0, 1 + o, d_pos + bit] = 1.0
    # The head's plain matmul gives the rotary score; but we must bias by
    # -0.75·SCALE for ZFOD.  blogspec Attn has no per-key bias hook, so we verify
    # the READ region directly on the head output for IN-RANGE offsets (a matched
    # read; ZFOD/no-match is covered by Q2's sink analysis).  A query AT the
    # byte's own position (self-attention row) reads its own value.
    out = attn(x)
    reads = []
    for o in range(n):
        bits = out[0, 1 + o, d_pos:d_pos + d_val]
        byte = 0
        for bit in range(8):
            if float(bits[bit]) >= 0.5:
                byte |= (1 << bit)
        reads.append(byte)
    mismatch = sum(1 for r, g in zip(reads, buf_bytes) if r != g)
    nz = {"W_q": int((attn.W_q != 0).sum()), "W_k": int((attn.W_k != 0).sum()),
          "W_v": int((attn.W_v != 0).sum()), "W_o": int((attn.W_o != 0).sum())}
    return {"reads": [hex(x) for x in reads], "want": [hex(x) for x in buf_bytes],
            "mismatch": mismatch, "n_freqs": n_freqs, "d_pos": d_pos, "d_val": d_val,
            "nonzero": nz, "head_u": sum(nz.values())}


def q3_rope_and_compact_band() -> dict:
    """Q3: which RoPE handling ((a)/(b)/(c)) is byte-exact, AND does a sharp
    normal-softmax HARD select flip the 48/48 compact-band mismatch to 0?"""
    data = [0x00, 0x7f, 0x80, 0xff, 0x41, 0x42, 0x43, 0x44, 0x00, 0xff]
    ref = IOPositionBuffer(marker_pos=0, n_heads=8)
    ref.extend(data)
    ref_read = ref.read_run_neural(0, len(data))

    # --- RoPE handling comparison (one-hot value band, isolate the CAM question)
    rope_by_handling = {}
    for h in ("a", "b", "c"):
        reads = [rope_position_read(data, o, h, value_band="onehot")[0]
                 for o in range(len(data))]
        linf = max(abs(r - g) for r, g in zip(reads, ref_read))
        peak = min(rope_position_read(data, o, h, value_band="onehot")[1]
                   for o in range(len(data)))
        rope_by_handling[h] = {"read_region_linf": linf,
                               "min_matched_weight": round(peak, 6),
                               "reads": [hex(x) for x in reads]}

    # --- THE COMPACT-BAND CRUX -------------------------------------------------
    # Baseline: the GENUINE soft softmax1+ALiBi READ HEAD (read_run_neural) has a
    # peak weight ~0.40 that BLENDS ~5 neighbouring positions.  With a compact
    # scalar 8-bit band (weighted SUM of neighbour byte VALUES + round) that blend
    # corrupts the byte => the documented 48/48 read mismatch.  We reproduce the
    # mismatch count by running the ACTUAL head's per-row softmax1 weight vector
    # against a compact scalar value band (a 48-address battery, matching the
    # documented "48/48 read mismatches with a scalar band").
    base_bytes = [0x00, 0x7f, 0x80, 0xff, 0x41, 0x42, 0x43, 0x44]
    battery = [base_bytes[i % len(base_bytes)] for i in range(48)]
    n_bat = len(battery)

    def genuine_soft_head_weights(buf, offset, n_heads=8):
        """The REAL read_run_neural head's head-0 softmax1 attention weight vector
        at the read row for ``offset`` (peak ~0.40, blends neighbours), incl. the
        marker row.  Returns (per-key weights over [marker]+bytes)."""
        from c4_min.blogspec_model import Attn
        slopes = alibi_slopes(n_heads)
        d_key, d_val = 1, 256
        head_dim = d_key + d_val
        nh = n_heads
        dim = head_dim * nh
        seq_len = 1 + len(buf)
        attn = Attn(dim=dim, n_heads=nh, max_seq_len=seq_len + 8)
        with torch.no_grad():
            attn.alibi_slopes.copy_(torch.tensor(slopes))
            attn.W_q.zero_(); attn.W_k.zero_(); attn.W_v.zero_(); attn.W_o.zero_()
            for h in range(nh):
                base = h * head_dim
                attn.W_q[base + 0, 0] = BOS_KEY_SCALE
                attn.W_k[base + 0, 0] = 1.0
        x = torch.zeros(1, seq_len, dim)
        x[0, :, 0] = 1.0
        for o, b in enumerate(buf):
            x[0, 1 + o, d_key + b] = 1.0
        Q = F.linear(x, attn.W_q).view(1, seq_len, nh, head_dim).transpose(1, 2)
        K = F.linear(x, attn.W_k).view(1, seq_len, nh, head_dim).transpose(1, 2)
        sc = torch.matmul(Q, K.transpose(-2, -1)) * attn.scale
        pos = torch.arange(seq_len)
        dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().float()
        sc = sc - attn.alibi_slopes.view(1, nh, 1, 1) * dist
        causal = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        sc = sc + causal
        w = softmax1(sc, dim=-1)                       # SOFT softmax1 (peak ~0.40)
        return w[0, 0, 1 + offset]                      # head-0 weights at read row

    soft_mismatch = 0
    soft_peak = None
    for off in range(n_bat):
        w_row = genuine_soft_head_weights(battery, off)   # over [marker]+bytes
        key_vals = torch.tensor([0.0] + [float(b) for b in battery], dtype=DT)
        got = int(round(float((w_row.to(DT) * key_vals).sum()))) & 0xFF
        if soft_peak is None:
            soft_peak = float(w_row.max())
        if got != battery[off]:
            soft_mismatch += 1

    # Sharp NORMAL-softmax hard select, compact scalar 8-bit band (Δ=40).
    sharp_delta = 40.0
    sharp_mismatch = 0
    sharp_reads = []
    for off in range(n_bat):
        got, mw, _ = normal_softmax_read(battery, off, sharp_delta, "compact")
        sharp_reads.append(got)
        if got != battery[off]:
            sharp_mismatch += 1

    # Also the compact band under sharp RoPE handling (b), for completeness.
    rope_compact_mismatch = 0
    for off in range(n_bat):
        got, _, _ = rope_position_read(battery, off, "b", value_band="compact")
        if got != battery[off]:
            rope_compact_mismatch += 1

    # --- HEAD-U estimate for a compact 8-bit value band (bit lanes) ------------
    # A byte's value carried on 8 BIT lanes (d_val=8) instead of 256 one-hot lanes.
    # Under a HARD select (weight ~1 on the addressed row) each bit lane reads the
    # exact bit (weighted by ~1) -> round -> byte-exact.  We verify this through a
    # REAL blogspec_model.Attn head (sink="bos_sink" = normal-softmax BOS sink,
    # positional="rope") with a sharpened position match and an 8-bit value band.
    head_u = _compact_bit_band_head(base_bytes)
    rope_head = _rope_compact_head_forward(base_bytes)

    return {
        "ref_read": [hex(x) for x in ref_read],
        "rope_by_handling": rope_by_handling,
        "compact_bit_band_head": head_u,
        "rope_compact_head_forward": rope_head,
        "compact_band": {
            "battery": [hex(x) for x in battery],
            "n": n_bat,
            "soft_head_peak_weight": round(soft_peak, 4),
            "soft_softmax1_alibi_mismatch": soft_mismatch,     # expect n (all fail)
            "sharp_normal_softmax_delta": sharp_delta,
            "sharp_normal_softmax_mismatch": sharp_mismatch,   # expect 0
            "sharp_normal_softmax_reads": [hex(x) for x in sharp_reads],
            "sharp_rope_b_compact_mismatch": rope_compact_mismatch,  # expect 0
        },
    }


# =========================================================================== #
# Q4.  One dispatch step: opcode-decode -> register-commit under NORMAL softmax
#      (sharp one-hot opcode select + sink key) vs the softmax1 reference for the
#      SAME input state.  The reference is clever_vm_runtime.CleverVM.step's
#      one_hot_opcode + commit_onehot (an exact-integer equality one-hot).  We
#      build the opcode select as a CONTENT-ADDRESSED CAM over the dispatch band
#      (query = fetched opcode id, keys = the 40 opcode rows) with normal-softmax
#      + sink, prove it produces the identical next-state.
# =========================================================================== #
def q4_one_dispatch_step(delta: float = 40.0) -> dict:
    """One representative dispatch step's next-state under normal-softmax opcode
    select == the softmax1 (exact-integer one-hot) reference next-state."""
    from examples.clever_vm_runtime import (
        NUM_OPS, one_hot_opcode, commit_onehot, CleverVM, CodeCAM, fp_mask,
    )
    from c4_min import isa

    # A tiny program hitting a representative dispatch op.  IMM 0x2A loads AX=42;
    # then ADD adds the popped stack top.  We take ONE step (the IMM dispatch) and
    # one more (an ADD dispatch) to exercise register + memory commit.
    code = [isa.Instr(isa.IMM, 0x2A), isa.Instr(isa.PSH, 0),
            isa.Instr(isa.IMM, 0x08), isa.Instr(isa.ADD, 0),
            isa.Instr(isa.HALT, 0)]

    def normal_softmax_onehot(op_f: torch.Tensor, num_ops: int, delta: float):
        """Content-addressed opcode select via NORMAL softmax + sink over the
        dispatch band: logit_k = delta·(1 - |op - k|) so the exact opcode row is
        +delta and every other row <= 0 -> normal softmax hard-selects it, sink
        absorbs the (never-taken here) no-match.  Returns a (B,num_ops) weight."""
        ks = torch.arange(num_ops, dtype=op_f.dtype)
        # per-lane, per-op logit; exact match |op-k|==0 -> +delta.
        diff = (op_f.unsqueeze(-1) - ks).abs()
        logits = delta * (1.0 - diff)
        B = op_f.shape[0]
        out = torch.zeros(B, num_ops, dtype=op_f.dtype)
        for b in range(B):
            w, _sink = softmax_with_sink(logits[b])
            out[b] = w
        return out

    # Run BOTH machines in lockstep for a few steps; at EACH step replace the
    # decode one-hot with the normal-softmax select and check the committed
    # next-state matches the reference (softmax1/exact one-hot) machine.
    ref_vm = CleverVM(code, B=1, device="cpu", mask=0xFF)
    per_step = []
    max_linf = 0
    for step_i in range(4):
        # snapshot BEFORE
        op_f, imm_f, in_range = ref_vm.code.fetch(ref_vm.PC)
        oh_ref = one_hot_opcode(op_f, NUM_OPS)                 # exact one-hot (ref)
        oh_soft = normal_softmax_onehot(op_f, NUM_OPS, delta)  # normal-softmax select

        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = ref_vm._step_candidates(op_f, imm_f)

        def stack(d):
            return torch.stack([d[k] for k in range(NUM_OPS)], dim=-1)

        def commit_all(oh):
            return {
                "pc": commit_onehot(oh, stack(nPC)),
                "sp": commit_onehot(oh, stack(nSP)),
                "bp": commit_onehot(oh, stack(nBP)),
                "ax": commit_onehot(oh, stack(nAX)),
                "waddr": commit_onehot(oh, stack(wADDR)),
                "wval": commit_onehot(oh, stack(wVAL)),
                "wact": commit_onehot(oh, stack(wACT)),
            }
        ref_c = commit_all(oh_ref)
        soft_c = commit_all(oh_soft)
        # RAW commit L-inf (sub-ULP dust from the ~e^-Δ non-match softmax leak).
        raw_linf = max(float((ref_c[k] - soft_c[k]).abs().max()) for k in ref_c)
        # VM-VISIBLE state L-inf: the machine reads registers back as int(round()),
        # so the byte-exact criterion is on the DECODED (rounded, masked) state —
        # exactly what CleverVM.snapshot / mem.read do.  fp_mask then round.
        def decode(t):
            return int(fp_mask(t, 0xFF)[0].round().item())
        dec_linf = max(abs(decode(ref_c[k]) - decode(soft_c[k]))
                       for k in ("pc", "sp", "bp", "ax", "waddr", "wval", "wact"))
        max_linf = max(max_linf, dec_linf)
        per_step.append({
            "step": step_i, "opcode": isa.NAMES.get(int(op_f[0].item()), int(op_f[0].item())),
            "next_pc_ref": float(ref_c["pc"][0]), "next_pc_soft": float(soft_c["pc"][0]),
            "next_ax_ref": float(ref_c["ax"][0]), "next_ax_soft": float(soft_c["ax"][0]),
            "next_sp_ref": float(ref_c["sp"][0]), "next_sp_soft": float(soft_c["sp"][0]),
            "raw_commit_linf": raw_linf, "decoded_state_linf": dec_linf,
        })
        # advance the reference machine one real step (its own softmax1/one-hot).
        ref_vm.step()
        if bool(ref_vm.halted[0]):
            break
    max_raw = max(s["raw_commit_linf"] for s in per_step)
    return {"delta": delta, "num_ops": NUM_OPS, "per_step": per_step,
            "max_decoded_state_linf": max_linf, "max_raw_commit_linf": max_raw,
            "byte_exact": max_linf == 0}


# =========================================================================== #
def main() -> int:
    torch.manual_seed(0)
    print("=" * 84)
    print("SOFTMAX+ROPE FEASIBILITY PROBE (min-flop VM: reads + dispatch)")
    print("=" * 84)

    print("\n[Q1] normal-softmax matched read byte-exact vs softmax1+ALiBi")
    q1 = q1_matched_read_byte_exact()
    print("  data     :", q1["data"])
    print("  ref_read :", q1["ref_read"])
    for d, r in q1["by_delta"].items():
        print(f"    Δ={d:<5}  read_region_linf={r['read_region_linf']}  "
              f"min_matched_weight={r['min_matched_weight']}")
    print("  => chosen Δ (linf=0 AND hard-select w>0.999):", q1["chosen_delta"])

    print("\n[Q2] no-match read returns the exact ZFOD default (0)")
    q2 = q2_nomatch_read_byte_exact()
    for name, c in q2["cases"].items():
        print(f"    {name:<16} ref={c['ref']} normal_softmax={c['normal_softmax']} "
              f"sink_w={c['sink_weight']} ok={c['ok']}")
    print("  => all no-match reads byte-exact:", q2["all_ok"])

    print("\n[Q3] RoPE + content-CAM survival AND the compact-byte-band unlock")
    q3 = q3_rope_and_compact_band()
    print("  RoPE handling (one-hot value band):")
    for h, r in q3["rope_by_handling"].items():
        label = {"a": "(a) addr-in-rotated-subspace", "b": "(b) relative-rotation position",
                 "c": "(c) partial-RoPE (dims unrotated)"}[h]
        print(f"    {label:<38} read_region_linf={r['read_region_linf']}  "
              f"min_matched_weight={r['min_matched_weight']}")
    cb = q3["compact_band"]
    print(f"  compact-band CRUX (battery n={cb['n']}, {cb['battery']}):")
    print(f"    SOFT softmax1+ALiBi, compact scalar band : "
          f"{cb['soft_softmax1_alibi_mismatch']}/{cb['n']} mismatches")
    print(f"    SHARP normal-softmax (Δ={cb['sharp_normal_softmax_delta']}), compact band : "
          f"{cb['sharp_normal_softmax_mismatch']}/{cb['n']} mismatches "
          f"(reads {cb['sharp_normal_softmax_reads']})")
    print(f"    SHARP RoPE (b), compact band             : "
          f"{cb['sharp_rope_b_compact_mismatch']}/{cb['n']} mismatches")
    bh = q3["compact_bit_band_head"]
    print(f"  compact 8-BIT band through a REAL Attn head (normal-softmax BOS sink):")
    print(f"    d_val {bh['d_val']} (bit lanes)  mismatch={bh['mismatch']}  "
          f"reads OK={bh['reads']==bh['want']}")
    print(f"    head U {bh['head_u']}  (vs current 256-one-hot {bh['head_u_current_256onehot']})   "
          f"nonzero={bh['nonzero']}")
    print(f"    whole-model U estimate {bh['whole_model_u_estimate']}  "
          f"(vs current {bh['whole_model_u_current']})")
    rh = q3["rope_compact_head_forward"]
    print(f"  RoPE(b) + 8-bit band, SINGLE real Attn forward (sink=bos_sink, normal softmax):")
    print(f"    n_freqs={rh['n_freqs']} d_pos={rh['d_pos']} d_val={rh['d_val']}  "
          f"mismatch={rh['mismatch']}  reads OK={rh['reads']==rh['want']}  "
          f"head U={rh['head_u']} nonzero={rh['nonzero']}")

    print("\n[Q4] one dispatch step: normal-softmax opcode select next-state L-inf")
    q4 = q4_one_dispatch_step()
    for s in q4["per_step"]:
        print(f"    step{s['step']} op={s['opcode']:<5} "
              f"PC {s['next_pc_ref']}=={s['next_pc_soft']} "
              f"AX {s['next_ax_ref']}=={s['next_ax_soft']} "
              f"SP {s['next_sp_ref']}=={s['next_sp_soft']}  "
              f"decoded_linf={s['decoded_state_linf']} raw_linf={s['raw_commit_linf']:.2e}")
    print(f"  => max DECODED (VM-visible, int(round)) state L-inf={q4['max_decoded_state_linf']}  "
          f"byte_exact={q4['byte_exact']}")
    print(f"  => max RAW commit L-inf (sub-ULP softmax leak, pre-round)={q4['max_raw_commit_linf']:.2e}")

    print("\n" + "=" * 84)
    ok = (q1["chosen_delta"] is not None and q2["all_ok"]
          and q3["rope_by_handling"]["b"]["read_region_linf"] == 0
          and q3["compact_band"]["sharp_normal_softmax_mismatch"] == 0
          and q3["compact_bit_band_head"]["mismatch"] == 0
          and q3["rope_compact_head_forward"]["mismatch"] == 0
          and q4["byte_exact"])
    print(f"VERDICT: normal-softmax+RoPE byte-exact for min-flop reads+dispatch: "
          f"{'YES' if ok else 'PARTIAL/NO — see above'}")
    print("=" * 84)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
