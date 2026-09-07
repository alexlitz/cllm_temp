"""weights_fixtures.py -- weight fixtures that exercise BOTH regimes of the guarded
dispatcher, mirroring the REAL c4-VM emit/ALU structure vs stock Qwen.

Three builders, all producing a SwiGLU FFN block (G<-W_up silu-guard, U<-W_gate
linear, D<-W_down) the dispatcher runs:

  * ``c4_emit_block_hier``  -- the HIER-SPLIT emit (C4_HIER_BYTESPLIT ON structure):
    sparse, one-hot silu guards, and every down-row is a BOUNDED small-magnitude
    combo (peak << 2^24).  All five guards should fire.  (mirrors
    ``qwen_vanilla_vm.compile_byte_split_hier`` -- the fp32-narrow-exact emit.)

  * ``c4_emit_block_base``  -- the BASE byte-split emit: sparse + one-hot guards
    (so activation-gather + COO still fire) BUT a -256 down-scale on a large
    staircase makes a down-row partial span > 2^24 -> the NARROW-split guard FAILS
    (fp32-fragile) and the dispatcher takes the correct FULL-WIDTH reduction.
    This is the regime distinction that makes the narrow-split a WEIGHT-CHECKED
    optimization: same emitted nibbles, but only hier is narrow-exact.

  * ``normal_qwen_block``   -- stock/random dense Qwen weights: dense G/U/D, no
    dead units, no magnitude structure.  Every guard degrades -> the dense base
    forward runs (correct, L-inf=0).

All builders return (x, G, U, D) ready for ``GuardedFFNDispatcher.run``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# The silu "gadget scale": a sharp silu step so the guard is bit-exact one/zero for
# the c4-VM integer operands (mirrors GADGET_S in qwen_mlp_ops).  silu(60) ~= 60,
# silu(-60) ~= 0 EXACTLY in fp32 (silu(x)=x*sigmoid(x); sigmoid(-60) underflows to 0).
_GUARD_S = 60.0


def c4_emit_block_hier(H: int = 48, nH: int = 96, B: int = 8, seed: int = 0):
    """HIER-SPLIT emit-style block: sparse one-hot guards + BOUNDED down-rows.

    Structure (per hidden unit j):
      * silu guard fires (LIVE) only for a SPECIFIC input pattern -> most units are
        DEAD for any given x (activation sparsity).
      * the linear ``up`` carries a small register-nibble value (<=15).
      * the ``down`` writes with a SMALL scale (<=16) to a bounded output lane, so
        every down-row partial stays <= ~65536 << 2^24 (narrow-exact).
    """
    g = torch.Generator().manual_seed(seed)
    G = torch.zeros(nH, H); U = torch.zeros(nH, H); D = torch.zeros(H, nH)
    # input: register nibble lanes (0..15) + a ONE lane, like the c4-VM residual band.
    # ONE op-step drives all B lanes with the SAME operand pattern (the real VM runs
    # a single opcode per step across its batched lanes) -> the SAME hidden units are
    # dead for every row, so the activation-gather column-drop is batch-consistent.
    x = torch.zeros(B, H)
    x[:, 0] = 1.0                                   # ONE lane
    row = torch.randint(0, 16, (1, 8), generator=g).float()        # one operand pattern
    x[:, 1:9] = row.expand(B, 8)                    # broadcast to all lanes
    # guards: each unit tests one nibble-lane >= a threshold via a sharp silu step.
    for j in range(nH):
        lane = 1 + (j % 8)
        thr = float(1 + (j % 15))
        # silu(_GUARD_S*(x[lane]-thr+0.5)) -> ~0 when x[lane]<thr, ~large when >=thr
        G[j, lane] = _GUARD_S
        G[j, 0] = -_GUARD_S * (thr - 0.5)           # bias via ONE lane
        U[j, 1 + ((j + 3) % 8)] = 1.0               # linear = a nibble value (<=15)
        # down: small scale (<=16) to a bounded output lane -> partial <= 15*16=240
        D[(j % (H - 8)) + 8, j] = float(1 + (j % 16))
    return x, G, U, D


def c4_emit_block_base(H: int = 48, nH: int = 96, B: int = 8, seed: int = 0):
    """BASE byte-split emit-style block: sparse + one-hot guards (activation-gather
    and COO still fire) but a -256 down-scale on a large staircase makes a down-row
    partial exceed 2^24 -> NARROW-split guard FAILS (must use full-width).

    We plant ONE heavy output lane whose down-row sums a big RELU-staircase term
    (scale up to ~1.3e5) against a -256*value term, so the worst partial ~ 256 *
    (a ~1e5-magnitude live activation) > 2^24 -- exactly the base-emit fp32-fragile
    reduction the hier-split dissolves."""
    x, G, U, D = c4_emit_block_hier(H, nH, B, seed)
    # make a heavy lane: a few units write a LARGE (unbounded) staircase value that
    # then gets a -256 down-scale on the SAME output row -> partial > 2^24.
    heavy_out = 8
    for j in range(0, 6):
        # linear side carries a big value (a wide byte-split staircase term ~1.3e5)
        U[j, 0] = 1.3e5                             # big linear magnitude on the ONE lane
        # ensure the guard for these units is LIVE for this x (fire on ONE lane)
        G[j, :] = 0.0
        G[j, 0] = _GUARD_S                          # always live (ONE>=0.5)
        D[heavy_out, j] = -256.0                    # the -256 down-scale (base emit)
    return x, G, U, D


def normal_qwen_block(H: int = 48, nH: int = 96, B: int = 8, seed: int = 0):
    """Stock/random dense Qwen weights: dense G/U/D, no dead units, no bounded
    magnitude structure.  Every guard degrades -> dense base forward runs."""
    g = torch.Generator().manual_seed(seed + 777)
    # small dense weights so silu(gate) is nonzero for ~all units (no dead units)
    G = torch.randn(nH, H, generator=g) * 0.3
    U = torch.randn(nH, H, generator=g) * 0.3
    D = torch.randn(H, nH, generator=g) * 0.3
    x = torch.randn(B, H, generator=g)
    return x, G, U, D


def stack_c4_hier(n_layers: int = 6, H: int = 64, nH: int = 64, B: int = 4,
                  seed: int = 0):
    """A STACK of c4-VM-style layers where several are IDENTITY/passthrough for the
    current op (their guards are all dead for this x) -> per-op-depth can skip them.

    Returns (x, layers, read_band) for ``PerOpDepthRouting``.  A layer is a
    (G,U,D) tuple or None.  We make roughly half the layers dead for the chosen x
    by tuning their guard thresholds above the input nibble range.

    Band discipline (matching the real c4-VM): the guard-INPUT lanes (register
    nibbles, ONE) are READ-ONLY -- no layer's down projection writes them -- so a
    layer's liveness is a function of x alone and does NOT depend on upstream
    layers.  A DEAD layer (guard threshold above the nibble range) writes nothing
    and is byte-exactly skippable regardless of what ran before it.  Each layer
    writes to its OWN private output lane in the OUTPUT band."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, H)
    x[:, 0] = 1.0
    # guard-input nibble lanes 1..8 (0..7); NEVER written by any down projection.
    x[:, 1:9] = torch.randint(0, 8, (B, 8), generator=g).float()
    IN_LANES = list(range(1, 9))
    OUT_BASE = 16                                    # OUTPUT band starts here (disjoint)
    layers = []
    for li in range(n_layers):
        G = torch.zeros(nH, H); U = torch.zeros(nH, H); D = torch.zeros(H, nH)
        # even layers: LIVE (guard threshold within nibble range 0..7)
        # odd layers: DEAD (guard threshold at 12 -> never fires for nibbles<=7)
        thr = 3.0 if (li % 2 == 0) else 12.0
        out_lane = OUT_BASE + (li % (H - OUT_BASE))  # this layer's private output lane
        for j in range(nH):
            lane = 1 + (j % 8)
            G[j, lane] = _GUARD_S
            G[j, 0] = -_GUARD_S * (thr - 0.5)
            U[j, 1 + ((j + 2) % 8)] = 1.0
            D[out_lane, j] = float(1 + (j % 8))      # writes ONLY the private lane
        layers.append((G, U, D))
    # decode band = the OUTPUT lanes the live layers write (disjoint from IN_LANES).
    read_band = list(range(OUT_BASE, H))
    return x, layers, read_band


__all__ = [
    "c4_emit_block_hier", "c4_emit_block_base", "normal_qwen_block",
    "stack_c4_hier",
]
