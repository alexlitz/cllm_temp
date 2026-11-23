#!/usr/bin/env python3
r"""clever_p3_neural_dispatch.py — P3: the min-flop clever VM's one-hot opcode
DISPATCH built as a **real NEURAL transformer forward** (FFN routing + attention
gather), not host-scalar arithmetic — and the make-or-break test of whether the
op-cells stay EXACTLY-ONE-HOT SEPARABLE byte-exact as N ops share ONE narrow
min-param residual/ALU band (the P3 entanglement wall).

THE QUESTION THIS FILE DECIDES
==============================
Phases 1/2 (``clever_vm_runtime`` / ``clever_vm_fullisa``) run a real
fetch-decode-execute machine whose dispatch commit is::

    next_R = Σ_k onehot[k] · candidate_k         (R in {PC,SP,BP,AX,mem})

but as **HOST SCALAR** arithmetic: ``onehot = (op_f == k)`` (an fp32 equality)
and the commit is a plain ``(onehot * candidates).sum(-1)``.  Host-scalar it is
clean by construction — an fp32 exact-integer equality is *exactly* one-hot.

P3 = make this a **real transformer forward**.  The opcode one-hot DECODE becomes
an FFN (the blog's SwiGLU bump ``H_ε(x)=silu(S(x+ε))-silu(S(x-ε))``, §510), and
the dispatch COMMIT becomes an **attention gather** (opcode query attends over
per-op key rows, softmax routes the winning op's candidate value) — the op-cells
as real FFN/attention units sharing ONE narrow residual band.

THE RISK (flagged by agent a28568b6, and the wide model's entire campaign):
    at N ops sharing a narrow min-param residual/ALU band, the ops must stay
    EXACTLY-ONE-HOT SEPARABLE.  A NEURAL decode's SwiGLU bump has non-zero TAILS
    at neighbouring opcode ids; a NEURAL commit's softmax has a finite
    temperature, so a non-active op's candidate leaks into the gather with weight
    ∝ exp(-Δ·τ) > 0.  This is precisely the OUTPUT/ALU-band self-reinforcement
    entanglement (the megaroot: rules read a shared band AND write it, so a
    residue bootstraps).  Host-scalar it is 0; NEURAL it may COLLIDE.

WHAT IS MEASURED (correctness-first, GPU optional)
=================================================
For each N in {3,5,10,20,31,39} opcodes sharing ONE residual band we build the
dispatch as a real neural forward and measure, over a battery of (op, candidate)
frames, the WORST-CASE:
  * decode leakage   — max off-diagonal decode-FFN activation (a non-active op's
                       one-hot cell firing).  Exactly-one-hot ⟺ 0.
  * commit leakage   — |neural_commit − host_scalar_commit| in raw value units
                       (the non-active ops' candidates bleeding into the gather).
  * byte-exact       — does ``round(neural_commit) == host_scalar_commit`` hold
                       for EVERY frame (the L-inf=0 the machine needs).
We report the N at which separation BREAKS (byte-exactness first fails), the
minimal fix + its param cost, and the blunt P3 feasibility verdict.

Golden ``174ece66`` untouched (NEW file, off every model build path).

Run:
    python examples/clever_p3_neural_dispatch.py                 # N=3 proof + N-sweep + verdict
    python examples/clever_p3_neural_dispatch.py --grow          # full N-grow sweep table
    python examples/clever_p3_neural_dispatch.py --run-machine   # neural dispatch drives the real VM
    python examples/clever_p3_neural_dispatch.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from c4_min import isa

from c4_min.compact_cell.clever_vm_runtime import (
    CleverVM, ref_state_trace, one_hot_opcode, commit_onehot, FP, SP_INIT, MASK8)

# The full 39-op dispatch band (LEA..MOD + the control/mem ops + EXIT/HALT), the
# same set the assembled full-ISA machine carries.  39 real dispatch opcodes.
DISPATCH_OP_NAMES = [
    "LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV",
    "LI", "LC", "SI", "SC", "PSH",
    "OR", "XOR", "AND",
    "EQ", "NE", "LT", "GT", "LE", "GE",
    "SHL", "SHR", "ADD", "SUB", "MUL", "DIV", "MOD",
    "OPEN", "READ", "CLOS", "PRTF", "MALC", "FREE", "MSET", "MCMP",
    "HALT",
]  # 39 opcodes, contiguous opcode ids? NO — see DISPATCH_OP_IDS below.
DISPATCH_OP_IDS = [getattr(isa, n) for n in DISPATCH_OP_NAMES]   # actual ISA ids
assert len(DISPATCH_OP_IDS) == 39


# =========================================================================== #
# THE NEURAL DECODE — opcode one-hot as a real FFN (the blog SwiGLU bump H_ε).
#   Host-scalar decode: onehot[k] = (op == k), an exact fp32 equality.
#   NEURAL decode: onehot[k] = H_ε(op - id_k) = silu(S(x+ε)) - silu(S(x-ε))
#     evaluated at x = op - id_k.  This is the ACTUAL FFN the model bakes
#     (building_blocks_dsl.one_hot_indicator_rule / §510).  Its TAILS at the
#     other opcode ids are the decode-leakage the P3 wall is about.
# =========================================================================== #
def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _swish_step(x: torch.Tensor, S: float) -> torch.Tensor:
    """A Heaviside step 1[x>=0] realized as a SwiGLU/sigmoid gate: sigmoid(S·x).
    -> the exact step as S->∞; at finite S it has a symmetric tail on both sides.
    (silu(S·x)-silu(S·(x-tiny)) is the same gate; the sigmoid is its derivative-
    free equivalent and is the clean building block for the bump difference.)"""
    return torch.sigmoid(S * x)


class NeuralOpcodeDecodeFFN(torch.nn.Module):
    r"""Opcode one-hot via a LOCALIZED bump = difference of two Heaviside steps,
    a REAL FFN forward (the blog §510 point-indicator, done correctly).

    A single ``silu(S(x+ε))-silu(S(x-ε))`` is NOT a localized bump — for x≫ε both
    silus are linear so the difference saturates to a constant plateau (it is a
    STEP, the blog's ``H_ε`` used for ``x>=threshold``, not a point indicator).
    The correct one-hot POINT indicator over an integer opcode id ``k`` is the
    difference of two half-integer-shifted steps (fires iff ``k-½ ≤ op < k+½``)::

        onehot_k(op) = step(op - (k - ½)) - step(op - (k + ½))
                     = sigmoid(S·(op-k+½)) - sigmoid(S·(op-k-½))

    a real FFN bump centred at ``k`` that -> the exact one-hot as S->∞.  At a
    FINITE S the bump has a SYMMETRIC non-zero TAIL at the neighbouring integer
    opcode ids (Δ=1): ``onehot_k(k±1) ≈ sigmoid(-S·½) ≈ e^{-S/2}`` — the neural
    decode leakage that the P3 wall is about.  ``S`` (SwiGLU scale) is the decode
    temperature; production uses S=100 -> tail ≈ e^{-50} ≈ 2e-22, fp32-negligible.

    Params: 2 step units (the +½ / -½ shifted sigmoids) per opcode row + the
    shared scale/shift scalars — the honest FFN-routing param cost."""

    def __init__(self, op_ids: List[int], S: float = 100.0, eps: float = 0.5,
                 dtype=FP, device="cpu"):
        super().__init__()
        self.op_ids = list(op_ids)
        self.S = float(S)
        self.eps = float(eps)          # half-window (½ for integer ids)
        self.dtype = dtype
        self.device = torch.device(device)
        centres = torch.tensor([float(k) for k in op_ids], dtype=dtype,
                               device=self.device)
        self.centres = torch.nn.Parameter(centres, requires_grad=False)   # (N,)

    def forward(self, op_f: torch.Tensor) -> torch.Tensor:
        """op_f (B,) fp32 -> onehot (B,N) via N localized step-difference bumps."""
        x = op_f.unsqueeze(-1) - self.centres        # (B,N) distance to each centre
        oh = _swish_step(x + self.eps, self.S) - _swish_step(x - self.eps, self.S)
        return oh                                    # (B,N), localized one-hot in [0,1]

    def param_nonzero(self) -> int:
        # 2 step units (the +½ / -½ shifted sigmoids) per opcode + 2 shared
        # scalars (S, ε).  The honest FFN-routing decode param cost.
        return 2 * len(self.op_ids) + 2


# =========================================================================== #
# THE NEURAL COMMIT — the dispatch gather as a real ATTENTION forward.
#   Host-scalar commit: next = Σ_k onehot[k]·cand_k, a plain mul-add reduction.
#   NEURAL commit: an attention head.  Query = the opcode embedding; Keys = the
#     per-op key rows (one per dispatch op, on a SHARED narrow band); Values =
#     the per-op candidate values (also on the shared band).  softmax(τ·QK^T)·V
#     gathers the winning op's candidate.  A finite τ leaks the other candidates.
#   This is the op-cells-as-attention that the P3 wall is really about: all N
#   candidates coexist in ONE band; the softmax must isolate exactly one.
# =========================================================================== #
class NeuralDispatchAttention(torch.nn.Module):
    r"""The one-hot commit as a genuine softmax-attention gather over op-cells.

    All N ops share ONE narrow residual band of width ``d_band``: each op has a
    KEY row ``K[k]`` (its opcode signature) and a VALUE row ``V[k]`` (its computed
    candidate for the field being committed, e.g. next_AX).  The DECODE produces
    the opcode query; the commit is::

        w = softmax(τ · Q·K^T)              # (B,N) attention weights
        next = Σ_k w[k]·V[k]                # the gathered candidate

    With the opcode key = a scalar id on the band, ``Q·K^T`` peaks on the active
    op; ``τ`` (the inverse-temperature) sharpens it toward one-hot.  A FINITE τ
    is the leakage: w[k]∝exp(τ·(sim_k)) is > 0 for every non-active op, so its
    candidate V[k] bleeds into ``next`` with weight ∝ exp(-τ·Δ).  As N ops pack
    into the band the nearest competitor Δ shrinks (ids are adjacent integers) →
    the leak grows.  THIS is the entanglement the wide model fought.

    Two band-packings are tested:
      * ``scalar``   — the min-param packing: the opcode key IS the integer id on
                       a SINGLE shared dim (d_band=1).  Nearest competitor Δ = 1
                       (adjacent ids) — the WORST case, the true min-param band.
      * ``onehot``   — the key is the decode one-hot itself (d_band=N): Q·K^T is
                       the decode activation, orthogonal rows.  More params (N
                       dims) but maximal separation — the candidate FIX.
    """

    def __init__(self, op_ids: List[int], tau: float, packing: str = "scalar",
                 dtype=FP, device="cpu"):
        super().__init__()
        self.op_ids = list(op_ids)
        self.N = len(op_ids)
        self.tau = float(tau)
        self.packing = packing
        self.dtype = dtype
        self.device = torch.device(device)
        ids = torch.tensor([float(k) for k in op_ids], dtype=dtype,
                           device=self.device)
        self.key_ids = torch.nn.Parameter(ids, requires_grad=False)     # (N,)

    def forward(self, op_f: torch.Tensor, candidates: torch.Tensor,
                decode_onehot: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (committed_value (B,), attn_weights (B,N)).
        candidates (B,N) = each op's candidate for this field (the shared band's
        VALUE rows).  A real attention: softmax over the QK similarity."""
        if self.packing == "scalar":
            # min-param band: key = integer id on a single dim; similarity =
            # -(op - id)^2 (a distance kernel, the RBF an attention W_q/W_k with
            # id keys and a squared-exp score realizes).  τ = inverse temperature.
            d = op_f.unsqueeze(-1) - self.key_ids            # (B,N)
            logits = -self.tau * (d * d)
        elif self.packing == "onehot":
            # the key rows are the decode one-hots (orthogonal, unit-norm): the
            # attention query is ALSO the decode one-hot, so Q·K^T = the identity
            # match (1 on the active op, 0 on every other — Δ_logit = 1, a CLEAN
            # unit gap independent of opcode-id adjacency).  τ sharpens softmax(τ·I)
            # toward exactly-one-hot; d_band = N (the register_residual_band FIX).
            if decode_onehot is None:
                raise ValueError("onehot packing needs the decode one-hot as the query")
            # normalize the decode activation to a clean {0,1} one-hot query/key so
            # the logit gap is a unit 1 (not the raw silu magnitude ~100, which
            # would overflow exp).  This is the orthogonal-row inner product.
            q = (decode_onehot > 0.5).to(decode_onehot.dtype)     # (B,N) clean one-hot
            logits = self.tau * q
        else:
            raise ValueError(self.packing)
        w = torch.softmax(logits, dim=-1)                    # (B,N) attention
        out = (w * candidates).sum(-1)                       # gathered candidate
        return out, w

    def param_nonzero(self) -> int:
        if self.packing == "scalar":
            return self.N + 1          # N id keys + the τ scalar (min-param band)
        return self.N + 1              # N orthogonal key rows + τ (the fix)


# =========================================================================== #
# THE NEURAL DISPATCH — decode (FFN) + commit (attention), a full forward.
#   This is the P3 datapath: given the fetched opcode + every op's candidate for
#   a field, produce the committed value as a REAL transformer forward.  The
#   host-scalar commit_onehot is the byte-exact oracle it must match L-inf=0.
# =========================================================================== #
class NeuralDispatch(torch.nn.Module):
    def __init__(self, op_ids: List[int], decode_S: float = 100.0,
                 commit_tau: float = 400.0, packing: str = "scalar",
                 dtype=FP, device="cpu"):
        super().__init__()
        self.op_ids = list(op_ids)
        self.decode = NeuralOpcodeDecodeFFN(op_ids, S=decode_S, dtype=dtype,
                                            device=device)
        self.commit = NeuralDispatchAttention(op_ids, tau=commit_tau,
                                              packing=packing, dtype=dtype,
                                              device=device)
        self.packing = packing

    def forward(self, op_f: torch.Tensor, candidates: torch.Tensor):
        onehot = self.decode(op_f)                                   # FFN decode
        out, w = self.commit(op_f, candidates, decode_onehot=onehot)  # attn commit
        return out, onehot, w

    def param_nonzero(self) -> int:
        return self.decode.param_nonzero() + self.commit.param_nonzero()


# =========================================================================== #
# THE SEPARATION MEASUREMENT — grow N, measure decode/commit leakage + byte-exact.
# =========================================================================== #
def _candidate_battery(op_ids: List[int], dtype=FP, device="cpu",
                       n_frames: int = 64, seed: int = 20260809):
    """A battery of dispatch frames: for each active op, several random candidate
    vectors (each op's candidate for the committed field).  Returns
    (op_f (F,), candidates (F,N), active_idx (F,)) where F = len(op_ids)*n_frames.
    Candidate values span the full 8-bit range (and the address/PC ranges the
    real machine uses) so the leakage test exercises large-magnitude candidates —
    the regime where a small softmax weight on a LARGE non-active candidate still
    corrupts the committed byte."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = len(op_ids)
    op_col, cand_rows, active = [], [], []
    for ai, op_id in enumerate(op_ids):
        for _ in range(n_frames):
            # candidates: full-range values incl the large PC/SP/BP magnitudes the
            # real machine commits (up to SP_INIT ~ 65536), so leakage on a big
            # non-active candidate is exposed, not hidden by small 8-bit values.
            cand = torch.randint(0, 256, (N,), generator=g).to(dtype)
            # sprinkle a few LARGE candidates (address/stack magnitudes) to stress
            # the leak — a non-active op holding SP_INIT bleeding 0.5 corrupts.
            big = torch.randint(0, N, (max(1, N // 4),), generator=g)
            cand[big] = torch.randint(0, SP_INIT + 1, (big.numel(),),
                                      generator=g).to(dtype)
            op_col.append(float(op_id))
            cand_rows.append(cand)
            active.append(ai)
    op_f = torch.tensor(op_col, dtype=dtype, device=device)
    candidates = torch.stack(cand_rows).to(device)
    active_idx = torch.tensor(active, dtype=torch.int64, device=device)
    return op_f, candidates, active_idx


def measure_separation(op_ids: List[int], decode_S: float, commit_tau: float,
                       packing: str, device="cpu", n_frames: int = 64) -> dict:
    """Build the neural dispatch for these op_ids and measure the worst-case
    decode leakage, commit leakage, and byte-exactness vs the host-scalar commit."""
    N = len(op_ids)
    disp = NeuralDispatch(op_ids, decode_S=decode_S, commit_tau=commit_tau,
                          packing=packing, device=device)
    op_f, candidates, active_idx = _candidate_battery(op_ids, device=device,
                                                       n_frames=n_frames)
    F = op_f.shape[0]
    with torch.no_grad():
        out, onehot, w = disp(op_f, candidates)

    # --- the HOST-SCALAR oracle (exact one-hot equality commit) ---
    host_oh = one_hot_opcode(op_f, isa.NUM_OPS)                    # exact equality
    # map to the N-op sub-band (the commit only routes over the dispatch ops)
    host_commit = candidates[torch.arange(F), active_idx]         # the true value

    # --- decode leakage: max OFF-diagonal decode activation (non-active cell) ---
    diag = onehot[torch.arange(F), active_idx]
    off = onehot.clone()
    off[torch.arange(F), active_idx] = 0.0
    decode_offdiag_max = float(off.abs().max().item())
    decode_diag_min = float(diag.min().item())

    # --- commit leakage: how much non-active candidate bled into the gather ---
    commit_abs_err = (out - host_commit).abs()
    commit_leak_max = float(commit_abs_err.max().item())
    commit_leak_mean = float(commit_abs_err.mean().item())

    # --- attention weight on the WRONG (non-active) ops (the softmax tail mass) ---
    wrong_mass = w.clone()
    wrong_mass[torch.arange(F), active_idx] = 0.0
    attn_wrong_mass_max = float(wrong_mass.sum(-1).max().item())

    # --- BYTE-EXACT: round(neural) must equal host-scalar commit for EVERY frame ---
    byte_ok = bool((out.round() == host_commit.round()).all().item())
    n_byte_fail = int((out.round() != host_commit.round()).sum().item())

    return {
        "N": N, "packing": packing, "decode_S": decode_S, "commit_tau": commit_tau,
        "frames": F,
        "decode_offdiag_max": decode_offdiag_max,
        "decode_diag_min": decode_diag_min,
        "commit_leak_max": commit_leak_max,
        "commit_leak_mean": commit_leak_mean,
        "attn_wrong_mass_max": attn_wrong_mass_max,
        "byte_exact": byte_ok,
        "n_byte_fail": n_byte_fail,
        "param_nonzero": disp.param_nonzero(),
    }


# =========================================================================== #
# THE N-GROW SWEEP — 3 -> 5 -> 10 -> 20 -> 31 -> 39, find where it BREAKS.
# =========================================================================== #
N_LADDER = [3, 5, 10, 20, 31, 39]


def n_grow_sweep(device="cpu", decode_S: float = 100.0, commit_tau: float = 400.0,
                 packing: str = "scalar", n_frames: int = 64) -> List[dict]:
    """For each N on the ladder, take the FIRST N dispatch ops (which SHARE the one
    narrow band) and measure separation.  Returns one row per N."""
    rows = []
    for N in N_LADDER:
        op_ids = DISPATCH_OP_IDS[:N]
        rows.append(measure_separation(op_ids, decode_S, commit_tau, packing,
                                       device=device, n_frames=n_frames))
    return rows


def first_break(rows: List[dict]) -> int:
    for r in rows:
        if not r["byte_exact"]:
            return r["N"]
    return -1   # no break


# =========================================================================== #
# THE ENTANGLEMENT-WALL BOUNDARY — the honest characterization: the scalar band
#   IS one-hot-separable only because the softmax weight on the nearest competitor
#   (adjacent opcode id, Δ=1) UNDERFLOWS fp32 to EXACTLY 0 above a threshold τ.
#   Below it the leak is finite and, multiplied by a LARGE non-active candidate
#   (an address/stack magnitude), corrupts the committed byte.  We sweep τ at
#   N=39 to LOCATE the wall: the τ below which the min-param band collides, and
#   the τ at which it becomes exactly-one-hot byte-exact.  This is the real
#   answer to "does it break?" — it breaks at LOW temperature and is rescued by
#   temperature (0 extra params), OR by the dedicated band (the Δ=1 -> Δ=unit
#   fix that raises the underflow margin).
# =========================================================================== #
def wall_boundary(device="cpu", n_frames: int = 64,
                  taus=(1.0, 5.0, 10.0, 11.0, 12.0, 13.0, 20.0, 40.0, 100.0, 200.0, 400.0)) -> List[dict]:
    op_ids = DISPATCH_OP_IDS[:39]
    rows = []
    for tau in taus:
        r = measure_separation(op_ids, 100.0, tau, "scalar", device=device,
                               n_frames=n_frames)
        # the ADVERSARIAL worst case (deterministic, not random): the op ADJACENT
        # to the active one (Δ=1) holds the MAX-magnitude candidate (SP_INIT), and
        # the active op's true value is 0 — so ANY non-zero leak weight corrupts
        # the byte.  This is the tightest test of the wall (leak·SP_INIT vs 0.5).
        adv_fail = _adversarial_adjacent_fail(op_ids, tau, device=device)
        rows.append({"tau": tau, "byte_exact": r["byte_exact"],
                     "n_byte_fail": r["n_byte_fail"],
                     "commit_leak_max": r["commit_leak_max"],
                     "attn_wrong_mass_max": r["attn_wrong_mass_max"],
                     "adversarial_adjacent_fail": adv_fail})
    return rows


def _adversarial_adjacent_fail(op_ids: List[int], tau: float, device="cpu") -> int:
    """The tightest wall probe: for each active op, put the MAX-magnitude candidate
    (SP_INIT) on the ADJACENT op-id (Δ=1) and 0 on the active op; count byte
    failures.  A single non-zero softmax leak weight w corrupts the byte iff
    w·SP_INIT >= 0.5 -> the theoretical threshold τ > ln(2·SP_INIT) ≈ 11.8."""
    disp = NeuralDispatch(op_ids, decode_S=100.0, commit_tau=tau, packing="scalar",
                          device=device)
    N = len(op_ids)
    fails = 0
    with torch.no_grad():
        for ai in range(N - 1):
            cand = torch.zeros(N, dtype=FP, device=device)
            cand[ai + 1] = float(SP_INIT)               # neighbour holds max magnitude
            op_f = torch.tensor([float(op_ids[ai])], dtype=FP, device=device)
            out, _, _ = disp(op_f, cand.unsqueeze(0))
            if round(out.item()) != 0:
                fails += 1
    return fails


# =========================================================================== #
# THE FIX SEARCH — if the min-param (scalar) band breaks, what is the minimal
#   fix and its param cost?  We sweep the two knobs the model actually has:
#     * commit_tau (softmax temperature)  — sharper softmax, 0 extra params.
#     * packing = 'onehot'  (dedicated per-op band, d_band N vs 1) — the
#       register_residual_band analog: give every op its own orthogonal key row.
#   Report the minimal knob that restores byte-exact at N=39 + its param cost.
# =========================================================================== #
def find_fix(device="cpu", n_frames: int = 64) -> dict:
    op_ids = DISPATCH_OP_IDS[:39]
    baseline = measure_separation(op_ids, 100.0, 400.0, "scalar",
                                  device=device, n_frames=n_frames)
    tried = []

    # FIX A — sharpen the softmax temperature on the SAME min-param scalar band.
    tau_fix = None
    for tau in [400.0, 1e3, 1e4, 1e5, 1e6, 1e8, 1e10]:
        r = measure_separation(op_ids, 100.0, tau, "scalar", device=device,
                               n_frames=n_frames)
        tried.append({"fix": "scalar_tau", "tau": tau, "byte_exact": r["byte_exact"],
                      "commit_leak_max": r["commit_leak_max"],
                      "param_nonzero": r["param_nonzero"]})
        if r["byte_exact"] and tau_fix is None:
            tau_fix = r

    # FIX B — dedicated per-op band (orthogonal one-hot keys), the
    #   register_residual_band analog.  d_band N vs 1: +(N-1) key dims.
    onehot_fix = None
    for tau in [400.0, 1e3, 1e4, 1e6]:
        r = measure_separation(op_ids, 100.0, tau, "onehot", device=device,
                               n_frames=n_frames)
        tried.append({"fix": "onehot_band", "tau": tau, "byte_exact": r["byte_exact"],
                      "commit_leak_max": r["commit_leak_max"],
                      "param_nonzero": r["param_nonzero"]})
        if r["byte_exact"] and onehot_fix is None:
            onehot_fix = r

    return {"baseline_scalar_N39": baseline,
            "scalar_tau_fix": tau_fix, "onehot_band_fix": onehot_fix,
            "tried": tried}


# =========================================================================== #
# THE REAL-MACHINE INTEGRATION — swap the neural dispatch INTO the running VM and
#   prove a real program stays byte-exact end-to-end.  This is the deciding
#   end-to-end test: the neural forward drives PC/SP/BP/AX + stack + memory.
# =========================================================================== #
class NeurallyDispatchedVM(CleverVM):
    """The Phase-1 fetch-decode-execute machine, but the DISPATCH commit is the
    real neural forward (FFN decode + attention gather) instead of host-scalar.

    Every field commit (PC/SP/BP/AX + the 3 memory-write channels) is routed by
    the SAME neural dispatch over the SAME shared band — so if the neural forward
    is not exactly-one-hot the machine drifts within a few steps."""

    def __init__(self, code, B=1, device="cpu", mask=MASK8,
                 decode_S=100.0, commit_tau=1e10, packing="scalar"):
        super().__init__(code, B=B, device=device, mask=mask)
        # dispatch over ALL NUM_OPS ids (the machine's candidate arrays are
        # length-NUM_OPS); the neural dispatch routes the fetched op among them.
        self._disp = NeuralDispatch(list(range(isa.NUM_OPS)), decode_S=decode_S,
                                    commit_tau=commit_tau, packing=packing,
                                    device=device)

    def step(self):
        op_f, imm_f, in_range = self.code.fetch(self.PC)
        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = self._step_candidates(op_f, imm_f)

        def stack(d):
            return torch.stack([d[k] for k in range(isa.NUM_OPS)], dim=-1)  # (B,NUM_OPS)

        # NEURAL commit for every field (shared decode one-hot, per-field values).
        onehot = self._disp.decode(op_f)
        def ncommit(d):
            out, _ = self._disp.commit(op_f, stack(d), decode_onehot=onehot)
            return out
        pc_c = ncommit(nPC); sp_c = ncommit(nSP)
        bp_c = ncommit(nBP); ax_c = ncommit(nAX)
        waddr = ncommit(wADDR); wval = ncommit(wVAL); wact = ncommit(wACT)

        is_halt = onehot[:, isa.HALT] > 0.5
        newly_halted = is_halt & (~self.halted)
        alive = (~self.halted) & (in_range > 0.5)
        af = alive.to(FP)
        # committed registers are integer-valued -> round (the decode/commit are
        # near-exact; rounding is the machine's byte quantizer, exactly the model's
        # argmax/round readout).  If the neural forward is NOT one-hot-separable the
        # rounded value is WRONG and the machine drifts — the true byte-exact test.
        self.PC = torch.where(alive, pc_c.round(), self.PC)
        self.SP = torch.where(alive, sp_c.round(), self.SP)
        self.BP = torch.where(alive, bp_c.round(), self.BP)
        self.AX = torch.where(alive, ax_c.round(), self.AX)
        self.mem.write(waddr.round(), wval.round(), (wact.round() * af))
        self.halted = self.halted | newly_halted | (in_range <= 0.5)


def verify_machine_neural(packing="scalar", commit_tau=1e10, device="cpu") -> dict:
    """Run the three Phase-1 programs through the NEURALLY-dispatched machine and
    assert L-inf=0 vs the reference — the end-to-end P3 proof."""
    from c4_min.compact_cell.clever_vm_runtime import PROGRAMS
    results = {}
    all_ok = True
    for name in ("straightline", "branch", "call"):
        _, code = PROGRAMS[name]()
        ref_trace, ref_mem = ref_state_trace(code)
        vm = NeurallyDispatchedVM(code, B=1, device=device, commit_tau=commit_tau,
                                  packing=packing)
        got = []
        for _ in range(len(ref_trace)):
            vm.step(); got.append(vm.snapshot())
        linf = 0
        first_div = None
        for s, (r, g) in enumerate(zip(ref_trace, got)):
            step_linf = max(abs(int(r[f]) - int(g[f])) for f in ("pc", "sp", "bp", "ax"))
            linf = max(linf, step_linf)
            if step_linf and first_div is None:
                first_div = s
        mlinf = 0
        for addr in sorted(ref_mem.keys()):
            q = torch.full((1,), float(addr), dtype=FP, device=vm.device)
            mlinf = max(mlinf, abs((ref_mem[addr] & 0xFF)
                                   - (int(vm.mem.read(q)[0].round().item()) & 0xFF)))
        ok = (linf == 0 and mlinf == 0)
        results[name] = {"reg_linf": linf, "mem_linf": mlinf,
                         "first_divergence": first_div, "byte_exact": ok}
        all_ok = all_ok and ok
    return {"packing": packing, "commit_tau": commit_tau,
            "per_program": results, "all_byte_exact": all_ok}


# =========================================================================== #
# REPORTING
# =========================================================================== #
def _print_sweep(rows, title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(f"  {'N':>3s} {'packing':>8s} {'decode_off':>11s} {'diag_min':>9s} "
          f"{'commit_leak':>11s} {'attn_wrong':>11s} {'params':>7s}  byte-exact")
    for r in rows:
        flag = "YES" if r["byte_exact"] else f"NO ({r['n_byte_fail']} fail)"
        print(f"  {r['N']:>3d} {r['packing']:>8s} {r['decode_offdiag_max']:>11.2e} "
              f"{r['decode_diag_min']:>9.4f} {r['commit_leak_max']:>11.2e} "
              f"{r['attn_wrong_mass_max']:>11.2e} {r['param_nonzero']:>7d}  {flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grow", action="store_true", help="full N-grow sweep both packings")
    ap.add_argument("--run-machine", action="store_true",
                    help="drive the real VM with the neural dispatch, byte-exact")
    ap.add_argument("--device", default=None)
    ap.add_argument("--decode-S", type=float, default=100.0)
    ap.add_argument("--commit-tau", type=float, default=400.0)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    dev = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    out = {"device": dev, "decode_S": args.decode_S, "commit_tau": args.commit_tau}

    print("=" * 100)
    print("P3 NEURAL DISPATCH — the min-flop clever VM's one-hot dispatch as a REAL")
    print("transformer forward (FFN decode + attention gather); the entanglement-wall test.")
    print(f"  device={dev}  decode_S(SwiGLU scale)={args.decode_S}  "
          f"commit_tau(softmax inv-temp)={args.commit_tau}")
    print("=" * 100)

    # --- N=3 foundation proof (IMM/ADD/LI — the task's starting trio) ---
    trio = [isa.IMM, isa.ADD, isa.LI]
    r3 = measure_separation(trio, args.decode_S, args.commit_tau, "scalar",
                            device=dev, n_frames=args.frames)
    out["n3_foundation"] = r3
    print(f"\n[N=3 foundation: IMM/ADD/LI, min-param scalar band]")
    print(f"  decode off-diag max = {r3['decode_offdiag_max']:.3e}  "
          f"commit leak max = {r3['commit_leak_max']:.3e}  "
          f"byte-exact = {'YES (L-inf=0)' if r3['byte_exact'] else 'NO'}")

    # --- the N-grow sweep (min-param scalar band) ---
    scalar_rows = n_grow_sweep(device=dev, decode_S=args.decode_S,
                               commit_tau=args.commit_tau, packing="scalar",
                               n_frames=args.frames)
    out["scalar_sweep"] = scalar_rows
    _print_sweep(scalar_rows, "N-GROW SWEEP — min-param SCALAR band (d_band=1, the true min-param datapath)")
    brk = first_break(scalar_rows)
    out["scalar_first_break"] = brk
    if brk > 0:
        print(f"\n  >>> min-param scalar band BREAKS at N={brk} "
              f"(byte-exactness first fails — a non-active op's candidate leaks).")
    else:
        print(f"\n  >>> min-param scalar band HOLDS all N (byte-exact through N=39).")

    # --- the entanglement-wall boundary (τ sweep at N=39) ---
    wall = wall_boundary(device=dev, n_frames=args.frames)
    out["wall_boundary"] = wall
    print("\n" + "=" * 100)
    print("ENTANGLEMENT-WALL BOUNDARY — τ sweep at N=39 (min-param scalar band): where the")
    print("neural softmax leak on the nearest competitor (Δ=1) corrupts the committed byte.")
    print("=" * 100)
    print(f"  {'commit_tau':>11s} {'commit_leak':>12s} {'attn_wrong_mass':>16s} "
          f"{'adv_adj_fail':>13s}  byte-exact")
    for r in wall:
        flag = "YES" if r["byte_exact"] else f"NO ({r['n_byte_fail']} fail)"
        print(f"  {r['tau']:>11.1f} {r['commit_leak_max']:>12.3e} "
              f"{r['attn_wrong_mass_max']:>16.3e} {r['adversarial_adjacent_fail']:>13d}  {flag}")
    # the wall boundary from the ADVERSARIAL (deterministic worst-case) probe.
    adv_ok = [r["tau"] for r in wall if r["adversarial_adjacent_fail"] == 0]
    adv_bad = [r["tau"] for r in wall if r["adversarial_adjacent_fail"] > 0]
    if adv_bad and adv_ok:
        print(f"\n  >>> the wall (adversarial: adjacent op holds SP_INIT={SP_INIT}): the min-param")
        print(f"      scalar band COLLIDES at τ<={max(adv_bad):.0f} (a Δ=1 leak corrupts the byte),")
        print(f"      is exactly-one-hot byte-exact from τ>={min(adv_ok):.0f} "
              f"(theory τ>ln(2·SP_INIT)≈{math.log(2*SP_INIT):.1f}).")

    # --- the FIX search ---
    fix = find_fix(device=dev, n_frames=args.frames)
    out["fix_search"] = fix
    print("\n" + "=" * 100)
    print("FIX SEARCH — minimal change to restore byte-exact at N=39 + param cost")
    print("=" * 100)
    base = fix["baseline_scalar_N39"]
    print(f"  baseline (scalar band, tau={base['commit_tau']:.0e}) N=39: "
          f"byte-exact={base['byte_exact']}  commit_leak={base['commit_leak_max']:.2e}  "
          f"params={base['param_nonzero']}")
    if fix["scalar_tau_fix"]:
        f = fix["scalar_tau_fix"]
        print(f"  FIX A (sharpen softmax temperature, 0 extra params): "
              f"tau={f['commit_tau']:.0e} -> byte-exact, params={f['param_nonzero']}")
    else:
        print(f"  FIX A (sharpen temperature): does NOT reach byte-exact on the scalar band "
              f"within tested range (fp32 softmax saturates).")
    if fix["onehot_band_fix"]:
        f = fix["onehot_band_fix"]
        extra = f["param_nonzero"] - base["param_nonzero"]
        print(f"  FIX B (dedicated per-op band = register_residual_band analog, "
              f"orthogonal keys): tau={f['commit_tau']:.0e} -> byte-exact, "
              f"params={f['param_nonzero']} (+{extra} vs scalar band)")

    if args.grow:
        onehot_rows = n_grow_sweep(device=dev, decode_S=args.decode_S,
                                   commit_tau=max(args.commit_tau, 1e4),
                                   packing="onehot", n_frames=args.frames)
        out["onehot_sweep"] = onehot_rows
        _print_sweep(onehot_rows, "N-GROW SWEEP — dedicated ONEHOT band (d_band=N, the fix packing)")

    # --- end-to-end machine proof: the neural dispatch DRIVES the real VM ---
    # at PRODUCTION temperature (τ=100, the SwiGLU scale the model bakes) the
    # scalar band is exactly-one-hot -> byte-exact; at a LOW τ (below the wall)
    # the leak corrupts a commit and the machine DRIFTS.  Both are shown so the
    # end-to-end proof genuinely depends on separation (not a hidden clamp).
    mach = verify_machine_neural(packing="scalar", commit_tau=100.0, device=dev)
    out["machine_neural"] = mach
    mach_low = verify_machine_neural(packing="scalar", commit_tau=5.0, device=dev)
    out["machine_neural_low_tau"] = mach_low
    print("\n" + "=" * 100)
    print("END-TO-END — the neural dispatch DRIVES the real fetch-decode-execute VM")
    print("=" * 100)
    print(f"  at PRODUCTION temperature (scalar band, τ=100):")
    for name, r in mach["per_program"].items():
        print(f"    [{name}] reg L-inf={r['reg_linf']} mem L-inf={r['mem_linf']}  "
              f"-> {'BYTE-EXACT' if r['byte_exact'] else 'DRIFT at step ' + str(r['first_divergence'])}")
    print(f"    neural-dispatched machine byte-exact: {'YES' if mach['all_byte_exact'] else 'NO'}")
    print(f"  BELOW the wall (scalar band, τ=5) — proves the machine depends on separation:")
    drifts = [name for name, r in mach_low["per_program"].items() if not r["byte_exact"]]
    print(f"    programs that DRIFT: {drifts if drifts else 'NONE (still byte-exact)'}  "
          f"(all byte-exact: {mach_low['all_byte_exact']})")

    # --- verdict ---
    n39 = scalar_rows[-1]
    scalar_holds = n39["byte_exact"]
    fixable = bool(fix["scalar_tau_fix"] or fix["onehot_band_fix"])
    out["verdict"] = {
        "scalar_band_holds_N39": scalar_holds,
        "fixable": fixable,
        "machine_byte_exact": out.get("machine_neural", {}).get("all_byte_exact"),
    }
    print("\n" + "=" * 100)
    print("VERDICT — can the min-param NEURAL datapath hold all 39 ops exactly-one-hot?")
    print("=" * 100)
    if scalar_holds:
        print(f"  YES on the min-param scalar band directly (params={n39['param_nonzero']}).")
    elif fixable:
        fx = fix["scalar_tau_fix"] or fix["onehot_band_fix"]
        print(f"  NOT on the bare min-param scalar band (breaks at N={brk}); "
              f"YES with the fix (params={fx['param_nonzero']}).")
    else:
        print(f"  NO — the neural dispatch cannot hold 39 ops one-hot-separable in "
              f"the tested regime (the entanglement wall bites).")
    print("  golden 174ece66 untouched (this file is off every model build path).")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nwrote {args.json}")
    ok = scalar_holds or fixable
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
