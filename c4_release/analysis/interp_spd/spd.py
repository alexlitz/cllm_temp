# spd.py — Stochastic Parameter Decomposition (Bushnaq et al. 2025; successor
# of APD, Braun et al. 2025), implemented from the paper's recipe, fp64.
#
# Per decomposed matrix W (d_out x d_in), in a (possibly) rescaled coordinate
# system   W = diag(s_out) W~ diag(1/s_in),   W~ ~= sum_c u_c v_c^T   (rank-1
# subcomponents; diagonal rescaling preserves rank-1-ness, so a decomposition
# of W~ IS a decomposition of W).
#
#   inner activation   a_c(x) = v_c . (x / s_in)
#   causal importance  g_c(x) = hardsigmoid( gamma_c(a_c(x)) ),  gamma_c a
#                      per-component scalar MLP (1 -> 16 GELU -> 1)
#   stochastic mask    m_c = g_c + (1 - g_c) r,  r ~ U(0,1) per sample/comp
#   masked layer       y = s_out * ((a * m) @ U^T)
#
#   L = b_f  L_faith  (MSE of W~ - sum_c u_c v_c^T over all params)
#     + b_r  L_stoch-recon            (all layers masked, MSE on model output)
#     + b_rl L_stoch-recon-layerwise  (one layer masked at a time)
#     + b_i  L_imp-min = sum_c |g_c^upper|^p   (batch mean)
#   lower-leaky hard sigmoid for masks, upper-leaky for the importance loss
#   (paper §2); g used for reporting = clamp(gamma, 0, 1).
#
# Normalisation (the protocol knob):
#   "std": s_in = per-input-dim RMS, s_out = per-row max of |W diag(s_in)|
#          (every nonzero row of W~ has max entry 1); recon MSE per output
#          dim normalised by its RMS^2.
#   "raw": s_in = ONE scalar per layer (median per-dim RMS; preserves the
#          relative magnitudes inside the matrix, i.e. the standard
#          magnitude-weighted SPD objective), s_out = scalar making
#          max|W~| = 1; recon MSE normalised by one scalar.
from __future__ import annotations

import math

import torch

DT = torch.float64


def hs_lower(z):   # leaky below 0
    return torch.where(z <= 0, 0.01 * z, torch.where(z >= 1, torch.ones_like(z), z))


def hs_upper(z):   # leaky above 1
    return torch.where(z <= 0, torch.zeros_like(z),
                       torch.where(z >= 1, 1 + 0.01 * (z - 1), z))


def rms(x, dim=0):
    return x.pow(2).mean(dim).sqrt()


class Decomp(torch.nn.Module):
    def __init__(self, name, W, x_in, y_out, C, norm, gen, hidden=16, init="rand"):
        """W (d_out,d_in) original weights; x_in (N,d_in) clean layer inputs;
        y_out (N,d_out) clean layer outputs (for s_out)."""
        super().__init__()
        self.name = name
        d_out, d_in = W.shape
        self.register_buffer("W", W.clone())
        if norm == "std":
            # per-input-dim RMS standardisation, then per-ROW max normalisation
            # (output-RMS normalisation is unusable here: the §574 zd triple's
            # contributions are ~1e12 each and cancel to a 0/1 output, which
            # would put 1e13 entries into W~).  Every nonzero row of W~ then
            # has max |entry| = 1.
            s_in = rms(x_in)
            s_in = torch.where(s_in > 1e-300, s_in, torch.ones_like(s_in))
            s_out = (W * s_in[None, :]).abs().max(1).values
            s_out = torch.where(s_out > 1e-300, s_out, torch.ones_like(s_out))
        elif norm == "raw":
            r = rms(x_in)
            med = r[r > 0].median() if (r > 0).any() else torch.tensor(1.0, dtype=DT)
            s_in = torch.full((d_in,), float(med), dtype=DT)
            mx = (W * s_in[None, :]).abs().max()
            s_out = torch.full((d_out,), float(mx), dtype=DT)
        else:
            raise ValueError(norm)
        self.register_buffer("s_in", s_in)
        self.register_buffer("s_out", s_out)
        Wt = W * s_in[None, :] / s_out[:, None]
        self.register_buffer("Wt", Wt)
        self.C = C
        sc = 1.0 / math.sqrt(d_in)
        V0 = torch.randn(C, d_in, generator=gen, dtype=DT) * sc
        U0 = torch.randn(d_out, C, generator=gen, dtype=DT) * (1.0 / math.sqrt(C))
        if init == "svd":
            # blind SVD init of W~ (uses only W): component i = sqrt(s_i) p_i q_i^T
            # sqrt(s_i); components beyond the rank start near zero.
            P, S, Qh = torch.linalg.svd(Wt, full_matrices=False)
            r = min(C, S.numel())
            perm = torch.randperm(C, generator=gen)[:r]      # scatter (no index prior)
            V0 = V0 * 1e-3; U0 = U0 * 1e-3
            V0[perm] = S[:r].sqrt()[:, None] * Qh[:r]
            U0[:, perm] = P[:, :r] * S[:r].sqrt()[None, :]
        self.V = torch.nn.Parameter(V0)
        self.U = torch.nn.Parameter(U0)
        # per-component scalar importance MLP: 1 -> hidden (GELU) -> 1
        self.g_w1 = torch.nn.Parameter(torch.randn(C, hidden, generator=gen, dtype=DT))
        self.g_b1 = torch.nn.Parameter(torch.zeros(C, hidden, dtype=DT))
        self.g_w2 = torch.nn.Parameter(torch.randn(C, hidden, generator=gen, dtype=DT) / math.sqrt(hidden))
        self.g_b2 = torch.nn.Parameter(torch.full((C,), 0.5, dtype=DT))

    # ---- core ----
    def inner(self, x):
        return (x / self.s_in) @ self.V.T                         # (N,C)

    def gamma(self, a):
        h = torch.nn.functional.gelu(a.unsqueeze(-1) * self.g_w1 + self.g_b1)  # (N,C,H)
        return (h * self.g_w2).sum(-1) + self.g_b2                 # (N,C)

    def apply(self, x, mask=None):
        a = self.inner(x)
        if mask is not None:
            a = a * mask
        return (a @ self.U.T) * self.s_out

    def faith(self):
        return (self.Wt - self.U @ self.V).pow(2).sum(), self.Wt.numel()

    # ---- analysis helpers (original coordinates) ----
    def comp_mats(self):
        """(C, d_out, d_in) rank-1 components in ORIGINAL coordinates."""
        u = self.U.detach() * self.s_out[:, None]                 # (d_out,C)
        v = self.V.detach() / self.s_in[None, :]                  # (C,d_in)
        return torch.einsum("oc,ci->coi", u, v)

    def W_full(self):
        return self.comp_mats().sum(0)


class SPD:
    """Generic trainer. model_fwd(xs, appliers) -> output; appliers is a dict
    name -> callable(x)->y (the masked/clean application of each matrix)."""

    def __init__(self, decomps, model_fwd, out_scale, cfg):
        self.D = decomps                     # dict name -> Decomp
        self.fwd = model_fwd
        self.out_scale = out_scale           # (d_y,) tensor
        self.cfg = cfg
        self.recon_fn = cfg.get("recon_fn")  # optional custom divergence

    def params(self):
        return [p for d in self.D.values() for p in d.parameters()]

    def clean_appliers(self):
        return {k: (lambda x, W=d.W: x @ W.T) for k, d in self.D.items()}

    def importances(self, inner_inputs):
        """inner_inputs: dict name -> clean layer input (N,d_in)."""
        out = {}
        for k, d in self.D.items():
            z = d.gamma(d.inner(inner_inputs[k]))
            out[k] = z
        return out

    def divergence(self, y, y0, batch):
        if self.recon_fn is not None:
            return self.recon_fn(y, y0, batch)
        return (((y - y0) / self.out_scale) ** 2).mean()

    def step_losses(self, batch, gen):
        cfg = self.cfg
        y0, inputs = batch["y0"], batch["inner_inputs"]
        Z = self.importances(inputs)
        masks = {}
        for k, z in Z.items():
            g = hs_lower(z)
            r = torch.rand(z.shape, generator=gen, dtype=DT)
            masks[k] = g + (1 - g) * r
        appl = {k: (lambda x, d=d, m=masks[k]: d.apply(x, m)) for k, d in self.D.items()}
        y = self.fwd(batch["x"], appl)
        L_rec = self.divergence(y, y0, batch)
        L_lw = 0.0
        if cfg["b_rl"] > 0:
            for k in self.D:
                ap = self.clean_appliers()
                ap[k] = appl[k]
                L_lw = L_lw + self.divergence(self.fwd(batch["x"], ap), y0, batch)
            L_lw = L_lw / len(self.D)
        fs, fn = 0.0, 0
        for d in self.D.values():
            s, n = d.faith(); fs = fs + s; fn += n
        L_f = fs / fn
        p = cfg["p"]
        L_imp = sum(hs_upper(z).clamp(min=0).pow(p).sum(-1).mean() for z in Z.values())
        total = cfg["b_f"] * L_f + cfg["b_r"] * L_rec + cfg["b_rl"] * L_lw + cfg["b_i"] * L_imp
        return total, dict(faith=float(L_f.detach()), recon=float(L_rec.detach()),
                           recon_lw=float(L_lw.detach() if torch.is_tensor(L_lw) else L_lw),
                           imp=float(L_imp.detach()))

    def faith_warmup(self, steps, lr, log=None):
        """Faithfulness-only pre-phase (implementation detail, reported): on
        this machine the stochastic-recon term is catastrophically large
        (~1e20-1e47) while the components are unfaithful, because off-design
        'garbage' entries that cancel in the sum are un-cancelled by random
        masks and re-ignite exactly-dead SCALE=1e6 units; without this phase
        faithfulness never converges (measured: stuck at 0.021)."""
        if steps <= 0:
            return []
        uv = [p for d in self.D.values() for p in (d.U, d.V)]
        opt = torch.optim.Adam(uv, lr=lr, eps=1e-30)   # fp64: default eps=1e-8 floors precision
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)) * 0.999 + 0.001)
        hist = []
        for s in range(steps):
            fs, fn = 0.0, 0
            for d in self.D.values():
                a, n = d.faith(); fs = fs + a; fn += n
            L = fs / fn
            opt.zero_grad(set_to_none=True); L.backward(); opt.step(); sched.step()
            if s % max(1, steps // 4) == 0 or s == steps - 1:
                hist.append(dict(step=s, faith_warmup=float(L.detach())))
                if log:
                    log(hist[-1])
        return hist

    def train(self, sampler, steps, lr, gen, log_every=0, log=None):
        opt = torch.optim.Adam(self.params(), lr=lr, eps=1e-30)
        warm = max(1, steps // 50)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) *
            (0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)) * 0.99 + 0.01))
        hist = []
        for s in range(steps):
            batch = sampler()
            loss, parts = self.step_losses(batch, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            if log_every and (s % log_every == 0 or s == steps - 1):
                parts["step"] = s; parts["loss"] = float(loss.detach())
                hist.append(parts)
                if log:
                    log(parts)
        return hist

    @torch.no_grad()
    def g_eval(self, inner_inputs):
        """reporting importances: clamp(gamma,0,1)."""
        return {k: v.clamp(0, 1) for k, v in self.importances(inner_inputs).items()}
