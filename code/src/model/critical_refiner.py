"""Critical Spiking State Refiner.

Inserts between VINDEX Brain Encoder output Z0 [B,256,1024]
and LLaVA / Shikra connector input. Internal steps are inference
computations, not observed neural spike times.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, thresh, sur_scale):
        ctx.save_for_backward(u)
        ctx.thresh = float(thresh)
        ctx.sur_scale = float(sur_scale)
        return (u > thresh).to(dtype=u.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (u,) = ctx.saved_tensors
        x = ctx.sur_scale * (u - ctx.thresh)
        sig = torch.sigmoid(x)
        return grad_output * ctx.sur_scale * sig * (1.0 - sig), None, None


def spike(u: torch.Tensor, thresh: float, sur_scale: float = 5.0) -> torch.Tensor:
    return SpikeFn.apply(u, thresh, sur_scale)


class CriticalSpikingRefiner(nn.Module):
    """SSM evidence memory + SNN event gate + critical gain controller.

    Z' = Z0 + eta * tanh(W_o h_K)
    """

    def __init__(
        self,
        dim: int = 1024,
        steps: int = 4,
        thresh: float = 0.5,
        leak: float = 0.9,
        sur_scale: float = 5.0,
        g_stable: float = 0.85,
        g_edge: float = 1.05,
        perturb_eps: float = 1e-3,
        reset: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.steps = steps
        self.thresh = thresh
        self.leak = leak
        self.sur_scale = sur_scale
        self.g_stable = g_stable
        self.g_edge = g_edge
        self.perturb_eps = perturb_eps
        self.reset = reset

        # e_k = MLP([Z0, h_k])
        self.evidence = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        # SSM retain coeff a in (0,1)
        self.a_logit = nn.Parameter(torch.zeros(dim))
        # membrane input
        self.W_e = nn.Linear(dim, dim, bias=False)
        # state write / transition
        self.B = nn.Linear(dim, dim, bias=False)
        # critical controller: r_k from lambda + evidence consistency
        self.controller = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        self.eta = nn.Parameter(torch.tensor(0.1))
        self.h0 = nn.Parameter(torch.zeros(1, 1, dim))
        self.u0 = nn.Parameter(torch.zeros(1, 1, dim))

    def _a(self) -> torch.Tensor:
        return torch.sigmoid(self.a_logit).view(1, 1, -1)

    def _ssm_mix(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        a = self._a()
        return a * h + (1.0 - a) * e

    def _one_step_map(self, h: torch.Tensor, e: torch.Tensor, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # h_{k+1} = A(g) h + B(s ⊙ e); A(g) = g * a  (scalar/vector gain on retain)
        a = self._a()
        return (g * a) * h + self.B(s * e)

    def _lambda_growth(self, h: torch.Tensor, e: torch.Tensor, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Finite-step perturbation growth λ = log(||F(h+δ)-F(h)|| / ||δ||)."""
        with torch.no_grad():
            delta = torch.randn_like(h) * self.perturb_eps
            h_ref = self._one_step_map(h, e, s, g)
            h_pert = self._one_step_map(h + delta, e, s, g)
            num = (h_pert - h_ref).flatten(1).norm(dim=-1)
            den = delta.flatten(1).norm(dim=-1).clamp_min(1e-8)
            lam = torch.log((num + 1e-8) / (den + 1e-8))  # [B]
        return lam

    def forward(self, z0: torch.Tensor, return_aux: bool = False):
        # z0: [B, T, D]
        b, t, d = z0.shape
        assert d == self.dim
        h = self.h0.expand(b, t, -1)
        u = self.u0.expand(b, t, -1)

        spike_rates = []
        lambdas = []
        gains = []

        for _ in range(self.steps):
            e = self.evidence(torch.cat([z0, h], dim=-1))
            h_tilde = self._ssm_mix(h, e)

            u = self.leak * u + self.W_e(e)
            s = spike(u, self.thresh, self.sur_scale)
            u = u - self.reset * s

            # evidence consistency in [-1,1] -> use as controller feature
            cons = F.cosine_similarity(e.flatten(1), h_tilde.flatten(1), dim=-1)  # [B]
            # provisional g for lambda probe (use mid gain)
            g_probe = torch.ones(b, 1, 1, device=z0.device, dtype=z0.dtype) * (
                0.5 * (self.g_stable + self.g_edge)
            )
            lam = self._lambda_growth(h_tilde, e, s, g_probe)  # [B]
            ctrl_in = torch.stack([lam, cons], dim=-1)  # [B,2]
            r = torch.sigmoid(self.controller(ctrl_in)).view(b, 1, 1)
            g = self.g_stable + r * (self.g_edge - self.g_stable)

            h = self._one_step_map(h_tilde, e, s, g)

            spike_rates.append(s.detach().mean())
            lambdas.append(lam.detach().mean())
            gains.append(g.detach().mean())

        delta = torch.tanh(self.readout(h))
        z1 = z0 + self.eta * delta

        if return_aux:
            return z1, {
                'spike_rate': torch.stack(spike_rates).mean(),
                'lambda_mean': torch.stack(lambdas).mean(),
                'gain_mean': torch.stack(gains).mean(),
                'eta': self.eta.detach(),
            }
        return z1

    @torch.no_grad()
    def perturbation_growth(self, z0: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """End-to-end finite-step sensitivity on final h (diagnostic)."""
        self.eval()
        b = z0.shape[0]
        # run twice
        def final_h(z):
            h = self.h0.expand(z.shape[0], z.shape[1], -1)
            u = self.u0.expand(z.shape[0], z.shape[1], -1)
            for _ in range(self.steps):
                e = self.evidence(torch.cat([z, h], dim=-1))
                h_tilde = self._ssm_mix(h, e)
                u = self.leak * u + self.W_e(e)
                s = (u > self.thresh).to(u.dtype)
                u = u - self.reset * s
                cons = F.cosine_similarity(e.flatten(1), h_tilde.flatten(1), dim=-1)
                lam = self._lambda_growth(
                    h_tilde, e, s,
                    torch.ones(z.shape[0], 1, 1, device=z.device) * (0.5 * (self.g_stable + self.g_edge)),
                )
                r = torch.sigmoid(self.controller(torch.stack([lam, cons], dim=-1))).view(z.shape[0], 1, 1)
                g = self.g_stable + r * (self.g_edge - self.g_stable)
                h = self._one_step_map(h_tilde, e, s, g)
            return h

        noise = torch.randn_like(z0) * eps
        h0 = final_h(z0)
        h1 = final_h(z0 + noise)
        return ((h1 - h0).flatten(1).norm(dim=-1) / noise.flatten(1).norm(dim=-1).clamp_min(1e-8)).mean()


class CriticalRefinerAblation(nn.Module):
    """Ablation wrappers around the same skeleton."""

    def __init__(self, mode: str = 'full', **kwargs):
        super().__init__()
        assert mode in ('full', 'ssm_only', 'ssm_spike', 'ssm_softgate', 'no_critical')
        self.mode = mode
        self.core = CriticalSpikingRefiner(**kwargs)

    def forward(self, z0: torch.Tensor, return_aux: bool = False):
        if self.mode == 'full':
            return self.core(z0, return_aux=return_aux)

        # Re-implement controlled variants by temporarily patching behavior
        b, t, d = z0.shape
        h = self.core.h0.expand(b, t, -1)
        u = self.core.u0.expand(b, t, -1)
        spike_rates, lambdas, gains = [], [], []

        for _ in range(self.core.steps):
            e = self.core.evidence(torch.cat([z0, h], dim=-1))
            h_tilde = self.core._ssm_mix(h, e)
            u = self.core.leak * u + self.core.W_e(e)

            if self.mode in ('ssm_only',):
                s = torch.ones_like(u)
            elif self.mode == 'ssm_softgate':
                s = torch.sigmoid((u - self.core.thresh) * self.core.sur_scale)
            else:  # ssm_spike or no_critical
                s = spike(u, self.core.thresh, self.core.sur_scale)
                u = u - self.core.reset * s

            if self.mode == 'no_critical' or self.mode == 'ssm_only' or self.mode == 'ssm_spike' or self.mode == 'ssm_softgate':
                if self.mode == 'no_critical':
                    # spikes + SSM but fixed mid gain (no controller)
                    g = torch.ones(b, 1, 1, device=z0.device, dtype=z0.dtype) * (
                        0.5 * (self.core.g_stable + self.core.g_edge)
                    )
                    lam = torch.zeros(b, device=z0.device)
                else:
                    # for pure ssm / soft / spike ablations: fixed g_stable (no critical edge)
                    g = torch.ones(b, 1, 1, device=z0.device, dtype=z0.dtype) * self.core.g_stable
                    lam = torch.zeros(b, device=z0.device)
            h = self.core._one_step_map(h_tilde, e, s, g)
            spike_rates.append(s.detach().mean())
            lambdas.append(lam.detach().mean() if torch.is_tensor(lam) else torch.tensor(0.0, device=z0.device))
            gains.append(g.detach().mean())

        z1 = z0 + self.core.eta * torch.tanh(self.core.readout(h))
        if return_aux:
            return z1, {
                'spike_rate': torch.stack(spike_rates).mean(),
                'lambda_mean': torch.stack(lambdas).mean(),
                'gain_mean': torch.stack(gains).mean(),
                'eta': self.core.eta.detach(),
            }
        return z1

    def perturbation_growth(self, z0: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        # reuse full diagnostic by running forward difference on output
        self.eval()
        with torch.no_grad():
            y0, _ = self.forward(z0, return_aux=True)
            noise = torch.randn_like(z0) * eps
            y1, _ = self.forward(z0 + noise, return_aux=True)
            return ((y1 - y0).flatten(1).norm(dim=-1) / noise.flatten(1).norm(dim=-1).clamp_min(1e-8)).mean()
