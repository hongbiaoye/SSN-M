#!/usr/bin/env python3
"""Sample-conditioned Connector increments on frozen Stable-C.

W_eff(x) = W_Stable-C + sum_e g_e(x) B_e A_e

- Token count/layout unchanged (256).
- New expert B matrices zero-init → exact Stable-C at start.
- Router uses only Pool(Z); no answer / candidate input.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from connector_object_transfer import LoRALinear


class ExpertLoRA(nn.Module):
    """Low-rank delta; B zero-init so delta starts at 0."""

    def __init__(self, in_f: int, out_f: int, rank: int, alpha: float):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / max(rank, 1)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return ((x32 @ self.lora_A.float().T) @ self.lora_B.float().T) * self.scaling


class SampleRouter(nn.Module):
    """g(x) = softmax(MLP(Pool(Z))); no labels / candidates."""

    def __init__(self, z_dim: int = 1024, n_experts: int = 2, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_experts),
        )
        # near-uniform start
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z [B,N,Dz] → gates [B,E]."""
        pooled = z.float().mean(dim=1)
        return F.softmax(self.net(pooled), dim=-1)


class CondLoRALinear(nn.Module):
    """Frozen Stable-C LoRALinear + optional expert deltas gated by g."""

    def __init__(self, stable: LoRALinear, n_experts: int, rank: int, alpha: float):
        super().__init__()
        self.stable = stable
        for p in self.stable.parameters():
            p.requires_grad = False
        in_f = stable.base.in_features
        out_f = stable.base.out_features
        self.experts = nn.ModuleList([
            ExpertLoRA(in_f, out_f, rank=rank, alpha=alpha) for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor, gates: torch.Tensor | None) -> torch.Tensor:
        """x [..., in]; gates [B,E] or None (skip experts)."""
        y = self.stable(x)
        if gates is None or len(self.experts) == 0:
            return y
        # broadcast gates over token dims
        # x: [B,T,in] typical
        b = gates.size(0)
        assert x.size(0) == b
        extra = y
        acc = torch.zeros_like(y)
        for e, expert in enumerate(self.experts):
            delta = expert(x).to(dtype=y.dtype)
            g = gates[:, e].view(b, *([1] * (delta.dim() - 1)))
            acc = acc + g * delta
        return y + acc


Mode = Literal['continue', 'fixed', 'conditioned']


class CondProjector(nn.Module):
    """mlp2x_gelu projector with Stable-C core + optional sample-conditioned experts."""

    def __init__(
        self,
        stable_proj: nn.Sequential,
        mode: Mode,
        n_experts: int = 2,
        expert_rank: int = 4,
        expert_alpha: float = 8.0,
        router_hidden: int = 64,
    ):
        super().__init__()
        self.mode = mode
        self.n_experts = n_experts
        assert len(list(stable_proj.children())) == 3, 'expected Linear/GELU/Linear Sequential'

        mods = list(stable_proj.children())
        assert isinstance(mods[0], LoRALinear) and isinstance(mods[2], LoRALinear)

        if mode == 'continue':
            # train original Stable-C LoRA only; no experts
            self.layer0 = mods[0]
            self.act = mods[1]
            self.layer2 = mods[2]
            for p in self.layer0.parameters():
                p.requires_grad = isinstance(p, nn.Parameter) and (
                    p is self.layer0.lora_A or p is self.layer0.lora_B
                )
            for p in self.layer2.parameters():
                p.requires_grad = p is self.layer2.lora_A or p is self.layer2.lora_B
            self.layer0.base.weight.requires_grad = False
            self.layer0.base.bias.requires_grad = False
            self.layer2.base.weight.requires_grad = False
            self.layer2.base.bias.requires_grad = False
            self.layer0.lora_A.requires_grad = True
            self.layer0.lora_B.requires_grad = True
            self.layer2.lora_A.requires_grad = True
            self.layer2.lora_B.requires_grad = True
            self.router = None
        else:
            self.layer0 = CondLoRALinear(mods[0], n_experts, expert_rank, expert_alpha)
            self.act = mods[1]
            self.layer2 = CondLoRALinear(mods[2], n_experts, expert_rank, expert_alpha)
            if mode == 'conditioned':
                self.router = SampleRouter(z_dim=1024, n_experts=n_experts, hidden=router_hidden)
            else:
                self.router = None  # fixed uniform gates

    def compute_gates(self, z: torch.Tensor, gate_override: torch.Tensor | None = None) -> torch.Tensor | None:
        if gate_override is not None:
            return gate_override
        if self.mode == 'continue':
            return None
        if self.mode == 'fixed':
            b = z.size(0)
            return z.new_full((b, self.n_experts), 1.0 / self.n_experts)
        return self.router(z)

    def forward(
        self,
        z: torch.Tensor,
        gate_override: torch.Tensor | None = None,
        return_gates: bool = False,
    ):
        gates = self.compute_gates(z, gate_override)
        if self.mode == 'continue':
            h = self.layer0(z)
            h = self.act(h)
            out = self.layer2(h)
        else:
            h = self.layer0(z, gates)
            h = self.act(h)
            out = self.layer2(h, gates)
        if return_gates:
            return out, gates
        return out

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())
