#!/usr/bin/env python3
"""Encoder adaptation on frozen V1 Global-B (E / ES / ESG).

E   : rear Perceiver LoRA (+ optional residual LR updates)
ES  : E + spatial/Region input modulation (identity at init)
ESG : ES + radial/tangential residual scales (init γ=1)

Spatial path must keep grads into β even when front weights are frozen
(no blanket torch.no_grad around teacher/front).
"""
from __future__ import annotations

import copy
import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from connector_object_transfer import LoRALinear

Mode = Literal['E', 'ES', 'ESG']
REAR_START = 3


class SpatialRegionMod(nn.Module):
    """x' = x * (1 + α(xyz, region)); α zero-init → identity."""

    def __init__(self, xyz: np.ndarray, region_ids: np.ndarray, n_regions: int, hidden: int = 32):
        super().__init__()
        xyz = np.asarray(xyz, dtype=np.float32)
        # normalize coords
        mu, sig = xyz.mean(0), xyz.std(0).clip(1e-6)
        xyz_n = (xyz - mu) / sig
        self.register_buffer('xyz', torch.from_numpy(xyz_n))  # [V,3]
        self.register_buffer('region_ids', torch.from_numpy(np.asarray(region_ids, dtype=np.int64)))
        self.region_emb = nn.Embedding(n_regions, 8)
        self.mlp = nn.Sequential(
            nn.Linear(3 + 8, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, region_ids: torch.Tensor | None = None) -> torch.Tensor:
        """x [B,V] → same shape. Optional region_ids override for shuffle probe."""
        rid = self.region_ids if region_ids is None else region_ids
        re = self.region_emb(rid)  # [V,8]
        feat = torch.cat([self.xyz, re], dim=-1)
        alpha = self.mlp(feat).squeeze(-1)  # [V]
        return x.float() * (1.0 + alpha.unsqueeze(0))


class GeomResidualScale(nn.Module):
    """delta' = γ_r * radial + γ_t * tangential; γ init = 1."""

    def __init__(self):
        super().__init__()
        self.gamma_r = nn.Parameter(torch.ones(()))
        self.gamma_t = nn.Parameter(torch.ones(()))

    def forward(self, delta: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        # per-token decompose along teacher direction
        t = teacher.float()
        d = delta.float()
        t_hat = F.normalize(t, dim=-1, eps=1e-6)
        radial = (d * t_hat).sum(-1, keepdim=True) * t_hat
        tang = d - radial
        return self.gamma_r * radial + self.gamma_t * tang

    def reconstruct_check(self, delta: torch.Tensor, teacher: torch.Tensor) -> float:
        with torch.no_grad():
            # with γ=1 should reconstruct
            gr, gt = float(self.gamma_r), float(self.gamma_t)
            self.gamma_r.fill_(1.0)
            self.gamma_t.fill_(1.0)
            rec = self.forward(delta, teacher)
            err = (rec - delta.float()).abs().max().item()
            self.gamma_r.fill_(gr)
            self.gamma_t.fill_(gt)
        return err


def inject_rear_lora(perceiver: nn.Module, rank: int = 4, alpha: float = 8.0) -> list[nn.Parameter]:
    """LoRA on Perceiver layers[REAR_START:] Linear ops + llm_proj."""
    params: list[nn.Parameter] = []

    def _inject(mod: nn.Module):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, rank=rank, alpha=alpha)
                setattr(mod, name, wrapped)
                params.extend([wrapped.lora_A, wrapped.lora_B])
            else:
                _inject(child)

    core = perceiver.perceiver
    for i, layer in enumerate(core.layers):
        if i >= REAR_START:
            _inject(layer)
    _inject(core.norm)
    # llm_proj is Linear
    if isinstance(perceiver.llm_proj, nn.Linear):
        wrapped = LoRALinear(perceiver.llm_proj, rank=rank, alpha=alpha)
        perceiver.llm_proj = wrapped
        params.extend([wrapped.lora_A, wrapped.lora_B])
    else:
        _inject(perceiver.llm_proj)
    return params


class AdaptedEncoder(nn.Module):
    """V1 Global-B student with E/ES/ESG adapters."""

    def __init__(
        self,
        base: nn.Module,
        mode: Mode,
        xyz: np.ndarray,
        region_ids: np.ndarray,
        lora_rank: int = 4,
        allow_residual_update: bool = True,
    ):
        super().__init__()
        assert mode in ('E', 'ES', 'ESG')
        self.mode = mode
        self.base = base
        self.allow_residual_update = allow_residual_update

        # freeze everything first
        for p in self.base.parameters():
            p.requires_grad = False

        n_regions = int(region_ids.max()) + 1
        self.spatial = SpatialRegionMod(xyz, region_ids, n_regions) if mode in ('ES', 'ESG') else None
        self.geom = GeomResidualScale() if mode == 'ESG' else None

        # rear LoRA
        self.lora_params = inject_rear_lora(self.base.perceiver, rank=lora_rank, alpha=float(lora_rank * 2))

        if allow_residual_update:
            for p in self.base.tokenizer.region.parameters():
                p.requires_grad = True

        if self.spatial is not None:
            for p in self.spatial.parameters():
                p.requires_grad = True
        if self.geom is not None:
            for p in self.geom.parameters():
                p.requires_grad = True

        # keep teacher frozen
        for p in self.base.tokenizer.teacher.parameters():
            p.requires_grad = False
        self.base.tokenizer.teacher.eval()

    def modulate(self, x: torch.Tensor, shuffle_regions: bool = False) -> torch.Tensor:
        if self.spatial is None:
            return x.float()
        rid = None
        if shuffle_regions:
            n_r = int(self.spatial.region_ids.max().item()) + 1
            remap = torch.randperm(n_r, device=x.device)
            rid = remap[self.spatial.region_ids]
        return self.spatial(x, region_ids=rid)

    def tokenize(self, x: torch.Tensor, force_geom_one: bool = False, shuffle_regions: bool = False):
        """slots before perceiver. Supports ESG interventions."""
        x_in = self.modulate(x, shuffle_regions=shuffle_regions)
        # IMPORTANT: no torch.no_grad() — grads flow into x_in / spatial
        teacher = self.base.tokenizer.teacher(x_in)
        delta = self.base.tokenizer.region(x_in)
        if self.geom is not None:
            if force_geom_one:
                radial = self._radial(delta, teacher)
                delta = radial + (delta.float() - radial)  # γ=1
            else:
                delta = self.geom(delta, teacher)
        slots = teacher + self.base.tokenizer.residual_scale * delta
        return slots, teacher, delta

    @staticmethod
    def _radial(delta, teacher):
        t_hat = F.normalize(teacher.float(), dim=-1, eps=1e-6)
        return (delta.float() * t_hat).sum(-1, keepdim=True) * t_hat

    def forward(self, x: torch.Tensor, force_geom_one: bool = False, shuffle_regions: bool = False):
        slots, _, _ = self.tokenize(x, force_geom_one=force_geom_one, shuffle_regions=shuffle_regions)
        return self.base.perceiver(slots)

    def trainable_param_groups(self, lr_new: float = 1e-4, lr_old: float = 1e-5):
        new_params, old_params = [], []
        new_ids = set()
        if self.spatial is not None:
            for p in self.spatial.parameters():
                new_params.append(p); new_ids.add(id(p))
        if self.geom is not None:
            for p in self.geom.parameters():
                new_params.append(p); new_ids.add(id(p))
        for p in self.lora_params:
            new_params.append(p); new_ids.add(id(p))
        for p in self.parameters():
            if p.requires_grad and id(p) not in new_ids:
                old_params.append(p)
        groups = []
        if new_params:
            groups.append({'params': new_params, 'lr': lr_new})
        if old_params:
            groups.append({'params': old_params, 'lr': lr_old})
        return groups

    def count_trainable(self) -> dict:
        n_lora = sum(p.numel() for p in self.lora_params)
        n_spatial = sum(p.numel() for p in self.spatial.parameters()) if self.spatial else 0
        n_geom = sum(p.numel() for p in self.geom.parameters()) if self.geom else 0
        n_res = sum(p.numel() for p in self.base.tokenizer.region.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'lora': n_lora, 'spatial': n_spatial, 'geom': n_geom,
            'residual_branch': n_res, 'total': n_all, 'mode': self.mode,
        }
