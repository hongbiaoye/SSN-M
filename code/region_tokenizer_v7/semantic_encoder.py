#!/usr/bin/env python3
"""Hierarchical brain semantic encoder + param-matched whole-brain control.

Local: per-stream voxel-vector MLP (no rank-1+LN)
Global: Transformer over local tokens → 16×256 semantic memory M_x
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v7'))

from grouping import load_stream_partition, region_index_lists  # noqa: E402


@dataclass
class SemEncConfig:
    n_voxels: int = 15724
    n_mem: int = 16
    mem_dim: int = 256
    local_hidden: int = 512
    n_local_tokens: int = 4          # per region
    n_transformer_layers: int = 4
    n_heads: int = 8
    ffn_mult: int = 4
    variant: str = 'hier'            # 'hier' | 'global'
    # global-matched capacity knobs
    global_hidden: int = 1024
    global_layers: int = 4


class VoxelNorm(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        std = np.clip(np.asarray(std, np.float32), 1e-6, None)
        self.register_buffer('mean', torch.from_numpy(np.asarray(mean, np.float32)))
        self.register_buffer('std', torch.from_numpy(std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std


class RegionVectorEncoder(nn.Module):
    """Encode each region's voxel vector → n_local tokens (shared MLP body, region-specific in/out)."""

    def __init__(self, region_ids: np.ndarray, cfg: SemEncConfig):
        super().__init__()
        self.cfg = cfg
        lists = region_index_lists(np.asarray(region_ids, dtype=np.int64))
        self.n_regions = len(lists)
        self.region_mlps = nn.ModuleList()
        for r, ix in enumerate(lists):
            self.register_buffer(f'idx_{r}', torch.from_numpy(ix))
            n_r = len(ix)
            # x_r → hidden → n_local * mem_dim ; zero-init last layer
            mlp = nn.Sequential(
                nn.Linear(n_r, cfg.local_hidden),
                nn.GELU(),
                nn.Linear(cfg.local_hidden, cfg.local_hidden),
                nn.GELU(),
                nn.Linear(cfg.local_hidden, cfg.n_local_tokens * cfg.mem_dim),
            )
            nn.init.xavier_uniform_(mlp[0].weight)
            nn.init.zeros_(mlp[0].bias)
            nn.init.xavier_uniform_(mlp[2].weight)
            nn.init.zeros_(mlp[2].bias)
            nn.init.normal_(mlp[4].weight, std=0.02)
            nn.init.zeros_(mlp[4].bias)
            self.region_mlps.append(mlp)
        self.region_emb = nn.Embedding(self.n_regions, cfg.mem_dim)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        toks = []
        for r in range(self.n_regions):
            ix = getattr(self, f'idx_{r}')
            xr = x_norm.index_select(1, ix)
            h = self.region_mlps[r](xr).view(x_norm.size(0), self.cfg.n_local_tokens, self.cfg.mem_dim)
            h = h + self.region_emb.weight[r][None, None]
            toks.append(h)
        return torch.cat(toks, dim=1)  # [B, R*n_local, D]


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_mult: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Linear(dim * ffn_mult, dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(self.ln1(h), self.ln1(h), self.ln1(h), need_weights=False)
        h = h + a
        h = h + self.ff(self.ln2(h))
        return h


class MemoryCompressor(nn.Module):
    """Learned queries → n_mem tokens."""

    def __init__(self, cfg: SemEncConfig):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, cfg.n_mem, cfg.mem_dim) * 0.02)
        self.attn = nn.MultiheadAttention(cfg.mem_dim, cfg.n_heads, batch_first=True)
        self.ln_q = nn.LayerNorm(cfg.mem_dim)
        self.ln_kv = nn.LayerNorm(cfg.mem_dim)
        self.out = nn.Sequential(nn.LayerNorm(cfg.mem_dim), nn.Linear(cfg.mem_dim, cfg.mem_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q = self.ln_q(self.queries.expand(h.size(0), -1, -1))
        kv = self.ln_kv(h)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return self.out(out)


class HierarchicalBrainEncoder(nn.Module):
    def __init__(self, region_ids: np.ndarray, cfg: SemEncConfig, voxel_norm: VoxelNorm):
        super().__init__()
        self.cfg = cfg
        self.norm = voxel_norm
        self.local = RegionVectorEncoder(region_ids, cfg)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.mem_dim, cfg.n_heads, cfg.ffn_mult)
            for _ in range(cfg.n_transformer_layers)
        ])
        self.compress = MemoryCompressor(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.local(self.norm(x))
        for blk in self.blocks:
            h = blk(h)
        return self.compress(h)  # [B,16,256]


class GlobalBrainEncoder(nn.Module):
    """Param-aimed whole-brain MLP + transformer (no region split)."""

    def __init__(self, cfg: SemEncConfig, voxel_norm: VoxelNorm):
        super().__init__()
        self.cfg = cfg
        self.norm = voxel_norm
        H = cfg.global_hidden
        self.stem = nn.Sequential(
            nn.Linear(cfg.n_voxels, H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, cfg.n_mem * cfg.mem_dim),
        )
        nn.init.normal_(self.stem[-1].weight, std=0.02)
        nn.init.zeros_(self.stem[-1].bias)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.mem_dim, cfg.n_heads, cfg.ffn_mult)
            for _ in range(cfg.global_layers)
        ])
        self.tok_emb = nn.Embedding(cfg.n_mem, cfg.mem_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(self.norm(x)).view(x.size(0), self.cfg.n_mem, self.cfg.mem_dim)
        h = h + self.tok_emb.weight[None]
        for blk in self.blocks:
            h = blk(h)
        return h


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def match_global_to_hier(region_ids: np.ndarray, voxel_norm: VoxelNorm, tol: float = 0.08) -> SemEncConfig:
    """Tune global_hidden so GlobalBrainEncoder ≈ HierarchicalBrainEncoder params."""
    cfg_h = SemEncConfig(variant='hier')
    hier = HierarchicalBrainEncoder(region_ids, cfg_h, voxel_norm)
    target = count_params(hier)
    best = SemEncConfig(variant='global', global_hidden=1024)
    best_err = 1e18
    for H in range(512, 4096, 64):
        for L in (3, 4, 5, 6):
            cfg = SemEncConfig(variant='global', global_hidden=H, global_layers=L)
            n = count_params(GlobalBrainEncoder(cfg, voxel_norm))
            err = abs(n - target) / target
            if err < best_err:
                best_err, best = err, cfg
            if err <= tol:
                best.param_match = {'target': target, 'matched': n, 'rel_err': err}  # type: ignore
                return best
    return best


def build_encoder(variant: str, voxel_mean, voxel_std, device='cuda'):
    xyz = np.load(ROOT / 'refiner_pilot/geometry_s1.npz')['xyz']
    region_ids, meta = load_stream_partition(xyz)
    voxel_norm = VoxelNorm(voxel_mean, voxel_std)
    if variant == 'hier':
        cfg = SemEncConfig(variant='hier')
        enc = HierarchicalBrainEncoder(region_ids, cfg, voxel_norm).to(device)
    elif variant == 'global':
        cfg = match_global_to_hier(region_ids, voxel_norm)
        enc = GlobalBrainEncoder(cfg, voxel_norm).to(device)
    else:
        raise ValueError(variant)
    info = {
        'variant': variant,
        'n_params': count_params(enc),
        'n_regions': meta['n_regions'],
        'region_names': meta['region_names'],
        'cfg': {**cfg.__dict__},
    }
    return enc, cfg, info


def token_align_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE on tokens + cosine on flattened memory."""
    mse = F.mse_loss(pred, target)
    p = F.normalize(pred.reshape(pred.size(0), -1), dim=-1)
    t = F.normalize(target.reshape(target.size(0), -1), dim=-1)
    cos = (p * t).sum(-1).mean()
    return mse + (1.0 - cos)


def contrastive_loss(pred: torch.Tensor, target: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """InfoNCE between mean-pooled memories."""
    p = F.normalize(pred.mean(1), dim=-1)
    t = F.normalize(target.mean(1), dim=-1)
    logits = (p @ t.T) / temperature
    labels = torch.arange(p.size(0), device=p.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
