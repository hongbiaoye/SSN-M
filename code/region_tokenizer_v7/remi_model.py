#!/usr/bin/env python3
"""REMI: Regional Evidence Memory Interface.

Frozen visual path (BrainXS+Global B → Connector → LLaVA embeds)
+ trainable evidence memory read by gated cross-attn in late LLaVA layers.
"""
from __future__ import annotations

import copy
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
sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v6'))

from grouping import load_stream_partition, region_index_lists  # noqa: E402
from global_residual import GlobalTokConfig, build_v7_global_model  # noqa: E402
from residual import build_v7_model  # noqa: E402


@dataclass
class REMIConfig:
    n_voxels: int = 15724
    n_mem: int = 8
    mem_dim: int = 256
    width: int = 256          # local evidence width
    attn_dim: int = 64        # reader bottleneck
    n_local_tokens: int = 2   # tokens per region (region path)
    gate_init: float = 1e-3
    reader_layers: tuple = (23, 28)  # 0-index; ~75% / ~90% of 32
    llava_hidden: int = 4096
    variant: str = 'region'   # 'region' | 'global'


class SharedVoxelEncoder(nn.Module):
    """Shared voxel→width encoder used by both region and global paths."""

    def __init__(self, width: int):
        super().__init__()
        self.beta = nn.Linear(1, width)
        self.ln = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n]
        return self.ln(self.beta(x.float().unsqueeze(-1)))  # [B,n,W]


class RegionEvidenceEncoder(nn.Module):
    """Per-region pooled evidence tokens with shared encoder + region id."""

    def __init__(self, region_ids: np.ndarray, cfg: REMIConfig):
        super().__init__()
        self.cfg = cfg
        lists = region_index_lists(np.asarray(region_ids, dtype=np.int64))
        self.n_regions = len(lists)
        for r, ix in enumerate(lists):
            self.register_buffer(f'idx_{r}', torch.from_numpy(ix))
        self.enc = SharedVoxelEncoder(cfg.width)
        self.pool_q = nn.Parameter(torch.randn(1, cfg.n_local_tokens, cfg.width) * 0.02)
        self.pool_k = nn.Linear(cfg.width, cfg.width)
        self.pool_v = nn.Linear(cfg.width, cfg.width)
        self.region_emb = nn.Embedding(self.n_regions, cfg.width)
        self.out = nn.Sequential(nn.LayerNorm(cfg.width), nn.GELU(), nn.Linear(cfg.width, cfg.width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # → [B, R*n_local, W]
        toks = []
        for r in range(self.n_regions):
            ix = getattr(self, f'idx_{r}')
            h = self.enc(x.index_select(1, ix))  # [B,nr,W]
            q = self.pool_q.expand(x.size(0), -1, -1)
            score = torch.matmul(q, self.pool_k(h).transpose(1, 2)) / (self.cfg.width ** 0.5)
            pooled = torch.matmul(score.softmax(-1), self.pool_v(h))  # [B,T,W]
            pooled = pooled + self.region_emb.weight[r][None, None]
            toks.append(self.out(pooled))
        return torch.cat(toks, dim=1)


class GlobalEvidenceEncoder(nn.Module):
    """Whole-brain evidence tokens (no region split), param-aimed to match region path."""

    def __init__(self, cfg: REMIConfig, n_tokens: int = 18, pad_hidden: int = 0):
        super().__init__()
        self.cfg = cfg
        self.n_tokens = n_tokens  # ≈ 9 regions * 2 local tokens
        self.pad_hidden = pad_hidden
        self.enc = SharedVoxelEncoder(cfg.width)
        self.pool_q = nn.Parameter(torch.randn(1, n_tokens, cfg.width) * 0.02)
        self.pool_k = nn.Linear(cfg.width, cfg.width)
        self.pool_v = nn.Linear(cfg.width, cfg.width)
        self.tok_emb = nn.Embedding(n_tokens, cfg.width)
        self.out = nn.Sequential(nn.LayerNorm(cfg.width), nn.GELU(), nn.Linear(cfg.width, cfg.width))
        if pad_hidden > 0:
            self.capacity = nn.Sequential(
                nn.LayerNorm(cfg.width), nn.GELU(),
                nn.Linear(cfg.width, pad_hidden), nn.GELU(),
                nn.Linear(pad_hidden, cfg.width),
            )
        else:
            self.capacity = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)  # [B,V,W]
        q = self.pool_q.expand(x.size(0), -1, -1)
        score = torch.matmul(q, self.pool_k(h).transpose(1, 2)) / (self.cfg.width ** 0.5)
        pooled = torch.matmul(score.softmax(-1), self.pool_v(h))
        pooled = pooled + self.tok_emb.weight[None]
        pooled = self.out(pooled)
        if self.capacity is not None:
            pooled = pooled + self.capacity(pooled)
        return pooled


class EvidenceMemoryAggregator(nn.Module):
    """Learned queries → M ∈ R^{B×n_mem×mem_dim}."""

    def __init__(self, cfg: REMIConfig):
        super().__init__()
        self.cfg = cfg
        self.queries = nn.Parameter(torch.randn(1, cfg.n_mem, cfg.width) * 0.02)
        self.q = nn.Linear(cfg.width, cfg.width)
        self.k = nn.Linear(cfg.width, cfg.width)
        self.v = nn.Linear(cfg.width, cfg.width)
        self.proj = nn.Sequential(
            nn.LayerNorm(cfg.width), nn.GELU(),
            nn.Linear(cfg.width, cfg.mem_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(h.size(0), -1, -1)
        attn = torch.matmul(self.q(q), self.k(h).transpose(1, 2)) / (self.cfg.width ** 0.5)
        slots = torch.matmul(attn.softmax(-1), self.v(h))
        return self.proj(slots)  # [B, n_mem, mem_dim]


class GatedMemoryReader(nn.Module):
    """Low-rank gated cross-attn: h ← h + tanh(g) W_o Attn(Wq h, Wk M, Wv M)."""

    def __init__(self, cfg: REMIConfig):
        super().__init__()
        self.cfg = cfg
        d, m, a = cfg.llava_hidden, cfg.mem_dim, cfg.attn_dim
        self.Wq = nn.Linear(d, a, bias=False)
        self.Wk = nn.Linear(m, a, bias=False)
        self.Wv = nn.Linear(m, a, bias=False)
        self.Wo = nn.Linear(a, d, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(cfg.gate_init)))
        # Small Wo (not zero): gate≈0 keeps near-identity; zero Wo would block all grads.
        nn.init.normal_(self.Wo.weight, std=0.02)

    def forward(self, h: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # h: [B,T,D], memory: [B,n_mem,mem_dim]
        scale = self.cfg.attn_dim ** 0.5
        q = self.Wq(h)
        k = self.Wk(memory)
        v = self.Wv(memory)
        attn = torch.matmul(q, k.transpose(1, 2)) / scale
        out = torch.matmul(attn.softmax(-1), v)
        delta = self.Wo(out)
        return h + torch.tanh(self.gate) * delta


class EvidenceMemoryBank(nn.Module):
    """Encode fMRI → memory tokens (region or global)."""

    def __init__(self, cfg: REMIConfig, region_ids: np.ndarray | None = None):
        super().__init__()
        self.cfg = cfg
        if cfg.variant == 'region':
            if region_ids is None:
                raise ValueError('region_ids required')
            self.encoder = RegionEvidenceEncoder(region_ids, cfg)
        elif cfg.variant == 'global':
            self.encoder = GlobalEvidenceEncoder(cfg)
        else:
            raise ValueError(cfg.variant)
        self.agg = EvidenceMemoryAggregator(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.agg(self.encoder(x))


class REMIReaders(nn.Module):
    """Shared projections, independent gates — one reader per injection layer."""

    def __init__(self, cfg: REMIConfig):
        super().__init__()
        self.cfg = cfg
        # shared Wq/Wk/Wv/Wo
        d, m, a = cfg.llava_hidden, cfg.mem_dim, cfg.attn_dim
        self.Wq = nn.Linear(d, a, bias=False)
        self.Wk = nn.Linear(m, a, bias=False)
        self.Wv = nn.Linear(m, a, bias=False)
        self.Wo = nn.Linear(a, d, bias=False)
        nn.init.normal_(self.Wo.weight, std=0.02)
        self.gates = nn.ParameterDict({
            str(i): nn.Parameter(torch.tensor(float(cfg.gate_init)))
            for i in cfg.reader_layers
        })

    def apply(self, layer_idx: int, h: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # Match LLaVA activation dtype (bf16/fp16) without permanently casting params.
        dtype = h.dtype
        scale = self.cfg.attn_dim ** 0.5
        mem = memory.to(dtype=dtype)
        q = F.linear(h, self.Wq.weight.to(dtype=dtype))
        k = F.linear(mem, self.Wk.weight.to(dtype=dtype))
        v = F.linear(mem, self.Wv.weight.to(dtype=dtype))
        attn = torch.matmul(q, k.transpose(1, 2)) / scale
        delta = F.linear(torch.matmul(attn.softmax(-1), v), self.Wo.weight.to(dtype=dtype))
        g = self.gates[str(layer_idx)].to(dtype=dtype)
        return h + torch.tanh(g) * delta

    def set_gates(self, value: float):
        with torch.no_grad():
            for p in self.gates.values():
                p.fill_(value)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def build_frozen_visual_B(device):
    """Frozen Global residual B (seed3) → token slots [B,256,1024]."""
    xyz = np.load(ROOT / 'refiner_pilot/geometry_s1.npz')['xyz']
    ckpt = ROOT / 'checkpoints/train_logs/specific_sub/sub01_dim1024/clip_224/last.pth'
    blob = torch.load(ROOT / 'refiner_pilot/runs/s1_full_v7/B_seed3/best.pt', map_location='cpu', weights_only=False)
    cfg = GlobalTokConfig(**{k: blob['global_config'][k] for k in GlobalTokConfig.__dataclass_fields__})
    model, _, _ = build_v7_global_model(ckpt, device, residual_scale=float(blob.get('residual_scale', 0.1)), cfg=cfg)
    model.tokenizer.region.load_state_dict(blob['region_state_dict'])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def match_global_to_region_params(device='cpu', tol=0.05):
    """Tune GlobalEvidenceEncoder (n_tokens, pad_hidden) ≈ Region-Memory params."""
    xyz = np.load(ROOT / 'refiner_pilot/geometry_s1.npz')['xyz']
    region_ids, _ = load_stream_partition(xyz)
    cfg_r = REMIConfig(variant='region')
    bank_r = EvidenceMemoryBank(cfg_r, region_ids=region_ids)
    target = count_params(bank_r) + count_params(REMIReaders(cfg_r))
    best = {'best_n_tokens': 18, 'pad_hidden': 0, 'rel_err': 1e18, 'matched_total': None, 'target': target}
    for n in range(8, 40):
        for pad in [0, 64, 128, 192, 256, 320, 384, 448, 512]:
            cfg_g = REMIConfig(variant='global')
            bank_g = EvidenceMemoryBank(cfg_g)
            bank_g.encoder = GlobalEvidenceEncoder(cfg_g, n_tokens=n, pad_hidden=pad)
            total = count_params(bank_g) + count_params(REMIReaders(cfg_g))
            err = abs(total - target) / target
            if err < best['rel_err']:
                best.update({
                    'best_n_tokens': n, 'pad_hidden': pad,
                    'rel_err': err, 'matched_total': total,
                })
            if err <= tol:
                return best
    return best


def build_remi(variant: str, device='cuda', global_n_tokens: int | None = None, global_pad_hidden: int | None = None):
    xyz = np.load(ROOT / 'refiner_pilot/geometry_s1.npz')['xyz']
    region_ids, meta = load_stream_partition(xyz)
    cfg = REMIConfig(variant=variant)
    bank = EvidenceMemoryBank(cfg, region_ids=region_ids if variant == 'region' else None).to(device)
    match = None
    if variant == 'global':
        match = match_global_to_region_params()
        n_tok = global_n_tokens if global_n_tokens is not None else match['best_n_tokens']
        pad = global_pad_hidden if global_pad_hidden is not None else match['pad_hidden']
        bank.encoder = GlobalEvidenceEncoder(cfg, n_tokens=n_tok, pad_hidden=pad).to(device)
    readers = REMIReaders(cfg).to(device)
    info = {
        'variant': variant,
        'n_regions': meta['n_regions'],
        'region_names': meta['region_names'],
        'bank_params': count_params(bank),
        'reader_params': count_params(readers),
        'total_trainable': count_params(bank) + count_params(readers),
        'reader_layers': list(cfg.reader_layers),
        'global_n_tokens': getattr(bank.encoder, 'n_tokens', None),
        'global_pad_hidden': getattr(bank.encoder, 'pad_hidden', None),
        'param_match': match,
        'cfg': {**cfg.__dict__, 'reader_layers': list(cfg.reader_layers)},
    }
    return bank, readers, cfg, info


def build_residual_s(device='cuda'):
    """Unfreeze Global residual branch only (B init); LLaVA path trains via semantic loss."""
    model = build_frozen_visual_B(device)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.tokenizer.region.parameters():
        p.requires_grad = True
    model.train()
    info = {
        'variant': 'residual_s',
        'trainable_params': count_params(model),
        'note': 'Global residual branch from B_seed3; BrainXS/Perceiver frozen',
    }
    return model, info
