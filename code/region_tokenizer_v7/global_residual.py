"""Param-matched global residual branch — NO anatomical region split.

Same Teacher-preserving wrapper interface as v7 region branch:
  slots = teacher(x) + scale * GlobalBranch(x)
  GlobalBranch zero-init at output so identity at init.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from ssnm_paths import ROOT  # noqa: E402

import numpy as np
import torch
from torch import nn

V6 = ROOT / 'code/region_tokenizer_v6'
sys.path.insert(0, str(V6))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tokenizer import OriginalTokenizer, load_brainxs_parts  # noqa: E402
from residual import TeacherPreservingTokenizer, BrainXSTeacherResidual  # noqa: E402

TARGET_PARAMS = 2316800  # v7 region branch


@dataclass
class GlobalTokConfig:
    n_voxels: int = 15724
    num_latents: int = 256
    hidden_dim: int = 1024
    width: int = 256
    n_global_tokens: int = 9  # capacity match to 9 stream regions, but pooled globally
    mlp_hidden: int = 512


class GlobalResidualBranch(nn.Module):
    """All voxels share one encoder; learned queries pool globally (no Stream/ROI masks)."""

    def __init__(self, config: GlobalTokConfig | None = None):
        super().__init__()
        self.config = config or GlobalTokConfig()
        c = self.config
        self.beta = nn.Linear(1, c.width)
        self.pool_q = nn.Parameter(torch.randn(1, c.n_global_tokens, c.width) * 0.02)
        self.pool_k = nn.Linear(c.width, c.width)
        self.pool_v = nn.Linear(c.width, c.width)
        self.token_mlp = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.GELU(),
            nn.Linear(c.width, c.mlp_hidden),
            nn.GELU(),
            nn.Linear(c.mlp_hidden, c.width),
        )
        # capacity pad to approach region-branch param count
        self.capacity = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.GELU(),
            nn.Linear(c.width, c.mlp_hidden),
            nn.GELU(),
            nn.Linear(c.mlp_hidden, c.width),
        )
        self.token_emb = nn.Embedding(c.n_global_tokens, c.width)

        self.queries = nn.Parameter(torch.randn(1, c.num_latents, c.width) * 0.02)
        self.fuse_q = nn.Linear(c.width, c.width)
        self.fuse_k = nn.Linear(c.width, c.width)
        self.fuse_v = nn.Linear(c.width, c.width)
        self.fuse_out = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.GELU(),
            nn.Linear(c.width, c.hidden_dim),
        )
        nn.init.zeros_(self.fuse_out[-1].weight)
        nn.init.zeros_(self.fuse_out[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.config.n_voxels:
            raise ValueError(f'expected [B,{self.config.n_voxels}]')
        c = self.config
        h = self.beta(x.float().unsqueeze(-1))  # [B,V,W]
        q = self.pool_q.expand(x.size(0), -1, -1)
        score = torch.matmul(q, self.pool_k(h).transpose(1, 2)) / (c.width ** 0.5)
        attn = score.softmax(dim=-1)
        tokens = torch.matmul(attn, self.pool_v(h))  # [B,T,W]
        tokens = self.token_mlp(tokens) + self.token_emb.weight[None]
        tokens = tokens + self.capacity(tokens)

        fq = self.queries.expand(x.size(0), -1, -1)
        attn2 = torch.matmul(self.fuse_q(fq), self.fuse_k(tokens).transpose(1, 2)) / (c.width ** 0.5)
        attn2 = attn2.softmax(dim=-1)
        slots = torch.matmul(attn2, self.fuse_v(tokens))
        return self.fuse_out(slots)


def tune_global_config(target: int = TARGET_PARAMS, tol: float = 0.01) -> GlobalTokConfig:
    """Pick n_global_tokens + mlp_hidden so param count is within tol of target."""
    best = GlobalTokConfig()
    best_err = abs(sum(p.numel() for p in GlobalResidualBranch(best).parameters()) - target)
    for ng in range(8, 17):
        for mh in range(256, 4096, 32):
            cfg = GlobalTokConfig(n_global_tokens=ng, mlp_hidden=mh)
            n = sum(p.numel() for p in GlobalResidualBranch(cfg).parameters())
            err = abs(n - target)
            if err < best_err:
                best, best_err = cfg, err
            if err / target <= tol:
                return cfg
    return best


def build_v7_global_model(brain_ckpt, device='cpu', residual_scale: float = 0.1, cfg: GlobalTokConfig | None = None):
    original, perceiver, brain = load_brainxs_parts(brain_ckpt, device)
    teacher = OriginalTokenizer(copy.deepcopy(original.lin1), copy.deepcopy(original.lin2)).to(device)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    perceiver = copy.deepcopy(perceiver).to(device)
    for p in perceiver.parameters():
        p.requires_grad = False
    perceiver.eval()
    if cfg is None:
        cfg = tune_global_config()
    branch = GlobalResidualBranch(cfg).to(device)
    tok = TeacherPreservingTokenizer(teacher, branch, residual_scale=residual_scale)
    model = BrainXSTeacherResidual(tok, perceiver).to(device)
    return model, brain, cfg
