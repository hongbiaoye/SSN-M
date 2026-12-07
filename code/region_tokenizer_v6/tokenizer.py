"""Region-aware Tokenizer v6 — replaces BrainXS lin1+lin2 only.

Variants
--------
A / original : frozen lin1+lin2 from BrainXS checkpoint
B / region   : per-stream independent encode + pool + fuse → [B,256,1024]
C / interact : B + inter-region Transformer before fuse

Output always matches the Perceiver input interface: [B, num_latents, hidden_dim].
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:
    from .grouping import load_stream_partition, region_index_lists
except ImportError:  # script / unittest path hack
    from grouping import load_stream_partition, region_index_lists


@dataclass
class RegionTokConfig:
    n_voxels: int = 15724
    num_latents: int = 256
    hidden_dim: int = 1024
    width: int = 256
    n_heads: int = 4
    interact_layers: int = 1
    variant: str = 'region'  # 'original' | 'region' | 'interact'
    dropout: float = 0.0


class OriginalTokenizer(nn.Module):
    """BrainXS lin1+lin2 — the pretrained voxel→slot mixer."""

    def __init__(self, lin1: nn.Linear, lin2: nn.Linear):
        super().__init__()
        self.lin1 = lin1
        self.lin2 = lin2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,V] → [B,256,1024]
        x = x.unsqueeze(1) if x.dim() == 2 else x
        x = x.transpose(1, 2)
        x = self.lin1(x)
        x = x.transpose(1, 2)
        return self.lin2(x)


class _RegionEncoder(nn.Module):
    """Independent encoder for one region's voxels → one region token."""

    def __init__(self, width: int):
        super().__init__()
        self.beta = nn.Linear(1, width)
        self.pool_q = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pool_k = nn.Linear(width, width)
        self.pool_v = nn.Linear(width, width)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x_region: torch.Tensor) -> torch.Tensor:
        # x_region: [B, n_r]
        h = self.beta(x_region.unsqueeze(-1))  # [B,n_r,W]
        q = self.pool_q.expand(h.size(0), -1, -1)
        score = torch.matmul(q, self.pool_k(h).transpose(1, 2)) / (h.size(-1) ** 0.5)
        attn = score.softmax(dim=-1)
        pooled = torch.matmul(attn, self.pool_v(h)).squeeze(1)  # [B,W]
        return self.out(pooled)


class RegionAwareTokenizer(nn.Module):
    """B/C: exclusive stream regions → region tokens → (optional interact) → 256×1024."""

    def __init__(self, region_ids: np.ndarray, config: RegionTokConfig | None = None):
        super().__init__()
        self.config = config or RegionTokConfig()
        c = self.config
        if c.variant not in {'region', 'interact'}:
            raise ValueError(c.variant)
        if c.width % c.n_heads != 0:
            raise ValueError('width must divide n_heads')

        region_ids = np.asarray(region_ids, dtype=np.int64)
        if region_ids.shape != (c.n_voxels,):
            raise ValueError('region_ids length must equal n_voxels')
        lists = region_index_lists(region_ids)
        if any(len(ix) == 0 for ix in lists):
            raise ValueError('empty region not allowed')
        if sum(len(ix) for ix in lists) != c.n_voxels:
            raise ValueError('incomplete partition')
        # exclusive check
        seen = np.full(c.n_voxels, -1, dtype=np.int64)
        for r, ix in enumerate(lists):
            if (seen[ix] >= 0).any():
                raise ValueError('overlapping regions')
            seen[ix] = r
        if (seen < 0).any():
            raise ValueError('unassigned voxels')

        self.n_regions = len(lists)
        for r, ix in enumerate(lists):
            self.register_buffer(f'idx_{r}', torch.from_numpy(ix))
        self.register_buffer('region_ids', torch.from_numpy(region_ids.copy()))

        self.encoders = nn.ModuleList([_RegionEncoder(c.width) for _ in range(self.n_regions)])
        self.region_emb = nn.Embedding(self.n_regions, c.width)

        if c.variant == 'interact':
            layer = nn.TransformerEncoderLayer(
                d_model=c.width, nhead=c.n_heads, dim_feedforward=c.width * 4,
                dropout=c.dropout, batch_first=True, activation='gelu', norm_first=True,
            )
            self.interact = nn.TransformerEncoder(layer, num_layers=c.interact_layers)
        else:
            self.interact = None

        # Fuse R region tokens → num_latents slots via cross-attention
        self.queries = nn.Parameter(torch.randn(1, c.num_latents, c.width) * 0.02)
        self.fuse_q = nn.Linear(c.width, c.width)
        self.fuse_k = nn.Linear(c.width, c.width)
        self.fuse_v = nn.Linear(c.width, c.width)
        self.fuse_out = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.GELU(),
            nn.Linear(c.width, c.hidden_dim),
        )
        # Near-zero residual head so early outputs are small; distillation shapes them.
        nn.init.zeros_(self.fuse_out[-1].weight)
        nn.init.zeros_(self.fuse_out[-1].bias)

    def _region_indices(self) -> list[torch.Tensor]:
        return [getattr(self, f'idx_{r}') for r in range(self.n_regions)]

    def region_tokens(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,V] → [B,R,W]
        tokens = []
        for r, ix in enumerate(self._region_indices()):
            tokens.append(self.encoders[r](x.index_select(1, ix)))
        h = torch.stack(tokens, dim=1) + self.region_emb.weight[None]
        if self.interact is not None:
            h = self.interact(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.config.n_voxels:
            raise ValueError(f'expected [B,{self.config.n_voxels}], got {tuple(x.shape)}')
        c = self.config
        h = self.region_tokens(x.float())  # [B,R,W]
        q = self.queries.expand(x.size(0), -1, -1)
        attn = torch.matmul(self.fuse_q(q), self.fuse_k(h).transpose(1, 2)) / (c.width ** 0.5)
        attn = attn.softmax(dim=-1)
        slots = torch.matmul(attn, self.fuse_v(h))  # [B,256,W]
        return self.fuse_out(slots)  # [B,256,1024]


class BrainXSWithTokenizer(nn.Module):
    """BrainXS whose lin1+lin2 are replaced by a pluggable tokenizer; Perceiver frozen."""

    def __init__(self, tokenizer: nn.Module, perceiver: nn.Module, freeze_perceiver: bool = True):
        super().__init__()
        self.tokenizer = tokenizer
        self.perceiver = perceiver
        if freeze_perceiver:
            for p in self.perceiver.parameters():
                p.requires_grad = False
            self.perceiver.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.perceiver.eval()
        return self

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        return self.tokenizer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.perceiver(self.tokenize(x))


def load_brainxs_parts(ckpt_path: str | Path, device='cpu'):
    """Load pretrained BrainXS; return (original_tokenizer, perceiver, full_module)."""
    import sys
    root = Path('/data/USER/YHB2026/NSD_VINDEX/code/src')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from model.model import BrainXS  # noqa: WPS433

    brain = BrainXS(in_dim=15724, hidden_dim=1024, out_dim=1024, num_latents=256)
    blob = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = blob['model_state_dict'] if isinstance(blob, dict) and 'model_state_dict' in blob else blob
    brain.load_state_dict(sd, strict=False)
    brain = brain.to(device)
    original = OriginalTokenizer(brain.lin1, brain.lin2)
    return original, brain.perceiver, brain


def build_region_tokenizer(variant: str, xyz: np.ndarray | None = None, **cfg_kw) -> RegionAwareTokenizer:
    region_ids, meta = load_stream_partition(xyz)
    cfg = RegionTokConfig(n_voxels=len(region_ids), variant=variant, **cfg_kw)
    tok = RegionAwareTokenizer(region_ids, cfg)
    tok.partition_meta = meta  # type: ignore[attr-defined]
    return tok


def distillation_loss(student_slots: torch.Tensor, teacher_slots: torch.Tensor) -> torch.Tensor:
    """MSE on pre-Perceiver slots to keep frozen Perceiver in-distribution."""
    return F.mse_loss(student_slots, teacher_slots.detach())
