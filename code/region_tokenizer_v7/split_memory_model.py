#!/usr/bin/env python3
"""Shared task adaptation + sample brain memory.

M(x) = M_shared + M_sample(x)

- M_shared: learnable soft-prompt slots (task adaptation)
- M_sample: whole-brain MLP on per-voxel z-scored fMRI (no rank-1+LN)
- Read: fixed scalar gates or language-state dynamic gate (no vision gate)
"""
from __future__ import annotations

import json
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

from remi_model import REMIConfig, count_params  # noqa: E402
from dual_path_model import DualGateConfig, DualPathReaders, DynamicReadGate  # noqa: E402

GM_CKPT = ROOT / 'refiner_pilot/runs/remi/screen_global_seed0/last.pt'
CACHE = ROOT / 'refiner_pilot/cache_s1_full'
QA = ROOT / 'refiner_pilot/runs/remi/qa_bank.json'
OUT = ROOT / 'refiner_pilot/runs/split_memory'


@dataclass
class SplitMemConfig:
    n_voxels: int = 15724
    n_mem: int = 8
    mem_dim: int = 256
    sample_hidden: int = 64
    reader_layers: tuple = (23, 28)
    gate_dim: int = 192
    # shared_lang | shared_sample_fixed | shared_sample_lang
    variant: str = 'shared_sample_lang'


class VoxelNorm(nn.Module):
    """Per-voxel z-score from training statistics (buffers, not learned)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        std = np.asarray(std, dtype=np.float32).reshape(-1)
        std = np.clip(std, 1e-6, None)
        self.register_buffer('mean', torch.from_numpy(mean))
        self.register_buffer('std', torch.from_numpy(std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std


class SampleBrainMLP(nn.Module):
    """x_norm → Linear(V,64) → GELU → Linear(64, 8×256). Output zero-init."""

    def __init__(self, cfg: SplitMemConfig):
        super().__init__()
        self.cfg = cfg
        self.down = nn.Linear(cfg.n_voxels, cfg.sample_hidden)
        self.up = nn.Linear(cfg.sample_hidden, cfg.n_mem * cfg.mem_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.down(x_norm))
        return self.up(h).view(x_norm.size(0), self.cfg.n_mem, self.cfg.mem_dim)


class SplitMemoryBank(nn.Module):
    """M = M_shared + M_sample(x); supports interventions on sample only."""

    def __init__(self, cfg: SplitMemConfig, voxel_norm: VoxelNorm):
        super().__init__()
        self.cfg = cfg
        self.norm = voxel_norm
        self.shared = nn.Parameter(torch.zeros(1, cfg.n_mem, cfg.mem_dim))
        self.use_sample = cfg.variant != 'shared_lang'
        self.sample = SampleBrainMLP(cfg) if self.use_sample else None

    def sample_only(self, x: torch.Tensor) -> torch.Tensor:
        if self.sample is None:
            return torch.zeros(
                x.size(0), self.cfg.n_mem, self.cfg.mem_dim,
                device=x.device, dtype=torch.float32,
            )
        return self.sample(self.norm(x))

    def forward(
        self,
        x: torch.Tensor,
        sample_override: torch.Tensor | None = None,
        zero_sample: bool = False,
    ) -> torch.Tensor:
        """Build memory. Interventions replace/zero only M_sample."""
        b = x.size(0)
        shared = self.shared.expand(b, -1, -1)
        if zero_sample or not self.use_sample:
            return shared
        if sample_override is not None:
            return shared + sample_override
        return shared + self.sample_only(x)


def compute_train_voxel_stats(train_rows: list[int], out_path: Path | None = None):
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    x = np.asarray(fmri[train_rows], dtype=np.float64)
    mean = x.mean(0)
    std = x.std(0)
    stats = {'mean': mean.astype(np.float32), 'std': std.astype(np.float32), 'n': len(train_rows)}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **stats, train_rows=np.asarray(train_rows, dtype=np.int64))
    return stats


def load_voxel_norm(stats_path: Path) -> VoxelNorm:
    z = np.load(stats_path)
    return VoxelNorm(z['mean'], z['std'])


def build_split_model(variant: str, device='cuda', gm_ckpt: Path = GM_CKPT, stats_path: Path | None = None):
    cfg = SplitMemConfig(variant=variant)
    stats_path = stats_path or (OUT / 'voxel_stats_train1000.npz')
    if not stats_path.exists():
        qa = json.loads(QA.read_text())
        compute_train_voxel_stats(qa['train_rows'], stats_path)
    voxel_norm = load_voxel_norm(stats_path)

    bank = SplitMemoryBank(cfg, voxel_norm).to(device)

    # Init M_shared from collapsed GM mean (acknowledged soft-prompt)
    blob = torch.load(gm_ckpt, map_location='cpu', weights_only=False)
    remi_cfg = REMIConfig(variant='global')
    from remi_model import EvidenceMemoryBank, GlobalEvidenceEncoder
    gm = EvidenceMemoryBank(remi_cfg, region_ids=None)
    n_tok = blob['cfg'].get('global_n_tokens') or 8
    pad = blob['cfg'].get('global_pad_hidden') or 0
    gm.encoder = GlobalEvidenceEncoder(remi_cfg, n_tokens=n_tok, pad_hidden=pad)
    gm.load_state_dict(blob['bank'])
    gm.eval()
    with torch.no_grad():
        # use a few train rows to estimate shared soft-prompt direction/scale
        qa = json.loads(QA.read_text())
        rows = qa['train_rows'][:64]
        fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
        x = torch.from_numpy(np.asarray(fmri[rows], dtype=np.float32))
        m = gm(x)
        # Keep soft-prompt direction from GM, but moderate scale so M_sample can compete.
        s = m.mean(0, keepdim=True)
        bank.shared.data.copy_(F.normalize(s.float(), dim=-1) * 20.0)
    del gm

    gate_mode = 'lang' if 'lang' in variant else 'fixed'
    gate_cfg = DualGateConfig(mode=gate_mode, reader_layers=tuple(cfg.reader_layers), gate_dim=cfg.gate_dim)
    readers = DualPathReaders(remi_cfg, gate_cfg).to(device)
    readers.load_gm_readers(blob['readers'])
    if gate_mode == 'fixed':
        readers.dyn = None
    else:
        # ensure lang-only dyn (no vision path)
        readers.dyn = DynamicReadGate(DualGateConfig(mode='lang', gate_dim=cfg.gate_dim)).to(device)

    info = {
        'variant': variant,
        'shared_params': int(bank.shared.numel()),
        'sample_params': 0 if bank.sample is None else count_params(bank.sample),
        'dyn_gate_params': 0 if readers.dyn is None else count_params(readers.dyn),
        'reader_proj_params': sum(
            p.numel() for n, p in readers.named_parameters()
            if not n.startswith('dyn') and 'base_gates' not in n
        ),
        'bank_params': count_params(bank),
        'cfg': {**cfg.__dict__, 'reader_layers': list(cfg.reader_layers)},
        'reader_layers': list(cfg.reader_layers),
    }
    info['param_note'] = (
        f"sample MLP≈{info['sample_params']}, shared={info['shared_params']}, "
        f"lang_gate≈{info['dyn_gate_params']}"
    )
    return bank, readers, remi_cfg, cfg, info


def encoder_sanity(bank: SplitMemoryBank, x: torch.Tensor) -> dict:
    """Check M_sample diversity (should NOT collapse)."""
    bank.eval()
    with torch.no_grad():
        ms = bank.sample_only(x)
        m = bank(x)
    flat = F.normalize(ms.reshape(ms.size(0), -1) + 1e-8, dim=-1)
    # if all-zero (zero-init), cos is undefined-ish — report norms
    norms = ms.reshape(ms.size(0), -1).norm(dim=-1)
    if float(norms.max()) < 1e-6:
        return {
            'sample_norm_mean': 0.0,
            'sample_offdiag_cos': None,
            'full_offdiag_cos': None,
            'note': 'sample zeros at init (expected)',
        }
    cos = flat @ flat.T
    off = cos[~torch.eye(len(cos), dtype=bool, device=cos.device)]
    flat_m = F.normalize(m.reshape(m.size(0), -1), dim=-1)
    cos_m = flat_m @ flat_m.T
    off_m = cos_m[~torch.eye(len(cos_m), dtype=bool, device=cos_m.device)]
    return {
        'sample_norm_mean': float(norms.mean()),
        'sample_offdiag_cos': float(off.mean()),
        'sample_slot_batch_std': float(ms.std(0).mean()),
        'full_offdiag_cos': float(off_m.mean()),
    }
