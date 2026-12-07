#!/usr/bin/env python3
"""Fixed image teacher targets M_I for semantic-first encoding.

Pipeline (fit on train only, then freeze forever):
  target [N,256,1024]  (CLIP patch tokens in cache)
  → spatial pool to 16 tokens (mean over contiguous blocks of 16)
  → linear/PCA 1024→256 fitted on train slots only
  → M_I [N,16,256]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ssnm_paths import ROOT  # noqa: E402
CACHE = ROOT / 'refiner_pilot/cache_s1_full'
QA = ROOT / 'refiner_pilot/runs/remi/qa_bank.json'
OUT = ROOT / 'refiner_pilot/runs/semantic_first'


def spatial_pool_256_to_16(tokens: np.ndarray) -> np.ndarray:
    """tokens: [..., 256, D] → [..., 16, D] by mean of 16 consecutive patches."""
    *lead, t, d = tokens.shape
    assert t == 256, t
    return tokens.reshape(*lead, 16, 16, d).mean(axis=-2)


def fit_teacher(train_rows: list[int], out_dir: Path = OUT):
    out_dir.mkdir(parents=True, exist_ok=True)
    target = np.load(CACHE / 'target.npy', mmap_mode='r')
    # fit on train rows (chunked)
    chunks = []
    bs = 128
    for s in range(0, len(train_rows), bs):
        rows = train_rows[s:s + bs]
        x = np.asarray(target[rows], dtype=np.float32)  # [B,256,1024]
        chunks.append(spatial_pool_256_to_16(x))  # [B,16,1024]
    pooled = np.concatenate(chunks, 0)  # [N,16,1024]
    flat = pooled.reshape(-1, pooled.shape[-1])  # [N*16,1024]

    # PCA via SVD on centered features (numpy, train only)
    mean = flat.mean(0)
    xc = flat - mean
    # economy SVD; keep 256 components
    # for speed on ~16k x 1024: use torch
    xt = torch.from_numpy(xc)
    # torch.pca_lowrank
    U, S, V = torch.pca_lowrank(xt, q=256, center=False, niter=4)
    components = V[:, :256].numpy()  # [1024,256]
    # scale so projected variance ~1 per dim (optional whitening-lite)
    # proj = (x-mean) @ components

    meta = {
        'n_train': len(train_rows),
        'pool': 'mean_blocks_of_16_over_256_raster',
        'n_mem': 16,
        'in_dim': 1024,
        'out_dim': 256,
        'note': 'Fit on REMI train1000 rows only; freeze for all later stages.',
    }
    np.savez(
        out_dir / 'teacher_proj.npz',
        mean=mean.astype(np.float32),
        components=components.astype(np.float32),
        train_rows=np.asarray(train_rows, dtype=np.int64),
    )
    (out_dir / 'teacher_meta.json').write_text(json.dumps(meta, indent=2))

    # materialize M_I for train + all cache for convenience (optional small)
    def project_rows(rows):
        outs = []
        for s in range(0, len(rows), bs):
            x = spatial_pool_256_to_16(np.asarray(target[rows[s:s + bs]], dtype=np.float32))
            y = (x - mean) @ components  # [B,16,256]
            outs.append(y.astype(np.float32))
        return np.concatenate(outs, 0)

    mi_train = project_rows(train_rows)
    np.save(out_dir / 'M_I_train1000.npy', mi_train)

    # also val300 (cache rows 8558:) for encode eval
    val_rows = list(range(8558, 8858))
    mi_val = project_rows(val_rows)
    np.save(out_dir / 'M_I_val300.npy', mi_val)
    np.save(out_dir / 'val_rows.npy', np.asarray(val_rows, dtype=np.int64))

    print(json.dumps({
        **meta,
        'M_I_train': list(mi_train.shape),
        'M_I_val': list(mi_val.shape),
        'proj_fro': float(np.linalg.norm(components)),
    }, indent=2), flush=True)
    return out_dir


class FrozenTeacher:
    def __init__(self, out_dir: Path = OUT):
        blob = np.load(out_dir / 'teacher_proj.npz')
        self.mean = torch.from_numpy(blob['mean'])
        self.components = torch.from_numpy(blob['components'])  # [1024,256]

    def to(self, device):
        self.mean = self.mean.to(device)
        self.components = self.components.to(device)
        return self

    @torch.no_grad()
    def from_clip_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B,256,1024] → M_I [B,16,256]."""
        b, t, d = tokens.shape
        assert t == 256 and d == 1024
        pooled = tokens.reshape(b, 16, 16, d).mean(dim=2)
        return (pooled - self.mean) @ self.components

    @torch.no_grad()
    def from_cache_rows(self, rows, device='cpu'):
        target = np.load(CACHE / 'target.npy', mmap_mode='r')
        x = torch.from_numpy(np.asarray(target[rows], dtype=np.float32)).to(device)
        return self.to(device).from_clip_tokens(x)


def main():
    qa = json.loads(QA.read_text())
    fit_teacher(qa['train_rows'], OUT)


if __name__ == '__main__':
    main()
