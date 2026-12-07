"""v7 Teacher-preserving Region Tokenizer.

slots = frozen(lin1+lin2)(x) + residual_scale * RegionBranch(x)

RegionBranch ends in zero-init Linear so Δ≡0 at initialization.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from ssnm_paths import ROOT  # noqa: E402

import numpy as np
import torch
from torch import nn

V6 = ROOT / 'code/region_tokenizer_v6'
sys.path.insert(0, str(V6))

from tokenizer import (  # noqa: E402
    OriginalTokenizer,
    RegionAwareTokenizer,
    RegionTokConfig,
    build_region_tokenizer,
    load_brainxs_parts,
)


class TeacherPreservingTokenizer(nn.Module):
    """Frozen teacher slots + trainable region residual."""

    def __init__(
        self,
        teacher: OriginalTokenizer,
        region: RegionAwareTokenizer,
        residual_scale: float = 0.1,
    ):
        super().__init__()
        if not 0 < residual_scale <= 1:
            raise ValueError('residual_scale must be in (0,1]')
        self.teacher = teacher
        self.region = region
        self.residual_scale = float(residual_scale)
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def teacher_slots(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.teacher(x.float())

    def region_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.region(x.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.teacher_slots(x) + self.residual_scale * self.region_delta(x)


class BrainXSTeacherResidual(nn.Module):
    """tokenize (teacher+Δ) → frozen Perceiver."""

    def __init__(self, tokenizer: TeacherPreservingTokenizer, perceiver: nn.Module):
        super().__init__()
        self.tokenizer = tokenizer
        self.perceiver = perceiver
        for p in self.perceiver.parameters():
            p.requires_grad = False
        self.perceiver.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.perceiver.eval()
        self.tokenizer.teacher.eval()
        return self

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        return self.tokenizer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.perceiver(self.tokenize(x))


def build_v7_model(brain_ckpt: str | Path, xyz: np.ndarray, device='cpu',
                   residual_scale: float = 0.1, region_variant: str = 'region'):
    """Fresh teacher+perceiver from ckpt; trainable region residual branch."""
    original, perceiver, brain = load_brainxs_parts(brain_ckpt, device)
    # Independent frozen teacher (deepcopy so nothing shares grads)
    teacher = OriginalTokenizer(
        copy.deepcopy(original.lin1), copy.deepcopy(original.lin2)
    ).to(device)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    perceiver = copy.deepcopy(perceiver).to(device)
    for p in perceiver.parameters():
        p.requires_grad = False
    perceiver.eval()

    region = build_region_tokenizer(region_variant, xyz).to(device)
    # fuse_out already zero-init in RegionAwareTokenizer
    tok = TeacherPreservingTokenizer(teacher, region, residual_scale=residual_scale)
    model = BrainXSTeacherResidual(tok, perceiver).to(device)
    return model, brain  # brain = full frozen reference for A / identity checks
