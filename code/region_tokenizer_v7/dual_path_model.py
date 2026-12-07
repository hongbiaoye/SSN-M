#!/usr/bin/env python3
"""Dual-Path Brain Decoding: Global-Memory + dynamic read gates.

Keeps frozen visual path + trained Global-Memory projections.
Replaces scalar layer gates with token-wise dynamic gates:
  r = CrossAttn(h, M)
  adj = MLP([Ph h, Pv Vbar?, Pr r])   # zero-init → adj=0 at start
  h' = h + (tanh(g_base) + adj) * r

Modes:
  - fixed: reproduce Global-Memory (no dynamic adj)
  - lang: language-state + read residual only
  - vision_lang: + compact visual summary (the dual-path claim)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v7'))

from remi_model import (  # noqa: E402
    REMIConfig, EvidenceMemoryBank, REMIReaders, GlobalEvidenceEncoder,
    count_params, build_frozen_visual_B, match_global_to_region_params,
)

GM_CKPT = ROOT / 'refiner_pilot/runs/remi/screen_global_seed0/last.pt'


@dataclass
class DualGateConfig:
    llava_hidden: int = 4096
    mem_dim: int = 256
    attn_dim: int = 64
    gate_dim: int = 192          # ~2.3M new params with vision_lang (≈ Global residual)
    reader_layers: tuple = (23, 28)
    mode: str = 'vision_lang'    # 'fixed' | 'lang' | 'vision_lang'


class DynamicReadGate(nn.Module):
    """Low-dim projections + MLP → per-token scalar adjustment (zero at init).

    vision_lang: feat = [Ph h | Pv Vbar | Pr r]
    lang:        feat = [Ph h | Pcap h | Pr r]  (Pcap param-matches Pv; no vision)
    """

    def __init__(self, cfg: DualGateConfig):
        super().__init__()
        self.cfg = cfg
        d, g = cfg.llava_hidden, cfg.gate_dim
        self.use_vision = cfg.mode == 'vision_lang'
        self.Ph = nn.Linear(d, g, bias=False)
        self.Pr = nn.Linear(d, g, bias=False)
        # Same shape whether vision or capacity-on-h — exact param match.
        self.Pmid = nn.Linear(d, g, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(3 * g, g),
            nn.GELU(),
            nn.Linear(g, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        r: torch.Tensor,
        vbar: torch.Tensor | None,
    ) -> torch.Tensor:
        """Returns adj [B,T,1] in h.dtype."""
        dtype = h.dtype
        ph = F.linear(h, self.Ph.weight.to(dtype=dtype))
        pr = F.linear(r, self.Pr.weight.to(dtype=dtype))
        if self.use_vision:
            assert vbar is not None
            mid = F.linear(vbar.to(dtype=dtype), self.Pmid.weight.to(dtype=dtype)).unsqueeze(1)
            mid = mid.expand(-1, h.size(1), -1)
        else:
            mid = F.linear(h, self.Pmid.weight.to(dtype=dtype))
        feat = torch.cat([ph, mid, pr], dim=-1)
        x = feat
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                x = F.linear(
                    x, layer.weight.to(dtype=dtype),
                    None if layer.bias is None else layer.bias.to(dtype=dtype),
                )
            else:
                x = layer(x)
        return x


class DualPathReaders(nn.Module):
    """GM cross-attn projections + base gates + optional dynamic adjustment."""

    def __init__(self, remi_cfg: REMIConfig, gate_cfg: DualGateConfig):
        super().__init__()
        self.remi_cfg = remi_cfg
        self.gate_cfg = gate_cfg
        d, m, a = remi_cfg.llava_hidden, remi_cfg.mem_dim, remi_cfg.attn_dim
        self.Wq = nn.Linear(d, a, bias=False)
        self.Wk = nn.Linear(m, a, bias=False)
        self.Wv = nn.Linear(m, a, bias=False)
        self.Wo = nn.Linear(a, d, bias=False)
        self.base_gates = nn.ParameterDict({
            str(i): nn.Parameter(torch.tensor(float(remi_cfg.gate_init)))
            for i in remi_cfg.reader_layers
        })
        self.dyn = None if gate_cfg.mode == 'fixed' else DynamicReadGate(gate_cfg)
        self.vbar: torch.Tensor | None = None  # set per forward by caller/hooks

    def load_gm_readers(self, state: dict):
        self.Wq.weight.data.copy_(state['Wq.weight'])
        self.Wk.weight.data.copy_(state['Wk.weight'])
        self.Wv.weight.data.copy_(state['Wv.weight'])
        self.Wo.weight.data.copy_(state['Wo.weight'])
        for k in self.base_gates:
            key = f'gates.{k}'
            if key in state:
                self.base_gates[k].data.copy_(state[key])

    def set_vbar(self, vbar: torch.Tensor | None):
        self.vbar = vbar

    def apply(self, layer_idx: int, h: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        dtype = h.dtype
        scale = self.remi_cfg.attn_dim ** 0.5
        mem = memory.to(dtype=dtype)
        q = F.linear(h, self.Wq.weight.to(dtype=dtype))
        k = F.linear(mem, self.Wk.weight.to(dtype=dtype))
        v = F.linear(mem, self.Wv.weight.to(dtype=dtype))
        attn = torch.matmul(q, k.transpose(1, 2)) / scale
        r = F.linear(torch.matmul(attn.softmax(-1), v), self.Wo.weight.to(dtype=dtype))
        g0 = torch.tanh(self.base_gates[str(layer_idx)].to(dtype=dtype))
        if self.dyn is None:
            return h + g0 * r
        adj = self.dyn(h, r, self.vbar)
        return h + (g0 + adj) * r

    def set_gates(self, value: float):
        """Ablate base gates to `value` (dynamic adj still applies unless dyn removed)."""
        with torch.no_grad():
            for p in self.base_gates.values():
                p.fill_(value)

    def freeze_memory_projections(self):
        for p in [self.Wq, self.Wk, self.Wv, self.Wo]:
            for q in p.parameters():
                q.requires_grad = False
        for p in self.base_gates.values():
            p.requires_grad = False

    def unfreeze_memory_projections(self):
        for p in [self.Wq, self.Wk, self.Wv, self.Wo]:
            for q in p.parameters():
                q.requires_grad = True
        # keep base gates frozen — dynamic adj is the learnable gate
        for p in self.base_gates.values():
            p.requires_grad = False


def vision_summary(image_feat: torch.Tensor) -> torch.Tensor:
    """Compact visual condition: mean of frozen LLaVA vision tokens. [T,D] or [B,T,D] → [B,D]."""
    if image_feat.ndim == 2:
        return image_feat.mean(0, keepdim=True)
    return image_feat.mean(1)


class SampleMemoryResidual(nn.Module):
    """Low-rank fMRI→memory content (~2.0M). Primary sample-specific pathway.

    SharedVoxelEncoder (rank-1 value + LayerNorm) collapses GM memories; this
    branch carries per-image evidence. Optional frozen GM mean acts as a bias.
    """

    def __init__(self, n_voxels: int = 15724, n_mem: int = 8, mem_dim: int = 256, rank: int = 128):
        super().__init__()
        self.n_mem = n_mem
        self.mem_dim = mem_dim
        self.down = nn.Linear(n_voxels, rank, bias=False)
        self.up = nn.Sequential(
            nn.GELU(),
            nn.Linear(rank, n_mem * mem_dim),
        )
        nn.init.normal_(self.down.weight, std=1.0 / (n_voxels ** 0.5))
        nn.init.normal_(self.up[-1].weight, std=0.5)
        nn.init.zeros_(self.up[-1].bias)
        # Match magnitude of trained GM slots (~O(10–100)) so readers can use content.
        self.mag = nn.Parameter(torch.tensor(80.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.down(x.float())
        raw = self.up(z).view(x.size(0), self.n_mem, self.mem_dim)
        return self.mag * F.normalize(raw, dim=-1, eps=1e-6)


class ContentMemoryBank(nn.Module):
    """Sample-specific memory (primary) + optional weak GM soft-prompt bias."""

    def __init__(self, base: EvidenceMemoryBank, residual: SampleMemoryResidual, gm_bias_scale: float = 0.05):
        super().__init__()
        self.base = base
        self.residual = residual
        self.gm_bias_scale = float(gm_bias_scale)
        for p in self.base.parameters():
            p.requires_grad = False
        self.register_buffer('gm_bias', torch.zeros(1, residual.n_mem, residual.mem_dim), persistent=True)

    @torch.no_grad()
    def set_gm_bias_from_batch(self, x: torch.Tensor):
        m0 = self.base(x)
        # unit-direction soft prompt; residual carries almost all magnitude
        self.gm_bias.copy_(F.normalize(m0.mean(0, keepdim=True), dim=-1, eps=1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        content = self.residual(x)
        bias = self.gm_bias_scale * float(self.residual.mag.detach()) * self.gm_bias
        return content + bias.to(dtype=content.dtype)


def build_dual_path(mode: str, device='cuda', gm_ckpt: Path = GM_CKPT):
    """Load Global-Memory bank+readers; wrap with dynamic gate of given mode."""
    blob = torch.load(gm_ckpt, map_location='cpu', weights_only=False)
    remi_cfg = REMIConfig(variant='global')
    info_ck = blob['cfg']
    n_tok = info_ck.get('global_n_tokens') or 8
    pad = info_ck.get('global_pad_hidden') or 0
    bank = EvidenceMemoryBank(remi_cfg, region_ids=None)
    bank.encoder = GlobalEvidenceEncoder(remi_cfg, n_tokens=n_tok, pad_hidden=pad)
    bank.load_state_dict(blob['bank'])
    bank.to(device)

    gate_cfg = DualGateConfig(mode=mode, reader_layers=tuple(remi_cfg.reader_layers))
    readers = DualPathReaders(remi_cfg, gate_cfg).to(device)
    readers.load_gm_readers(blob['readers'])

    dyn_params = count_params(readers.dyn) if readers.dyn is not None else 0
    info = {
        'mode': mode,
        'gm_step': blob.get('step'),
        'bank_params': count_params(bank),
        'reader_proj_params': sum(
            p.numel() for n, p in readers.named_parameters()
            if p.requires_grad and not n.startswith('dyn')
        ),
        'dyn_gate_params': dyn_params,
        'total_module_params': count_params(bank) + count_params(readers),
        'gate_dim': gate_cfg.gate_dim,
        'reader_layers': list(remi_cfg.reader_layers),
    }
    return bank, readers, remi_cfg, gate_cfg, info


def param_report(device='cpu'):
    rows = {}
    for mode in ['fixed', 'lang', 'vision_lang']:
        bank, readers, _, _, info = build_dual_path(mode, device=device)
        rows[mode] = {
            'dyn_gate_params': info['dyn_gate_params'],
            'total_module_params': info['total_module_params'],
        }
        del bank, readers
    # reference: Global residual ~2.3M
    rows['note'] = 'vision_lang dyn gate aimed ≈2.3M (Global residual scale); lang padded to match'
    return rows
