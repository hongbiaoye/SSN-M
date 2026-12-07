#!/usr/bin/env python3
"""Shared helpers for scene→image e2e (Global / Region / V0)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
GEOM = ROOT / 'refiner_pilot/geometry_s1.npz'
CKPT_BRAIN = ROOT / 'checkpoints/train_logs/specific_sub/sub01_dim1024/clip_224/last.pth'
METHOD = ROOT / 'refiner_pilot/runs/method_v1'
E2E = ROOT / 'refiner_pilot/runs/e2e_scene_image'
SCENE_BANK = METHOD / 'scene_desc_bank.json'
CACHE = ROOT / 'refiner_pilot/cache_s1_full'

PROMPT_PREFIX = 'photorealistic photo, high quality, '
PROMPT_SUFFIX = ', natural lighting'
NEG_PROMPT = 'blurry, low quality, watermark, text, logo, distorted'

SUBJECT_PROMPT = (
    'A chat between a curious user and an artificial intelligence assistant. '
    "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
    '<image>\nWhat is the main object category in this image? '
    'Reply with only the category name. ASSISTANT:'
)
LIST_PROMPT = (
    'A chat between a curious user and an artificial intelligence assistant. '
    "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
    '<image>\nList the main object categories visible in the image. '
    'Reply with a comma-separated list of category names only. ASSISTANT:'
)
CAPTION_PROMPT = (
    'A chat between a curious user and an artificial intelligence assistant. '
    "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
    '<image>\nDescribe the scene in one short sentence. ASSISTANT:'
)


def clean_text(s: str) -> str:
    s = (s or '').strip()
    s = re.sub(r'</?s>', '', s)
    s = re.sub(r'<\|.*?\|>', '', s)
    s = re.sub(r'^\s*\d+[\).:\-]\s*', '', s)
    s = re.sub(r'\s+', ' ', s).strip(' "\'')
    return s


def format_objects_scene(objects: str, scene: str) -> str:
    objs = clean_text(objects)
    scene = clean_text(scene)
    return f'Objects: {objs}\nScene: {scene}'


def gen_prompt_from_bundle(bundle: str) -> str:
    return PROMPT_PREFIX + clean_text(bundle).replace('\n', ', ') + PROMPT_SUFFIX


def select_dev80(bank: dict, seed: int = 0, n: int = 80) -> list[dict]:
    """Fixed deterministic sample from val_confirm then val_dev; no quality filtering."""
    rng = np.random.default_rng(seed)
    pool = list(bank['val_confirm']) + list(bank['val_dev'])
    # stable order by cache_row then sample without replacement
    pool = sorted(pool, key=lambda it: int(it['cache_row']))
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    idx = sorted(int(i) for i in idx)
    return [pool[i] for i in idx]


def parse_object_list(text: str) -> list[str]:
    text = clean_text(text).lower()
    parts = re.split(r'[,;/]| and ', text)
    out = []
    for p in parts:
        p = p.strip(' .')
        if p and p not in ('none', 'n/a', 'na'):
            out.append(p)
    return out


@torch.no_grad()
def generate_text(llava, tokenizer, feat, prompt: str, device, max_new: int = 32) -> str:
    from remi_llava import multimodal_prefix
    prefix = multimodal_prefix(llava, tokenizer, prompt, feat, device)
    cur = prefix
    out_ids = []
    for _ in range(max_new):
        logits = llava(inputs_embeds=cur, use_cache=False).logits[:, -1, :]
        tid = int(logits.argmax(-1).item())
        if tid == tokenizer.eos_token_id:
            break
        out_ids.append(tid)
        emb = llava.model.embed_tokens(torch.tensor([[tid]], device=device))
        cur = torch.cat([cur, emb], dim=1)
    return clean_text(tokenizer.decode(out_ids, skip_special_tokens=True))


def build_frozen_visual(kind: str, device):
    """kind: A|B|C → frozen encoder → [B,256,1024]."""
    import sys
    sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v7'))
    sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v6'))
    from residual import build_v7_model
    from global_residual import GlobalTokConfig, build_v7_global_model

    xyz = np.load(GEOM)['xyz']
    if kind == 'A':
        _, brain = build_v7_model(CKPT_BRAIN, xyz, device, residual_scale=0.1)
        brain.eval()
        for p in brain.parameters():
            p.requires_grad = False
        return brain
    if kind == 'B':
        path = ROOT / 'refiner_pilot/runs/s1_full_v7/B_seed3/best.pt'
        blob = torch.load(path, map_location='cpu', weights_only=False)
        cfg = GlobalTokConfig(**{k: blob['global_config'][k] for k in GlobalTokConfig.__dataclass_fields__})
        model, _, _ = build_v7_global_model(
            CKPT_BRAIN, device, residual_scale=float(blob.get('residual_scale', 0.1)), cfg=cfg,
        )
        model.tokenizer.region.load_state_dict(blob['region_state_dict'])
    elif kind == 'C':
        path = ROOT / 'refiner_pilot/runs/s1_full_v7/C_seed3/best.pt'
        blob = torch.load(path, map_location='cpu', weights_only=False)
        model, _ = build_v7_model(
            CKPT_BRAIN, xyz, device,
            residual_scale=float(blob.get('residual_scale', 0.1)),
            region_variant=blob.get('region_config', {}).get('variant', 'region'),
        )
        model.tokenizer.region.load_state_dict(blob['region_state_dict'])
    else:
        raise ValueError(kind)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_base_projector(device):
    from remi_llava import build_projector
    proj = build_projector(device)
    for p in proj.parameters():
        p.requires_grad = False
    return proj


def load_stable_c_projector(device):
    from remi_llava import build_projector
    from connector_object_transfer import inject_lora
    path = METHOD / 'checkpoints/stable_c_v0.pt'
    proj = build_projector(device)
    inject_lora(proj, rank=8, alpha=16.0)
    proj = proj.to(device)
    blob = torch.load(path, map_location='cpu', weights_only=False)
    proj.load_state_dict(blob['projector'], strict=True)
    for p in proj.parameters():
        p.requires_grad = False
    proj.eval()
    return proj


def load_open_fixed_connector(device, ckpt: Path | None = None, expert_rank: int = 4):
    from remi_llava import build_projector
    from connector_object_transfer import inject_lora
    from cond_lora_model import CondProjector
    sem = METHOD / 'checkpoints/stable_c_v0.pt'
    ckpt = ckpt or (METHOD / 'scene_desc_wp2' / 'last.pt')
    # prefer best scene checkpoint; fall back to open_fixed_v0
    if not ckpt.exists():
        ckpt = METHOD / 'checkpoints/open_fixed_v0.pt'
    base = build_projector(device)
    inject_lora(base, rank=8, alpha=16.0)
    base = base.to(device)
    base.load_state_dict(torch.load(sem, map_location='cpu', weights_only=False)['projector'], strict=True)
    cell = CondProjector(
        base, mode='fixed', n_experts=2, expert_rank=expert_rank,
        expert_alpha=float(expert_rank * 2),
    ).to(device)
    blob = torch.load(ckpt, map_location='cpu', weights_only=False)
    key = 'cell' if 'cell' in blob else 'projector'
    cell.load_state_dict(blob[key], strict=True)
    for p in cell.parameters():
        p.requires_grad = False
    cell.eval()
    return cell, ckpt
