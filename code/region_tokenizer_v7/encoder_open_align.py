#!/usr/bin/env python3
"""Target-aligned encoder retake: open-gen CE through frozen LLaVA.

V1 baseline | E (rear LoRA only) | ES (E + β-conditioned spatial/Region mod)
Global residual FROZEN. No ESG. 200 steps; ckpt @ 50/100/200.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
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
sys.path.insert(0, str(ROOT / 'code' / 'src'))

from remi_model import build_frozen_visual_B  # noqa: E402
from remi_llava import load_llava, multimodal_prefix  # noqa: E402
from grouping import load_stream_partition  # noqa: E402
from connector_object_transfer import LoRALinear, answer_loss_and_stats  # noqa: E402
from mainpath_semantic_stage1 import (  # noqa: E402
    ObjectHead, load_clip_text_table, batch_cand_embs, ans_idx,
)
from encoder_adapt_model import inject_rear_lora  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    load_open_fixed_connector, SUBJECT_PROMPT, LIST_PROMPT,
    generate_text, parse_object_list, clean_text,
)
from encoder_adapt_screen import load_protocol, load_frozen_head, load_v1_encoder  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
GEOM = ROOT / 'refiner_pilot/geometry_s1.npz'
METHOD = ROOT / 'refiner_pilot/runs/method_v1'
OUT = ROOT / 'refiner_pilot/runs/encoder_open_align'
V1_OPEN_BASE = 52  # 52/80 from prior (0.65)


class DynamicSpatialMod(nn.Module):
    """x̃_i = x_i * (1 + ε tanh f(x_i, PE(c_i), E(r_i))); last layer zero → identity."""

    def __init__(self, xyz: np.ndarray, region_ids: np.ndarray, n_regions: int,
                 hidden: int = 32, eps: float = 0.1, pe_deg: int = 4):
        super().__init__()
        xyz = np.asarray(xyz, dtype=np.float32)
        mu, sig = xyz.mean(0), xyz.std(0).clip(1e-6)
        xyz_n = (xyz - mu) / sig
        self.register_buffer('xyz', torch.from_numpy(xyz_n))
        self.register_buffer('region_ids', torch.from_numpy(np.asarray(region_ids, dtype=np.int64)))
        self.eps = float(eps)
        self.pe_deg = pe_deg
        self.region_emb = nn.Embedding(n_regions, 8)
        # PE(c): sin/cos of xyz → 3 * 2 * pe_deg
        pe_dim = 3 * 2 * pe_deg
        in_dim = 1 + pe_dim + 8  # beta + PE + region
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def _pe(self) -> torch.Tensor:
        # [V, pe_dim]
        freqs = (2.0 ** torch.arange(self.pe_deg, device=self.xyz.device).float()) * np.pi
        # xyz [V,3] → [V,3,deg]
        ang = self.xyz.unsqueeze(-1) * freqs.view(1, 1, -1)
        pe = torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(self.xyz.size(0), -1)
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B,V]."""
        b, v = x.shape
        pe = self._pe()  # [V,pe]
        re = self.region_emb(self.region_ids)  # [V,8]
        # beta as feature
        xb = x.float().unsqueeze(-1)  # [B,V,1]
        pe_b = pe.unsqueeze(0).expand(b, -1, -1)
        re_b = re.unsqueeze(0).expand(b, -1, -1)
        feat = torch.cat([xb, pe_b, re_b], dim=-1)  # [B,V,in]
        raw = self.mlp(feat).squeeze(-1)  # [B,V]
        gate = self.eps * torch.tanh(raw)
        return x.float() * (1.0 + gate)


class OpenAlignEncoder(nn.Module):
    """E / ES on V1 Global-B; Global residual frozen; rear LoRA only (+ optional spatial)."""

    def __init__(self, base: nn.Module, mode: str, xyz, region_ids, lora_rank: int = 4):
        super().__init__()
        assert mode in ('E', 'ES')
        self.mode = mode
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        # freeze residual explicitly (isolation)
        for p in self.base.tokenizer.region.parameters():
            p.requires_grad = False
        for p in self.base.tokenizer.teacher.parameters():
            p.requires_grad = False

        n_regions = int(np.asarray(region_ids).max()) + 1
        self.spatial = DynamicSpatialMod(xyz, region_ids, n_regions) if mode == 'ES' else None
        self.lora_params = inject_rear_lora(self.base.perceiver, rank=lora_rank, alpha=float(lora_rank * 2))
        if self.spatial is not None:
            for p in self.spatial.parameters():
                p.requires_grad = True

    def tokenize(self, x: torch.Tensor):
        x_in = self.spatial(x) if self.spatial is not None else x.float()
        # no no_grad — grads into spatial / x_in
        teacher = self.base.tokenizer.teacher(x_in)
        delta = self.base.tokenizer.region(x_in)
        slots = teacher + self.base.tokenizer.residual_scale * delta
        return slots

    def forward(self, x: torch.Tensor):
        return self.base.perceiver(self.tokenize(x))

    def trainable_parameters(self):
        ps = list(self.lora_params)
        if self.spatial is not None:
            ps += list(self.spatial.parameters())
        return ps

    def count_trainable(self):
        n_lora = sum(p.numel() for p in self.lora_params)
        n_sp = sum(p.numel() for p in self.spatial.parameters()) if self.spatial else 0
        return {'mode': self.mode, 'lora': n_lora, 'spatial': n_sp, 'total': n_lora + n_sp}


def open_subject_ce(llava, tokenizer, feat, answer: str, device):
    """Teacher-force CE on answer tokens only; grads into feat."""
    prefix = multimodal_prefix(llava, tokenizer, SUBJECT_PROMPT, feat, device)
    ans_ids = tokenizer(answer, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    if ans_ids.numel() == 0:
        return feat.new_zeros(())
    ans_emb = llava.model.embed_tokens(ans_ids)
    inputs = torch.cat([prefix, ans_emb], dim=1)
    logits = llava(inputs_embeds=inputs, use_cache=False).logits
    # predict answer positions: logits at prefix_len-1 .. -2 align to ans_ids
    pred = logits[:, prefix.shape[1] - 1:-1, :]
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), ans_ids.reshape(-1))


def token_preserve_losses(z: torch.Tensor, z_v1: torch.Tensor, eps: float = 1e-6):
    """Per-token direction + relative norm (not pooled mean only)."""
    # z, z_v1: [B,N,D]
    cos = F.cosine_similarity(z.float(), z_v1.float(), dim=-1)  # [B,N]
    loss_tok = (1.0 - cos).mean()
    n = z.float().norm(dim=-1)
    n1 = z_v1.float().norm(dim=-1)
    loss_norm = ((n - n1) / (n1 + eps)).pow(2).mean()
    return loss_tok, loss_norm, {
        'token_dir_drift': float((1.0 - cos).mean().detach()),
        'token_norm_drift': float(loss_norm.detach()),
    }


@torch.no_grad()
def eval_full(enc, connector, llava, tokenizer, head, text_table, items, device, fmri, v1):
    enc.eval()
    mcq, open_ok, f1s, mcq_sh = [], [], [], []
    drifts_dir, drifts_norm = [], []
    off = max(1, len(items) // 2)
    for i, it in enumerate(items):
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = enc(x).float()
        z_v1 = v1(x).float()
        ddir = 1.0 - F.cosine_similarity(z, z_v1, dim=-1).mean().item()
        n = z.norm(dim=-1); n1 = z_v1.norm(dim=-1)
        dnorm = ((n - n1) / (n1 + 1e-6)).pow(2).mean().item()
        drifts_dir.append(ddir); drifts_norm.append(dnorm)

        feat = connector(z)[0]
        _, st = answer_loss_and_stats(llava, tokenizer, feat, it, device)
        mcq.append(st['correct'])
        pred_s = generate_text(llava, tokenizer, feat, SUBJECT_PROMPT, device, 8).lower()
        gold = it['answer'].lower()
        open_ok.append(int(gold in pred_s or pred_s in gold or pred_s == gold))
        pred_l = set(parse_object_list(generate_text(llava, tokenizer, feat, LIST_PROMPT, device, 24)))
        gold_l = set(o.lower() for o in it.get('trusted_objects', [it['answer']]))
        if not gold_l and not pred_l:
            f1s.append(1.0)
        elif not gold_l or not pred_l:
            f1s.append(0.0)
        else:
            tp = len(pred_l & gold_l)
            p, r = tp / max(len(pred_l), 1), tp / max(len(gold_l), 1)
            f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))

        j = (i + off) % len(items)
        x2 = torch.from_numpy(np.asarray(fmri[items[j]['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        feat2 = connector(enc(x2).float())[0]
        _, st2 = answer_loss_and_stats(llava, tokenizer, feat2, it, device)
        mcq_sh.append(st2['correct'])

    n_open = int(np.sum(open_ok))
    return {
        'open_correct': n_open,
        'open_acc': n_open / len(items),
        'mcq': float(np.mean(mcq)),
        'list_f1': float(np.mean(f1s)),
        'mcq_correct_minus_shuf': float(np.mean(mcq) - np.mean(mcq_sh)),
        'token_dir_drift': float(np.mean(drifts_dir)),
        'token_norm_drift': float(np.mean(drifts_norm)),
        'n': len(items),
    }


def build_student(mode, device):
    base = copy.deepcopy(build_frozen_visual_B(device)).to(device)
    xyz = np.load(GEOM)['xyz']
    rid, _ = load_stream_partition(xyz)
    return OpenAlignEncoder(base, mode, xyz, rid, lora_rank=4).to(device)


def train_one(mode, train_items, dev_items, device, steps, save_every,
              llava, tokenizer, connector, head, text_table, v1, fmri):
    out_dir = OUT / f'{mode}_seed0'
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = build_student(mode, device)
    print(f'=== {mode} trainable={enc.count_trainable()} ===', flush=True)
    # identity vs V1
    with torch.no_grad():
        x0 = torch.from_numpy(np.asarray(fmri[train_items[0]['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        d0 = (enc(x0) - v1(x0)).abs().max().item()
    print(f'  identity maxΔ={d0:.3e}', flush=True)

    opt = torch.optim.AdamW(enc.trainable_parameters(), lr=1e-4, weight_decay=0.01)
    log = []
    t0 = time.time()
    save_at = set(save_every) | {steps}
    enc.train()

    for step in range(1, steps + 1):
        it = train_items[(step - 1) % len(train_items)]
        # small batch of 2 for LLaVA memory: accumulate 4 → effective 8
        batch = [train_items[i] for i in np.random.choice(len(train_items), size=2, replace=False)]
        loss_acc = 0.0
        opt.zero_grad(set_to_none=True)
        for it in batch:
            x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
            z = enc(x)
            with torch.no_grad():
                z_v1 = v1(x)
            feat = connector(z)[0]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss_open = open_subject_ce(llava, tokenizer, feat, it['answer'], device)
            cemb = batch_cand_embs([it], text_table, device)
            y = ans_idx([it]).to(device)
            loss_obj = F.cross_entropy(head(z, cemb), y)
            loss_tok, loss_norm, _ = token_preserve_losses(z, z_v1)
            loss = loss_open + 0.05 * loss_obj + 0.1 * loss_tok + 0.01 * loss_norm
            (loss / len(batch)).backward()
            loss_acc += float(loss.detach())
        opt.step()

        if step in save_at:
            metrics = eval_full(enc, connector, llava, tokenizer, head, text_table, dev_items, device, fmri, v1)
            metrics.update({'step': step, 'sec': time.time() - t0, 'train_loss': loss_acc / len(batch)})
            log.append(metrics)
            torch.save({'encoder': enc.state_dict(), 'mode': mode, 'step': step}, out_dir / f'step{step}.pt')
            print(
                f'  [{mode}] s{step} open={metrics["open_correct"]}/80 '
                f'mcq={metrics["mcq"]:.3f} listF1={metrics["list_f1"]:.3f} '
                f'Δshuf={metrics["mcq_correct_minus_shuf"]:+.3f} '
                f'dirDrift={metrics["token_dir_drift"]:.4f} normDrift={metrics["token_norm_drift"]:.4f}',
                flush=True,
            )
            enc.train()

    (out_dir / 'log.json').write_text(json.dumps({'mode': mode, 'log': log}, indent=2))
    return enc, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')

    train_items, dev_items, bank = load_protocol()
    print(f'train={len(train_items)} dev80={len(dev_items)}', flush=True)
    (OUT / 'protocol.json').write_text(json.dumps({
        'train_n': len(train_items), 'dev_n': len(dev_items),
        'steps': args.steps, 'save_at': [50, 100, 200],
        'loss': 'L_open + 0.05 L_obj + 0.1 L_token + 0.01 L_norm',
        'global_residual': 'frozen',
        'v1_open_baseline_ref': '52/80',
    }, indent=2))

    cats = sorted({c for s in ('train', 'val_dev', 'val_confirm') for it in bank[s] for c in it['candidates']})
    text_table = load_clip_text_table(cats, device)
    head = load_frozen_head(device)
    v1 = load_v1_encoder(device)
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')

    scene_ckpt = METHOD / 'scene_desc_wp2' / 'last.pt'
    connector, _ = load_open_fixed_connector(device, ckpt=scene_ckpt)
    for p in connector.parameters():
        p.requires_grad = False
    connector.eval()
    llava, tokenizer = load_llava(device)

    # V1 baseline
    print('=== V1 baseline ===', flush=True)
    v1_m = eval_full(v1, connector, llava, tokenizer, head, text_table, dev_items, device, fmri, v1)
    print('V1', v1_m, flush=True)
    results = {'V1': {'step0': v1_m}}

    save_every = [50, 100, 200]
    for mode in ('E', 'ES'):
        enc, log = train_one(
            mode, train_items, dev_items, device, args.steps, save_every,
            llava, tokenizer, connector, head, text_table, v1, fmri,
        )
        results[mode] = {f'step{e["step"]}': e for e in log}
        del enc
        torch.cuda.empty_cache()

    # table
    lines = [
        '版本/步数 | 开放正确数/80 | MCQ | 列表F1 | 正确−打乱 | token方向漂移 | token范数漂移',
        f"V1/0 | {v1_m['open_correct']}/80 | {v1_m['mcq']:.3f} | {v1_m['list_f1']:.3f} | "
        f"{v1_m['mcq_correct_minus_shuf']:+.3f} | {v1_m['token_dir_drift']:.4f} | {v1_m['token_norm_drift']:.4f}",
    ]
    for mode in ('E', 'ES'):
        for st in (50, 100, 200):
            r = results[mode].get(f'step{st}')
            if not r:
                continue
            lines.append(
                f"{mode}/{st} | {r['open_correct']}/80 | {r['mcq']:.3f} | {r['list_f1']:.3f} | "
                f"{r['mcq_correct_minus_shuf']:+.3f} | {r['token_dir_drift']:.4f} | {r['token_norm_drift']:.4f}"
            )

    # decision
    best_e = max((results['E'][k] for k in results['E']), key=lambda r: (r['open_correct'], r['mcq'], r['list_f1']))
    best_es = max((results['ES'][k] for k in results['ES']), key=lambda r: (r['open_correct'], r['mcq'], r['list_f1']))
    v1_open = v1_m['open_correct']
    lines.append('')
    if best_e['open_correct'] > v1_open and best_es['open_correct'] <= best_e['open_correct']:
        lines.append(f"DECISION: E improves open ({best_e['open_correct']}/80 > V1 {v1_open}/80); ES no extra → prefer E.")
    elif best_es['open_correct'] > v1_open and best_es['open_correct'] > best_e['open_correct']:
        lines.append(f"DECISION: ES best open ({best_es['open_correct']}/80); spatial conditioning adds over E.")
    elif best_e['open_correct'] > v1_open and best_es['open_correct'] > v1_open:
        lines.append('DECISION: both beat V1 open; compare E vs ES extras above.')
    else:
        lines.append(
            f"DECISION: neither beats V1 open ({v1_open}/80). "
            'Supervision was the prior issue, but this encoding adapt still lacks open gain under aligned loss.'
        )

    table = '\n'.join(lines)
    (OUT / 'ALIGN_TABLE.txt').write_text(table + '\n')
    (OUT / 'screen_all.json').write_text(json.dumps(results, indent=2))
    print('\n' + table, flush=True)
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
