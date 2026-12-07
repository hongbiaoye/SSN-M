#!/usr/bin/env python3
"""V2-ES-S1: Subject Alignment Head only (open-subject decoding).

Freeze entire V2-ES stack (encoder, connector, LLaVA).
Train a small head: pooled Perceiver Z → CLIP text space.
Inference: rank fixed subject vocabulary by cosine similarity (no MCQ candidates).

Labels: largest-area COCO category (same gold as test982 Subject Acc).
Loss: hard-negative InfoNCE vs frozen CLIP text embeddings.
No Caption / List / MCQ losses.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import open_clip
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
from grouping import load_stream_partition  # noqa: E402
from encoder_open_align import OpenAlignEncoder  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    load_open_fixed_connector, SUBJECT_PROMPT, generate_text, clean_text,
)
from remi_llava import load_llava  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
GEOM = ROOT / 'refiner_pilot/geometry_s1.npz'
ES200 = ROOT / 'refiner_pilot/runs/encoder_open_align/ES_seed0/step200.pt'
SCENE_OPEN = ROOT / 'refiner_pilot/runs/method_v1/scene_desc_wp2/last.pt'
BANK = ROOT / 'refiner_pilot/runs/v2_es_c1/semantic_bank.json'
OUT = ROOT / 'refiner_pilot/runs/v2_es_s1'

# Fixed before any test tuning. COCO-80 + curated open extras (not from test982 labels).
COCO80 = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]
# Extra open names for ranking distractors / near-misses (fixed a priori).
OPEN_EXTRA = [
    'man', 'woman', 'child', 'boy', 'girl', 'people', 'crowd',
    'animal', 'vehicle', 'food', 'furniture', 'building', 'tree', 'road', 'sky',
    'puppy', 'kitten', 'cattle', 'bike', 'motorbike', 'aeroplane', 'ship', 'van', 'taxi',
    'sofa', 'plant', 'phone', 'mobile phone', 'television', 'monitor', 'desk', 'table',
    'meal', 'dish', 'fruit', 'vegetable',
]

# Hard-negative groups (supercategory confusions).
HARD_GROUPS = {
    'person': ['man', 'woman', 'child', 'boy', 'girl', 'people', 'crowd'],
    'dog': ['cat', 'horse', 'sheep', 'cow', 'bear', 'puppy', 'animal'],
    'cat': ['dog', 'bear', 'teddy bear', 'kitten', 'animal'],
    'horse': ['cow', 'sheep', 'zebra', 'giraffe', 'donkey', 'animal'],
    'cow': ['horse', 'sheep', 'elephant', 'cattle', 'animal'],
    'sheep': ['cow', 'horse', 'dog', 'animal'],
    'bird': ['kite', 'airplane', 'animal'],
    'elephant': ['bear', 'cow', 'giraffe', 'animal'],
    'bear': ['dog', 'cat', 'elephant', 'animal'],
    'zebra': ['horse', 'giraffe', 'animal'],
    'giraffe': ['zebra', 'horse', 'elephant', 'animal'],
    'bicycle': ['motorcycle', 'bike', 'motorbike', 'vehicle'],
    'motorcycle': ['bicycle', 'motorbike', 'bike', 'vehicle'],
    'car': ['bus', 'truck', 'train', 'van', 'taxi', 'vehicle'],
    'bus': ['car', 'train', 'truck', 'vehicle'],
    'truck': ['car', 'bus', 'train', 'vehicle'],
    'train': ['bus', 'truck', 'car', 'vehicle'],
    'airplane': ['bird', 'kite', 'aeroplane', 'vehicle'],
    'boat': ['surfboard', 'ship', 'vehicle'],
    'dining table': ['table', 'desk', 'chair', 'couch', 'bed', 'food'],
    'chair': ['couch', 'bench', 'sofa', 'dining table'],
    'couch': ['chair', 'bed', 'sofa'],
    'bed': ['couch', 'chair', 'dining table'],
    'bowl': ['cup', 'bottle', 'food', 'dish', 'meal'],
    'cup': ['bottle', 'wine glass', 'bowl'],
    'bottle': ['cup', 'wine glass', 'vase'],
    'tv': ['laptop', 'monitor', 'television'],
    'laptop': ['tv', 'keyboard', 'monitor'],
    'cell phone': ['remote', 'phone', 'mobile phone'],
    'broccoli': ['carrot', 'pizza', 'food', 'vegetable'],
    'pizza': ['sandwich', 'hot dog', 'food', 'meal'],
    'clock': ['vase', 'book', 'building'],
    'bench': ['chair', 'person', 'couch'],
}


class SubjectAlignHead(nn.Module):
    """Mean-pool Perceiver tokens → CLIP text dim."""

    def __init__(self, z_dim: int = 1024, clip_dim: int = 512, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, clip_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B,N,D]
        pooled = z.float().mean(dim=1)
        return F.normalize(self.net(pooled), dim=-1)


def load_frozen_es(device):
    base = build_frozen_visual_B(device)
    base = copy.deepcopy(base).to(device)
    xyz = np.load(GEOM)['xyz']
    rid, _ = load_stream_partition(xyz)
    enc = OpenAlignEncoder(base, mode='ES', xyz=xyz, region_ids=rid, lora_rank=4).to(device)
    blob = torch.load(ES200, map_location='cpu', weights_only=False)
    enc.load_state_dict(blob['encoder'], strict=False)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc


def build_vocab() -> list[str]:
    seen = set()
    out = []
    for n in COCO80 + OPEN_EXTRA:
        k = n.lower().strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    # add hard-group names
    for xs in HARD_GROUPS.values():
        for n in xs:
            k = n.lower().strip()
            if k not in seen:
                seen.add(k)
                out.append(k)
    return out


def encode_vocab_clip(vocab: list[str], device):
    model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    tok = open_clip.get_tokenizer('ViT-B-32')
    texts = [f'a photo of a {v}' for v in vocab]
    embs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            batch = tok(texts[i:i + 64]).to(device)
            e = model.encode_text(batch)
            e = F.normalize(e.float(), dim=-1)
            embs.append(e.cpu())
    emb = torch.cat(embs, dim=0)
    return emb, model  # keep model only if needed; emb is enough


def match_ok(pred: str, gold: str) -> bool:
    pred = (pred or '').lower().strip()
    gold = (gold or '').lower().strip()
    if not pred or not gold:
        return False
    return gold in pred or pred in gold or pred == gold


def hard_neg_indices(gold: str, name_to_idx: dict, k: int, rng: np.random.Generator) -> list[int]:
    cands: list[int] = []
    for n in HARD_GROUPS.get(gold, []):
        if n in name_to_idx and n != gold and name_to_idx[n] not in cands:
            cands.append(name_to_idx[n])
    vocab = list(name_to_idx.keys())
    while len(cands) < k:
        j = int(rng.integers(0, len(vocab)))
        name = vocab[j]
        idx = name_to_idx[name]
        if name != gold and idx not in cands:
            cands.append(idx)
    return cands[:k]


@torch.no_grad()
def eval_head(encoder, head, z_cache, items, vocab, text_emb, device, max_items=None):
    head.eval()
    subset = items if max_items is None else items[:max_items]
    text_emb = text_emb.to(device)
    top1 = top5 = []
    top1, top5, ok_match = [], [], []
    preds = []
    per_class = defaultdict(list)
    for it in subset:
        row = it['cache_row']
        z = z_cache[row].unsqueeze(0).to(device)
        zb = head(z)  # [1,D]
        sim = (zb @ text_emb.T)[0]
        order = sim.argsort(descending=True)
        top = [vocab[int(i)] for i in order[:5]]
        gold = it['subject_target'].lower()
        hit1 = top[0] == gold
        hit5 = gold in top
        # protocol match (substring) for open-subject Acc
        m = match_ok(top[0], gold)
        top1.append(float(hit1)); top5.append(float(hit5)); ok_match.append(float(m))
        per_class[gold].append(float(m))
        preds.append({'cache_row': row, 'gold': gold, 'pred': top[0], 'top5': top, 'ok': m})
    macro = float(np.mean([np.mean(v) for v in per_class.values()])) if per_class else 0.0
    return {
        'n': len(subset),
        'subject_acc': float(np.mean(ok_match)),  # protocol Acc
        'top1_exact': float(np.mean(top1)),
        'top5_exact': float(np.mean(top5)),
        'macro_f1_proxy': macro,  # macro Acc per class
        'preds': preds,
    }


@torch.no_grad()
def eval_llava_subject(encoder, connector, llava, tokenizer, items, fmri, device, max_items=None):
    encoder.eval(); connector.eval(); llava.eval()
    subset = items if max_items is None else items[:max_items]
    ok = []
    for it in subset:
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = encoder(x).float()
        feat = connector(z).float()[0]
        pred = clean_text(generate_text(llava, tokenizer, feat, SUBJECT_PROMPT, device, 8))
        ok.append(float(match_ok(pred, it['subject_target'])))
    return {'n': len(subset), 'subject_acc': float(np.mean(ok)) if ok else None}


def precompute_z(encoder, fmri, rows, device, batch=8):
    """Cache Perceiver Z for listed rows."""
    encoder.eval()
    cache = {}
    rows = list(rows)
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            xs = []
            for r in chunk:
                xs.append(np.asarray(fmri[r], dtype=np.float32).copy())
            x = torch.from_numpy(np.stack(xs)).to(device)
            z = encoder(x).float().cpu()
            for r, zi in zip(chunk, z):
                cache[int(r)] = zi
            if (i // batch) % 50 == 0:
                print(f'  z-cache {i}/{len(rows)}', flush=True)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--eval_every', type=int, default=200)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--tau', type=float, default=0.07)
    ap.add_argument('--n_hard', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip_llava_baseline', action='store_true')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda')

    bank = json.loads(BANK.read_text())
    train_items = bank['train']
    val_items = bank['val']
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')

    vocab = build_vocab()
    name_to_idx = {n: i for i, n in enumerate(vocab)}
    # drop train items whose gold not in vocab (should be rare; COCO80 covered)
    train_items = [it for it in train_items if it['subject_target'].lower() in name_to_idx]
    val_items_ok = [it for it in val_items if it['subject_target'].lower() in name_to_idx]
    print(f'vocab={len(vocab)} train={len(train_items)} val={len(val_items_ok)}', flush=True)
    (OUT / 'subject_vocab.json').write_text(json.dumps({'vocab': vocab, 'n': len(vocab)}, indent=2))

    print('encode CLIP text vocab...', flush=True)
    text_emb, _ = encode_vocab_clip(vocab, device)
    text_emb = text_emb.to(device)

    print('load frozen ES@200...', flush=True)
    encoder = load_frozen_es(device)

    # cache Z for train+val rows
    rows = sorted(set(it['cache_row'] for it in train_items) | set(it['cache_row'] for it in val_items_ok))
    print(f'precompute Z for {len(rows)} rows...', flush=True)
    z_cache = precompute_z(encoder, fmri, rows, device, batch=16)
    # free encoder GPU if possible — keep for LLaVA baseline
    torch.save({int(k): v for k, v in z_cache.items()}, OUT / 'z_cache_valtrain.pt')

    head = SubjectAlignHead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    n_tr = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f'SubjectHead trainable={n_tr}', flush=True)

    # optional LLaVA baseline on val (frozen path) — only once
    llava_base = None
    if not args.skip_llava_baseline:
        print('LLaVA open-subject baseline on val300 (frozen path)...', flush=True)
        connector, _ = load_open_fixed_connector(device, ckpt=SCENE_OPEN)
        llava, tokenizer = load_llava(device)
        for p in llava.parameters():
            p.requires_grad = False
        llava_base = eval_llava_subject(
            encoder, connector, llava, tokenizer, val_items_ok, fmri, device, max_items=None,
        )
        print('LLAVA_BASE', llava_base, flush=True)
        (OUT / 'llava_val_baseline.json').write_text(json.dumps(llava_base, indent=2))
        # free llava memory
        del llava, tokenizer, connector
        torch.cuda.empty_cache()

    # head baseline before train
    base_head = eval_head(encoder, head, z_cache, val_items_ok, vocab, text_emb, device)
    print('HEAD_INIT', {k: base_head[k] for k in ('n', 'subject_acc', 'top1_exact', 'top5_exact', 'macro_f1_proxy')}, flush=True)

    cfg = {
        'experiment': 'V2-ES-S1 Subject Alignment Head',
        'trainable': 'SubjectAlignHead only',
        'frozen': ['ES@200', 'connector', 'LLaVA', 'CLIP text'],
        'loss': 'hard-negative InfoNCE',
        'vocab_n': len(vocab),
        'steps': args.steps, 'batch': args.batch, 'lr': args.lr, 'tau': args.tau,
        'n_hard': args.n_hard, 'seed': args.seed,
        'llava_val_baseline': llava_base,
        'head_init_val': {k: base_head[k] for k in ('subject_acc', 'top1_exact', 'top5_exact', 'macro_f1_proxy')},
        'promote_rule': 'val subject_acc >= 0.61 OR >= llava_val + 0.02; else rollback',
    }
    (OUT / 'resolved_config.json').write_text(json.dumps(cfg, indent=2))

    best = {'score': -1.0, 'step': 0}
    log = []
    t0 = time.time()
    head.train()

    for step in range(1, args.steps + 1):
        batch_items = [train_items[int(rng.integers(0, len(train_items)))] for _ in range(args.batch)]
        zs, pos, neg_idx = [], [], []
        for it in batch_items:
            gold = it['subject_target'].lower()
            zs.append(z_cache[it['cache_row']])
            pos.append(name_to_idx[gold])
            neg_idx.append(hard_neg_indices(gold, name_to_idx, args.n_hard, rng))
        z = torch.stack(zs).to(device)
        zb = head(z)  # [B,D]
        pos = torch.tensor(pos, device=device)
        e_pos = text_emb[pos]  # [B,D]
        # logits: pos + hard negs
        # sim_pos
        sim_pos = (zb * e_pos).sum(-1) / args.tau  # [B]
        neg = torch.tensor(neg_idx, device=device)  # [B,K]
        e_neg = text_emb[neg]  # [B,K,D]
        sim_neg = torch.einsum('bd,bkd->bk', zb, e_neg) / args.tau
        logits = torch.cat([sim_pos.unsqueeze(1), sim_neg], dim=1)  # [B,1+K]
        labels = torch.zeros(args.batch, dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 50 == 0 or step == 1:
            (OUT / 'progress.json').write_text(json.dumps({
                'status': 'running', 'step': step, 'total': args.steps,
                'percent': 100.0 * step / args.steps,
                'loss': float(loss.detach()),
                'best_score': best['score'], 'best_step': best['step'],
                'eta_min': round((time.time() - t0) / max(step, 1) * (args.steps - step) / 60, 1),
            }, indent=2))

        if step % args.eval_every == 0 or step == args.steps:
            m = eval_head(encoder, head, z_cache, val_items_ok, vocab, text_emb, device)
            score = m['subject_acc']
            row = {'step': step, 'metrics': {k: m[k] for k in m if k != 'preds'}, 'secs': time.time() - t0}
            log.append(row)
            (OUT / 'train_log.json').write_text(json.dumps(log, indent=2))
            print(f'step {step} VAL subject_acc={m["subject_acc"]:.4f} top1={m["top1_exact"]:.4f} '
                  f'top5={m["top5_exact"]:.4f} macro={m["macro_f1_proxy"]:.4f}', flush=True)
            ckpt = {
                'experiment': 'V2-ES-S1',
                'step': step,
                'head': head.state_dict(),
                'metrics': row['metrics'],
                'vocab': vocab,
                'tau': args.tau,
            }
            torch.save(ckpt, OUT / f'step{step}.pt')
            torch.save(ckpt, OUT / 'last.pt')
            if score > best['score']:
                best = {'score': score, 'step': step, 'metrics': row['metrics']}
                torch.save(ckpt, OUT / 'best.pt')
                print(f'  * new best @ {step}', flush=True)
            head.train()

    # final compare
    blob = torch.load(OUT / 'best.pt', map_location='cpu', weights_only=False)
    head.load_state_dict(blob['head'])
    best_m = eval_head(encoder, head, z_cache, val_items_ok, vocab, text_emb, device)
    # save val preds
    (OUT / 'val_preds_best.json').write_text(json.dumps(best_m['preds'], indent=2))
    llava_acc = (llava_base or {}).get('subject_acc')
    head_acc = best_m['subject_acc']
    promote = (head_acc >= 0.61) or (llava_acc is not None and head_acc >= llava_acc + 0.02)
    summary = {
        'llava_val_subject_acc': llava_acc,
        'head_best_step': int(blob['step']),
        'head_val_subject_acc': head_acc,
        'head_top1_exact': best_m['top1_exact'],
        'head_top5_exact': best_m['top5_exact'],
        'head_macro': best_m['macro_f1_proxy'],
        'delta_vs_llava': None if llava_acc is None else head_acc - llava_acc,
        'promote_to_test982': bool(promote),
        'note': 'MCQ/Caption/List untouched. Rollback keeps V2-ES LLaVA open-subject path.',
    }
    (OUT / 'val_compare.json').write_text(json.dumps(summary, indent=2))
    # frequency-bin analysis on val
    tr_freq = Counter(it['subject_target'].lower() for it in train_items)
    ntr = sum(tr_freq.values())
    bins = defaultdict(list)
    for p in best_m['preds']:
        f = tr_freq[p['gold']] / ntr
        b = 'high' if f >= 0.05 else ('mid' if f >= 0.01 else 'low')
        bins[b].append(float(p['ok']))
    summary['acc_by_freq_bin'] = {k: float(np.mean(v)) for k, v in bins.items()}
    (OUT / 'val_compare.json').write_text(json.dumps(summary, indent=2))

    md = [
        '# V2-ES-S1 Subject Alignment — Val Gate\n\n',
        f"- LLaVA val Subject Acc: **{llava_acc}**\n",
        f"- Head best@{blob['step']} Subject Acc: **{head_acc:.4f}** "
        f"(top1={best_m['top1_exact']:.4f}, top5={best_m['top5_exact']:.4f})\n",
        f"- Acc by freq bin: {summary['acc_by_freq_bin']}\n",
        f"- **{'PROMOTE' if promote else 'ROLLBACK'}**\n",
    ]
    (OUT / 'S1_REPORT.md').write_text(''.join(md))
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)
    print('PROMOTE' if promote else 'ROLLBACK', flush=True)


if __name__ == '__main__':
    main()
