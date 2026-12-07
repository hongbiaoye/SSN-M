#!/usr/bin/env python3
"""V2-ES-C1: Connector last-linear Semantic Alignment LoRA only.

Freeze: ES@200 encoder (spatial+Perceiver LoRA), Stable-C, scene Δopen, LLaVA.
Train: LoRA on Connector last Linear only (rank=8, alpha=16, dropout=0.05).

Loss: L = L_caption + λ1 L_object + λ2 L_KL(teacher language || student)
Teacher = frozen scene Δopen CondProjector (no C1 LoRA).

Train: official 8558. Val: official 300 for checkpoint. Never gradients on test982.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from encoder_open_align import OpenAlignEncoder  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    load_open_fixed_connector, LIST_PROMPT, CAPTION_PROMPT, SUBJECT_PROMPT,
    generate_text, parse_object_list, clean_text,
)
from cond_lora_model import CondProjector, ExpertLoRA  # noqa: E402
from connector_object_transfer import answer_loss_and_stats  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
GEOM = ROOT / 'refiner_pilot/geometry_s1.npz'
ES200 = ROOT / 'refiner_pilot/runs/encoder_open_align/ES_seed0/step200.pt'
SCENE_OPEN = ROOT / 'refiner_pilot/runs/method_v1/scene_desc_wp2/last.pt'
OUT = ROOT / 'refiner_pilot/runs/v2_es_c1'
BANK = OUT / 'semantic_bank.json'


class ConnectorLastLoRA(nn.Module):
    """Frozen CondProjector + LoRA delta on last linear input→output."""

    def __init__(self, cell: CondProjector, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.cell = cell
        for p in self.cell.parameters():
            p.requires_grad = False
        # last CondLoRALinear wraps LoRALinear.base: Linear
        base_lin = self.cell.layer2.stable.base
        self.lora = ExpertLoRA(base_lin.in_features, base_lin.out_features, rank=rank, alpha=alpha)
        self.drop = nn.Dropout(dropout)
        for p in self.lora.parameters():
            p.requires_grad = True

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        gates = self.cell.compute_gates(z)
        h = self.cell.layer0(z, gates)
        h = self.cell.act(h)
        y = self.cell.layer2(h, gates)
        hin = self.drop(h) if self.training else h
        return y + self.lora(hin).to(dtype=y.dtype)

    def trainable_parameters(self):
        return [p for p in self.lora.parameters() if p.requires_grad]

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())


def load_frozen_es(device):
    base = build_frozen_visual_B(device)
    base = copy.deepcopy(base).to(device)
    xyz = np.load(GEOM)['xyz']
    rid, _ = load_stream_partition(xyz)
    enc = OpenAlignEncoder(base, mode='ES', xyz=xyz, region_ids=rid, lora_rank=4).to(device)
    blob = torch.load(ES200, map_location='cpu', weights_only=False)
    if blob.get('mode') != 'ES' or int(blob.get('step', -1)) != 200:
        raise SystemExit(f'ES@200 mismatch: {blob.get("mode")}@{blob.get("step")}')
    enc.load_state_dict(blob['encoder'], strict=False)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc


def ce_answer(llava, tokenizer, feat, prompt: str, target: str, device):
    prefix = multimodal_prefix(llava, tokenizer, prompt, feat, device)
    ans_ids = tokenizer(target, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    if ans_ids.numel() == 0:
        return feat.new_zeros(())
    ans_emb = llava.model.embed_tokens(ans_ids)
    inputs = torch.cat([prefix, ans_emb], dim=1)
    logits = llava(inputs_embeds=inputs, use_cache=False).logits
    pred = logits[:, prefix.shape[1] - 1:-1, :]
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), ans_ids.reshape(-1))


def answer_logits(llava, tokenizer, feat, prompt: str, target: str, device):
    prefix = multimodal_prefix(llava, tokenizer, prompt, feat, device)
    ans_ids = tokenizer(target, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    if ans_ids.numel() == 0:
        return None
    ans_emb = llava.model.embed_tokens(ans_ids)
    inputs = torch.cat([prefix, ans_emb], dim=1)
    logits = llava(inputs_embeds=inputs, use_cache=False).logits
    return logits[:, prefix.shape[1] - 1:-1, :]


def kl_preserve(llava, tokenizer, feat_s, feat_t, prompt: str, target: str, device):
    """KL(teacher || student) on teacher-forced answer token distributions."""
    with torch.no_grad():
        lt = answer_logits(llava, tokenizer, feat_t, prompt, target, device)
    ls = answer_logits(llava, tokenizer, feat_s, prompt, target, device)
    if lt is None or ls is None:
        return feat_s.new_zeros(())
    p = F.softmax(lt.float(), dim=-1)
    log_q = F.log_softmax(ls.float(), dim=-1)
    return (p * (p.clamp_min(1e-8).log() - log_q)).sum(dim=-1).mean()


def list_f1(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    if not gold and not pred:
        return 1.0, 1.0, 1.0
    if not gold or not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p = tp / max(len(pred), 1)
    r = tp / max(len(gold), 1)
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f1


@torch.no_grad()
def eval_language(encoder, connector, llava, tokenizer, items, fmri, device, max_items=None, mcq_bank=None):
    """connector: Module with forward(z)->feat [B,T,4096] or [T,4096] via [0]."""
    encoder.eval()
    connector.eval()
    subset = items if max_items is None else items[:max_items]
    f1s, ps, rs, subj, caps_hit = [], [], [], [], []
    mcq = []
    for it in subset:
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = encoder(x).float()
        feat = connector(z).float()[0]
        # list
        pred = set(parse_object_list(generate_text(llava, tokenizer, feat, LIST_PROMPT, device, 24)))
        gold = set(o.lower().replace('_', ' ') for o in it.get('trusted_objects', []))
        p, r, f1 = list_f1(pred, gold)
        ps.append(p); rs.append(r); f1s.append(f1)
        # subject
        sub = clean_text(generate_text(llava, tokenizer, feat, SUBJECT_PROMPT, device, 8)).lower()
        st = (it.get('subject_target') or '').lower()
        subj.append(1.0 if st and (st == sub or st in sub or sub in st) else 0.0)
        # caption object hit
        cap = generate_text(llava, tokenizer, feat, CAPTION_PROMPT, device, 32).lower()
        if gold:
            caps_hit.append(float(np.mean([o in cap for o in gold])))
        else:
            caps_hit.append(0.0)
        if mcq_bank is not None and str(it['cache_row']) in mcq_bank:
            _, stt = answer_loss_and_stats(llava, tokenizer, feat, mcq_bank[str(it['cache_row'])], device)
            mcq.append(float(stt['correct']))
    out = {
        'n': len(subset),
        'list_p': float(np.mean(ps)) if ps else None,
        'list_r': float(np.mean(rs)) if rs else None,
        'list_f1': float(np.mean(f1s)) if f1s else None,
        'subject_acc': float(np.mean(subj)) if subj else None,
        'caption_obj_hit': float(np.mean(caps_hit)) if caps_hit else None,
    }
    if mcq:
        out['mcq_acc'] = float(np.mean(mcq))
    return out


def save_progress(path: Path, **kw):
    path.write_text(json.dumps(kw, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--eval_every', type=int, default=200)
    ap.add_argument('--val_max', type=int, default=60, help='subset val during training; full val at end')
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lambda_obj', type=float, default=1.0)
    ap.add_argument('--lambda_kl', type=float, default=0.5)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--alpha', type=float, default=16.0)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--baseline_only', action='store_true', help='eval frozen connector on val and exit')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if not BANK.exists():
        raise SystemExit(f'Missing {BANK}; run build_c1_semantic_bank.py first')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    bank = json.loads(BANK.read_text())
    train_items = bank['train']
    val_items = bank['val']
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')

    print('load frozen ES@200...', flush=True)
    encoder = load_frozen_es(device)
    print('load frozen scene connector (teacher)...', flush=True)
    teacher, used = load_open_fixed_connector(device, ckpt=SCENE_OPEN)
    print(f'teacher={used}', flush=True)

    # student: deep copy cell weights then wrap LoRA
    student_cell, _ = load_open_fixed_connector(device, ckpt=SCENE_OPEN)
    student = ConnectorLastLoRA(
        student_cell, rank=args.rank, alpha=args.alpha, dropout=args.dropout,
    ).to(device)
    n_tr = student.count_trainable()
    print(f'C1 trainable params={n_tr}', flush=True)
    assert n_tr > 0

    print('load LLaVA...', flush=True)
    llava, tokenizer = load_llava(device)
    for p in llava.parameters():
        p.requires_grad = False
    llava.eval()

    # baseline val
    print('baseline val (frozen connector)...', flush=True)
    base_m = eval_language(
        encoder, teacher, llava, tokenizer, val_items, fmri, device, max_items=args.val_max,
    )
    print('BASE', base_m, flush=True)
    (OUT / 'baseline_val.json').write_text(json.dumps(base_m, indent=2))
    if args.baseline_only:
        return

    opt = torch.optim.AdamW(student.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    log = []
    best = {'score': -1.0, 'step': 0, 'metrics': None}
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    cfg = {
        'experiment': 'V2-ES-C1',
        'trainable': 'Connector last Linear LoRA only',
        'frozen': ['ES@200', 'Stable-C', 'scene_delta_open', 'LLaVA', 'Perceiver+rearLoRA', 'spatial'],
        'loss': 'caption_ce + lambda_obj*object_ce + lambda_kl*KL(teacher||student)',
        'rank': args.rank, 'alpha': args.alpha, 'dropout': args.dropout,
        'lambda_obj': args.lambda_obj, 'lambda_kl': args.lambda_kl,
        'steps': args.steps, 'lr': args.lr, 'seed': args.seed,
        'n_train': len(train_items), 'n_val': len(val_items),
        'baseline_val': base_m,
        'teacher_ckpt': str(used),
        'es_ckpt': str(ES200),
    }
    (OUT / 'resolved_config.json').write_text(json.dumps(cfg, indent=2))

    for step in range(1, args.steps + 1):
        it = train_items[int(rng.integers(0, len(train_items)))]
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            z = encoder(x).float()
            feat_t = teacher(z).float()[0]
        student.train()
        feat_s = student(z).float()[0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss_cap = ce_answer(llava, tokenizer, feat_s, CAPTION_PROMPT, it['caption_target'], device)
            loss_obj = ce_answer(llava, tokenizer, feat_s, LIST_PROMPT, it['object_list_target'], device)
            loss_kl = (
                kl_preserve(llava, tokenizer, feat_s, feat_t, CAPTION_PROMPT, it['caption_target'], device)
                + kl_preserve(llava, tokenizer, feat_s, feat_t, LIST_PROMPT, it['object_list_target'], device)
            ) * 0.5
        loss = loss_cap + args.lambda_obj * loss_obj + args.lambda_kl * loss_kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.trainable_parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == 1:
            save_progress(
                OUT / 'progress.json',
                status='running', stage='train', step=step, total=args.steps,
                percent=100.0 * step / args.steps,
                loss=float(loss.detach()),
                loss_cap=float(loss_cap.detach()),
                loss_obj=float(loss_obj.detach()),
                loss_kl=float(loss_kl.detach()),
                best_score=best['score'], best_step=best['step'],
                eta_min=round((time.time() - t0) / max(step, 1) * (args.steps - step) / 60, 1),
                message=f'step {step}/{args.steps}',
            )

        if step % args.eval_every == 0 or step == args.steps:
            m = eval_language(
                encoder, student, llava, tokenizer, val_items, fmri, device, max_items=args.val_max,
            )
            # selection score: prioritize list F1 + subject, mild caption hit
            score = (m['list_f1'] or 0) + 0.3 * (m['subject_acc'] or 0) + 0.2 * (m['caption_obj_hit'] or 0)
            row = {'step': step, 'metrics': m, 'score': score, 'secs': time.time() - t0}
            log.append(row)
            (OUT / 'train_log.json').write_text(json.dumps(log, indent=2))
            print(f'step {step} VAL {m} score={score:.4f}', flush=True)
            ckpt = {
                'experiment': 'V2-ES-C1',
                'step': step,
                'lora': student.lora.state_dict(),
                'rank': args.rank,
                'alpha': args.alpha,
                'dropout': args.dropout,
                'metrics': m,
                'score': score,
                'baseline_val': base_m,
                'teacher_ckpt': str(used),
            }
            torch.save(ckpt, OUT / f'step{step}.pt')
            torch.save(ckpt, OUT / 'last.pt')
            if score > best['score']:
                best = {'score': score, 'step': step, 'metrics': m}
                torch.save(ckpt, OUT / 'best.pt')
                print(f'  * new best @ {step}', flush=True)

    # full val compare
    print('full val300 baseline vs best...', flush=True)
    base_full = eval_language(encoder, teacher, llava, tokenizer, val_items, fmri, device, max_items=None)
    blob = torch.load(OUT / 'best.pt', map_location='cpu', weights_only=False)
    student.lora.load_state_dict(blob['lora'])
    best_full = eval_language(encoder, student, llava, tokenizer, val_items, fmri, device, max_items=None)
    improved = (best_full['list_f1'] or 0) >= (base_full['list_f1'] or 0) - 1e-6 and (
        (best_full['list_f1'] or 0) > (base_full['list_f1'] or 0)
        or (best_full['subject_acc'] or 0) >= (base_full['subject_acc'] or 0)
        or (best_full['caption_obj_hit'] or 0) >= (base_full['caption_obj_hit'] or 0)
    )
    # stricter promote: list_f1 must not drop >0.5pp and score should improve
    promote = (best_full['list_f1'] or 0) + 1e-9 >= (base_full['list_f1'] or 0) - 0.005 and (
        (best_full['list_f1'] or 0) > (base_full['list_f1'] or 0) + 0.005
        or (
            (best_full['list_f1'] or 0) >= (base_full['list_f1'] or 0)
            and (best_full.get('subject_acc') or 0) >= (base_full.get('subject_acc') or 0)
            and (best_full.get('caption_obj_hit') or 0) > (base_full.get('caption_obj_hit') or 0)
        )
    )
    summary = {
        'baseline_val_full': base_full,
        'c1_best_step': int(blob['step']),
        'c1_val_full': best_full,
        'delta_list_f1': (best_full['list_f1'] or 0) - (base_full['list_f1'] or 0),
        'delta_subject': (best_full.get('subject_acc') or 0) - (base_full.get('subject_acc') or 0),
        'promote_to_test982': bool(promote),
        'note': 'If promote_to_test982=false, keep V2-ES as primary; C1 rolled back for reporting.',
    }
    (OUT / 'val_compare.json').write_text(json.dumps(summary, indent=2))
    save_progress(
        OUT / 'progress.json', status='done', stage='val_compare', percent=100,
        message='train complete', summary=summary,
    )
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)
    print('PROMOTE' if promote else 'ROLLBACK (keep V2-ES)', flush=True)


if __name__ == '__main__':
    main()
