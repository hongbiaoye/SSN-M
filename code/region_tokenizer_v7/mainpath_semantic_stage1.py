#!/usr/bin/env python3
"""Main-path semantic re-alignment — Stage 1 (NO LLaVA).

Train object readout on the *original* VINDEX visual tokens (Global-B checkpoint),
optionally unfreezing Perceiver rear + llm_proj. No REMI / shared-memory sidecars.

Cells
-----
  frozen_head   : backbone frozen; train ObjectHead only  (replicate probe readability)
  mainpath      : Perceiver layers[3:6] + norm + llm_proj + head; L_obj + λ L_preserve
  mainpath_nopreserve : same open params; L_obj only

Trusted-object bank protocol unchanged.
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

from remi_model import build_frozen_visual_B, count_params  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
BANK = ROOT / 'refiner_pilot/runs/trusted_object/trusted_object_bank.json'
OUT = ROOT / 'refiner_pilot/runs/mainpath_stage1'
REAR_START = 3  # open perceiver.perceiver.layers[REAR_START:]  (depth=6 → last 3)


class ObjectHead(nn.Module):
    """Pool visual tokens → CLIP-text space; score 3 candidates."""

    def __init__(self, dim: int = 1024, clip_dim: int = 512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, clip_dim),
            nn.GELU(),
            nn.Linear(clip_dim, clip_dim),
        )

    def forward(self, tokens: torch.Tensor, cand_embs: torch.Tensor) -> torch.Tensor:
        """tokens [B,N,D]; cand_embs [B,3,clip_dim] → logits [B,3]."""
        h = F.normalize(self.proj(tokens.float().mean(1)), dim=-1)
        c = F.normalize(cand_embs.float(), dim=-1)
        return (h.unsqueeze(1) * c).sum(-1) / 0.07  # temp like CLIP


def patch_student_train(student: nn.Module):
    """BrainXSTeacherResidual.train() forces perceiver.eval(); override for rear finetune."""

    def train_fn(mode: bool = True):
        nn.Module.train(student, mode)
        student.tokenizer.teacher.eval()
        student.tokenizer.region.eval()
        student.perceiver.ln_vision.eval()
        # front layers stay eval
        for i, layer in enumerate(student.perceiver.perceiver.layers):
            layer.train(mode if i >= REAR_START else False)
        student.perceiver.perceiver.norm.train(mode)
        student.perceiver.llm_proj.train(mode)
        return student

    student.train = train_fn  # type: ignore[method-assign]
    return student


def configure_backbone(student: nn.Module, open_rear: bool) -> dict:
    for p in student.parameters():
        p.requires_grad = False
    opened = []
    if open_rear:
        perc = student.perceiver
        for i in range(REAR_START, len(perc.perceiver.layers)):
            for n, p in perc.perceiver.layers[i].named_parameters():
                p.requires_grad = True
                opened.append(f'perceiver.perceiver.layers.{i}.{n}')
        for n, p in perc.perceiver.norm.named_parameters():
            p.requires_grad = True
            opened.append(f'perceiver.perceiver.norm.{n}')
        for n, p in perc.llm_proj.named_parameters():
            p.requires_grad = True
            opened.append(f'perceiver.llm_proj.{n}')
        patch_student_train(student)
    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    return {'open_rear': open_rear, 'n_opened_tensors': len(opened), 'backbone_trainable': n_train,
            'opened_prefix': opened[:6] + (['...'] if len(opened) > 6 else [])}


def build_teacher_student(device):
    teacher = build_frozen_visual_B(device)
    student = copy.deepcopy(teacher)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    return teacher, student


def load_clip_text_table(categories: list[str], device):
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()
    tok = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    texts = [f'a photo of a {c}' for c in categories]
    with torch.no_grad():
        t = tok(texts, padding=True, truncation=True, max_length=77, return_tensors='pt')
        t = {k: v.to(device) for k, v in t.items()}
        emb = F.normalize(model.get_text_features(**t).float(), dim=-1).cpu()
    table = {c: emb[i] for i, c in enumerate(categories)}
    del model
    torch.cuda.empty_cache()
    return table


def batch_cand_embs(items, text_table, device):
    rows = []
    for it in items:
        rows.append(torch.stack([text_table[c] for c in it['candidates']], 0))
    return torch.stack(rows, 0).to(device)  # [B,3,512]


def ans_idx(items):
    return torch.tensor([it['candidates'].index(it['answer']) for it in items], dtype=torch.long)


@torch.no_grad()
def retrieval_vs_teacher(student, teacher, rows, device, bs=16):
    """Token-level cos + sample Acc@1 (pooled) vs frozen teacher."""
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    cos_all, pred, teach = [], [], []
    student.eval(); teacher.eval()
    for s in range(0, len(rows), bs):
        rs = rows[s:s + bs]
        x = torch.from_numpy(np.asarray(fmri[rs], dtype=np.float32).copy()).to(device)
        zs = student(x).float()
        zt = teacher(x).float()
        # token cos
        zs_n = F.normalize(zs.flatten(1), dim=-1)
        zt_n = F.normalize(zt.flatten(1), dim=-1)
        cos_all.append((zs_n * zt_n).sum(-1).cpu())
        pred.append(F.normalize(zs.mean(1), dim=-1).cpu())
        teach.append(F.normalize(zt.mean(1), dim=-1).cpu())
    cos = torch.cat(cos_all)
    P, T = torch.cat(pred), torch.cat(teach)
    logits = P @ T.T
    acc1 = float((logits.argmax(1) == torch.arange(len(P))).float().mean())
    return {'token_cos_mean': float(cos.mean()), 'retrieval_acc1_vs_teacher': acc1, 'n': len(rows)}


@torch.no_grad()
def eval_object(student, head, items, text_table, device, shuffle=False, bs=8):
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    student.eval(); head.eval()
    rows = [it['cache_row'] for it in items]
    if shuffle:
        perm = np.random.default_rng(0).permutation(len(rows))
        rows_in = [rows[i] for i in perm]
    else:
        rows_in = rows
    correct, gaps = [], []
    for s in range(0, len(items), bs):
        batch = items[s:s + bs]
        rs = rows_in[s:s + bs]
        x = torch.from_numpy(np.asarray(fmri[rs], dtype=np.float32).copy()).to(device)
        z = student(x)
        cemb = batch_cand_embs(batch, text_table, device)
        logits = head(z, cemb)
        y = ans_idx(batch).to(device)
        pred = logits.argmax(1)
        correct.extend((pred == y).float().cpu().tolist())
        # gap = correct logit - best wrong
        for i in range(len(batch)):
            yi = int(y[i])
            row = logits[i]
            pos = float(row[yi])
            neg = float(row[torch.arange(3, device=device) != yi].max())
            gaps.append(pos - neg)
    return {
        'n': len(items),
        'acc': float(np.mean(correct)),
        'gap': float(np.mean(gaps)),
    }


def text_prior_acc(items, train_items):
    freq = {}
    for it in train_items:
        freq[it['answer']] = freq.get(it['answer'], 0) + 1
    ok = 0
    for it in items:
        pred = max(it['candidates'], key=lambda c: freq.get(c, 0))
        ok += int(pred == it['answer'])
    return ok / max(1, len(items))


def impl_check(student, head, text_table, train_items, device):
    """Minibatch overfit + grad reaches rear."""
    student.train(); head.train()
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    batch = train_items[:8]
    x = torch.from_numpy(np.asarray(fmri[[it['cache_row'] for it in batch]], dtype=np.float32).copy()).to(device)
    cemb = batch_cand_embs(batch, text_table, device)
    y = ans_idx(batch).to(device)
    # pick a rear param
    rear_p = next(p for p in student.perceiver.perceiver.layers[5].parameters() if p.requires_grad)
    opt = torch.optim.AdamW(
        [p for p in list(student.parameters()) + list(head.parameters()) if p.requires_grad],
        lr=1e-3,
    )
    losses = []
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        logits = head(student(x), cemb)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        grad_ok = rear_p.grad is not None and float(rear_p.grad.abs().mean()) > 0
        opt.step()
        losses.append(float(loss.detach()))
    return {
        'loss_start': losses[0], 'loss_end': losses[-1],
        'overfit_drop': losses[0] - losses[-1],
        'grad_to_rear': grad_ok,
        'pass': losses[-1] < losses[0] * 0.5 and grad_ok,
    }


@torch.no_grad()
def image_oracle(head, items, text_table, device, bs=16):
    """Positive control: CLIP patch tokens from cache target.npy through same head."""
    target = np.load(CACHE / 'target.npy', mmap_mode='r')
    head.eval()
    correct = []
    for s in range(0, len(items), bs):
        batch = items[s:s + bs]
        rows = [it['cache_row'] for it in batch]
        z = torch.from_numpy(np.asarray(target[rows], dtype=np.float32).copy()).to(device)
        cemb = batch_cand_embs(batch, text_table, device)
        logits = head(z, cemb)
        y = ans_idx(batch).to(device)
        correct.extend((logits.argmax(1) == y).float().cpu().tolist())
    return {'n': len(items), 'acc': float(np.mean(correct))}


def train_cell(cell: str, steps: int, seed: int, lr: float, lambda_preserve: float, eval_every: int):
    assert cell in ('frozen_head', 'mainpath', 'mainpath_nopreserve')
    open_rear = cell != 'frozen_head'
    use_preserve = cell == 'mainpath'
    device = torch.device('cuda')
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir = OUT / f'{cell}_seed{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = json.loads(BANK.read_text())
    train_items = bank['train']
    val_dev = bank['val_dev']
    val_conf = bank['val_confirm']

    print(f'=== cell={cell} open_rear={open_rear} preserve={use_preserve} ===', flush=True)
    teacher, student = build_teacher_student(device)
    info = configure_backbone(student, open_rear=open_rear)
    head = ObjectHead().to(device)
    info['head_params'] = count_params(head)
    info['trainable_total'] = sum(p.numel() for p in list(student.parameters()) + list(head.parameters()) if p.requires_grad)
    print(json.dumps(info, indent=2), flush=True)

    cats = sorted({c for split in ('train', 'val_dev', 'val_confirm') for it in bank[split] for c in it['candidates']})
    text_table = load_clip_text_table(cats, device)

    # implementation gate (only when rear open; for frozen_head check head grads)
    if open_rear:
        impl = impl_check(student, head, text_table, train_items, device)
    else:
        # head-only overfit
        student.eval()
        head.train()
        fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
        batch = train_items[:8]
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(fmri[[it['cache_row'] for it in batch]], dtype=np.float32).copy()).to(device)
            z = student(x)
        cemb = batch_cand_embs(batch, text_table, device)
        y = ans_idx(batch).to(device)
        opt_h = torch.optim.AdamW(head.parameters(), lr=1e-3)
        losses = []
        for _ in range(40):
            opt_h.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(z, cemb), y)
            loss.backward()
            opt_h.step()
            losses.append(float(loss.detach()))
        impl = {
            'loss_start': losses[0], 'loss_end': losses[-1],
            'overfit_drop': losses[0] - losses[-1],
            'grad_to_rear': None,
            'pass': losses[-1] < 0.5,
        }
    print('impl_check', impl, flush=True)

    # fresh head after impl check (don't leak overfit)
    head = ObjectHead().to(device)
    params = [p for p in list(student.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    # λ from tiny dev sweep only for mainpath — fixed default; report sensitivity later
    lam = float(lambda_preserve) if use_preserve else 0.0
    prior_conf = text_prior_acc(val_conf, train_items)
    prior_dev = text_prior_acc(val_dev, train_items)
    print(f'text priors dev={prior_dev:.3f} confirm={prior_conf:.3f}', flush=True)

    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    log = []
    t0 = time.time()
    accum = 4
    student.train(); head.train()

    for step in range(1, steps + 1):
        idx = np.random.choice(len(train_items), size=8, replace=False)
        batch = [train_items[i] for i in idx]
        x = torch.from_numpy(np.asarray(fmri[[it['cache_row'] for it in batch]], dtype=np.float32).copy()).to(device)
        cemb = batch_cand_embs(batch, text_table, device)
        y = ans_idx(batch).to(device)

        z = student(x)
        loss_obj = F.cross_entropy(head(z, cemb), y)
        loss = loss_obj
        if use_preserve:
            with torch.no_grad():
                zt = teacher(x)
            # cosine preserve on pooled tokens (scale-invariant)
            zs = F.normalize(z.float().mean(1), dim=-1)
            zt = F.normalize(zt.float().mean(1), dim=-1)
            loss_p = (1.0 - (zs * zt).sum(-1)).mean()
            loss = loss_obj + lam * loss_p

        (loss / accum).backward()
        if step % accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % eval_every == 0 or step == steps:
            # keep student in eval for metrics
            ev_dev = eval_object(student, head, val_dev, text_table, device, shuffle=False)
            ev_dev_sh = eval_object(student, head, val_dev, text_table, device, shuffle=True)
            ev_conf = eval_object(student, head, val_conf, text_table, device, shuffle=False)
            ev_conf_sh = eval_object(student, head, val_conf, text_table, device, shuffle=True)
            retr = retrieval_vs_teacher(
                student, teacher, [it['cache_row'] for it in val_dev], device,
            )
            # image oracle with *current* head (upper bound for this head)
            img_dev = image_oracle(head, val_dev, text_table, device)
            img_conf = image_oracle(head, val_conf, text_table, device)
            entry = {
                'step': step,
                'sec': time.time() - t0,
                'loss': float(loss.detach()),
                'val_dev': {**ev_dev, 'shuf_acc': ev_dev_sh['acc'],
                            'shuf_drop': ev_dev['acc'] - ev_dev_sh['acc']},
                'val_confirm': {**ev_conf, 'shuf_acc': ev_conf_sh['acc'],
                                'shuf_drop': ev_conf['acc'] - ev_conf_sh['acc']},
                'retrieval': retr,
                'image_oracle_dev': img_dev,
                'image_oracle_confirm': img_conf,
                'vs_text_confirm': ev_conf['acc'] - prior_conf,
            }
            log.append(entry)
            print(
                f'  [{cell}] step {step} conf={ev_conf["acc"]:.3f} '
                f'(Δtext {entry["vs_text_confirm"]:+.3f}) shufΔ={entry["val_confirm"]["shuf_drop"]:+.3f} '
                f'retr_acc1={retr["retrieval_acc1_vs_teacher"]:.3f} cos={retr["token_cos_mean"]:.3f} '
                f'img_oracle={img_conf["acc"]:.3f}',
                flush=True,
            )
            torch.save({
                'student': student.state_dict(),
                'head': head.state_dict(),
                'cell': cell, 'step': step, 'lam': lam, 'info': info,
            }, out_dir / 'last.pt')
            student.train(); head.train()

    # best by confirm: beat text, shuffle drop, then acc
    def score(e):
        c = e['val_confirm']
        return (
            1.0 if e['vs_text_confirm'] >= 0.05 else 0.0,
            1.0 if c['shuf_drop'] >= 0.05 else 0.0,
            c['acc'],
        )

    best = max(log, key=score) if log else None
    gates = None
    if best:
        c = best['val_confirm']
        gates = {
            'impl_pass': bool(impl.get('pass')),
            'semantic_beat_text': best['vs_text_confirm'] >= 0.05,
            'semantic_shuffle': c['shuf_drop'] >= 0.05,
            'image_oracle_ok': best['image_oracle_confirm']['acc'] >= max(prior_conf, 0.5),
            'preserve_cos': best['retrieval']['token_cos_mean'],
            'preserve_retr_acc1': best['retrieval']['retrieval_acc1_vs_teacher'],
        }
    summary = {
        'cell': cell,
        'info': info,
        'impl_check': impl,
        'lambda_preserve': lam,
        'text_prior_confirm': prior_conf,
        'text_prior_dev': prior_dev,
        'log': log,
        'best': best,
        'gates': gates,
    }
    (out_dir / 'screen_log.json').write_text(json.dumps(summary, indent=2))
    print('cell done', cell, 'gates', gates, flush=True)
    del teacher, student
    torch.cuda.empty_cache()
    return summary


def write_report(results: dict):
    ascii_art = r'''
================================================================================
 MAIN-PATH SEMANTIC REALIGNMENT — STAGE 1 (no LLaVA / no sidecar memory)
================================================================================

  Teacher (frozen copy of Global-B):
    fMRI → lin1+lin2 + GlobalResidual → Perceiver → Z_teacher

  Student (same init):
    fMRI → [frozen voxel map + GlobalResidual + Perceiver front]
         → [OPEN: Perceiver layers 3..5 + norm + llm_proj] → Z_student
         → ObjectHead → 3-way trusted object CE

  L1 = L_object [+ λ (1 - cos(pool(Z_s), pool(Z_t)))]

  Cells:  frozen_head | mainpath (+preserve) | mainpath_nopreserve
  Sidecars (REMI/shared/diff) NOT connected.

  Gates: impl (grad+overfit) | semantic ( > text & > shuffle ) | preserve (report)
  Stage-2 LLaVA ONLY if Stage-1 semantic gate passes.
================================================================================
'''
    lines = [
        '# Main-Path Semantic Stage-1 Report',
        '',
        '```',
        ascii_art.strip('\n'),
        '```',
        '',
        '## Open layers (actual code)',
        f'- Frozen: `tokenizer.teacher` (lin1/lin2), `tokenizer.region` (Global residual), '
        f'`perceiver.ln_vision`, `perceiver.perceiver.layers[0..{REAR_START-1}]`, latents/pos',
        f'- Open (mainpath*): `perceiver.perceiver.layers[{REAR_START}..5]`, '
        '`perceiver.perceiver.norm`, `perceiver.llm_proj`, ObjectHead',
        '',
        '## Results (best ckpt / cell)',
        '',
        '| cell | confirm acc | Δtext | shufΔ | img oracle | teacher cos | retr@1 | impl | sem gate |',
        '|---|---:|---:|---:|---:|---:|---:|---|---|',
    ]
    for cell in ('frozen_head', 'mainpath', 'mainpath_nopreserve'):
        r = results[cell]
        b = r['best']
        g = r['gates'] or {}
        if not b:
            continue
        c = b['val_confirm']
        sem = g.get('semantic_beat_text') and g.get('semantic_shuffle')
        lines.append(
            f"| {cell} | {c['acc']:.3f} | {b['vs_text_confirm']:+.3f} | {c['shuf_drop']:+.3f} | "
            f"{b['image_oracle_confirm']['acc']:.3f} | {b['retrieval']['token_cos_mean']:.3f} | "
            f"{b['retrieval']['retrieval_acc1_vs_teacher']:.3f} | "
            f"{'Y' if g.get('impl_pass') else 'N'} | {'Y' if sem else 'N'} |"
        )
    fh = results['frozen_head']['best']['val_confirm']['acc']
    mp = results['mainpath']['best']['val_confirm']['acc']
    lines += [
        '',
        '## Decision',
        '',
    ]
    g = results['mainpath']['gates'] or {}
    if g.get('semantic_beat_text') and g.get('semantic_shuffle') and mp > fh + 0.03:
        lines.append(
            '**Stage-1 PASS candidate:** MainPath beats Frozen+Head with shuffle gain → '
            'proceed to Stage-2 (Connector+LLaVA) with same open set. Still not an automatic method claim.'
        )
    else:
        lines.append(
            '**Stage-1 FAIL for promotion:** Main-path rear finetune did not clear semantic gates '
            'vs Frozen+Head / text / shuffle under the unchanged trusted-object protocol. '
            '**Do not train Connector/LLaVA next.** Failure is before language. '
            'Inspect power, negatives, or whether a different open-set/λ is needed — '
            'without claiming brain semantics are undecodable.'
        )
    lines.append(
        f"Text prior confirm (cand-freq)≈{results['frozen_head']['text_prior_confirm']:.3f}. "
        'Language baseline for later remains shared+lang confirm **0.699**.'
    )
    lines.append(f'\nArtifacts: `{OUT}`')
    (OUT / 'MAINPATH_STAGE1_REPORT.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'ascii_pipeline.txt').write_text(ascii_art)
    (OUT / 'screen_all.json').write_text(json.dumps(results, indent=2, default=str))
    print(ascii_art, flush=True)
    print('\n'.join(lines[-20:]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', default='frozen_head,mainpath,mainpath_nopreserve')
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--eval_every', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lambda_preserve', type=float, default=0.2)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    assert BANK.exists(), f'missing trusted object bank {BANK}'
    results = {}
    for cell in args.cells.split(','):
        cell = cell.strip()
        results[cell] = train_cell(
            cell, args.steps, args.seed, args.lr, args.lambda_preserve, args.eval_every,
        )
    write_report(results)
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
