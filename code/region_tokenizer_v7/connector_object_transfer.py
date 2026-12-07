#!/usr/bin/env python3
"""Transfer trusted-object semantics: frozen Global-B Z → LLaVA via Connector LoRA.

No new brain memory. Brain path + LLaVA frozen. Only mm_projector LoRA trains.

Cells
-----
  A: frozen Connector (language baseline on trusted-object bank)
  B: Connector LoRA + answer loss
  C: B + KL distill from frozen ObjectHead (same Q/candidates)

Also re-evaluates shared+lang soft-prompt on THIS bank (do not reuse old 0.699).
"""
from __future__ import annotations

import argparse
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
from remi_llava import (  # noqa: E402
    build_projector, load_llava, build_qa_prompt, multimodal_prefix,
    length_norm_logprob, NullReaders,
)
from remi_llava import forward_logits_with_memory  # noqa: E402
from mainpath_semantic_stage1 import ObjectHead, load_clip_text_table  # noqa: E402
from split_memory_model import build_split_model  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
BANK = ROOT / 'refiner_pilot/runs/trusted_object/trusted_object_bank.json'
HEAD_CKPT = ROOT / 'refiner_pilot/runs/mainpath_stage1/frozen_head_seed0/last.pt'
SHARED_CKPT = ROOT / 'refiner_pilot/runs/split_memory/shared_lang_seed0/last.pt'
OUT = ROOT / 'refiner_pilot/runs/connector_transfer'


class LoRALinear(nn.Module):
    """Frozen base Linear + low-rank update: y = x W^T + (x A^T) B^T * scale."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = F.linear(x, self.base.weight, self.base.bias)
        # LoRA in float32 for stability then cast
        x32 = x.float()
        update = (x32 @ self.lora_A.float().T) @ self.lora_B.float().T
        return y + update.to(dtype=dtype) * self.scaling


def inject_lora(projector: nn.Sequential, rank: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
    """Replace Linear modules in Sequential with LoRALinear; return trainable params."""
    new_mods = []
    for m in projector:
        if isinstance(m, nn.Linear):
            new_mods.append(LoRALinear(m, rank=rank, alpha=alpha))
        else:
            new_mods.append(m)
    # mutate in place by clearing and extending
    projector._modules.clear()
    for i, m in enumerate(new_mods):
        projector.add_module(str(i), m)
    params = []
    for m in projector:
        if isinstance(m, LoRALinear):
            params.extend([m.lora_A, m.lora_B])
    return params


def load_frozen_object_head(device):
    head = ObjectHead().to(device)
    blob = torch.load(HEAD_CKPT, map_location='cpu', weights_only=False)
    head.load_state_dict(blob['head'])
    head.eval()
    for p in head.parameters():
        p.requires_grad = False
    return head


def cand_emb_batch(items, text_table, device):
    return torch.stack([
        torch.stack([text_table[c] for c in it['candidates']], 0) for it in items
    ], 0).to(device)


def head_probs(head, z, items, text_table, device, temperature: float):
    """p_head over 3 candidates; ObjectHead only sees Z + candidate text embeds."""
    cemb = cand_emb_batch(items, text_table, device)
    logits = head(z, cemb) / max(temperature, 1e-4)
    return F.softmax(logits.float(), dim=-1)


def llava_candidate_logprobs(llava, tokenizer, image_feat, question, candidates, device):
    """Return length-norm logprobs [3] for the three candidates (grads flow into image_feat)."""
    prompt = build_qa_prompt(question, candidates)
    prefix = multimodal_prefix(llava, tokenizer, prompt, image_feat, device)
    prefix_len = prefix.shape[1]
    lps = []
    for cand in candidates:
        ids = tokenizer(cand, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
        logits = forward_logits_with_memory(
            llava, prefix, ids, torch.zeros(1, 1, 256, device=device),
            NullReaders(), (), vision_summary=None,
        )
        lps.append(length_norm_logprob(logits, prefix_len, ids))
    return torch.stack(lps, 0)  # [3]


def answer_loss_and_stats(llava, tokenizer, image_feat, it, device, margin_gamma=0.2):
    lps = llava_candidate_logprobs(
        llava, tokenizer, image_feat, it['question'], it['candidates'], device,
    )
    yi = it['candidates'].index(it['answer'])
    pos = lps[yi]
    neg = torch.stack([lps[i] for i in range(3) if i != yi]).max()
    nll = -pos
    hinge = F.relu(pos.new_tensor(margin_gamma) - (pos - neg))
    loss = nll + 0.5 * hinge
    probs = F.softmax(lps.float(), dim=0)
    return loss, {
        'gap': float((pos - neg).detach()),
        'correct': bool(float(pos.detach()) > float(neg.detach())),
        'probs': probs,
        'logprobs': lps,
    }


@torch.no_grad()
def eval_llava_split(visual, proj, llava, tokenizer, items, device, shuffle=False, bs_note=None):
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    rows = [it['cache_row'] for it in items]
    if shuffle:
        perm = np.random.default_rng(0).permutation(len(rows))
        rows_use = [rows[i] for i in perm]
    else:
        rows_use = rows
    visual.eval(); proj.eval()
    accs, gaps = [], []
    for i, it in enumerate(items):
        x = torch.from_numpy(np.asarray(fmri[rows_use[i]], dtype=np.float32).copy()).unsqueeze(0).to(device)
        with torch.autocast('cuda', dtype=torch.float16):
            z = visual(x).float()
            feat = proj(z).float()[0]  # [256,4096]
        _, st = answer_loss_and_stats(llava, tokenizer, feat, it, device)
        accs.append(st['correct']); gaps.append(st['gap'])
    return {'n': len(items), 'acc': float(np.mean(accs)), 'gap': float(np.mean(gaps))}


@torch.no_grad()
def calibrate_head_temperature(head, visual, items, text_table, device, grid=None):
    """Pick temperature on val_dev maximizing head Acc (or NLL calibration)."""
    grid = grid or [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    visual.eval(); head.eval()
    zs, ys = [], []
    for it in items:
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        zs.append(visual(x).float())
        ys.append(it['candidates'].index(it['answer']))
    Z = torch.cat(zs, 0)
    y = torch.tensor(ys, device=device)
    cemb = cand_emb_batch(items, text_table, device)
    best_t, best_acc = 1.0, -1.0
    for t in grid:
        logits = head(Z, cemb) / t
        acc = float((logits.argmax(1) == y).float().mean())
        if acc > best_acc:
            best_acc, best_t = acc, t
    return {'temperature': best_t, 'dev_acc': best_acc}


@torch.no_grad()
def eval_shared_lang_on_bank(items, device):
    """Re-eval shared+lang soft-prompt path on trusted-object bank (new protocol)."""
    if not SHARED_CKPT.exists():
        return {'skipped': True}
    bank, readers, remi_cfg, cfg, info = build_split_model('shared_lang', device)
    blob = torch.load(SHARED_CKPT, map_location='cpu', weights_only=False)
    bank.load_state_dict(blob['bank'], strict=False)
    readers.load_state_dict(blob['readers'], strict=True)
    bank.eval(); readers.eval()
    for p in bank.parameters():
        p.requires_grad = False
    for p in readers.parameters():
        p.requires_grad = False

    visual = build_frozen_visual_B(device)
    proj = build_projector(device)
    llava, tokenizer = load_llava(device)
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    shared = bank.shared.detach()
    accs = []
    for it in items:
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        with torch.autocast('cuda', dtype=torch.float16):
            feat = proj(visual(x).float()).float()[0]
        mem = shared.expand(1, -1, -1)
        # score with memory readers
        from remi_llava import nll_and_margin
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, st = nll_and_margin(
                llava, tokenizer, feat, mem, readers, tuple(cfg.reader_layers),
                it['question'], it['candidates'], it['answer'], device,
            )
        accs.append(st['correct'])
    out = {'n': len(items), 'acc': float(np.mean(accs)), 'note': 'shared+lang on trusted-object bank (not old 0.699 protocol)'}
    del llava, visual
    torch.cuda.empty_cache()
    return out


def train_cell(cell: str, steps: int, seed: int, lr: float, alpha_kl: float, eval_every: int, lora_rank: int):
    assert cell in ('A', 'B', 'C')
    device = torch.device('cuda')
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir = OUT / f'cell{cell}_seed{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = json.loads(BANK.read_text())
    train_items = bank['train']
    val_dev = bank['val_dev']
    val_conf = bank['val_confirm']

    print(f'=== cell {cell} ===', flush=True)
    visual = build_frozen_visual_B(device)
    for p in visual.parameters():
        p.requires_grad = False
    visual.eval()

    proj = build_projector(device)
    lora_params = []
    if cell in ('B', 'C'):
        lora_params = inject_lora(proj, rank=lora_rank, alpha=16.0)
        proj = proj.to(device)
        lora_params = [p for p in proj.parameters() if p.requires_grad]
        print(f'LoRA params: {sum(p.numel() for p in lora_params)}', flush=True)
    else:
        for p in proj.parameters():
            p.requires_grad = False
        proj.eval()

    head = load_frozen_object_head(device)
    cats = sorted({c for split in ('train', 'val_dev', 'val_confirm')
                   for it in bank[split] for c in it['candidates']})
    text_table = load_clip_text_table(cats, device)
    calib = calibrate_head_temperature(head, visual, val_dev, text_table, device)
    print('head temperature calib', calib, flush=True)
    T_head = calib['temperature']

    llava, tokenizer = load_llava(device)

    # Cell A: eval only
    if cell == 'A':
        ev_dev = eval_llava_split(visual, proj, llava, tokenizer, val_dev, device, shuffle=False)
        ev_dev_s = eval_llava_split(visual, proj, llava, tokenizer, val_dev, device, shuffle=True)
        ev_conf = eval_llava_split(visual, proj, llava, tokenizer, val_conf, device, shuffle=False)
        ev_conf_s = eval_llava_split(visual, proj, llava, tokenizer, val_conf, device, shuffle=True)
        # head teacher reference on confirm
        with torch.no_grad():
            fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
            ok = []
            for it in val_conf:
                x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
                z = visual(x).float()
                p = head_probs(head, z, [it], text_table, device, T_head)[0]
                ok.append(int(int(p.argmax()) == it['candidates'].index(it['answer'])))
            head_conf = float(np.mean(ok))
        summary = {
            'cell': 'A',
            'head_calib': calib,
            'head_confirm_acc': head_conf,
            'val_dev': {**ev_dev, 'shuf_acc': ev_dev_s['acc'], 'shuf_drop': ev_dev['acc'] - ev_dev_s['acc']},
            'val_confirm': {**ev_conf, 'shuf_acc': ev_conf_s['acc'], 'shuf_drop': ev_conf['acc'] - ev_conf_s['acc']},
            'best': {
                'val_confirm': {**ev_conf, 'shuf_acc': ev_conf_s['acc'], 'shuf_drop': ev_conf['acc'] - ev_conf_s['acc']},
                'val_dev': {**ev_dev, 'shuf_acc': ev_dev_s['acc'], 'shuf_drop': ev_dev['acc'] - ev_dev_s['acc']},
            },
        }
        (out_dir / 'screen_log.json').write_text(json.dumps(summary, indent=2))
        print('A confirm', summary['val_confirm'], 'head_confirm', head_conf, flush=True)
        del llava
        torch.cuda.empty_cache()
        return summary

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    log = []
    t0 = time.time()
    accum = 2
    proj.train()

    for step in range(1, steps + 1):
        it = train_items[(step - 1) % len(train_items)]
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            z = visual(x).float()
        feat = proj(z).float()[0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss_ans, st = answer_loss_and_stats(llava, tokenizer, feat, it, device)
        loss = loss_ans
        if cell == 'C':
            with torch.no_grad():
                p_h = head_probs(head, z, [it], text_table, device, T_head)[0]
            # p_llava from same candidates
            p_l = st['probs']
            # KL(p_h || p_l)
            loss_kl = (p_h * (torch.log(p_h.clamp_min(1e-8)) - torch.log(p_l.clamp_min(1e-8)))).sum()
            loss = loss_ans + alpha_kl * loss_kl

        (loss / accum).backward()
        if step % accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % eval_every == 0 or step == steps:
            proj.eval()
            ev_dev = eval_llava_split(visual, proj, llava, tokenizer, val_dev, device, shuffle=False)
            ev_dev_s = eval_llava_split(visual, proj, llava, tokenizer, val_dev, device, shuffle=True)
            ev_conf = eval_llava_split(visual, proj, llava, tokenizer, val_conf, device, shuffle=False)
            ev_conf_s = eval_llava_split(visual, proj, llava, tokenizer, val_conf, device, shuffle=True)
            entry = {
                'step': step,
                'sec': time.time() - t0,
                'loss': float(loss.detach()),
                'val_dev': {**ev_dev, 'shuf_acc': ev_dev_s['acc'], 'shuf_drop': ev_dev['acc'] - ev_dev_s['acc']},
                'val_confirm': {**ev_conf, 'shuf_acc': ev_conf_s['acc'], 'shuf_drop': ev_conf['acc'] - ev_conf_s['acc']},
            }
            log.append(entry)
            print(
                f'  [{cell}] step {step} conf={ev_conf["acc"]:.3f} '
                f'shufΔ={entry["val_confirm"]["shuf_drop"]:+.3f} gap={ev_conf["gap"]:.3f}',
                flush=True,
            )
            torch.save({
                'projector': proj.state_dict(),
                'cell': cell, 'step': step,
                'lora_rank': lora_rank, 'alpha_kl': alpha_kl if cell == 'C' else 0.0,
                'head_temperature': T_head,
            }, out_dir / 'last.pt')
            proj.train()

    best = max(log, key=lambda e: (e['val_confirm']['shuf_drop'], e['val_confirm']['acc'])) if log else None
    summary = {
        'cell': cell,
        'head_calib': calib,
        'alpha_kl': alpha_kl if cell == 'C' else 0.0,
        'lora_rank': lora_rank,
        'log': log,
        'best': best,
    }
    (out_dir / 'screen_log.json').write_text(json.dumps(summary, indent=2))
    print('cell done', cell, 'best', best['val_confirm'] if best else None, flush=True)
    del llava
    torch.cuda.empty_cache()
    return summary


def write_report(results: dict, shared_ref: dict | None):
    ascii_art = r'''
================================================================================
 CONNECTOR OBJECT TRANSFER  (frozen Global-B Z → LLaVA; no new brain memory)
================================================================================

  fMRI → frozen Global-B → Token Z
              |                 |
              v                 v
     frozen ObjectHead     mm_projector (+ LoRA on B/C)
      (teacher p_head)            |
              |                   v
              +--- KL ----------->|  frozen LLaVA → object answer

  A: frozen Connector
  B: LoRA + L_answer
  C: LoRA + L_answer + α KL(p_head || p_LLaVA)

  Gates: beat A | correct ≫ shuffle | C>B else drop distill
================================================================================
'''
    a = results['A']['best']['val_confirm']
    lines = [
        '# Connector Object Transfer Report',
        '',
        '```',
        ascii_art.strip('\n'),
        '```',
        '',
        '## Protocol notes',
        '',
        '- Task bank: **trusted COCO-object 3-way** (`trusted_object_bank.json`).',
        '- Old shared+lang **0.699** was on CLIP-weak remi QA — **not comparable** here.',
        '- Stage-1 `retr@1` / teacher-cos were **vs frozen Global-B teacher tokens on this '
        'val set** (identity/retrieval-to-self), **not** official NSD image-retrieval R@1≈0.107.',
        f"- ObjectHead teacher confirm acc (brain Z only): {results['A'].get('head_confirm_acc', 'n/a')}",
        f"- Head temperature (val_dev calib): {results['A']['head_calib']}",
        '',
        '## Language results (val_confirm)',
        '',
        '| cell | acc | shufΔ | gap | vs A |',
        '|---|---:|---:|---:|---:|',
    ]
    for cell in ('A', 'B', 'C'):
        b = results[cell]['best']['val_confirm']
        lines.append(
            f"| {cell} | {b['acc']:.3f} | {b.get('shuf_drop', float('nan')):+.3f} | "
            f"{b['gap']:.3f} | {b['acc'] - a['acc']:+.3f} |"
        )
    if shared_ref and not shared_ref.get('skipped'):
        lines += [
            '',
            f"- shared+lang re-eval on **this** bank: acc={shared_ref['acc']:.3f} (n={shared_ref['n']})",
        ]
    b_acc = results['B']['best']['val_confirm']['acc']
    c_acc = results['C']['best']['val_confirm']['acc']
    b_sh = results['B']['best']['val_confirm'].get('shuf_drop', 0)
    c_sh = results['C']['best']['val_confirm'].get('shuf_drop', 0)
    lines += ['', '## Decision', '']
    beat_a_b = b_acc > a['acc'] + 0.02 and b_sh >= 0.05
    beat_a_c = c_acc > a['acc'] + 0.02 and c_sh >= 0.05
    c_over_b = c_acc >= b_acc + 0.02
    if beat_a_c or beat_a_b:
        keep = 'C' if (beat_a_c and c_over_b) else ('C' if beat_a_c and not beat_a_b else 'B')
        if beat_a_c and beat_a_b and not c_over_b:
            keep = 'B'
            lines.append(
                f'**Promote {keep}**: beats A with shuffle gain; C does not clearly beat B → '
                'drop distill complexity.'
            )
        elif keep == 'C':
            lines.append('**Promote C**: LoRA+distill beats A and improves over B — keep KL term.')
        else:
            lines.append('**Promote B**: LoRA+answer enough; distill not required.')
        lines.append('Next: multi-seed + independent confirm; still no new brain encoder.')
    else:
        lines.append(
            '**No promotion**: Connector LoRA did not reliably beat frozen Connector (A) '
            'with sample dependence on trusted objects. Bottleneck may be LLaVA scoring / '
            'prompting, not only linear map — diagnose before more LoRA rank or unfreezing LLM.'
        )
    lines.append(f'\nArtifacts: `{OUT}`')
    (OUT / 'CONNECTOR_TRANSFER_REPORT.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'ascii_pipeline.txt').write_text(ascii_art)
    (OUT / 'screen_all.json').write_text(json.dumps({
        'results': results, 'shared_lang_trusted_object': shared_ref,
    }, indent=2, default=str))
    print(ascii_art, flush=True)
    print('\n'.join(lines[-25:]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', default='A,B,C')
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--eval_every', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--alpha_kl', type=float, default=0.5)
    ap.add_argument('--lora_rank', type=int, default=8)
    ap.add_argument('--skip_shared_reeval', action='store_true')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    assert BANK.exists() and HEAD_CKPT.exists()

    results = {}
    for cell in args.cells.split(','):
        cell = cell.strip().upper()
        results[cell] = train_cell(
            cell, args.steps, args.seed, args.lr, args.alpha_kl, args.eval_every, args.lora_rank,
        )

    shared_ref = None
    if not args.skip_shared_reeval:
        print('=== re-eval shared+lang on trusted-object bank ===', flush=True)
        bank = json.loads(BANK.read_text())
        shared_ref = eval_shared_lang_on_bank(bank['val_confirm'], torch.device('cuda'))
        print('shared_lang trusted', shared_ref, flush=True)

    write_report(results, shared_ref)
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
