#!/usr/bin/env python3
"""Small encoder-adapt screen: V1 vs E / ES / ESG (no image generation).

Freeze: Stable-C, Δopen, LLaVA, ObjectHead teacher.
Train: rear LoRA (+ spatial/geom); ObjectHead readout losses only (no LLaVA backprop).
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
from mainpath_semantic_stage1 import (  # noqa: E402
    ObjectHead, load_clip_text_table, batch_cand_embs, ans_idx,
)
from grouping import load_stream_partition  # noqa: E402
from encoder_adapt_model import AdaptedEncoder  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    load_open_fixed_connector, SUBJECT_PROMPT, LIST_PROMPT,
    generate_text, parse_object_list, clean_text,
)
from remi_llava import load_llava  # noqa: E402
from connector_object_transfer import answer_loss_and_stats  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
GEOM = ROOT / 'refiner_pilot/geometry_s1.npz'
SCENE_BANK = ROOT / 'refiner_pilot/runs/method_v1/scene_desc_bank.json'
HEAD_CKPT = ROOT / 'refiner_pilot/runs/method_v1/checkpoints/object_head_v0.pt'
DEV80 = ROOT / 'refiner_pilot/runs/e2e_scene_image/dev80_items.json'
METHOD = ROOT / 'refiner_pilot/runs/method_v1'
OUT = ROOT / 'refiner_pilot/runs/encoder_adapt'


def lock_rollback():
    OUT.mkdir(parents=True, exist_ok=True)
    rb = OUT / 'rollback_v1'
    rb.mkdir(exist_ok=True)
    for name in ('stable_c_v0.pt', 'open_fixed_v0.pt', 'object_head_v0.pt'):
        src = METHOD / 'checkpoints' / name
        dst = rb / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    scene = METHOD / 'scene_desc_wp2' / 'last.pt'
    if scene.exists():
        shutil.copy2(scene, rb / 'scene_open_last.pt')
    meta = {
        'visual': 'Global B_seed3 via build_frozen_visual_B',
        'connector': 'stable_c_v0 + scene_desc_wp2/last (Δopen)',
        'object_head': 'object_head_v0',
        'bank': str(SCENE_BANK),
        'dev80': str(DEV80),
        'note': 'Frozen language interface for encoder screen; no test982 tuning.',
    }
    (rb / 'ROLLBACK_META.json').write_text(json.dumps(meta, indent=2))
    return rb


def load_protocol():
    bank = json.loads(SCENE_BANK.read_text())
    train = list(bank['train'])  # 967 trusted; document as available ≤1000
    if DEV80.exists():
        dev = json.loads(DEV80.read_text())
    else:
        # fallback: first 80 val_confirm
        dev = bank['val_confirm'][:80]
    # attach scene fields if missing
    by_row = {it['cache_row']: it for it in bank['train'] + bank['val_dev'] + bank['val_confirm']}
    dev_full = []
    for it in dev:
        base = by_row.get(it['cache_row'], it)
        merged = {**base, **it}
        dev_full.append(merged)
    return train, dev_full, bank


def build_student(mode: str, device, allow_residual=True, lora_rank=4) -> AdaptedEncoder:
    base = build_frozen_visual_B(device)
    # deepcopy so variants don't share
    base = copy.deepcopy(base).to(device)
    xyz = np.load(GEOM)['xyz']
    region_ids, _ = load_stream_partition(xyz)
    return AdaptedEncoder(
        base, mode=mode, xyz=xyz, region_ids=region_ids,
        lora_rank=lora_rank, allow_residual_update=allow_residual,
    ).to(device)


def load_frozen_head(device):
    head = ObjectHead().to(device)
    blob = torch.load(HEAD_CKPT, map_location='cpu', weights_only=False)
    head.load_state_dict(blob['head'])
    head.eval()
    for p in head.parameters():
        p.requires_grad = False
    return head


def load_v1_encoder(device):
    enc = build_frozen_visual_B(device)
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()
    return enc


@torch.no_grad()
def token_drift(student_z, teacher_z):
    s = F.normalize(student_z.float().mean(1), dim=-1)
    t = F.normalize(teacher_z.float().mean(1), dim=-1)
    cos = (s * t).sum(-1).mean().item()
    # relative norm
    rn = (student_z.float().norm(dim=-1).mean() / teacher_z.float().norm(dim=-1).mean().clamp_min(1e-6)).item()
    return {'cos_to_v1': cos, 'rel_norm': rn, 'drift_1_minus_cos': 1.0 - cos}


def retrieval_batch_loss(z_s, z_tgt):
    """InfoNCE student pooled ↔ CLIP/target pooled (batch)."""
    s = F.normalize(z_s.float().mean(1), dim=-1)
    t = F.normalize(z_tgt.float().mean(1), dim=-1)
    logits = s @ t.T / 0.07
    y = torch.arange(s.size(0), device=s.device)
    return F.cross_entropy(logits, y)


@torch.no_grad()
def eval_cheap(enc, v1, head, text_table, items, device, targets, fmri):
    enc.eval()
    rows = [it['cache_row'] for it in items]
    x = torch.from_numpy(np.asarray(fmri[rows], dtype=np.float32).copy()).to(device)
    z = enc(x)
    zt = v1(x)
    cemb = batch_cand_embs(items, text_table, device)
    y = ans_idx(items).to(device)
    logits = head(z, cemb)
    acc = float((logits.argmax(1) == y).float().mean())
    # shuffle brain
    perm = torch.randperm(x.size(0), device=device)
    z_sh = enc(x[perm])
    acc_sh = float((head(z_sh, cemb).argmax(1) == y).float().mean())
    # retrieval Acc@1 vs target gallery (same items)
    tgt = torch.from_numpy(np.asarray(targets[rows], dtype=np.float32).copy()).to(device)
    s = F.normalize(z.float().mean(1), dim=-1)
    t = F.normalize(tgt.float().mean(1), dim=-1)
    pred = (s @ t.T).argmax(1)
    retr = float((pred == torch.arange(len(items), device=device)).float().mean())
    drift = token_drift(z, zt)
    return {
        'head_acc': acc,
        'head_shuf_acc': acc_sh,
        'head_shuf_drop': acc - acc_sh,
        'retr_acc1_vs_target': retr,
        **drift,
        'n': len(items),
    }


def impl_checks(device, train_items, text_table, head, fmri, targets):
    print('=== implementation checks (16 images) ===', flush=True)
    v1 = load_v1_encoder(device)
    batch = train_items[:16]
    x = torch.from_numpy(np.asarray(fmri[[it['cache_row'] for it in batch]], dtype=np.float32).copy()).to(device)
    with torch.no_grad():
        z_v1 = v1(x)

    report = {}
    for mode in ('E', 'ES', 'ESG'):
        enc = build_student(mode, device)
        enc.eval()
        with torch.no_grad():
            z0 = enc(x)
            diff = (z0 - z_v1).abs().max().item()
        # geom reconstruct
        geom_err = None
        if mode == 'ESG':
            slots, teach, delta = enc.tokenize(x)
            geom_err = enc.geom.reconstruct_check(delta, teach)
        # grads
        enc.train()
        z = enc(x)
        cemb = batch_cand_embs(batch, text_table, device)
        y = ans_idx(batch).to(device)
        loss = F.cross_entropy(head(z, cemb), y)
        loss.backward()
        grad_hits = {
            'lora': any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.lora_params),
            'spatial': (enc.spatial is not None) and any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in enc.spatial.parameters()
            ),
            'geom': (enc.geom is not None) and any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in enc.geom.parameters()
            ),
            'residual': any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in enc.base.tokenizer.region.parameters() if p.requires_grad
            ),
        }
        # tiny fit
        opt = torch.optim.AdamW(enc.trainable_param_groups(1e-4, 1e-5))
        losses = []
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(enc(x), cemb), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        report[mode] = {
            'identity_max_diff': diff,
            'identity_ok': diff < 1e-4,
            'geom_recon_err': geom_err,
            'grad_hits': grad_hits,
            'fit_start': losses[0],
            'fit_end': losses[-1],
            'fit_drop': losses[0] - losses[-1],
            'params': enc.count_trainable(),
        }
        print(mode, report[mode], flush=True)
        del enc
        torch.cuda.empty_cache()

    # region/coord alignment sanity
    xyz = np.load(GEOM)['xyz']
    rid, meta = load_stream_partition(xyz)
    report['alignment'] = {
        'n_voxels': int(xyz.shape[0]),
        'n_regions': int(rid.max()) + 1,
        'region_meta': meta.get('scheme'),
        'counts_sum': int(np.bincount(rid).sum()),
        'ok': int(np.bincount(rid).sum()) == xyz.shape[0],
    }
    (OUT / 'impl_checks.json').write_text(json.dumps(report, indent=2))
    assert report['alignment']['ok']
    for mode in ('E', 'ES', 'ESG'):
        assert report[mode]['identity_ok'], f'{mode} identity fail {report[mode]["identity_max_diff"]}'
        assert report[mode]['fit_drop'] > 0, f'{mode} no fit'
    print('impl checks PASSED', flush=True)
    return report


def train_mode(mode, train_items, dev_items, text_table, head, v1, device, steps, eval_every, alpha, beta):
    out_dir = OUT / f'{mode}_seed0'
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = build_student(mode, device)
    print(f'=== train {mode} params={enc.count_trainable()} ===', flush=True)
    opt = torch.optim.AdamW(enc.trainable_param_groups(1e-4, 1e-5), weight_decay=0.01)
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    targets = np.load(CACHE / 'target.npy', mmap_mode='r')
    log = []
    t0 = time.time()
    enc.train()

    for step in range(1, steps + 1):
        batch = [train_items[i] for i in np.random.choice(len(train_items), size=8, replace=False)]
        rows = [it['cache_row'] for it in batch]
        x = torch.from_numpy(np.asarray(fmri[rows], dtype=np.float32).copy()).to(device)
        tgt = torch.from_numpy(np.asarray(targets[rows], dtype=np.float32).copy()).to(device)
        cemb = batch_cand_embs(batch, text_table, device)
        y = ans_idx(batch).to(device)

        z = enc(x)
        loss_obj = F.cross_entropy(head(z, cemb), y)
        loss_retr = retrieval_batch_loss(z, tgt)
        with torch.no_grad():
            z_v1 = v1(x)
        zs = F.normalize(z.float().mean(1), dim=-1)
        zt = F.normalize(z_v1.float().mean(1), dim=-1)
        loss_pres = (1.0 - (zs * zt).sum(-1)).mean()
        loss = loss_obj + alpha * loss_retr + beta * loss_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % eval_every == 0 or step == steps:
            metrics = eval_cheap(enc, v1, head, text_table, dev_items, device, targets, fmri)
            metrics.update({
                'step': step, 'sec': time.time() - t0,
                'loss': float(loss.detach()),
                'loss_obj': float(loss_obj.detach()),
            })
            log.append(metrics)
            print(
                f'  [{mode}] s{step} head={metrics["head_acc"]:.3f} '
                f'shufΔ={metrics["head_shuf_drop"]:+.3f} retr={metrics["retr_acc1_vs_target"]:.3f} '
                f'drift={metrics["drift_1_minus_cos"]:.4f}',
                flush=True,
            )
            torch.save({'encoder': enc.state_dict(), 'mode': mode, 'step': step}, out_dir / 'last.pt')
            enc.train()

    # pick best by head_acc then shuf_drop then retr
    best = max(log, key=lambda e: (e['head_acc'], e['head_shuf_drop'], e['retr_acc1_vs_target']))
    # reload best step weights if needed — we only kept last; use last if best is last else keep last
    # For simplicity evaluate language on last (final) checkpoint; also store best metrics
    (out_dir / 'train_log.json').write_text(json.dumps({'log': log, 'best': best, 'final': log[-1]}, indent=2))
    return enc, log, best, log[-1]


@torch.no_grad()
def eval_language(enc, connector, llava, tokenizer, items, device, fmri):
    enc.eval()
    mcq, subj, f1s = [], [], []
    off = max(1, len(items) // 2)
    mcq_sh = []
    for i, it in enumerate(items):
        x = torch.from_numpy(np.asarray(fmri[it['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = enc(x).float()
        feat = connector(z).float()[0]
        _, st = answer_loss_and_stats(llava, tokenizer, feat, it, device)
        mcq.append(st['correct'])
        pred_s = generate_text(llava, tokenizer, feat, SUBJECT_PROMPT, device, max_new=8).lower()
        gold_s = it['answer'].lower()
        subj.append(int(gold_s in pred_s or pred_s in gold_s))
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
        # shuffle
        j = (i + off) % len(items)
        x2 = torch.from_numpy(np.asarray(fmri[items[j]['cache_row']], dtype=np.float32).copy()).unsqueeze(0).to(device)
        feat2 = connector(enc(x2).float()).float()[0]
        _, st2 = answer_loss_and_stats(llava, tokenizer, feat2, it, device)
        mcq_sh.append(st2['correct'])
    return {
        'mcq': float(np.mean(mcq)),
        'open_subject': float(np.mean(subj)),
        'list_f1': float(np.mean(f1s)),
        'mcq_shuf_drop': float(np.mean(mcq) - np.mean(mcq_sh)),
        'n': len(items),
    }


@torch.no_grad()
def esg_interventions(enc, head, text_table, items, device, fmri):
    enc.eval()
    rows = [it['cache_row'] for it in items]
    x = torch.from_numpy(np.asarray(fmri[rows], dtype=np.float32).copy()).to(device)
    cemb = batch_cand_embs(items, text_table, device)
    y = ans_idx(items).to(device)
    base = float((head(enc(x), cemb).argmax(1) == y).float().mean())
    # shuffle region ids
    acc_sh_r = []
    for _ in range(3):
        z = enc(x, shuffle_regions=True)
        acc_sh_r.append(float((head(z, cemb).argmax(1) == y).float().mean()))
    # geom → 1
    z1 = enc(x, force_geom_one=True)
    acc_g1 = float((head(z1, cemb).argmax(1) == y).float().mean())
    return {
        'head_acc': base,
        'region_shuffle_acc_mean': float(np.mean(acc_sh_r)),
        'region_shuffle_drop': base - float(np.mean(acc_sh_r)),
        'geom_one_acc': acc_g1,
        'geom_one_drop': base - acc_g1,
        'gamma_r': float(enc.geom.gamma_r.detach()) if enc.geom else None,
        'gamma_t': float(enc.geom.gamma_t.detach()) if enc.geom else None,
    }


def decide(table: dict) -> str:
    v1, e, es, esg = table['V1'], table['E'], table['ES'], table['ESG']
    def lang(r):
        return (r.get('mcq', 0), r.get('open_subject', 0), r.get('list_f1', 0))
    # language primary
    if lang(esg) > lang(es) and lang(esg) > lang(e) and esg['mcq'] >= v1['mcq'] - 0.02:
        return 'ESG best on language with V1 ability kept → keep full V2; scale up + image later.'
    if abs(es.get('mcq', 0) - esg.get('mcq', 0)) <= 0.01 and lang(es) >= lang(e) and es['mcq'] >= v1['mcq'] - 0.02:
        return 'ES≈ESG and both beat E → keep spatial/Region; drop geometry if no extra language gain.'
    if abs(e.get('mcq', 0) - esg.get('mcq', 0)) <= 0.015 and e['mcq'] >= v1['mcq'] - 0.02:
        return 'E ≈ full V2 → prefer light rear LoRA; do not claim spatial/geometry contribution.'
    if e.get('head_acc', 0) > v1.get('head_acc', 0) + 0.02 and e.get('mcq', 0) < v1.get('mcq', 0) - 0.02:
        return 'Head↑ language↓ → keep candidate; add low-LR Connector adapt round.'
    if max(e['mcq'], es['mcq'], esg['mcq']) < v1['mcq'] - 0.02:
        return 'All three below V1 on language → rollback V1; do not stack more layers.'
    return 'Mixed; inspect table — default rollback V1 unless one variant clearly dominates language.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--eval_every', type=int, default=100)
    ap.add_argument('--alpha', type=float, default=0.2)
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip_impl', action='store_true')
    ap.add_argument('--modes', type=str, default='E,ES,ESG')
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    rb = lock_rollback()
    train_items, dev_items, bank = load_protocol()
    print(f'train n={len(train_items)} (trusted available); dev80 n={len(dev_items)}', flush=True)
    (OUT / 'protocol.json').write_text(json.dumps({
        'train_n': len(train_items),
        'dev_n': len(dev_items),
        'dev_tag': 'development (dev80); not independent confirm',
        'steps': args.steps,
        'alpha_retr': args.alpha,
        'beta_preserve': args.beta,
        'rollback': str(rb),
    }, indent=2))

    cats = sorted({c for split in ('train', 'val_dev', 'val_confirm')
                   for it in bank[split] for c in it['candidates']})
    text_table = load_clip_text_table(cats, device)
    head = load_frozen_head(device)
    v1 = load_v1_encoder(device)
    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    targets = np.load(CACHE / 'target.npy', mmap_mode='r')

    if not args.skip_impl:
        impl_checks(device, train_items, text_table, head, fmri, targets)

    # V1 baseline cheap + will language later
    v1_cheap = eval_cheap(v1, v1, head, text_table, dev_items, device, targets, fmri)
    print('V1 cheap', v1_cheap, flush=True)

    results = {'V1': {**v1_cheap}}
    encoders = {'V1': v1}

    for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
        enc, log, best, final = train_mode(
            mode, train_items, dev_items, text_table, head, v1, device,
            args.steps, args.eval_every, args.alpha, args.beta,
        )
        results[mode] = {**final, 'best_cheap': best}
        encoders[mode] = enc
        if mode == 'ESG':
            results['ESG']['interventions'] = esg_interventions(
                enc, head, text_table, dev_items, device, fmri,
            )
            print('ESG interventions', results['ESG']['interventions'], flush=True)

    # Language interface (frozen)
    print('=== frozen language interface on dev80 ===', flush=True)
    scene_ckpt = rb / 'scene_open_last.pt'
    if not scene_ckpt.exists():
        scene_ckpt = METHOD / 'scene_desc_wp2' / 'last.pt'
    connector, _ = load_open_fixed_connector(device, ckpt=scene_ckpt)
    llava, tokenizer = load_llava(device)
    for name, enc in encoders.items():
        lang = eval_language(enc, connector, llava, tokenizer, dev_items, device, fmri)
        results[name].update({f'lang_{k}': v for k, v in lang.items()})
        # flatten key names expected in table
        results[name]['mcq'] = lang['mcq']
        results[name]['open_subject'] = lang['open_subject']
        results[name]['list_f1'] = lang['list_f1']
        results[name]['shuffleΔ'] = lang['mcq_shuf_drop']
        print(name, lang, flush=True)

    # decision table
    lines = [
        'version | Head acc | MCQ | open主体 | 列表F1 | shuffleΔ | 检索 | Token漂移',
    ]
    for k in ('V1', 'E', 'ES', 'ESG'):
        r = results[k]
        lines.append(
            f"{k} | {r.get('head_acc', float('nan')):.3f} | {r.get('mcq', float('nan')):.3f} | "
            f"{r.get('open_subject', float('nan')):.3f} | {r.get('list_f1', float('nan')):.3f} | "
            f"{r.get('shuffleΔ', float('nan')):+.3f} | {r.get('retr_acc1_vs_target', float('nan')):.3f} | "
            f"{r.get('drift_1_minus_cos', 0.0):.4f}"
        )
    decision = decide(results)
    lines += ['', 'DECISION: ' + decision]
    table_txt = '\n'.join(lines)
    (OUT / 'SCREEN_TABLE.txt').write_text(table_txt + '\n')
    (OUT / 'screen_all.json').write_text(json.dumps(results, indent=2, default=str))
    print('\n' + table_txt, flush=True)
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
