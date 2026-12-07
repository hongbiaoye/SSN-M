#!/usr/bin/env python3
"""V2-ES@200 single-checkpoint full eval on official NSD S1 test982.

Inference only. No training / no hyperparam search / no best-of-N.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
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
sys.path.insert(0, str(ROOT / 'VINDEX_Spatial_SNN_Refiner_v1/vindex_spatial_snn_refiner'))

from remi_model import build_frozen_visual_B  # noqa: E402
from remi_llava import load_llava, multimodal_prefix, build_qa_prompt  # noqa: E402
from remi_llava import length_norm_logprob, NullReaders, forward_logits_with_memory  # noqa: E402
from grouping import load_stream_partition  # noqa: E402
from encoder_open_align import OpenAlignEncoder  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    load_open_fixed_connector, SUBJECT_PROMPT, LIST_PROMPT, CAPTION_PROMPT,
    generate_text, parse_object_list, clean_text, format_objects_scene,
    PROMPT_PREFIX, PROMPT_SUFFIX, NEG_PROMPT, gen_prompt_from_bundle,
)
from connector_object_transfer import answer_loss_and_stats  # noqa: E402
from trusted_object_semantics import (  # noqa: E402
    load_stim_map, load_coco_captions_for, mention_in_captions, load_coco_image_categories,
)
import copy

OUT = ROOT / 'refiner_pilot/runs/v2_es_full'
TEST = ROOT / 'refiner_pilot/cache_s1_test'
GEOM = ROOT / 'refiner_pilot/geometry_s1.npz'
ES200 = ROOT / 'refiner_pilot/runs/encoder_open_align/ES_seed0/step200.pt'
SCENE_OPEN = ROOT / 'refiner_pilot/runs/method_v1/scene_desc_wp2/last.pt'
CAP_REFS = ROOT / 'BrainHub/data/caption/fmri_cococap.json'
BBOX = ROOT / 'BrainHub/data/bbox/coco_bbox_categorized.json'
IMG_DIR = ROOT / 'BrainHub/data/caption/test_images'

COCO80 = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]


def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class Progress:
    def __init__(self, path: Path):
        self.path = path
        self.data = {
            'status': 'starting', 'stage': 'init', 'percent': 0.0,
            'done': 0, 'total': 982, 'eta': '—', 'message': '',
            'tasks': [], 'log_tail': [], 'updated_at': utcnow(),
            't0': time.time(),
        }

    def log(self, msg: str):
        print(msg, flush=True)
        self.data['log_tail'] = (self.data['log_tail'] + [msg])[-40:]
        self.flush()

    def update(self, **kw):
        self.data.update(kw)
        self.data['updated_at'] = utcnow()
        # ETA
        done = self.data.get('done') or 0
        t0 = self.data.get('t0') or time.time()
        if done > 0:
            rate = (time.time() - t0) / done
            rem = max(0, (self.data['total'] - done) * rate)
            self.data['eta'] = f'{rem/60:.1f} min'
        self.flush()

    def flush(self):
        self.path.write_text(json.dumps(self.data, indent=2))


def load_es_encoder(device):
    base = build_frozen_visual_B(device)
    base = copy.deepcopy(base).to(device)
    xyz = np.load(GEOM)['xyz']
    rid, _ = load_stream_partition(xyz)
    enc = OpenAlignEncoder(base, mode='ES', xyz=xyz, region_ids=rid, lora_rank=4).to(device)
    blob = torch.load(ES200, map_location='cpu', weights_only=False)
    if blob.get('mode') != 'ES' or int(blob.get('step', -1)) != 200:
        raise SystemExit(f'ES@200 mismatch: {blob.get("mode")} step={blob.get("step")}')
    missing, unexpected = enc.load_state_dict(blob['encoder'], strict=False)
    # strict-ish: allow missing only if empty
    if unexpected:
        raise SystemExit(f'unexpected keys: {unexpected[:10]}')
    # spatial must load
    if any('spatial' in k for k in blob['encoder']) is False:
        raise SystemExit('ES checkpoint missing spatial weights')
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc


def build_test_mcq(seed: int = 0):
    """Trusted 3-way MCQ for test982 using same caption-filtered negative rule."""
    rng = np.random.default_rng(seed)
    meta = json.loads((TEST / 'metadata.json').read_text())
    nsd_ids = list(np.load(TEST / 'image_ids.npy'))
    stim = load_stim_map()
    coco_ids = []
    for nid in nsd_ids:
        coco_ids.append(stim[int(nid)][0])
    needed = set(coco_ids)
    cat_areas, _ = load_coco_image_categories(needed)
    caps = load_coco_captions_for(needed)
    items, excluded = [], []
    for i, (nid, cid) in enumerate(zip(nsd_ids, coco_ids)):
        areas = cat_areas.get(int(cid), {})
        if not areas:
            excluded.append({'idx': i, 'nsd_id': int(nid), 'reason': 'no_coco_instances'})
            continue
        # answer = largest area category
        answer = max(areas.items(), key=lambda kv: kv[1])[0]
        present = set(areas)
        cap_list = caps.get(int(cid), [])
        negs = []
        for c in COCO80:
            if c in present:
                continue
            if mention_in_captions(c, cap_list):
                continue
            negs.append(c)
        if len(negs) < 2:
            excluded.append({'idx': i, 'nsd_id': int(nid), 'reason': 'insufficient_negatives', 'n_neg': len(negs)})
            continue
        pick = list(rng.choice(negs, size=2, replace=False))
        cands = pick + [answer]
        rng.shuffle(cands)
        items.append({
            'test_idx': i,
            'nsd_id': int(nid),
            'coco_id': int(cid),
            'image_key': str(i),  # BrainHub caption/bbox keyed by test order 0..981
            'question': 'Which object category is present in this image?',
            'candidates': cands,
            'answer': answer,
            'trusted_objects': sorted(present, key=lambda c: -areas[c])[:6],
            'present_cats': sorted(present),
        })
    return items, excluded, nsd_ids


@torch.no_grad()
def retrieval_r_at_k(pred: torch.Tensor, target: torch.Tensor):
    """Official flat cosine gallery protocol (+ R@10)."""
    p = F.normalize(pred.float().flatten(1), dim=-1)
    t = F.normalize(target.float().flatten(1), dim=-1)
    sim = p @ t.T
    n = sim.size(0)
    ranks = sim.argsort(dim=1, descending=True)
    gt = torch.arange(n)
    def hit(k):
        return float((ranks[:, :k] == gt[:, None]).any(1).float().mean())
    return {
        'R@1': hit(1), 'R@5': hit(5), 'R@10': hit(10),
        'gallery_size': n,
        'similarity': 'cosine on flattened [256*1024] CLIP-aligned tokens vs locked target.npy image tokens',
        'direction': 'brain_pred → image_target gallery (diagonal = correct image)',
    }


def append_jsonl(path: Path, obj: dict):
    with path.open('a') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def load_done_keys(path: Path, key='test_idx'):
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)[key])
    return done


def f1_sets(pred: set, gold: set):
    if not gold and not pred:
        return 1.0, 1.0, 1.0
    if not gold or not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p = tp / len(pred); r = tp / len(gold)
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', type=int, default=0, help='if >0, only first N images then stop after checks')
    ap.add_argument('--skip_gen', action='store_true')
    ap.add_argument('--skip_lang', action='store_true')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    prog = Progress(OUT / 'progress.json')
    prog.update(status='running', stage='load', message='loading checkpoints', percent=1)

    # seeds / config
    resolved = {
        'title': '现有V2-ES@200检查点的单版本、单训练seed全量测试',
        'es_ckpt': str(ES200),
        'connector': str(SCENE_OPEN),
        'note_connector': 'Stable-C embedded + scene Δopen via load_open_fixed_connector (open-align retake stack)',
        'generator': {
            'model': 'stabilityai/sd-turbo',
            'steps': 4, 'guidance_scale': 0.0, 'size': 512,
            'seed': 0, 'negative_prompt': NEG_PROMPT,
            'prompt_prefix': PROMPT_PREFIX, 'prompt_suffix': PROMPT_SUFFIX,
            'condition': 'short scene caption only (V2)',
        },
        'decoding': {'do_sample': False, 'subject_max_new': 8, 'list_max_new': 24, 'caption_max_new': 32},
        'created': utcnow(),
    }
    (OUT / 'resolved_config.json').write_text(json.dumps(resolved, indent=2))

    device = torch.device('cuda')
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    # data
    fmri = np.load(TEST / 'fmri.npy', mmap_mode='r')
    target = np.load(TEST / 'target.npy', mmap_mode='r')
    assert len(fmri) == 982
    mcq_items, excluded, nsd_ids = build_test_mcq(seed=0)
    (OUT / 'test_ids.json').write_text(json.dumps({
        'n': 982, 'nsd_ids': [int(x) for x in nsd_ids],
        'mcq_n': len(mcq_items), 'excluded': excluded,
    }, indent=2))
    # shuffle mapping (derangement)
    perm = np.arange(982)
    # cycle shift — no fixed points
    perm = (perm + 491) % 982
    assert not np.any(perm == np.arange(982))
    (OUT / 'shuffle_mapping.json').write_text(json.dumps({'perm': perm.tolist(), 'rule': 'idx -> (idx+491)%982'}, indent=2))
    prog.log(f'test982 ready; MCQ valid={len(mcq_items)} excluded={len(excluded)}')

    # load model stack
    prog.update(stage='load_model', message='load ES@200 + connector + LLaVA')
    enc = load_es_encoder(device)
    connector, used_conn = load_open_fixed_connector(device, ckpt=SCENE_OPEN)
    for p in connector.parameters():
        p.requires_grad = False
    connector.eval()
    prog.log(f'connector={used_conn}')
    llava, tokenizer = load_llava(device)

    # smoke shapes
    with torch.inference_mode():
        x0 = torch.from_numpy(np.asarray(fmri[0], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z0 = enc(x0)
        feat0 = connector(z0)
        assert z0.shape[-2:] == (256, 1024), z0.shape
        assert feat0.shape[-1] == 4096, feat0.shape
    prog.log(f'shape ok Z={tuple(z0.shape)} feat={tuple(feat0.shape)}')

    if args.smoke:
        n_run = min(args.smoke, 982)
    else:
        n_run = 982

    # -------- retrieval (full gallery always 982) --------
    prog.update(stage='retrieval', message='encode all test Z for retrieval', percent=3, done=0)
    zs = []
    for s in range(0, 982, 8):
        e = min(982, s + 8)
        x = torch.from_numpy(np.asarray(fmri[s:e], dtype=np.float32).copy()).to(device)
        with torch.inference_mode():
            zs.append(enc(x).float().cpu())
        if e % 80 == 0:
            prog.update(done=e, total=982, message=f'encode {e}/982')
    Z = torch.cat(zs, 0)
    T = torch.from_numpy(np.asarray(target, dtype=np.float32).copy())
    retr = retrieval_r_at_k(Z, T)
    # also R@5 from same + extend topk10 already
    prog.log(f"retrieval flat R@1={retr['R@1']:.4f} R@5={retr['R@5']:.4f} R@10={retr['R@10']:.4f}")
    (OUT / 'retrieval.json').write_text(json.dumps(retr, indent=2))

    # -------- language (+ shuffle) --------
    lang_path = OUT / 'language_predictions.jsonl'
    shuf_path = OUT / 'shuffled_language_predictions.jsonl'
    done_lang = load_done_keys(lang_path)
    bbox = json.loads(BBOX.read_text())
    cap_refs = json.loads(CAP_REFS.read_text())

    # index mcq by test_idx
    mcq_by = {it['test_idx']: it for it in mcq_items}

    if not args.skip_lang:
        prog.update(stage='language', message='language + shuffle', percent=8,
                    tasks=[{'name': 'language', 'done': len(done_lang), 'total': n_run}])
        t_lang0 = time.time()
        for i in range(n_run):
            if i in done_lang:
                continue
            x = torch.from_numpy(np.asarray(fmri[i], dtype=np.float32).copy()).unsqueeze(0).to(device)
            j = int(perm[i])
            x_sh = torch.from_numpy(np.asarray(fmri[j], dtype=np.float32).copy()).unsqueeze(0).to(device)
            with torch.inference_mode():
                feat = connector(enc(x)).float()[0]
                feat_sh = connector(enc(x_sh)).float()[0]
                subject = generate_text(llava, tokenizer, feat, SUBJECT_PROMPT, device, 8)
                obj_list = generate_text(llava, tokenizer, feat, LIST_PROMPT, device, 24)
                caption = generate_text(llava, tokenizer, feat, CAPTION_PROMPT, device, 32)
                subject_sh = generate_text(llava, tokenizer, feat_sh, SUBJECT_PROMPT, device, 8)
                obj_list_sh = generate_text(llava, tokenizer, feat_sh, LIST_PROMPT, device, 24)
                caption_sh = generate_text(llava, tokenizer, feat_sh, CAPTION_PROMPT, device, 32)

            row = {
                'test_idx': i, 'nsd_id': int(nsd_ids[i]), 'image_key': str(i),
                'predicted_subject': clean_text(subject),
                'predicted_objects': clean_text(obj_list),
                'predicted_caption': clean_text(caption),
            }
            row_sh = {
                'test_idx': i, 'nsd_id': int(nsd_ids[i]), 'shuffled_from': j,
                'predicted_subject': clean_text(subject_sh),
                'predicted_objects': clean_text(obj_list_sh),
                'predicted_caption': clean_text(caption_sh),
            }
            if i in mcq_by:
                it = mcq_by[i]
                _, st = answer_loss_and_stats(llava, tokenizer, feat, it, device)
                _, st_sh = answer_loss_and_stats(llava, tokenizer, feat_sh, it, device)
                row['mcq'] = {'candidates': it['candidates'], 'answer': it['answer'], 'correct': st['correct']}
                row_sh['mcq'] = {'correct': st_sh['correct'], 'answer': it['answer']}
                row['trusted_objects'] = it['trusted_objects']
            append_jsonl(lang_path, row)
            append_jsonl(shuf_path, row_sh)

            if (i + 1) == 20:
                dt = time.time() - t_lang0
                eta_all = dt / 20 * n_run
                prog.log(f'first20 language done in {dt:.1f}s; ETA language ~{eta_all/60:.1f} min')
            if (i + 1) % 10 == 0 or i + 1 == n_run:
                pct = 8 + 50 * (i + 1) / n_run
                prog.update(done=i + 1, percent=pct, message=f'language {i+1}/{n_run}',
                            tasks=[{'name': 'language', 'done': i + 1, 'total': n_run},
                                   {'name': 'retrieval', 'done': 982, 'total': 982, 'note': f"R@1={retr['R@1']:.3f}"}])

    # -------- image generation (caption only) --------
    if not args.skip_gen:
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        from diffusers import AutoPipelineForText2Image
        prog.update(stage='generate', message='load SD-Turbo', percent=60)
        # free some VRAM: keep enc/connector/llava? gen needs GPU — unload llava if needed
        del llava
        torch.cuda.empty_cache()
        pipe = AutoPipelineForText2Image.from_pretrained(
            'stabilityai/sd-turbo', torch_dtype=torch.float16, variant='fp16',
        ).to('cuda')
        pipe.set_progress_bar_config(disable=True)

        # captions from language file
        caps = {}
        with lang_path.open() as f:
            for line in f:
                r = json.loads(line)
                caps[r['test_idx']] = r['predicted_caption']

        gen_path = OUT / 'generation_manifest.jsonl'
        done_gen = load_done_keys(gen_path)
        t_g0 = time.time()
        for i in range(n_run):
            if i in done_gen:
                continue
            cap = caps.get(i, '')
            if not cap:
                continue
            prompt = PROMPT_PREFIX + clean_text(cap) + PROMPT_SUFFIX
            out_img = OUT / 'images' / f'{i:04d}_nsd{int(nsd_ids[i])}_s0.png'
            if not out_img.exists():
                g = torch.Generator(device='cuda').manual_seed(0)
                img = pipe(
                    prompt=prompt, negative_prompt=NEG_PROMPT,
                    num_inference_steps=4, guidance_scale=0.0,
                    height=512, width=512, generator=g,
                ).images[0]
                img.save(out_img)
            append_jsonl(gen_path, {
                'test_idx': i, 'nsd_id': int(nsd_ids[i]), 'seed': 0,
                'caption': cap, 'prompt': prompt, 'path': str(out_img),
            })
            if (i + 1) == 20:
                dt = time.time() - t_g0
                prog.log(f'first20 gen in {dt:.1f}s; ETA gen ~{dt/20*n_run/60:.1f} min')
            if (i + 1) % 10 == 0 or i + 1 == n_run:
                prog.update(done=i + 1, percent=60 + 25 * (i + 1) / n_run,
                            message=f'generate {i+1}/{n_run}',
                            tasks=[{'name': 'language', 'done': n_run, 'total': n_run},
                                   {'name': 'generate', 'done': i + 1, 'total': n_run}])
        del pipe
        torch.cuda.empty_cache()

    if args.smoke:
        prog.update(status='smoke_done', stage='smoke', message=f'smoke {n_run} finished — full 982 not run', percent=100)
        prog.log('SMOKE complete; re-run without --smoke for full 982')
        return

    # -------- metrics --------
    prog.update(stage='metrics', message='computing formal metrics', percent=90)
    metrics = compute_all_metrics(OUT, retr, mcq_by, bbox, cap_refs, n_run, nsd_ids, perm)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    write_report(OUT, metrics, resolved)
    prog.update(status='done', stage='done', percent=100, done=982, message='full eval complete',
                tasks=[{'name': 'all', 'done': 982, 'total': 982, 'note': 'complete'}])
    prog.log('DONE full V2-ES@200 test982')
    # print two tables
    print_tables(metrics)


def compute_all_metrics(OUT, retr, mcq_by, bbox, cap_refs, n_run, nsd_ids, perm):
    # load predictions
    lang, shuf = {}, {}
    with (OUT / 'language_predictions.jsonl').open() as f:
        for line in f:
            r = json.loads(line); lang[r['test_idx']] = r
    with (OUT / 'shuffled_language_predictions.jsonl').open() as f:
        for line in f:
            r = json.loads(line); shuf[r['test_idx']] = r

    def lang_block(pred_map, shuffled=False):
        mcq_ok, mcq_person, mcq_non = [], [], []
        subj_ok = []
        list_p, list_r, list_f1 = [], [], []
        list_tp = list_pred = list_gold = 0
        cap_obj_p, cap_obj_r = [], []
        cands_for_coco = {}
        for i, row in pred_map.items():
            if i >= n_run:
                continue
            key = str(i)
            gold_cats = set(c.lower().replace('_', ' ') for c in bbox.get(key, {}).keys())
            # subject
            if i in mcq_by:
                ans = mcq_by[i]['answer'].lower()
                ps = row['predicted_subject'].lower()
                subj_ok.append(int(ans in ps or ps in ans or ps == ans))
                if row.get('mcq'):
                    ok = bool(row['mcq']['correct'])
                    mcq_ok.append(ok)
                    if ans == 'person':
                        mcq_person.append(ok)
                    else:
                        mcq_non.append(ok)
                gold_list = set(c.lower() for c in mcq_by[i]['trusted_objects'])
            else:
                gold_list = set(list(gold_cats)[:6]) if gold_cats else set()
            pred_list = set(parse_object_list(row['predicted_objects']))
            p, r, f1 = f1_sets(pred_list, gold_list)
            list_p.append(p); list_r.append(r); list_f1.append(f1)
            list_tp += len(pred_list & gold_list)
            list_pred += len(pred_list); list_gold += len(gold_list)
            # caption object
            cap = row['predicted_caption'].lower()
            if gold_cats:
                hit = {c for c in gold_cats if c in cap}
                cap_obj_r.append(len(hit) / len(gold_cats))
                # precision approx: hits / mentioned gold (no open FP vocab) — report recall-focused + hit rate
                cap_obj_p.append(len(hit) / max(len(hit), 1) if hit else 0.0)
            cands_for_coco[str(i)] = row['predicted_caption']

        # caption metrics via existing script helpers
        text_metrics = run_caption_metrics(cands_for_coco, cap_refs)

        out = {
            'mcq_acc': float(np.mean(mcq_ok)) if mcq_ok else None,
            'mcq_n': len(mcq_ok),
            'mcq_person_acc': float(np.mean(mcq_person)) if mcq_person else None,
            'mcq_nonperson_acc': float(np.mean(mcq_non)) if mcq_non else None,
            'subject_acc': float(np.mean(subj_ok)) if subj_ok else None,
            'subject_n': len(subj_ok),
            'list_macro_p': float(np.mean(list_p)) if list_p else None,
            'list_macro_r': float(np.mean(list_r)) if list_r else None,
            'list_macro_f1': float(np.mean(list_f1)) if list_f1 else None,
            'list_micro_p': list_tp / max(list_pred, 1),
            'list_micro_r': list_tp / max(list_gold, 1),
            'list_micro_f1': (2 * list_tp / max(list_pred + list_gold, 1)),
            'caption_obj_recall': float(np.mean(cap_obj_r)) if cap_obj_r else None,
            'caption_metrics': text_metrics,
            'n_images_scored': len(pred_map),
        }
        return out

    correct = lang_block(lang, False)
    shuffled = lang_block(shuf, True)
    # deltas
    def delta(a, b, k):
        if a.get(k) is None or b.get(k) is None:
            return None
        return a[k] - b[k]

    language = {
        'correct': correct,
        'shuffled': shuffled,
        'delta_correct_minus_shuf': {
            'mcq_acc': delta(correct, shuffled, 'mcq_acc'),
            'subject_acc': delta(correct, shuffled, 'subject_acc'),
            'list_macro_f1': delta(correct, shuffled, 'list_macro_f1'),
        },
    }

    # image metrics
    image_metrics = eval_images(OUT, lang, bbox, n_run)
    return {
        'retrieval': retr,
        'language': language,
        'image': image_metrics,
        'n_test': 982,
        'n_run': n_run,
    }


def run_caption_metrics(cands: dict, refs: dict):
    """BLEU/METEOR/ROUGE/CIDEr/SPICE via pycocoevalcap; skip if unavailable."""
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.rouge.rouge import Rouge
    except Exception as e:
        return {'error': f'pycocoevalcap missing: {e}'}

    # format gts/res as {id: [str,...]} / {id: [str]}
    gts, res = {}, {}
    for k, cap in cands.items():
        if k not in refs:
            continue
        ref = refs[k]
        if isinstance(ref, str):
            ref = [ref]
        gts[k] = [{'caption': c} for c in ref]
        res[k] = [{'caption': cap}]
    # tokenize
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    tok = PTBTokenizer()
    gts_t = tok.tokenize(gts)
    res_t = tok.tokenize(res)
    out = {}
    bleu, _ = Bleu(4).compute_score(gts_t, res_t)
    out['Bleu_1'], out['Bleu_2'], out['Bleu_3'], out['Bleu_4'] = [float(x) for x in bleu]
    out['ROUGE_L'] = float(Rouge().compute_score(gts_t, res_t)[0])
    out['CIDEr'] = float(Cider().compute_score(gts_t, res_t)[0])
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        out['METEOR'] = float(Meteor().compute_score(gts_t, res_t)[0])
    except Exception as e:
        out['METEOR'] = None
        out['METEOR_note'] = str(e)
    try:
        from pycocoevalcap.spice.spice import Spice
        out['SPICE'] = float(Spice().compute_score(gts_t, res_t)[0])
    except Exception as e:
        out['SPICE'] = None
        out['SPICE_note'] = str(e)
    out['n'] = len(gts_t)
    return out


def eval_images(OUT, lang, bbox, n_run):
    import open_clip
    from PIL import Image
    device = torch.device('cuda')
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer('ViT-B-32')
    vocab = list(COCO80)

    precs, recs, f1s, clips, transfer, transfer_n = [], [], [], [], [], []
    detail = []
    gen_paths = {}
    gp = OUT / 'generation_manifest.jsonl'
    if gp.exists():
        with gp.open() as f:
            for line in f:
                r = json.loads(line)
                gen_paths[r['test_idx']] = Path(r['path'])

    # real images
    for i in range(n_run):
        gpath = gen_paths.get(i)
        if gpath is None or not gpath.exists():
            continue
        key = str(i)
        gold = set(c.lower().replace('_', ' ') for c in bbox.get(key, {}).keys())
        # CLIP detect
        text = tokenizer([f'a photo of a {c}' for c in vocab]).to(device)
        with torch.inference_mode():
            tf = model.encode_text(text)
            tf = tf / tf.norm(dim=-1, keepdim=True)
            img = preprocess(Image.open(gpath).convert('RGB')).unsqueeze(0).to(device)
            imf = model.encode_image(img)
            imf = imf / imf.norm(dim=-1, keepdim=True)
            sims = (imf @ tf.T).squeeze(0)
            probs = torch.softmax(sims * 50, dim=0)
            det = {vocab[j] for j, pr in enumerate(probs.tolist()) if pr >= 0.08 or float(sims[j]) >= 0.28}
            if not det:
                top = sims.topk(3).indices.tolist()
                det = {vocab[j] for j in top}
            # CLIP sim to real image if available
            rpath = IMG_DIR / f'{i}.png'
            if rpath.exists():
                rim = preprocess(Image.open(rpath).convert('RGB')).unsqueeze(0).to(device)
                rf = model.encode_image(rim)
                rf = rf / rf.norm(dim=-1, keepdim=True)
                clips.append(float((imf @ rf.T).item()))
        p, r, f1 = f1_sets(det, gold)
        precs.append(p); recs.append(r); f1s.append(f1)
        # transfer: correct objects in caption that appear in image
        row = lang.get(i, {})
        text_objs = set(parse_object_list(row.get('predicted_objects', '')))
        # also objects mentioned in caption that are in gold
        cap = row.get('predicted_caption', '').lower()
        correct_txt = (text_objs & gold) | {c for c in gold if c in cap}
        if correct_txt:
            transfer.append(len(correct_txt & det) / len(correct_txt))
            transfer_n.append(len(correct_txt))
        detail.append({'test_idx': i, 'gold': sorted(gold), 'det': sorted(det), 'f1': f1})

    (OUT / 'per_image_metrics.jsonl').write_text('\n'.join(json.dumps(d) for d in detail) + ('\n' if detail else ''))
    return {
        'image_obj_p': float(np.mean(precs)) if precs else None,
        'image_obj_r': float(np.mean(recs)) if recs else None,
        'image_obj_f1': float(np.mean(f1s)) if f1s else None,
        'clip_image_sim': float(np.mean(clips)) if clips else None,
        'correct_obj_transfer': float(np.mean(transfer)) if transfer else None,
        'correct_obj_transfer_denom_mean': float(np.mean(transfer_n)) if transfer_n else None,
        'n_images': len(f1s),
        'evaluator': 'OpenCLIP ViT-B-32 zero-shot; thr softmax>=0.08 or sim>=0.28',
    }


def write_report(OUT, metrics, resolved):
    L = metrics['language']
    c, s = L['correct'], L['shuffled']
    cm = c.get('caption_metrics') or {}
    sm = s.get('caption_metrics') or {}
    R = metrics['retrieval']
    I = metrics['image']
    md = f"""# V2-ES@200 Full Test982 Report

> 现有V2-ES@200检查点的单版本、单训练seed全量测试  
> **不是**全量训练完成，**不是**多seed确认。

## Language

| 语言 | MCQ | 主体Acc | 列表P/R/F1 | B1–B4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 正确脑输入 | {c.get('mcq_acc')} | {c.get('subject_acc')} | {c.get('list_macro_p'):.3f}/{c.get('list_macro_r'):.3f}/{c.get('list_macro_f1'):.3f} | {cm.get('Bleu_1')}/{cm.get('Bleu_2')}/{cm.get('Bleu_3')}/{cm.get('Bleu_4')} | {cm.get('METEOR')} | {cm.get('ROUGE_L')} | {cm.get('CIDEr')} | {cm.get('SPICE')} |
| 打乱脑输入 | {s.get('mcq_acc')} | {s.get('subject_acc')} | {s.get('list_macro_p'):.3f}/{s.get('list_macro_r'):.3f}/{s.get('list_macro_f1'):.3f} | {sm.get('Bleu_1')}/{sm.get('Bleu_2')}/{sm.get('Bleu_3')}/{sm.get('Bleu_4')} | {sm.get('METEOR')} | {sm.get('ROUGE_L')} | {sm.get('CIDEr')} | {sm.get('SPICE')} |

## Retrieval / Image

| 检索／图像 | R@1/5/10 | 图像对象P/R/F1 | CLIP相似度 | 正确对象传递率 |
|---|---|---|---:|---:|
| V2-ES | {R['R@1']:.4f}/{R['R@5']:.4f}/{R['R@10']:.4f} | {I.get('image_obj_p')}/{I.get('image_obj_r')}/{I.get('image_obj_f1')} | {I.get('clip_image_sim')} | {I.get('correct_obj_transfer')} (denom_mean={I.get('correct_obj_transfer_denom_mean')}) |

## Notes
- Retrieval: official flat cosine vs locked `cache_s1_test/target.npy` gallery (n=982).
- Connector: scene Δopen CondProjector (Stable-C embedded) as in open-align retake.
- Generation: SD-Turbo, 1 image/sample, scene caption only, seed=0, steps=4.
"""
    (OUT / 'FULL_REPORT.md').write_text(md)


def print_tables(metrics):
    L = metrics['language']; c, s = L['correct'], L['shuffled']
    cm, sm = c.get('caption_metrics') or {}, s.get('caption_metrics') or {}
    R, I = metrics['retrieval'], metrics['image']
    print('\n=== TABLE LANGUAGE ===')
    print('| 语言 | MCQ | 主体Acc | 列表P/R/F1 | B1–B4 | METEOR | ROUGE-L | CIDEr | SPICE |')
    for name, block, cap in (('正确脑输入', c, cm), ('打乱脑输入', s, sm)):
        print(
            f"| {name} | {block.get('mcq_acc')} | {block.get('subject_acc')} | "
            f"{block.get('list_macro_p'):.3f}/{block.get('list_macro_r'):.3f}/{block.get('list_macro_f1'):.3f} | "
            f"{cap.get('Bleu_1')}/{cap.get('Bleu_2')}/{cap.get('Bleu_3')}/{cap.get('Bleu_4')} | "
            f"{cap.get('METEOR')} | {cap.get('ROUGE_L')} | {cap.get('CIDEr')} | {cap.get('SPICE')} |"
        )
    print('\n=== TABLE RETRIEVAL/IMAGE ===')
    print('| 检索／图像 | R@1/5/10 | 图像对象P/R/F1 | CLIP相似度 | 正确对象传递率 |')
    print(
        f"| V2-ES | {R['R@1']:.4f}/{R['R@5']:.4f}/{R['R@10']:.4f} | "
        f"{I.get('image_obj_p')}/{I.get('image_obj_r')}/{I.get('image_obj_f1')} | "
        f"{I.get('clip_image_sim')} | {I.get('correct_obj_transfer')} |"
    )


if __name__ == '__main__':
    main()
