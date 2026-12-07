#!/usr/bin/env python3
"""Trusted object-semantics experiment — NO new LLaVA modules / NO encoder growth.

1) Map NSD images → COCO instance categories (human boxes)
2) Build image-level object 3-way QA (1 present + 2 absent; caption-filtered negatives)
3) Light probes: text | fMRI | BrainXS | Stage-A Token  (+ shuffle)
4) Answer: (a) can brain predict trusted objects? (b) does Stage-A retain it?

Also notes relation saturation on the old CLIP-weak bank (template vs label).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'refiner_pilot/region_tokenizer_v7'))

from semantic_encoder import build_encoder  # noqa: E402
from semantic_teacher import OUT as SEM_OUT  # noqa: E402

CACHE = ROOT / 'refiner_pilot/cache_s1_full'
QA_OLD = ROOT / 'refiner_pilot/runs/remi/qa_bank.json'
ANN = ROOT / 'datasets/nsd/annotations'
OUT = ROOT / 'refiner_pilot/runs/trusted_object'
SPLIT = ROOT / 'refiner_pilot/split_s1_full.json'

# COCO 80 names (id order in instances JSON categories)
# filled at runtime from instances file


def load_stim_map():
    """nsdId (0..72999) -> (cocoId, cocoSplit)."""
    m = {}
    with (ANN / 'nsd_stim_info_merged.csv').open() as f:
        for row in csv.DictReader(f):
            m[int(row['nsdId'])] = (int(row['cocoId']), row['cocoSplit'])
    return m


def load_coco_image_categories(needed_coco_ids: set[int]):
    """cocoId -> list[(cat_name, area)] from instances train+val."""
    cats_by_id = {}
    out = defaultdict(list)
    for fname in ('instances_train2017.json', 'instances_val2017.json'):
        print(f'  load {fname}...', flush=True)
        blob = json.loads((ANN / fname).read_text())
        if not cats_by_id:
            cats_by_id = {c['id']: c['name'] for c in blob['categories']}
        want = needed_coco_ids
        # map image_id -> coco file id is the same as cocoId in stim
        for ann in blob['annotations']:
            img_id = int(ann['image_id'])
            if img_id not in want:
                continue
            name = cats_by_id[int(ann['category_id'])]
            area = float(ann.get('area', 0.0))
            out[img_id].append((name, area))
    # aggregate max area per category per image
    agg = {}
    for img_id, pairs in out.items():
        best = {}
        for name, area in pairs:
            best[name] = max(area, best.get(name, 0.0))
        agg[img_id] = best  # name -> area
    return agg, cats_by_id


def load_coco_captions_for(needed_coco_ids: set[int]):
    """cocoId -> list of caption strings."""
    caps = defaultdict(list)
    for fname in ('captions_train2017.json', 'captions_val2017.json'):
        path = ANN / 'annotations' / fname
        if not path.exists():
            # extract if zip still around
            zpath = ANN / 'annotations_trainval2017.zip'
            if zpath.exists():
                import zipfile
                with zipfile.ZipFile(zpath) as z:
                    z.extract(f'annotations/{fname}', ANN)
        path = ANN / 'annotations' / fname
        if not path.exists():
            path = ANN / fname
        if not path.exists():
            print('  skip captions', fname, flush=True)
            continue
        print(f'  load {path.name}...', flush=True)
        blob = json.loads(path.read_text())
        for ann in blob['annotations']:
            img_id = int(ann['image_id'])
            if img_id in needed_coco_ids:
                caps[img_id].append(ann['caption'])
    return caps


def mention_in_captions(cat: str, captions: list[str]) -> bool:
    if not captions:
        return False
    # word-boundary-ish match; handle multiword ('sports ball', 'cell phone')
    pat = re.compile(r'\b' + re.escape(cat.lower()) + r'\b')
    # also crude singular/plural: cat+'s'
    pats = [pat]
    if not cat.endswith('s'):
        pats.append(re.compile(r'\b' + re.escape(cat.lower() + 's') + r'\b'))
    text = ' '.join(captions).lower()
    return any(p.search(text) for p in pats)


def build_object_bank(seed: int = 0):
    """One 3-way object question per image; image-level splits from existing remi images."""
    rng = np.random.default_rng(seed)
    qa_old = json.loads(QA_OLD.read_text())
    ids = np.load(CACHE / 'image_ids.npy')  # nsdId per cache row
    stim = load_stim_map()

    # image pools (cache rows) — reuse remi train1000 / val_dev / val_confirm image sets
    train_rows = [int(r) for r in qa_old['train_rows']]  # 1000 images
    val_dev_imgs = [int(i) for i in qa_old['val_dev_images']]  # indices into val300
    val_conf_imgs = [int(i) for i in qa_old['val_confirm_images']]
    # val cache rows
    dev_rows = [8558 + i for i in val_dev_imgs]
    conf_rows = [8558 + i for i in val_conf_imgs]

    all_rows = sorted(set(train_rows) | set(dev_rows) | set(conf_rows))
    nsd_ids = {r: int(ids[r]) for r in all_rows}
    coco_ids = {}
    for r, nid in nsd_ids.items():
        coco_ids[r] = stim[nid][0]
    needed = set(coco_ids.values())
    print(f'images={len(all_rows)} unique cocoIds={len(needed)}', flush=True)

    cat_areas, cats_by_id = load_coco_image_categories(needed)
    # extract captions from zip if needed
    import zipfile
    zpath = ANN / 'annotations_trainval2017.zip'
    if zpath.exists():
        with zipfile.ZipFile(zpath) as z:
            for fname in ('captions_train2017.json', 'captions_val2017.json'):
                dest = ANN / fname
                if not dest.exists() or dest.stat().st_size == 0:
                    z.extract(f'annotations/{fname}', ANN)
                    p = ANN / 'annotations' / fname
                    if p.exists():
                        p.replace(dest)
    captions = load_coco_captions_for(needed)
    all_cat_names = sorted(set(cats_by_id.values()))

    def make_item(row: int, split: str, val_index=None):
        cid = coco_ids[row]
        present = cat_areas.get(cid, {})
        if not present:
            return None
        # positive = largest-area category
        pos = max(present.items(), key=lambda kv: kv[1])[0]
        # require minimum area so tiny/ambiguous boxes are skipped
        if present[pos] < 2000:  # COCO pixel area; conservative
            return None
        caps = captions.get(cid, [])
        # negatives: absent in COCO boxes AND not mentioned in captions
        absent = []
        for c in all_cat_names:
            if c in present:
                continue
            if mention_in_captions(c, caps):
                continue  # caption suggests possible presence → drop as negative
            absent.append(c)
        if len(absent) < 2:
            return None
        # prefer mid-frequency absences: sample 2
        neg = list(rng.choice(absent, size=2, replace=False))
        cands = [pos] + neg
        rng.shuffle(cands)
        return {
            'cache_row': row,
            'nsd_id': nsd_ids[row],
            'coco_id': cid,
            'split': split,
            'val_index': val_index,
            'family': 'object',
            'task': 'category_present_3way',
            'question': 'Which object category is present in this image?',
            'candidates': cands,
            'answer': pos,
            'answer_area': float(present[pos]),
            'n_cats_present': len(present),
            'present_cats': sorted(present.keys()),
            'label_source': 'COCO instances (human boxes); negatives = COCO-absent ∩ caption-unmentioned',
            'neg_caveat': 'COCO omission ≠ proven absence; caption filter reduces but does not eliminate FN risk',
        }

    train, val_dev, val_confirm = [], [], []
    skip = Counter()
    for r in train_rows:
        it = make_item(r, 'train')
        if it is None:
            skip['train'] += 1
            continue
        train.append(it)
    for i, r in zip(val_dev_imgs, dev_rows):
        it = make_item(r, 'val_dev', val_index=i)
        if it is None:
            skip['val_dev'] += 1
            continue
        val_dev.append(it)
    for i, r in zip(val_conf_imgs, conf_rows):
        it = make_item(r, 'val_confirm', val_index=i)
        if it is None:
            skip['val_confirm'] += 1
            continue
        val_confirm.append(it)

    # one question per image already; verify no image overlap
    tr_img = {it['cache_row'] for it in train}
    vd_img = {it['cache_row'] for it in val_dev}
    vc_img = {it['cache_row'] for it in val_confirm}
    assert not (tr_img & vd_img) and not (tr_img & vc_img) and not (vd_img & vc_img)

    # class frequency / priors
    ans_freq = Counter(it['answer'] for it in train)

    def cand_freq_prior(items):
        ok = 0
        for it in items:
            pred = max(it['candidates'], key=lambda c: ans_freq.get(c, 0))
            ok += int(pred == it['answer'])
        return ok / max(1, len(items))

    bank = {
        'note': (
            'Trusted object 3-way: COCO instance GT positive (largest area≥2000); '
            'negatives COCO-absent and not in COCO captions. One Q per image. '
            'Attribute/relation deferred. CLIP-weak remi bank NOT used as labels.'
        ),
        'train': train,
        'val_dev': val_dev,
        'val_confirm': val_confirm,
        'counts': {
            'train': len(train), 'val_dev': len(val_dev), 'val_confirm': len(val_confirm),
            'skipped': dict(skip),
        },
        'priors': {
            'chance': 1 / 3,
            'val_confirm_cand_freq': cand_freq_prior(val_confirm),
            'val_dev_cand_freq': cand_freq_prior(val_dev),
            'train_answer_top': ans_freq.most_common(15),
        },
        'baseline_protocol_note': (
            'Language baseline for future comparisons: shared+lang re-eval confirm=0.699. '
            'Historical 0.750 is development-only.'
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'trusted_object_bank.json').write_text(json.dumps(bank, indent=2))
    # compact GT table
    gt = {
        str(r): {
            'nsd_id': nsd_ids[r], 'coco_id': coco_ids[r],
            'cats': cat_areas.get(coco_ids[r], {}),
        }
        for r in all_rows
    }
    # areas as float
    gt_ser = {}
    for k, v in gt.items():
        gt_ser[k] = {
            'nsd_id': v['nsd_id'], 'coco_id': v['coco_id'],
            'cats': {c: float(a) for c, a in v['cats'].items()},
        }
    (OUT / 'coco_gt_by_row.json').write_text(json.dumps(gt_ser))
    print('bank counts', bank['counts'], 'priors', bank['priors'], flush=True)
    return bank


def relation_saturation_check():
    """Why old relation items hit text=1.0 — template vs label."""
    qa = json.loads(QA_OLD.read_text())
    rel = [it for it in qa['val_confirm'] if it['family'] == 'relation']
    # question templates
    q_ans = defaultdict(Counter)
    for it in qa['train']:
        if it['family'] == 'relation':
            q_ans[it['question']][it['answer']] += 1
    rows = []
    for it in rel:
        maj = q_ans[it['question']].most_common(1)
        maj_a, maj_n = (maj[0] if maj else (None, 0))
        rows.append({
            'question': it['question'],
            'answer': it['answer'],
            'candidates': it['candidates'],
            'train_template_majority': maj_a,
            'template_maj_count': int(maj_n),
            'answer_is_template_majority': maj_a == it['answer'],
            'support_cats': it.get('support_cats'),
        })
    # unique (question -> always same answer?)
    q_to_answers = defaultdict(set)
    for it in qa['train'] + qa['val_dev'] + qa['val_confirm']:
        if it['family'] == 'relation':
            q_to_answers[it['question']].add(it['answer'])
    return {
        'n_confirm_relation': len(rel),
        'frac_confirm_matches_train_template_majority': float(np.mean([
            r['answer_is_template_majority'] for r in rows
        ])) if rows else None,
        'questions_with_single_answer_globally': {
            q: list(ans)[0] for q, ans in q_to_answers.items() if len(ans) == 1
        },
        'examples': rows[:8],
        'verdict': (
            'Relation saturation is largely TEMPLATE-driven: many questions '
            'tie to a near-unique correct phrase (e.g. person+bicycle → riding a bicycle), '
            'so text priors alone solve them. Not only weak CLIP labels.'
        ),
    }


def ans_index(it):
    return it['candidates'].index(it['answer'])


def build_text_table(bank, device):
    from transformers import CLIPModel, CLIPTokenizer
    import torch.nn.functional as F
    model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()
    tok = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    strings = []
    for split in ('train', 'val_dev', 'val_confirm'):
        for it in bank[split]:
            strings.append(it['question'])
            strings.extend(it['candidates'])
    uniq = sorted(set(strings))
    outs = []
    with torch.no_grad():
        for s in range(0, len(uniq), 64):
            batch = uniq[s:s + 64]
            t = tok(batch, padding=True, truncation=True, max_length=77, return_tensors='pt')
            t = {k: v.to(device) for k, v in t.items()}
            outs.append(F.normalize(model.get_text_features(**t).float(), dim=-1).cpu().numpy())
    emb = np.concatenate(outs, 0)
    table = {s: emb[i] for i, s in enumerate(uniq)}
    del model
    torch.cuda.empty_cache()
    return table


def item_text_feat(it, table):
    q = table[it['question']]
    cs = [table[c] for c in it['candidates']]
    diffs = [q - c for c in cs]
    return np.concatenate([q] + cs + diffs, 0).astype(np.float32)


def reduce_fit(x, n_comp):
    sc = StandardScaler()
    xs = sc.fit_transform(x)
    k = min(n_comp, xs.shape[0] - 1, xs.shape[1])
    svd = TruncatedSVD(n_components=k, random_state=0)
    z = svd.fit_transform(xs)
    return sc, svd


def reduce_apply(sc, svd, x):
    return svd.transform(sc.transform(x))


def fit_probe(Xtr, ytr, Xva, yva, name, use_mlp=False):
    if use_mlp:
        clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=400,
                            random_state=0, early_stopping=True)
    else:
        clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xva)
    return {
        'name': name,
        'model': 'mlp' if use_mlp else 'logreg',
        'train_acc': float((clf.predict(Xtr) == ytr).mean()),
        'acc': float((pred == yva).mean()),
        'n': int(len(yva)),
    }, clf, pred


def run_probes(bank, text_table, seed=0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(seed)
    train, val = bank['train'], bank['val_confirm']
    text_dim = item_text_feat(train[0], text_table).shape[0]

    fmri = np.load(CACHE / 'fmri.npy', mmap_mode='r')
    brain = np.load(CACHE / 'brain.npy', mmap_mode='r')
    st = np.load(SEM_OUT / 'voxel_stats_train1000.npz')
    enc, _, _ = build_encoder('global', st['mean'], st['std'], device)
    enc.load_state_dict(
        torch.load(SEM_OUT / 'stageA_global_seed0' / 'best.pt', map_location='cpu', weights_only=False)['encoder']
    )
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False

    need = sorted({it['cache_row'] for it in train + val + bank['val_dev']})
    mx = {}
    with torch.no_grad():
        for s in range(0, len(need), 32):
            rows = need[s:s + 32]
            x = torch.from_numpy(np.asarray(fmri[rows], dtype=np.float32).copy()).to(device)
            pred = enc(x).float().cpu().numpy()
            for i, r in enumerate(rows):
                mx[r] = pred[i].reshape(-1).astype(np.float32)

    feats = {
        'fmri': {r: np.asarray(fmri[r], np.float32).copy() for r in need},
        'brainxs': {r: np.asarray(brain[r], np.float32).mean(0) for r in need},
        'stageA': mx,
    }

    results = {'eval_split': 'val_confirm', 'probes': [], 'by_split_dev': []}

    def xy(items, row_feat):
        X, y, rows = [], [], []
        for it in items:
            t = item_text_feat(it, text_table)
            if row_feat is None:
                x = t
            else:
                x = np.concatenate([row_feat[it['cache_row']], t], 0)
            X.append(x); y.append(ans_index(it)); rows.append(it['cache_row'])
        return np.stack(X), np.asarray(y), np.asarray(rows)

    # text-only
    Xtr, ytr, _ = xy(train, None)
    Xva, yva, rows_va = xy(val, None)
    sc = StandardScaler().fit(Xtr)
    r, clf, _ = fit_probe(sc.transform(Xtr), ytr, sc.transform(Xva), yva, 'text_only')
    results['probes'].append(r)
    print(' text_only', r, flush=True)
    text_acc = r['acc']

    for mod, n_comp in [('fmri', 256), ('brainxs', 256), ('stageA', 128)]:
        store = feats[mod]
        uniq = sorted({it['cache_row'] for it in train})
        mat = np.stack([store[r] for r in uniq])
        rsc, svd = reduce_fit(mat, n_comp)
        row_z = {r: reduce_apply(rsc, svd, store[r][None])[0].astype(np.float32) for r in need}

        # modality + text
        Xtr, ytr, _ = xy(train, row_z)
        Xva, yva, _ = xy(val, row_z)
        sc = StandardScaler().fit(Xtr)
        Xtrs, Xvas = sc.transform(Xtr), sc.transform(Xva)
        r, clf, pred = fit_probe(Xtrs, ytr, Xvas, yva, f'{mod}+text')
        # shuffle modality prefix
        Xsh = Xva.copy()
        mod_dim = Xva.shape[1] - text_dim
        Xsh[:, :mod_dim] = Xva[rng.permutation(len(Xva)), :mod_dim]
        pred_sh = clf.predict(sc.transform(Xsh))
        r['shuf_acc'] = float((pred_sh == yva).mean())
        r['shuf_drop'] = r['acc'] - r['shuf_acc']
        r['vs_text'] = r['acc'] - text_acc
        results['probes'].append(r)

        # modality only
        Xtr_b = np.stack([row_z[it['cache_row']] for it in train])
        Xva_b = np.stack([row_z[it['cache_row']] for it in val])
        scb = StandardScaler().fit(Xtr_b)
        rb, clfb, _ = fit_probe(scb.transform(Xtr_b), ytr, scb.transform(Xva_b), yva, f'{mod}_only')
        perm = rng.permutation(len(Xva_b))
        pred_bsh = clfb.predict(scb.transform(Xva_b[perm]))
        rb['shuf_acc'] = float((pred_bsh == yva).mean())
        rb['shuf_drop'] = rb['acc'] - rb['shuf_acc']
        rb['vs_text'] = rb['acc'] - text_acc
        results['probes'].append(rb)
        print(f' {r["name"]} acc={r["acc"]:.3f} vs_text={r["vs_text"]:+.3f} shufΔ={r["shuf_drop"]:+.3f}', flush=True)
        print(f' {rb["name"]} acc={rb["acc"]:.3f} vs_text={rb["vs_text"]:+.3f} shufΔ={rb["shuf_drop"]:+.3f}', flush=True)

        if rb['train_acc'] < 0.55:
            rm, _, _ = fit_probe(scb.transform(Xtr_b), ytr, scb.transform(Xva_b), yva, f'{mod}_only_mlp', use_mlp=True)
            results['probes'].append(rm)
            print(f' {rm["name"]} acc={rm["acc"]:.3f} train={rm["train_acc"]:.3f}', flush=True)

    del enc
    torch.cuda.empty_cache()
    return results


def decide(bank, probes, rel_note):
    text = next(p for p in probes['probes'] if p['name'] == 'text_only')
    fmri = next(p for p in probes['probes'] if p['name'] == 'fmri_only')
    bxs = next(p for p in probes['probes'] if p['name'] == 'brainxs_only')
    sta = next(p for p in probes['probes'] if p['name'] == 'stageA_only')

    def ok(p, margin=0.05):
        return p['acc'] >= text['acc'] + margin and p.get('shuf_drop', 0) >= 0.05

    brain_ok = ok(fmri) or ok(bxs)
    stage_ok = ok(sta)
    # also allow beating chance with shuffle even if below text
    brain_signal = (fmri['acc'] >= 1 / 3 + 0.08 and fmri.get('shuf_drop', 0) >= 0.05) or (
        bxs['acc'] >= 1 / 3 + 0.08 and bxs.get('shuf_drop', 0) >= 0.05
    )
    stage_signal = sta['acc'] >= 1 / 3 + 0.08 and sta.get('shuf_drop', 0) >= 0.05

    lines = []
    lines.append(
        f"Text prior={text['acc']:.3f} (cand-freq bank prior={bank['priors']['val_confirm_cand_freq']:.3f}, chance=0.333)."
    )
    lines.append(
        f"fMRI_only={fmri['acc']:.3f} (Δtext={fmri['vs_text']:+.3f}, shufΔ={fmri.get('shuf_drop', float('nan')):+.3f}); "
        f"BrainXS_only={bxs['acc']:.3f} (Δtext={bxs['vs_text']:+.3f}, shufΔ={bxs.get('shuf_drop', float('nan')):+.3f}); "
        f"StageA_only={sta['acc']:.3f} (Δtext={sta['vs_text']:+.3f}, shufΔ={sta.get('shuf_drop', float('nan')):+.3f})."
    )
    lines.append(f"Q1 brain predicts trusted object? signal={brain_signal}, beats_text={brain_ok}.")
    lines.append(f"Q2 Stage-A retains it? signal={stage_signal}, beats_text={stage_ok}.")
    if brain_ok and not stage_ok:
        lines.append('NEXT: replace Stage-A CLIP reconstruction with task-aligned object supervision.')
    elif stage_ok:
        lines.append('NEXT: Stage-A holds object info → revisit language read (not new encoder).')
    elif brain_signal and not stage_signal:
        lines.append('NEXT: brain has weak/moderate object signal but Stage-A loses it → change semantic target.')
    else:
        lines.append(
            'NEXT: neither brain nor Stage-A clearly decode this trusted object task above text/chance+shuffle. '
            'Pause architecture; check power/negatives/annotation recall — do NOT claim brain objects undecodable globally.'
        )
    lines.append('Relation (old bank): ' + rel_note['verdict'])
    lines.append('Freeze checkpoints; no new modules this round. Future LLaVA compares use confirm baseline 0.699.')
    return '\n'.join(lines), {
        'brain_signal': brain_signal, 'brain_beats_text': brain_ok,
        'stageA_signal': stage_signal, 'stageA_beats_text': stage_ok,
    }


def write_report(bank, probes, rel_note, decision, flags):
    ascii_art = r'''
================================================================================
 TRUSTED OBJECT SEMANTICS  (probes only — no new LLaVA / no encoder growth)
================================================================================

  COCO instances (human boxes) --join nsd_stim_info--> NSD image categories
           |
           v
  3-way object QA (1 present largest-area + 2 caption-filtered absents)
  image-level splits (train1000 / val_dev / val_confirm); 1 Q per image

  Probes on val_confirm:
    text-only | fMRI | BrainXS | Stage-A Token
    + modality shuffle; vs text prior

  Q1: Can brain predict trusted object semantics?
  Q2: Does Stage-A Token retain that information?

  Branch:
    brain OK, Stage-A weak  -> change semantic target
    Stage-A OK              -> return to language read
    both OK                 -> then test beyond-visual increment
    neither                 -> pause architecture; labels/power

  Frozen: all prior ckpts.  Language ref baseline confirm = 0.699 (not 0.750).
================================================================================
'''
    lines = [
        '# Trusted Object Semantics Report',
        '',
        '```',
        ascii_art.strip('\n'),
        '```',
        '',
        '## Bank',
        f"- {bank['note']}",
        f"- counts: {bank['counts']}",
        f"- priors: chance={bank['priors']['chance']:.3f}, "
        f"confirm cand-freq={bank['priors']['val_confirm_cand_freq']:.3f}",
        f"- {bank['baseline_protocol_note']}",
        '',
        '## Relation saturation (old CLIP-weak bank)',
        f"- frac confirm = train template majority: "
        f"{rel_note['frac_confirm_matches_train_template_majority']}",
        f"- single-answer questions globally: {list(rel_note['questions_with_single_answer_globally'].items())[:5]}",
        f"- verdict: {rel_note['verdict']}",
        '',
        '## Probes (val_confirm)',
        '',
        '| probe | acc | vs text | shuf Δ | train_acc |',
        '|---|---:|---:|---:|---:|',
    ]
    for p in probes['probes']:
        lines.append(
            f"| {p['name']} | {p['acc']:.3f} | {p.get('vs_text', float('nan')):+.3f} | "
            f"{p.get('shuf_drop', float('nan')):+.3f} | {p['train_acc']:.3f} |"
        )
    lines += ['', '## Decision', '', '```', decision, '```', '',
              f'Flags: {json.dumps(flags)}', '', f'Artifacts: `{OUT}`']
    (OUT / 'TRUSTED_OBJECT_REPORT.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'ascii_pipeline.txt').write_text(ascii_art)
    print(ascii_art, flush=True)
    print(decision, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bank_only', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print('=== relation saturation check (old bank) ===', flush=True)
    rel_note = relation_saturation_check()
    (OUT / 'relation_saturation.json').write_text(json.dumps(rel_note, indent=2))
    print(rel_note['verdict'], flush=True)

    print('=== build trusted object bank ===', flush=True)
    bank = build_object_bank(seed=args.seed)
    if args.bank_only:
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=== text embeds ===', flush=True)
    text_table = build_text_table(bank, device)
    print('=== probes ===', flush=True)
    probes = run_probes(bank, text_table, seed=args.seed)
    decision, flags = decide(bank, probes, rel_note)
    payload = {
        'bank_counts': bank['counts'], 'priors': bank['priors'],
        'relation_saturation': rel_note, 'probes': probes,
        'decision': decision, 'flags': flags,
    }
    (OUT / 'trusted_object_results.json').write_text(json.dumps(payload, indent=2, default=str))
    write_report(bank, probes, rel_note, decision, flags)
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
