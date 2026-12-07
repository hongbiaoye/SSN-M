#!/usr/bin/env python3
"""Performance Optimization V1 — Val-only, no training, Test982 sealed.

Phases:
  dump   : generate baseline list/subject/caption on Val300 (frozen stack)
  o1     : offline object canonicalize + max_k sweep (no LLaVA)
  caption: C0/C1 prompts × length (max_new) variants
  joint  : pick Val-best O1+C configs; write report

Never reads Test982 captions/bbox for selection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / "refiner_pilot/region_tokenizer_v7"))
sys.path.insert(0, str(ROOT / "refiner_pilot/region_tokenizer_v6"))
sys.path.insert(0, str(ROOT / "code" / "src"))

from connector_semantic_lora_c1 import load_frozen_es, list_f1  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    CAPTION_PROMPT,
    LIST_PROMPT,
    SUBJECT_PROMPT,
    clean_text,
    generate_text,
    load_open_fixed_connector,
    parse_object_list,
)
from po_v1_object_postprocess import apply_o1  # noqa: E402
from remi_llava import load_llava  # noqa: E402

CACHE = ROOT / "refiner_pilot/cache_s1_full"
BANK = ROOT / "refiner_pilot/runs/v2_es_c1/semantic_bank.json"
OUT = ROOT / "refiner_pilot/runs/v2_es_po_v1"
CAP_VAL = ROOT / "datasets/nsd/annotations/captions_val2017.json"

CAPTION_PROMPT_C1 = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
    "<image>\nGenerate one concise, visually grounded caption.\n"
    "Prioritize: (1) the main visible subject, (2) the subject's observable action, "
    "(3) salient secondary objects, (4) important spatial relationships, "
    "(5) visually supported attributes.\n"
    "Avoid unsupported objects, speculative scene details, repetition, "
    "and unnecessary narrative.\n"
    "Describe only information supported by the visual tokens. "
    "Reply with one sentence. ASSISTANT:"
)

LIST_PROMPT_O1 = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
    "<image>\nList only clearly visible object categories from the image. "
    "Use standard category names only (e.g. person, bicycle, car). "
    "Do not list attributes, materials, colors, actions, or speculative items. "
    "Do not repeat synonyms. Reply with a comma-separated list of category names only. ASSISTANT:"
)


def load_coco_refs() -> dict[int, list[str]]:
    data = json.loads(CAP_VAL.read_text())
    refs: dict[int, list[str]] = defaultdict(list)
    for ann in data["annotations"]:
        refs[int(ann["image_id"])].append(ann["caption"])
    return dict(refs)


def run_caption_metrics(cands: dict, refs: dict):
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except Exception as e:
        return {"error": str(e)}
    gts, res = {}, {}
    for k, cap in cands.items():
        if k not in refs or not refs[k]:
            continue
        gts[k] = [{"caption": c} for c in refs[k]]
        res[k] = [{"caption": cap}]
    if not gts:
        return {"error": "empty gts", "n": 0}
    tok = PTBTokenizer()
    gts_t = tok.tokenize(gts)
    res_t = tok.tokenize(res)
    out = {}
    bleu, _ = Bleu(4).compute_score(gts_t, res_t)
    out["Bleu_1"], out["Bleu_2"], out["Bleu_3"], out["Bleu_4"] = [float(x) for x in bleu]
    out["ROUGE_L"] = float(Rouge().compute_score(gts_t, res_t)[0])
    out["CIDEr"] = float(Cider().compute_score(gts_t, res_t)[0])
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        out["METEOR"] = float(Meteor().compute_score(gts_t, res_t)[0])
    except Exception as e:
        out["METEOR"] = None
        out["METEOR_note"] = str(e)
    try:
        from pycocoevalcap.spice.spice import Spice
        out["SPICE"] = float(Spice().compute_score(gts_t, res_t)[0])
    except Exception as e:
        out["SPICE"] = None
        out["SPICE_note"] = str(e)
    out["n"] = len(gts_t)
    return out


def macro_list_scores(rows: list[dict], pred_key: str) -> dict:
    ps, rs, f1s = [], [], []
    for it in rows:
        gold = set(o.lower().replace("_", " ") for o in it["trusted_objects"])
        # normalize gold with same airplane alias
        gold = {("airplane" if g in ("aeroplane", "airplane") else g) for g in gold}
        pred = set(it[pred_key])
        p, r, f1 = list_f1(pred, gold)
        ps.append(p)
        rs.append(r)
        f1s.append(f1)
    return {
        "n": len(rows),
        "list_p": float(np.mean(ps)),
        "list_r": float(np.mean(rs)),
        "list_f1": float(np.mean(f1s)),
    }


def phase_dump(args):
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = json.loads(BANK.read_text())
    items = bank["val"]
    if args.max_items:
        items = items[: args.max_items]
    fmri = np.load(CACHE / "fmri.npy", mmap_mode="r")
    print("load frozen ES@200 + connector + LLaVA...", flush=True)
    encoder = load_frozen_es(device)
    connector, ckpt = load_open_fixed_connector(device)
    print("connector", ckpt, flush=True)
    llava, tokenizer = load_llava(device)
    llava.eval()

    rows = []
    t0 = time.time()
    for i, it in enumerate(items):
        x = torch.from_numpy(np.asarray(fmri[it["cache_row"]], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = encoder(x).float()
        feat = connector(z).float()[0]
        list_raw = generate_text(llava, tokenizer, feat, LIST_PROMPT, device, 24)
        list_o1p = generate_text(llava, tokenizer, feat, LIST_PROMPT_O1, device, 24)
        sub = generate_text(llava, tokenizer, feat, SUBJECT_PROMPT, device, 8)
        cap0 = generate_text(llava, tokenizer, feat, CAPTION_PROMPT, device, 32)
        row = {
            "cache_row": it["cache_row"],
            "nsd_id": it["nsd_id"],
            "coco_id": it["coco_id"],
            "trusted_objects": it["trusted_objects"],
            "subject_target": it.get("subject_target"),
            "caption_target_bank": it.get("caption_target"),
            "list_raw_text": list_raw,
            "list_raw_tokens": parse_object_list(list_raw),
            "list_o1prompt_text": list_o1p,
            "list_o1prompt_tokens": parse_object_list(list_o1p),
            "subject_pred": clean_text(sub).lower(),
            "caption_c0_m32": cap0,
        }
        # subject match for non-inferiority monitor
        st = (it.get("subject_target") or "").lower()
        sp = row["subject_pred"]
        row["subject_ok"] = bool(st and (st == sp or st in sp or sp in st))
        rows.append(row)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  dump {i+1}/{len(items)} elapsed={time.time()-t0:.1f}s", flush=True)

    path = OUT / "val_predictions_dump.jsonl"
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "n": len(rows),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "connector": str(ckpt),
        "list_prompt": "LIST_PROMPT + LIST_PROMPT_O1",
        "caption_prompt": "CAPTION_PROMPT max_new=32",
        "subject_acc": float(np.mean([r["subject_ok"] for r in rows])),
        "seconds": time.time() - t0,
        "test982": "sealed_not_used",
    }
    (OUT / "dump_meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", path, meta, flush=True)


def load_dump() -> list[dict]:
    path = OUT / "val_predictions_dump.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return rows


def phase_o1(args):
    rows = load_dump()
    results = {}
    for name, key in [("baseline_raw", "list_raw_tokens"), ("o1_prompt_raw", "list_o1prompt_tokens")]:
        inj = [{**r, "pred_list": list(r[key])} for r in rows]
        results[name] = macro_list_scores(inj, "pred_list")

    sweep = {}
    best = None
    for src_name, src_key in [("from_baseline_list", "list_raw_tokens"), ("from_o1_prompt", "list_o1prompt_tokens")]:
        for coco_only in (True, False):
            for max_k in (None, 3, 4, 5, 6, 8, 10):
                inj = []
                for r in rows:
                    pred = apply_o1(r[src_key], coco_only=coco_only, max_k=max_k)
                    inj.append({**r, "pred_list": pred})
                m = macro_list_scores(inj, "pred_list")
                tag = f"{src_name}|coco_only={coco_only}|max_k={max_k}"
                sweep[tag] = m
                if best is None or m["list_f1"] > best[1]["list_f1"]:
                    best = (tag, m)
    out = {
        "n": len(rows),
        "raw": results,
        "sweep": sweep,
        "best": {"config": best[0], "metrics": best[1]},
        "delta_f1_vs_baseline_raw": best[1]["list_f1"] - results["baseline_raw"]["list_f1"],
    }
    (OUT / "o1_val_sweep.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["raw"], indent=2))
    print("BEST", best[0], best[1])
    print("delta_f1", out["delta_f1_vs_baseline_raw"])


def phase_caption(args):
    """Generate C1 captions + length variants; needs LLaVA."""
    rows = load_dump()
    if args.max_items:
        rows = rows[: args.max_items]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = {it["cache_row"]: it for it in json.loads(BANK.read_text())["val"]}
    fmri = np.load(CACHE / "fmri.npy", mmap_mode="r")
    print("load frozen stack for caption variants...", flush=True)
    encoder = load_frozen_es(device)
    connector, _ = load_open_fixed_connector(device)
    llava, tokenizer = load_llava(device)
    llava.eval()

    variants = [
        ("c0_m24", CAPTION_PROMPT, 24),
        ("c0_m32", CAPTION_PROMPT, 32),  # should match dump
        ("c0_m48", CAPTION_PROMPT, 48),
        ("c1_m24", CAPTION_PROMPT_C1, 24),
        ("c1_m32", CAPTION_PROMPT_C1, 32),
        ("c1_m48", CAPTION_PROMPT_C1, 48),
    ]
    # fill captions
    t0 = time.time()
    for i, r in enumerate(rows):
        x = torch.from_numpy(np.asarray(fmri[r["cache_row"]], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = encoder(x).float()
        feat = connector(z).float()[0]
        caps = r.setdefault("captions", {})
        # keep dump c0_m32
        caps["c0_m32"] = r.get("caption_c0_m32", caps.get("c0_m32"))
        for name, prompt, mx in variants:
            if name == "c0_m32" and caps.get("c0_m32"):
                continue
            caps[name] = generate_text(llava, tokenizer, feat, prompt, device, mx)
        r["captions"] = caps
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  caption {i+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    path = OUT / "val_caption_variants.jsonl"
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    refs_all = load_coco_refs()
    metrics = {}
    best = None
    for name, _, _ in variants:
        cands = {}
        refs = {}
        for r in rows:
            cid = int(r["coco_id"])
            key = str(r["cache_row"])
            cands[key] = r["captions"][name]
            refs[key] = refs_all.get(cid, [r.get("caption_target_bank") or ""])
            refs[key] = [c for c in refs[key] if c]
            if not refs[key] and r.get("caption_target_bank"):
                refs[key] = [r["caption_target_bank"]]
        m = run_caption_metrics(cands, refs)
        metrics[name] = m
        if m.get("CIDEr") is not None and (best is None or m["CIDEr"] > best[1]["CIDEr"]):
            best = (name, m)
    out = {
        "n": len(rows),
        "metrics": metrics,
        "best": {"config": None if best is None else best[0], "metrics": None if best is None else best[1]},
        "seconds": time.time() - t0,
    }
    if best and metrics.get("c0_m32") and metrics["c0_m32"].get("CIDEr") is not None:
        out["delta_cider_vs_c0_m32"] = best[1]["CIDEr"] - metrics["c0_m32"]["CIDEr"]
    (OUT / "caption_val_sweep.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('n','CIDEr','Bleu_1','METEOR','SPICE','ROUGE_L','error')} for k,v in metrics.items()}, indent=2))
    print("BEST caption", out["best"])


def phase_joint(args):
    o1 = json.loads((OUT / "o1_val_sweep.json").read_text())
    cap = json.loads((OUT / "caption_val_sweep.json").read_text()) if (OUT / "caption_val_sweep.json").exists() else None
    dump_meta = json.loads((OUT / "dump_meta.json").read_text())
    base_f1 = o1["raw"]["baseline_raw"]["list_f1"]
    best_f1 = o1["best"]["metrics"]["list_f1"]
    lines = []
    lines.append("# PO-V1 Val Report (no training · Test982 sealed)\n\n")
    lines.append(f"- Created: {datetime.now(timezone.utc).isoformat()}\n")
    lines.append(f"- Val n (dump): {dump_meta['n']} · subject_acc monitor: {dump_meta['subject_acc']:.3f}\n\n")
    lines.append("## Object F1 (Val)\n\n")
    lines.append("| Config | P | R | F1 |\n|---|---:|---:|---:|\n")
    for name, m in o1["raw"].items():
        lines.append(f"| {name} | {m['list_p']:.3f} | {m['list_r']:.3f} | {m['list_f1']:.3f} |\n")
    lines.append(f"| **best O1** `{o1['best']['config']}` | {o1['best']['metrics']['list_p']:.3f} | {o1['best']['metrics']['list_r']:.3f} | **{best_f1:.3f}** |\n")
    lines.append(f"\nΔF1 vs baseline_raw: **{best_f1 - base_f1:+.3f}** (target ≥ +0.02)\n\n")
    # top5 sweep
    top = sorted(o1["sweep"].items(), key=lambda kv: kv[1]["list_f1"], reverse=True)[:8]
    lines.append("### O1 sweep top-8\n\n")
    for tag, m in top:
        lines.append(f"- `{tag}`: F1={m['list_f1']:.3f} P={m['list_p']:.3f} R={m['list_r']:.3f}\n")
    if cap:
        lines.append("\n## Caption (Val CIDEr etc.)\n\n")
        lines.append("| Config | CIDEr | Bleu_1 | METEOR | SPICE | ROUGE_L |\n|---|---:|---:|---:|---:|---:|\n")
        for name, m in cap["metrics"].items():
            if m.get("error"):
                lines.append(f"| {name} | ERR | | | | |\n")
                continue
            lines.append(
                f"| {name} | {m.get('CIDEr', float('nan')):.4f} | {m.get('Bleu_1', float('nan')):.4f} | "
                f"{m.get('METEOR') if m.get('METEOR') is not None else 'NA'} | "
                f"{m.get('SPICE') if m.get('SPICE') is not None else 'NA'} | {m.get('ROUGE_L', float('nan')):.4f} |\n"
            )
        if cap.get("best", {}).get("config"):
            lines.append(f"\nBest caption config: **{cap['best']['config']}**\n")
            if "delta_cider_vs_c0_m32" in cap:
                lines.append(f"ΔCIDEr vs c0_m32: **{cap['delta_cider_vs_c0_m32']:+.4f}** (target ≥ +0.02 on 0–1 scale)\n")
    lines.append("\n## Isolation / safety\n\n")
    lines.append("- No weight updates; V2-ES@200 / S1 / LLaVA / Connector frozen.\n")
    lines.append("- Object and Caption are separate generate_text calls + offline O1 postprocess.\n")
    lines.append("- Test982 not used for selection.\n")
    lines.append("- OCAA not started.\n")
    lines.append("\n## Decision\n\n")
    promote_o = (best_f1 - base_f1) >= 0.02 - 1e-12
    lines.append(f"- Object Val gate (+0.02 F1): **{'PASS' if promote_o else 'FAIL / discuss'}**\n")
    if cap and "delta_cider_vs_c0_m32" in cap:
        promote_c = cap["delta_cider_vs_c0_m32"] >= 0.02 - 1e-12
        lines.append(f"- Caption Val gate (+0.02 CIDEr): **{'PASS' if promote_c else 'FAIL / discuss'}**\n")
    lines.append("\n**STOP for human promotion decision. Do not run Test982.**\n")
    (OUT / "PO_V1_VAL_REPORT.md").write_text("".join(lines))
    print("".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dump", "o1", "caption", "joint", "all"], required=True)
    ap.add_argument("--max_items", type=int, default=None, help="optional Val subset for smoke")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("dump", "all"):
        phase_dump(args)
    if args.phase in ("o1", "all"):
        phase_o1(args)
    if args.phase in ("caption", "all"):
        phase_caption(args)
    if args.phase in ("joint", "all"):
        phase_joint(args)


if __name__ == "__main__":
    main()
