#!/usr/bin/env python3
"""O1 Test982 one-shot blind eval (offline). No threshold retune. No training."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / "refiner_pilot/region_tokenizer_v7"))

from e2e_scene_image_common import parse_object_list  # noqa: E402
from po_v1_object_postprocess import apply_o1  # noqa: E402
from v2_es_full_eval import f1_sets  # noqa: E402

FULL = ROOT / "refiner_pilot/runs/v2_es_full"
PRED = FULL / "language_predictions.jsonl"
METRICS_BASE = FULL / "metrics.json"
OUT = ROOT / "refiner_pilot/runs/v2_es_po_v1"
CFG = OUT / "O1_FROZEN_CONFIG.json"
CODE = ROOT / "refiner_pilot/region_tokenizer_v7/po_v1_object_postprocess.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def norm_gold(objs: list[str]) -> set[str]:
    g = set()
    for o in objs:
        t = o.lower().replace("_", " ").strip()
        if t in ("aeroplane", "airplane"):
            t = "airplane"
        g.add(t)
    return g


def score_lists(preds: list[set[str]], golds: list[set[str]]) -> dict:
    ps, rs, f1s = [], [], []
    tp = fp = fn = 0
    for pred, gold in zip(preds, golds):
        p, r, f1 = f1_sets(pred, gold)
        ps.append(p)
        rs.append(r)
        f1s.append(f1)
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    macro_p, macro_r, macro_f1 = float(np.mean(ps)), float(np.mean(rs)), float(np.mean(f1s))
    micro_p = tp / max(tp + fp, 1)
    micro_r = tp / max(tp + fn, 1)
    micro_f1 = 0.0 if micro_p + micro_r == 0 else 2 * micro_p * micro_r / (micro_p + micro_r)
    # historical dice-style micro_f1 from v2_es_full_eval
    n_pred = sum(len(p) for p in preds)
    n_gold = sum(len(g) for g in golds)
    dice_micro_f1 = 2 * tp / max(n_pred + n_gold, 1)
    f1_from_macro_pr = 0.0 if macro_p + macro_r == 0 else 2 * macro_p * macro_r / (macro_p + macro_r)
    return {
        "n": len(preds),
        "list_macro_p": macro_p,
        "list_macro_r": macro_r,
        "list_macro_f1": macro_f1,
        "f1_from_macro_PR_diagnostic": f1_from_macro_pr,
        "list_micro_p": micro_p,
        "list_micro_r": micro_r,
        "list_micro_f1_standard": micro_f1,
        "list_micro_f1_historic_dice": float(dice_micro_f1),
        "per_image_f1": f1s,
        "per_image_p": ps,
        "per_image_r": rs,
    }


def bootstrap_delta_f1(f1_a: list[float], f1_b: list[float], n_boot: int = 5000, seed: int = 20261206):
    rng = np.random.default_rng(seed)
    a = np.asarray(f1_a, dtype=float)
    b = np.asarray(f1_b, dtype=float)
    d = b - a
    boots = []
    n = len(d)
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        boots.append(float(d[ix].mean()))
    boots = np.asarray(boots)
    return {
        "mean_delta_macro_f1": float(d.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "n_boot": n_boot,
        "frac_positive": float((boots > 0).mean()),
    }


def per_category(preds_b, preds_o, golds):
    # support = gold count; recall-like hit rate
    out = {}
    cats = sorted(set().union(*golds))
    for c in cats:
        g_idx = [i for i, g in enumerate(golds) if c in g]
        if not g_idx:
            continue
        hit_b = sum(1 for i in g_idx if c in preds_b[i]) / len(g_idx)
        hit_o = sum(1 for i in g_idx if c in preds_o[i]) / len(g_idx)
        # precision-like among images predicting c
        pb = [i for i, p in enumerate(preds_b) if c in p]
        po = [i for i, p in enumerate(preds_o) if c in p]
        prec_b = (sum(1 for i in pb if c in golds[i]) / len(pb)) if pb else None
        prec_o = (sum(1 for i in po if c in golds[i]) / len(po)) if po else None
        out[c] = {
            "n_gold_images": len(g_idx),
            "recall_like_baseline": hit_b,
            "recall_like_o1": hit_o,
            "delta_recall_like": hit_o - hit_b,
            "n_pred_baseline": len(pb),
            "n_pred_o1": len(po),
            "prec_like_baseline": prec_b,
            "prec_like_o1": prec_o,
        }
    return out


def main():
    assert PRED.exists(), PRED
    rows = [json.loads(l) for l in PRED.read_text().splitlines() if l.strip()]
    assert len(rows) == 982, len(rows)

    golds, preds_b, preds_o = [], [], []
    detail = []
    for row in rows:
        gold = norm_gold(row.get("trusted_objects") or [])
        raw = parse_object_list(row.get("predicted_objects") or "")
        # match Val freeze: airplane alias on pred side too
        raw = ["airplane" if t in ("aeroplane", "airplane") else t for t in raw]
        base = set(raw)
        # O1 expects list order; apply_o1 does canonicalize including airplane map
        o1_list = apply_o1(raw, coco_only=True, max_k=3)
        o1 = set(o1_list)
        golds.append(gold)
        preds_b.append(base)
        preds_o.append(o1)
        pb, rb, fb = f1_sets(base, gold)
        po, ro, fo = f1_sets(o1, gold)
        detail.append(
            {
                "test_idx": row["test_idx"],
                "nsd_id": row["nsd_id"],
                "gold": sorted(gold),
                "pred_baseline": sorted(base),
                "pred_o1": o1_list,
                "f1_baseline": fb,
                "f1_o1": fo,
                "delta_f1": fo - fb,
            }
        )

    base_m = score_lists(preds_b, golds)
    o1_m = score_lists(preds_o, golds)
    # strip bulky arrays for summary
    base_summary = {k: v for k, v in base_m.items() if not k.startswith("per_image")}
    o1_summary = {k: v for k, v in o1_m.items() if not k.startswith("per_image")}
    boot = bootstrap_delta_f1(base_m["per_image_f1"], o1_m["per_image_f1"])
    cats = per_category(preds_b, preds_o, golds)
    # top categories by |delta recall| with support>=20
    cat_sorted = sorted(
        ((c, m) for c, m in cats.items() if m["n_gold_images"] >= 20),
        key=lambda kv: kv[1]["delta_recall_like"],
    )

    frozen_sha = {
        "O1_FROZEN_CONFIG.json": sha256(CFG),
        "po_v1_object_postprocess.py": sha256(CODE),
        "language_predictions.jsonl": sha256(PRED),
        "OBJECT_F1_EVAL_PROTOCOL.md": sha256(OUT / "OBJECT_F1_EVAL_PROTOCOL.md"),
    }

    # unchanged branches from same artifact
    base_metrics = json.loads(METRICS_BASE.read_text())
    unchanged = {
        "caption_CIDEr": base_metrics["language"]["correct"]["caption_metrics"]["CIDEr"],
        "caption_Bleu_1": base_metrics["language"]["correct"]["caption_metrics"]["Bleu_1"],
        "mcq_acc": base_metrics["language"]["correct"]["mcq_acc"],
        "retrieval_R@1": base_metrics["retrieval"]["R@1"],
        "note": "Caption/MCQ/Retrieval taken from frozen v2_es_full metrics; O1 does not modify those predictions.",
        "S1_subject_acc_paper": 0.587,
        "note_s1": "58.7% is S1 Subject Head Test metric (untouched). LLaVA subject_acc in FULL_REPORT is a different probe.",
    }

    result = {
        "schema_version": "po_v1_o1_test982_blind_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n": 982,
        "protocol": "OBJECT_F1_EVAL_PROTOCOL.md",
        "o1_config": json.loads(CFG.read_text()),
        "sha256": frozen_sha,
        "baseline": base_summary,
        "o1": o1_summary,
        "delta": {
            "list_macro_p": o1_summary["list_macro_p"] - base_summary["list_macro_p"],
            "list_macro_r": o1_summary["list_macro_r"] - base_summary["list_macro_r"],
            "list_macro_f1": o1_summary["list_macro_f1"] - base_summary["list_macro_f1"],
            "list_micro_f1_standard": o1_summary["list_micro_f1_standard"] - base_summary["list_micro_f1_standard"],
        },
        "bootstrap_paired_image_macro_f1": boot,
        "reproduce_full_report_baseline_macro_f1": base_metrics["language"]["correct"]["list_macro_f1"],
        "baseline_match_ok": abs(base_summary["list_macro_f1"] - base_metrics["language"]["correct"]["list_macro_f1"]) < 1e-6,
        "unchanged_branches": unchanged,
        "per_category_support_ge_20_worst5": [
            {"cat": c, **m} for c, m in cat_sorted[:5]
        ],
        "per_category_support_ge_20_best5": [
            {"cat": c, **m} for c, m in cat_sorted[-5:][::-1]
        ],
    }

    (OUT / "O1_TEST982_BLIND.json").write_text(json.dumps(result, indent=2))
    (OUT / "O1_TEST982_PER_IMAGE.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in detail) + "\n"
    )

    # markdown report
    lines = []
    lines.append("# O1 Test982 Blind Eval Report\n\n")
    lines.append("**Mode:** offline paired compare on frozen `language_predictions.jsonl`  \n")
    lines.append("**Config:** original LIST → COCO-only canonicalize → **max_k=3**  \n")
    lines.append("**No** threshold retune · **No** training · Caption/MCQ/Retrieval untouched\n\n")
    lines.append("## Metric protocol (locked)\n\n")
    lines.append("- **Primary:** image-macro P/R/F1 = mean of per-image P/R/F1 (`list_macro_*`)\n")
    lines.append("- **Diagnostic:** `f1_from_macro_PR = 2PR/(P+R)` on macro P,R — **not** primary\n")
    lines.append("- See `OBJECT_F1_EVAL_PROTOCOL.md`\n\n")
    lines.append("## Object List (Test982, n=982)\n\n")
    lines.append("| | Macro-P | Macro-R | **Macro-F1** | Micro-F1(std) | f1_from_macro_PR |\n")
    lines.append("|---|---:|---:|---:|---:|---:|\n")
    lines.append(
        f"| Baseline | {base_summary['list_macro_p']:.3f} | {base_summary['list_macro_r']:.3f} | "
        f"**{base_summary['list_macro_f1']:.3f}** | {base_summary['list_micro_f1_standard']:.3f} | "
        f"{base_summary['f1_from_macro_PR_diagnostic']:.3f} |\n"
    )
    lines.append(
        f"| **O1** | {o1_summary['list_macro_p']:.3f} | {o1_summary['list_macro_r']:.3f} | "
        f"**{o1_summary['list_macro_f1']:.3f}** | {o1_summary['list_micro_f1_standard']:.3f} | "
        f"{o1_summary['f1_from_macro_PR_diagnostic']:.3f} |\n"
    )
    lines.append(
        f"| Δ | {result['delta']['list_macro_p']:+.3f} | {result['delta']['list_macro_r']:+.3f} | "
        f"**{result['delta']['list_macro_f1']:+.3f}** | {result['delta']['list_micro_f1_standard']:+.3f} | — |\n"
    )
    lines.append(
        f"\nPaired bootstrap ΔMacro-F1 95% CI: "
        f"**[{boot['ci95'][0]:+.3f}, {boot['ci95'][1]:+.3f}]** "
        f"(mean {boot['mean_delta_macro_f1']:+.3f}; P(Δ>0)={boot['frac_positive']:.3f})\n"
    )
    lines.append(
        f"\nBaseline Macro-F1 reproduces FULL_REPORT: "
        f"{result['baseline_match_ok']} "
        f"(file={result['reproduce_full_report_baseline_macro_f1']:.6f})\n"
    )
    lines.append("\n## Unchanged branches (same artifact)\n\n")
    lines.append(f"- Caption CIDEr: **{unchanged['caption_CIDEr']:.4f}** (keep)\n")
    lines.append(f"- Caption Bleu-1: **{unchanged['caption_Bleu_1']:.4f}**\n")
    lines.append(f"- MCQ: **{unchanged['mcq_acc']:.3f}**\n")
    lines.append(f"- Retrieval R@1: **{unchanged['retrieval_R@1']:.4f}**\n")
    lines.append(f"- S1 Subject Acc (paper): **{unchanged['S1_subject_acc_paper']:.1%}** (frozen head)\n")
    lines.append("\n## SHA256\n\n")
    for k, v in frozen_sha.items():
        lines.append(f"- `{k}`: `{v}`\n")
    lines.append("\n## Decision input\n\n")
    lines.append("O1 Test Macro-F1 vs baseline above; await formal promote-to-paper decision.\n")
    (OUT / "O1_TEST982_BLIND_REPORT.md").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
