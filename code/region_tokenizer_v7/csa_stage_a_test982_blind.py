#!/usr/bin/env python3
"""CSA Stage A@2000 — Test982 caption-only blind eval (APPROVED one-shot).

Rules:
  - Init: frozen V2-ES@200 + Connector + LLaVA + Stage A adapter_step2000
  - Caption path ONLY: adapter ENABLED + CAPTION_PROMPT (same as FULL_REPORT)
  - Do NOT overwrite runs/v2_es_full/
  - Do NOT re-run MCQ / LIST / S1 / R@1; cite sealed Method v1.0 baselines
  - Paired Bootstrap ΔCIDEr vs sealed V2-ES language_predictions.jsonl
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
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

from connector_semantic_lora_c1 import load_frozen_es  # noqa: E402
from csa_caption_lora import (  # noqa: E402
    disable_caption_adapter,
    enable_caption_adapter,
    load_caption_lora,
    trainable_param_count,
)
from csa_stage_a_train import coco_mentions, csa_generate_text, mentioned  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    CAPTION_PROMPT,
    LIST_PROMPT,
    load_open_fixed_connector,
)
from po_v1_val_optimize import run_caption_metrics  # noqa: E402
from remi_llava import load_llava  # noqa: E402

TEST = ROOT / "refiner_pilot/cache_s1_test"
OUT = ROOT / "refiner_pilot/runs/v2_es_csa/test982_stage_a_blind"
ADAPTER = ROOT / "refiner_pilot/runs/v2_es_csa/stage_a/adapter_step2000"
BASE_PREDS = ROOT / "refiner_pilot/runs/v2_es_full/language_predictions.jsonl"
BASE_METRICS = ROOT / "refiner_pilot/runs/v2_es_full/metrics.json"
CAP_REFS = ROOT / "BrainHub/data/caption/fmri_cococap.json"
TEST_IDS = ROOT / "refiner_pilot/runs/v2_es_full/test_ids.json"
ES200 = ROOT / "refiner_pilot/runs/encoder_open_align/ES_seed0/step200.pt"
SCENE = ROOT / "refiner_pilot/runs/method_v1/scene_desc_wp2/last.pt"

EXPECTED_SHA = {
    "adapter_model.safetensors": "b5992359d42cb4bf1e86528a304b09528c5074dd044015e915dae40f2d010535",
    "language_predictions.jsonl": "6cfa9d79f41bb63c4aea8abb2f6cc11ab0bc6278b2672115ead7858cfca8ba15",
    "image_ids.npy": "fd05d3f71e0afbd2239dc57971a78af53db9ad5059c8f3d38117acdf70486056",
    "test_ids.json": "3fd5b80e65d8c183999187a0fa7bffd7d7fc2136c4f1eda40ef3745a1d434c58",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_baseline_rows() -> list[dict]:
    rows = []
    with BASE_PREDS.open() as f:
        for line in f:
            rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["test_idx"]))
    assert len(rows) == 982
    return rows


def per_image_cider(cands: dict[str, str], refs: dict) -> np.ndarray:
    """Official PTB + CIDEr; return per-image scores aligned to sorted cand keys."""
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    keys = sorted(cands.keys(), key=lambda x: int(x))
    gts, res = {}, {}
    for k in keys:
        if k not in refs or not refs[k]:
            continue
        gts[k] = [{"caption": c} for c in refs[k]]
        res[k] = [{"caption": cands[k]}]
    tok = PTBTokenizer()
    gts_t = tok.tokenize(gts)
    res_t = tok.tokenize(res)
    # preserve key order from tokenizer dict — pycocoevalcap uses sorted keys internally
    score, scores = Cider().compute_score(gts_t, res_t)
    # scores order follows sorted(gts_t.keys()) in cider
    order = sorted(gts_t.keys(), key=lambda x: int(x))
    arr = np.asarray(scores, dtype=np.float64)
    assert len(arr) == len(order), (len(arr), len(order))
    # map back to test_idx 0..981
    out = np.full(982, np.nan, dtype=np.float64)
    for k, s in zip(order, arr):
        out[int(k)] = float(s)
    return out, float(score)


def bootstrap_delta(a: np.ndarray, b: np.ndarray, B: int = 10000, seed: int = 20261207) -> dict:
    """Paired bootstrap on Δ = b - a (per-image)."""
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    d = b - a
    n = len(d)
    rng = np.random.default_rng(seed)
    boots = np.empty(B, dtype=np.float64)
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(d[idx].mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(n),
        "paired_delta_mean": float(d.mean()),
        "bootstrap_B": B,
        "bootstrap_mean": float(boots.mean()),
        "bootstrap_ci95": [float(lo), float(hi)],
        "frac_positive": float((d > 0).mean()),
        "p_delta_gt_0": float((boots > 0).mean()),
    }


def omit_hall_rates(caps: dict[str, str], base_rows: list[dict]) -> dict:
    omit, hall = [], []
    for row in base_rows:
        i = str(int(row["test_idx"]))
        cap = caps.get(i, "")
        gold = {o.lower().replace("_", " ") for o in (row.get("trusted_objects") or [])}
        # gold subject: prefer person if present, else first trusted object
        if "person" in gold:
            gold_subj = "person"
        elif gold:
            gold_subj = sorted(gold)[0]
        else:
            gold_subj = ""
        if gold_subj:
            omit.append(0.0 if mentioned(cap, gold_subj) else 1.0)
        pred_cats = coco_mentions(cap)
        hall.append(1.0 if (pred_cats - gold) else 0.0)
    return {
        "subject_omission_rate": float(np.mean(omit)) if omit else None,
        "object_hallucination_rate": float(np.mean(hall)) if hall else None,
        "n_omit": len(omit),
        "n_hall": len(hall),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- freeze / integrity ---
    checks = {
        "adapter": sha256_file(ADAPTER / "adapter_model.safetensors"),
        "baseline_preds": sha256_file(BASE_PREDS),
        "image_ids": sha256_file(TEST / "image_ids.npy"),
        "test_ids": sha256_file(TEST_IDS),
        "es200": sha256_file(ES200),
        "connector": sha256_file(SCENE),
        "cap_refs": sha256_file(CAP_REFS),
    }
    assert checks["adapter"] == EXPECTED_SHA["adapter_model.safetensors"], checks["adapter"]
    assert checks["baseline_preds"] == EXPECTED_SHA["language_predictions.jsonl"], checks["baseline_preds"]
    assert checks["image_ids"] == EXPECTED_SHA["image_ids.npy"], checks["image_ids"]
    assert checks["test_ids"] == EXPECTED_SHA["test_ids.json"], checks["test_ids"]

    nsd_ids = np.load(TEST / "image_ids.npy")
    test_ids_obj = json.loads(TEST_IDS.read_text())
    test_nsd = [int(x) for x in test_ids_obj["nsd_ids"]]
    assert test_nsd == [int(x) for x in nsd_ids.tolist()]
    assert int(test_ids_obj["n"]) == 982
    fmri = np.load(TEST / "fmri.npy", mmap_mode="r")
    assert fmri.shape[0] == 982
    cap_refs = json.loads(CAP_REFS.read_text())
    base_rows = load_baseline_rows()
    base_metrics = json.loads(BASE_METRICS.read_text())
    base_cap = base_metrics["language"]["correct"]["caption_metrics"]

    protocol = {
        "status": "APPROVED_ONE_SHOT",
        "method": "CSA Stage A@2000 Caption LoRA",
        "init": str(ADAPTER),
        "prompt": CAPTION_PROMPT,
        "max_new": 32,
        "decode": "greedy",
        "refs": str(CAP_REFS),
        "baseline_preds": str(BASE_PREDS),
        "sha256": checks,
        "expected_sha": EXPECTED_SHA,
        "non_caption_branches": {
            "MCQ": "unchanged — cite v2_es_full metrics.json (adapter disabled by design for non-caption)",
            "O1": "unchanged — cite O1_TEST982_BLIND",
            "S1": "unchanged — cite v2_es_s1 (no LLaVA)",
            "R@1": "unchanged — cite v2_es_full retrieval (encoder-only)",
        },
        "isolation": "CSA1_ISOLATION_TEST.json pass=true; LIST/MCQ use disable_caption_adapter",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUT / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("protocol OK", flush=True)

    # --- load stack ---
    print("load frozen ES + connector + LLaVA + StageA adapter...", flush=True)
    encoder = load_frozen_es(device)
    connector, ckpt = load_open_fixed_connector(device)
    for p in connector.parameters():
        p.requires_grad = False
    connector.eval()
    encoder.eval()
    llava, tokenizer = load_llava(device)
    model = load_caption_lora(llava, ADAPTER)
    n_train = trainable_param_count(model)
    print("trainable", n_train, "connector", ckpt, flush=True)
    assert n_train == 8388608
    model.eval()
    enable_caption_adapter(model)

    # LIST smoke with adapter OFF (isolation reminder)
    disable_caption_adapter(model)
    x0 = torch.from_numpy(np.asarray(fmri[0], dtype=np.float32).copy()).unsqueeze(0).to(device)
    feat0 = connector(encoder(x0).float()).float()[0]
    _ = csa_generate_text(model, tokenizer, feat0, LIST_PROMPT, device, 8)
    enable_caption_adapter(model)

    # --- caption inference ---
    preds = []
    cands = {}
    progress = {"status": "running", "done": 0, "total": 982, "t0": t0}
    (OUT / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")

    with torch.no_grad():
        for i in range(982):
            x = torch.from_numpy(np.asarray(fmri[i], dtype=np.float32).copy()).unsqueeze(0).to(device)
            feat = connector(encoder(x).float()).float()[0]
            enable_caption_adapter(model)
            cap = csa_generate_text(model, tokenizer, feat, CAPTION_PROMPT, device, 32)
            row = {
                "test_idx": i,
                "nsd_id": int(nsd_ids[i]),
                "image_key": str(i),
                "predicted_caption": cap,
                "baseline_caption": base_rows[i]["predicted_caption"],
                "trusted_objects": base_rows[i].get("trusted_objects"),
            }
            preds.append(row)
            cands[str(i)] = cap
            if (i + 1) % 25 == 0 or i == 0:
                eta = (time.time() - t0) / (i + 1) * (982 - i - 1) / 60.0
                print(f"  caption {i+1}/982 eta={eta:.1f}m", flush=True)
                progress.update({"done": i + 1, "eta_min": round(eta, 1), "last_cap": cap[:80]})
                (OUT / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")

    pred_path = OUT / "test982_captions_A2000.jsonl"
    pred_path.write_text("\n".join(json.dumps(r) for r in preds) + "\n")
    pred_sha = sha256_file(pred_path)
    print("wrote", pred_path, pred_sha, flush=True)

    # --- metrics ---
    print("score caption metrics (with SPICE)...", flush=True)
    # run_caption_metrics expects {k: caption_str} or list of dicts — po_v1 uses string
    csa_metrics = run_caption_metrics(cands, cap_refs)
    print("CSA metrics", csa_metrics, flush=True)

    # baseline corpus metrics already sealed; also recompute from sealed preds for paired cider
    base_cands = {str(r["test_idx"]): r["predicted_caption"] for r in base_rows}
    print("per-image CIDEr + bootstrap...", flush=True)
    base_per, base_mean = per_image_cider(base_cands, cap_refs)
    csa_per, csa_mean = per_image_cider(cands, cap_refs)
    # sanity: corpus means should match metric dicts closely
    boot = bootstrap_delta(base_per, csa_per, B=10000, seed=20261207)

    oh = omit_hall_rates(cands, base_rows)
    oh_base = omit_hall_rates(base_cands, base_rows)

    sealed_non_caption = {
        "MCQ": base_metrics["language"]["correct"]["mcq_acc"],
        "R@1": base_metrics["retrieval"]["R@1"],
        "list_macro_f1_raw_v2es": base_metrics["language"]["correct"]["list_macro_f1"],
        "note": "Not re-measured under CSA; Caption LoRA disabled for these paths by design. Isolation test previously passed.",
    }

    report = {
        "status": "COMPLETE",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "seconds": time.time() - t0,
        "n": 982,
        "adapter_sha256": checks["adapter"],
        "predictions_sha256": pred_sha,
        "prompt": CAPTION_PROMPT,
        "baseline_V2ES": {
            "source": str(BASE_METRICS),
            "caption_metrics": base_cap,
            "per_image_cider_mean_recomputed": base_mean,
            "omit_hall": oh_base,
        },
        "CSA_StageA_2000": {
            "caption_metrics": csa_metrics,
            "per_image_cider_mean_recomputed": csa_mean,
            "omit_hall": oh,
        },
        "delta_CSA_minus_V2ES": {
            "CIDEr": float(csa_metrics["CIDEr"] - base_cap["CIDEr"]),
            "Bleu_1": float(csa_metrics["Bleu_1"] - base_cap["Bleu_1"]),
            "Bleu_4": float(csa_metrics["Bleu_4"] - base_cap["Bleu_4"]),
            "METEOR": float(csa_metrics["METEOR"] - base_cap["METEOR"]) if csa_metrics.get("METEOR") is not None else None,
            "SPICE": float(csa_metrics["SPICE"] - base_cap["SPICE"]) if csa_metrics.get("SPICE") is not None else None,
            "ROUGE_L": float(csa_metrics["ROUGE_L"] - base_cap["ROUGE_L"]),
            "subject_omission_rate": float(oh["subject_omission_rate"] - oh_base["subject_omission_rate"]),
            "object_hallucination_rate": float(oh["object_hallucination_rate"] - oh_base["object_hallucination_rate"]),
        },
        "bootstrap_paired_CIDEr": boot,
        "gates": {
            "CIDEr_ge_0.455": bool(csa_metrics["CIDEr"] >= 0.455),
            "bootstrap_ci_lower_gt_0": bool(boot["bootstrap_ci95"][0] > 0),
            "beat_baseline_0.435": bool(csa_metrics["CIDEr"] > base_cap["CIDEr"]),
        },
        "non_caption_sealed": sealed_non_caption,
        "sha256_integrity": checks,
    }
    (OUT / "TEST982_BLIND.json").write_text(json.dumps(report, indent=2) + "\n")

    # also dump per-image cider for audit
    per_path = OUT / "per_image_cider.jsonl"
    with per_path.open("w") as f:
        for i in range(982):
            f.write(
                json.dumps(
                    {
                        "test_idx": i,
                        "nsd_id": int(nsd_ids[i]),
                        "cider_v2es": float(base_per[i]),
                        "cider_csa": float(csa_per[i]),
                        "delta": float(csa_per[i] - base_per[i]),
                    }
                )
                + "\n"
            )

    md = []
    md.append("# CSA Stage A@2000 — Test982 Caption Blind Eval\n\n")
    md.append(f"- Finished: {report['finished_at']}\n")
    md.append(f"- Adapter SHA256: `{checks['adapter']}`\n")
    md.append(f"- Predictions SHA256: `{pred_sha}`\n")
    md.append(f"- Prompt: `{CAPTION_PROMPT}` · greedy · max_new=32\n")
    md.append("- Non-caption branches: **not re-run** (MCQ / O1 / S1 / R@1 sealed Method v1.0)\n\n")
    md.append("## Caption metrics (n=982)\n\n")
    md.append("| Metric | V2-ES (sealed) | CSA Stage A@2000 | Δ |\n|---|---:|---:|---:|\n")
    for k in ("CIDEr", "Bleu_1", "Bleu_4", "METEOR", "ROUGE_L", "SPICE"):
        a, b = base_cap.get(k), csa_metrics.get(k)
        d = None if a is None or b is None else b - a
        md.append(f"| {k} | {a} | {b} | {d} |\n")
    md.append(
        f"| subject_omission | {oh_base['subject_omission_rate']} | {oh['subject_omission_rate']} | "
        f"{report['delta_CSA_minus_V2ES']['subject_omission_rate']} |\n"
    )
    md.append(
        f"| object_hallucination | {oh_base['object_hallucination_rate']} | {oh['object_hallucination_rate']} | "
        f"{report['delta_CSA_minus_V2ES']['object_hallucination_rate']} |\n"
    )
    md.append("\n## Paired Bootstrap ΔCIDEr (CSA − V2-ES)\n\n")
    md.append(f"- mean Δ: **{boot['paired_delta_mean']:.4f}**\n")
    md.append(f"- 95% CI: **[{boot['bootstrap_ci95'][0]:.4f}, {boot['bootstrap_ci95'][1]:.4f}]**\n")
    md.append(f"- P(Δ>0): **{boot['p_delta_gt_0']:.4f}** · frac_positive={boot['frac_positive']:.4f}\n\n")
    md.append("## Gates\n\n")
    for k, v in report["gates"].items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**\n")
    md.append("\n## Sealed non-caption (unchanged)\n\n")
    md.append(f"- MCQ: {sealed_non_caption['MCQ']}\n")
    md.append(f"- R@1: {sealed_non_caption['R@1']}\n")
    md.append(f"- LIST macro-F1 (raw V2-ES): {sealed_non_caption['list_macro_f1_raw_v2es']}\n")
    (OUT / "TEST982_BLIND_REPORT.md").write_text("".join(md))

    progress = {"status": "done", "done": 982, "total": 982, "seconds": report["seconds"]}
    (OUT / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
    print(json.dumps({"best_gate": report["gates"], "CIDEr": csa_metrics["CIDEr"], "boot": boot}, indent=2), flush=True)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
