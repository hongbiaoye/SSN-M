#!/usr/bin/env python3
"""CSA-1 isolation smoke: enable/disable/save/load must not leak into base path.

Runs on GPU if available. Does NOT train. Does NOT touch Test982.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / "refiner_pilot/region_tokenizer_v7"))

from csa_caption_lora import (  # noqa: E402
    attach_caption_lora,
    disable_caption_adapter,
    enable_caption_adapter,
    isolation_fingerprint,
    load_caption_lora,
    save_caption_lora,
    trainable_param_count,
)
from remi_llava import load_llava  # noqa: E402

OUT = ROOT / "refiner_pilot/runs/v2_es_csa"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print("load LLaVA...", flush=True)
    base, _tok = load_llava(device)
    # synthetic multimodal-like embeds [1, T, H]
    H = base.model.embed_tokens.weight.shape[1]
    torch.manual_seed(0)
    embeds = torch.randn(1, 16, H, device=device, dtype=next(base.parameters()).dtype)

    with torch.no_grad():
        fp_base = isolation_fingerprint(base, embeds)

    print("attach LoRA...", flush=True)
    model, cfg = attach_caption_lora(base)
    n_train = trainable_param_count(model)
    print("trainable", n_train, "cfg", cfg, flush=True)

    # zero-init LoRA → enable ≈ base; then perturb
    disable_caption_adapter(model)
    with torch.no_grad():
        fp_dis1 = isolation_fingerprint(model, embeds)
    enable_caption_adapter(model)
    with torch.no_grad():
        fp_en0 = isolation_fingerprint(model, embeds)

    # perturb LoRA B to force difference when enabled
    with torch.no_grad():
        n_pert = 0
        for n, p in model.named_parameters():
            if p.requires_grad and "lora_B" in n:
                p.add_(0.05)
                n_pert += 1
    print("perturbed lora_B tensors", n_pert, flush=True)

    enable_caption_adapter(model)
    with torch.no_grad():
        fp_en1 = isolation_fingerprint(model, embeds)
    disable_caption_adapter(model)
    with torch.no_grad():
        fp_dis2 = isolation_fingerprint(model, embeds)

    # save / reload
    ckpt = OUT / "csa1_smoke_adapter"
    save_caption_lora(model, ckpt, meta={"smoke": True})
    # fresh base
    print("reload adapter onto fresh base...", flush=True)
    base2, _ = load_llava(device)
    model2 = load_caption_lora(base2, ckpt)
    enable_caption_adapter(model2)
    with torch.no_grad():
        embeds2 = embeds.to(dtype=next(model2.parameters()).dtype)
        fp_reload_en = isolation_fingerprint(model2, embeds2)
    disable_caption_adapter(model2)
    with torch.no_grad():
        fp_reload_dis = isolation_fingerprint(model2, embeds2)

    def maxdiff(a, b):
        return float((a - b).abs().max().item())

    # bf16 reload can show small absolute logit drift; isolation hard-req is disable≡base
    cos = float(
        torch.nn.functional.cosine_similarity(
            fp_reload_en.flatten(), fp_en1.flatten(), dim=0
        ).item()
    )
    checks = {
        "disable_matches_base_before_perturb": maxdiff(fp_dis1, fp_base) < 1e-3,
        "enable_unperturbed_near_base": maxdiff(fp_en0, fp_base) < 1e-2,
        "enable_after_perturb_differs": maxdiff(fp_en1, fp_base) > 1e-3,
        "disable_after_perturb_matches_base": maxdiff(fp_dis2, fp_base) < 1e-3,
        "reload_enable_cosine_vs_perturbed": cos > 0.999,
        "reload_disable_matches_base": maxdiff(fp_reload_dis, fp_base) < 1e-3,
        "trainable_params_positive": n_train > 0,
    }
    report = {
        "created_at_elapsed_s": time.time() - t0,
        "device": str(device),
        "lora_cfg": cfg,
        "trainable_params": n_train,
        "maxdiff": {
            "dis1_vs_base": maxdiff(fp_dis1, fp_base),
            "en0_vs_base": maxdiff(fp_en0, fp_base),
            "en1_vs_base": maxdiff(fp_en1, fp_base),
            "dis2_vs_base": maxdiff(fp_dis2, fp_base),
            "reload_en_vs_en1": maxdiff(fp_reload_en, fp_en1),
            "reload_en_cosine_vs_en1": cos,
            "reload_dis_vs_base": maxdiff(fp_reload_dis, fp_base),
        },
        "checks": checks,
        "pass": all(checks.values()),
        "note": "No training; Test982 unused; adapter isolation only",
    }
    (OUT / "CSA1_ISOLATION_TEST.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
