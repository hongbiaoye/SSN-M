#!/usr/bin/env python3
"""CSA data helpers: splits, multi-ref captions, Stage-A CE target sampling.

No training. Stratification is by COCO max-area subject category (subject_target),
NOT by NSD human subject identity (always Subject1).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/data/USER/YHB2026/NSD_VINDEX")
BANK = ROOT / "refiner_pilot/runs/v2_es_c1/semantic_bank.json"
OUT = ROOT / "refiner_pilot/runs/v2_es_csa"


def load_bank() -> dict:
    return json.loads(BANK.read_text())


def build_stratified_heldout(
    train: list[dict],
    *,
    frac: float = 0.1,
    seed: int = 0,
    min_bin_for_hold: int = 5,
) -> tuple[list[int], list[int]]:
    """Return (train_core_indices, dev_heldout_indices).

    Stratify by `subject_target` = largest-area COCO category on the image
    (semantic subject class), not NSD participant id.
    """
    rng = np.random.default_rng(seed)
    by: dict[str, list[int]] = defaultdict(list)
    for i, x in enumerate(train):
        by[str(x.get("subject_target") or "unknown")].append(i)
    hold: list[int] = []
    for _, idxs in by.items():
        if len(idxs) >= 10:
            k = max(1, int(round(frac * len(idxs))))
        elif len(idxs) >= min_bin_for_hold:
            k = 1
        else:
            k = 0
        if k:
            hold.extend(rng.choice(idxs, size=min(k, len(idxs)), replace=False).tolist())
    hold_s = sorted(set(hold))
    core = sorted(set(range(len(train))) - set(hold_s))
    return core, hold_s


def lock_splits_draft(seed: int = 0, frac: float = 0.1) -> dict:
    bank = load_bank()
    train = bank["train"]
    core, hold = build_stratified_heldout(train, frac=frac, seed=seed)
    out = {
        "status": "DRAFT_FOR_CSA1",
        "stratify_variable": "subject_target",
        "stratify_definition": (
            "COCO category with largest instance area on the image "
            "(semantic subject class). NSD human subject is fixed as Subject1 "
            "for all rows — not used for stratification."
        ),
        "seed": seed,
        "frac": frac,
        "n_train_full": len(train),
        "n_train_core": len(core),
        "n_dev_heldout": len(hold),
        "dev_cache_rows": [int(train[i]["cache_row"]) for i in hold],
        "train_core_cache_rows": [int(train[i]["cache_row"]) for i in core],
        "ce_target_policy_stage_A": (
            "Each epoch/sample: uniform random one caption from all COCO refs "
            "for that coco_id (≈5). Fallback to bank caption_target if refs empty."
        ),
        "cider_refs_stage_B": "All COCO multi-refs for coco_id",
        "test_cider_refs": "BrainHub fmri_cococap.json (≡ COCO multi-ref)",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "csa_splits_DRAFT.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def sample_ce_target(
    coco_id: int,
    refs_by_coco: dict[int, list[str]],
    fallback: str,
    rng: np.random.Generator,
) -> tuple[str, str]:
    """Stage A: random single ref from multi-ref pool."""
    refs = [c.strip() for c in refs_by_coco.get(int(coco_id), []) if c and c.strip()]
    if not refs:
        return (fallback or "").strip(), "fallback_bank_caption_target"
    return str(rng.choice(refs)), "random_coco_ref"


def all_refs(coco_id: int, refs_by_coco: dict[int, list[str]], fallback: str) -> list[str]:
    refs = [c.strip() for c in refs_by_coco.get(int(coco_id), []) if c and c.strip()]
    if refs:
        return refs
    fb = (fallback or "").strip()
    return [fb] if fb else []


if __name__ == "__main__":
    d = lock_splits_draft()
    print(json.dumps({k: d[k] for k in d if not k.endswith("cache_rows")}, indent=2))
