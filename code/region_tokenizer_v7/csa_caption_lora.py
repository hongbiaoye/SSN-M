#!/usr/bin/env python3
"""CSA-1: Caption-only LoRA on frozen LLaVA (q_proj / v_proj).

Locks:
  - Caption path: enable_caption_adapter()
  - MCQ / LIST / Subject: disable_caption_adapter()  (persistent in-place)
  - No edits to V2-ES / Connector / mm_projector / S1 / O1

Skeleton only — no training loops here.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_LORA = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "bias": "none",
}


def _lora_root(model: nn.Module) -> nn.Module:
    """PEFT PeftModel.base_model is LoraModel with enable/disable_adapter_layers."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "disable_adapter_layers"):
        return model.base_model
    if hasattr(model, "disable_adapter_layers"):
        return model
    raise RuntimeError("Not a PEFT LoRA-wrapped model")


def attach_caption_lora(llava: nn.Module, cfg: dict | None = None):
    from peft import LoraConfig, TaskType, get_peft_model

    c = {**DEFAULT_LORA, **(cfg or {})}
    for p in llava.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(
        r=int(c["r"]),
        lora_alpha=int(c["lora_alpha"]),
        lora_dropout=float(c["lora_dropout"]),
        target_modules=list(c["target_modules"]),
        bias=c.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(llava, lora_cfg)
    enable_caption_adapter(model)
    return model, c


def enable_caption_adapter(model: nn.Module) -> None:
    root = _lora_root(model)
    root.enable_adapter_layers()
    model._csa_adapter_enabled = True  # type: ignore[attr-defined]


def disable_caption_adapter(model: nn.Module) -> None:
    """Persistent disable for non-caption branches (MCQ/LIST)."""
    root = _lora_root(model)
    root.disable_adapter_layers()
    model._csa_adapter_enabled = False  # type: ignore[attr-defined]


def is_adapter_enabled(model: nn.Module) -> bool:
    return bool(getattr(model, "_csa_adapter_enabled", False))


@contextmanager
def caption_adapter_disabled(model: nn.Module):
    """Scoped disable (also OK for MCQ/LIST if preferred)."""
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        was = is_adapter_enabled(model)
        disable_caption_adapter(model)
        try:
            yield
        finally:
            if was:
                enable_caption_adapter(model)


def trainable_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_caption_lora(model: nn.Module, path: Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    (path / "csa_meta.json").write_text(
        json.dumps({"csa": "caption_only_lora", "meta": meta or {}, "lora_cfg": DEFAULT_LORA}, indent=2)
        + "\n"
    )


def load_caption_lora(llava: nn.Module, path: Path):
    from peft import PeftModel

    for p in llava.parameters():
        p.requires_grad = False
    model = PeftModel.from_pretrained(llava, str(path))
    enable_caption_adapter(model)
    return model


@torch.no_grad()
def isolation_fingerprint(model: nn.Module, inputs_embeds: torch.Tensor) -> torch.Tensor:
    logits = model(inputs_embeds=inputs_embeds, use_cache=False).logits
    return logits[:, -1, :].float().cpu()
