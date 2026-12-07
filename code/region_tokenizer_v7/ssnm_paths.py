"""Resolve SSN-M repository root."""
from __future__ import annotations
import os
from pathlib import Path

def repo_root() -> Path:
    env = os.environ.get("SSNM_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "VERSION.md").exists() and (p / "refiner_pilot").exists():
            return p
    # fallback: historical absolute path on build machine
    return Path("/data/USER/YHB2026/NSD_VINDEX")

ROOT = repo_root()
