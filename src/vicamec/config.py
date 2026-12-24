"""YAML configs with `inherit: other.yaml` (nested keys are merged)."""

from __future__ import annotations

from pathlib import Path

import yaml


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("inherit", None)
    return merge(load_config(path.parent / parent), cfg) if parent else cfg
