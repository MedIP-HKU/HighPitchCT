"""Shared JSON configuration and config-relative paths."""
from __future__ import annotations

import json
import os
from pathlib import Path


def resolve_path(base: Path, value: str | Path) -> Path:
    return (base / Path(os.path.expandvars(str(value))).expanduser()).resolve()


def read_config(path: str | Path, *, defaults: dict | None = None, path_keys=()) -> dict:
    path = Path(path).resolve()
    cfg = dict(defaults or {}, **json.loads(path.read_text(encoding="utf-8-sig")))
    for key, value in cfg.items():
        if isinstance(value, str):
            cfg[key] = os.path.expandvars(value)
    for key in path_keys:
        if cfg.get(key):
            cfg[key] = resolve_path(path.parent, cfg[key])
    return cfg
