"""Load settings from config.yaml, with safe defaults."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "database": "data/library.sqlite",
    "library_folders": [],
    "pdf": {
        "header_footer_margin": 0.09,
        "header_footer_min_repeat": 0.3,
        "scanned_min_chars": 25,
        "scanned_min_image_cover": 0.4,
        "two_column_min_share": 0.5,
        "max_chunk_chars": 3000,
    },
}


@dataclass
class Config:
    database: Path
    library_folders: list[Path]
    pdf: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = Path(".")


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> Config:
    """Read config.yaml. Missing file or keys fall back to DEFAULTS."""
    data: dict[str, Any] = {}
    base_dir = Path.cwd()
    if path is not None:
        p = Path(path)
        base_dir = p.resolve().parent
        if p.exists():
            with open(p, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
    merged = _merge(DEFAULTS, data)
    db = Path(merged["database"])
    if not db.is_absolute():
        db = base_dir / db
    folders = [Path(f) for f in merged.get("library_folders") or []]
    return Config(database=db, library_folders=folders, pdf=merged["pdf"], base_dir=base_dir)
