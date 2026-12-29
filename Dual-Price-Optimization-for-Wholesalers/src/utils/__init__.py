"""Configuration, output paths and JSON helpers shared by every module."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Read config/config.yaml (override the location with DUALPRICE_CONFIG)."""
    path = Path(os.environ.get("DUALPRICE_CONFIG", ROOT / "config" / "config.yaml"))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def out_dir(name: str) -> Path:
    """Return outputs/<name>, creating it if needed."""
    path = ROOT / "outputs" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
