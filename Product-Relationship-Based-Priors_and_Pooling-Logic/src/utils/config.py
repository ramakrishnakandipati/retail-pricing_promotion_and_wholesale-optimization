"""Configuration loading, scenario overrides and the centralized outputs/ layout."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBDIRS = ["data", "graph", "models", "feature_visualizations", "plots",
           "metrics", "screenshots", "logs"]


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load config.yaml. ``GRAPHCAR_SCENARIO`` selects an override block whose
    artifacts go to outputs/scenarios/<name>/."""
    path = Path(path or os.environ.get("GRAPHCAR_CONFIG", ROOT / "configs" / "config.yaml"))
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    scenario = os.environ.get("GRAPHCAR_SCENARIO", "")
    out = Path(cfg["paths"]["outputs"])
    if not out.is_absolute():
        out = ROOT / out
    if scenario:
        cfg = _merge(cfg, cfg["scenarios"][scenario])
        out = out / "scenarios" / scenario
    cfg["scenario"] = scenario
    cfg["paths"]["outputs"] = str(out)
    return cfg


def out_dir(cfg: dict, name: str) -> Path:
    path = Path(cfg["paths"]["outputs"]) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_dirs(cfg: dict) -> None:
    for name in SUBDIRS:
        out_dir(cfg, name)
