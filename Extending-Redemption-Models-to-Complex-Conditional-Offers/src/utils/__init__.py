"""Configuration, the ``outputs/`` layout, seeding and JSON helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBDIRS = ["data", "models", "plots", "feature_visualizations", "screenshots", "metrics", "logs"]


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("OFFER_CONFIG", ROOT / "config" / "config.yaml"))
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    out = Path(os.environ.get("OFFER_OUTPUTS", cfg["paths"]["outputs"]))
    cfg["paths"]["outputs"] = str(out if out.is_absolute() else ROOT / out)
    return cfg


def out_dir(cfg: dict, name: str) -> Path:
    path = Path(cfg["paths"]["outputs"]) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_dirs(cfg: dict) -> None:
    for name in SUBDIRS:
        out_dir(cfg, name)


def seed_everything(seed: int = 42) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` (CPU and CUDA)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_plain), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
