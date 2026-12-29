"""Device selection, mixed precision helpers, seeding and configuration loading."""
from __future__ import annotations

import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    path = path or os.environ.get("IAP_CONFIG") or ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def output_dir(cfg: Dict[str, Any], *parts: str) -> Path:
    """Return (and create) a directory under the centralized outputs/ store."""
    base = Path(os.environ.get("IAP_OUTPUTS") or cfg["paths"]["outputs"])
    if not base.is_absolute():
        base = ROOT / base
    path = base.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def gpu_name() -> Optional[str]:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def autocast(device: torch.device, enabled: bool = True):
    """Mixed precision context on CUDA, a no-op elsewhere."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def grad_scaler(device: torch.device, enabled: bool = True):
    return torch.amp.GradScaler("cuda", enabled=enabled and device.type == "cuda")


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
