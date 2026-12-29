"""CUDA device detection, memory telemetry and seeding."""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from src.utils import load_config


def get_device(preference: str | None = None) -> torch.device:
    """cuda:0 when available, otherwise CPU."""
    pref = preference or load_config().get("device", "auto")
    if pref == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0" if pref == "auto" else pref)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def telemetry() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
                            "device": str(get_device())}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        info.update(device_name=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    memory_total_gb=round(total / 1e9, 2), memory_used_gb=round((total - free) / 1e9, 2),
                    process_peak_gb=round(torch.cuda.max_memory_allocated(0) / 1e9, 3))
    return info
