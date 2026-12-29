"""CUDA/CPU detection and telemetry."""
from __future__ import annotations

import os

import torch


def get_device(cfg: dict | None = None) -> torch.device:
    forced_cpu = os.environ.get("CUDA_VISIBLE_DEVICES") == "" or (cfg or {}).get("gpu", {}).get("use_gpu") is False
    return torch.device("cuda" if not forced_cpu and torch.cuda.is_available() else "cpu")


def telemetry(cfg: dict | None = None) -> dict:
    device = get_device(cfg)
    info = {"device": device.type, "cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "gpu_name": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        info.update(gpu_name=torch.cuda.get_device_name(0), gpu_memory_total_gb=round(total / 2**30, 1),
                    gpu_memory_free_gb=round(free / 2**30, 1))
    return info
