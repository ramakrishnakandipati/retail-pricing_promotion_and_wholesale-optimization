"""CUDA device detection, VRAM telemetry and precision helpers for JAX and PyTorch.

GPU is mandatory unless the user explicitly sets ``CUDA_VISIBLE_DEVICES=""``.
Import this module (and call :func:`configure_env`) before importing JAX.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def cpu_requested() -> bool:
    return os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def configure_env() -> None:
    """Let JAX and Torch share one card; honour an explicit CPU request."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if cpu_requested():
        os.environ["JAX_PLATFORMS"] = "cpu"


def torch_device():
    import torch

    if cpu_requested():
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available to PyTorch. Set CUDA_VISIBLE_DEVICES="" to run on CPU.')
    return torch.device("cuda")


def require_jax_gpu() -> str:
    configure_env()
    import jax

    backend = jax.default_backend()
    if backend != "gpu" and not cpu_requested():
        raise RuntimeError(f'JAX backend is "{backend}", not GPU. Set CUDA_VISIBLE_DEVICES="" to run on CPU.')
    return backend


def nvidia_smi() -> dict:
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=30).strip().splitlines()[0]
        name, driver, total, used = [x.strip() for x in line.split(",")]
        return {"name": name, "driver": driver, "memory_total_mb": int(total), "memory_used_mb": int(used)}
    except Exception as exc:  # telemetry only: absence of nvidia-smi is recorded, not fatal
        return {"error": str(exc)}


def gpu_snapshot(include_jax: bool = True) -> dict:
    """Backend versions and peak VRAM of the *current process*."""
    info: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "cpu_requested": cpu_requested(),
                  "nvidia_smi": nvidia_smi()}
    try:
        import torch

        info["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                         "available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            info["torch"]["device"] = torch.cuda.get_device_name(0)
            info["torch"]["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except ImportError:
        info["torch"] = None
    if include_jax:
        configure_env()
        import jax

        devices = jax.devices()
        stats = (devices[0].memory_stats() or {}) if devices else {}
        info["jax"] = {"version": jax.__version__, "backend": jax.default_backend(),
                       "devices": [str(d) for d in devices],
                       "peak_allocated_mb": round(stats.get("peak_bytes_in_use", 0) / 2**20, 1)}
    return info


def audit(cfg: dict, stage: str, include_jax: bool = True) -> dict:
    """Merge a snapshot for ``stage`` into outputs/logs/gpu_memory_audit.json."""
    path = Path(cfg["paths"]["outputs"]) / "logs" / "gpu_memory_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {"stages": {}}
    snap = gpu_snapshot(include_jax)
    data["stages"][stage] = snap
    peaks = [s.get(lib, {}).get("peak_allocated_mb", 0) for s in data["stages"].values()
             for lib in ("torch", "jax") if s.get(lib)]
    data["peak_vram_mb"] = max(peaks, default=0)
    data["device_name"] = snap["nvidia_smi"].get("name")
    path.write_text(json.dumps(data, indent=2))
    return snap


if __name__ == "__main__":
    configure_env()
    from src.utils.config import ensure_dirs, load_config
    from src.utils.logging_utils import get_logger

    config = load_config()
    ensure_dirs(config)
    log = get_logger(config, "gpu_audit")
    torch_device()
    require_jax_gpu()
    result = audit(config, "startup")
    log.info("GPU audit: %s | torch %s (CUDA %s) | jax %s backend=%s", result["nvidia_smi"].get("name"),
             result["torch"]["version"], result["torch"]["cuda"], result["jax"]["version"],
             result["jax"]["backend"])
