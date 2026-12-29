"""Configuration, the centralized ``outputs/`` layout, logging and GPU diagnostics.

Call :func:`configure_env` before importing JAX. CUDA is used when available and the
code falls back to CPU otherwise; the chosen device is logged to
``outputs/logs/gpu_runtime.log``.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUBDIRS = ["data", "models", "feature_visualizations", "plots", "screenshots", "metrics", "logs"]


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("CROSSPROMO_CONFIG", ROOT / "configs" / "config.yaml"))
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    out = Path(os.environ.get("CROSSPROMO_OUTPUTS", cfg["paths"]["outputs"]))
    cfg["paths"]["outputs"] = str(out if out.is_absolute() else ROOT / out)
    return cfg


def out_dir(cfg: dict, name: str) -> Path:
    path = Path(cfg["paths"]["outputs"]) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_dirs(cfg: dict) -> None:
    for name in SUBDIRS:
        out_dir(cfg, name)


def get_logger(cfg: dict, stage: str, filename: str = "pipeline_run.log") -> logging.Logger:
    logger = logging.getLogger(f"crosspromo.{stage}")
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    for handler in (logging.FileHandler(out_dir(cfg, "logs") / filename, encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def cpu_forced(cfg: dict | None = None) -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return True
    return bool(cfg) and cfg.get("gpu", {}).get("use_gpu") is False


def configure_env(cfg: dict | None = None) -> None:
    """Let JAX and Torch share one card and honour an explicit CPU request."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if cpu_forced(cfg):
        os.environ["JAX_PLATFORMS"] = "cpu"


def torch_device(cfg: dict | None = None):
    import torch

    if not cpu_forced(cfg) and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def nvidia_smi() -> dict:
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=30).strip().splitlines()[0]
        name, driver, total, used, util = [x.strip() for x in line.split(",")]
        return {"name": name, "driver": driver, "memory_total_mb": int(total), "memory_used_mb": int(used),
                "utilization_pct": int(util)}
    except Exception as exc:  # telemetry only: a missing nvidia-smi is recorded, not fatal
        return {"error": str(exc)}


def device_report(cfg: dict) -> dict:
    """Snapshot of nvidia-smi, jax.devices() and the torch CUDA device for this process."""
    configure_env(cfg)
    import jax
    import torch

    device = torch_device(cfg)
    stats = jax.devices()[0].memory_stats() or {}
    return {"nvidia_smi": nvidia_smi(),
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(d) for d in jax.devices()],
            "jax_peak_mb": round(stats.get("peak_bytes_in_use", 0) / 2**20, 1),
            "torch_version": torch.__version__,
            "torch_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}


def log_gpu(cfg: dict, stage: str) -> dict:
    report = device_report(cfg)
    get_logger(cfg, "gpu", "gpu_runtime.log").info("%s | %s", stage, json.dumps(report))
    return report


def write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    config = load_config()
    ensure_dirs(config)
    log_gpu(config, "environment check")
