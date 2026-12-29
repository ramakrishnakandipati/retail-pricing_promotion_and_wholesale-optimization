"""Human-readable stage logger (pipeline_run.log) and structured JSONL writers."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path


def get_logger(cfg: dict, stage: str) -> logging.Logger:
    logger = logging.getLogger(f"graphcar.{stage}")
    if logger.handlers:
        return logger
    log_dir = Path(cfg["paths"]["outputs"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    for handler in (logging.FileHandler(log_dir / "pipeline_run.log", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


class JsonlWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **record) -> None:
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=float) + "\n")
