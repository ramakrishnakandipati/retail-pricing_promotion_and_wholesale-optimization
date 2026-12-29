"""Dual logger: readable console lines, JSON lines in ``outputs/logs/``."""
from __future__ import annotations

import json
import logging
import sys

from src.utils import load_config, out_dir


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        row = {"time": self.formatTime(record), "level": record.levelname, "logger": record.name,
               "message": record.getMessage()}
        if record.exc_info:
            row["exception"] = self.formatException(record.exc_info)
        return json.dumps(row)


def get_logger(name: str, filename: str = "pipeline.log", cfg: dict | None = None) -> logging.Logger:
    logger = logging.getLogger(f"offers.{name}")
    if logger.handlers:
        return logger
    cfg = cfg or load_config()
    to_file = logging.FileHandler(out_dir(cfg, "logs") / filename, encoding="utf-8")
    to_file.setFormatter(JsonFormatter())
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    logger.addHandler(to_file)
    logger.addHandler(console)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
