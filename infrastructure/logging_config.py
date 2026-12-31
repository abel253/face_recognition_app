"""Centralized structured logging to console and reports/app.log."""

from __future__ import annotations

import logging
from pathlib import Path

import config

_CONFIGURED = False


def get_logger(name: str = "faceid_ai") -> logging.Logger:
    """Return a configured logger writing locally to reports/app.log."""
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        root_logger = logging.getLogger("faceid_ai")
        root_logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        try:
            fh = logging.FileHandler(Path(config.LOG_FILE_PATH), encoding="utf-8")
            fh.setFormatter(fmt)
            root_logger.addHandler(fh)
        except OSError:
            pass
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root_logger.addHandler(sh)
        _CONFIGURED = True
    return logger
