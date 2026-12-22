# src/monitoring.py
"""Logging structuré pour tracer chaque étape du pipeline RAG."""

import logging
import time
from contextlib import contextmanager
from typing import Optional


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def log_step(logger: logging.Logger, step: str, extra: Optional[dict] = None):
    """Context manager qui mesure et logue la durée d'une étape du pipeline."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        info = f"{step} | {elapsed_ms:.1f}ms"
        if extra:
            info += " | " + " | ".join(f"{k}={v}" for k, v in extra.items())
        logger.info(info)
