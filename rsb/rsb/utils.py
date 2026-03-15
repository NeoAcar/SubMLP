"""Utility helpers for logging, seeding, and checkpoint management."""

from __future__ import annotations

import logging
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterator, Optional

import numpy as np
import torch
from rich.logging import RichHandler


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch RNGs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str: str) -> torch.device:
    """Resolve device string into a torch.device."""

    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def ensure_dir(path: Path | str) -> Path:
    """Create directory if it does not exist."""

    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def setup_logger(name: str = "rsb", level: int = logging.INFO) -> logging.Logger:
    """Configure a Rich-based logger."""

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True)],
    )
    return logging.getLogger(name)


def tensorboard_writer(save_dir: Path | str, enabled: bool):
    """Create a TensorBoard SummaryWriter safely."""

    if not enabled:
        return None
    from torch.utils.tensorboard import SummaryWriter  # lazy import

    ensure_dir(save_dir)
    return SummaryWriter(str(save_dir))


def save_checkpoint(path: Path | str, state: Dict[str, Any]) -> None:
    """Persist training state to disk."""

    ensure_dir(Path(path).parent)
    torch.save(state, path)


def load_checkpoint(path: Path | str) -> Dict[str, Any]:
    """Load a serialized checkpoint."""

    return torch.load(path, map_location="cpu")


@contextmanager
def log_time(message: str, logger: Optional[logging.Logger] = None) -> Iterator[None]:
    """Context manager that logs execution time."""

    logger = logger or logging.getLogger("rsb")
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        logger.debug("%s in %.3fs", message, elapsed)


@dataclass
class RunningAverage:
    """Accumulate a running average."""

    value: float = 0.0
    steps: int = 0

    def update(self, val: float, count: int = 1) -> None:
        """Update with new value."""

        self.value = (self.value * self.steps + val * count) / (self.steps + count)
        self.steps += count
