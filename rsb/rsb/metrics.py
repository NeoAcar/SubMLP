"""Metrics helpers for RSB experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, r2_score


def classification_metrics(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute accuracy, macro-F1, and NLL."""

    with torch.no_grad():
        probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(probs, targets, reduction="mean").item()
        preds = probs.argmax(dim=-1)
        accuracy = (preds == targets).float().mean().item()
        macro_f1 = f1_score(targets.cpu().numpy(), preds.cpu().numpy(), average="macro")
    return {"accuracy": accuracy, "macro_f1": macro_f1, "nll": nll}


def regression_metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute regression metrics."""

    with torch.no_grad():
        mse = F.mse_loss(preds, targets).item()
        mae = F.l1_loss(preds, targets).item()
        r2 = r2_score(targets.cpu().numpy(), preds.cpu().numpy())
    return {"mse": mse, "mae": mae, "r2": r2}


def convergence_speed(
    history: Sequence[Tuple[int, float]],
    threshold: float,
) -> Optional[int]:
    """Return the first step where metric exceeds threshold."""

    for step, value in history:
        if value >= threshold:
            return step
    return None


def area_under_curve(history: Sequence[Tuple[int, float]]) -> float:
    """Compute trapezoidal area under a curve."""

    if not history:
        return 0.0
    steps = np.array([h[0] for h in history], dtype=np.float64)
    values = np.array([h[1] for h in history], dtype=np.float64)
    return float(np.trapz(values, steps))


@dataclass
class MetricHistory:
    """Track metric values over time."""

    name: str
    _history: List[Tuple[int, float]] = field(default_factory=list)

    def append(self, step: int, value: float) -> None:
        """Record a new observation."""

        self._history.append((step, value))

    def summary(self) -> Dict[str, float]:
        """Return aggregated statistics."""

        values = [v for _, v in self._history]
        if not values:
            return {"mean": 0.0, "last": 0.0}
        return {"mean": float(np.mean(values)), "last": float(values[-1])}

    def steps_to(self, threshold: float) -> Optional[int]:
        """Helper for convergence speed."""

        return convergence_speed(self._history, threshold)

    @property
    def history(self) -> List[Tuple[int, float]]:
        """Expose raw history."""

        return list(self._history)
