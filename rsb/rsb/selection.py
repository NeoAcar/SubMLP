"""Neuron importance scoring and top-k selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import RSBBlockConfig
from .models import ParentMLP
from .utils import ensure_dir


@dataclass
class SelectionState:
    """Track EMA-smoothed scores and previous masks."""

    cfg: RSBBlockConfig
    hidden_dims: Sequence[int]
    device: torch.device
    save_dir: Optional[Path] = None
    scores: List[torch.Tensor] = None  # type: ignore[assignment]
    masks: Optional[List[torch.Tensor]] = None
    step: int = 0

    def __post_init__(self) -> None:
        self.scores = [
            torch.zeros(dim, device=self.device, dtype=torch.float32) for dim in self.hidden_dims
        ]
        if self.cfg.cache_scores and self.save_dir is not None:
            ensure_dir(self.save_dir)

    def update(self, raw_scores: Sequence[torch.Tensor]) -> None:
        """Update EMA scores with new observations."""

        if len(raw_scores) != len(self.scores):
            raise ValueError("Score length mismatch")
        beta = self.cfg.ema
        for idx, score in enumerate(raw_scores):
            incoming = score.detach().to(self.device)
            if self.step == 0:
                self.scores[idx] = incoming
            else:
                self.scores[idx] = beta * self.scores[idx] + (1.0 - beta) * incoming
        self.step += 1
        if self.cfg.cache_scores and self.save_dir is not None:
            self._save_scores()

    def select(self) -> List[torch.Tensor]:
        """Create boolean masks via configured top-k policy."""

        masks = []
        for idx, score in enumerate(self.scores):
            k = self._determine_k(idx, score.numel())
            mask = self._topk(score, k, self.masks[idx] if self.masks else None)
            masks.append(mask)
        self.masks = masks
        return masks

    def _determine_k(self, layer_idx: int, dim: int) -> int:
        if self.cfg.k_policy == "percent":
            percent_list = self.cfg.k_percent or [0.2] * len(self.hidden_dims)
            percent = percent_list[layer_idx]
            return min(dim, math.ceil(percent * dim))
        fixed_list = self.cfg.k_fixed or [max(1, dim // 2)] * len(self.hidden_dims)
        return min(dim, fixed_list[layer_idx])

    def _topk(self, scores: torch.Tensor, k: int, prev_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if k <= 0:
            return torch.zeros_like(scores, dtype=torch.bool)
        if k >= scores.numel():
            return torch.ones_like(scores, dtype=torch.bool)
        sorted_indices = torch.argsort(scores, descending=True)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if prev_mask is not None and self.cfg.selection_inertia > 0:
            prev_indices = prev_mask.nonzero(as_tuple=False).squeeze()
            if prev_indices.ndim == 0:
                prev_indices = prev_indices.unsqueeze(0)
            if prev_indices.numel() > 0:
                keep_prev = math.ceil(self.cfg.selection_inertia * k)
                prev_scores = scores[prev_indices]
                order = torch.argsort(prev_scores, descending=True)
                for idx in order[:keep_prev]:
                    mask[prev_indices[idx]] = True
        remaining = k - int(mask.sum().item())
        if remaining > 0:
            for idx in sorted_indices:
                if not mask[idx]:
                    mask[idx] = True
                    remaining -= 1
                    if remaining == 0:
                        break
        return mask

    def _save_scores(self) -> None:
        if self.save_dir is None:
            return
        arrays = {f"layer_{idx}": score.detach().cpu().numpy() for idx, score in enumerate(self.scores)}
        np.savez_compressed(self.save_dir / f"scores_step{self.step}.npz", **arrays)


def compute_importance_scores(
    model: ParentMLP,
    batch: Tuple[torch.Tensor, torch.Tensor],
    task: str,
    score_type: str,
) -> List[torch.Tensor]:
    """Compute raw per-layer scores from a minibatch."""

    inputs, targets = batch
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    targets = targets.to(device)

    model.zero_grad(set_to_none=True)
    logits, pre_acts = model.forward_with_activations(inputs)
    for tensor in pre_acts:
        tensor.retain_grad()

    if task == "cls":
        loss = F.cross_entropy(logits, targets)
    else:
        if targets.dim() == 1:
            targets = targets.unsqueeze(-1)
        loss = F.mse_loss(logits, targets)
    loss.backward()

    deltas = [tensor.grad.detach() for tensor in pre_acts]
    if score_type == "a_times_delta":
        activations = model.activation_outputs(pre_acts)
        scores = [
            torch.mean(torch.abs(act.detach()) * torch.abs(delta), dim=0) for act, delta in zip(activations, deltas)
        ]
    elif score_type == "grad_norm":
        scores = [torch.mean(torch.abs(delta), dim=0) for delta in deltas]
    elif score_type == "taylor":
        scores = []
        for layer in model.hidden_linears():
            grad = layer.weight.grad.detach()
            w = layer.weight.detach()
            scores.append(torch.abs((grad * w).sum(dim=1)))
    else:
        raise ValueError(f"Unsupported score type {score_type}")

    model.zero_grad(set_to_none=True)
    return [score.detach() for score in scores]
