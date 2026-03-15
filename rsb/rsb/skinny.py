"""Skinny subnet extraction and training utilities."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import RSBBlockConfig
from .models import ParentMLP, SkinnyMLP


@contextmanager
def frozen(model: torch.nn.Module) -> Iterable[None]:
    """Temporarily freeze model parameters."""

    requires_grad = [p.requires_grad for p in model.parameters()]
    for param in model.parameters():
        param.requires_grad_(False)
    try:
        yield
    finally:
        for param, req in zip(model.parameters(), requires_grad):
            param.requires_grad_(req)


def train_skinny(
    skinny: SkinnyMLP,
    parent: ParentMLP,
    train_loader: DataLoader,
    cfg: RSBBlockConfig,
    task: str,
    device: torch.device,
) -> Tuple[float, bool]:
    """Train the skinny network on residual targets.

    Returns
    -------
    last_loss: float
        Final minibatch loss after training (or inf if failed).
    success: bool
        Whether training completed without divergence.
    """

    skinny.to(device)
    parent_mode = parent.training
    parent.eval()
    initial_state = {k: v.clone() for k, v in skinny.state_dict().items()}
    lr = cfg.skinny_lr
    last_loss = float("inf")
    success = False

    for attempt in range(2):
        skinny.load_state_dict(initial_state)
        optimizer = torch.optim.AdamW(
            skinny.parameters(),
            lr=lr,
            weight_decay=cfg.skinny_weight_decay,
        )
        success = True
        with frozen(parent):
            skinny.train()
            for _epoch in range(cfg.skinny_train_epochs):
                for inputs, targets in train_loader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)

                    with torch.no_grad():
                        parent_logits = parent(inputs)
                    residual, loss_fn = _residual_and_loss(
                        parent_logits=parent_logits,
                        targets=targets,
                        task=task,
                        cfg=cfg,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    preds = skinny(inputs)
                    loss = loss_fn(preds, residual)

                    if torch.isnan(loss) or torch.isinf(loss):
                        success = False
                        break

                    loss.backward()
                    if cfg.grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(skinny.parameters(), cfg.grad_clip)
                    optimizer.step()
                    last_loss = float(loss.item())
                if not success:
                    break
        if success:
            break
        lr /= 10.0

    if parent_mode:
        parent.train()
    if not success:
        last_loss = float("inf")
    return last_loss, success


def _residual_and_loss(
    parent_logits: torch.Tensor,
    targets: torch.Tensor,
    task: str,
    cfg: RSBBlockConfig,
) -> Tuple[torch.Tensor, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Return residual targets and loss function."""

    if task == "cls":
        if cfg.residual_target == "logit_residual":
            probs = torch.softmax(parent_logits, dim=-1)
            one_hot = F.one_hot(targets, num_classes=parent_logits.size(-1)).float()
            residual = one_hot - probs
            return residual, lambda pred, tgt: F.mse_loss(pred, tgt)
        if cfg.residual_target == "label_residual":
            one_hot = F.one_hot(targets, num_classes=parent_logits.size(-1)).float()
            residual = one_hot - parent_logits
            return residual, lambda pred, tgt: F.mse_loss(pred, tgt)
        if cfg.residual_target == "kl_distill":
            tau = cfg.distill_tau
            alpha = cfg.distill_alpha

            def loss_fn(pred: torch.Tensor, _: torch.Tensor) -> torch.Tensor:
                ce = F.cross_entropy(pred, targets)
                student_log_probs = F.log_softmax(pred / tau, dim=-1)
                teacher_probs = torch.softmax(parent_logits / tau, dim=-1)
                kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
                return alpha * ce + (1 - alpha) * (tau ** 2) * kl

            return parent_logits.detach(), loss_fn
        raise ValueError(f"Unsupported residual target {cfg.residual_target} for classification")

    # Regression targets
    if targets.dim() == 1:
        targets = targets.unsqueeze(-1)
    residual = targets - parent_logits
    return residual, lambda pred, tgt: F.mse_loss(pred, tgt)
