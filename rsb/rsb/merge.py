"""Merge strategies for Residual Subnet Boosting."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .config import RSBBlockConfig
from .models import ParentMLP, SkinnyMLP

Batch = Tuple[torch.Tensor, torch.Tensor]


def merge_weight_mix(
    parent: ParentMLP,
    skinny: SkinnyMLP,
    masks: Sequence[torch.Tensor],
    alpha: float,
) -> None:
    """Blend skinny parameters into the parent using convex mixing."""

    with torch.no_grad():
        prev_indices: Optional[torch.Tensor] = None
        for idx, mask in enumerate(masks):
            selected = mask.nonzero(as_tuple=False).squeeze()
            if selected.ndim == 0:
                selected = selected.unsqueeze(0)
            selected = selected.to(device=parent.hidden_layers[idx].weight.device)
            parent_layer = parent.hidden_layers[idx]
            skinny_layer = skinny.hidden_layers[idx]
            if prev_indices is None:
                parent_layer.weight[selected] = (
                    (1 - alpha) * parent_layer.weight[selected]
                    + alpha * skinny_layer.weight
                )
            else:
                parent_slice = parent_layer.weight.index_select(0, selected)
                parent_slice[:, prev_indices] = (
                    (1 - alpha) * parent_slice[:, prev_indices]
                    + alpha * skinny_layer.weight
                )
                parent_layer.weight[selected] = parent_slice
            parent_layer.bias[selected] = (
                (1 - alpha) * parent_layer.bias[selected]
                + alpha * skinny_layer.bias
            )
            if parent.layernorm_enabled:
                parent_ln = parent.hidden_norms[idx]
                skinny_ln = skinny.hidden_norms[idx]
                parent_ln.weight[selected] = (
                    (1 - alpha) * parent_ln.weight[selected]
                    + alpha * skinny_ln.weight
                )
                parent_ln.bias[selected] = (
                    (1 - alpha) * parent_ln.bias[selected]
                    + alpha * skinny_ln.bias
                )
            prev_indices = selected.clone()

        cols = masks[-1].nonzero(as_tuple=False).squeeze()
        if cols.ndim == 0:
            cols = cols.unsqueeze(0)
        cols = cols.to(device=parent.output_layer.weight.device)
        parent_out = parent.output_layer
        skinny_out = skinny.output_layer
        parent_out.weight[:, cols] = (
            (1 - alpha) * parent_out.weight[:, cols]
            + alpha * skinny_out.weight
        )
        parent_out.bias.data.copy_(
            (1 - alpha) * parent_out.bias.data + alpha * skinny_out.bias.data
        )


def merge_function_add(
    parent: ParentMLP,
    skinny: SkinnyMLP,
    calibration_batches: Iterable[Batch],
    cfg: RSBBlockConfig,
    task: str,
    device: torch.device,
) -> torch.Tensor:
    """Perform function addition merge using ridge regression scaling."""

    parent.eval()
    skinny.eval()
    inputs, targets = _aggregate_batches(calibration_batches, device)
    with torch.no_grad():
        parent_logits = parent(inputs)
        skinny_logits = skinny(inputs)
    if task == "cls":
        y_star = F.one_hot(targets, num_classes=parent_logits.size(-1)).float()
    else:
        y_star = targets.float()
        if y_star.dim() == 1:
            y_star = y_star.unsqueeze(-1)
    residual = y_star - parent_logits
    numerator = torch.sum(skinny_logits * residual, dim=0)
    denominator = torch.sum(skinny_logits * skinny_logits, dim=0) + cfg.func_add_ridge
    beta = numerator / denominator

    target_logits = parent_logits + skinny_logits * beta

    parent.train()
    optimizer = torch.optim.SGD(parent.parameters(), lr=cfg.merge_alpha)
    optimizer.zero_grad()
    logits = parent(inputs)
    loss = F.mse_loss(logits, target_logits.detach())
    loss.backward()
    optimizer.step()
    return beta.detach()


def merge_distill(
    parent: ParentMLP,
    skinny: SkinnyMLP,
    calibration_batches: Iterable[Batch],
    cfg: RSBBlockConfig,
    task: str,
    device: torch.device,
) -> None:
    """Distill parent towards parent+skinny predictions."""

    parent.train()
    skinny.eval()
    optimizer = torch.optim.Adam(parent.parameters(), lr=cfg.merge_alpha)
    tau = cfg.distill_tau
    alpha = cfg.distill_alpha
    for inputs, targets in calibration_batches:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        with torch.no_grad():
            target_logits = parent(inputs) + skinny(inputs)
        logits = parent(inputs)
        if task == "cls":
            ce = F.cross_entropy(logits, targets)
            student = F.log_softmax(logits / tau, dim=-1)
            teacher = torch.softmax(target_logits / tau, dim=-1)
            kl = F.kl_div(student, teacher, reduction="batchmean")
            loss = alpha * ce + (1 - alpha) * (tau ** 2) * kl
        else:
            if targets.dim() == 1:
                targets = targets.unsqueeze(-1)
            loss = F.mse_loss(logits, target_logits.detach())
        loss.backward()
        optimizer.step()
        break  # single batch for efficiency


def _aggregate_batches(calibration_batches: Iterable[Batch], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate batches for calibration."""

    inputs_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    for inputs, targets in calibration_batches:
        inputs_list.append(inputs.to(device))
        targets_list.append(targets.to(device))
    if not inputs_list:
        raise ValueError("Calibration batches cannot be empty")
    inputs = torch.cat(inputs_list, dim=0)
    targets = torch.cat(targets_list, dim=0)
    return inputs, targets
