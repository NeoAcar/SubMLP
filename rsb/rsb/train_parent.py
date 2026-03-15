"""Parent training loop utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .config import RSBConfig
from .metrics import classification_metrics, regression_metrics
from .models import ParentMLP


def build_parent_model(cfg: RSBConfig) -> ParentMLP:
    """Instantiate the parent MLP from configuration."""

    model = ParentMLP(
        in_dim=cfg.model.in_dim,
        hidden_dims=cfg.model.hidden,
        out_dim=cfg.model.out_dim,
        activation=cfg.model.activation,
        layernorm=cfg.model.layernorm,
    )
    return model


def build_optimizer(cfg: RSBConfig, model: ParentMLP) -> Optimizer:
    """Create optimizer based on configuration."""

    if cfg.optimizer.opt == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
        )
    if cfg.optimizer.opt == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.optimizer.lr,
            momentum=cfg.optimizer.momentum,
            weight_decay=cfg.optimizer.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer {cfg.optimizer.opt}")


@dataclass
class StepResult:
    """Summary of a single training step."""

    loss: float
    step: int
    epoch: int


class ParentTrainer:
    """Lightweight trainer that exposes a step/eval API."""

    def __init__(
        self,
        cfg: RSBConfig,
        model: ParentMLP,
        optimizer: Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        writer=None,
    ) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.writer = writer
        self.scheduler = None
        self.global_step = 0
        self.epoch = 0
        self._train_iter = iter(self.train_loader)
        self.amp_enabled = cfg.trainer.amp and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled)

    def step(self) -> StepResult:
        """Perform a single optimizer step."""

        self.model.train()
        inputs, targets = self._next_batch()
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=self.amp_enabled):
            logits = self.model(inputs)
            loss = self._loss(logits, targets)

        self.scaler.scale(loss).backward()
        if self.cfg.trainer.grad_clip is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.trainer.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.scheduler is not None:
            self.scheduler.step()

        loss_value = float(loss.item())
        self.global_step += 1

        if self.writer:
            self.writer.add_scalar("train/loss", loss_value, self.global_step)

        return StepResult(loss=loss_value, step=self.global_step, epoch=self.epoch)

    def evaluate(self) -> Dict[str, float]:
        """Run validation."""

        self.model.eval()
        losses: List[float] = []
        metrics_accum: Dict[str, List[float]] = {}
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                logits = self.model(inputs)
                loss = self._loss(logits, targets)
                losses.append(loss.item())
                if self.cfg.task == "cls":
                    metrics = classification_metrics(logits, targets)
                else:
                    metrics = regression_metrics(logits, targets)
                for key, value in metrics.items():
                    metrics_accum.setdefault(key, []).append(value)
        results = {key: float(sum(values) / len(values)) for key, values in metrics_accum.items()}
        results["val_loss"] = float(sum(losses) / max(len(losses), 1))
        if self.writer:
            for key, value in results.items():
                self.writer.add_scalar(f"val/{key}", value, self.global_step)
        return results

    def state_dict(self) -> Dict[str, any]:
        """Return checkpoint state."""

        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.global_step,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: Dict[str, any]) -> None:
        """Restore from checkpoint."""

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.global_step = state["step"]
        self.epoch = state["epoch"]

    def sample_batches(self, n: int) -> List[Batch]:
        """Return n batches from the training iterator (without gradient)."""

        it = iter(self.train_loader)
        batches: List[Batch] = []
        for _ in range(n):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(self.train_loader)
                batch = next(it)
            batches.append(batch)
        return batches

    def _next_batch(self) -> Batch:
        try:
            batch = next(self._train_iter)
        except StopIteration:
            self._train_iter = iter(self.train_loader)
            batch = next(self._train_iter)
            self.epoch += 1
        return batch

    def _loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.cfg.task == "cls":
            return F.cross_entropy(logits, targets)
        if targets.dim() == 1:
            targets = targets.unsqueeze(-1)
        return F.mse_loss(logits, targets)


Batch = Tuple[torch.Tensor, torch.Tensor]
