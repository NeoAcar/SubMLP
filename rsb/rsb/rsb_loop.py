"""RSB orchestration loop."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from .config import RSBConfig, load_config
from .data import load_datasets
from .merge import merge_distill, merge_function_add, merge_weight_mix
from .models import build_skinny_from_masks
from .selection import SelectionState, compute_importance_scores
from .skinny import train_skinny
from .train_parent import ParentTrainer, build_optimizer, build_parent_model
from .utils import ensure_dir, get_device, save_checkpoint, set_seed, setup_logger, tensorboard_writer


class WarmupController:
    """Linear learning-rate warmup after merges."""

    def __init__(self, optimizer: torch.optim.Optimizer, steps: int) -> None:
        self.optimizer = optimizer
        self.steps = steps
        self.counter = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self._active = False

    def reset(self) -> None:
        if self.steps <= 0:
            self._active = False
            return
        self._active = True
        self.counter = 0
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * 0.1

    def step(self) -> None:
        if not self._active:
            return
        self.counter += 1
        scale = min(1.0, self.counter / max(1, self.steps))
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * scale
        if self.counter >= self.steps:
            self._active = False

    def active(self) -> bool:
        return self._active


def run_rsb(cfg: RSBConfig) -> Dict[str, float]:
    """Execute full Residual Subnet Boosting training."""

    logger = setup_logger()
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    run_dir = ensure_dir(Path(cfg.save_dir))
    writer = tensorboard_writer(run_dir / "tb", cfg.logging.tb)

    train_loader, val_loader, in_dim, out_dim, task = load_datasets(cfg.data, cfg.task, cfg.seed)
    cfg.model.in_dim = in_dim
    cfg.model.out_dim = out_dim
    cfg.task = task

    model = build_parent_model(cfg)
    optimizer = build_optimizer(cfg, model)
    trainer = ParentTrainer(cfg, model, optimizer, train_loader, val_loader, device, writer)
    warmup = WarmupController(optimizer, cfg.rsb.warmup_steps)
    selection_state = SelectionState(
        cfg=cfg.rsb,
        hidden_dims=cfg.model.hidden,
        device=device,
        save_dir=run_dir / "scores" if cfg.rsb.cache_scores else None,
    )

    best_val = float("inf")
    eval_history: List[Dict[str, float]] = []

    total_cycles = cfg.rsb.cycles if cfg.rsb.enabled else 0
    logger.info("Starting training: cycles=%d, T_inner=%d", total_cycles, cfg.rsb.T_inner)

    max_steps = cfg.trainer.max_steps or cfg.trainer.epochs * len(train_loader)

    while trainer.global_step < max_steps:
        warmup.step()
        step_result = trainer.step()
        if step_result.step % cfg.logging.log_interval == 0:
            logger.info("step=%d loss=%.4f", step_result.step, step_result.loss)
        if step_result.step % cfg.logging.eval_interval == 0:
            metrics = trainer.evaluate()
            eval_history.append(metrics)
            logger.info("val metrics %s", metrics)
            best_val = min(best_val, metrics["val_loss"])

        if not cfg.rsb.enabled:
            continue

        if step_result.step % cfg.rsb.T_inner != 0:
            continue

        logger.info("RSB cycle at step %d", step_result.step)

        scoring_batch = next(iter(train_loader))
        scores = compute_importance_scores(trainer.model, scoring_batch, cfg.task, cfg.rsb.score)
        selection_state.update(scores)
        masks = selection_state.select()
        if not any(mask.sum().item() > 0 for mask in masks):
            logger.warning("All masks empty; skipping RSB cycle.")
            continue

        try:
            skinny = build_skinny_from_masks(trainer.model, masks)
        except ValueError as err:
            logger.warning("Skipping skinny build: %s", err)
            continue

        skinny_loss, success = train_skinny(
            skinny=skinny,
            parent=trainer.model,
            train_loader=train_loader,
            cfg=cfg.rsb,
            task=cfg.task,
            device=device,
        )
        if not success:
            logger.warning("Skinny training diverged; skipping merge.")
            continue

        logger.info("Skinny trained with loss %.4f", skinny_loss)
        backup_state = deepcopy(trainer.model.state_dict())
        try:
            if cfg.rsb.merge_mode == "weight_mix":
                merge_weight_mix(trainer.model, skinny, masks, cfg.rsb.merge_alpha)
                delta = cfg.rsb.merge_alpha
            elif cfg.rsb.merge_mode == "func_add":
                calib_batches = trainer.sample_batches(2)
                beta = merge_function_add(
                    trainer.model,
                    skinny,
                    calib_batches,
                    cfg.rsb,
                    cfg.task,
                    device,
                )
                delta = float(beta.abs().mean().item())
            else:
                calib_batches = trainer.sample_batches(1)
                merge_distill(
                    trainer.model,
                    skinny,
                    calib_batches,
                    cfg.rsb,
                    cfg.task,
                    device,
                )
                delta = cfg.rsb.distill_alpha
            logger.info("Merge applied, metric delta %.4f", delta)
        except Exception as err:  # pragma: no cover - defensive rollback
            logger.error("Merge failed: %s; rolling back.", err)
            trainer.model.load_state_dict(backup_state)
            continue

        if cfg.rsb.reset_optim_states:
            trainer.optimizer.state.clear()
        warmup.reset()

        post_metrics = trainer.evaluate()
        eval_history.append(post_metrics)
        logger.info("Post-merge metrics %s", post_metrics)
        if writer:
            writer.add_scalar("rsb/skinny_loss", skinny_loss, step_result.step)
            writer.add_scalar("rsb/delta_val", post_metrics["val_loss"], step_result.step)
            writer.add_scalar("rsb/alpha_or_beta", delta, step_result.step)
        best_val = min(best_val, post_metrics["val_loss"])

    checkpoint_path = run_dir / "final.pt"
    save_checkpoint(
        checkpoint_path,
        {
            "model": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "config": cfg,
            "eval_history": eval_history,
        },
    )
    if writer:
        writer.close()
    logger.info("Training finished; best val=%.4f; checkpoint=%s", best_val, checkpoint_path)
    return {
        "best_val": best_val,
        "eval_history": eval_history,
        "steps": trainer.global_step,
    }
