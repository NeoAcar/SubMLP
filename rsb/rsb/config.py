"""Configuration handling for Residual Subnet Boosting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from omegaconf import OmegaConf


@dataclass
class DataConfig:
    """Dataset parameters."""

    dataset: str = "toy2d"
    batch_size: int = 128
    num_workers: int = 2
    train_val_split: float = 0.8


@dataclass
class ModelConfig:
    """Parent model architecture."""

    in_dim: int = 2
    hidden: List[int] = field(default_factory=lambda: [128, 64])
    out_dim: int = 2
    activation: str = "relu"
    layernorm: bool = False


@dataclass
class OptimizerConfig:
    """Optimizer and scheduler configuration."""

    opt: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    scheduler: Optional[str] = None


@dataclass
class LoggingConfig:
    """Logging and evaluation cadence."""

    log_interval: int = 50
    eval_interval: int = 200
    tb: bool = True


@dataclass
class TrainerConfig:
    """Parent training loop hyperparameters."""

    epochs: int = 50
    max_steps: Optional[int] = None
    amp: bool = False
    checkpoint_interval: int = 500
    early_stopping_patience: Optional[int] = None
    grad_clip: Optional[float] = None


@dataclass
class RSBBlockConfig:
    """Residual Subnet Boosting specific configuration."""

    enabled: bool = True
    T_inner: int = 100
    cycles: int = 5
    k_policy: str = "percent"
    k_percent: List[float] = field(default_factory=lambda: [0.2, 0.2])
    k_fixed: List[int] = field(default_factory=list)
    score: str = "a_times_delta"
    ema: float = 0.7
    skinny_train_epochs: int = 5
    skinny_lr: float = 1e-3
    skinny_weight_decay: float = 0.0
    residual_target: str = "logit_residual"
    merge_mode: str = "weight_mix"
    merge_alpha: float = 0.5
    func_add_ridge: float = 1e-3
    distill_tau: float = 1.5
    distill_alpha: float = 0.5
    reset_optim_states: bool = True
    warmup_steps: int = 100
    grad_clip: Optional[float] = None
    selection_inertia: float = 0.0
    cache_scores: bool = False


@dataclass
class RSBConfig:
    """Top-level configuration container."""

    seed: int = 42
    device: str = "cuda"
    task: str = "cls"
    save_dir: str = "experiments/runs/latest"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    rsb: RSBBlockConfig = field(default_factory=RSBBlockConfig)


def load_config(path: Optional[Path | str] = None, overrides: Optional[Sequence[str]] = None) -> RSBConfig:
    """Load configuration from a YAML file and optional CLI overrides."""

    base = OmegaConf.structured(RSBConfig)
    if path is not None:
        file_cfg = OmegaConf.load(Path(path))
        base = OmegaConf.merge(base, file_cfg)
    if overrides:
        override_cfg = OmegaConf.from_dotlist(list(overrides))
        base = OmegaConf.merge(base, override_cfg)
    cfg: RSBConfig = OmegaConf.to_object(base)  # type: ignore[assignment]
    validate_config(cfg)
    return cfg


def validate_config(cfg: RSBConfig) -> None:
    """Validate consistency constraints."""

    hidden_layers = len(cfg.model.hidden)
    if cfg.task not in {"cls", "reg"}:
        raise ValueError(f"Unsupported task: {cfg.task}")
    if cfg.rsb.k_policy not in {"percent", "fixed_per_layer"}:
        raise ValueError(f"Unknown k_policy: {cfg.rsb.k_policy}")
    if cfg.rsb.score not in {"a_times_delta", "grad_norm", "taylor"}:
        raise ValueError(f"Unknown score method: {cfg.rsb.score}")
    if cfg.rsb.merge_mode not in {"weight_mix", "func_add", "distill_merge"}:
        raise ValueError(f"Unknown merge mode: {cfg.rsb.merge_mode}")
    if cfg.rsb.residual_target not in {"logit_residual", "label_residual", "kl_distill"}:
        raise ValueError(f"Unknown residual target: {cfg.rsb.residual_target}")
    if cfg.rsb.ema < 0 or cfg.rsb.ema > 1:
        raise ValueError("EMA must be within [0, 1]")
    if cfg.rsb.selection_inertia < 0 or cfg.rsb.selection_inertia > 1:
        raise ValueError("Selection inertia must be within [0, 1]")
    if cfg.rsb.k_policy == "percent" and len(cfg.rsb.k_percent) not in {0, hidden_layers}:
        raise ValueError("k_percent length must match number of hidden layers or be empty")
    if cfg.rsb.k_policy == "fixed_per_layer" and len(cfg.rsb.k_fixed) not in {0, hidden_layers}:
        raise ValueError("k_fixed length must match number of hidden layers or be empty")
    if cfg.model.out_dim <= 0 or cfg.model.in_dim <= 0:
        raise ValueError("Input and output dimensions must be positive")
    if any(h <= 0 for h in cfg.model.hidden):
        raise ValueError("Hidden layer sizes must be positive")
    if cfg.data.train_val_split <= 0 or cfg.data.train_val_split >= 1:
        raise ValueError("train_val_split must be in (0, 1)")


def save_config(cfg: RSBConfig, path: Path | str) -> None:
    """Persist configuration to disk."""

    structured = OmegaConf.structured(cfg)
    OmegaConf.save(structured, Path(path))
