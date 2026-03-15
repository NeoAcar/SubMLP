"""Dataset utilities for Residual Subnet Boosting."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch
from sklearn.datasets import make_moons
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from .config import DataConfig


DatasetReturn = Tuple[DataLoader, DataLoader, int, int, str]


def load_datasets(
    data_cfg: DataConfig,
    task: str,
    seed: int,
) -> DatasetReturn:
    """Return train/val loaders along with feature/target dimensions."""

    if ":" in data_cfg.dataset:
        loader = _load_custom(data_cfg.dataset)
        return loader(data_cfg, task, seed)
    if data_cfg.dataset == "toy2d":
        return _toy2d(data_cfg, task, seed)
    if data_cfg.dataset == "mnist":
        return _mnist(data_cfg, task)
    if data_cfg.dataset == "cifar10_tabular":
        return _cifar10_tabular(data_cfg, task)
    if data_cfg.dataset == "synthetic_reg":
        return _synthetic_regression(data_cfg, task, seed)
    raise ValueError(f"Unknown dataset {data_cfg.dataset}")


def _split_tensor_dataset(
    x: np.ndarray,
    y: np.ndarray,
    cfg: DataConfig,
    task: str,
) -> DatasetReturn:
    """Split arrays into torch DataLoaders."""

    num_samples = x.shape[0]
    split_idx = int(num_samples * cfg.train_val_split)
    x_train, x_val = x[:split_idx], x[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    x_train_t = torch.from_numpy(x_train).float()
    x_val_t = torch.from_numpy(x_val).float()

    if task == "cls":
        y_train_t = torch.from_numpy(y_train).long()
        y_val_t = torch.from_numpy(y_val).long()
        out_dim = int(y.max()) + 1
    else:
        y_train_t = torch.from_numpy(y_train).float()
        y_val_t = torch.from_numpy(y_val).float()
        out_dim = y_train_t.shape[-1]

    train_ds = TensorDataset(x_train_t, y_train_t)
    val_ds = TensorDataset(x_val_t, y_val_t)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    in_dim = x.shape[1]
    return train_loader, val_loader, in_dim, out_dim, task


def _toy2d(cfg: DataConfig, task: str, seed: int) -> DatasetReturn:
    """Synthetic 2D moons classification dataset."""

    if task != "cls":
        raise ValueError("toy2d dataset requires classification task")
    x, y = make_moons(n_samples=4000, noise=0.2, random_state=seed)
    perm = np.random.RandomState(seed).permutation(len(x))
    x, y = x[perm], y[perm]
    y = y.astype(np.int64)
    return _split_tensor_dataset(x, y, cfg, task)


def _mnist(cfg: DataConfig, task: str) -> DatasetReturn:
    """Flattened MNIST dataset."""

    if task != "cls":
        raise ValueError("mnist dataset requires classification task")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda t: t.view(-1))])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    val_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    in_dim = 28 * 28
    out_dim = 10
    return train_loader, val_loader, in_dim, out_dim, task


def _cifar10_tabular(cfg: DataConfig, task: str) -> DatasetReturn:
    """Flattened CIFAR-10 features for quick experiments."""

    if task != "cls":
        raise ValueError("cifar10_tabular dataset requires classification task")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda t: t.view(-1)),
    ])
    train_ds = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
    val_ds = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    in_dim = 32 * 32 * 3
    out_dim = 10
    return train_loader, val_loader, in_dim, out_dim, task


def _synthetic_regression(cfg: DataConfig, task: str, seed: int) -> DatasetReturn:
    """Random regression task with nonlinearities."""

    if task != "reg":
        raise ValueError("synthetic_reg dataset requires regression task")
    rng = np.random.RandomState(seed)
    n_samples = 5000
    in_dim = 16
    w = rng.randn(in_dim, 1)
    x = rng.randn(n_samples, in_dim)
    y = x @ w + 0.5 * np.sin(x.sum(axis=1, keepdims=True)) + 0.1 * rng.randn(n_samples, 1)
    return _split_tensor_dataset(x, y, cfg, task)


def _load_custom(path: str) -> Callable[[DataConfig, str, int], DatasetReturn]:
    """Load a custom dataset factory via module path."""

    module_name, func_name = path.split(":")
    module = importlib.import_module(module_name)
    fn = getattr(module, func_name)
    return fn
