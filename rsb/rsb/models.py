"""Model definitions for Residual Subnet Boosting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


def _activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation {name}")
    return activations[name]()


class ParentMLP(nn.Module):
    """Dense parent MLP with optional LayerNorm."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        activation: str = "relu",
        layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.layernorm_enabled = layernorm
        dims = [in_dim, *hidden_dims, out_dim]
        self.hidden_layers = nn.ModuleList()
        self.hidden_norms = nn.ModuleList()
        for idx, (din, dout) in enumerate(zip(dims[:-2], dims[1:-1])):
            linear = nn.Linear(din, dout)
            nn.init.kaiming_uniform_(linear.weight, a=5 ** 0.5)
            nn.init.zeros_(linear.bias)
            self.hidden_layers.append(linear)
            if layernorm:
                ln = nn.LayerNorm(dout)
                self.hidden_norms.append(ln)
        self.output_layer = nn.Linear(dims[-2], dims[-1])
        nn.init.zeros_(self.output_layer.bias)
        self.activation = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_activations(x)
        return logits

    def forward_with_activations(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return logits and pre-activation outputs."""

        activations = []
        for idx, layer in enumerate(self.hidden_layers):
            x = layer(x)
            activations.append(x)
            if self.layernorm_enabled:
                x = self.hidden_norms[idx](x)
            x = self.activation(x)
        logits = self.output_layer(x)
        return logits, activations

    def hidden_linears(self) -> List[nn.Linear]:
        """List of hidden nn.Linear layers."""

        return list(self.hidden_layers)

    def all_linears(self) -> List[nn.Linear]:
        """List including hidden and output linear layers."""

        return [*self.hidden_layers, self.output_layer]

    def activation_outputs(self, pre_activations: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Compute post-activation outputs given pre-activations."""

        outputs: List[torch.Tensor] = []
        for idx, pre in enumerate(pre_activations):
            x = pre
            if self.layernorm_enabled:
                x = self.hidden_norms[idx](x)
            outputs.append(self.activation(x))
        return outputs


class SkinnyMLP(nn.Module):
    """Skinny MLP extracted from the parent."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        activation: str,
        layernorm: bool,
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.layernorm_enabled = layernorm
        self.hidden_layers = nn.ModuleList()
        self.hidden_norms = nn.ModuleList()
        prev_dim = in_dim
        for dim in hidden_dims:
            layer = nn.Linear(prev_dim, dim)
            self.hidden_layers.append(layer)
            if layernorm:
                self.hidden_norms.append(nn.LayerNorm(dim))
            prev_dim = dim
        self.output_layer = nn.Linear(prev_dim, out_dim)
        self.activation = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, layer in enumerate(self.hidden_layers):
            x = layer(x)
            if self.layernorm_enabled:
                x = self.hidden_norms[idx](x)
            x = self.activation(x)
        return self.output_layer(x)


def build_skinny_from_masks(parent: ParentMLP, masks: Sequence[torch.Tensor]) -> SkinnyMLP:
    """Construct a skinny network by slicing the parent weights with masks."""

    if len(masks) != len(parent.hidden_layers):
        raise ValueError("Number of masks must match hidden layers")
    device = parent.output_layer.weight.device
    selected_counts = [int(mask.sum().item()) for mask in masks]
    if any(count == 0 for count in selected_counts):
        raise ValueError("Masks must select at least one neuron per layer")

    skinny = SkinnyMLP(
        in_dim=parent.hidden_layers[0].in_features,
        hidden_dims=selected_counts,
        out_dim=parent.output_layer.out_features,
        activation=parent.activation_name,
        layernorm=parent.layernorm_enabled,
    ).to(device)

    prev_indices = None
    for idx, (mask, parent_layer, skinny_layer) in enumerate(
        zip(masks, parent.hidden_layers, skinny.hidden_layers)
    ):
        idxs = mask.nonzero(as_tuple=False).squeeze()
        if idxs.ndim == 0:
            idxs = idxs.unsqueeze(0)
        weight = parent_layer.weight[idxs]
        if prev_indices is not None:
            weight = weight[:, prev_indices]
        skinny_layer.weight.data.copy_(weight)
        skinny_layer.bias.data.copy_(parent_layer.bias[idxs])
        if parent.layernorm_enabled:
            parent_ln = parent.hidden_norms[idx]
            skinny_ln = skinny.hidden_norms[idx]
            skinny_ln.weight.data.copy_(parent_ln.weight[idxs])
            skinny_ln.bias.data.copy_(parent_ln.bias[idxs])
        prev_indices = idxs

    # Output layer slices columns corresponding to last hidden mask.
    last_indices = masks[-1].nonzero(as_tuple=False).squeeze()
    if last_indices.ndim == 0:
        last_indices = last_indices.unsqueeze(0)
    skinny.output_layer.weight.data.copy_(parent.output_layer.weight[:, last_indices])
    skinny.output_layer.bias.data.copy_(parent.output_layer.bias)

    return skinny
