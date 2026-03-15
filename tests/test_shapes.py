import pytest
import torch

from rsb.models import ParentMLP, build_skinny_from_masks


def test_build_skinny_shapes() -> None:
    parent = ParentMLP(in_dim=5, hidden_dims=[10, 8], out_dim=3)
    masks = [
        torch.tensor([1, 1, 0, 0, 1, 0, 1, 0, 0, 0], dtype=torch.bool),
        torch.tensor([1, 0, 1, 1, 0, 0, 0, 1], dtype=torch.bool),
    ]
    skinny = build_skinny_from_masks(parent, masks)

    assert skinny.hidden_layers[0].out_features == masks[0].sum().item()
    assert skinny.hidden_layers[1].out_features == masks[1].sum().item()
    assert skinny.output_layer.out_features == parent.output_layer.out_features

    x = torch.randn(4, 5)
    logits = skinny(x)
    assert logits.shape == (4, parent.output_layer.out_features)


def test_build_skinny_mask_mismatch() -> None:
    parent = ParentMLP(in_dim=4, hidden_dims=[6, 5], out_dim=2)
    masks = [torch.ones(5, dtype=torch.bool), torch.ones(5, dtype=torch.bool)]
    with pytest.raises(ValueError):
        build_skinny_from_masks(parent, masks)
