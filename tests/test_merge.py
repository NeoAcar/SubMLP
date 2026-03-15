import torch

from rsb.merge import merge_weight_mix
from rsb.models import ParentMLP, build_skinny_from_masks


def test_merge_weight_mix_only_updates_selected() -> None:
    parent = ParentMLP(in_dim=4, hidden_dims=[5], out_dim=3)
    mask = [torch.tensor([1, 0, 1, 0, 0], dtype=torch.bool)]
    skinny = build_skinny_from_masks(parent, mask)
    with torch.no_grad():
        skinny.hidden_layers[0].weight.fill_(2.0)
        skinny.hidden_layers[0].bias.fill_(1.0)
        skinny.output_layer.weight.fill_(0.5)
        skinny.output_layer.bias.fill_(0.25)

    before_hidden = parent.hidden_layers[0].weight.clone()
    before_out = parent.output_layer.weight.clone()

    merge_weight_mix(parent, skinny, mask, alpha=1.0)

    updated_hidden = parent.hidden_layers[0].weight[mask[0]]
    assert torch.allclose(updated_hidden, skinny.hidden_layers[0].weight)
    untouched_hidden = parent.hidden_layers[0].weight[~mask[0]]
    assert torch.allclose(untouched_hidden, before_hidden[~mask[0]])

    cols = mask[-1]
    assert torch.allclose(parent.output_layer.weight[:, cols], skinny.output_layer.weight)
    assert torch.allclose(parent.output_layer.weight[:, ~cols], before_out[:, ~cols])
