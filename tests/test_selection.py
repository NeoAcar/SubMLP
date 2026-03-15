import torch

from rsb.config import RSBBlockConfig
from rsb.models import ParentMLP
from rsb.selection import SelectionState, compute_importance_scores


def test_compute_importance_score_shapes() -> None:
    parent = ParentMLP(in_dim=4, hidden_dims=[6], out_dim=3)
    batch = (torch.randn(16, 4), torch.randint(0, 3, (16,)))
    scores = compute_importance_scores(parent, batch, "cls", "a_times_delta")
    assert len(scores) == 1
    assert scores[0].shape == (6,)


def test_selection_inertia_preserves_previous() -> None:
    cfg = RSBBlockConfig(
        enabled=True,
        T_inner=1,
        cycles=1,
        k_policy="percent",
        k_percent=[0.5],
        ema=0.0,
        selection_inertia=0.5,
    )
    state = SelectionState(cfg=cfg, hidden_dims=[6], device=torch.device("cpu"))
    first_scores = [torch.tensor([10, 9, 8, 7, 6, 5], dtype=torch.float32)]
    state.update(first_scores)
    masks_t0 = state.select()
    second_scores = [torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float32)]
    state.update(second_scores)
    masks_t1 = state.select()
    retained = (masks_t0[0] & masks_t1[0]).sum().item()
    assert retained >= 2  # ceil(0.5 * k) with k=3
