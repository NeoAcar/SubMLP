# Residual Subnet Boosting (RSB) — Full Implementation Plan (Agent‑Executable Specification)

This document is a **coding specification** for an AI agent to implement **Residual Subnet Boosting (RSB)** end‑to‑end in PyTorch. It defines goals, scope, APIs, folder structure, coding standards, and deliverables. Follow it line‑by‑line. If ambiguity arises, prefer clarity, testability, and reproducibility.

---

## 0) Executive Summary

**Idea:** Train a parent MLP normally for T steps. Then, at intervals, compute **neuron importance** per layer, extract a **skinny sub‑MLP** (top‑k neurons per layer with their fan‑in/out), **train the skinny network against the current residual**, and **merge** the improvement back into the parent. Repeat until convergence.

**Why:** Focus compute on the most “useful” subspace (highest salience neurons), producing faster convergence and potentially better generalization for the same wall‑clock.

**Core Loop (high level):**
1. Train parent for `T_inner` steps.
2. Compute per‑layer importance scores `s_j` (EMA‑smoothed).
3. Choose top‑k neurons per layer; **build** a skinny child by slicing weights/biases.
4. Freeze parent; **train** skinny for E epochs vs residual targets (classification: logit residual; regression: label residual).
5. **Merge** skinny back into parent using one of the supported strategies.
6. Optionally reset optimizer states for touched layers and warm up LR.
7. Repeat **C** cycles or until validation improvements plateau.

---

## 1) Scope and Non‑Goals

**In scope:**
- PyTorch implementation for **dense MLPs** (LayerNorm optional, no BatchNorm).
- Tasks: **binary/multiclass classification** and **regression**.
- Multiple merge modes: **weight mixing**, **function addition**, **distillation merge**.
- Importance scoring: **|a⊙δ|** (default), **grad‑norm**, **first‑order Taylor**.
- Config‑driven experiments, logging, checkpoints, evaluation, and ablations.

**Out of scope (v1):**
- CNN/Transformer backbones (can be extended later).
- Quantization and structured hardware pruning (leave stubs).

---

## 2) Repository Layout (create exactly)

```
rsb/
  README.md
  pyproject.toml           # PEP 621; use uv/poetry or setuptools
  requirements.txt
  rsb/
    __init__.py
    config.py              # dataclasses + OmegaConf loader
    models.py              # ParentMLP, SkinnyMLP builders
    selection.py           # importance scoring + top-k selection + EMA
    skinny.py              # build_skinny(), train_skinny()
    merge.py               # merge strategies
    train_parent.py        # parent training loop
    rsb_loop.py            # outer RSB orchestration
    data.py                # toy datasets + plug-in interface
    metrics.py             # classification/regression metrics
    utils.py               # seeding, logging, checkpoint
    cli.py                 # main entrypoint
  experiments/
    cfgs/
      mnist_cls.yaml
      toy_regression.yaml
      cifar10_tabular.yaml  # tabularized CIFAR features (for demo)
    runs/                   # outputs
  tests/
    test_shapes.py
    test_selection.py
    test_merge.py
    test_end2end.py
```

---

## 3) Environment & Dependencies

- Python ≥ 3.10, PyTorch ≥ 2.3, CUDA if available.
- Hydra or OmegaConf (choose **OmegaConf** minimal), tqdm, numpy, scikit‑learn (metrics), rich (logging).
- Optional: tensorboard.

`requirements.txt` (baseline):
```
torch>=2.3.0
torchvision>=0.18.0
omegaconf>=2.3.0
numpy>=1.26
scikit-learn>=1.4
tqdm>=4.66
rich>=13.7
tensorboard>=2.16
```

---

## 4) Configuration Schema (OmegaConf + dataclasses)

**File:** `rsb/config.py`

- Global fields:
  - `seed: int`
  - `device: str`  # "cuda" or "cpu"
  - `task: str`    # "cls" | "reg"
  - `save_dir: str`
- Data:
  - `dataset: str`  # "toy2d", "mnist", "synthetic_reg"
  - `batch_size: int`
  - `num_workers: int`
  - `train_val_split: float`
- Model (parent):
  - `in_dim: int`, `hidden: List[int]`, `out_dim: int`
  - `activation: str`  # "relu"|"gelu"|"tanh"|"silu"
  - `layernorm: bool`
- Optimizer/Scheduler (parent):
  - `opt: str`     # "adamw"|"sgd"
  - `lr: float`, `weight_decay: float`, `momentum: float (opt=sgd)`
  - `scheduler: str|None`
- **RSB block:**
  - `enabled: bool`
  - `T_inner: int`             # parent steps between RSB
  - `cycles: int`              # number of RSB cycles
  - `k_policy: str`            # "percent"|"fixed_per_layer"
  - `k_percent: List[float]`   # per-layer percentages (0..1), len = num hidden layers
  - `k_fixed: List[int]`       # alternative fixed k per layer
  - `score: str`               # "a_times_delta"|"grad_norm"|"taylor"
  - `ema: float`               # 0..1, e.g., 0.7
  - `skinny_train_epochs: int`
  - `skinny_lr: float`
  - `skinny_weight_decay: float`
  - `residual_target: str`     # "logit_residual"|"label_residual"|"kl_distill"
  - `merge_mode: str`          # "weight_mix"|"func_add"|"distill_merge"
  - `merge_alpha: float`       # 0<α≤1 (weight_mix)
  - `func_add_ridge: float`    # λ for ridge LS (func_add)
  - `distill_tau: float`       # temperature (distill)
  - `distill_alpha: float`     # hard/soft balance
  - `reset_optim_states: bool`
  - `warmup_steps: int`
  - `grad_clip: float|None`
  - `selection_inertia: float` # union with previous selection ratio 0..1
- Logging:
  - `log_interval: int`, `eval_interval: int`
  - `tb: bool`

Provide validation and defaults.

---

## 5) Models

**File:** `rsb/models.py`

- `ParentMLP(nn.Module)`: list of Linear + activation (+ optional LayerNorm before activation); final layer is Linear to `out_dim`. Store **layer indices** and provide helpers:
  - `hidden_linears() -> List[nn.Linear]`
  - `all_linears() -> List[nn.Linear]` (including output)
  - `forward_with_activations(x) -> (logits, activations_per_layer)` where activations are **pre-activation outputs** from hidden linears.
- `build_skinny_from_masks(parent: ParentMLP, masks: List[BoolTensor]) -> SkinnyMLP`
  - `masks[l]` is Bool `[hidden_dim_l]` for output neurons of hidden layer `l`.
  - Slice **[out, in]** consistently. For the first hidden layer, slice rows by `mask[0]`; for subsequent layers, slice rows by `mask[l]` and columns by `mask[l-1]`. For output layer, slice **columns** by `mask[-1]` only.
  - Copy weights/biases into the skinny network’s layers.
- `SkinnyMLP(nn.Module)`: structurally matches the sliced parent. Use the same activation.

**Testing:** `tests/test_shapes.py` ensures dimensions align for arbitrary masks.

---

## 6) Importance Scoring and Selection

**File:** `rsb/selection.py`

- Hooks or manual graph: compute per‑sample activations `a` and backprop deltas `δ` for each hidden layer after one backward pass on a minibatch.
- Scores:
  - `"a_times_delta"`: `mean(abs(a) * abs(delta), dim=batch)` per neuron
  - `"grad_norm"`: `mean(abs(delta), dim=batch)` per neuron
  - `"taylor"`: `mean(abs((W * grad_w).sum(dim=1)))` (approx first‑order loss change)
- Apply EMA: `s_new = ema*s_prev + (1-ema)*s_batch`
- **Top‑k policy:**
  - `"percent"`: `k_l = ceil(p_l * dim_l)`
  - `"fixed_per_layer"`: `k_l = given`
- **Selection inertia:** allow union with previous indices: given `ratio ρ`, take `ceil(ρ*k_l)` from previous mask (if available) and `k_l - ceil(ρ*k_l)` from new top‑k (dedup).

**Outputs:** list of Bool masks per hidden layer; cache latest scores to disk (npz) for debugging.

---

## 7) Skinny Training Against Residual

**File:** `rsb/skinny.py`

- **Targets:**
  - `task="cls", residual_target="logit_residual"`:
    - Compute `p_parent = softmax(logits_parent)` and `r = y_onehot - p_parent`  (== `-∂CE/∂logits`).
    - Train skinny to predict **r** with MSE loss on logits space: `L = MSE(h_phi(x), r)`.
  - `"kl_distill"`:
    - Teacher = parent (frozen). Loss = `α*CE(y, h_phi(x)) + (1-α)*τ^2*KL(soft_parent/τ || soft_child/τ)`.
  - Regression: `r = y - f_parent(x)`, loss `MSE(h_phi(x), r)`.
- Optimizer: AdamW(lr=`skinny_lr`, wd=`skinny_weight_decay`). Train for `skinny_train_epochs` over the **same train loader** while parent is in `eval()` and **frozen**.
- Return trained skinny and optional last loss.

---

## 8) Merge Strategies

**File:** `rsb/merge.py`

Implement all three:

1) **Weight mixing** (`merge_alpha`):
   - For hidden layers: overwrite the **selected rows/cols** in the parent’s weight/bias with `W_mix = (1-α)*W_parent + α*W_skinny_expanded`, where “expanded” maps skinny weights into the correct rows/cols using masks (untouched indices remain old).
   - For the output layer: mix the **columns** corresponding to the last hidden mask.
2) **Function addition (ridge‑weighted):**
   - Compute `β` by ridge:
     - Gather a held‑out minibatch `Xβ`, obtain parent logits `F = f_parent(Xβ)` and skinny outputs `H = h_phi(Xβ)` (same shape as logits).
     - Solve `β = argmin ||(F + βH) - Y*||^2 + λ||β||^2`, where `Y*` is a surrogate target (`Y` for regression; `logit target` or teacher logits for cls). In practice solve closed‑form per logit dim.
   - Then **nudge** parent weights in the direction that increases its logits by `β·H` using a single or few gradient steps (implement as a small finetune with target `F+βH`). Skinny is then discarded.
3) **Distill‑merge:**
   - Freeze skinny; unfreeze parent; optimize parent to match `F_target = F_old + h_phi(x)` using KL/CE for a few mini‑epochs. Then discard skinny.

**Reset optimizer states** for the affected parent layers and apply **LR warmup** for `warmup_steps`.

---

## 9) Training the Parent and the Full RSB Loop

**File:** `rsb/train_parent.py`
- Standard supervised training loop with eval every `eval_interval`.
- Support gradient clipping, TB logging, checkpoints: `parent_step`, `val_loss`, `val_acc`.

**File:** `rsb/rsb_loop.py`
- Orchestrates:
  - While `cycle < cycles`:
    - Run `T_inner` steps of `train_parent_step()`.
    - Compute `scores = get_scores(...)`, build `masks` with inertia.
    - Build `skinny = build_skinny_from_masks(...)`.
    - Train skinny vs residual.
    - Merge back using selected strategy.
    - Optionally evaluate immediately and log `Δval` post‑merge.
  - Early stop if no improvement for N evaluations.

---

## 10) Data Interface and Demo Datasets

**File:** `rsb/data.py`
- Return `train_loader, val_loader, in_dim, out_dim, task` for:
  - `"toy2d"`: 2D blobs or moons (cls).
  - `"mnist"`: flatten 28×28 to 784 (cls).
  - `"synthetic_reg"`: random linear + nonlinear noise (reg).
- Allow `custom` hook via a Python path string (entrypoint).

---

## 11) Metrics and Evaluation

**File:** `rsb/metrics.py`
- Classification: accuracy, macro‑F1, NLL. Track **convergence speed** (#steps to reach val acc threshold) and **area‑under‑curve of val loss vs step**.
- Regression: MSE, MAE, R2.

**Logging:** print + TensorBoard scalars:
- `train/loss`, `val/loss`, `val/acc` or `val/r2`
- `rsb/skinny_loss`, `rsb/delta_val`, `rsb/alpha_or_beta`
- `select/k_per_layer`, `select/score_stats`

---

## 12) CLI

**File:** `rsb/cli.py`

```
python -m rsb.cli --cfg experiments/cfgs/mnist_cls.yaml
```

CLI flags override YAML keys (e.g., `--RSB.enabled=true --RSB.merge_mode=weight_mix`).

---

## 13) Tests

**Files in `tests/`:**
- `test_shapes.py`: random masks → skinny dimensions consistent; forward pass OK.
- `test_selection.py`: scoring returns per‑layer tensors with right sizes; top‑k correct; inertia honored.
- `test_merge.py`: after merge, only masked rows/cols changed as expected.
- `test_end2end.py`: toy2d quick run reaches accuracy ≥ 0.9 with RSB enabled.

Use `pytest -q` in CI.

---

## 14) Ablations (automate as scripts)

- Sweep `k_percent` in {0.1, 0.2, 0.3}
- Merge mode in {weight_mix, func_add, distill_merge}
- Residual target in {logit_residual, kl_distill}
- T_inner in {10, 20, 50}
- With/without selection inertia {0, 0.3}
- With/without LayerNorm

Save a CSV with columns: cfg hash, final val, time, steps, best epoch, etc.

---

## 15) Coding Standards

- Type hints everywhere, `black` + `ruff`, no global state.
- Deterministic seeding (`torch.use_deterministic_algorithms(False)` allowed but set seeds).
- No silent `except:`; raise with context.
- Functions ≤ 60 LOC when possible; decompose.
- Docstrings: one‑liner summary + args/returns.
- Minimal logs at INFO; more at DEBUG with `rich`.
- Pytorch: non‑inplace activations, AMP optional (leave a flag but default off).

---

## 16) Acceptance Criteria (Definition of Done)

- `toy2d` classification reaches **≥95%** acc base, and with RSB, achieves the same acc in **≤70%** steps (median over 3 runs).
- `mnist` MLP baseline within typical range; RSB shows **faster convergence** (val NLL reduced by ≥10% after same steps).
- All tests pass; scripts run via `python -m rsb.cli ...`; artifacts saved under `experiments/runs/DATE/...`.
- Code documented and self‑contained.

---

## 17) Edge Cases & Safety

- If any selected layer has `k_l==0`, skip skinny for that layer but continue others.
- If masks degenerate (all False), **skip the RSB cycle** and warn.
- If skinny diverges (loss NaN/Inf), reduce `skinny_lr` by 10× and retry once; else skip merge.
- Guard shapes during slicing; assert on mismatches with clear errors.
- Save/restore parent state before merge to allow rollback on failure.

---

## 18) Pseudocode (reference)

```
for cycle in range(cfg.RSB.cycles):
    for step in range(cfg.RSB.T_inner):
        train_step_parent()

    scores = compute_scores(parent, batch_or_loader)
    masks  = make_masks(scores, policy, ema, inertia, k_percent or k_fixed)

    skinny = build_skinny_from_masks(parent, masks)
    freeze(parent); train_skinny_against_residual(skinny, parent, task, cfg.RSB)

    if cfg.RSB.merge_mode == 'weight_mix':
        merge_weight_mix(parent, skinny, masks, alpha)
    elif cfg.RSB.merge_mode == 'func_add':
        beta = solve_ridge_beta(parent, skinny, lambda_=cfg.RSB.func_add_ridge)
        finetune_parent_to_F_plus_betaH(parent, skinny, beta)
    else: # distill_merge
        distill_parent_to_parent_plus_skinny(parent, skinny, tau, alpha)

    if cfg.RSB.reset_optim_states: reset_optimizer_states(parent_opt, touched_layers)
    warmup_lr_if_needed()
    evaluate_and_log()
```

**End of specification.**
