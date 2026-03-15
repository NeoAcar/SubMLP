from pathlib import Path

from rsb.config import RSBConfig
from rsb.rsb_loop import run_rsb


def test_end_to_end_toy2d(tmp_path: Path) -> None:
    cfg = RSBConfig()
    cfg.seed = 123
    cfg.device = "cpu"
    cfg.save_dir = str(tmp_path / "toy_run")
    cfg.task = "cls"
    cfg.data.dataset = "toy2d"
    cfg.data.batch_size = 128
    cfg.data.num_workers = 0
    cfg.logging.log_interval = 50
    cfg.logging.eval_interval = 60
    cfg.trainer.epochs = 4
    cfg.trainer.grad_clip = 1.0
    cfg.model.hidden = [128, 64]
    cfg.model.activation = "relu"
    cfg.optimizer.lr = 0.01
    cfg.optimizer.weight_decay = 0.0
    cfg.rsb.enabled = True
    cfg.rsb.T_inner = 60
    cfg.rsb.cycles = 4
    cfg.rsb.k_policy = "percent"
    cfg.rsb.k_percent = [0.3, 0.3]
    cfg.rsb.skinny_train_epochs = 1
    cfg.rsb.skinny_lr = 0.01
    cfg.rsb.merge_mode = "weight_mix"
    cfg.rsb.merge_alpha = 0.7
    cfg.rsb.selection_inertia = 0.2
    cfg.logging.tb = False

    result = run_rsb(cfg)
    history = result["eval_history"]
    assert history, "evaluation history empty"
    last_metrics = history[-1]
    assert last_metrics["accuracy"] >= 0.9
