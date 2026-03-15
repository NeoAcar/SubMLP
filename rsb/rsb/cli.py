"""Command line interface for Residual Subnet Boosting."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import RSBConfig, load_config
from .rsb_loop import run_rsb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Residual Subnet Boosting CLI")
    parser.add_argument("--cfg", type=str, required=True, help="Path to YAML experiment config")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional key=value overrides (OmegaConf dotlist)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.cfg, args.overrides)
    run_rsb(cfg)


if __name__ == "__main__":
    main()
