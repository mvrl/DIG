#!/usr/bin/env python
"""Train a DIG model from a YAML config.

    python scripts/train_dig.py --config configs/dig/osv5m_geoclip.yaml
    torchrun --nproc_per_node=4 scripts/train_dig.py --config configs/dig/yfcc44m_geoclip.yaml
    python scripts/train_dig.py --config ... --resume outputs/<run>/checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.dig.train import train  # noqa: E402
from dig.paths import assets_root, checkpoints_root, data_root  # noqa: E402


def load_config(path: str) -> dict:
    os.environ.setdefault("DIG_DATA", str(data_root()))
    os.environ.setdefault("DIG_ASSETS", str(assets_root()))
    os.environ.setdefault("DIG_CHECKPOINTS", str(checkpoints_root()))
    OmegaConf.register_new_resolver("env", lambda k: os.environ[k], replace=True)
    cfg = OmegaConf.load(path)
    return OmegaConf.to_container(cfg, resolve=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--resume", default=None, help="checkpoints/latest.pt of the run to continue")
    args = ap.parse_args()
    train(load_config(args.config), precision=args.precision, resume=args.resume)


if __name__ == "__main__":
    main()
