#!/usr/bin/env python
"""Exporting DIG training checkpoint (EMA weights + self-contained config).

    python scripts/export_dig_checkpoints.py --src outputs/<run>/checkpoints/step1000000.pt \
        --encoder geoclip --dataset osv5m --latent-stats assets/latent_stats/osv5m_geoclip.pt \
        --out checkpoints/dig_osv5m_geoclip.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.dig import RELEASED_FEATURES, RELEASED_SAMPLER, DIGModel  # noqa: E402
from dig.dig.latents import LatentStandardizer  # noqa: E402
from dig.dig.net import GeoAdaLNMLP  # noqa: E402
from dig.dig.schedulers import build_scheduler  # noqa: E402
from dig.encoders import ENCODER_DIMS, ENCODER_NAMES  # noqa: E402

DATASETS = ("osv5m", "mp16", "yfcc44m")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--encoder", required=True, choices=ENCODER_NAMES)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--latent-stats", required=True, help="mean/var .pt the model was trained with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["config"]
    net_cfg = dict(cfg["network"])
    if "data" not in cfg:
        raise SystemExit(f"{args.src} is not a scripts/train_dig.py checkpoint (its config has no `data` section)")
    trained_encoder = cfg["data"]["encoder"]
    features = list(cfg["data"].get("features", RELEASED_FEATURES))
    repa_weight = float((cfg.get("objective") or {}).get("repa_weight", 0.5))
    trained_stats_path = cfg["data"].get("latent_stats")
    if trained_encoder != args.encoder:
        raise SystemExit(f"{args.src}: trained on latent {trained_encoder!r}, not {args.encoder!r}")
    if features != RELEASED_FEATURES:
        raise SystemExit(f"{args.src}: conditioning {features} != released {RELEASED_FEATURES}")
    if int(net_cfg["input_dim"]) != ENCODER_DIMS[args.encoder]:
        raise SystemExit(f"{args.src}: input_dim {net_cfg['input_dim']} != {args.encoder} dim")

    std = LatentStandardizer.from_file(args.latent_stats)
    if trained_stats_path and Path(trained_stats_path).exists():
        trained = LatentStandardizer.from_file(trained_stats_path)
        if not (torch.equal(trained.mean, std.mean) and torch.equal(trained.var, std.var)):
            raise SystemExit(f"--latent-stats {args.latent_stats} differs from the stats the run trained with "
                             f"({trained_stats_path}); the model would be de-standardized wrongly")
    elif trained_stats_path:
        print(f"[export] NOTE: training stats file {trained_stats_path} not found; cannot verify --latent-stats "
              f"matches it -- make sure it does")
    if args.weights not in ck:
        raise SystemExit(f"{args.src} has no {args.weights!r} weights (keys: {sorted(ck)}); EMA-only files carry 'ema'")
    net = GeoAdaLNMLP(**net_cfg)
    net.load_state_dict(ck[args.weights], strict=True)
    sampler = dict(RELEASED_SAMPLER)  # released inference settings, independent of the training config
    model = DIGModel(net, build_scheduler(dict(cfg["scheduler"])), std, encoder=args.encoder,
                     dataset=args.dataset, features=features, sampler=sampler, step=int(ck["step"]),
                     repa_weight=repa_weight)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"[export] {args.src} (step {ck['step']}, {args.weights}) -> {out}  "
          f"{args.encoder}/{args.dataset}  {n_par/1e6:.1f}M params  {out.stat().st_size/1e9:.2f} GB")


if __name__ == "__main__":
    main()
