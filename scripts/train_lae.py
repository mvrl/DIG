#!/usr/bin/env python
"""Train an LAE decoder for one location encoder.

    python scripts/train_lae.py --encoder geoclip --total-steps 6100000 --out outputs/lae_geoclip
    python scripts/train_lae.py --encoder satclip --total-steps 400000  --out outputs/lae_satclip
    python scripts/train_lae.py --encoder tte     --total-steps 1500000 --out outputs/lae_tte

Then strip to the release format:

    python scripts/export_lae_checkpoints.py --encoder geoclip \
        --src outputs/lae_geoclip/checkpoints/step06100000.pt --out checkpoints/lae_geoclip.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.encoders import ENCODER_NAMES  # noqa: E402
from dig.lae.train import LAETrainConfig, train  # noqa: E402


def main() -> None:
    d = LAETrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=ENCODER_NAMES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=d.dim)
    ap.add_argument("--depth", type=int, default=d.depth)
    ap.add_argument("--expansion", type=int, default=d.expansion)
    ap.add_argument("--batch", type=int, default=d.batch)
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--lr-schedule", default=d.lr_schedule, choices=["constant", "cosine"])
    ap.add_argument("--warmup-steps", type=int, default=d.warmup_steps)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--clip-grad", type=float, default=d.clip_grad)
    ap.add_argument("--ema-decay", type=float, default=d.ema_decay)
    ap.add_argument("--land-mask", default=None, help="default: $DIG_ASSETS/land_mask.npy")
    ap.add_argument("--eval-every", type=int, default=d.eval_every)
    ap.add_argument("--eval-n", type=int, default=d.eval_n, help="held-out land coordinates per eval (0 disables)")
    ap.add_argument("--eval-seed", type=int, default=d.eval_seed)
    ap.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    ap.add_argument("--log-interval", type=int, default=d.log_interval)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--resume", default=None, help="training checkpoint to continue from (exact resume)")
    ap.add_argument("--device", default=d.device)
    a = ap.parse_args()

    cfg = LAETrainConfig(encoder=a.encoder, out=a.out, dim=a.dim, depth=a.depth, expansion=a.expansion,
                         batch=a.batch, total_steps=a.total_steps, lr=a.lr, lr_schedule=a.lr_schedule,
                         warmup_steps=a.warmup_steps, weight_decay=a.weight_decay, clip_grad=a.clip_grad,
                         ema_decay=a.ema_decay, land_mask=a.land_mask, eval_every=a.eval_every,
                         eval_n=a.eval_n, eval_seed=a.eval_seed, ckpt_every=a.ckpt_every,
                         log_interval=a.log_interval, seed=a.seed, resume=a.resume, device=a.device)
    train(cfg)


if __name__ == "__main__":
    main()
