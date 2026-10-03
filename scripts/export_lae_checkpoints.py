#!/usr/bin/env python
"""export LAE decoder training checkpoints (EMA weights only).

    python scripts/export_lae_checkpoints.py --encoder geoclip \
        --src outputs/lae_geoclip/checkpoints/step06100000.pt --out checkpoints/lae_geoclip.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.lae.decoder import LAEDecoder, save_lae  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["geoclip", "satclip", "tte"])
    ap.add_argument("--src", required=True, help="training checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="release checkpoint path, e.g. checkpoints/lae_geoclip.pt")
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    if "arch" not in ck or "config" not in ck:
        raise SystemExit(f"{args.src} is not a scripts/train_lae.py checkpoint (expected keys arch, config, model, ema, opt)")
    a = dict(ck["config"])
    a.setdefault("coord_mode", "land")
    arch = dict(ck["arch"])
    if a.get("encoder") != args.encoder:
        raise SystemExit(f"{args.src} was trained against encoder {a.get('encoder')!r}, not {args.encoder!r}")
    model = LAEDecoder(**arch)
    model.load_state_dict(ck[args.weights], strict=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    training = {"coord_mode": a.get("coord_mode"), "batch": a.get("batch"),
                "lr": a.get("lr"), "lr_schedule": a.get("lr_schedule"), "ema_decay": a.get("ema_decay"),
                "weights": args.weights, "coords_seen": ck.get("coords_seen")}
    save_lae(out, model, encoder=args.encoder, step=int(ck["step"]), extra={"training": training})
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[export] {args.src} (step {ck['step']}, {args.weights}) -> {out}  "
          f"{arch}  {n_par/1e6:.2f}M params  {out.stat().st_size/1e6:.0f} MB")


if __name__ == "__main__":
    main()
