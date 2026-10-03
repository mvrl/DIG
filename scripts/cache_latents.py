#!/usr/bin/env python
"""Embed a manifest's coordinates with a location encoder -> ``{split}_{encoder}.npy`` (fp32,
row-aligned with ``manifest_{split}.parquet``). Then compute the standardization statistics.

    python scripts/cache_latents.py --root $DIG_DATA/osv5m --encoder geoclip --split train
    python scripts/compute_latent_stats.py --root $DIG_DATA/osv5m --encoder geoclip \
        --out assets/latent_stats/osv5m_geoclip.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.encoders import ENCODER_NAMES, build_encoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="dataset directory with manifest_{split}.parquet")
    ap.add_argument("--encoder", required=True, choices=ENCODER_NAMES)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    enc = build_encoder(args.encoder, args.device)
    man = pd.read_parquet(args.root / f"manifest_{args.split}.parquet", columns=["latitude", "longitude"])
    latlon = man.to_numpy(dtype=np.float32)
    n = len(latlon)
    out_path = args.root / f"{args.split}_{args.encoder}.npy"
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, enc.dim))
    print(f"[cache] {args.encoder}: {n:,} coordinates from {args.root} -> {out_path} ({n}, {enc.dim})")
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, args.batch):
            chunk = torch.as_tensor(np.ascontiguousarray(latlon[i : i + args.batch]), device=args.device)
            out[i : i + len(chunk)] = enc(chunk).float().cpu().numpy()
            if (i // args.batch) % 50 == 0:
                print(f"  {i + len(chunk):,}/{n:,}  [{time.time() - t0:.0f}s]", flush=True)
    out.flush()
    # verify a few rows against a fresh forward pass
    with torch.no_grad():
        ref = enc(torch.as_tensor(latlon[:8], device=args.device)).float().cpu().numpy()
    err = np.abs(ref - out[:8]).max()
    assert np.isfinite(out[:100_000]).all() and np.isfinite(out[-100_000:]).all(), "non-finite latents"
    print(f"[cache] done; verification max abs err = {err:.3e}; ||E|| mean = {np.linalg.norm(out[:100_000], axis=1).mean():.4f}")
    print(f"\nNEXT: {sys.executable} scripts/compute_latent_stats.py --root {args.root} --encoder {args.encoder} "
          f"--out assets/latent_stats/<dataset>_{args.encoder}.pt")


if __name__ == "__main__":
    main()
