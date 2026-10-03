#!/usr/bin/env python
"""Per-dimension mean/var of a latent cache -> the standardization statistics DIG trains with."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--encoder", required=True, choices=["geoclip", "satclip", "tte"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=1_000_000)
    args = ap.parse_args()

    arr = np.load(args.root / f"{args.split}_{args.encoder}.npy", mmap_mode="r")
    n = arr.shape[0]
    idx = np.linspace(0, n - 1, args.max_rows).astype(np.int64) if n > args.max_rows else np.arange(n)
    z = np.asarray(arr[idx], dtype=np.float64)
    mean, var = z.mean(axis=0), z.var(axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": torch.tensor(mean, dtype=torch.float32), "var": torch.tensor(var, dtype=torch.float32)}, args.out)
    print(f"[stats] rows={len(z):,} dim={z.shape[1]} -> {args.out}")
    print(f"[stats] mean per-dim std = {np.sqrt(var).mean():.5f}   ||mean|| = {np.linalg.norm(mean):.5f}")


if __name__ == "__main__":
    main()
