"""
Per-dimension standardization of location embeddings before diffusion.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LatentStandardizer(nn.Module):
    def __init__(self, mean: torch.Tensor, var: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        mean, var = mean.float().flatten(), var.float().flatten()
        if mean.shape != var.shape:
            raise ValueError(f"mean {tuple(mean.shape)} and var {tuple(var.shape)} differ")
        self.dim = mean.numel()
        self.eps = eps
        self.register_buffer("mean", mean.view(1, -1))
        self.register_buffer("var", var.view(1, -1))

    @classmethod
    def from_file(cls, path, eps: float = 1e-5) -> "LatentStandardizer":
        """``{"mean": (D,), "var": (D,)}`` as written by ``scripts/compute_latent_stats.py``."""
        st = torch.load(path, map_location="cpu", weights_only=True)
        return cls(st["mean"], st["var"], eps=eps)

    def normalize(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw.float() - self.mean) / torch.sqrt(self.var + self.eps)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        return z.float() * torch.sqrt(self.var + self.eps) + self.mean

    def forward(self, z_raw: torch.Tensor) -> torch.Tensor:
        return self.normalize(z_raw)
