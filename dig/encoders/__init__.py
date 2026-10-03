"""Frozen, off-the-shelf location encoders: coordinate (lat, lon) -> embedding.
    name      source                                     input           output
    geoclip   pip ``geoclip`` (weights bundled)          (lat, lon) f32  512-d, ||E|| ~ 0.34
    satclip   HF ``microsoft/SatCLIP-ViT16-L40``         (lon, lat) f64  256-d, ||E|| ~ 40
    tte       HF ``MVRL/TTE``                            (lat, lon) f32  512-d, L2-normalized
"""

from __future__ import annotations

import torch
import torch.nn as nn

ENCODER_NAMES = ("geoclip", "satclip", "tte")

# Embedding width of each encoder, needed by configs before any weights are loaded.
ENCODER_DIMS = {"geoclip": 512, "satclip": 256, "tte": 512}


class LocationEncoder(nn.Module):
    """Base class: ``forward(latlon_f32) -> (B, D) float32``; ``name`` and ``dim`` attributes."""

    name: str = ""
    dim: int = 0
    _frozen: bool = False

    def freeze(self) -> "LocationEncoder":
        """Eval mode, no gradients, and immune to a parent module's ``.train()``"""
        self._frozen = True
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def train(self, mode: bool = True):
        return super().train(False if self._frozen else mode)


def build_encoder(name: str, device: str | torch.device = "cpu") -> LocationEncoder:
    """Construct a frozen location encoder by name, downloading weights if needed."""
    if name == "geoclip":
        from .geoclip import GeoCLIPEncoder
        enc = GeoCLIPEncoder()
    elif name == "satclip":
        from .satclip import SatCLIPEncoder
        enc = SatCLIPEncoder()
    elif name == "tte":
        from .tte import TTEEncoder
        enc = TTEEncoder()
    else:
        raise ValueError(f"unknown encoder {name!r}; expected one of {ENCODER_NAMES}")
    return enc.to(device).freeze()


@torch.no_grad()
def embed_coords(enc: LocationEncoder, latlon, batch: int = 16384) -> torch.Tensor:
    """Embed an ``(N, 2)`` array/tensor of (lat, lon) degrees in batches"""
    device = next(enc.parameters()).device
    latlon = torch.as_tensor(latlon, dtype=torch.float32)
    outs = []
    for i in range(0, latlon.shape[0], batch):
        outs.append(enc(latlon[i : i + batch].to(device)).float())
    return torch.cat(outs, dim=0)


__all__ = ["LocationEncoder", "build_encoder", "embed_coords", "ENCODER_NAMES", "ENCODER_DIMS"]