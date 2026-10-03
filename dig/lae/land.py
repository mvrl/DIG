"""Coordinate sampling for LAE training: uniform over Earth's land surface"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_land_mask(path: str | Path | None = None, device: str | torch.device = "cpu") -> torch.Tensor:
    """Load the ``(H, W)`` bool raster onto ``device``."""
    if path is None:
        from ..paths import land_mask_path
        path = land_mask_path()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"land mask not found at {path}. Download the release assets or build it with "
            f"scripts/build_land_mask.py --res 7200")
    return torch.from_numpy(np.load(path)).to(device)


def sample_uniform_land(n: int, mask: torch.Tensor, device, generator: torch.Generator) -> torch.Tensor:
    """``(n, 2)`` (lat, lon) degrees, uniform by area over the land mask, by rejection."""
    H, W = mask.shape
    out, need = [], n
    while need > 0:
        m = int(need * 4 + 64)
        u = torch.rand(m, device=device, generator=generator)
        lat = torch.rad2deg(torch.asin(2.0 * u - 1.0))
        lon = 360.0 * torch.rand(m, device=device, generator=generator) - 180.0
        r = ((90.0 - lat) / 180.0 * H).long().clamp(0, H - 1)
        c = ((lon + 180.0) / 360.0 * W).long().clamp(0, W - 1)
        keep = mask[r, c]
        got = torch.stack([lat[keep], lon[keep]], dim=1)
        out.append(got[:need])
        need -= got.shape[0]
    return torch.cat(out)[:n]


def is_land(latlon: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``(n,)`` bool: does each (lat, lon) fall in a land cell of ``mask``."""
    H, W = mask.shape
    r = ((90.0 - latlon[:, 0]) / 180.0 * H).long().clamp(0, H - 1)
    c = ((latlon[:, 1] + 180.0) / 360.0 * W).long().clamp(0, W - 1)
    return mask.to(latlon.device)[r, c]
