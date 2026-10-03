"""Spherical geometry shared by the LAE decoder, the LM refiner and the DIG sampler."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

EARTH_RADIUS_KM = 6371.0


def latlon_to_unit(latlon: torch.Tensor) -> torch.Tensor:
    """(B, 2) degrees -> (B, 3) unit vectors."""
    lat = torch.deg2rad(latlon[:, 0])
    lon = torch.deg2rad(latlon[:, 1])
    cos_lat = torch.cos(lat)
    return torch.stack(
        [cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)], dim=-1
    )


def unit_to_latlon(xyz: torch.Tensor) -> torch.Tensor:
    """(B, 3) -> (B, 2) degrees (atan2 form, differentiable everywhere)."""
    xyz = F.normalize(xyz, dim=-1)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    lat = torch.rad2deg(torch.atan2(z, torch.sqrt(x * x + y * y).clamp(min=1e-12)))
    lon = torch.rad2deg(torch.atan2(y, x))
    return torch.stack([lat, lon], dim=-1)


def geodesic_km(a_xyz: torch.Tensor, b_xyz: torch.Tensor) -> torch.Tensor:
    """Great-circle distance in km between unit vectors"""
    a = F.normalize(a_xyz, dim=-1)
    b = F.normalize(b_xyz, dim=-1)
    dot = (a * b).sum(-1)
    cross = torch.linalg.cross(a, b).norm(dim=-1)
    return EARTH_RADIUS_KM * torch.atan2(cross, dot)


def geoscore(dist_km: torch.Tensor) -> torch.Tensor:
    """OSV-5M / GeoGuessr score"""
    return 5000.0 * torch.exp(-dist_km / 1492.7)


def exp_map(p: torch.Tensor, de: torch.Tensor, dn: torch.Tensor) -> torch.Tensor:
    """Move ``de`` km east and ``dn`` km north from unit vectors ``p`` (B, 3) along the sphere.
    ``de``, ``dn``: (B, 1). Written with ``sinc`` so the gradient is well defined at zero offset.
    """
    up = torch.zeros_like(p)
    up[:, 2] = 1.0
    # at a pole `east` is undefined; use another reference axis there
    degen = p[:, 2].abs() > 1.0 - 1e-6
    if degen.any():
        up = up.clone()
        up[degen] = torch.tensor([1.0, 0.0, 0.0], device=p.device, dtype=p.dtype)
    east = F.normalize(torch.linalg.cross(up, p, dim=-1), dim=-1)
    north = torch.linalg.cross(p, east, dim=-1)

    tangent = de * east + dn * north  # (B, 3), km
    norm = tangent.norm(dim=-1, keepdim=True)
    d = norm / EARTH_RADIUS_KM  # km -> radians
    sinc = torch.sinc(d / math.pi)  # sin(d)/d
    return p * torch.cos(d) + tangent * sinc / EARTH_RADIUS_KM
