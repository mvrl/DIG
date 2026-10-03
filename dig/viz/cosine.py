"""Cosine-similarity globes: how a sampling trajectory's latent relates to the location embedding
of every point on a spherical cap, at a few timesteps."""

from __future__ import annotations

import numpy as np
import torch

R_EARTH = 6371.0088
ZOOM_COLOR = "#d62728"


def hav(a, b, c, d):
    """Great-circle distance (km) between (lat a, lon b) and (lat c, lon d), degrees."""
    a, b, c, d = map(np.radians, (a, b, c, d))
    x = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(x, 0, 1)))


def cap_raster(lat0, lon0, cap_deg, n):
    """Pixel grid of the orthographic view of a cap -> (inside mask, lat, lon, disc radius)."""
    R = np.sin(np.radians(cap_deg))
    u = ((np.arange(n) + 0.5) / n * 2 - 1) * R
    XX, YY = np.meshgrid(u, u)
    rho = np.sqrt(XX ** 2 + YY ** 2)
    inside = rho <= R
    cc = np.arcsin(np.clip(rho, 0, 1))
    la0, lo0 = np.radians(lat0), np.radians(lon0)
    lat = np.degrees(np.arcsin(np.cos(cc) * np.sin(la0) + YY * np.sin(cc) * np.cos(la0) / np.where(rho > 0, rho, 1)))
    lon = np.degrees(lo0 + np.arctan2(XX * np.sin(cc), rho * np.cos(la0) * np.cos(cc) - YY * np.sin(la0) * np.sin(cc)))
    return inside, lat, (lon + 180) % 360 - 180, R


def ortho_xy(lat, lon, lat0, lon0):
    la, lo, la0, lo0 = map(np.radians, (lat, lon, lat0, lon0))
    x = np.cos(la) * np.sin(lo - lo0)
    y = np.cos(la0) * np.sin(la) - np.sin(la0) * np.cos(la) * np.cos(lo - lo0)
    cosc = np.sin(la0) * np.sin(la) + np.cos(la0) * np.cos(la) * np.cos(lo - lo0)
    return x, y, cosc


@torch.no_grad()
def embed_pixels(encoder, standardizer, lat, lon, device, chunk: int = 32768) -> np.ndarray:
    """Unit-normalized standardized embeddings of (lat, lon) arrays -> (P, D) float32 numpy."""
    pts = torch.from_numpy(np.stack([lat, lon], 1).astype(np.float32))
    out = []
    for i in range(0, len(pts), chunk):
        z = standardizer.normalize(encoder(pts[i:i + chunk].to(device)).float()).cpu().numpy()
        out.append(z)
    g = np.concatenate(out)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def cosine_fields(Gn: np.ndarray, X: np.ndarray, frames, sample: int | None, max_over_samples: bool):
    """``X``: (T, K, D) standardized states. Per frame, (P,) cosines of the chosen sample (or the
    max over all K samples) against the pixel embeddings ``Gn`` (P, D)."""
    out = []
    for f in frames:
        if max_over_samples:
            out.append((Gn @ (X[f] / np.linalg.norm(X[f], axis=1, keepdims=True)).T).max(1))
        else:
            out.append(Gn @ (X[f, sample] / np.linalg.norm(X[f, sample])))
    return out


def draw_disc(ax, c, inside, R, cap_deg, center, segs, vmin, vmax, cmap, cmap_lo=0.08, shade=0.28,
              polar_mask=None, coast="#ffffff", coast_lw=0.7):
    """Color the cap by cosine ``c`` (one value per inside pixel), add limb shading and coastlines."""
    import matplotlib.pyplot as plt

    n = inside.shape[0]
    img = np.zeros((n, n, 4))
    col = cmap(cmap_lo + (1 - cmap_lo) * np.clip((c - vmin) / (vmax - vmin), 0, 1))
    if polar_mask is not None:
        col[:, :3] = col[:, :3] * (1 - polar_mask[:, None]) + np.asarray(cmap(cmap_lo)[:3])[None] * polar_mask[:, None]
    img[inside] = col
    if shade > 0 and cap_deg >= 60:
        u = (np.arange(n) + 0.5) / n * 2 - 1
        XX, YY = np.meshgrid(u, u)
        mu_ = np.sqrt(np.clip(1 - XX ** 2 - YY ** 2, 0, 1))
        img[..., :3] *= (1 - shade * (1 - mu_))[..., None]
    ax.imshow(img, origin="lower", extent=(-R, R, -R, R), interpolation="bilinear", zorder=1)
    for seg in segs:
        x, y, cosc = ortho_xy(seg[:, 1], seg[:, 0], center[0], center[1])
        vis = cosc > np.cos(np.radians(cap_deg))
        if cap_deg < 5:
            vis &= (np.abs(seg[:, 1] - center[0]) < 3 * cap_deg + 1)
        if vis.sum() < 2:
            continue
        xs, ys = x.copy(), y.copy(); xs[~vis] = np.nan; ys[~vis] = np.nan
        ax.plot(xs, ys, color=coast, lw=coast_lw, alpha=0.9, zorder=2)
    ax.add_patch(plt.Circle((0, 0), R, fill=False, ec="#555555", lw=1.0, zorder=3))
    ax.set_xlim(-R * 1.02, R * 1.02); ax.set_ylim(-R * 1.02, R * 1.02)
    ax.set_aspect("equal"); ax.axis("off")


def spherical_mean_latlon(latlon: np.ndarray) -> tuple[float, float]:
    la, lo = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
    v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1).mean(0)
    return float(np.degrees(np.arcsin(v[2] / np.linalg.norm(v)))), float(np.degrees(np.arctan2(v[1], v[0])))


def cluster_groups(latlon: np.ndarray, link_km: float = 1000.0) -> list[list[int]]:
    """Greedy single-pass grouping of decoded points."""
    groups: list[list[int]] = []
    for i in range(len(latlon)):
        for g in groups:
            if min(float(hav(latlon[i, 0], latlon[i, 1], latlon[j, 0], latlon[j, 1])) for j in g) < link_km:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def cluster_centers(latlon: np.ndarray, link_km: float = 1000.0) -> list[tuple[float, float]]:
    """One spherical mean per :func:`cluster_groups` group, in group order."""
    return [spherical_mean_latlon(latlon[g]) for g in cluster_groups(latlon, link_km)]
