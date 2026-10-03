"""Monte-Carlo posterior over locations: KDE of K decoded samples on a lat/lon grid, drawn as a 
translucent 3-D surface over a coastline map, or as a ridgeline (joyplot).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_EARTH = 6371.0088


def kde_on_grid(lat, lon, glat, glon, bw_km: float = 120.0) -> np.ndarray:
    """Gaussian KDE with a great-circle kernel on the (glat x glon) grid -> (n_lat, n_lon)."""
    LON, LAT = np.meshgrid(glon, glat)
    gxyz = np.stack([np.cos(np.radians(LAT)) * np.cos(np.radians(LON)),
                     np.cos(np.radians(LAT)) * np.sin(np.radians(LON)),
                     np.sin(np.radians(LAT))], -1).reshape(-1, 3)
    sxyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                     np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                     np.sin(np.radians(lat))], -1)
    dens = np.zeros(len(gxyz))
    sig = bw_km / R_EARTH  # angular bandwidth
    for i in range(0, len(sxyz), 256):  # chunk to bound memory
        cosang = np.clip(gxyz @ sxyz[i:i + 256].T, -1, 1)
        ang = np.arccos(cosang)
        dens += np.exp(-0.5 * (ang / sig) ** 2).sum(1)
    return dens.reshape(len(glat), len(glon))


def auto_extent(lat: np.ndarray, lon: np.ndarray, pad: float = 12.0) -> tuple[float, float, float, float]:
    """Padded bounding box of the samples."""
    lon0, lon1 = lon.min() - pad, lon.max() + pad
    if lon.max() - lon.min() > 180:
        lon_w = lon % 360.0
        if lon_w.max() - lon_w.min() < lon.max() - lon.min():
            lon0, lon1 = lon_w.min() - pad, lon_w.max() + pad
    return (float(lon0), float(lon1), float(max(-90.0, lat.min() - pad)), float(min(90.0, lat.max() + pad)))


@dataclass
class SurfaceStyle:
    cmap: str = "Blues"
    cmin: float = 0.30
    cmax: float = 0.95
    alpha: float = 0.78
    thresh: float = 0.02
    ramp: float = 0.25
    zscale: float = 1.0
    zbox: float = 15.0
    zoom: float = 1.0
    elev: float = 38.0
    azim: float = -90.0
    n_strands: int = 0
    strand_lw: float = 0.22
    strand_alpha: float = 0.45
    ocean_color: str = "#ebebeb"
    land_color: str = ""
    gt_color: str = "#d62728"


def render_surface3d(ax, glon, glat, dens, coasts, ext, st: SurfaceStyle, gt=None, land_mask=None) -> None:
    """Map plane at z=0 (coastlines, optional ocean/land tint), translucent density surface above it."""
    import matplotlib.pyplot as plt

    lon0, lon1, lat0, lat1 = ext
    LON, LAT = np.meshgrid(glon, glat)
    Z = dens * st.zscale
    cmap = plt.get_cmap(st.cmap)
    d = np.clip(dens / max(dens.max(), 1e-9), 0, 1)
    fc = cmap(st.cmin + (st.cmax - st.cmin) * d)
    fc[..., 3] = np.clip((d - st.thresh) / max(st.ramp, 1e-6), 0, 1) ** 0.7 * st.alpha
    surf = ax.plot_surface(LON, LAT, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False, zorder=5)
    surf.set_edgecolor("none")
    step = max(1, len(glon) // st.n_strands) if st.n_strands > 0 else None
    for j in (range(0, len(glon), step) if step else []):
        col = d[:, j]
        if col.max() < st.thresh:
            continue
        m = col > st.thresh
        ax.plot(LON[m, j], LAT[m, j], Z[m, j], color=cmap(st.cmax), lw=st.strand_lw, alpha=st.strand_alpha, zorder=6)
    if (st.ocean_color or st.land_color) and land_mask is not None:
        mask = land_mask[::-1]  # ascending latitude for contourf
        H, W = mask.shape
        mlon, mlat = np.linspace(-180, 180, W), np.linspace(-90, 90, H)
        if lon1 > 180 or lon0 < -180:  # extents crossing the antimeridian, either way round
            mlon = np.r_[mlon - 360.0, mlon, mlon + 360.0]; mask = np.c_[mask, mask, mask]
        ci, ri = (mlon >= lon0) & (mlon <= lon1), (mlat >= lat0) & (mlat <= lat1)
        sub = mask[np.ix_(ri, ci)][::2, ::2]
        for field, col in ((~sub, st.ocean_color), (sub, st.land_color)):
            if col:
                ax.contourf(mlon[ci][::2], mlat[ri][::2], field.astype(float), levels=[0.5, 1.5], colors=[col], zdir="z", offset=0.0, zorder=0)
    for seg in coasts:
        for shift in (-360.0, 0.0, 360.0):
            x, y = seg[:, 0] + shift, seg[:, 1]
            msk = (x >= lon0) & (x <= lon1) & (y >= lat0) & (y <= lat1)
            if msk.sum() > 2:
                xs, ys = x.copy(), y.copy(); xs[~msk] = np.nan; ys[~msk] = np.nan
                ax.plot(xs, ys, np.zeros_like(xs), color="#6e6e6e", lw=0.7, zorder=1)
    ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], [0] * 5, color="#9a9a9a", lw=0.8, zorder=1)
    if gt is not None:
        ax.scatter([gt[1]], [gt[0]], [0.0], marker="x", s=70, color=st.gt_color, linewidth=2.0, zorder=50, depthshade=False)
    ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1); ax.set_zlim(0, max(Z.max(), st.zscale) * 1.05 + 1e-6)
    ax.set_box_aspect((lon1 - lon0, (lat1 - lat0) / np.cos(np.radians((lat0 + lat1) / 2)), st.zbox), zoom=st.zoom)
    ax.view_init(elev=st.elev, azim=st.azim)
    ax.set_axis_off()
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.fill = False; a.pane.set_edgecolor("none"); a.line.set_color("none")
    ax.grid(False)


def render_ridgeline(ax, glon, glat, dens, coasts, ext, height: float = 9.0, thresh: float = 0.02, cmap: str = "Blues",
                     cmin: float = 0.30, cmax: float = 0.95, alpha: float = 0.78, lw: float = 0.9, row_gamma: float = 0.5,
                     gt=None, front_low: bool = False, row_norm: bool = True, edge: str | None = None) -> None:
    """2-D joyplot"""
    import matplotlib.pyplot as plt

    lon0, lon1, lat0, lat1 = ext
    if not np.isfinite(dens).all() or dens.max() <= 0:
        raise ValueError("no density inside the extent: no samples fall in it")
    if row_norm:
        rowmax = dens.max(axis=1, keepdims=True)
        shape = np.divide(dens, np.where(rowmax > 0, rowmax, 1))
        dens = shape * rowmax ** row_gamma
    for seg in coasts:
        for shift in (-360.0, 0.0, 360.0):  # extents may cross the antimeridian
            x, y = seg[:, 0] + shift, seg[:, 1]
            m = (x >= lon0 - 5) & (x <= lon1 + 5) & (y >= lat0 - 5) & (y <= lat1 + 5)
            if m.sum() > 2:
                xs, ys = x.copy(), y.copy(); xs[~m] = np.nan; ys[~m] = np.nan
                ax.plot(xs, ys, color="#9a9a9a", lw=0.8, zorder=2)
    cm = plt.get_cmap(cmap)
    thr = thresh * dens.max()
    rows = range(len(glat) - 1, -1, -1) if front_low else range(len(glat))
    for n, r in enumerate(rows):
        prof = dens[r]
        if prof.max() < thr:
            continue
        idx = np.where(prof > thr)[0]
        for grp in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(grp) < 2:
                continue
            g = np.r_[max(grp[0] - 1, 0), grp, min(grp[-1] + 1, len(glon) - 1)]
            y = glat[r] + prof[g] * height
            col = cm(cmin + (cmax - cmin) * prof[g].max())
            z = 3 + n / len(glat)
            ax.fill_between(glon[g], glat[r], y, color=col, alpha=alpha, lw=0, zorder=z)
            ax.plot(glon[g], y, color=edge or col, lw=lw, alpha=min(1.0, alpha + 0.25), zorder=z + 1e-3, solid_capstyle="round")
    if gt is not None:
        ax.plot([gt[1]], [gt[0]], marker="*", ms=13, color="#d62728", mec="white", mew=0.8, zorder=100)
    ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1 + height)
    ax.set_aspect(1.0 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax.axis("off")
