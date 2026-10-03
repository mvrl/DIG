"""Coastline outlines for figures, as a list of ``(lon, lat)`` polyline arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

NE_URL = "https://naciscdn.org/naturalearth/{res}/physical/ne_{res}_{layer}.zip"
LAKE_MIN_DEG2 = 0.5  # ~5,000 km^2 at mid latitudes: keeps the Great Lakes, Victoria, Ladoga, ...


def _ne_dir() -> Path:
    from ..paths import assets_root

    d = assets_root() / "natural_earth"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(res: str, layer: str) -> Path:
    """Download ``ne_<res>_<layer>.zip`` once (atomically: a killed download never leaves a torn file)."""
    out = _ne_dir() / f"ne_{res}_{layer}.zip"
    if not out.exists():
        import urllib.request

        url = NE_URL.format(res=res, layer=layer)
        print(f"[coast] downloading {url}")
        tmp = out.with_suffix(".zip.part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(out)
    return out


def coastlines(res: str = "50m", lakes: bool = True) -> list[np.ndarray]:
    """``res`` in {"110m", "50m", "10m"}. Falls back to tracing the land mask when geopandas is
    missing or the Natural Earth files cannot be fetched (offline)."""
    try:
        import warnings

        import geopandas as gpd

        segs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # geopandas' CRS/area notices on unprojected data
            for g in gpd.read_file(_fetch(res, "coastline")).geometry:
                for part in (getattr(g, "geoms", None) or [g]):
                    segs.append(np.asarray(part.coords))
            if lakes:
                lk = gpd.read_file(_fetch(res, "lakes"))
                lk = lk[lk.geometry.area > LAKE_MIN_DEG2]
                for g in lk.geometry:
                    for poly in (getattr(g, "geoms", None) or [g]):
                        segs.append(np.asarray(poly.exterior.coords))
        return segs
    except ImportError:
        print("[coast] geopandas not installed; tracing the land mask instead")
    except Exception as e:  # noqa: BLE001 -- offline, DNS, HTTP errors
        print(f"[coast] Natural Earth unavailable ({type(e).__name__}); tracing the land mask instead")
    return coastlines_from_land_mask()


def coastlines_from_land_mask() -> list[np.ndarray]:
    """Fallback: contour the land mask (``assets/land_mask.npy``) with matplotlib's contour engine."""
    from matplotlib.figure import Figure

    from ..paths import land_mask_path

    if not land_mask_path().exists():
        print(f"[coast] no land mask at {land_mask_path()} either; drawing without coastlines")
        return []
    mask = np.load(land_mask_path())  # (H, W) bool, row 0 = +90 lat
    H, W = mask.shape
    lons, lats = np.linspace(-180, 180, W), np.linspace(90, -90, H)
    ax = Figure().add_subplot(111)
    cs = ax.contour(lons, lats, mask.astype(float), levels=[0.5])
    if not hasattr(cs, "allsegs"):
        raise RuntimeError("matplotlib ContourSet has no `allsegs`; cannot trace the land mask")
    return [s for lvl in cs.allsegs for s in lvl if len(s) > 8]
