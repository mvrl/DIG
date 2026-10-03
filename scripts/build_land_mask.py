#!/usr/bin/env python
"""Rasterize the land mask used to sample LAE training coordinates uniformly over land."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.paths import land_mask_path  # noqa: E402

NATURAL_EARTH = [
    "https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip",
    "https://naciscdn.org/naturalearth/10m/physical/ne_10m_minor_islands.zip",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=int, default=7200, help="width in pixels; height = res/2")
    ap.add_argument("--out", type=Path, default=land_mask_path())
    ap.add_argument("--shapefile", nargs="+", default=None,
                    help="polygon zips (URLs or paths), unioned; default: Natural Earth 10m land + minor islands")
    ap.add_argument("--dilate", type=int, default=1,
                    help="grow the mask by this many cells (1 cell at --res 7200 is ~5 km at the equator)")
    args = ap.parse_args()

    import geopandas as gpd
    import pandas as pd
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    parts = []
    for src in args.shapefile or NATURAL_EARTH:
        print(f"[land] reading {src}")
        parts.append(gpd.read_file(src)[["geometry"]])
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True))

    W, H = args.res, args.res // 2
    transform = from_bounds(-180, -90, 180, 90, W, H)
    mask = rasterize(
        [(geom, 1) for geom in gdf.geometry if geom is not None],
        out_shape=(H, W), transform=transform, fill=0, dtype="uint8",
    ).astype(bool)
    raw_frac = mask.mean()
    if args.dilate > 0:
        from scipy.ndimage import binary_dilation
        padded = np.concatenate([mask[:, -args.dilate:], mask, mask[:, :args.dilate]], axis=1)
        padded = binary_dilation(padded, iterations=args.dilate)
        mask = padded[:, args.dilate:-args.dilate]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, mask)
    print(f"[land] {mask.shape} -> {args.out}; land fraction = {mask.mean():.4f} "
          f"(raw {raw_frac:.4f}, dilate {args.dilate} cell; Earth's land is ~0.29)")


if __name__ == "__main__":
    main()
