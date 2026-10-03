#!/usr/bin/env python
"""Draw the Monte-Carlo posterior of one image from a ``scripts/predict.py --save-samples`` npz.

    python scripts/predict.py --model checkpoints/dig_yfcc44m_geoclip.pt --samples 1024 --save-samples out/p.npz photo.jpg
    python scripts/fig_posterior.py --npz out/p.npz --out figures/posterior_photo            # 3-D surface, auto extent
    python scripts/fig_posterior.py --npz out/p.npz --extent 10 75 5 55 --mode joy --gt 25.0 34.9 --out ...
    python scripts/fig_posterior.py --npz out/p.npz --global --out ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.paths import land_mask_path  # noqa: E402
from dig.viz import SurfaceStyle, auto_extent, coastlines, kde_on_grid, render_ridgeline, render_surface3d  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, help="output of scripts/predict.py --save-samples")
    ap.add_argument("--index", type=int, default=0, help="which image in the npz")
    ap.add_argument("--extent", type=float, nargs=4, default=None, metavar=("LON0", "LON1", "LAT0", "LAT1"))
    ap.add_argument("--global", dest="glob", action="store_true", help="whole-world extent")
    ap.add_argument("--pad", type=float, default=12.0, help="degrees of padding around the samples (auto extent)")
    ap.add_argument("--bw-km", type=float, default=250.0, help="KDE bandwidth (great-circle km)")
    ap.add_argument("--n-rows", type=int, default=260, help="latitude grid size / number of ridgeline rows")
    ap.add_argument("--n-lon", type=int, default=400, help="longitude grid size")
    ap.add_argument("--abs-norm", type=float, default=None,
                    help="normalise heights by this absolute peak (per-sample kernel units, shared across panels) instead of the panel's own peak")
    ap.add_argument("--mode", default="surface3d", choices=["surface3d", "joy"])
    ap.add_argument("--gt", type=float, nargs=2, default=None, metavar=("LAT", "LON"), help="mark a ground-truth location")
    ap.add_argument("--coast-res", default="50m", choices=["110m", "50m", "10m"])
    ap.add_argument("--figsize", type=float, nargs=2, default=[6.0, 5.0])
    # style (shared)
    ap.add_argument("--cmap", default="Blues")
    ap.add_argument("--cmin", type=float, default=0.30, help="colormap position at zero density")
    ap.add_argument("--cmax", type=float, default=0.95, help="colormap position at peak density")
    ap.add_argument("--alpha", type=float, default=0.78, help="fill opacity")
    ap.add_argument("--thresh", type=float, default=0.02, help="fraction of peak below which nothing is drawn")
    # surface3d
    ap.add_argument("--zscale", type=float, default=1.0, help="(3d) height multiplier on normalised density")
    ap.add_argument("--ramp", type=float, default=0.25, help="(3d) density fraction over which the fill alpha ramps to full")
    ap.add_argument("--zoom", type=float, default=1.0, help="(3d) axes zoom to trim margins")
    ap.add_argument("--zbox", type=float, default=15.0, help="(3d) box aspect of the z axis, in 'degrees'")
    ap.add_argument("--elev", type=float, default=38.0)
    ap.add_argument("--azim", type=float, default=-90.0)
    ap.add_argument("--n-strands", type=int, default=0, help="(3d) number of longitude striation lines (0 = none)")
    ap.add_argument("--strand-lw", type=float, default=0.22)
    ap.add_argument("--strand-alpha", type=float, default=0.45)
    ap.add_argument("--ocean-color", default="#ebebeb", help="(3d) floor colour for non-land; '' disables")
    ap.add_argument("--land-color", default="", help="(3d) floor colour for land; '' leaves the background")
    ap.add_argument("--gt-color", default="#d62728")
    ap.add_argument("--crop-box", action="store_true", help="(3d) crop to the projected 3-D box, not the ink")
    # joy
    ap.add_argument("--height", type=float, default=9.0, help="(joy) ridge height in degrees of latitude at density 1")
    ap.add_argument("--lw", type=float, default=0.9, help="(joy) ridge outline width")
    ap.add_argument("--edge", default=None, help="(joy) fixed outline colour; default follows the fill")
    ap.add_argument("--row-gamma", type=float, default=0.50, help="(joy) exponent on per-row mass; 1 = global scaling, 0 = every row the same height")
    ap.add_argument("--no-row-norm", dest="row_norm", action="store_false", help="(joy) plain global scaling")
    ap.add_argument("--front-low", action="store_true", help="(joy) draw southern rows in front")
    ap.add_argument("--out", required=True, help="output path without extension (.pdf and .png are written)")
    args = ap.parse_args()

    z = np.load(args.npz)
    xyz = z["samples_xyz"][args.index]  # (K, 3)
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    print(f"K={len(lat)} samples; prediction ({z['latlon'][args.index][0]:.3f}, {z['latlon'][args.index][1]:.3f})")
    if args.glob:
        ext = (-180.0, 180.0, -60.0, 85.0)
    elif args.extent:
        ext = tuple(args.extent)
    else:
        ext = auto_extent(lat, lon, args.pad)
    lon0, lon1, lat0, lat1 = ext
    print(f"extent lon [{lon0:.1f}, {lon1:.1f}]  lat [{lat0:.1f}, {lat1:.1f}]")
    glat, glon = np.linspace(lat0, lat1, args.n_rows), np.linspace(lon0, lon1, args.n_lon)
    lon_k = lon % 360.0 if lon1 > 180 else lon  # samples in the extent's frame
    dens = kde_on_grid(lat, lon_k, glat, glon, args.bw_km)
    if dens.max() <= 0:
        raise SystemExit("no density inside the extent: no samples fall in it")
    print(f"peak density (per-sample kernel units): {dens.max() / len(lat):.4f}")
    dens /= (args.abs_norm * len(lat)) if args.abs_norm else dens.max()
    coasts = coastlines(args.coast_res)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gt = tuple(args.gt) if args.gt else None
    if gt is not None:  # put the marker into the extent's longitude frame (auto extents may wrap past +/-180)
        glon_gt = gt[1] + 360.0 if (lon1 > 180 and gt[1] < lon0) else gt[1] - 360.0 if (lon0 < -180 and gt[1] > lon1) else gt[1]
        gt = (gt[0], glon_gt)

    if args.mode == "surface3d":
        st = SurfaceStyle(cmap=args.cmap, cmin=args.cmin, cmax=args.cmax, alpha=args.alpha, thresh=args.thresh, ramp=args.ramp,
                          zscale=args.zscale, zbox=args.zbox, zoom=args.zoom, elev=args.elev, azim=args.azim, n_strands=args.n_strands,
                          strand_lw=args.strand_lw, strand_alpha=args.strand_alpha, ocean_color=args.ocean_color,
                          land_color=args.land_color, gt_color=args.gt_color)
        fig = plt.figure(figsize=args.figsize, dpi=150)
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        mask = np.load(land_mask_path()) if (st.ocean_color or st.land_color) and land_mask_path().exists() else None
        render_surface3d(ax, glon, glat, dens, coasts, ext, st, gt=gt, land_mask=mask)
        fig.subplots_adjust(0, 0, 1, 1)
        from matplotlib.transforms import Bbox
        fig.canvas.draw()
        dpi, pad = fig.dpi, 8
        if args.crop_box:
            from mpl_toolkits.mplot3d import proj3d
            M, zt = ax.get_proj(), ax.get_zlim()[1]
            px = np.array([ax.transData.transform(proj3d.proj_transform(cx, cy, cz, M)[:2])
                           for cx in (lon0, lon1) for cy in (lat0, lat1) for cz in (0.0, zt)])
            bb = Bbox.from_extents((px[:, 0].min() - pad) / dpi, (px[:, 1].min() - pad) / dpi,
                                   (px[:, 0].max() + pad) / dpi, (px[:, 1].max() + pad) / dpi)
        else:
            rgba = np.asarray(fig.canvas.buffer_rgba())
            ink = np.where((rgba[..., :3] < 250).any(-1))
            H = rgba.shape[0]
            bb = Bbox.from_extents((ink[1].min() - pad) / dpi, (H - 1 - ink[0].max() - pad) / dpi,
                                   (ink[1].max() + pad) / dpi, (H - 1 - ink[0].min() + pad) / dpi)
        fig.savefig(out.with_suffix(".pdf"), bbox_inches=bb)
        fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches=bb)
    else:
        fig, ax = plt.subplots(figsize=args.figsize, dpi=150)
        render_ridgeline(ax, glon, glat, dens, coasts, ext, height=args.height, thresh=args.thresh, cmap=args.cmap,
                         cmin=args.cmin, cmax=args.cmax, alpha=args.alpha, lw=args.lw, row_gamma=args.row_gamma, gt=gt,
                         front_low=args.front_low, row_norm=args.row_norm, edge=args.edge)
        fig.tight_layout(pad=0.1)
        fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"[saved] {out.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
