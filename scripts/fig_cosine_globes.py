#!/usr/bin/env python
"""Cosine-similarity globes along a sampling trajectory, from a ``scripts/dump_trajectories.py`` npz.

    python scripts/fig_cosine_globes.py --npz out/traj.npz --list                      # where each trajectory decodes
    python scripts/fig_cosine_globes.py --npz out/traj.npz --sample 3 --out figures/globes
    python scripts/fig_cosine_globes.py --npz out/traj.npz --max-over-samples --inset-deg 3 --out figures/globes_all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.dig.latents import LatentStandardizer  # noqa: E402
from dig.encoders import build_encoder  # noqa: E402
from dig.viz import cap_raster, coastlines, cosine_fields, draw_disc, embed_pixels, hav, ortho_xy  # noqa: E402
from dig.viz.cosine import ZOOM_COLOR, cluster_groups, spherical_mean_latlon  # noqa: E402

MAX_INSETS = 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, help="output of scripts/dump_trajectories.py")
    ap.add_argument("--sample", type=int, default=None, help="index of the ONE trajectory to show (into the --samples subset if given; default: the one decoding closest to the ground truth, else 0)")
    ap.add_argument("--samples", type=int, nargs="+", default=None, help="restrict everything to this SUBSET of trajectory indices")
    ap.add_argument("--list", action="store_true", help="print where each trajectory decodes, then exit")
    ap.add_argument("--state", default="x", choices=["x", "xhat"], help="x = noisy state z_t (pure noise at gamma 0); xhat = the model's current clean estimate")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0], help="frames to draw (nearest stored gamma)")
    ap.add_argument("--center", type=float, nargs=2, default=None, metavar=("LAT", "LON"), help="view centre (default: the decoded point)")
    ap.add_argument("--cap-deg", type=float, default=90.0, help="angular radius of the visible cap (90 = hemisphere)")
    ap.add_argument("--res", type=int, default=900, help="globe raster size in pixels")
    ap.add_argument("--shade", type=float, default=0.28, help="limb darkening strength (0 = flat)")
    ap.add_argument("--inset-deg", type=float, default=0.0, help="magnified insets: cap radius in degrees (0 = off)")
    ap.add_argument("--inset-res", type=int, default=400)
    ap.add_argument("--inset-centers", type=float, nargs="+", default=None, metavar="L",
                    help="inset centres as lat lon pairs (default: the decoded point, or one per 1,000 km cluster with --max-over-samples)")
    ap.add_argument("--inset-boxes", type=float, nargs="+", default=None, metavar="B",
                    help="x y w h per inset in globe-axes coordinates (default: one -> right of the globe, two -> flanking)")
    ap.add_argument("--strip-insets", action="store_true", help="also draw insets on the multi-frame strip (set --inset-boxes to keep them clear of the neighbours)")
    ap.add_argument("--polar-mask", type=float, default=0.0, help="fade |lat| above this many degrees to the floor colour (0 = off)")
    ap.add_argument("--polar-feather", type=float, default=12.0, help="degrees over which the polar mask fades in")
    ap.add_argument("--vmin", type=float, default=0.0)
    ap.add_argument("--vmax", type=float, default=None, help="default: max cosine in the final frame")
    ap.add_argument("--cmap", default="turbo")
    ap.add_argument("--cmap-lo", type=float, default=0.08, help="colormap position at vmin")
    ap.add_argument("--coast", default="#ffffff", help="coastline color")
    ap.add_argument("--coast-lw", type=float, default=0.7)
    ap.add_argument("--no-coast", action="store_true")
    ap.add_argument("--marker", action="store_true", help="mark the decoded location on the last globe")
    ap.add_argument("--max-over-samples", action="store_true", help="per pixel, the max cosine over all (selected) trajectories")
    ap.add_argument("--mark-samples", action="store_true", help="(with --max-over-samples) dot every decoded sample on the last globe")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="output directory (required unless --list)")
    args = ap.parse_args()
    if not args.list and args.out is None:
        ap.error("--out is required")

    z = np.load(args.npz)
    X = z[args.state].astype(np.float32)  # (T, K, D)
    gam, fin, gt = z["gamma"], z["final_latlon_lm"], z["gt_latlon"]
    T, K, D = X.shape
    has_gt = bool(np.isfinite(gt).all())
    err = hav(fin[:, 0], fin[:, 1], gt[0], gt[1]) if has_gt else np.zeros(K)
    if args.list:
        print(f"{K} trajectories" + (f"; GT ({gt[0]:.3f}, {gt[1]:.3f})" if has_gt else ""))
        for k in np.argsort(err):
            print(f"  sample {k:3d}: decodes to ({fin[k, 0]:8.3f}, {fin[k, 1]:9.3f})" + (f"  {err[k]:9.1f} km from GT" if has_gt else ""))
        return
    if args.samples is not None:
        X, fin, err, K = X[:, args.samples], fin[args.samples], err[args.samples], len(args.samples)
    k = int(np.argmin(err)) if args.sample is None else args.sample
    lat0, lon0 = args.center if args.center else (float(fin[k, 0]), float(fin[k, 1]))
    frames = sorted({int(np.argmin(np.abs(gam - g))) for g in args.gammas})
    print(f"sample {k}: decodes to ({fin[k, 0]:.3f}, {fin[k, 1]:.3f}); frames at gamma {[round(float(gam[f]), 3) for f in frames]}; "
          f"centre ({lat0:.2f}, {lon0:.2f}), cap {args.cap_deg} deg")

    dev = torch.device(args.device)
    enc = build_encoder(str(z["encoder"]), dev)
    std = LatentStandardizer(torch.from_numpy(z["latent_mean"]), torch.from_numpy(z["latent_var"])).to(dev)
    inside, plat, plon, R = cap_raster(lat0, lon0, args.cap_deg, args.res)
    Gn = embed_pixels(enc, std, plat[inside], plon[inside], dev)
    cos = cosine_fields(Gn, X, frames, k, args.max_over_samples)
    print(f"embedded {int(inside.sum()):,} pixels with {z['encoder']}")

    ins = []
    if args.inset_deg > 0:
        if args.inset_centers is not None:
            centers = [(args.inset_centers[i], args.inset_centers[i + 1]) for i in range(0, len(args.inset_centers), 2)]
        elif args.max_over_samples:
            groups = sorted(cluster_groups(fin), key=len, reverse=True)  # largest clusters first
            if len(groups) > MAX_INSETS:
                print(f"[insets] {len(groups)} clusters; drawing the {MAX_INSETS} largest (pass --inset-centers to choose)")
            centers = [spherical_mean_latlon(fin[g]) for g in groups[:MAX_INSETS]]
        else:
            centers = [(float(fin[k, 0]), float(fin[k, 1]))]
        centers.sort(key=lambda c: ortho_xy(c[0], c[1], lat0, lon0)[0])  # west -> east on the view
        if args.inset_boxes is not None:
            boxes = [list(args.inset_boxes[i:i + 4]) for i in range(0, len(args.inset_boxes), 4)]
            assert len(boxes) >= len(centers), "--inset-boxes needs x y w h per inset"
        elif len(centers) == 1:
            boxes = [[0.74, -0.10, 0.64, 0.64]]
        elif len(centers) == 2:
            boxes = [[-0.36, -0.08, 0.60, 0.60], [0.76, -0.08, 0.60, 0.60]]
        else:  # three: stacked to the right, inside the figure's vertical range
            boxes = [[0.78, -0.10 + 0.40 * i, 0.40, 0.40] for i in range(len(centers))]
        for (cla, clo), box in zip(centers, boxes):
            i_inside, i_lat, i_lon, i_R = cap_raster(cla, clo, args.inset_deg, args.inset_res)
            ins.append(dict(inside=i_inside, R=i_R, center=(cla, clo), box=box,
                            cos=cosine_fields(embed_pixels(enc, std, i_lat[i_inside], i_lon[i_inside], dev), X, frames, k, args.max_over_samples)))
            print(f"inset at ({cla:.2f}, {clo:.2f}): {args.inset_deg} deg cap (~{2 * args.inset_deg * 111.2:.0f} km across), box {box}")
    polar = (np.clip((np.abs(plat[inside]) - args.polar_mask) / max(args.polar_feather, 1e-6), 0, 1) if args.polar_mask else None)
    vmax = args.vmax if args.vmax is not None else max([float(cos[-1].max())] + [float(i["cos"][-1].max()) for i in ins])
    for j, f in enumerate(frames):
        print(f"  gamma {gam[f]:.3f}: globe cos median {np.median(cos[j]):+.3f}  p99 {np.percentile(cos[j], 99):+.3f}  max {cos[j].max():+.3f}"
              + "".join(f"   | inset max {i['cos'][j].max():+.3f}" for i in ins))
    cmap = plt.get_cmap(args.cmap)
    segs = [] if args.no_coast else coastlines("50m")
    segs_in = [] if (args.no_coast or not ins) else coastlines("10m")

    def draw(ax, j, title=None, mark=False, with_insets=True):
        draw_disc(ax, cos[j], inside, R, args.cap_deg, (lat0, lon0), segs, args.vmin, vmax, cmap, args.cmap_lo, args.shade, polar,
                  coast=args.coast, coast_lw=args.coast_lw)
        if mark:
            mx, my, _ = ortho_xy(fin[k, 0], fin[k, 1], lat0, lon0)
            ax.plot([mx], [my], marker="x", ms=9, mew=2, color="white", zorder=4)
        if args.mark_samples and args.max_over_samples and j == len(frames) - 1:
            sx, sy, sc = ortho_xy(fin[:, 0], fin[:, 1], lat0, lon0)
            v = sc > np.cos(np.radians(args.cap_deg))
            ax.scatter(sx[v], sy[v], s=9, c="white", edgecolors="black", linewidths=0.4, zorder=4)
        if with_insets:
            from matplotlib.patches import ConnectionPatch
            for i in ins:
                mxx, myy, _ = ortho_xy(i["center"][0], i["center"][1], lat0, lon0)
                ring = 0.07 * R
                ax.add_patch(plt.Circle((mxx, myy), ring, fill=False, ec=ZOOM_COLOR, lw=1.4, zorder=4))
                iax = ax.inset_axes(i["box"])
                draw_disc(iax, i["cos"][j], i["inside"], i["R"], args.inset_deg, i["center"], segs_in, args.vmin, vmax, cmap,
                          args.cmap_lo, 0.0, None, coast=args.coast, coast_lw=1.0)
                iax.patches[-1].set_edgecolor(ZOOM_COLOR); iax.patches[-1].set_linewidth(1.6)
                bx, by, bw, bh = i["box"]
                cx, cy = ((bx + bw / 2) * 2.04 - 1.02) * R, ((by + bh / 2) * 2.04 - 1.02) * R
                phi = np.arctan2(cy - myy, cx - mxx)
                for dphi in (np.pi / 2, -np.pi / 2):
                    ax.add_artist(ConnectionPatch(xyA=(mxx + ring * np.cos(phi + dphi), myy + ring * np.sin(phi + dphi)), coordsA=ax.transData,
                                                  xyB=(i["R"] * np.cos(phi + dphi), i["R"] * np.sin(phi + dphi)), coordsB=iax.transData,
                                                  color=ZOOM_COLOR, lw=1.0, zorder=5))
        if title:
            ax.set_title(title, fontsize=14)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 3.5))
    for j, (ax, f) in enumerate(zip(np.atleast_1d(axs), frames)):
        draw(ax, j, f"$t = {gam[f]:.3f}$", mark=args.marker and j == len(frames) - 1, with_insets=args.strip_insets)
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", cmap(np.linspace(args.cmap_lo, 1, 256))),
                               norm=plt.Normalize(args.vmin, vmax))
    cb = fig.colorbar(sm, ax=list(np.atleast_1d(axs)), fraction=0.012, pad=0.01)
    cb.set_label("cosine similarity", fontsize=11)
    fig.savefig(out / "strip.pdf", bbox_inches="tight"); fig.savefig(out / "strip.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    for j, f in enumerate(frames):
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        draw(ax, j, mark=args.marker and j == len(frames) - 1)
        fig.savefig(out / f"globe_t{gam[f]:.3f}.png", dpi=250, bbox_inches="tight", transparent=True)
        fig.savefig(out / f"globe_t{gam[f]:.3f}.pdf", bbox_inches="tight", transparent=True)
        plt.close(fig)
    np.savez(out / "meta.npz", sample=k, max_over_samples=args.max_over_samples, subset=np.array(args.samples or []), frames=frames,
             gammas=gam[frames], center=(lat0, lon0), cap_deg=args.cap_deg, inset_deg=args.inset_deg,
             inset_centers=np.array([i["center"] for i in ins]), vmin=args.vmin, vmax=vmax, decoded=fin[k], gt=gt, npz=str(args.npz))
    print(f"[saved] {out}/strip.{{png,pdf}}, {len(frames)} globes (png+pdf) and meta.npz")


if __name__ == "__main__":
    main()
