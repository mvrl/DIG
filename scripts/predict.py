#!/usr/bin/env python
"""Geolocate images with a DIG model.

    # one sample per image: prints lat, lon per image
    python scripts/predict.py --model checkpoints/dig_yfcc44m_geoclip.pt img1.jpg img2.jpg

    # Monte-Carlo posterior: 256 samples per image, saved as npz, prediction = largest-cluster mean
    python scripts/predict.py --model checkpoints/dig_yfcc44m_geoclip.pt --samples 256 \
        --aggregate mode --save-samples out/posterior.npz photo.jpg

    # precomputed conditioning features instead of images: an (N, 2048) .npy of [streetclip | dinov3]
    python scripts/predict.py --model ... --features feats.npy --out preds.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.inference import AGGREGATIONS, DIGPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="image files")
    ap.add_argument("--model", required=True, help="released model name (e.g. dig_yfcc44m_geoclip; fetched on first use) or a checkpoint path")
    ap.add_argument("--lae", default=None, help="LAE decoder name or path (default: lae_<encoder> for the model's encoder)")
    ap.add_argument("--features", default=None,
                    help="precomputed conditioning features instead of images: one .npy (N, 2048), or a comma list of per-feature "
                         ".npy caches concatenated in the model's feature order (e.g. test_streetclip.npy,test_dinov3.npy)")
    ap.add_argument("--samples", type=int, default=1, help="samples per image (1 = main-paper setting)")
    ap.add_argument("--aggregate", default="mode", choices=AGGREGATIONS,
                    help="how K>1 samples are reduced to one prediction (default: largest-cluster mean)")
    ap.add_argument("--cluster-km", type=float, default=200.0, help="cluster radius for mode / cmedoid / cmean")
    ap.add_argument("--num-steps", type=int, default=None, help="Euler steps (default: released 50)")
    ap.add_argument("--guidance-scale", type=float, default=None, help="classifier-free guidance scale s (1 = none; default: released 3.0)")
    ap.add_argument("--lm-steps", type=int, default=None, help="LM refinement steps (default: released per encoder)")
    ap.add_argument("--no-refine", action="store_true", help="skip LM refinement")
    ap.add_argument("--no-fast", action="store_true",
                    help="original sampler and LM refiner (the paper's path) instead of the fast ones (float32 rounding apart)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256, help="images per sampling call")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="CSV of predictions (default: print)")
    ap.add_argument("--save-samples", default=None, help="npz with all K samples (latlon, xyz, raw latents)")
    args = ap.parse_args()
    if not args.images and args.features is None:
        ap.error("give image files or --features")

    pipe = DIGPipeline(args.model, args.lae, lm_steps=args.lm_steps, device=args.device, fast=not args.no_fast)
    print(f"[model] {args.model}: {pipe.dig.encoder} / {pipe.dig.dataset} (step {pipe.dig.step}); "
          f"LAE lm_steps={pipe.lae.lm_steps}; features {' + '.join(pipe.dig.features)}")
    gen = torch.Generator(device=pipe.device).manual_seed(args.seed)
    kw = dict(num_samples=args.samples, aggregate_rule=args.aggregate if args.samples > 1 else None,
              cluster_km=args.cluster_km, num_steps=args.num_steps, guidance_scale=args.guidance_scale,
              refine=not args.no_refine, generator=gen, batch=args.batch)
    if args.features is not None:
        cond = torch.from_numpy(np.concatenate([np.asarray(np.load(f, mmap_mode="r"), dtype=np.float32)
                                                for f in args.features.split(",")], axis=-1))
        names = [str(i) for i in range(cond.shape[0])]
        res = pipe.predict_from_features(cond, **kw)
    else:
        names = args.images
        res = pipe.predict(args.images, **kw)

    import csv, io
    ll = res["latlon"].numpy()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["image", "latitude", "longitude"])
    for n, (la, lo) in zip(names, ll):
        w.writerow([n, f"{la:.6f}", f"{lo:.6f}"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(buf.getvalue())
        print(f"[saved] {args.out}")
    else:
        print(buf.getvalue(), end="")
    if args.save_samples:
        Path(args.save_samples).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_samples, latlon=ll, samples_latlon=res["samples_latlon"].numpy(),
                            samples_xyz=res["samples_xyz"].numpy(), latents=res["latents"].numpy().astype(np.float16),
                            names=np.array(names), model=str(args.model), samples=args.samples,
                            aggregate=args.aggregate, num_steps=args.num_steps or pipe.dig.sampler["num_steps"],
                            guidance_scale=args.guidance_scale if args.guidance_scale is not None else pipe.dig.sampler["guidance_scale"],
                            seed=args.seed, lae=str(args.lae or f"lae_{pipe.dig.encoder}.pt"), lm_steps=pipe.lae.lm_steps,
                            refine=not args.no_refine, fast=not args.no_fast, cluster_km=args.cluster_km,
                            device=str(pipe.device))
        print(f"[saved] {args.save_samples}  ({ll.shape[0]} images x {args.samples} samples)")


if __name__ == "__main__":
    main()
