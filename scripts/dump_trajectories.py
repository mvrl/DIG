#!/usr/bin/env python
"""Record full sampling trajectories for one image: the data behind the cosine-globe figures."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.geometry import geodesic_km, latlon_to_unit, unit_to_latlon  # noqa: E402
from dig.inference import DIGPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="released model name (e.g. dig_yfcc44m_geoclip; fetched on first use) or a checkpoint path")
    ap.add_argument("--lae", default=None, help="LAE decoder name or path (default: lae_<encoder> for the model's encoder)")
    ap.add_argument("--image", default=None, help="image file (features computed live; needs the `features` extra)")
    ap.add_argument("--features", default=None,
                    help="precomputed conditioning features: one .npy (N, 2048), or a comma list of per-feature .npy files "
                         "concatenated in the model's feature order (e.g. test_streetclip.npy,test_dinov3.npy); memory-mapped")
    ap.add_argument("--row", type=int, default=0, help="which row of --features")
    ap.add_argument("--k", type=int, default=16, help="trajectories (noise draws)")
    ap.add_argument("--num-steps", type=int, default=None, help="Euler steps (default: 50)")
    ap.add_argument("--guidance-scale", type=float, default=None, help="classifier-free guidance scale s (1 = none; default: 3.0)")
    ap.add_argument("--lm-steps", type=int, default=None, help="LM refinement steps for final_latlon_lm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gt-latlon", type=float, nargs=2, default=None, help="optional ground truth, stored for the marker")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="output .npz")
    args = ap.parse_args()
    if (args.image is None) == (args.features is None):
        ap.error("give exactly one of --image / --features")

    # the trace needs the original sampler; the LM stays on the same (original) path
    pipe = DIGPipeline(args.model, args.lae, lm_steps=args.lm_steps, device=args.device, fast=False)
    dig, lae = pipe.dig, pipe.lae
    if args.image:
        cond = pipe.features([args.image])
    else:
        parts = [np.asarray(np.load(f, mmap_mode="r")[args.row : args.row + 1], dtype=np.float32) for f in args.features.split(",")]
        cond = torch.from_numpy(np.concatenate(parts, axis=-1))
    guidance_scale = dig.sampler["guidance_scale"] if args.guidance_scale is None else args.guidance_scale
    num_steps = dig.sampler["num_steps"] if args.num_steps is None else args.num_steps
    K, T, D = args.k, num_steps + 1, dig.latent_dim
    print(f"[model] {dig.encoder}/{dig.dataset} step {dig.step}; K={K} steps={num_steps} guidance_scale={guidance_scale}")

    t0 = time.time()
    trace: list = []
    gen = torch.Generator(device=pipe.device).manual_seed(args.seed)
    with torch.no_grad():
        x0 = torch.randn(K, D, device=pipe.device, generator=gen)
        cc = cond.to(pipe.device).repeat(K, 1)
        x_final = dig.flow.sample(dig.net, (K, D), cc, pipe.device, num_steps=num_steps, guidance_scale=guidance_scale,
                                  x0=x0, trace=trace, trace_every=1)
        assert len(trace) == T
        gammas = np.array([f["gamma"] for f in trace], np.float32)
        xs = torch.stack([f["x"] for f in trace])  # (T, K, D) standardized
        xhs = torch.stack([f["xhat"] for f in trace])
        raw_xh = dig.standardizer.denormalize(xhs.reshape(T * K, D).to(pipe.device))
        xhat_latlon = unit_to_latlon(lae.decode(raw_xh, refine=False)).cpu().numpy().reshape(T, K, 2)
        raw_fin = dig.standardizer.denormalize(x_final)
        fin_dec = unit_to_latlon(lae.decode(raw_fin, refine=False)).cpu().numpy()
        fin_lm = unit_to_latlon(lae.decode(raw_fin, refine=True)).cpu().numpy()
    msg = f"[done] {time.time()-t0:.0f}s"
    if args.gt_latlon:
        e = geodesic_km(latlon_to_unit(torch.from_numpy(fin_lm)), latlon_to_unit(torch.tensor([args.gt_latlon])).expand(K, 3))
        msg += f"; final+LM error km: median {e.median():.1f} min {e.min():.1f} max {e.max():.1f}"
    print(msg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, gamma=gammas, x=xs.half().numpy(), xhat=xhs.half().numpy(), xhat_latlon=xhat_latlon,
                        final_latlon_dec=fin_dec, final_latlon_lm=fin_lm,
                        gt_latlon=np.array(args.gt_latlon or [np.nan, np.nan], np.float32),
                        model=str(args.model), encoder=dig.encoder, latent_mean=dig.standardizer.mean.flatten().cpu().numpy(),
                        latent_var=dig.standardizer.var.flatten().cpu().numpy(), image=str(args.image or f"{args.features}[{args.row}]"),
                        guidance_scale=guidance_scale, num_steps=num_steps, seed=args.seed, lm_steps=lae.lm_steps,
                        dataset=str(dig.dataset), step=int(dig.step or -1))
    print(f"[saved] {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
