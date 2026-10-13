<div align="center">

# X Marks the Spot:<br/>Diffusion for Image Geolocalization with Location Representations

[![arXiv](https://img.shields.io/badge/arXiv-Paper-red)](https://github.com/mvrl/DIG)
[![Project Page](https://img.shields.io/badge/Project-Website-green)](https://github.com/mvrl/DIG)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Models-yellow)](https://huggingface.co/MVRL/DIG)

<img src="assets/figures/teaser.png" width="800">

<br/>

[Brian Wei](https://brian-j-wei.github.io/),
[Chih-Chuan Hsu](https://leohsuprogramminglab.github.io/),
[Tianyi Gao](https://humblegamer.github.io/),
[Dan Cher](https://dcher95.github.io/),
[Eric Xing](https://ericx003.github.io/),
[Danielle Beaulieu](https://danni-beaulieu.github.io/),
[Nathan Jacobs](https://jacobsn.github.io/)

Official implementation of **DIG** (Diffusion for Image Geolocalization) and the **Location Autoencoder (LAE)**.

</div>

DIG predicts where a photograph was taken by diffusion in the embedding space of a pretrained location
encoder (GeoCLIP, SatCLIP or TTE), conditioned on image features. A generated embedding is mapped back
to a coordinate on the sphere by the Location Autoencoder (LAE).

## Install

```bash
conda create -n dig python=3.12 && conda activate dig
pip install torch torchvision                 # pick your CUDA build at https://pytorch.org
pip install -e ".[features]"                  # + transformers / pillow for on-the-fly image features
pip install -e ".[viz]"                       # optional: figures (matplotlib, geopandas)
```

Location-encoder weights are fetched automatically on first use, pinned to the revisions the models
were trained against:

| encoder | source | dimension |
|---|---|---|
| GeoCLIP | `pip install geoclip` (weights bundled) | 512 |
| SatCLIP | HuggingFace `microsoft/SatCLIP-ViT16-L40` | 256 |
| TTE | HuggingFace `MVRL/TTE` | 512 |

Image features use HuggingFace `geolocal/StreetCLIP` and `facebook/dinov3-vitl16-pretrain-lvd1689m`.

## Released models

<div align="center">
<img src="assets/figures/method.png" width="900">
</div>

We train a **Location Autoencoder (LAE)** as seen in (a): a residual MLP decoder with GELU activations
(width 768, depth 8), trained on uniformly sampled land coordinates to invert a frozen location encoder,
with a few Levenberg-Marquardt steps on the encoder at test time.

**DIG** as seen in (b) is an AdaLN MLP diffusion model (depth 28, width 1152) that denoises the
standardized location embedding conditioned on StreetCLIP and DINOv3 image features; at test time it
samples an embedding in 50 Euler steps and the LAE decodes it to a coordinate.

| checkpoint | training set | location representation | steps |
|---|---|---|---|
| `dig_osv5m_geoclip.pt` | OSV-5M | GeoCLIP | 1M |
| `dig_osv5m_satclip.pt` | OSV-5M | SatCLIP | 1M |
| `dig_osv5m_tte.pt` | OSV-5M | TTE | 1M |
| `dig_mp16_geoclip.pt` | MP-16 | GeoCLIP | 1M |
| `dig_mp16_satclip.pt` | MP-16 | SatCLIP | 1M |
| `dig_mp16_tte.pt` | MP-16 | TTE | 1M |
| `dig_yfcc44m_geoclip.pt` | YFCC-44M | GeoCLIP | 1M |
| `dig_yfcc44m_satclip.pt` | YFCC-44M | SatCLIP | 1M |
| `dig_yfcc44m_tte.pt` | YFCC-44M | TTE | 1M |
| `dig_yfcc44m_geoclip_10m.pt` | YFCC-44M | GeoCLIP | 10M |
| `lae_geoclip.pt`, `lae_satclip.pt`, `lae_tte.pt` | uniform land | decoders | 6.1M / 400k / 1.5M |

Checkpoints are hosted on HuggingFace at `MVRL/DIG`. Any `--model` / `--lae` argument accepts a model
name and fetches it into `checkpoints/` (or `$DIG_CHECKPOINTS`) on first use; to fetch everything up
front:

```bash
hf auth login                                   # the repo is private: needs an account with access
python scripts/download_checkpoints.py          # all 13 files (~17 GB), verified against the repo's sha256 manifest
```

## Quick start

```bash
# one prediction per image
python scripts/predict.py --model dig_yfcc44m_geoclip photo1.jpg photo2.jpg

# a posterior: 256 samples per image, prediction = mean of the largest 200-km cluster
python scripts/predict.py --model dig_yfcc44m_geoclip --samples 256 --aggregate mode \
    --save-samples out/photo.npz photo.jpg
python scripts/fig_posterior.py --npz out/photo.npz --out figures/photo_posterior

# cosine-similarity globes along the sampling trajectory
python scripts/dump_trajectories.py --model dig_yfcc44m_geoclip --image photo.jpg --k 16 --out out/traj.npz
python scripts/fig_cosine_globes.py --npz out/traj.npz --max-over-samples --inset-deg 3 --out figures/photo_globes
```

In Python:

```python
from dig.inference import DIGPipeline
pipe = DIGPipeline("dig_yfcc44m_geoclip", device="cuda")
res = pipe.predict(["photo.jpg"])                                            # res["latlon"]: (1, 2) degrees
res = pipe.predict(["photo.jpg"], num_samples=64, aggregate_rule="mode")    # res["samples_latlon"]: (1, 64, 2)
```

`--aggregate` options for multi-sample prediction: `center` (spherical mean), `mode` (largest-cluster
mean), `medoid`, `cmedoid`, `zmean` (decode the mean latent), `cmean` (decode the largest cluster's
mean latent).

Notes on the figures: `--image` inputs need the `features` extra; the figure scripts download
Natural Earth coastlines (a few MB) into `assets/natural_earth/` on first use and fall back to the
land mask offline. The commands above use the released inference defaults (50 steps, guidance
scale 3); the paper's figures used more samples and steps (1024 samples and `--bw-km 60` for the
posterior surfaces; trajectories at 250 steps; globe panels with `--polar-mask 70 --vmax 1`).

## Training

DIG trains on precomputed, row-aligned caches of image features and location latents; no images or
encoders are touched during training. Data preparation (downloads, manifests, feature and latent
caches) is described in [docs/DATA.md](docs/DATA.md). Then:

```bash
export DIG_DATA=/path/to/data
python scripts/train_dig.py --config configs/dig/osv5m_geoclip.yaml            # single GPU
torchrun --nproc_per_node=4 scripts/train_dig.py --config configs/dig/yfcc44m_geoclip.yaml
python scripts/export_dig_checkpoints.py --src outputs/dig_mp16_geoclip/checkpoints/step01000000.pt \
    --encoder geoclip --dataset mp16 --latent-stats assets/latent_stats/mp16_geoclip.pt --out checkpoints/dig_mp16_geoclip.pt
```

The ten `<dataset>_<encoder>.yaml` configs in `configs/dig/` are the released recipes;
`osv5m_geoclip_base.yaml` is the smaller (768x12, 400k-step) ablation base. Evaluation during training is off by
default (the released models trained on the full split); `eval.holdout_fraction` holds out a random
subset and reports geodesic metrics on it.

LAE decoders need no image data (coordinates are sampled on the fly), only the land mask
`assets/land_mask.npy`, built once from Natural Earth (`pip install -e ".[landmask]"`):

```bash
python scripts/build_land_mask.py --res 7200          # ~1 min; 3600 x 7200 cells, 26 MB
```

```bash
python scripts/train_lae.py --encoder geoclip --total-steps 6100000 --out outputs/lae_geoclip
python scripts/export_lae_checkpoints.py --encoder geoclip --src outputs/lae_geoclip/checkpoints/step06100000.pt --out checkpoints/lae_geoclip.pt
```

## Repository map

```
dig/encoders/     GeoCLIP / SatCLIP / TTE location encoders (off the shelf, pinned revisions)
dig/lae/          LAE: decoder, uniform-land sampling, LM refinement, training
dig/dig/          DIG: denoiser, sigmoid schedule, flow objective + Euler/CFG sampler, trainer,
                  DIGModel bundle and release checkpoint format
dig/features/     StreetCLIP + DINOv3 conditioning features (live or cached)
dig/data/         row-aligned feature/latent caches; image byte sources for caching
dig/inference.py  DIGPipeline (image -> features -> DIG -> LAE) and multi-sample aggregation
dig/viz/          coastlines, cosine globes, posterior surfaces
configs/dig/      the 10 released DIG training configs + the Base-size ablation config
scripts/          predict, figures, caching, training, checkpoint export; scripts/data/ for downloads and manifests
assets/           latent statistics and the YFCC-44M exclusion list (shipped); land mask (built by a script) and coastlines (auto-downloaded)
checkpoints/      released weights (downloaded separately)
```

## Acknowledgements

This work was heavily inspired by [PLONK](https://github.com/nicolas-dufour/plonk) and
[RAE](https://github.com/bytetriper/RAE).

## License

Code: MIT (see `LICENSE`). Third-party components: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

**The released DIG checkpoints (`dig_*.pt`) are for academic, non-commercial research use only.** They
condition on StreetCLIP features (CC-BY-NC-4.0) and were trained on datasets with academic-use terms
(OSV-5M, MP16-Pro, YFCC100M); the weights inherit those terms. The LAE decoders (`lae_*.pt`) are
released under the code licence.

## Additional Links

Check out our lab website for other work:
* Multimodal Vision Research Lab (MVRL) — [Link](https://mvrl.cse.wustl.edu/)
* Related works from MVRL — [Link](https://mvrl.cse.wustl.edu/publications/)
