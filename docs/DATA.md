# Data preparation

DIG trains on **row-aligned caches**: for each dataset directory `$DIG_DATA/<dataset>/`

```
manifest_{split}.parquet        id, latitude, longitude (+ metadata)    row order is permanent
{split}_streetclip.npy          [N, 1024] fp16   StreetCLIP CLS         conditioning
{split}_dinov3.npy              [N, 1024] fp16   DINOv3 pooled          conditioning
{split}_{encoder}.npy           [N, D]    fp32   location latents       diffusion target (geoclip 512 / satclip 256 / tte 512)
{split}_valid.npy               [N] bool         rows used for training
{split}_{feature}.filled.npy    [N] bool         rows whose feature was computed (zero rows = the CFG null, excluded via valid)
```

Set `DIG_DATA` (default `<repo>/data`). Caching needs a GPU; the scripts shard by row and resume from
partial runs.

## OSV-5M

```bash
python scripts/data/download_osv5m.py --root $DIG_DATA/osv5m          # HF osv5m/osv5m (~260 GB) + manifests
python scripts/data/fetch_osv5m_streetclip.py --root $DIG_DATA/osv5m --split train   # PLONK's published StreetCLIP embeddings
python scripts/data/fetch_osv5m_streetclip.py --root $DIG_DATA/osv5m --split test
python scripts/cache_image_features.py --root $DIG_DATA/osv5m --split train --source osv5m --features dinov3
python scripts/cache_image_features.py --root $DIG_DATA/osv5m --split test  --source osv5m --features dinov3
for enc in geoclip satclip tte; do
  python scripts/cache_latents.py --root $DIG_DATA/osv5m --encoder $enc --split train
  python scripts/compute_latent_stats.py --root $DIG_DATA/osv5m --encoder $enc --out $DIG_ASSETS/latent_stats/my_osv5m_$enc.pt
done
```

The OSV-5M models use PLONK's published StreetCLIP embeddings (`osv5m/osv5m-wds`); the 2,094 test
images without one are excluded through `test_valid.npy`.

## MP-16 and the Flickr test sets (Im2GPS3k, YFCC4k, Im2GPS)

```bash
scripts/data/download_benchmarks.sh                         # MP16-Pro (~415 GB, gated on HF) + the three test sets (uses $DIG_DATA)
python scripts/data/build_mp16_manifest.py --data $DIG_DATA
python scripts/cache_image_features.py --root $DIG_DATA/mp16 --split train --source mp16 --build-tar-sidecar
python scripts/cache_image_features.py --root $DIG_DATA/mp16 --split train --source mp16 --shard 0 --nshards 4   # one shard per GPU
python scripts/cache_image_features.py --root $DIG_DATA/mp16 --split train --source mp16 --nshards 4 --merge
python scripts/cache_image_features.py --root $DIG_DATA/im2gps3k --split test --source dir     # likewise yfcc4k, im2gps
for enc in geoclip satclip tte; do
  python scripts/cache_latents.py --root $DIG_DATA/mp16 --encoder $enc --split train
  python scripts/compute_latent_stats.py --root $DIG_DATA/mp16 --encoder $enc --out $DIG_ASSETS/latent_stats/my_mp16_$enc.pt
done
```

MP16-Pro (academic use only) holds the 4,122,119 MP-16 images still retrievable; they are read from
its tar pieces without extraction.

## YFCC-44M

```bash
python scripts/data/build_yfcc44m.py --root $DIG_DATA/yfcc44m --download          # 66 GB metadata dump -> manifest (43.9M rows)
python scripts/cache_image_features.py --root $DIG_DATA/yfcc44m --split train --source yfcc --shard 0 --nshards 8   # streams images
python scripts/cache_image_features.py --root $DIG_DATA/yfcc44m --split train --source yfcc --nshards 8 --merge
for enc in geoclip satclip tte; do
  python scripts/cache_latents.py --root $DIG_DATA/yfcc44m --encoder $enc --split train
  python scripts/compute_latent_stats.py --root $DIG_DATA/yfcc44m --encoder $enc --out $DIG_ASSETS/latent_stats/my_yfcc44m_$enc.pt
done
python scripts/data/build_yfcc44m.py --root $DIG_DATA/yfcc44m --apply-exclusions   # remove Im2GPS3k / Im2GPS test photos
```

The manifest is PLONK's YFCC100M filter (photos with coordinates, accuracy >= 12, minus YFCC4k):
43,894,765 rows, with images streamed from Multimedia Commons and never stored. The 696 Im2GPS3k /
Im2GPS test photos listed in `assets/yfcc44m_excluded_photo_ids.txt` are then removed from the mask.

## Shipped statistics

`assets/latent_stats/<dataset>_<encoder>.pt` are the mean/variance files the released models were
trained with (also embedded in each checkpoint). The commands above write new `my_*.pt` files: a
model must use the statistics it was trained with, so point your config at your own file.
