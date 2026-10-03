#!/usr/bin/env python
"""OSV-5M: download from the HuggingFace hub and build the row-aligned manifests.

    python scripts/data/download_osv5m.py --root $DIG_DATA/osv5m            # download + manifests
    python scripts/data/download_osv5m.py --root $DIG_DATA/osv5m --manifests-only
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

REPO = "osv5m/osv5m"
ADMIN_COLUMNS = ["country", "region", "sub-region", "city", "unique_country", "unique_region", "unique_sub-region", "unique_city"]


def scan_images(root: Path, split: str) -> dict[str, str]:
    """image id -> path ``images/{split}/{shard}/{id}.jpg`` from the zip shards (or extracted dirs)."""
    base = root / "images" / split
    paths: dict[str, str] = {}
    for entry in sorted(base.iterdir()):
        if entry.is_dir():
            for fn in entry.iterdir():
                if fn.suffix == ".jpg":
                    paths[fn.stem] = f"images/{split}/{entry.name}/{fn.name}"
        elif entry.suffix == ".zip":
            with zipfile.ZipFile(entry) as z:
                for n in z.namelist():
                    if n.endswith(".jpg"):
                        stem = Path(n).stem
                        paths[stem] = f"images/{split}/{entry.stem}/{stem}.jpg"
    return paths


def build_manifest(root: Path, split: str) -> Path:
    df = pd.read_csv(root / f"{split}.csv", low_memory=False)
    lat = next(c for c in ("latitude", "lat") if c in df.columns)
    lon = next(c for c in ("longitude", "lon") if c in df.columns)
    n0 = len(df)
    df = df.dropna(subset=[lat, lon]).reset_index(drop=True)
    paths = scan_images(root, split)
    df["path"] = df["id"].astype(str).map(paths)
    n1 = len(df)
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    print(f"[{split}] {n0:,} csv rows, {len(df):,} with coordinates and an image ({n1 - len(df):,} without image dropped)")
    cols = ["id", "path", lat, lon] + [c for c in ADMIN_COLUMNS if c in df.columns]
    man = df[cols].rename(columns={lat: "latitude", lon: "longitude"})
    man["id"] = man["id"].astype(str)
    expected = {"train": 4_894_684, "test": 210_122}[split]
    if len(man) != expected:
        print(f"[{split}] WARNING: {len(man):,} rows, the released models used {expected:,}; a different dataset "
              f"version or an incomplete download would make caches/results differ")
    out = root / f"manifest_{split}.parquet"
    man.to_parquet(out, index=False)
    print(f"[{split}] -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifests-only", action="store_true", help="skip the download")
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if not args.manifests_only:
        from huggingface_hub import snapshot_download

        print(f"[download] {REPO} -> {args.root} (~260 GB, resumable)")
        snapshot_download(REPO, repo_type="dataset", local_dir=str(args.root), max_workers=args.max_workers)
    for split in ("test", "train"):
        build_manifest(args.root, split)


if __name__ == "__main__":
    main()
