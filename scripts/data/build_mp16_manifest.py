#!/usr/bin/env python
"""Manifests for the MP-16 protocol"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ADMIN = ["city", "county", "state", "region", "country", "country_code", "continent"]


def build_mp16(root: Path) -> None:
    df = pd.read_csv(root / "metadata" / "MP16_Pro_filtered.csv")
    man = pd.DataFrame({"id": df["IMG_ID"].astype(str), "latitude": df["LAT"].astype(np.float64),
                        "longitude": df["LON"].astype(np.float64)})
    for c in ADMIN:
        if c in df.columns:
            man[c] = df[c]
    assert man["id"].is_unique, "duplicate IMG_IDs would break the id->row join"
    assert man["latitude"].between(-90, 90).all() and man["longitude"].between(-180, 180).all()
    if len(man) != 4_122_119:
        print(f"[mp16] WARNING: {len(man):,} rows; the released models used 4,122,119")
    out = root / "manifest_train.parquet"
    man.to_parquet(out, index=False)
    print(f"[mp16] {len(man):,} rows -> {out}")


def build_test(root: Path, name: str, csv: str) -> None:
    df = pd.read_csv(root / csv)
    man = pd.DataFrame({"id": df["IMG_ID"].astype(str), "latitude": df["LAT"].astype(np.float64),
                        "longitude": df["LON"].astype(np.float64)})
    assert man["id"].is_unique
    assert man["latitude"].between(-90, 90).all(), f"{name}: latitude out of range"
    assert man["longitude"].between(-180, 180).all(), f"{name}: longitude out of range"
    import os
    files = {f for _, _, fs in os.walk(root, followlinks=True) for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    missing = [i for i in man["id"] if i not in files]
    assert not missing, f"{name}: {len(missing)} manifest ids missing on disk, e.g. {missing[:3]}"
    expected = {"im2gps3k": 2997, "yfcc4k": 4536, "im2gps": 237}[name]
    if len(man) != expected:
        print(f"[{name}] WARNING: {len(man):,} rows, expected {expected:,}")
    out = root / "manifest_test.parquet"
    man.to_parquet(out, index=False)
    print(f"[{name}] {len(man):,} rows -> {out} (all images present)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="data root containing mp16/, im2gps3k/, yfcc4k/, im2gps/")
    ap.add_argument("--only", nargs="*", default=None, choices=["mp16", "im2gps3k", "yfcc4k", "im2gps"])
    args = ap.parse_args()
    want = set(args.only or ["mp16", "im2gps3k", "yfcc4k", "im2gps"])
    if "mp16" in want:
        build_mp16(args.data / "mp16")
    for name in ("im2gps3k", "yfcc4k", "im2gps"):
        if name in want:
            build_test(args.data / name, name, f"{name}_places365.csv")


if __name__ == "__main__":
    main()
