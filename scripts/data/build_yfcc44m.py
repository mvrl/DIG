#!/usr/bin/env python
"""YFCC-44M: build the training manifest from the YFCC100M metadata and apply the test-photo exclusions.

    python scripts/data/build_yfcc44m.py --root $DIG_DATA/yfcc44m --yfcc4k-ids $DIG_DATA/yfcc4k/yfcc4k.txt --download
    python scripts/data/build_yfcc44m.py --root $DIG_DATA/yfcc44m --apply-exclusions   # after the feature caches exist
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dig.paths import assets_root  # noqa: E402

DUMP_URL = "https://multimedia-commons.s3-us-west-2.amazonaws.com/tools/etc/yfcc100m_dataset.sql"
DUMP_MD5 = "b8e3fa7f40ee2f309d63b8de8d755495"  # from the yfcc100m PyPI package (jfolz)
BYTE_MAP = {"%02x" % v: "%x" % v for v in range(256)}


def yfcc_key(url: str) -> str:
    h = hashlib.md5(url.encode("utf-8")).hexdigest()
    return "".join(BYTE_MAP[h[x:x + 2]] for x in range(0, 32, 2))


def read_yfcc4k_ids(path: Path) -> set[int]:
    """yfcc4k.txt: tab-separated YFCC100M rows prefixed with a running index; photo id is column 2."""
    ids = set()
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 1 and parts[1].isdigit():
                ids.add(int(parts[1]))
    return ids


def build_manifest(root: Path, dump: Path, yfcc4k_ids: set[int], min_accuracy: int, chunk: int, local_copy: str | None) -> None:
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    parts_dir = root / "scratch" / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted(parts_dir.glob("part_*.npz"))
    last_id, n_seen, n_test, tot = -1, 0, 0, 0
    for p in parts:
        z = np.load(p)
        last_id = max(last_id, int(z["last_id"])); n_seen += int(z["n_seen"]); n_test += int(z["n_test"]); tot += len(z["ids"])
    if parts:
        print(f"[resume] {len(parts)} checkpointed chunks, {tot:,} rows kept, continuing after photoid {last_id}", flush=True)
    local = None
    if local_copy:
        local = Path(local_copy) / dump.name
        if not (local.exists() and local.stat().st_size == dump.stat().st_size):
            local.parent.mkdir(parents=True, exist_ok=True)
            print(f"[copy] {dump} -> {local} ({dump.stat().st_size/1e9:.1f} GB; scanning from local disk/RAM is ~100x faster)", flush=True)
            with open(dump, "rb") as src, open(local, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 26)
        dump = local
    test_arr = np.fromiter(yfcc4k_ids, np.int64, len(yfcc4k_ids)) if yfcc4k_ids else None
    t0 = time.time()
    try:
        con = sqlite3.connect(f"file:{dump}?mode=ro&immutable=1", uri=True)
        con.execute("PRAGMA mmap_size = 68719476736")
        cur = con.execute(
            "SELECT photoid, longitude, latitude, accuracy, downloadurl, ext FROM yfcc100m_dataset "
            "WHERE photoid > ? AND marker = 0 AND longitude IS NOT NULL AND longitude != '' AND latitude IS NOT NULL "
            "AND latitude != '' AND accuracy >= ? ORDER BY photoid", (last_id, min_accuracy))
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                break
            pid = np.fromiter((r[0] for r in rows), np.int64, len(rows))
            keep = ~np.isin(pid, test_arr) if test_arr is not None else np.ones(len(rows), bool)
            kept = [r for r, k in zip(rows, keep) if k]
            part = {"ids": pid[keep], "lons": np.array([float(r[1]) for r in kept], np.float64),
                    "lats": np.array([float(r[2]) for r in kept], np.float64), "accs": np.array([int(r[3]) for r in kept], np.int8),
                    "keys": np.array([yfcc_key(r[4]) for r in kept], dtype="S32"), "exts": np.array([r[5] or "jpg" for r in kept], dtype="S4"),
                    "last_id": np.int64(rows[-1][0]), "n_seen": np.int64(len(rows)), "n_test": np.int64((~keep).sum())}
            tmp = parts_dir / f"part_{len(parts):05d}.npz.tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, **part)
            tmp.rename(parts_dir / f"part_{len(parts):05d}.npz")
            parts.append(parts_dir / f"part_{len(parts):05d}.npz")
            n_seen += len(rows); n_test += int((~keep).sum()); tot += int(keep.sum())
            print(f"  scanned {n_seen:,} matching rows, kept {tot:,}  ({time.time()-t0:.0f}s)", flush=True)
        con.close()
    finally:
        if local is not None and local.exists():
            local.unlink()
    ids, lats, lons, accs, keys, exts = [], [], [], [], [], []
    for p in sorted(parts_dir.glob("part_*.npz")):
        z = np.load(p)
        ids.append(z["ids"]); lats.append(z["lats"]); lons.append(z["lons"]); accs.append(z["accs"]); keys.append(z["keys"]); exts.append(z["exts"])
    ids = np.concatenate(ids); order = np.argsort(ids, kind="stable")
    assert len(np.unique(ids)) == len(ids), "duplicate photo ids in the dump"
    tbl = pa.table({"id": pa.array(ids[order]).cast(pa.string()), "latitude": pa.array(np.concatenate(lats)[order]),
                    "longitude": pa.array(np.concatenate(lons)[order]), "accuracy": pa.array(np.concatenate(accs)[order]),
                    "key": pa.array(np.concatenate(keys)[order]).cast(pa.string()), "ext": pa.array(np.concatenate(exts)[order]).cast(pa.string())})
    if len(ids) != 43_894_765:
        print(f"[done] WARNING: {len(ids):,} rows; the released models used 43,894,765 (dump version / filter inputs differ?)")
    pq.write_table(tbl, root / "manifest_train.parquet", compression="zstd")
    (root / "metadata" / "manifest_summary.json").write_text(json.dumps({
        "rows": len(ids), "scanned_matching_filter": n_seen, "yfcc4k_ids_removed": n_test, "min_accuracy": min_accuracy,
        "image_url_template": "https://multimedia-commons.s3-us-west-2.amazonaws.com/data/images/{key[:3]}/{key[3:6]}/{key}.jpg"}, indent=1))
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"[done] {len(ids):,} rows -> {root/'manifest_train.parquet'} ({n_test:,} YFCC4k ids removed)", flush=True)


def test_photo_ids(data_root: Path) -> set[str]:
    """Flickr photo ids of the Im2GPS3k and Im2GPS test images, from the benchmark CSVs."""
    ids = set()
    for name in ("im2gps3k", "im2gps"):
        for img in pd.read_csv(data_root / name / f"{name}_places365.csv")["IMG_ID"].astype(str):
            ids.add(img.rsplit(".", 1)[0].split("_")[-4])
    return ids


def apply_exclusions(root: Path, excluded: set[str], source: str) -> None:
    """Write ``train_excluded_ids.txt`` into the dataset directory and rebuild ``train_valid.npy``."""
    from dig.data.masks import excluded_ids_path, rebuild_valid

    path = excluded_ids_path(root, "train")
    path.write_text(f"# {source}\n" + "\n".join(sorted(excluded, key=int)) + "\n")
    print(f"[exclude] {len(excluded):,} photo ids -> {path}")
    rebuild_valid(root, "train")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="output dataset directory, e.g. $DIG_DATA/yfcc44m")
    ap.add_argument("--dump", default=None, help="path to yfcc100m_dataset.sql (default <root>/scratch/yfcc100m_dataset.sql)")
    ap.add_argument("--download", action="store_true", help="download the 66 GB dump if missing (resumable curl)")
    ap.add_argument("--verify-md5", action="store_true")
    ap.add_argument("--yfcc4k-ids", default=None, help="yfcc4k.txt (default $DIG_DATA/yfcc4k/yfcc4k.txt)")
    ap.add_argument("--min-accuracy", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--local-copy", default=None, metavar="DIR", help="copy the dump here first (e.g. /dev/shm; needs 66 GB)")
    ap.add_argument("--apply-exclusions", action="store_true", help="step 2 only: update train_valid.npy")
    ap.add_argument("--recompute-exclusions", action="store_true", help="derive the exclusion list from the test-set CSVs instead of the shipped list")
    args = ap.parse_args()
    root = args.root
    if args.apply_exclusions:
        if args.recompute_exclusions:
            from dig.paths import data_root
            excluded = test_photo_ids(data_root())
            source = "Im2GPS3k + Im2GPS test photo ids, recomputed from the benchmark CSVs"
            print(f"[exclude] recomputed {len(excluded):,} test photo ids from the Im2GPS3k/Im2GPS CSVs")
        else:
            path = assets_root() / "yfcc44m_excluded_photo_ids.txt"
            excluded = {l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")}
            source = f"released exclusion list ({path.name})"
            print(f"[exclude] {len(excluded):,} photo ids from {path}")
        apply_exclusions(root, excluded, source)
        return
    dump = Path(args.dump) if args.dump else root / "scratch" / "yfcc100m_dataset.sql"
    if not dump.exists():
        if not args.download:
            sys.exit(f"dump not found at {dump}; pass --download or --dump")
        dump.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-L", "-C", "-", "--retry", "20", "--retry-delay", "5", "-o", str(dump), DUMP_URL], check=True)
    if args.verify_md5:
        h = hashlib.md5()
        with open(dump, "rb") as f:
            while blk := f.read(1 << 26):
                h.update(blk)
        if h.hexdigest() != DUMP_MD5:
            sys.exit(f"md5 mismatch: {h.hexdigest()} != {DUMP_MD5}")
    yfcc4k = args.yfcc4k_ids
    if yfcc4k is None:
        from dig.paths import data_root
        yfcc4k = data_root() / "yfcc4k" / "yfcc4k.txt"
    ids = read_yfcc4k_ids(Path(yfcc4k))
    if len(ids) != 4536:
        raise SystemExit(f"{yfcc4k}: expected 4,536 YFCC4k photo ids, read {len(ids):,} (wrong or truncated file?)")
    print(f"[filter] photos, coords present, accuracy >= {args.min_accuracy}, minus {len(ids):,} YFCC4k ids")
    build_manifest(root, dump, ids, args.min_accuracy, args.chunk, args.local_copy)
    print("\nNEXT: cache features (scripts/cache_image_features.py --source yfcc), latents (scripts/cache_latents.py), "
          "then `--apply-exclusions`.")


if __name__ == "__main__":
    main()
