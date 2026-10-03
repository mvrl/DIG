#!/usr/bin/env python
"""Cache conditioning features (StreetCLIP + DINOv3) for a dataset -> row-aligned fp16 memmaps.

    python scripts/cache_image_features.py --root $DIG_DATA/im2gps3k --split test --source dir
    python scripts/cache_image_features.py --root $DIG_DATA/mp16 --split train --source mp16 --build-tar-sidecar
    python scripts/cache_image_features.py --root $DIG_DATA/mp16 --split train --source mp16 --shard 0 --nshards 4
    ...                                                                        --nshards 4 --merge
    python scripts/cache_image_features.py --root $DIG_DATA/yfcc44m --split train --source yfcc --shard 0 --nshards 8

Requires a GPU (``--allow-cpu`` only for tiny smokes).
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.data.masks import rebuild_valid  # noqa: E402
from dig.data.sources import Missing, build_mp16_tar_sidecar, build_source  # noqa: E402
from dig.features import FEATURE_DIMS, FEATURE_NAMES, load_model, make_transform  # noqa: E402


class ImageFeatureDataset(Dataset):
    """rows -> (pixels per encoder, manifest_row, ok, missing); failures yield zeros + ok=0."""

    def __init__(self, source, rows: np.ndarray, tfs, shapes):
        self.source, self.rows, self.tfs, self.shapes = source, rows, list(tfs), list(shapes)

    def __len__(self):
        return len(self.rows)

    def _item(self, r: int, data):
        if isinstance(data, Missing):
            return tuple(torch.zeros(s) for s in self.shapes), r, 0, 1
        if isinstance(data, Exception):
            return tuple(torch.zeros(s) for s in self.shapes), r, 0, 0
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            return tuple(tf(img) for tf in self.tfs), r, 1, 0
        except Exception:  # noqa: BLE001
            return tuple(torch.zeros(s) for s in self.shapes), r, 0, 0

    def __getitem__(self, i: int):
        r = int(self.rows[i])
        try:
            data = self.source.read(r)
        except Exception as e:  # noqa: BLE001
            data = e
        return self._item(r, data)

    def __getitems__(self, idxs):
        rows = [int(self.rows[i]) for i in idxs]
        if hasattr(self.source, "read_many"):
            datas = self.source.read_many(rows)
        else:
            datas = []
            for r in rows:
                try:
                    datas.append(self.source.read(r))
                except Exception as e:  # noqa: BLE001
                    datas.append(e)
        return [self._item(r, d) for r, d in zip(rows, datas)]


def open_cache(root: Path, split: str, name: str, sfx: str, n: int, dim: int):
    feat_path, fill_path = root / f"{split}_{name}{sfx}.npy", root / f"{split}_{name}{sfx}.filled.npy"
    if feat_path.exists():
        arr = np.lib.format.open_memmap(feat_path, mode="r+")
        assert arr.shape == (n, dim), f"{feat_path}: {arr.shape} != {(n, dim)}"
        filled = np.lib.format.open_memmap(fill_path, mode="r+")
        print(f"[resume] {feat_path} ({int(filled.sum()):,}/{n:,} already filled)")
    else:
        arr = np.lib.format.open_memmap(feat_path, mode="w+", dtype=np.float16, shape=(n, dim))
        filled = np.lib.format.open_memmap(fill_path, mode="w+", dtype=bool, shape=(n,))
        print(f"[cache] {feat_path}  ({n:,} x {dim} fp16, {arr.nbytes/1e9:.1f} GB)")
    return arr, filled


def finalize(root: Path, split: str, names, n: int) -> None:
    for name in names:
        cov = int(np.load(root / f"{split}_{name}.filled.npy").sum())
        print(f"[final] {split}_{name}: coverage {cov:,}/{n:,} ({100*cov/n:.3f}%)"
              + (f"; the {n-cov:,} zero rows (= the CFG null) are excluded via {split}_valid.npy" if cov < n else ""))
    rebuild_valid(root, split)


def run(args) -> None:
    root, split = Path(args.root), args.split
    ids = pd.read_parquet(root / f"manifest_{split}.parquet", columns=["id"])["id"]
    n = len(ids)
    use_cuda = torch.cuda.is_available()
    if not use_cuda and not args.allow_cpu:
        raise SystemExit("no CUDA device visible; pass --allow-cpu only for tiny smokes")
    sfx = f"_{args.shard}" if args.nshards > 1 else ""
    caches = {f: open_cache(root, split, f, sfx, n, FEATURE_DIMS[f]) for f in args.features}
    miss_path = root / f"{split}_missing{sfx}.npy"
    missing = (np.lib.format.open_memmap(miss_path, mode="r+") if miss_path.exists()
               else np.lib.format.open_memmap(miss_path, mode="w+", dtype=bool, shape=(n,)))
    rows = np.arange(n)[args.shard::args.nshards]
    done = np.ones(n, bool)
    for _, filled in caches.values():
        done &= np.asarray(filled)
    rows = rows[~done[rows] & ~np.asarray(missing)[rows]]
    if args.limit:
        rows = rows[: args.limit]
    if len(rows) == 0:
        print("[done] nothing to do for this shard")
        return
    print(f"[shard {args.shard}/{args.nshards}] {len(rows):,} rows to encode -> {', '.join(args.features)}")
    src = build_source(args.source, root, split, ids, fetch_threads=args.fetch_threads)
    tfs, shapes = zip(*(make_transform(f) for f in args.features))
    ds = ImageFeatureDataset(src, rows, tfs, shapes)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=use_cuda, shuffle=False,
                    persistent_workers=args.workers > 0, prefetch_factor=(args.prefetch if args.workers > 0 else None))
    device = "cuda" if use_cuda else "cpu"
    fwds = {f: load_model(f, device)[1] for f in args.features}
    t0, seen, n_bad, n_miss, n_fail = time.time(), 0, 0, 0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        for pxs, rws, ok, miss in dl:
            idx = rws.numpy()
            for f, px in zip(args.features, pxs):
                out = fwds[f](px.to(device, non_blocking=True)).float()
                bad = ~torch.isfinite(out).all(dim=1)
                ok_f = ok.clone()
                if bad.any():
                    n_bad += int(bad.sum())
                    if n_bad > 100:
                        raise RuntimeError(f"{n_bad} non-finite rows -- backbone numerics broken")
                    out[bad] = 0.0
                    ok_f = ok_f & ~bad.cpu().to(ok.dtype)
                arr, filled = caches[f]
                arr[idx] = out.cpu().numpy().astype(np.float16)
                filled[idx] = ok_f.numpy().astype(bool)
            missing[idx] = miss.numpy().astype(bool)
            n_miss += int(miss.sum()); n_fail += int(((ok == 0) & (miss == 0)).sum())
            seen += len(idx)
            if seen % (50 * args.batch_size) < args.batch_size:
                rate = seen / max(time.time() - t0, 1e-6)
                for arr, filled in caches.values():
                    arr.flush(); filled.flush()
                missing.flush()
                print(f"  {seen:,}/{len(rows):,}  {rate:.0f} img/s  eta {(len(rows)-seen)/max(rate,1e-6)/60:.0f} min  "
                      f"missing {n_miss:,}  transient-fail {n_fail:,}", flush=True)
    for arr, filled in caches.values():
        arr.flush(); filled.flush()
    missing.flush()
    print(f"[done] shard {args.shard}: permanently missing {int(np.asarray(missing)[args.shard::args.nshards].sum()):,}, "
          f"transient failures {n_fail:,} (retried on resume)" + (f", {n_bad} non-finite rows zeroed" if n_bad else ""))
    if args.nshards == 1:
        finalize(root, split, args.features, n)  # with --limit the mask simply reflects the rows done so far


def merge(args) -> None:
    root, split = Path(args.root), args.split
    n = len(pd.read_parquet(root / f"manifest_{split}.parquet", columns=["id"]))
    # Validate every shard file BEFORE touching any output: a merge with a wrong --features or
    # --nshards must not zero an existing cache.
    for f in args.features:
        for s in range(args.nshards):
            for suffix in (".npy", ".filled.npy"):
                p = root / f"{split}_{f}_{s}{suffix}"
                if not p.exists():
                    raise SystemExit(f"missing shard file {p}; nothing was written")
            a = np.load(root / f"{split}_{f}_{s}.npy", mmap_mode="r")
            if a.shape != (n, FEATURE_DIMS[f]):
                raise SystemExit(f"{root / f'{split}_{f}_{s}.npy'} has shape {a.shape}, expected {(n, FEATURE_DIMS[f])}")
    for f in args.features:
        out = np.lib.format.open_memmap(root / f"{split}_{f}.npy", mode="w+", dtype=np.float16, shape=(n, FEATURE_DIMS[f]))
        filled = np.zeros(n, dtype=bool)
        for s in range(args.nshards):
            a = np.load(root / f"{split}_{f}_{s}.npy", mmap_mode="r")
            fl = np.load(root / f"{split}_{f}_{s}.filled.npy")
            rows = np.arange(s, n, args.nshards)
            out[rows] = a[rows]
            filled[rows] = fl[rows]  # only this shard's rows: a stale sidecar from another --nshards cannot leak in
            print(f"  [{f}] merged shard {s} ({int(fl[rows].sum()):,} rows)")
        out.flush()
        np.save(root / f"{split}_{f}.filled.npy", filled)
    finalize(root, split, args.features, n)
    miss = np.zeros(n, dtype=bool)
    for s in range(args.nshards):
        p = root / f"{split}_missing_{s}.npy"
        if p.exists():
            miss |= np.load(p)
    if miss.any():
        np.save(root / f"{split}_missing.npy", miss)
        print(f"[final] {split}_missing.npy: {int(miss.sum()):,}/{n:,} images absent from the source")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset directory with manifest_{split}.parquet")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--source", required=True, choices=["dir", "osv5m", "mp16", "yfcc"], help="where the image bytes come from")
    ap.add_argument("--features", default="streetclip,dinov3", help=f"comma list from {FEATURE_NAMES}")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--fetch-threads", type=int, default=16, help="yfcc: concurrent HTTP fetches per worker")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke test on N rows")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--build-tar-sidecar", action="store_true", help="mp16: build metadata/tar_offsets.npy once, then exit")
    ap.add_argument("--recompute-streetclip", action="store_true", help="osv5m: compute StreetCLIP locally instead of using PLONK's published embeddings")
    args = ap.parse_args()
    args.features = [f.strip() for f in args.features.split(",") if f.strip()]
    bad = [f for f in args.features if f not in FEATURE_NAMES]
    if bad:
        ap.error(f"unknown features {bad}; choose from {FEATURE_NAMES}")
    if args.source == "osv5m" and "streetclip" in args.features and not args.recompute_streetclip:
        ap.error("for OSV-5M the released models use PLONK's published StreetCLIP embeddings "
                 "(scripts/data/fetch_osv5m_streetclip.py); run this with --features dinov3, or pass "
                 "--recompute-streetclip to overwrite them with locally computed features")
    if args.build_tar_sidecar:
        build_mp16_tar_sidecar(Path(args.root))
    elif args.merge:
        merge(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
