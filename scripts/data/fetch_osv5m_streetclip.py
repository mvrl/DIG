#!/usr/bin/env python
"""OSV-5M StreetCLIP conditioning: repack PLONK's published embeddings into a row-aligned cache.

    python scripts/data/fetch_osv5m_streetclip.py --root $DIG_DATA/osv5m --split test    # ~13 GB transfer
    python scripts/data/fetch_osv5m_streetclip.py --root $DIG_DATA/osv5m --split train   # ~330 GB transfer
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dig.data.masks import rebuild_valid  # noqa: E402

REPO = "osv5m/osv5m-wds"
MEMBER = ".street_clip.npy"
OUT = "streetclip"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--cache-dir", default=None, help="scratch for in-flight shards (default <root>/.wds_tmp)")
    ap.add_argument("--keep-tars", action="store_true")
    ap.add_argument("--limit-shards", type=int, default=None, help="for testing")
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download, list_repo_files

    root, split = args.root, args.split
    man = pd.read_parquet(root / f"manifest_{split}.parquet", columns=["id"])
    n = len(man)
    id_to_row = pd.Series(np.arange(n), index=man["id"].astype(str).to_numpy())
    out_path, fill_path = root / f"{split}_{OUT}.npy", root / f"{split}_{OUT}.filled.npy"
    done_path = root / f"{split}_{OUT}.shards_done.json"
    tmp_dir = Path(args.cache_dir) if args.cache_dir else root / ".wds_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        arr = np.lib.format.open_memmap(out_path, mode="r+")
        assert arr.shape == (n, 1024), f"{out_path} has shape {arr.shape}, expected {(n, 1024)}"
        filled = np.lib.format.open_memmap(fill_path, mode="r+")
        assert filled.shape == (n,), f"{fill_path} has shape {filled.shape}, expected {(n,)}"
        print(f"[cache] reopened {out_path} ({int(filled.sum()):,}/{n:,} filled)")
    else:
        arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, 1024))
        filled = np.lib.format.open_memmap(fill_path, mode="w+", dtype=bool, shape=(n,))
        print(f"[cache] created {out_path} ({n:,} x 1024 fp16)")
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    shards = sorted(f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith(f"{split}/") and f.endswith(".tar"))
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    todo = [s for s in shards if s not in done]
    print(f"[shards] {len(shards)} total, {len(done)} done, {len(todo)} to go")
    n_written = n_unknown = 0
    for si, shard in enumerate(todo):
        local = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=str(tmp_dir))
        try:
            with tarfile.open(local) as t:
                for m in t.getmembers():
                    if not m.name.endswith(MEMBER):
                        continue
                    key = m.name[: -len(MEMBER)].split("/")[-1]
                    row = id_to_row.get(key)
                    if row is None:
                        n_unknown += 1
                        continue
                    vec = np.load(io.BytesIO(t.extractfile(m).read()))
                    arr[int(row)] = vec.astype(np.float16)
                    filled[int(row)] = True
                    n_written += 1
        finally:
            if not args.keep_tars:
                Path(local).unlink(missing_ok=True)
        done.add(shard)
        if (si + 1) % 10 == 0 or si + 1 == len(todo):
            arr.flush(); filled.flush()
            done_path.write_text(json.dumps(sorted(done)))
            print(f"  [{si+1}/{len(todo)}] {shard}  written={n_written:,}  coverage={int(filled.sum()):,}/{n:,}  "
                  f"not-in-manifest={n_unknown:,}", flush=True)
    arr.flush(); filled.flush()
    done_path.write_text(json.dumps(sorted(done)))
    cov = int(filled.sum())
    print(f"[done] {out_path}: coverage {cov:,}/{n:,} ({100*cov/n:.2f}%)"
          + (f"; {n-cov:,} rows have no published sample and are excluded from training" if cov < n else ""))
    if args.limit_shards:
        print("[done] --limit-shards: partial cache; the valid mask reflects only the fetched rows until a full run")
    rebuild_valid(root, split)


if __name__ == "__main__":
    main()
