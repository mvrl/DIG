"""The training mask ``{split}_valid.npy``: a row is valid if every feature was computed for it
(``{split}_<feature>.filled.npy`` sidecars) and it is not intentionally excluded
(``{split}_excluded_ids.txt``). 
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..features import FEATURE_NAMES


def excluded_ids_path(root: Path, split: str) -> Path:
    return Path(root) / f"{split}_excluded_ids.txt"


def read_excluded_ids(path: Path) -> set[str]:
    if not Path(path).exists():
        return set()
    return {l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")}


def rebuild_valid(root: str | Path, split: str, features=None, verbose: bool = True) -> np.ndarray:
    """Recompute and write ``{split}_valid.npy``; returns the mask."""
    root = Path(root)
    n = len(pd.read_parquet(root / f"manifest_{split}.parquet", columns=["latitude"]))
    valid = np.ones(n, dtype=bool)
    used = []
    for f in (features or FEATURE_NAMES):
        fp = root / f"{split}_{f}.filled.npy"
        if fp.exists():
            fl = np.load(fp)
            if fl.shape != (n,):
                raise ValueError(f"{fp} has shape {fl.shape}, manifest has {n} rows")
            valid &= fl.astype(bool)
            used.append(f"{f} ({int(fl.sum()):,} filled)")
    n_excl = 0
    excl = read_excluded_ids(excluded_ids_path(root, split))
    if excl:
        ids = pd.read_parquet(root / f"manifest_{split}.parquet", columns=["id"])["id"].astype(str)
        hit = ids.isin(excl).to_numpy()
        n_excl = int((valid & hit).sum())
        valid &= ~hit
    if not used:
        raise FileNotFoundError(f"no {split}_<feature>.filled.npy sidecar under {root}: build the feature caches first "
                                f"(scripts/cache_image_features.py); refusing to write an all-True mask")
    np.save(root / f"{split}_valid.npy", valid)
    if verbose:
        print(f"[valid] {split}_valid.npy: {int(valid.sum()):,}/{n:,} rows usable  "
              f"(filled: {', '.join(used) if used else 'no feature sidecars yet'}; excluded: {n_excl:,})")
    return valid
