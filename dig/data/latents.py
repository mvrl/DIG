"""Training data for DIG: row-aligned memmaps of image features and location latents

Dataset directory layout (``$DIG_DATA/<dataset>/``; every array is row-aligned with the manifest):

    manifest_{split}.parquet        latitude, longitude (+ any metadata columns)
    {split}_streetclip.npy          [N, 1024] fp16   StreetCLIP CLS           (conditioning)
    {split}_dinov3.npy              [N, 1024] fp16   DINOv3 pooled            (conditioning)
    {split}_{encoder}.npy           [N, D]    fp32   location latents         (diffusion target)
    {split}_valid.npy               [N] bool         rows to use (optional; default all)
    {split}_{feature}.filled.npy    [N] bool         rows whose feature was actually computed
                                                     (optional; see ``require_filled``)

Reading pattern: plain random batches, except for caches too large for the page cache (YFCC-44M,
~270 GB), where ``BlockBatchSampler`` builds each batch from runs of consecutive rows so it is read as
a few sequential slices instead of one random read per row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class LatentDataset(Dataset):
    """Returns ``(image_features, location_latent, latlon)`` per row.

    Args:
        root: dataset directory.
        split: ``train`` or ``test``.
        encoder: latent cache stem (``geoclip`` / ``satclip`` / ``tte``).
        features: feature cache stems, concatenated in order (released: ``["streetclip", "dinov3"]``).
        subset: use only the first N valid rows.
        row_indices: explicit manifest rows to use (intersected with the valid mask).
        require_filled: drop rows with an all-zero feature block (needs ``.filled.npy`` sidecars).
        drop_invalid: honour ``{split}_valid.npy`` if present.
    """

    def __init__(self, root: str | Path, split: str = "train", encoder: str = "geoclip",
                 features: list[str] | tuple[str, ...] = ("streetclip", "dinov3"),
                 subset: int | None = None, row_indices=None, require_filled: bool = False,
                 drop_invalid: bool = True):
        self.root, self.split, self.encoder = Path(root), split, encoder
        self.feature_names = list(features)
        man = pd.read_parquet(self.root / f"manifest_{split}.parquet", columns=["latitude", "longitude"])
        n = len(man)

        self.feat_arrays = [self._open(f"{split}_{fn}.npy", n, f"feature cache {fn!r}") for fn in self.feature_names]
        self.feat_dim = sum(a.shape[1] for a in self.feat_arrays)
        self.latents = self._open(f"{split}_{encoder}.npy", n, f"latent cache {encoder!r}")
        if self.latents.ndim != 2:
            raise ValueError(f"latent cache must be (N, D); got {self.latents.shape}")
        self.latent_dim = self.latents.shape[1]

        idx = np.arange(n)
        if drop_invalid and (self.root / f"{split}_valid.npy").exists():
            idx = idx[np.load(self.root / f"{split}_valid.npy").astype(bool)]
        if require_filled:
            mask, missing = None, []
            for fn in self.feature_names:
                fp = self.root / f"{split}_{fn}.filled.npy"
                if fp.exists():
                    fa = np.asarray(np.load(fp, mmap_mode="r")).astype(bool)
                    mask = fa if mask is None else (mask & fa)
                else:
                    missing.append(fn)
            if mask is not None:
                before = len(idx)
                idx = idx[mask[idx]]
                print(f"[data] require_filled: dropped {before - len(idx)} rows with an all-zero block in "
                      f"{'/'.join(self.feature_names)}")
            if missing:
                print(f"[data] require_filled: no .filled sidecar for {missing}; those caches were not checked")
        if row_indices is not None:
            want = np.asarray(row_indices, dtype=np.int64)
            keep = np.isin(want, idx)
            if not keep.all():
                print(f"[data] {int((~keep).sum())}/{len(want)} requested rows are not in the valid set and were dropped")
            idx = want[keep]
        elif subset is not None:
            idx = idx[:subset]
        self.index = idx
        self.latlon = man[["latitude", "longitude"]].to_numpy(dtype=np.float32)

    def _open(self, name: str, n: int, what: str):
        fp = self.root / name
        if not fp.exists():
            raise FileNotFoundError(f"{what} not found at {fp}; see scripts/cache_latents.py and scripts/cache_image_features.py")
        a = np.load(fp, mmap_mode="r")
        if a.shape[0] != n:
            raise ValueError(f"{what} has {a.shape[0]} rows but the manifest has {n}; the manifest was probably "
                             f"reordered and every cache is now invalid")
        return a

    def check_alignment(self, encoder_module, n_probe: int = 8, rel_tol: float = 1e-3, abs_tol: float = 1e-3) -> None:
        """Re-embed a few manifest coordinates with ``encoder_module`` and compare with the cached
        latents, to catch a cache that is not row-aligned with the manifest."""
        rows = self.index[:n_probe]
        with torch.no_grad():
            ref = encoder_module(torch.as_tensor(self.latlon[rows]).to(next(encoder_module.parameters()).device)).cpu().numpy()
        cached = np.asarray(self.latents[rows], dtype=np.float32)
        err = np.abs(ref - cached).max()
        scale = max(1e-6, float(np.abs(cached).max()))
        if err > max(abs_tol, rel_tol * scale):
            raise RuntimeError(f"latent cache {self.encoder!r} is NOT row-aligned with the manifest "
                               f"(max abs err {err:.4g} vs scale {scale:.4g}). Rebuild the cache; do not reorder the manifest.")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        r = self.index[i]
        if len(self.feat_arrays) > 1:
            f = np.concatenate([np.array(a[r], dtype=np.float32) for a in self.feat_arrays], axis=-1)
        else:
            f = np.array(self.feat_arrays[0][r], dtype=np.float32)
        z = np.array(self.latents[r], dtype=np.float32)
        return torch.from_numpy(f), torch.from_numpy(z), torch.from_numpy(np.array(self.latlon[r], dtype=np.float32))

    def __getitems__(self, positions):
        """Batch fetch (used by DataLoader with a batch_sampler): one slice per contiguous run."""
        pos = np.asarray(positions)
        rows = self.index[pos]
        order = np.argsort(rows, kind="stable")
        rows_sorted = rows[order]
        feats = [_read_rows(a, rows_sorted) for a in self.feat_arrays]
        f = np.concatenate(feats, axis=-1) if len(feats) > 1 else feats[0]
        z = _read_rows(self.latents, rows_sorted)
        ll = self.latlon[rows_sorted].astype(np.float32)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))  # back to the sampler's order
        f, z, ll = f[inv], z[inv], ll[inv]
        return [(torch.from_numpy(f[i]), torch.from_numpy(z[i]), torch.from_numpy(ll[i])) for i in range(len(pos))]


class BlockBatchSampler(torch.utils.data.Sampler):
    """Batches of ``batch_size // block`` random runs of ``block`` consecutive dataset positions.
    Each epoch reshuffles block starts (seeded, with a random phase so block boundaries move);
    under DDP, ranks take disjoint block subsets. The ragged tail is dropped."""

    def __init__(self, n: int, batch_size: int, block: int = 16, seed: int = 0, rank: int = 0, world: int = 1):
        assert batch_size % block == 0, f"batch_size {batch_size} must be a multiple of block {block}"
        self.n, self.bs, self.block, self.seed, self.rank, self.world = n, batch_size, block, seed, rank, world
        self.per_batch = batch_size // block
        self.n_blocks = n // block
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_blocks // (self.per_batch * self.world)

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch)
        phase = int(rng.integers(0, self.block))
        starts = np.arange(phase, self.n - self.block + 1, self.block)
        rng.shuffle(starts)
        starts = starts[self.rank::self.world]
        nb = (len(starts) // self.per_batch) * self.per_batch
        for b in range(0, nb, self.per_batch):
            s = starts[b:b + self.per_batch]
            yield np.concatenate([np.arange(x, x + self.block) for x in s]).tolist()


def _read_rows(arr, rows: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Gather sorted, near-contiguous ``rows`` from a memmap with one slice per contiguous run."""
    if len(rows) == 0:
        return np.empty((0,) + arr.shape[1:], dtype)
    out = np.empty((len(rows),) + arr.shape[1:], dtype)
    cuts = np.nonzero(np.diff(rows) > 64)[0] + 1  # new run when the gap exceeds 64 rows
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(rows)]):
        r0, r1 = int(rows[lo]), int(rows[hi - 1])
        blk = np.asarray(arr[r0:r1 + 1])
        out[lo:hi] = blk[rows[lo:hi] - r0]
    return out
