"""Image byte sources for feature caching: ``source.read(row) -> JPEG bytes`` for manifest row ``row``.

    DirSource        a directory of images (benchmark test sets); manifest ``id`` = file basename
    Osv5mZipSource   OSV-5M as downloaded from HF (``images/{split}/NN.zip``, member ``NN/<id>.jpg``)
    Mp16TarSource    MP16-Pro's 19 split-tar pieces read by byte offset (never extracted)
    HttpSource       YFCC-44M streamed from the public Multimedia Commons bucket (never stored)

"""

from __future__ import annotations

import bisect
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

YFCC_URL = "https://multimedia-commons.s3-us-west-2.amazonaws.com/data/images/{k3}/{k36}/{key}.jpg"


class Missing(Exception):
    """The image is permanently unavailable (HTTP 403/404): record it so resumes skip it."""


class DirSource:
    """Basename -> path map over an image directory (searched recursively)."""

    def __init__(self, root: Path, ids: pd.Series):
        import os

        files = {f: os.path.join(dp, f) for dp, _, fs in os.walk(root, followlinks=True)  # follows symlinked dirs
                 for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png"))}
        missing = [i for i in ids if i not in files]
        if missing:
            raise FileNotFoundError(f"{len(missing)} manifest ids have no image under {root}, e.g. {missing[:3]}")
        self.paths = [files[i] for i in ids]

    def read(self, row: int) -> bytes:
        with open(self.paths[row], "rb") as f:
            return f.read()


class Osv5mZipSource:
    """OSV-5M rows -> bytes straight from ``images/{split}/NN.zip`` (one zip handle per archive)."""

    def __init__(self, root: Path, split: str):
        man = pd.read_parquet(Path(root) / f"manifest_{split}.parquet", columns=["id", "path"])
        self.root, self.split = Path(root), split
        self.folder = man["path"].str.split("/").str[-2].to_numpy()
        self.fname = man["path"].str.split("/").str[-1].to_numpy()
        self._zips: dict = {}

    def read(self, row: int) -> bytes:
        import zipfile

        f = self.folder[row]
        z = self._zips.get(f)
        if z is None:
            z = self._zips[f] = zipfile.ZipFile(self.root / "images" / self.split / f"{f}.zip")
        return z.read(f"{f}/{self.fname[row]}")


def build_mp16_tar_sidecar(root: Path) -> Path:
    """One-time: convert MP16-Pro's ``metadata/tar_index.pkl`` into a manifest-aligned ``[N, 2]``
    array of (byte offset, size) at ``metadata/tar_offsets.npy``."""
    root = Path(root)
    out = root / "metadata" / "tar_offsets.npy"
    ids = pd.read_parquet(root / "manifest_train.parquet", columns=["id"])["id"]
    with open(root / "metadata" / "tar_index.pkl", "rb") as f:
        tidx = pickle.load(f)
    arr = np.empty((len(ids), 2), dtype=np.int64)
    for i, img_id in enumerate(ids):
        ti = tidx[img_id]  # KeyError = manifest/tar mismatch; fail loudly
        arr[i, 0], arr[i, 1] = ti.offset_data, ti.size
    tmp = out.with_name("tar_offsets.tmp.npy")
    np.save(tmp, arr)
    tmp.replace(out)
    print(f"[sidecar] wrote {out} ({len(arr):,} rows)")
    return out


class Mp16TarSource:
    """JPEG bytes from the MP16-Pro split tars (``mp-16-images00..18``) by global byte offset,
    stitching reads that straddle a piece boundary."""

    def __init__(self, root: Path, ids: pd.Series):
        root = Path(root)
        pieces = sorted(root.glob("mp-16-images*"))
        if not pieces:
            raise FileNotFoundError(f"no mp-16-images* pieces under {root}")
        self.pieces = [str(p) for p in pieces]
        self.bounds = np.cumsum([0] + [p.stat().st_size for p in pieces]).tolist()
        side = root / "metadata" / "tar_offsets.npy"
        if not side.exists():
            raise FileNotFoundError(f"{side} missing; build it once with scripts/cache_image_features.py --root <mp16 root> --source mp16 --build-tar-sidecar")
        arr = np.load(side, mmap_mode="r")
        if arr.shape != (len(ids), 2):
            raise ValueError(f"sidecar {arr.shape} != manifest {(len(ids), 2)}")
        self.offsets, self.sizes_arr = arr[:, 0], arr[:, 1]
        self._fh: dict[int, object] = {}

    def read(self, row: int) -> bytes:
        offset, size = int(self.offsets[row]), int(self.sizes_arr[row])
        out = b""
        p = bisect.bisect_right(self.bounds, offset) - 1
        while size > 0:
            fh = self._fh.get(p)
            if fh is None:
                fh = self._fh[p] = open(self.pieces[p], "rb")
            local = offset - self.bounds[p]
            fh.seek(local)
            chunk = fh.read(min(size, self.bounds[p + 1] - self.bounds[p] - local))
            out += chunk
            size -= len(chunk); offset += len(chunk); p += 1
        return out


class HttpSource:
    """YFCC rows -> bytes streamed from the Multimedia Commons bucket. Transient errors are retried
    then raised (the row is retried on resume); 403/404 raise ``Missing`` (permanently absent)."""

    def __init__(self, root: Path, split: str, threads: int = 16, timeout: float = 20.0, retries: int = 4):
        man = pd.read_parquet(Path(root) / f"manifest_{split}.parquet", columns=["key"])
        self.keys = np.array(man["key"].to_numpy(), dtype="S32")
        self.threads, self.timeout, self.retries = threads, timeout, retries
        self._sess = None
        self._pool = None

    def url(self, row: int) -> str:
        k = self.keys[row].decode()
        return YFCC_URL.format(k3=k[:3], k36=k[3:6], key=k)

    def _session(self):
        if self._sess is None:
            import requests
            from requests.adapters import HTTPAdapter

            s = requests.Session()
            s.mount("https://", HTTPAdapter(pool_connections=self.threads, pool_maxsize=self.threads * 2))
            self._sess = s
        return self._sess

    def read(self, row: int) -> bytes:
        s, url, last = self._session(), self.url(row), None
        for attempt in range(self.retries):
            try:
                r = s.get(url, timeout=self.timeout)
                if r.status_code in (403, 404):
                    raise Missing(url)
                if r.status_code == 200 and r.content:
                    return r.content
                last = RuntimeError(f"HTTP {r.status_code}")
            except Missing:
                raise
            except Exception as e:  # noqa: BLE001 -- timeouts, resets, protocol errors
                last = e
            time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(f"gave up on {url}: {last}")

    def read_many(self, rows) -> list:
        from concurrent.futures import ThreadPoolExecutor

        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.threads)

        def one(r):
            try:
                return self.read(int(r))
            except Exception as e:  # noqa: BLE001
                return e

        return list(self._pool.map(one, rows))


def build_source(kind: str, root: Path, split: str, ids: pd.Series, fetch_threads: int = 16):
    """``kind``: ``dir`` | ``osv5m`` | ``mp16`` | ``yfcc``."""
    if kind == "dir":
        return DirSource(root, ids)
    if kind == "osv5m":
        return Osv5mZipSource(root, split)
    if kind == "mp16":
        return Mp16TarSource(root, ids)
    if kind == "yfcc":
        return HttpSource(root, split, threads=fetch_threads)
    raise ValueError(f"unknown image source {kind!r}")
