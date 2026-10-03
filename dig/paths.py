"""Where DIG looks for data, checkpoints and assets.

Everything is relative to the repository unless overridden by an environment variable:

    DIG_DATA          datasets (manifests + feature/latent caches), default ``<repo>/data``
    DIG_CHECKPOINTS   released DIG / LAE checkpoints,                default ``<repo>/checkpoints``
    DIG_ASSETS        land mask and latent statistics,               default ``<repo>/assets``
    HF_HOME           HuggingFace cache for encoder weights (standard huggingface_hub variable)
"""

from __future__ import annotations

import os
from pathlib import Path

def _find_root() -> Path:
    """Repository root for an editable/source checkout (the directory holding ``pyproject.toml``).
    After a regular ``pip install .`` the package lives in site-packages, so the defaults fall
    back to ``~/.dig``; set the environment variables above in that case."""
    candidate = Path(__file__).resolve().parents[1]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.home() / ".dig"


REPO_ROOT = _find_root()


def _env_path(var: str, default: Path) -> Path:
    v = os.environ.get(var)
    return Path(v).expanduser().resolve() if v else default


def data_root() -> Path:
    return _env_path("DIG_DATA", REPO_ROOT / "data")


def checkpoints_root() -> Path:
    return _env_path("DIG_CHECKPOINTS", REPO_ROOT / "checkpoints")


def assets_root() -> Path:
    return _env_path("DIG_ASSETS", REPO_ROOT / "assets")


def land_mask_path() -> Path:
    return assets_root() / "land_mask.npy"


def dataset_root(name: str) -> Path:
    """``osv5m`` -> ``$DIG_DATA/osv5m`` etc."""
    return data_root() / name
