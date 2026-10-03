"""Released checkpoints on the HuggingFace hub (``MVRL/DIG``) and how they are resolved locally.

``resolve_checkpoint("dig_yfcc44m_geoclip")`` returns the local file under ``$DIG_CHECKPOINTS``,
downloading it from the hub on first use (an existing path is returned as is).\
"""

from __future__ import annotations

from pathlib import Path

HF_REPO = "MVRL/DIG"
MANIFEST = "checkpoints.json"  # {filename: {"sha256": ..., "size": ...}} written at upload time

DIG_CHECKPOINTS = [
    "dig_osv5m_geoclip", "dig_osv5m_satclip", "dig_osv5m_tte",
    "dig_mp16_geoclip", "dig_mp16_satclip", "dig_mp16_tte",
    "dig_yfcc44m_geoclip", "dig_yfcc44m_satclip", "dig_yfcc44m_tte", "dig_yfcc44m_geoclip_10m",
]
LAE_CHECKPOINTS = ["lae_geoclip", "lae_satclip", "lae_tte"]
RELEASED_CHECKPOINTS = DIG_CHECKPOINTS + LAE_CHECKPOINTS


def checkpoint_filename(name: str) -> str:
    name = name[:-3] if name.endswith(".pt") else name
    if name not in RELEASED_CHECKPOINTS:
        raise ValueError(f"unknown checkpoint {name!r}; released: {RELEASED_CHECKPOINTS}")
    return f"{name}.pt"


def download_checkpoint(name: str, local_dir: Path | None = None, revision: str | None = None) -> Path:
    """Fetch one released checkpoint from the hub into ``local_dir`` (default ``$DIG_CHECKPOINTS``)."""
    from huggingface_hub import hf_hub_download

    from .paths import checkpoints_root

    local_dir = Path(local_dir) if local_dir is not None else checkpoints_root()
    local_dir.mkdir(parents=True, exist_ok=True)
    fname = checkpoint_filename(name)
    print(f"[hub] downloading {HF_REPO}/{fname} -> {local_dir}")
    return Path(hf_hub_download(HF_REPO, fname, revision=revision, local_dir=str(local_dir)))


def resolve_checkpoint(name_or_path, local_dir: Path | None = None) -> Path:
    """A local path is returned unchanged; a released model name is looked up under
    ``$DIG_CHECKPOINTS`` and downloaded if missing."""
    p = Path(name_or_path)
    if p.exists():
        return p
    from .paths import checkpoints_root

    local_dir = Path(local_dir) if local_dir is not None else checkpoints_root()
    fname = checkpoint_filename(p.name)  # raises for anything that is neither a file nor a known name
    local = local_dir / fname
    return local if local.exists() else download_checkpoint(fname[:-3], local_dir)


__all__ = ["HF_REPO", "MANIFEST", "RELEASED_CHECKPOINTS", "DIG_CHECKPOINTS", "LAE_CHECKPOINTS",
           "checkpoint_filename", "download_checkpoint", "resolve_checkpoint"]
