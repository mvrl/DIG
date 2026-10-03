#!/usr/bin/env python
"""Download the released checkpoints from HuggingFace (``MVRL/DIG``) into ``$DIG_CHECKPOINTS``.

    python scripts/download_checkpoints.py                  # all 10 DIG models + 3 LAE decoders (~17 GB)
    python scripts/download_checkpoints.py dig_yfcc44m_geoclip lae_geoclip
    python scripts/download_checkpoints.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dig.hub import HF_REPO, MANIFEST, RELEASED_CHECKPOINTS, checkpoint_filename, download_checkpoint  # noqa: E402
from dig.paths import checkpoints_root  # noqa: E402


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"subset of {RELEASED_CHECKPOINTS} (default: all)")
    ap.add_argument("--dir", default=None, help="destination (default: $DIG_CHECKPOINTS)")
    ap.add_argument("--revision", default=None, help="hub revision (default: main)")
    ap.add_argument("--no-verify", action="store_true", help="skip the sha256 check")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print("\n".join(RELEASED_CHECKPOINTS))
        return
    from huggingface_hub import hf_hub_download

    dest = Path(args.dir) if args.dir else checkpoints_root()
    names = args.names or RELEASED_CHECKPOINTS
    manifest = {}
    if not args.no_verify:
        manifest = json.loads(Path(hf_hub_download(HF_REPO, MANIFEST, revision=args.revision)).read_text())
    for name in names:
        fname = checkpoint_filename(name)
        local = dest / fname
        if not local.exists():
            local = download_checkpoint(name, dest, revision=args.revision)
        else:
            print(f"[hub] {local} already present")
        if manifest:
            want = manifest.get(fname, {}).get("sha256")
            got = sha256(local)
            if want and got != want:
                raise SystemExit(f"{local}: sha256 {got} != manifest {want}; delete the file and re-download")
            print(f"[hub] {fname} verified ({local.stat().st_size / 1e9:.2f} GB)")
    print(f"[hub] done -> {dest}")


if __name__ == "__main__":
    main()
