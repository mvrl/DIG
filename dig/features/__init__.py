"""Image features that condition DIG: StreetCLIP CLS (1024-d) + DINOv3 pooled (1024-d)."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

FEATURE_NAMES = ("streetclip", "dinov3")
FEATURE_DIMS = {"streetclip": 1024, "dinov3": 1024}
HF_IDS = {"streetclip": "geolocal/StreetCLIP", "dinov3": "facebook/dinov3-vitl16-pretrain-lvd1689m"}
HF_REVISIONS = {"streetclip": "e3561ba2ad9bf14c9efd6b0092607b8497efbfea",
                "dinov3": "ea8dc2863c51be0a264bab82070e3e8836b02d51"}


def make_transform(name: str) -> tuple[Callable, tuple[int, int, int]]:
    """PIL image -> pixel tensor (C, H, W) for one encoder, plus the tensor shape."""
    if name == "dinov3":
        import torchvision.transforms as T

        tf = T.Compose([
            T.Resize(256), T.CenterCrop(224), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return tf, (3, 224, 224)
    if name == "streetclip":
        from transformers import CLIPProcessor

        # use_fast=False: the caches were built with the slow (PIL) processor; the fast one differs slightly
        proc = CLIPProcessor.from_pretrained(HF_IDS["streetclip"], revision=HF_REVISIONS["streetclip"], use_fast=False)
        return (lambda img: proc(images=img, return_tensors="pt")["pixel_values"][0]), (3, 336, 336)
    raise ValueError(f"unknown feature {name!r}; expected one of {FEATURE_NAMES}")


def load_model(name: str, device) -> tuple[nn.Module, Callable[[torch.Tensor], torch.Tensor]]:
    """Frozen encoder in eval mode and a ``forward(pixel_batch) -> (B, 1024)`` closure."""
    if name == "dinov3":
        from transformers import AutoModel

        m = AutoModel.from_pretrained(HF_IDS["dinov3"], revision=HF_REVISIONS["dinov3"]).to(device).eval()

        def fwd(px):
            o = m(pixel_values=px)
            return o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
    elif name == "streetclip":
        from transformers import CLIPVisionModel

        m = CLIPVisionModel.from_pretrained(HF_IDS["streetclip"], revision=HF_REVISIONS["streetclip"]).to(device).eval()

        def fwd(px):
            return m(pixel_values=px).last_hidden_state[:, 0]  # raw CLS, 1024-d
    else:
        raise ValueError(f"unknown feature {name!r}; expected one of {FEATURE_NAMES}")
    for p in m.parameters():
        p.requires_grad_(False)
    return m, fwd


class ImageFeaturizer:
    """On-the-fly conditioning features for images (PIL images or file paths): ``(N, sum of dims)``
    float32, concatenated in the order of ``features``. Files are opened one batch at a time."""

    def __init__(self, features=FEATURE_NAMES, device="cpu", autocast: bool = True):
        self.features = list(features)
        self.device = torch.device(device)
        self.autocast = bool(autocast) and self.device.type == "cuda"
        self.transforms = {f: make_transform(f)[0] for f in self.features}
        self.models = {f: load_model(f, self.device) for f in self.features}
        self.dim = sum(FEATURE_DIMS[f] for f in self.features)

    @torch.no_grad()
    def __call__(self, images, batch: int = 64) -> torch.Tensor:
        from PIL import Image

        parts = {f: [] for f in self.features}
        for i in range(0, len(images), batch):
            ims = []
            for im in images[i : i + batch]:
                if isinstance(im, (str, bytes)) or hasattr(im, "__fspath__"):
                    with Image.open(im) as f_:
                        ims.append(f_.convert("RGB"))
                else:
                    ims.append(im.convert("RGB"))
            for f in self.features:
                tf, (_, fwd) = self.transforms[f], self.models[f]
                px = torch.stack([tf(im) for im in ims]).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
                    parts[f].append(fwd(px).float())
        return torch.cat([torch.cat(parts[f], dim=0) for f in self.features], dim=-1)


__all__ = ["FEATURE_NAMES", "FEATURE_DIMS", "HF_IDS", "HF_REVISIONS", "make_transform", "load_model", "ImageFeaturizer"]
