"""End-to-end inference: image(s) -> features -> DIG samples -> LAE decode -> (lat, lon).

``medoid`` and ``cmedoid`` return one of the K decoded (and refined) samples; ``center`` and
``mode`` are spherical means of decoded points; ``zmean`` and ``cmean`` decode an averaged latent.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .dig import DIGModel, load_dig
from .geometry import unit_to_latlon
from .lae import LAE

AGGREGATIONS = ("center", "mode", "medoid", "cmedoid", "zmean", "cmean")


def cluster_labels(xyz_k: torch.Tensor, radius_km: float = 200.0) -> torch.Tensor:
    """Connected components of the K points under a great-circle ball graph. ``(B, K)`` labels."""
    B, K, _ = xyz_k.shape
    cosang = torch.clamp(xyz_k @ xyz_k.transpose(1, 2), -1.0, 1.0)
    adj = cosang >= math.cos(radius_km / 6371.0)
    lab = torch.arange(K, device=xyz_k.device).expand(B, K).contiguous()
    big = torch.full((B, K, K), K, device=xyz_k.device, dtype=lab.dtype)
    for _ in range(K):
        lab = torch.where(adj, lab.unsqueeze(1).expand(B, K, K), big).min(dim=2).values
    return lab


def largest_cluster_mask(xyz_k: torch.Tensor, radius_km: float = 200.0) -> torch.Tensor:
    """``(B, K, 1)`` float mask of the largest cluster per image."""
    B, K, _ = xyz_k.shape
    lab = cluster_labels(xyz_k, radius_km)
    counts = torch.zeros(B, K, device=xyz_k.device).scatter_add_(1, lab, torch.ones(B, K, device=xyz_k.device))
    win = counts.argmax(dim=1)
    return (lab == win.unsqueeze(1)).unsqueeze(-1).float()


@torch.no_grad()
def aggregate(xyz_k: torch.Tensor, z_k: torch.Tensor | None, rule: str, lae: LAE | None = None,
              cluster_km: float = 200.0, refine: bool = True) -> torch.Tensor:
    """Reduce ``(B, K, 3)`` decoded unit vectors (and ``(B, K, D)`` raw latents for the latent
    rules) to ``(B, 3)``."""
    if rule not in AGGREGATIONS:
        raise ValueError(f"unknown aggregation {rule!r}; choose from {AGGREGATIONS}")
    B, K, _ = xyz_k.shape
    if rule == "center":
        return F.normalize(xyz_k.mean(dim=1), dim=-1)
    if rule == "medoid":
        ang = torch.arccos(torch.clamp(xyz_k @ xyz_k.transpose(1, 2), -1.0, 1.0))
        return xyz_k[torch.arange(B), ang.sum(dim=2).argmin(dim=1)]
    mask = largest_cluster_mask(xyz_k, cluster_km)
    mode = F.normalize((xyz_k * mask).sum(dim=1), dim=-1)
    if rule == "mode":
        return mode
    if rule == "cmedoid":
        sim = (xyz_k * mode.unsqueeze(1)).sum(-1).masked_fill(mask.squeeze(-1) == 0, -2.0)
        return xyz_k[torch.arange(B), sim.argmax(dim=1)]
    if z_k is None or lae is None:
        raise ValueError(f"aggregation {rule!r} needs the raw latents and an LAE")
    if rule == "zmean":
        z = z_k.mean(dim=1)
    else:  # cmean
        m = mask.to(z_k.device)
        z = (z_k * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    return lae.decode(z, refine=refine)


class DIGPipeline:
    """Image geolocalization with a released DIG model and its LAE.

    Args:
        dig_ckpt: a released model name (``dig_<dataset>_<encoder>``, fetched from the hub on first
            use) or a path to a checkpoint file.
        lae_ckpt: likewise for the decoder (default: ``lae_<encoder>`` for the DIG model's encoder).
        lm_steps: LM refinement steps; default = released (5 GeoCLIP, 1 SatCLIP, 1 TTE).
        featurizer: optional pre-built ``dig.features.ImageFeaturizer`` (built on demand otherwise).
        fast: fast sampler and LM refiner (default); ``False`` runs the original ones.
        cuda_graph: CUDA-graph the fast sampler and (GeoCLIP) refiner; pays off for repeated calls
            at a fixed batch size.
    """

    def __init__(self, dig_ckpt, lae_ckpt=None, lm_steps: int | None = None, device="cpu", featurizer=None,
                 fast: bool = True, cuda_graph: bool = False):
        self.device = torch.device(device)
        self.fast, self.cuda_graph = fast, cuda_graph
        from .hub import resolve_checkpoint

        self.dig: DIGModel = load_dig(resolve_checkpoint(dig_ckpt), self.device)
        if lae_ckpt is None:
            lae_ckpt = f"lae_{self.dig.encoder}"
        self.lae = LAE(self.dig.encoder, resolve_checkpoint(lae_ckpt), lm_steps=lm_steps, device=self.device,
                       fast=fast, cuda_graph=cuda_graph)
        self._featurizer = featurizer

    @property
    def featurizer(self):
        if self._featurizer is None:
            from .features import ImageFeaturizer
            self._featurizer = ImageFeaturizer(self.dig.features, device=self.device)
        return self._featurizer

    @torch.no_grad()
    def features(self, images) -> torch.Tensor:
        return self.featurizer(images)

    @torch.no_grad()
    def predict_from_features(self, cond: torch.Tensor, num_samples: int = 1, aggregate_rule: str | None = None,
                              cluster_km: float = 200.0, num_steps: int | None = None, guidance_scale: float | None = None,
                              refine: bool = True, generator: torch.Generator | None = None, batch: int = 1024) -> dict:
        """``cond``: (N, cond_dim). Returns a dict with
        ``latlon`` (N, 2) prediction, ``samples_latlon`` (N, K, 2) all decoded samples,
        ``samples_xyz`` (N, K, 3), ``latents`` (N, K, D) raw latents."""
        z_k = self.dig.generate(cond, num_samples=num_samples, num_steps=num_steps, guidance_scale=guidance_scale,
                                generator=generator, batch=batch, fast=self.fast, cuda_graph=self.cuda_graph)
        N, K, D = z_k.shape
        xyz_k = self.lae.decode(z_k.reshape(N * K, D), refine=refine).reshape(N, K, 3)
        if K == 1 or aggregate_rule is None:
            pred = xyz_k[:, 0]
        else:
            pred = aggregate(xyz_k, z_k, aggregate_rule, lae=self.lae, cluster_km=cluster_km, refine=refine)
        return {"latlon": unit_to_latlon(pred).cpu(), "samples_latlon": unit_to_latlon(xyz_k.reshape(N * K, 3)).reshape(N, K, 2).cpu(),
                "samples_xyz": xyz_k.cpu(), "latents": z_k.cpu()}

    @torch.no_grad()
    def predict(self, images, **kw) -> dict:
        """PIL images or file paths (opened one batch at a time) -> see :meth:`predict_from_features`."""
        return self.predict_from_features(self.features(images), **kw)


__all__ = ["DIGPipeline", "aggregate", "cluster_labels", "largest_cluster_mask", "AGGREGATIONS"]
