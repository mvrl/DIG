"""Datasets for DIG training: row-aligned feature/latent caches (``dig.data.latents``)."""

from .latents import BlockBatchSampler, LatentDataset

__all__ = ["LatentDataset", "BlockBatchSampler"]
