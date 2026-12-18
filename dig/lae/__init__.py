"""LAE -- Location Autoencoder.

    encoder  E : (lat, lon) -> z            frozen, off the shelf   (``dig.encoders``)
    decoder  D : z -> p in S^2              learned GELU ResMLP     (``dig.lae.decoder``)
    refine     : p, z -> argmin ||z - E(p)|| Levenberg-Marquardt   (``dig.lae.refine``; fast: ``fast_refine``)
"""

from __future__ import annotations

import torch

from ..encoders import LocationEncoder, build_encoder
from ..geometry import unit_to_latlon
from .decoder import LAEDecoder, load_lae, save_lae
from .fast_refine import FastLMRefiner
from .land import load_land_mask, sample_uniform_land
from .refine import DEFAULT_LM_STEPS, LevenbergMarquardtRefiner


class LAE:
    """Encoder + decoder + refiner for one location representation.

    Args:
        encoder: name (``"geoclip"``/``"satclip"``/``"tte"``) or a built ``LocationEncoder``.
        decoder_ckpt: path to a released ``lae_<encoder>.pt``; ``None`` leaves the decoder unset
        lm_steps: refinement steps; ``None`` uses the default for the encoder.
        fast: ``FastLMRefiner`` (default) or the original ``LevenbergMarquardtRefiner``.
        cuda_graph: CUDA-graph the fast refiner (GeoCLIP only).
    """

    def __init__(self, encoder: str | LocationEncoder, decoder_ckpt=None,
                 lm_steps: int | None = None, device: str | torch.device = "cpu",
                 fast: bool = True, cuda_graph: bool = False):
        self.device = torch.device(device)
        self.encoder = build_encoder(encoder, self.device) if isinstance(encoder, str) else encoder.to(self.device).freeze()
        self.name = self.encoder.name
        self.decoder = None
        self.decoder_meta = {}
        if decoder_ckpt is not None:
            self.decoder, self.decoder_meta = load_lae(decoder_ckpt, self.device)
            if self.decoder_meta.get("encoder") not in (None, self.name):
                raise ValueError(f"decoder {decoder_ckpt} was trained for encoder "
                                 f"{self.decoder_meta['encoder']!r}, not {self.name!r}")
            if self.decoder.input_dim != self.encoder.dim:
                raise ValueError(f"decoder input_dim {self.decoder.input_dim} != encoder dim {self.encoder.dim}")
        self.lm_steps = DEFAULT_LM_STEPS[self.name] if lm_steps is None else int(lm_steps)
        if fast:
            self.refiner = FastLMRefiner(self.encoder, steps=self.lm_steps, cuda_graph=cuda_graph)
        else:
            self.refiner = LevenbergMarquardtRefiner(self.encoder, steps=self.lm_steps)

    @property
    def dim(self) -> int:
        return self.encoder.dim

    @torch.no_grad()
    def encode(self, latlon) -> torch.Tensor:
        """``(N, 2)`` (lat, lon) degrees -> ``(N, D)`` raw embeddings."""
        return self.encoder(torch.as_tensor(latlon, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def decode(self, z_raw: torch.Tensor, refine: bool = True, lm_steps: int | None = None,
               chunk: int = 8192) -> torch.Tensor:
        """RAW embeddings ``(N, D)`` -> unit vectors ``(N, 3)``, optionally LM-refined."""
        if self.decoder is None:
            raise RuntimeError("this LAE has no decoder; pass decoder_ckpt=")
        steps = self.lm_steps if lm_steps is None else lm_steps
        outs = []
        for i in range(0, z_raw.shape[0], chunk):
            zc = z_raw[i : i + chunk].to(self.device).float()
            p = self.decoder(zc)
            if refine and steps > 0:
                p = self.refiner.refine(p, zc, steps=steps)
            outs.append(p)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def decode_latlon(self, z_raw: torch.Tensor, **kw) -> torch.Tensor:
        """As :meth:`decode` but returns ``(N, 2)`` (lat, lon) degrees."""
        return unit_to_latlon(self.decode(z_raw, **kw))


__all__ = ["LAE", "LAEDecoder", "load_lae", "save_lae", "LevenbergMarquardtRefiner", "FastLMRefiner",
           "DEFAULT_LM_STEPS", "load_land_mask", "sample_uniform_land"]
