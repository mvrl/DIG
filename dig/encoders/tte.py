"""TTE location encoder (Cher et al.)"""

from __future__ import annotations

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import LocationEncoder

HF_REPO = "MVRL/TTE"
# Pinned to the revision the DIG models were trained with.
HF_REVISION = "488591e726dd4b7ab53ede869286eb1e31c4df9b"


class SemanticRegisterAttention(nn.Module):
    """Source: github.com/mvrl/TTE, ``tte/location_encoder.py::SemanticRegisterAttention``
    (``forward_location`` path)."""

    def __init__(self, site_embed_dim: int, output_dim: int, n_registers: int = 32,
                 temperature: float = 0.2, img_temperature: float = 0.05, gate: float = 0.5,
                 use_cosine_attention: bool = False):
        super().__init__()
        self.n_registers = n_registers
        self.use_cosine_attention = use_cosine_attention
        self.gate = gate

        registers = torch.empty(n_registers, output_dim)
        nn.init.orthogonal_(registers)
        registers = F.normalize(registers, dim=-1)
        self.registers = nn.Parameter(registers)

        use_bias = not use_cosine_attention
        self.loc_to_logits = nn.Linear(site_embed_dim, n_registers, bias=use_bias)
        self.img_to_logits = nn.Linear(output_dim, n_registers, bias=use_bias)

        self.site_to_out = nn.Linear(site_embed_dim, output_dim) if site_embed_dim != output_dim else None

        self.log_temperature = nn.Parameter(torch.tensor(math.log(temperature)))
        self.register_buffer("_img_temperature", torch.tensor(img_temperature))
        self.norm = nn.LayerNorm(output_dim)

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(min=0.01, max=10.0)

    def forward_location(self, site_embeddings: torch.Tensor) -> torch.Tensor:
        if self.use_cosine_attention:
            site_emb_norm = F.normalize(site_embeddings, dim=-1)
            W_norm = F.normalize(self.loc_to_logits.weight, dim=1)
            logits = (site_emb_norm @ W_norm.T) / self.temperature
            if self.loc_to_logits.bias is not None:
                logits = logits + self.loc_to_logits.bias / self.temperature
        else:
            logits = self.loc_to_logits(site_embeddings) / self.temperature  # (N, R)
        attention = F.softmax(logits, dim=-1)
        loc_attended = attention @ self.registers  # (N, output_dim)
        site_out = self.site_to_out(site_embeddings) if self.site_to_out is not None else site_embeddings
        gate = self.gate
        return self.norm((1 - gate) * site_out + gate * loc_attended)


class ResLayer(nn.Module):
    """Residual layer

    Source: github.com/mvrl/TTE, ``tte/location_encoder.py::ResLayer``"""

    def __init__(self, hidden_dim: int, dropout: float = 0.5):
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, hidden_dim)
        self.nonlin1 = nn.ReLU(inplace=True)
        self.nonlin2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.w1(x)
        y = self.nonlin1(y)
        y = self.dropout(y)
        y = self.w2(y)
        y = self.nonlin2(y)
        return x + y


class VoronoiLocationEncoder(nn.Module):
    """Spherical Voronoi location encoder.

    Source: github.com/mvrl/TTE, ``tte/location_encoder.py::VoronoiLocationEncoder`` (``forward`` path)."""

    def __init__(self, n_sites: int = 4096, site_embed_dim: int = 384, output_dim: int = 512,
                 hidden_dim: int = 512, n_reslayers: int = 2, n_registers: int = 64,
                 register_fixed_gate: float = 0.5, use_cosine_attention: bool = False,
                 dropout: float = 0.5):
        super().__init__()
        self.n_sites = n_sites
        self._directions = nn.Parameter(torch.zeros(n_sites, 3))
        self._log_tau = nn.Parameter(torch.zeros(n_sites))
        self._embeddings = nn.Parameter(torch.zeros(n_sites, site_embed_dim))
        self.semantic_registers = SemanticRegisterAttention(
            site_embed_dim=site_embed_dim, output_dim=output_dim, n_registers=n_registers,
            gate=register_fixed_gate, use_cosine_attention=use_cosine_attention)
        layers = [nn.Linear(output_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(n_reslayers):
            layers.append(ResLayer(hidden_dim, dropout))
        layers.append(nn.Linear(hidden_dim, output_dim, bias=False))
        self.mlp = nn.Sequential(*layers)

    @property
    def sites(self) -> torch.Tensor:
        return F.normalize(self._directions, dim=-1)

    @property
    def tau(self) -> torch.Tensor:
        return torch.exp(self._log_tau)

    @property
    def scaled_sites(self) -> torch.Tensor:
        return self.sites * self.tau.unsqueeze(-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """``coords``: (N, 2) of (lat, lon) degrees -> (N, output_dim), un-normalized."""
        lat = torch.deg2rad(coords[:, 0])
        lon = torch.deg2rad(coords[:, 1])
        x = torch.cos(lat) * torch.cos(lon)
        y = torch.cos(lat) * torch.sin(lon)
        z = torch.sin(lat)
        sphere = torch.stack([x, y, z], dim=-1)  # (N, 3)

        logits = sphere @ self.scaled_sites.t()  # (N, K)
        logits = logits - logits.max(dim=-1, keepdim=True)[0]
        weights = F.softmax(logits, dim=-1)
        site_emb = weights @ self._embeddings  # (N, site_embed_dim)

        attended = self.semantic_registers.forward_location(site_emb)
        return self.mlp(attended)


def load_tte_location(repo_id: str = HF_REPO) -> VoronoiLocationEncoder:
    """Download ``config.json`` + ``model.safetensors`` from the HF hub and rebuild the encoder."""
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    revision = HF_REVISION if repo_id == HF_REPO else None
    cfg = json.loads(Path(hf_hub_download(repo_id, "config.json", revision=revision)).read_text())
    model = VoronoiLocationEncoder(
        n_sites=cfg["n_sites"], site_embed_dim=cfg["site_embed_dim"], output_dim=cfg["output_dim"],
        hidden_dim=cfg["hidden_dim"], n_reslayers=cfg["n_reslayers"], n_registers=cfg["n_registers"],
        register_fixed_gate=cfg["register_fixed_gate"], use_cosine_attention=cfg["use_cosine_attention"])
    sd = load_file(hf_hub_download(repo_id, "model.safetensors", revision=revision))
    prefix = "location."
    sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    model.load_state_dict(sd, strict=True)
    return model.eval()


class TTEEncoder(LocationEncoder):
    name = "tte"
    dim = 512

    def __init__(self, repo_id: str = HF_REPO):
        super().__init__()
        self.model = load_tte_location(repo_id)

    def forward(self, latlon: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model(latlon).float(), dim=-1)
