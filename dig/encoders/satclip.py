"""SatCLIP location encoder (Klemmer et al.), ViT16-L40 release."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import LocationEncoder
from ._satclip_ylm import SH as _SH_analytic

HF_REPO = "microsoft/SatCLIP-ViT16-L40"
HF_FILE = "satclip-vit16-l40.ckpt"
# Pinned to the exact revision the DIG models and LAE decoder were trained against
HF_REVISION = "0ef2acc0b91d3c8cfdf4a0cc03207095989287ab"


# --------------------------------------------------------------------------------------
# satclip/positional_encoding/spherical_harmonics.py
# --------------------------------------------------------------------------------------
class SphericalHarmonics(nn.Module):
    """Real spherical harmonics up to degree ``legendre_polys - 1``: ``L*L`` features.

    Source: github.com/microsoft/satclip, ``satclip/positional_encoding/spherical_harmonics.py``
    (``harmonics_calculation="analytic"`` branch)"""

    def __init__(self, legendre_polys: int = 10):
        super().__init__()
        self.L, self.M = int(legendre_polys), int(legendre_polys)
        self.embedding_dim = self.L * self.M
        self.SH = _SH_analytic

    def forward(self, lonlat: torch.Tensor) -> torch.Tensor:
        lon, lat = lonlat[:, 0], lonlat[:, 1]

        # convert degree to rad
        phi = torch.deg2rad(lon + 180)
        theta = torch.deg2rad(lat + 90)

        Y = []
        for l in range(self.L):
            for m in range(-l, l + 1):
                y = self.SH(m, l, phi, theta)
                if isinstance(y, float):
                    y = y * torch.ones_like(phi)
                Y.append(y)

        return torch.stack(Y, dim=-1)


# --------------------------------------------------------------------------------------
# satclip/location_encoder.py  (SIREN)
# Source: github.com/microsoft/satclip, classes Sine / Siren / SirenNet / LocationEncoder,
# --------------------------------------------------------------------------------------
class Sine(nn.Module):
    def __init__(self, w0: float = 1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class Siren(nn.Module):
    def __init__(self, dim_in, dim_out, w0=1.0, c=6.0, is_first=False, use_bias=True,
                 activation=None, dropout=False):
        super().__init__()
        self.dim_in = dim_in
        self.is_first = is_first
        self.dim_out = dim_out
        self.dropout = dropout

        weight = torch.zeros(dim_out, dim_in)
        bias = torch.zeros(dim_out) if use_bias else None
        self.init_(weight, bias, c=c, w0=w0)

        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if use_bias else None
        self.activation = Sine(w0) if activation is None else activation

    def init_(self, weight, bias, c, w0):
        dim = self.dim_in
        w_std = (1 / dim) if self.is_first else (math.sqrt(c / dim) / w0)
        weight.uniform_(-w_std, w_std)
        if bias is not None:
            bias.uniform_(-w_std, w_std)

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.dropout:
            out = F.dropout(out, training=self.training)
        out = self.activation(out)
        return out


class SirenNet(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers, w0=1.0, w0_initial=30.0,
                 use_bias=True, final_activation=None, dropout=True):
        super().__init__()
        self.num_layers = num_layers
        self.dim_hidden = dim_hidden

        self.layers = nn.ModuleList([])
        for ind in range(num_layers):
            is_first = ind == 0
            layer_w0 = w0_initial if is_first else w0
            layer_dim_in = dim_in if is_first else dim_hidden
            self.layers.append(Siren(dim_in=layer_dim_in, dim_out=dim_hidden, w0=layer_w0,
                                     use_bias=use_bias, is_first=is_first, dropout=dropout))

        final_activation = nn.Identity() if final_activation is None else final_activation
        self.last_layer = Siren(dim_in=dim_hidden, dim_out=dim_out, w0=w0, use_bias=use_bias,
                                activation=final_activation, dropout=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.last_layer(x)


class _SatCLIPLocation(nn.Module):
    """``LocationEncoder(posenc, nnet)`` from the reference code."""

    def __init__(self, posenc: nn.Module, nnet: nn.Module):
        super().__init__()
        self.posenc = posenc
        self.nnet = nnet

    def forward(self, x):
        x = self.posenc(x)
        return self.nnet(x)


# --------------------------------------------------------------------------------------
# DIG wrapper
# --------------------------------------------------------------------------------------
def _download_checkpoint() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)


def build_satclip_location(ckpt_path: str | None = None) -> _SatCLIPLocation:
    """Rebuild the SatCLIP location branch from the official checkpoint's hyper-parameters and
    load only its ``model.location.nnet.*`` weights."""
    ckpt_path = ckpt_path or _download_checkpoint()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hp = ckpt["hyper_parameters"]
    if hp["le_type"] != "sphericalharmonics" or hp["harmonics_calculation"] != "analytic":
        raise ValueError(f"unexpected SatCLIP positional encoding {hp['le_type']}/{hp['harmonics_calculation']}")
    if hp["pe_type"] != "siren":
        raise ValueError(f"unexpected SatCLIP network {hp['pe_type']}")

    posenc = SphericalHarmonics(legendre_polys=hp["legendre_polys"])
    nnet = SirenNet(dim_in=posenc.embedding_dim, dim_hidden=hp["capacity"],
                    num_layers=hp["num_hidden_layers"], dim_out=hp["embed_dim"])
    loc = _SatCLIPLocation(posenc, nnet).double()

    prefix = "model.location."
    sd = {k[len(prefix):]: v for k, v in ckpt["state_dict"].items() if k.startswith(prefix)}
    loc.load_state_dict(sd, strict=True)  # raises on any key/shape mismatch
    return loc.eval()


class SatCLIPEncoder(LocationEncoder):
    name = "satclip"
    dim = 256

    def __init__(self, ckpt_path: str | None = None):
        super().__init__()
        self.model = build_satclip_location(ckpt_path)

    def forward(self, latlon: torch.Tensor) -> torch.Tensor:
        lonlat64 = latlon[:, [1, 0]].double()  # (lat, lon) f32 -> (lon, lat) f64
        return self.model(lonlat64).float()
