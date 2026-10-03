"""GeoCLIP location encoder (Vivanco Cepeda et al.)"""

from __future__ import annotations

import torch

from . import LocationEncoder


class GeoCLIPEncoder(LocationEncoder):
    name = "geoclip"
    dim = 512

    def __init__(self):
        super().__init__()
        from geoclip import LocationEncoder as _GeoCLIPLocationEncoder

        self.model = _GeoCLIPLocationEncoder()  # from_pretrained=True loads bundled weights

    def forward(self, latlon: torch.Tensor) -> torch.Tensor:
        return self.model(latlon).float()
