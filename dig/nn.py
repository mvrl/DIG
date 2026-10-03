"""
Source: github.com/nicolas-dufour/plonk, ``plonk/models/networks/transformers.py::FusedMLP``.
"""

from __future__ import annotations

import torch.nn as nn


class FusedMLP(nn.Sequential):
    def __init__(self, dim_model: int, dropout: float = 0.0,
                 activation: type[nn.Module] = nn.GELU, hidden_layer_multiplier: int = 4,
                 bias: bool = True):
        super().__init__(
            nn.Linear(dim_model, dim_model * hidden_layer_multiplier, bias=bias),
            activation(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * hidden_layer_multiplier, dim_model, bias=bias),
        )
