"""
``FusedMLP`` source: github.com/nicolas-dufour/plonk, ``plonk/models/networks/transformers.py::FusedMLP``.
``GraphedCall``: CUDA-graph replay for the fast sampler and LM refiner.
"""

from __future__ import annotations

import torch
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


MAX_GRAPHS = 4  # captured batch sizes kept per sampler / refiner (each graph holds its own memory pool)


class GraphedCall:
    """``fn(*tensors) -> tensor`` captured once as a CUDA graph for fixed input shapes.

    Each call copies the inputs into static buffers and replays. The returned tensor is the
    static output buffer, overwritten by the next call: clone it to keep it.
    """

    def __init__(self, fn, *example: torch.Tensor, warmup: int = 3):
        if not all(e.is_cuda for e in example):
            raise ValueError("GraphedCall needs CUDA tensors")
        self.static_in = [e.detach().clone() for e in example]
        with torch.cuda.device(example[0].device):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(warmup):
                    fn(*self.static_in)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self.static_out = fn(*self.static_in)

    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor:
        for dst, src in zip(self.static_in, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.static_out
