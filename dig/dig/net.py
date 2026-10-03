"""The DIG denoise with the location embedding as the diffusion target.

    z_t (D) --Linear--> dim --> depth x AdaLNMLPBlock --> final AdaLN --> Linear --> D

Source: github.com/nicolas-dufour/plonk (MIT): 
``plonk/models/networks/mlp.py`` (``GeoAdaLNMLP``,``AdaLNMLPBlock``, ``TimeEmbedder``)
``plonk/models/positional_embeddings.py`` (``PositionalEmbedding``).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..nn import FusedMLP


class PositionalEmbedding(nn.Module):
    """Sinusoidal timestep embedding"""

    def __init__(self, num_channels: int, max_positions: int = 10000, endpoint: bool = False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint
        freqs = torch.arange(start=0, end=num_channels // 2, dtype=torch.float32)
        freqs = 2 * freqs / num_channels
        freqs = (1 / max_positions) ** freqs
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.outer(x, self.freqs)
        return torch.cat([x.cos(), x.sin()], dim=1).to(x.dtype)


class TimeEmbedder(nn.Module):
    def __init__(self, dim: int, time_scaling: float = 1000.0, expansion: int = 4):
        super().__init__()
        self.encode_time = PositionalEmbedding(num_channels=dim, endpoint=True)
        self.time_scaling = time_scaling
        self.map_time = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.SiLU(),
            nn.Linear(dim * expansion, dim * expansion),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        time = self.encode_time(t * self.time_scaling)
        time = (time - time.mean(dim=-1, keepdim=True)) / time.std(dim=-1, keepdim=True)
        return self.map_time(time)


class AdaLNMLPBlock(nn.Module):
    """adaLN (scale, shift, gate) over an MLP; zero-init on the MLP output"""

    def __init__(self, dim: int, expansion: int):
        super().__init__()
        self.mlp = FusedMLP(dim, dropout=0.0, hidden_layer_multiplier=expansion, activation=nn.GELU)
        self.ada_map = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 3))
        self.ln = nn.LayerNorm(dim, elementwise_affine=False)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        gamma, mu, sigma = self.ada_map(y).chunk(3, dim=-1)
        x_res = (1 + gamma) * self.ln(x) + mu
        return x + self.mlp(x_res) * sigma


class GeoAdaLNMLP(nn.Module):
    """``forward(x, gamma, cond) -> prediction`` of the clean latent (x-prediction).

    Args:
        input_dim: latent width (512 GeoCLIP / TTE, 256 SatCLIP).
        dim, depth, expansion: trunk size (XL models: 1152, 28, 4).
        cond_dim: image-feature width.
        cond_drop_prob: conditioning dropout for classifier-free guidance.
        repa_depth: block index whose output feeds the REPA head; 0 disables.
        repa_hidden: REPA head hidden width.
    """

    def __init__(self, input_dim: int = 512, dim: int = 512, depth: int = 12, expansion: int = 4,
                 cond_dim: int = 1024, cond_drop_prob: float = 0.1, repa_depth: int = 0,
                 repa_hidden: int = 2048):
        super().__init__()
        self.input_dim = input_dim
        self.cond_drop_prob = cond_drop_prob
        self.repa_depth = repa_depth
        self.time_embedder = TimeEmbedder(dim // 4, time_scaling=1000.0, expansion=4)
        self.cond_mapper = nn.Linear(cond_dim, dim)
        self.initial_mapper = nn.Linear(input_dim, dim)
        self.blocks = nn.ModuleList([AdaLNMLPBlock(dim, expansion) for _ in range(depth)])
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        self.final_ln = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_linear = nn.Linear(dim, input_dim)
        if repa_depth > 0:
            assert 0 < repa_depth <= depth, f"repa_depth {repa_depth} vs depth {depth}"
            self.repa_head = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, repa_hidden), nn.SiLU(),
                nn.Linear(repa_hidden, input_dim),
            )
        self.arch = {"input_dim": input_dim, "dim": dim, "depth": depth, "expansion": expansion,
                     "cond_dim": cond_dim, "cond_drop_prob": cond_drop_prob,
                     "repa_depth": repa_depth, "repa_hidden": repa_hidden}

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, cond: torch.Tensor,
                force_drop: torch.Tensor | None = None, return_repa: bool = False):
        """x: (B, input_dim) noised latent. gamma: (B,). cond: (B, cond_dim) image features."""
        if force_drop is not None:
            cond = torch.where(force_drop.view(-1, 1).bool(), torch.zeros_like(cond), cond)
        elif self.training and self.cond_drop_prob > 0:
            drop = torch.rand(cond.shape[0], device=cond.device) < self.cond_drop_prob
            cond = torch.where(drop.view(-1, 1), torch.zeros_like(cond), cond)

        h = self.initial_mapper(x)
        c = self.cond_mapper(cond) + self.time_embedder(gamma)
        repa_out = None
        for i, blk in enumerate(self.blocks):
            h = blk(h, c)
            if self.repa_depth > 0 and (i + 1) == self.repa_depth:
                repa_out = self.repa_head(h)
        g_last, mu_last = self.final_adaln(c).chunk(2, dim=-1)
        h = (1 + g_last) * self.final_ln(h) + mu_last
        out = self.final_linear(h)
        return (out, repa_out) if return_repa else out

    def forward_with_cfg(self, x: torch.Tensor, gamma: torch.Tensor, cond: torch.Tensor,
                         guidance_scale: float) -> torch.Tensor:
        """
        Classifier-free guidance with scale ``s``: ``out = uncond + s * (cond - uncond)``
        (``s = 1`` is the plain conditional prediction).
        """
        n = x.shape[0]
        xx = torch.cat([x, x], 0)
        gg = torch.cat([gamma, gamma], 0)
        cc = torch.cat([cond, cond], 0)
        drop = torch.cat([torch.zeros(n, device=x.device), torch.ones(n, device=x.device)])
        out = self.forward(xx, gg, cc, force_drop=drop)
        out_cond, out_uncond = out[:n], out[n:]
        return out_cond + (guidance_scale - 1.0) * (out_cond - out_uncond)
