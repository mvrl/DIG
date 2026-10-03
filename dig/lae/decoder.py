"""LAE decoder: location embedding (B, D) -> unit 3-vector on S^2 (B, 3)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn import FusedMLP


class ResMLPBlock(nn.Module):
    """Pre-LN residual MLP block, identity at init (zero-init on the last Linear)."""

    def __init__(self, dim: int, expansion: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.mlp = FusedMLP(dim, dropout=0.0, hidden_layer_multiplier=expansion,
                            activation=nn.GELU)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.ln(x))


class LAEDecoder(nn.Module):
    """Residual MLP decoder. ``forward(z_raw) -> (B, 3)`` unit vectors."""

    def __init__(self, input_dim: int = 512, dim: int = 768, depth: int = 8, expansion: int = 4):
        super().__init__()
        if dim < input_dim:
            raise ValueError(f"trunk width {dim} must be >= input_dim {input_dim}")
        self.input_dim, self.dim, self.depth, self.expansion = input_dim, dim, depth, expansion
        self.in_norm = nn.LayerNorm(input_dim)
        self.initial_mapper = nn.Linear(input_dim, dim)
        self.blocks = nn.ModuleList([ResMLPBlock(dim, expansion) for _ in range(depth)])
        self.final_ln = nn.LayerNorm(dim)
        self.final_linear = nn.Linear(dim, 3)
        nn.init.normal_(self.final_linear.weight, std=0.02)
        nn.init.zeros_(self.final_linear.bias)

    @property
    def arch(self) -> dict:
        return {"input_dim": self.input_dim, "dim": self.dim, "depth": self.depth,
                "expansion": self.expansion}

    def forward(self, z_raw: torch.Tensor) -> torch.Tensor:
        if z_raw.shape[-1] != self.input_dim:
            raise ValueError(f"expected last dim {self.input_dim}, got {tuple(z_raw.shape)}")
        h = self.initial_mapper(self.in_norm(z_raw.float()))
        for blk in self.blocks:
            h = blk(h)
        h = self.final_ln(h)
        return F.normalize(self.final_linear(h), dim=-1)

    @torch.no_grad()
    def decode(self, z_raw: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        """Batched inference wrapper. Raw latents ``(N, D)`` -> unit vectors ``(N, 3)``."""
        device = self.final_linear.weight.device
        outs = [self(z_raw[i : i + chunk].to(device)) for i in range(0, z_raw.shape[0], chunk)]
        return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------------------
# checkpoint format
# --------------------------------------------------------------------------------------
def save_lae(path, model: LAEDecoder, encoder: str, step: int | None = None,
             extra: dict | None = None) -> None:
    """EMA weights only.

        {"kind": "lae", "encoder": "geoclip", "arch": {...}, "state_dict": ..., "step": int,
         "training": {coord_mode, batch, lr, lr_schedule, ema_decay, weights, coords_seen}}
    """
    torch.save({"kind": "lae", "encoder": encoder, "arch": model.arch,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "step": step, **(extra or {})}, path)


def load_lae(path, device: str | torch.device = "cpu") -> tuple[LAEDecoder, dict]:
    """Load a release checkpoint -> ``(model in eval mode, metadata)``. The architecture is
    rebuilt from the file, never from caller flags, so a shape mismatch raises here."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("kind") != "lae":
        raise ValueError(f"{path} is not an LAE decoder checkpoint (kind={ck.get('kind')!r})")
    model = LAEDecoder(**ck["arch"])
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model, meta
