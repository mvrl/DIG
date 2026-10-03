"""Levenberg-Marquardt refinement of a decoded coordinate against the frozen location encoder."""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from ..geometry import exp_map, unit_to_latlon


def _gaussian_encoding_eager(v: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Copy of ``geoclip.model.rff.functional.gaussian_encoding`` without ``@torch.jit.script``."""
    vp = 2 * np.pi * v @ b.T
    return torch.cat((torch.cos(vp), torch.sin(vp)), dim=-1)


@contextlib.contextmanager
def eager_geoclip_rff():
    """Swap GeoCLIP's TorchScript RFF helper for its eager twin while refining."""
    saved = []
    try:
        import geoclip.model.rff.functional as f
        saved.append((f, "gaussian_encoding", f.gaussian_encoding))
        f.gaussian_encoding = _gaussian_encoding_eager
    except ImportError:
        pass
    try:
        yield
    finally:
        for mod, name, fn in saved:
            setattr(mod, name, fn)


class LevenbergMarquardtRefiner:
    """Refine unit-vector points ``p`` toward ``argmin_p ||z - E(p)||``.

    Args:
        encoder: a ``dig.encoders.LocationEncoder`` (takes (lat, lon) f32, returns (B, D) f32).
        steps: LM iterations (5 GeoCLIP, 1 SatCLIP / TTE).
        lam0, grow, shrink: initial damping and its multiplicative update on reject / accept.
    """

    def __init__(self, encoder, steps: int = 1, lam0: float = 1e-3, grow: float = 10.0,
                 shrink: float = 3.0):
        self.encoder = encoder
        self.steps, self.lam0, self.grow, self.shrink = steps, lam0, grow, shrink

    def _E(self, p: torch.Tensor) -> torch.Tensor:
        return self.encoder(unit_to_latlon(p)).float()

    def _jacobian(self, p: torch.Tensor):
        """``E(p)`` and the exact ``(B, D, 2)`` tangent-frame Jacobian [dE/d(east km), dE/d(north km)]."""
        B = p.shape[0]
        zeros = torch.zeros(B, 1, device=p.device)
        ones = torch.ones(B, 1, device=p.device)
        e, Je = torch.func.jvp(lambda t: self._E(exp_map(p, t, zeros)), (zeros,), (ones,))
        _, Jn = torch.func.jvp(lambda t: self._E(exp_map(p, zeros, t)), (zeros,), (ones,))
        return e, torch.stack([Je, Jn], dim=-1)

    @torch.no_grad()
    def refine(self, p: torch.Tensor, z_raw: torch.Tensor, *, steps: int | None = None,
               return_all: bool = False):
        with eager_geoclip_rff():  # jvp cannot pass through TorchScript's GPU fuser
            return self._refine(p, z_raw, self.steps if steps is None else steps, return_all)

    def _refine(self, p: torch.Tensor, z_raw: torch.Tensor, steps: int, return_all: bool):
        z = z_raw.float().to(p.device)
        B = p.shape[0]
        lam = torch.full((B,), self.lam0, device=p.device)
        eye_eps = 1e-12 * torch.eye(2, device=p.device)  # guards an exactly-flat J
        traj = []
        for _ in range(steps):
            e, J = self._jacobian(p)
            r = z - e  # (B, D)
            JtJ = J.transpose(1, 2) @ J  # (B, 2, 2)
            A = JtJ + (lam[:, None] * JtJ.diagonal(dim1=1, dim2=2)).diag_embed() + eye_eps
            d = torch.linalg.solve(A, J.transpose(1, 2) @ r.unsqueeze(-1)).squeeze(-1)  # (B, 2) km
            p_new = exp_map(p, d[:, :1], d[:, 1:])
            ok = (z - self._E(p_new)).norm(dim=-1) < r.norm(dim=-1)  # accept iff objective drops
            p = torch.where(ok[:, None], p_new, p)
            lam = torch.where(ok, lam / self.shrink, lam * self.grow)
            if return_all:
                traj.append(p)
        return traj if return_all else p


# default refinement budget per encoder.
DEFAULT_LM_STEPS = {"geoclip": 5, "satclip": 1, "tte": 1}
