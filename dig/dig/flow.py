"""Rectified-flow objective and Euler sampler for DIG, in standardized latent space.
Source: github.com/nicolas-dufour/plonk (MIT): 
``plonk/models/losses.py`` (flow objective),
``plonk/models/module.py`` (CFG)
``plonk/models/samplers/riemannian_flow_sampler.py``
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schedulers import SigmoidScheduler


class RectifiedFlow:
    MIN_ONE_MINUS_GAMMA = 1e-3  # Guards the 1/(1-gamma) conversion in x-prediction.

    def __init__(self, scheduler: SigmoidScheduler, repa_weight: float = 0.5,
                 repa_cosine_weight: float = 0.5):
        self.scheduler = scheduler
        self.prediction = "x"
        self.repa_weight = float(repa_weight)
        self.repa_cosine_weight = float(repa_cosine_weight)

    # ---- training -------------------------------------------------------------------------
    def training_loss(self, net: nn.Module, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``z``: (B, D) CLEAN standardized latent. ``cond``: (B, cond_dim) image features."""
        b = z.shape[0]
        t = torch.rand(b, device=z.device, dtype=z.dtype)
        gamma = self.scheduler(t).view(b, 1)
        noise = torch.randn_like(z)
        x = gamma * z + (1.0 - gamma) * noise
        target = z
        w = torch.ones_like(gamma)  # x-prediction, x-space loss: no reweighting
        mse = lambda p, tgt: (w * (p - tgt).pow(2).mean(-1, keepdim=True)).mean()  # noqa: E731

        if self.repa_weight > 0:
            pred, repa = net(x, gamma.view(b), cond, return_repa=True)
            main = mse(pred, target)
            align = (repa - z).pow(2).mean()
            if self.repa_cosine_weight > 0:
                align = align + self.repa_cosine_weight * (
                    1.0 - F.cosine_similarity(repa, z, dim=-1).mean()
                )
            return main + self.repa_weight * align
        pred = net(x, gamma.view(b), cond)
        return mse(pred, target)

    # ---- sampling -------------------------------------------------------------------------
    def _to_velocity(self, pred: torch.Tensor, x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """x-prediction -> path velocity: ``eps_hat = (x - g z_hat) / (1 - g)``, ``v = z_hat - eps_hat``."""
        g = gamma.view(-1, *([1] * (pred.dim() - 1)))
        eps = (x - g * pred) / (1.0 - g).clamp(min=self.MIN_ONE_MINUS_GAMMA)
        return pred - eps

    @torch.no_grad()
    def sample(self, net: nn.Module, shape: tuple, cond: torch.Tensor, device,
               num_steps: int = 50, guidance_scale: float = 1.0,
               generator: torch.Generator | None = None, x0: torch.Tensor | None = None,
               trace: list | None = None, trace_every: int = 5) -> torch.Tensor:
        """Euler integration from noise to a standardized latent sample. ``cond``: (B, cond_dim). """
        x = torch.randn(*shape, device=device, generator=generator) if x0 is None else x0.to(device).float()
        assert tuple(x.shape) == tuple(shape), (tuple(x.shape), tuple(shape))
        steps = 1.0 - torch.arange(num_steps + 1, dtype=torch.float32, device=device) / num_steps
        gammas = self.scheduler(steps)
        gammas = gammas.clamp(max=1.0 - self.MIN_ONE_MINUS_GAMMA)
        for step_i, (g_now, g_next) in enumerate(zip(gammas[:-1], gammas[1:])):
            g = g_now.expand(shape[0])
            pred = net.forward_with_cfg(x, g, cond, guidance_scale) if guidance_scale != 1.0 else net(x, g, cond)
            if trace is not None and step_i % trace_every == 0:
                trace.append({"step": step_i, "gamma": float(g_now),
                              "xhat": pred.detach().cpu(), "x": x.detach().cpu()})
            v = self._to_velocity(pred, x, g)
            x = x + (g_next - g_now) * v
        if trace is not None:
            trace.append({"step": int(len(gammas) - 1), "gamma": float(gammas[-1]),
                          "xhat": x.detach().cpu(), "x": x.detach().cpu()})
        return x
