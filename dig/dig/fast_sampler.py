"""Fast Euler + CFG sampler: the iterates of ``RectifiedFlow.sample``, with less work per step.

Work that does not depend on the image is done once: the gamma grid, the time embeddings, and the
AdaLN modulation of the unconditional branch (zeroed features -> ``cond_mapper.bias``). Per step,
``initial_mapper(x)`` is shared by both CFG branches, all AdaLN maps of the conditional branch run as
one GEMM, and the REPA head is skipped. Optional CUDA graph over all steps.
Matches ``RectifiedFlow.sample`` to float32 rounding per operation; over many steps the rounding
can grow, so individual samples can move (rarely by more than 1 km).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..nn import MAX_GRAPHS, GraphedCall


class FastCFGEuler:
    """``sample(cond, x0)`` ~ ``RectifiedFlow.sample(net, x0.shape, cond, ..., x0=x0)`` (float32 rounding).

    Args:
        net: an eval-mode ``GeoAdaLNMLP``.
        flow: its ``RectifiedFlow``.
        num_steps, guidance_scale: as in ``RectifiedFlow.sample``.
    """

    def __init__(self, net, flow, num_steps: int = 50, guidance_scale: float = 3.0):
        if net.training:
            raise ValueError("FastCFGEuler needs an eval-mode net (no conditioning dropout)")
        self.net, self.flow = net, flow
        self.S, self.r = int(num_steps), float(guidance_scale) - 1.0  # out = cond + r * (cond - uncond)
        self.dim = net.initial_mapper.out_features
        self.depth = len(net.blocks)
        self.n_blk = self.depth * 3 * self.dim
        dev = net.final_linear.weight.device
        with torch.no_grad():
            steps = 1.0 - torch.arange(self.S + 1, dtype=torch.float32, device=dev) / self.S
            gam = flow.scheduler(steps).clamp(max=1.0 - flow.MIN_ONE_MINUS_GAMMA)
            self.gammas = gam
            self.dg = gam[1:] - gam[:-1]
            self.temb = net.time_embedder(gam[:-1])  # (S, dim)
            # every block's ada_map + final_adaln as one Linear
            self.W_mod = torch.cat([b.ada_map[1].weight for b in net.blocks] + [net.final_adaln[1].weight])
            self.b_mod = torch.cat([b.ada_map[1].bias for b in net.blocks] + [net.final_adaln[1].bias])
            # unconditional branch: features are zeros, so its modulation is a (S, M) table
            self.mod_u = F.linear(F.silu(net.cond_mapper.bias[None] + self.temb), self.W_mod, self.b_mod)
        self._graphs: dict[int, GraphedCall] = {}

    def _trunk(self, h: torch.Tensor, mod: torch.Tensor) -> torch.Tensor:
        """Blocks + final AdaLN with per-row modulation ``mod`` (R, M) -> (R, D)."""
        net, R, dim = self.net, h.shape[0], self.dim
        blk = mod[:, :self.n_blk].view(R, self.depth, 3, dim)
        for k, b in enumerate(net.blocks):
            g, mu, sg = blk[:, k, 0], blk[:, k, 1], blk[:, k, 2]
            h = h + b.mlp((1 + g) * b.ln(h) + mu) * sg
        g, mu = mod[:, self.n_blk:self.n_blk + dim], mod[:, self.n_blk + dim:]
        return net.final_linear((1 + g) * net.final_ln(h) + mu)

    def _step(self, x: torch.Tensor, cm: torch.Tensor, s: int) -> torch.Tensor:
        B = x.shape[0]
        mod_c = F.linear(F.silu(cm + self.temb[s]), self.W_mod, self.b_mod)
        h = self.net.initial_mapper(x)  # same x for both branches
        if self.r != 0:
            out = self._trunk(torch.cat([h, h]), torch.cat([mod_c, self.mod_u[s].expand(B, -1)]))
            oc, ou = out[:B], out[B:]
            pred = oc + self.r * (oc - ou)
        else:
            pred = self._trunk(h, mod_c)
        v = self.flow._to_velocity(pred, x, self.gammas[s].expand(B))
        return x + self.dg[s] * v

    def _run(self, x0: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cm = self.net.cond_mapper(cond)  # once per image, not per step
        x = x0
        for s in range(self.S):
            x = self._step(x, cm, s)
        return x

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, x0: torch.Tensor, graph: bool = False) -> torch.Tensor:
        """``cond`` (B, cond_dim), ``x0`` (B, D) noise -> standardized latent (B, D).
        ``graph``: replay a CUDA graph, captured on the first call per batch size (CUDA only, else eager)."""
        cond, x0 = cond.float(), x0.float()
        if not graph or not x0.is_cuda:
            return self._run(x0, cond)
        B = x0.shape[0]
        if B not in self._graphs:
            if len(self._graphs) >= MAX_GRAPHS:
                self._graphs.pop(next(iter(self._graphs)))  # oldest
            self._graphs[B] = GraphedCall(self._run, x0, cond)
        return self._graphs[B](x0, cond).clone()
