"""Fast Levenberg-Marquardt: the iterates of ``LevenbergMarquardtRefiner``, with less work per step.

GeoCLIP: the Jacobian is carried analytically (Equal Earth -> RFF -> MLP), with the primal and both
tangents stacked into one GEMM per layer, instead of two ``torch.func.jvp`` calls. SatCLIP / TTE: one
stacked ``jvp`` per step. All encoders: closed-form float64 2x2 solve. The GeoCLIP loop has no host
syncs, so it can run as one CUDA graph. Matches the original to float32 rounding per operation (an
accept/reject decision can flip on a near-tie). Within ~9 km of a pole the GeoCLIP tangents are
rotated into ``exp_map``'s fallback frame, as the original's ``jvp`` through ``exp_map`` does.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry import EARTH_RADIUS_KM, unit_to_latlon
from ..nn import MAX_GRAPHS, GraphedCall
from .refine import eager_geoclip_rff

# geoclip.model.location_encoder's Equal Earth constants
_A1, _A2, _A3, _A4, _SF = 1.340264, -0.081106, 0.000893, 0.003796, 66.50336
_SQ3 = math.sqrt(3.0)


def _frame(p: torch.Tensor):
    """``exp_map``'s (east, north) frame at unit ``p``, without a host sync for the pole case."""
    up = torch.zeros_like(p)
    up[:, 2] = 1.0
    alt = torch.zeros_like(p)
    alt[:, 0] = 1.0
    up = torch.where((p[:, 2].abs() > 1.0 - 1e-6)[:, None], alt, up)
    east = F.normalize(torch.linalg.cross(up, p, dim=-1), dim=-1)
    north = torch.linalg.cross(p, east, dim=-1)
    return east, north


def exp_map_nosync(p: torch.Tensor, de: torch.Tensor, dn: torch.Tensor) -> torch.Tensor:
    """``dig.geometry.exp_map``, same result, CUDA-graph safe."""
    east, north = _frame(p)
    tangent = de * east + dn * north
    d = tangent.norm(dim=-1, keepdim=True) / EARTH_RADIUS_KM
    return p * torch.cos(d) + tangent * torch.sinc(d / math.pi) / EARTH_RADIUS_KM


def _equal_earth(latlon: torch.Tensor, with_tangents: bool = False):
    """GeoCLIP's Equal Earth projection ``x`` (B, 2) and, if asked, its derivatives per km east / north.

    The primal is GeoCLIP's own function: its sigma = 256 RFF turns one float32 ulp of ``x`` into a
    visible change of E, so a re-derived primal would not match.
    """
    from geoclip.model.location_encoder import equal_earth_projection

    x = equal_earth_projection(latlon)
    if not with_tangents:
        return x, None
    phi = torch.deg2rad(latlon[:, 0])
    lam = torch.deg2rad(latlon[:, 1])
    th = torch.asin((_SQ3 / 2) * torch.sin(phi))
    poly = 9 * _A4 * th ** 8 + 7 * _A3 * th ** 6 + 3 * _A2 * th ** 2 + _A1  # dy/dtheta
    den = 3 * poly
    cos_t = torch.cos(th)
    s = _SF / 180
    R = EARTH_RADIUS_KM
    dth_dphi = (_SQ3 / 2) * torch.cos(phi) / cos_t
    dden_dth = 3 * (72 * _A4 * th ** 7 + 42 * _A3 * th ** 5 + 6 * _A2 * th)
    dx_dlam = 2 * _SQ3 * cos_t / den
    dx_dth = 2 * _SQ3 * lam * (-torch.sin(th) * den - cos_t * dden_dth) / den ** 2
    # east: d lam = 1 / (R cos phi) per km; north: d phi = 1 / R per km
    tx_e = torch.stack((dx_dlam / (R * torch.cos(phi)), torch.zeros_like(lam)), dim=1) * s
    tx_n = torch.stack((dx_dth * dth_dphi / R, poly * dth_dphi / R), dim=1) * s
    return x, (tx_e, tx_n)


class FastLMRefiner:
    """Drop-in for ``LevenbergMarquardtRefiner`` (same arguments and ``refine``).

    Args:
        encoder: a ``dig.encoders.LocationEncoder``.
        steps, lam0, grow, shrink: as in ``LevenbergMarquardtRefiner``.
        cuda_graph: replay each (batch size, steps) as a CUDA graph; GeoCLIP on CUDA only, else eager.
            The first call per size captures (3 warm-up runs); the last ``MAX_GRAPHS`` sizes are kept.
    """

    def __init__(self, encoder, steps: int = 1, lam0: float = 1e-3, grow: float = 10.0,
                 shrink: float = 3.0, cuda_graph: bool = False):
        self.encoder = encoder
        self.steps, self.lam0, self.grow, self.shrink = steps, lam0, grow, shrink
        self.cuda_graph = cuda_graph
        self.caps = None  # None -> jvp path
        if encoder.name == "geoclip":
            # per scale: RFF matrix, 3 hidden (W, b), head (W, b), in GeoCLIP's summation order
            m = encoder.model
            self.caps = []
            for i in range(m.n):
                cap = m._modules[f"LocEnc{i}"]
                seq = cap.capsule
                self.caps.append((seq[0].b, [(seq[j].weight, seq[j].bias) for j in (1, 3, 5)],
                                  (cap.head[0].weight, cap.head[0].bias)))
        self._graphs: dict[tuple, GraphedCall] = {}

    def _features(self, x: torch.Tensor, tx=None):
        """GeoCLIP E at projected ``x`` (B, 2); with tangents ``tx`` also (dE east, dE north)."""
        B = x.shape[0]
        ind = None
        if tx is not None:
            ind = torch.zeros(3 * B, 1, device=x.device, dtype=x.dtype)
            ind[:B] = 1.0  # biases act on the primal rows only
        out = None
        for b, hidden, (Wh, bh) in self.caps:
            v = 2 * np.pi * x @ b.T  # as geoclip's gaussian_encoding
            c, s = torch.cos(v), torch.sin(v)
            H = torch.cat((c, s), dim=-1)
            if tx is not None:  # rows: [primal; east; north]
                tv = 2 * np.pi * torch.cat(tx) @ b.T
                c2, s2 = c.repeat(2, 1), s.repeat(2, 1)
                H = torch.cat((H, torch.cat((-s2 * tv, c2 * tv), dim=-1)))
            for W, bias in hidden:
                H = F.linear(H, W)
                H = H + (bias if ind is None else ind * bias)
                mask = (H[:B] > 0).to(H.dtype)  # ReLU; tangents gated by the primal
                H = H * (mask if ind is None else mask.repeat(3, 1))
            H = F.linear(H, Wh)
            H = H + (bh if ind is None else ind * bh)
            out = H if out is None else out + H
        if tx is None:
            return out
        return out[:B], out[B:2 * B], out[2 * B:]

    def _E(self, p: torch.Tensor) -> torch.Tensor:
        if self.caps is None:
            return self.encoder(unit_to_latlon(p)).float()
        return self._features(_equal_earth(unit_to_latlon(p))[0])

    def _E_and_J(self, p: torch.Tensor):
        """E(p) and its derivatives per km east / north, each (B, D)."""
        if self.caps is None:  # one jvp over [p; p] with tangents [east; north]
            B = p.shape[0]
            east, north = _frame(p)
            e2, j2 = torch.func.jvp(lambda q: self.encoder(unit_to_latlon(q)).float(),
                                    (torch.cat((p, p)),), (torch.cat((east, north)) / EARTH_RADIUS_KM,))
            return e2[:B], j2[:B], j2[B:]
        x, (te, tn) = _equal_earth(unit_to_latlon(p), with_tangents=True)
        # near a pole exp_map steps in a fallback frame: express the geographic tangents in it
        east, north = _frame(p)
        up = torch.zeros_like(p)
        up[:, 2] = 1.0
        e_geo = F.normalize(torch.linalg.cross(up, p, dim=-1), dim=-1)
        n_geo = torch.linalg.cross(p, e_geo, dim=-1)
        cap = (p[:, 2].abs() > 1.0 - 1e-6)[:, None]
        dot = lambda a, b: (a * b).sum(-1, keepdim=True)  # noqa: E731
        te, tn = (torch.where(cap, te * dot(east, e_geo) + tn * dot(east, n_geo), te),
                  torch.where(cap, te * dot(north, e_geo) + tn * dot(north, n_geo), tn))
        return self._features(x, (te, tn))

    def _core(self, p: torch.Tensor, z: torch.Tensor, steps: int) -> torch.Tensor:
        """(steps, B, 3): p after every step."""
        lam = torch.full((p.shape[0],), self.lam0, device=p.device)
        traj = []
        for _ in range(steps):
            e, je, jn = self._E_and_J(p)
            r = z - e
            # (J^T J + lam diag J^T J) d = J^T r, solved in closed form
            a, b, d = (je * je).sum(-1).double(), (je * jn).sum(-1).double(), (jn * jn).sum(-1).double()
            g1, g2 = (je * r).sum(-1).double(), (jn * r).sum(-1).double()
            l64 = lam.double()
            a11 = a * (1 + l64) + 1e-12
            a22 = d * (1 + l64) + 1e-12
            det = a11 * a22 - b * b
            de = ((a22 * g1 - b * g2) / det).float()
            dn = ((a11 * g2 - b * g1) / det).float()
            p_new = exp_map_nosync(p, de[:, None], dn[:, None])
            ok = (z - self._E(p_new)).norm(dim=-1) < r.norm(dim=-1)  # accept iff objective drops
            p = torch.where(ok[:, None], p_new, p)
            lam = torch.where(ok, lam / self.shrink, lam * self.grow)
            traj.append(p)
        return torch.stack(traj)

    @torch.no_grad()
    def refine(self, p: torch.Tensor, z_raw: torch.Tensor, *, steps: int | None = None,
               return_all: bool = False):
        steps = self.steps if steps is None else steps
        if steps <= 0:
            return [] if return_all else p
        z = z_raw.float().to(p.device)
        if self.cuda_graph and self.caps is not None and p.is_cuda:
            key = (p.shape[0], steps)
            if key not in self._graphs:
                if len(self._graphs) >= MAX_GRAPHS:
                    self._graphs.pop(next(iter(self._graphs)))  # oldest
                self._graphs[key] = GraphedCall(lambda q, y: self._core(q, y, steps), p, z)
            traj = self._graphs[key](p, z).clone()
        else:
            with eager_geoclip_rff():  # only for custom encoders using GeoCLIP's TorchScript RFF under jvp
                traj = self._core(p, z, steps)
        return list(traj) if return_all else traj[-1]
