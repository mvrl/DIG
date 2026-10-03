"""
Sigmoid noise schedule for DIG
Source: github.com/nicolas-dufour/plonk. ``plonk/models/schedulers.py::SigmoidScheduler`` (MIT).
"""

from __future__ import annotations

import torch


class SigmoidScheduler:
    def __init__(self, start: float = -3, end: float = 3, tau: float = 1.0, clip_min: float = 1e-9):
        self.start, self.end, self.tau, self.clip_min = start, end, tau, clip_min
        self.v_start = torch.sigmoid(torch.tensor(self.start / self.tau))
        self.v_end = torch.sigmoid(torch.tensor(self.end / self.tau))

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        out = (
            -torch.sigmoid((t * (self.end - self.start) + self.start) / self.tau)
            + self.v_end
        ) / (self.v_end - self.v_start)
        return torch.clamp(out, min=self.clip_min, max=1.0)

    def config(self) -> dict:
        return {"kind": "sigmoid", "start": self.start, "end": self.end, "tau": self.tau}


def build_scheduler(cfg: dict | None) -> SigmoidScheduler:
    """Construct the scheduler from ``{"kind": "sigmoid", "start", "end", "tau"}``."""
    cfg = dict(cfg or {})
    kind = str(cfg.pop("kind", "sigmoid")).lower()
    if kind != "sigmoid":
        raise ValueError(f"unknown scheduler kind {kind!r}; the release supports 'sigmoid' only")
    allowed = {"start", "end", "tau", "clip_min"}
    return SigmoidScheduler(**{k: v for k, v in cfg.items() if k in allowed})
