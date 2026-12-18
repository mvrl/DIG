"""
DIG: rectified flow over a location encoder's embedding space, conditioned on image features.
"""

from __future__ import annotations

import torch

from .fast_sampler import FastCFGEuler
from .flow import RectifiedFlow
from .latents import LatentStandardizer
from .net import GeoAdaLNMLP
from .schedulers import SigmoidScheduler, build_scheduler

RELEASED_FEATURES = ["streetclip", "dinov3"]
RELEASED_SAMPLER = {"num_steps": 50, "guidance_scale": 3.0}


class DIGModel:
    """Denoiser + schedule + flow + standardizer for one (encoder, dataset) pair."""

    def __init__(self, net: GeoAdaLNMLP, scheduler: SigmoidScheduler, standardizer: LatentStandardizer,
                 encoder: str, dataset: str | None = None, features: list[str] | None = None,
                 sampler: dict | None = None, step: int | None = None, repa_weight: float = 0.5):
        if standardizer.dim != net.input_dim:
            raise ValueError(f"latent stats dim {standardizer.dim} != net input_dim {net.input_dim}")
        self.net = net
        self.scheduler = scheduler
        self.flow = RectifiedFlow(scheduler, repa_weight=repa_weight)
        self.standardizer = standardizer
        self.encoder = encoder
        self.dataset = dataset
        self.features = list(features or RELEASED_FEATURES)
        self.sampler = dict(RELEASED_SAMPLER, **(sampler or {}))
        self.step = step
        self._fast: tuple | None = None  # (key, FastCFGEuler); rebuilt when settings, net, weights or device change

    # ---- properties ------------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.net.final_linear.weight.device

    @property
    def latent_dim(self) -> int:
        return self.net.input_dim

    @property
    def cond_dim(self) -> int:
        return self.net.cond_mapper.in_features

    def to(self, device) -> "DIGModel":
        self.net.to(device)
        self.standardizer.to(device)
        self._fast = None
        return self

    def eval(self) -> "DIGModel":
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        return self

    # ---- inference -------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, cond: torch.Tensor, num_samples: int = 1, num_steps: int | None = None,
                 guidance_scale: float | None = None, generator: torch.Generator | None = None,
                 batch: int = 1024, trace: list | None = None, fast: bool = True,
                 cuda_graph: bool = False) -> torch.Tensor:
        """Image features ``(N, cond_dim)`` -> RAW (de-standardized) latents ``(N, K, D)``.

        ``K = num_samples`` independent draws per image; sample ``k`` of image ``i`` is
        ``out[i, k]``. Defaults are the released inference settings (50 Euler steps, guidance
        scale 3). ``fast``: ``FastCFGEuler`` (default) or the original sampler (always used with
        ``trace``). ``cuda_graph``: CUDA-graph the fast sampler, one graph per batch size (first call
        per size captures).
        """
        num_steps = self.sampler["num_steps"] if num_steps is None else int(num_steps)
        guidance_scale = self.sampler["guidance_scale"] if guidance_scale is None else float(guidance_scale)
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(f"cond has {cond.shape[-1]} dims, model expects {self.cond_dim} "
                             f"({' + '.join(self.features)})")
        n_total, K, D = cond.shape[0], int(num_samples), self.latent_dim
        if trace is not None and n_total > batch:
            raise ValueError("trace= records one trajectory set; call with at most `batch` images")
        # all initial noise at once (N*K*D float32 on the device; e.g. 210k images x K=16 x 512 = 6.9 GB:
        # call in slices of images if that does not fit)
        x0 = torch.randn(n_total * K, D, device=self.device, generator=generator)
        fs = None
        if fast and trace is None:
            key = (num_steps, guidance_scale, id(self.net), self.device,
                   tuple(p._version for p in self.net.parameters()))  # in-place weight edits bump _version
            if self._fast is None or self._fast[0] != key:
                self._fast = (key, FastCFGEuler(self.net, self.flow, num_steps, guidance_scale))
            fs = self._fast[1]
        outs = []
        for i in range(0, n_total, batch):
            c = cond[i : i + batch].to(self.device).float()
            n = c.shape[0]
            cc = c.repeat_interleave(K, dim=0)  # rows = K consecutive samples per image
            if fs is not None:
                z = fs.sample(cc, x0[i * K : (i + n) * K], graph=cuda_graph)
            else:
                z = self.flow.sample(self.net, (n * K, D), cc, self.device, num_steps=num_steps,
                                     guidance_scale=guidance_scale, x0=x0[i * K : (i + n) * K], trace=trace)
            outs.append(self.standardizer.denormalize(z).reshape(n, K, D))
        return torch.cat(outs, dim=0)

    # ---- checkpoint I/O ----------------------------------------------------------------------
    def save(self, path, state_dict: dict | None = None) -> None:
        sd = state_dict if state_dict is not None else self.net.state_dict()
        torch.save({
            "kind": "dig", "encoder": self.encoder, "dataset": self.dataset, "features": self.features,
            "arch": dict(self.net.arch), "scheduler": self.scheduler.config(),
            "latent_stats": {"mean": self.standardizer.mean.flatten().cpu(),
                             "var": self.standardizer.var.flatten().cpu()},
            "sampler": dict(self.sampler), "repa_weight": self.flow.repa_weight,
            "state_dict": {k: v.detach().cpu() for k, v in sd.items()}, "step": self.step,
        }, path)


def load_dig(path, device: str | torch.device = "cpu") -> DIGModel:
    """Load a released DIG checkpoint (eval mode, frozen)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("kind") != "dig":
        raise ValueError(f"{path} is not a DIG checkpoint (kind={ck.get('kind')!r})")
    net = GeoAdaLNMLP(**ck["arch"])
    net.load_state_dict(ck["state_dict"], strict=True)
    model = DIGModel(net, build_scheduler(ck["scheduler"]),
                     LatentStandardizer(ck["latent_stats"]["mean"], ck["latent_stats"]["var"]),
                     encoder=ck["encoder"], dataset=ck.get("dataset"), features=ck.get("features"),
                     sampler=ck.get("sampler"), step=ck.get("step"), repa_weight=ck.get("repa_weight", 0.5))
    return model.to(device).eval()


__all__ = ["DIGModel", "load_dig", "GeoAdaLNMLP", "RectifiedFlow", "FastCFGEuler", "LatentStandardizer",
           "SigmoidScheduler", "build_scheduler", "RELEASED_FEATURES", "RELEASED_SAMPLER"]
