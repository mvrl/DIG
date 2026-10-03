"""LAE decoder training"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..encoders import LocationEncoder, build_encoder
from ..geometry import geodesic_km, latlon_to_unit, unit_to_latlon
from .decoder import LAEDecoder
from .land import load_land_mask, sample_uniform_land


@dataclass
class LAETrainConfig:
    encoder: str = "geoclip"
    out: str = "outputs/lae_geoclip"
    dim: int = 768
    depth: int = 8
    expansion: int = 4
    batch: int = 4096
    total_steps: int = 100_000
    lr: float = 3e-4
    lr_schedule: str = "constant"  # "constant" or "cosine"
    warmup_steps: int = 1000
    weight_decay: float = 0.0
    clip_grad: float = 1.0
    ema_decay: float = 0.999
    land_mask: str | None = None
    eval_every: int = 10_000
    eval_n: int = 1_000_000  # 0 disables the held-out eval
    eval_seed: int = 999_983
    ckpt_every: int = 100_000
    log_interval: int = 200
    seed: int = 0
    resume: str | None = None
    device: str = "cuda"


@torch.no_grad()
def evaluate_on_coords(model: LAEDecoder, encoder: LocationEncoder, ll: torch.Tensor,
                       batch: int = 16384) -> dict:
    """Geodesic error of D(E(p)) on fixed coordinates"""
    was_training = model.training
    model.eval()
    true_xyz = latlon_to_unit(ll)
    dists, cosines = [], []
    for i in range(0, ll.shape[0], batch):
        z = encoder(ll[i : i + batch]).float()
        pred = model(z)
        dists.append(geodesic_km(pred, true_xyz[i : i + batch]))
        e_pred = encoder(unit_to_latlon(pred)).float()
        cosines.append(F.cosine_similarity(e_pred, z, dim=-1))
    d, c = torch.cat(dists), torch.cat(cosines)
    if was_training:
        model.train()
    return {
        "mean_km": float(d.mean()), "median_km": float(d.median()), "p90_km": float(d.quantile(0.9)),
        **{f"acc@{t:g}km": float((d < t).float().mean() * 100) for t in (0.1, 1, 25, 200, 750, 2500)},
        "reenc_cos_median": float(c.median()),
    }


def format_metrics(m: dict) -> str:
    return (f"median={m['median_km']:9.3f} km  mean={m['mean_km']:9.2f}  p90={m['p90_km']:9.2f} | "
            f"@0.1km={m['acc@0.1km']:5.2f}% @1km={m['acc@1km']:5.2f}% @25km={m['acc@25km']:6.2f}% "
            f"@200km={m['acc@200km']:6.2f}% | reenc cos med={m['reenc_cos_median']:.4f}")


def lr_at(step: int, cfg: LAETrainConfig) -> float:
    warm = min(1.0, step / max(1, cfg.warmup_steps))
    if cfg.lr_schedule == "constant":
        return cfg.lr * warm
    if cfg.lr_schedule == "cosine":
        return cfg.lr * warm * 0.5 * (1 + math.cos(math.pi * min(1.0, step / cfg.total_steps)))
    raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available; pass --device cpu explicitly "
                           "if a CPU run is intended")
    return torch.device(requested)


def train(cfg: LAETrainConfig) -> Path:
    dev = resolve_device(cfg.device)
    out_dir = Path(cfg.out)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)  # before the encoder: see module docstring
    encoder = build_encoder(cfg.encoder, dev)
    model = LAEDecoder(input_dim=encoder.dim, dim=cfg.dim, depth=cfg.depth, expansion=cfg.expansion).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[lae] {encoder.name} ({encoder.dim}-d) -> S^2 | dim={cfg.dim} depth={cfg.depth} | {n_par/1e6:.2f}M params")
    print(f"[lae] batch={cfg.batch} steps={cfg.total_steps} ({cfg.batch*cfg.total_steps/1e9:.2f}B coordinates) "
          f"lr={cfg.lr} ({cfg.lr_schedule}) ema={cfg.ema_decay}")

    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    mask = load_land_mask(cfg.land_mask, dev)
    print(f"[lae] land mask {tuple(mask.shape)}, land fraction {mask.float().mean():.3f}")

    g_train = torch.Generator(device=dev).manual_seed(cfg.seed + 1)
    ll_eval = None
    if cfg.eval_n > 0:
        g_eval = torch.Generator(device=dev).manual_seed(cfg.eval_seed)
        ll_eval = sample_uniform_land(cfg.eval_n, mask, dev, g_eval)
        print(f"[lae] held-out eval: {cfg.eval_n:,} uniform-land coordinates, seed {cfg.eval_seed}")

    hist, start_step = [], 1
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema = {k: v.clone().to(dev) for k, v in ck["ema"].items()}
        opt.load_state_dict(ck["opt"])
        g_train.set_state(ck["g_train_state"].cpu() if dev.type == "cpu" else ck["g_train_state"])
        start_step = int(ck["step"]) + 1
        hp = out_dir / "eval_history.json"
        if hp.exists():
            hist = [h for h in json.loads(hp.read_text()) if h["step"] <= ck["step"]]
        print(f"[lae] resumed {cfg.resume} at step {start_step} (target {cfg.total_steps})")
        del ck

    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    t0, running = time.time(), 0.0
    for step in range(start_step, cfg.total_steps + 1):
        lr = lr_at(step, cfg)
        for gp in opt.param_groups:
            gp["lr"] = lr

        ll = sample_uniform_land(cfg.batch, mask, dev, g_train)
        with torch.no_grad():
            z = encoder(ll).float()
        pred = model(z)
        loss = geodesic_km(pred, latlon_to_unit(ll)).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
        opt.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].mul_(cfg.ema_decay).add_(v.detach(), alpha=1 - cfg.ema_decay)

        running += loss.item()
        if step % cfg.log_interval == 0:
            sps = (step - start_step + 1) / (time.time() - t0)
            print(f"[{step}/{cfg.total_steps}] loss={running/cfg.log_interval:9.3f} km  lr={lr:.2e}  {sps:.1f} it/s", flush=True)
            running = 0.0

        if ll_eval is not None and (step % cfg.eval_every == 0 or step == cfg.total_steps):
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            m = evaluate_on_coords(model, encoder, ll_eval)
            model.load_state_dict(bak)
            print(f"\n[eval step {step}] {step*cfg.batch/1e9:.2f}B coords (EMA weights)\n    {format_metrics(m)}\n", flush=True)
            hist.append({"step": step, "coords_seen": step * cfg.batch, "metrics": m})
            (out_dir / "eval_history.json").write_text(json.dumps(hist, indent=2))

        if step % cfg.ckpt_every == 0 or step == cfg.total_steps:
            torch.save({"step": step, "model": model.state_dict(), "ema": ema, "opt": opt.state_dict(),
                        "g_train_state": g_train.get_state(), "config": asdict(cfg),
                        "encoder": encoder.name, "latent_dim": encoder.dim,
                        "arch": model.arch, "coords_seen": step * cfg.batch},
                       out_dir / "checkpoints" / f"step{step:08d}.pt")
    print(f"[lae] done -> {out_dir}")
    return out_dir
