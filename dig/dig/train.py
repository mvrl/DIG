"""DIG training"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from time import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from ..data import BlockBatchSampler, LatentDataset
from ..geometry import geodesic_km, geoscore, latlon_to_unit
from .flow import RectifiedFlow
from .latents import LatentStandardizer
from .net import GeoAdaLNMLP
from .schedulers import build_scheduler


def setup_distributed(debug_cpu: bool = False):
    """Single process or torchrun. ``debug_cpu`` runs one process on the CPU (tests / dry runs
    only; fp32, no DDP)."""
    if debug_cpu:
        return 0, 1, torch.device("cpu")
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, torch.device("cuda", local)


@torch.no_grad()
def update_ema(ema_model, model, decay: float) -> None:
    ema_p = dict(ema_model.named_parameters())
    for name, p in model.named_parameters():
        ema_p[name].mul_(decay).add_(p.detach(), alpha=1 - decay)


def warmup_cosine_lr(step: int, base_lr: float, warmup: int, total_steps: int, min_lr_ratio: float = 0.0) -> float:
    """Linear warmup, then cosine decay to ``min_lr_ratio * base_lr`` at ``total_steps``."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    cos = 0.5 * (1.0 + np.cos(np.pi * min(1.0, prog)))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)


def infinite(loader, sampler):
    """Endless stream over the loader, reshuffling each pass (``set_epoch`` for DDP samplers)."""
    ep = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(ep)
        yield from loader
        ep += 1


def split_holdout(index: np.ndarray, fraction: float, seed: int):
    """Random held-out subset of dataset positions -> (train_positions, holdout_positions)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(index))
    n_hold = int(round(fraction * len(index)))
    return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])


def train(cfg: dict, precision: str = "bf16", resume: str | None = None) -> None:
    debug_cpu = str(cfg.get("training", {}).get("device", "cuda")) == "cpu"
    if not debug_cpu and not torch.cuda.is_available():
        raise RuntimeError("DIG training requires a GPU (set training.device: cpu only for tiny dry runs)")
    if debug_cpu and "RANK" in os.environ:
        raise RuntimeError("training.device: cpu is a single-process dry-run path; do not launch it with torchrun")
    from ..encoders import build_encoder
    encoder_cpu = build_encoder(cfg["data"]["encoder"], "cpu")  # reused for the alignment check below
    rank, world, device = setup_distributed(debug_cpu)
    if debug_cpu:
        precision = "fp32"
    if precision not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 (released) or fp32")
    torch.manual_seed(int(cfg.get("training", {}).get("seed", 0)) + rank)
    net_cfg, sch_cfg = dict(cfg["network"]), dict(cfg["scheduler"])
    data_cfg, train_cfg, eval_cfg = dict(cfg["data"]), dict(cfg["training"]), dict(cfg.get("eval") or {})
    objective = dict(cfg.get("objective") or {})

    # ---- data
    ds = LatentDataset(root=data_cfg["root"], split=data_cfg.get("split", "train"),
                       encoder=data_cfg["encoder"], features=data_cfg.get("features", ["streetclip", "dinov3"]),
                       subset=data_cfg.get("subset"))
    if rank == 0:
        ds.check_alignment(encoder_cpu)
    del encoder_cpu
    assert ds.feat_dim == int(net_cfg["cond_dim"]), f"features give {ds.feat_dim} dims, network cond_dim is {net_cfg['cond_dim']}"
    assert ds.latent_dim == int(net_cfg["input_dim"]), f"latent dim {ds.latent_dim} != network input_dim {net_cfg['input_dim']}"
    std = LatentStandardizer.from_file(data_cfg["latent_stats"]).to(device)
    assert std.dim == ds.latent_dim

    holdout = None
    hold_frac = float(eval_cfg.get("holdout_fraction", 0.0) or 0.0)
    if hold_frac > 0:
        hold_seed = int(eval_cfg.get("holdout_seed", 42))
        tr_pos, ho_pos = split_holdout(ds.index, hold_frac, hold_seed)
        holdout_rows = ds.index[ho_pos]
        ds.index = ds.index[tr_pos]  # before any sampler is built, so lengths are consistent on every rank
        n_eval = eval_cfg.get("num_samples")
        if n_eval and int(n_eval) < len(holdout_rows):
            # a RANDOM subset: manifests are often sorted by geography or photo id, so the first
            # rows would be one region
            pick = np.random.default_rng(hold_seed + 1).choice(len(holdout_rows), int(n_eval), replace=False)
            holdout_rows = np.sort(holdout_rows[pick])
        holdout = LatentDataset(root=data_cfg["root"], split=data_cfg.get("split", "train"), encoder=data_cfg["encoder"],
                                features=data_cfg.get("features", ["streetclip", "dinov3"]), row_indices=holdout_rows)
        if rank == 0:
            print(f"[eval] holdout: {len(ho_pos):,} rows held out of training ({hold_frac:.0%} of the split, "
                  f"seed {hold_seed}); evaluating on a random {len(holdout):,} of them; {len(ds):,} rows train")

    bs = int(train_cfg.get("batch_size", 1024))
    per_rank = bs // world
    block = int(train_cfg.get("block_rows", 0))
    workers = int(train_cfg.get("num_workers", 16))
    if block:
        sampler = BlockBatchSampler(len(ds), per_rank, block, seed=int(train_cfg.get("seed", 0)), rank=rank, world=world)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=workers, pin_memory=not debug_cpu,
                            persistent_workers=workers > 0,
                            prefetch_factor=int(train_cfg.get("prefetch_factor", 4)) if workers > 0 else None)
        if rank == 0:
            print(f"[data] block sampler: {per_rank // block} runs x {block} consecutive rows per batch")
    else:
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if world > 1 else None
        loader = DataLoader(ds, batch_size=per_rank, shuffle=(sampler is None), sampler=sampler, num_workers=workers,
                            pin_memory=not debug_cpu, drop_last=True, persistent_workers=workers > 0)

    # ---- rank-0-only setup that may download weights
    lae = None
    if rank == 0 and holdout is not None:
        from ..lae import LAE
        lae = LAE(data_cfg["encoder"], eval_cfg["lae_checkpoint"], lm_steps=eval_cfg.get("lm_steps"), device=device,
                  fast=False)  # same (original) path as the holdout sampler
    if world > 1:
        dist.barrier()

    # ---- model
    model = GeoAdaLNMLP(**net_cfg).to(device)
    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    flow = RectifiedFlow(build_scheduler(sch_cfg), repa_weight=float(objective.get("repa_weight", 0.5)),
                         repa_cosine_weight=float(objective.get("repa_cosine_weight", 0.5)))
    ddp = DDP(model, device_ids=[device.index]) if world > 1 else model

    opt_cfg = train_cfg.get("optimizer", {})
    base_lr = float(opt_cfg.get("lr", 8e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=tuple(opt_cfg.get("betas", (0.9, 0.999))),
                            weight_decay=float(opt_cfg.get("weight_decay", 0.05)))
    total_steps = int(train_cfg.get("total_steps", 1_000_000))
    warmup = int(train_cfg.get("warmup_steps", 1000))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.9999))
    clip_grad = train_cfg.get("clip_grad", 1.0)  # default 1.0; null / 0 disables clipping
    clip_grad = float(clip_grad) if clip_grad else 0.0
    log_interval = int(train_cfg.get("log_interval", 100))
    ckpt_every = int(train_cfg.get("ckpt_every", 25_000))
    eval_every = int(eval_cfg.get("every_steps", 25_000))
    out_dir = Path(train_cfg["output_dir"])
    ckpt_dir = out_dir / "checkpoints"
    autocast_kw = dict(dtype=torch.bfloat16, enabled=precision == "bf16")

    start_step = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if "opt" not in ck:
            raise SystemExit(f"{resume} has no optimizer state (EMA-only file); resume from checkpoints/latest.pt")
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        if rank == 0:
            print(f"[resume] {resume} at step {start_step}")

    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        n_par = sum(p.numel() for p in model.parameters())
        print(f"[model] GeoAdaLNMLP {n_par/1e6:.1f}M params | {len(ds):,} rows, bs={bs} ({per_rank}/rank x {world}), "
              f"{total_steps:,} steps (~{total_steps*bs/len(ds):.1f} epochs) | repa_weight={flow.repa_weight}")

    stream = infinite(loader, sampler)
    run_loss, t0, seen = 0.0, time(), 0
    for step in range(start_step, total_steps):
        feats, z_raw, _ = next(stream)
        feats = feats.to(device, non_blocking=True)
        z = std.normalize(z_raw.to(device, non_blocking=True))
        lr = warmup_cosine_lr(step, base_lr, warmup, total_steps, min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device.type, **autocast_kw):
            loss = flow.training_loss(ddp, z, feats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        opt.step()
        update_ema(ema, model, ema_decay)

        run_loss += loss.item(); seen += 1
        if rank == 0 and (step + 1) % log_interval == 0:
            sps = seen / (time() - t0)
            print(f"step {step+1}/{total_steps} loss={run_loss/seen:.4f} lr={lr:.2e} {sps:.1f} it/s ({sps*bs:.0f} samp/s)", flush=True)
            run_loss, t0, seen = 0.0, time(), 0

        if rank == 0 and (step + 1) % ckpt_every == 0:
            full = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step + 1, "config": cfg}
            tmp = ckpt_dir / "latest.pt.tmp"
            torch.save(full, tmp); tmp.rename(ckpt_dir / "latest.pt")  # atomic: a kill mid-save never leaves a torn file
            tmp = ckpt_dir / f"step{step+1:08d}.pt.tmp"
            torch.save({"ema": full["ema"], "step": step + 1, "config": cfg}, tmp)
            tmp.rename(ckpt_dir / f"step{step+1:08d}.pt")
            keep_last = train_cfg.get("keep_last_ckpts")
            if keep_last:
                keep_every = int(train_cfg.get("keep_every_steps", 0))
                for p in sorted(ckpt_dir.glob("step*.pt"))[:-int(keep_last)]:
                    s = int(p.stem[4:])
                    if not (keep_every and s % keep_every == 0):
                        p.unlink()

        if lae is not None and (step + 1) % eval_every == 0:
            m = evaluate_holdout(ema, flow, std, holdout, lae, device, num_steps=int(eval_cfg.get("num_steps", 50)),
                                 guidance_scale=float(eval_cfg.get("guidance_scale", 3.0)))
            print(f"[eval step {step+1} holdout] " + "  ".join(f"{k}={v:.1f}" for k, v in m.items()), flush=True)

    if world > 1:
        dist.destroy_process_group()


@torch.no_grad()
def evaluate_holdout(ema, flow, std, ds, lae, device, num_steps: int = 50, guidance_scale: float = 3.0,
                     batch: int = 512) -> dict:
    """Sample one latent per held-out image, decode with the LAE, report distance metrics."""
    ema.eval()
    preds, trues = [], []
    for i in range(0, len(ds), batch):
        items = [ds[j] for j in range(i, min(i + batch, len(ds)))]
        feats = torch.stack([it[0] for it in items]).to(device)
        ll = torch.stack([it[2] for it in items]).to(device)
        z = flow.sample(ema, (feats.shape[0], std.dim), feats, device, num_steps=num_steps, guidance_scale=guidance_scale)
        preds.append(lae.decode(std.denormalize(z)))
        trues.append(latlon_to_unit(ll))
    d = geodesic_km(torch.cat(preds), torch.cat(trues)).cpu()
    out = {"geoscore": geoscore(d).mean().item(), "mean_km": d.mean().item(), "median_km": d.median().item()}
    out.update({f"acc@{t:g}km": (d < t).float().mean().item() * 100 for t in (1, 25, 200, 750, 2500)})
    return out
