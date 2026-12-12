"""Distributed VIDEO-LeJEPA pre-training entry point."""

from __future__ import annotations

import csv
import logging
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from app.pretrain_audio_lejepa.train import (
    _append_csv,
    _lrs,
    _reduce,
    _schedule,
    _trim_history,
)
from datasets.video_lejepa import make_video_lejepa_dataset
from models.video_lejepa import (
    LeJEPALoss,
    ModelEMA,
    build_video_lejepa,
    load_vjepa_encoder,
)
from models.video_lejepa.loss import RankMeBuffer
from utils.train_common import atomic_torch_save, dist_state as _state, unwrap_model as _unwrap

LOGGER = logging.getLogger(__name__)


def _optimizer(model, cfg):
    buckets = {name: [] for name in (
        "pretrained_decay", "pretrained_no_decay", "new_decay", "new_no_decay"
    )}
    lr_new = float(cfg.get("lr_new", cfg.get("lr", 1.5e-4)))
    lr_pretrained = float(cfg.get("lr_pretrained", lr_new))
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_cls = name == "encoder.cls_token" or name.endswith(".cls_token")
        pretrained = name.startswith("encoder.") and not is_cls
        no_decay = (
            parameter.ndim <= 1
            or "norm" in name.lower()
            or name.endswith("bias")
            or is_cls
        )
        buckets[f"{'pretrained' if pretrained else 'new'}_{'no_decay' if no_decay else 'decay'}"].append(parameter)
    groups = []
    for name, parameters in buckets.items():
        if not parameters:
            continue
        base_lr = lr_pretrained if name.startswith("pretrained") else lr_new
        groups.append({
            "params": parameters,
            "base_lr": base_lr,
            "lr": base_lr,
            "weight_decay": 0.0 if name.endswith("no_decay") else float(cfg.get("weight_decay", 0.04)),
            "group_name": name,
        })
    return torch.optim.AdamW(groups, betas=tuple(cfg.get("betas", (0.9, 0.95))), eps=float(cfg.get("eps", 1e-8)))


def _write_curve(history_path, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with history_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return
        figure, axis = plt.subplots(figsize=(8, 5))
        for key in ("loss", "invariance_loss", "sigreg_loss"):
            axis.plot([int(row["step"]) for row in rows], [float(row[key]) for row in rows], label=key)
        axis.set(xlabel="optimizer step", ylabel="loss", title="VIDEO-LeJEPA training")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
    except Exception as error:
        LOGGER.warning("could not write VIDEO-LeJEPA curve: %s", error)


def save_checkpoint(path, model, optimizer, scaler, ema, step, epoch, args):
    raw = _unwrap(model)
    ema_state = ema.state_dict() if ema is not None else None
    state = {
        "schema": "favor.video_lejepa.v1",
        "model": raw.state_dict(),
        "encoder": raw.encoder.state_dict(),
        "projector": raw.projector.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema_state,
        "state_dict_ema": ema_state["shadow"] if ema_state is not None else None,
        "step": int(step),
        "epoch": int(epoch),
        "args": args,
    }
    atomic_torch_save(state, path)


def load_checkpoint(path, model, optimizer=None, scaler=None, ema=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema") != "favor.video_lejepa.v1":
        raise ValueError(f"Not a VIDEO-LeJEPA checkpoint: {path}")
    _unwrap(model).load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if ema is not None and checkpoint.get("ema") is not None:
        ema.load_state_dict(checkpoint["ema"])
    return checkpoint


def main(args):
    distributed, rank, world_size = _state()
    is_main = rank == 0
    meta = args.get("meta", {})
    data_cfg = dict(args["data"])
    model_cfg = dict(args["model"])
    opt_cfg = args["optimization"]
    loss_cfg = args.get("loss", {}).get("sigreg", {})
    ema_cfg = args.get("ema", {})
    seed = int(meta.get("seed", 0)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    folder = Path(args["folder"])
    history_path = folder / "logs" / "history.csv"
    latest_path = folder / "latest.pt"
    if is_main:
        (folder / "logs").mkdir(parents=True, exist_ok=True)

    num_frames = int(data_cfg.get("num_frames", (data_cfg.get("dataset_fpcs") or [16])[0]))
    model_cfg.setdefault("num_frames", num_frames)
    model_cfg.setdefault("global_size", data_cfg.get("global_size", data_cfg.get("crop_size", 224)))
    if int(model_cfg.get("tubelet_size", 1)) != 1:
        raise ValueError("VIDEO-LeJEPA benchmark requires model.tubelet_size=1")
    init_cfg = model_cfg.get("init", {})
    init_mode = init_cfg.get("mode", "vjepa_checkpoint")
    if init_mode not in {"vjepa_checkpoint", "scratch"}:
        raise ValueError(f"model.init.mode must be vjepa_checkpoint or scratch, got {init_mode!r}")

    resume_path = meta.get("read_checkpoint")
    if not resume_path and meta.get("auto_resume", True) and latest_path.exists():
        resume_path = latest_path
    model = build_video_lejepa(model_cfg)
    if not resume_path and init_mode == "vjepa_checkpoint" and (not distributed or is_main):
        load_vjepa_encoder(
            model.encoder,
            init_cfg.get("checkpoint", "CKPT/vjepa2/vitl.pt"),
            init_cfg.get("min_load_ratio", 0.90),
        )
    model.to(device)
    if distributed:
        if device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[0] if device.type == "cuda" else None)
    raw = _unwrap(model)
    optimizer = _optimizer(raw, opt_cfg)
    dtype_name = str(meta.get("dtype", "bfloat16")).lower()
    amp_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    mixed = device.type == "cuda" and dtype_name in {"bfloat16", "float16"}
    scaler = torch.amp.GradScaler("cuda", enabled=mixed and dtype_name == "float16")
    # Initialize EMA after DDP broadcasts rank-0 pretrained weights so all ranks match.
    ema = ModelEMA(
        raw,
        decay=float(ema_cfg.get("decay", 0.9999)),
        update_every=int(ema_cfg.get("update_every", 32)),
        device=ema_cfg.get("device", device),
    ) if ema_cfg.get("enabled", True) else None
    criterion = LeJEPALoss(
        sigreg_weight=loss_cfg.get("weight", 0.02),
        knots=loss_cfg.get("knots", 17),
        num_proj=loss_cfg.get("num_proj", 1024),
        normalize_by_n=loss_cfg.get("normalize_by_n", False),
    ).to(device)

    step = epoch = 0
    if resume_path:
        checkpoint = load_checkpoint(resume_path, raw, optimizer, scaler, ema)
        step = int(checkpoint.get("step", checkpoint.get("global_step", 0)))
        epoch = int(checkpoint.get("epoch", 0))
        if is_main:
            _trim_history(history_path, step)
        LOGGER.info("resumed VIDEO-LeJEPA from %s at step=%d", resume_path, step)
    elif is_main:
        save_checkpoint(folder / "init.pt", model, optimizer, scaler, ema, 0, 0, args)

    _, loader, sampler = make_video_lejepa_dataset(data_cfg, rank=rank, world_size=world_size, seed=seed)
    if not len(loader):
        raise ValueError("VIDEO-LeJEPA DataLoader is empty; reduce data.batch_size")
    total_steps = int(opt_cfg["total_steps"])
    accumulation = max(1, int(opt_cfg.get("grad_accum_steps", 1)))
    log_every = max(1, int(meta.get("log_every_steps", 50)))
    save_every = int(meta.get("save_every_steps", 5000))
    if total_steps < 1:
        raise ValueError("optimization.total_steps must be at least 1")
    if save_every < 0:
        raise ValueError("meta.save_every_steps must be non-negative")

    criterion.train()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    last_saved_step = -1
    rankme_buf = RankMeBuffer(max_samples=256)
    started = time.perf_counter()
    samples_since_log = 0

    while step < total_steps:
        sampler.set_epoch(epoch)
        for batch in loader:
            global_video = batch["global_video"].to(device, non_blocking=True)
            local_video = batch["local_video"].to(device, non_blocking=True)
            samples_since_log += int(global_video.shape[0])
            should_step = (micro_step + 1) % accumulation == 0
            sync = nullcontext() if should_step or not hasattr(model, "no_sync") else model.no_sync()
            with sync:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=mixed):
                    embeddings = model(global_video, local_video)
                with torch.autocast(device_type=device.type, enabled=False):
                    losses = criterion(embeddings.float())
                    scaled_loss = losses["loss"] / accumulation
                scaler.scale(scaled_loss).backward()
            micro_step += 1
            if not should_step:
                continue

            _schedule(optimizer, step, opt_cfg)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg.get("clip_grad_norm", 1.0)))
            prev_scale = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if prev_scale is not None and scaler.get_scale() < prev_scale:
                continue
            step += 1
            if ema is not None:
                ema.update(model, step)

            rankme_buf.append(embeddings[:, 0])
            if step == 1 or step % log_every == 0 or step == total_steps:
                stats = rankme_buf.compute(device=device)
                with torch.no_grad():
                    global_embedding, local_embedding = embeddings[:, 0], embeddings[:, 1:]
                    cosine = torch.nn.functional.cosine_similarity(
                        global_embedding[:, None, :], local_embedding, dim=-1
                    ).mean()
                    elapsed = max(time.perf_counter() - started, 1e-9)
                    row = {
                        "step": step,
                        "epoch": epoch + 1,
                        "loss": _reduce(losses["loss"]),
                        "invariance_loss": _reduce(losses["invariance_loss"]),
                        "sigreg_loss": _reduce(losses["sigreg_loss"]),
                        "global_embedding_std": _reduce(global_embedding.float().std(dim=0, unbiased=False).mean()),
                        "local_embedding_std": _reduce(local_embedding.float().reshape(-1, local_embedding.shape[-1]).std(dim=0, unbiased=False).mean()),
                        "cosine_similarity": _reduce(cosine),
                        "embedding_std": _reduce(stats["embedding_std"]),
                        "rankme": _reduce(stats["rankme"]),
                        **_lrs(optimizer),
                        "ema_decay": ema.decay if ema else 0.0,
                        "grad_norm": _reduce(grad_norm),
                        "samples_per_second": samples_since_log * world_size / elapsed,
                    }
                if is_main:
                    _append_csv(history_path, row)
                    LOGGER.info(
                        "step=%d/%d loss=%.5f inv=%.5f sigreg=%.5f gstd=%.4f lstd=%.4f "
                        "cos=%.4f rank=%.2f grad=%.3f samples/s=%.2f",
                        step, total_steps, row["loss"], row["invariance_loss"], row["sigreg_loss"],
                        row["global_embedding_std"], row["local_embedding_std"], row["cosine_similarity"],
                        row["rankme"], row["grad_norm"], row["samples_per_second"],
                    )
                if not math.isfinite(row["loss"]):
                    raise FloatingPointError(f"non-finite VIDEO-LeJEPA loss: {row['loss']}")
                started = time.perf_counter()
                samples_since_log = 0
            if save_every > 0 and (step % save_every == 0 or step == total_steps):
                if is_main:
                    save_checkpoint(latest_path, model, optimizer, scaler, ema, step, epoch, args)
                    save_checkpoint(folder / f"step-{step}.pt", model, optimizer, scaler, ema, step, epoch, args)
                    _write_curve(history_path, folder / "logs" / "metrics_curves.png")
                from utils.pretrain_metric_eval import run_pretrain_metric_eval
                run_pretrain_metric_eval(model, "video", args, folder, f"step-{step}", device, rank=rank, world_size=world_size)
                last_saved_step = step
            if step >= total_steps:
                break
        epoch += 1

    if is_main and last_saved_step != step:
        save_checkpoint(latest_path, model, optimizer, scaler, ema, step, epoch, args)
        if history_path.exists():
            _write_curve(history_path, folder / "logs" / "metrics_curves.png")
    if distributed:
        dist.barrier()
    return {"latest_checkpoint": latest_path}
