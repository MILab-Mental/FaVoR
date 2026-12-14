"""Unified test-set feature extractor for FaVoR-family models (A, V, VA).

Supports every checkpoint trained by ``app.finetune_a``, ``app.finetune_v``, or
``app.finetune_va`` — including ``emotion2vec-plus-large``, ``vjepa2-vit-large``,
``FaVoR (A)``, ``FaVoR (V)``, and ``FaVoR (VA)`` — and writes ``features.npy``
using the EXACT same schema (``schema_version=1``) as ``BASELINES/extract_features.py``:

  Common fields (clip-level & instance-level):
    - features:     float32 [N, D]  Penultimate vector feeding final nn.Linear.
    - logits:       float32 [N, C]  Exact evaluation logits (denormalized if regression).
    - probs:        float32 [N, C]  Softmax/sigmoid probabilities (None for regression).
    - preds:        ndarray [N]     Predicted classes / multi-label bits / scalar values.
    - labels:       ndarray [N]     Ground-truth targets.
    - ids:          ndarray [N]     Sample / session identifiers (aligned with eval_best_predict.csv).
    - head_weight:  float32 [C, D]  Final nn.Linear weight matrix.
    - head_bias:    float32 [C]     Final nn.Linear bias vector.
    - meta:         dict            Self-describing metadata & verified test metrics.
  Additional fields for instance-level (multi-clip MIL) tasks (level == 'instance'):
    - clip_features:          list[float16 [S_i, D]]  Per-sentence encoder embeddings.
    - clip_attention:         list[float32 [S_i]]     Per-sentence MIL attention weights.
    - clip_ids:               list[list[str]]         Per-sentence media paths.
    - encoder_mean_features:  float32 [N, D]          Unweighted mean of clip_features.
  Optional extra fields when available:
    - backbone_features:      float32 [N, D_enc]      Pre-MLP pooled backbone feature (when head has MLP).
    - modality_gates:         float32 [N, 2]          AttentiveGatedReader [video, audio] gates (FaVoR-VA v2).

Usage:
  # Extract all 28 core tasks for emotion2vec-plus-large & vjepa2-vit-large across 4 GPUs:
  python -m app.extract_features --gpus 0 1 4 5 --scope core28 \\
      --roots OUTPUT/baselines/finetune/emotion2vec-plus-large/direct \\
              OUTPUT/baselines/finetune/vjepa2-vit-large/direct

  # Extract FaVoR-VA (or FaVoR-A / FaVoR-V) runs once best.pt checkpoints are placed locally:
  python -m app.extract_features --gpus 0 1 2 3 --roots OUTPUT/favors/finetune/va/v2_30k
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import csv
import os
from pathlib import Path
from queue import Empty, Queue
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.finetune_a.train import _regression_metrics
from datasets.audio_jepa.finetune_dataset import AudioCSVDataset
from datasets.common.instances import as_sentence_instances, sentence_identity
from datasets.va_lejepa import collate_va_lejepa, to_device
from datasets.va_lejepa.finetune_dataset import AVCSVDataset
from datasets.va_lejepa.pair_filter import filter_paired_datasets
from datasets.va_lejepa.sync_preflight import prepare_sync_metadata, sync_preflight_path
from datasets.video_jepa.finetune_dataset import VideoCSVDataset
from datasets.video_jepa.transforms import make_finetune_transforms
from models.finetune_a_model import AudioFineTuneModel
from models.finetune_v_model import build_model as build_video_model
from models.va_lejepa import build_va_lejepa
from models.va_lejepa.finetune import VAFinetuner
from utils.classification_metrics import classification_metrics, multilabel_metrics
from utils.finetune_catalog import mental_core_tasks, read_tasks
from utils.instance_evaluation import average_window_outputs

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "DATASET/splits-0901/csvs"
SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Shared Utilities (Schema-Identical to BASELINES/extract_features.py)
# ---------------------------------------------------------------------------

def _metrics_for(task: str, truth: np.ndarray, logits: np.ndarray, num_class: int):
    if task == "classification":
        metrics, _, preds, probs = classification_metrics(truth, logits, num_class)
    elif task == "multi_label_classification":
        metrics, preds, probs = multilabel_metrics(truth, logits, num_class)
    else:
        preds, probs = logits.reshape(-1), None
        metrics = _regression_metrics(preds, truth)
    return metrics, preds, probs


def _aggregate_with_attention(aggregator, features: torch.Tensor, padding_mask=None):
    """Exact mirror of InstanceAggregator.forward returning (pooled [B, D], weights [B, N])."""
    b, n, _ = features.shape
    pad = None
    if padding_mask is not None:
        pad = padding_mask.to(device=features.device, dtype=torch.bool).clone()
        pad[:, 0] &= ~pad.all(dim=1)

    if aggregator.pooling == "mean":
        if pad is None:
            weights = torch.full((b, n), 1.0 / n, device=features.device, dtype=torch.float32)
            return features.mean(1), weights
        valid = (~pad).float()
        weights = valid / valid.sum(1, keepdim=True).clamp_min(1.0)
        return (features * weights.to(features.dtype).unsqueeze(-1)).sum(1), weights

    if aggregator.pooling == "transformer_stats":
        h = aggregator.encoder(features, src_key_padding_mask=pad) if pad is not None else aggregator.encoder(features)
        logits = aggregator.attention(h).float()
        if pad is not None:
            logits = logits.masked_fill(pad[..., None], float("-inf"))
        weights = logits.softmax(dim=1)
        att_p = (weights.to(h.dtype) * h).sum(1)
        if pad is None:
            max_p = h.max(dim=1).values
            std_p = (h.float().var(dim=1, unbiased=False) + 1e-12).sqrt().to(h.dtype) if n > 1 else torch.zeros_like(att_p)
        else:
            max_p = h.float().masked_fill(pad[..., None], float("-inf")).max(dim=1).values.to(h.dtype)
            valid_f = (~pad).float().unsqueeze(-1)
            n_valid = valid_f.sum(1)
            mean_h = (h.float() * valid_f).sum(1, keepdim=True) / n_valid.unsqueeze(1).clamp_min(1.0)
            var_h = ((h.float() - mean_h).square() * valid_f).sum(1) / n_valid.clamp_min(1.0)
            std_p = torch.where(n_valid > 1.0, (var_h + 1e-12).sqrt(), torch.zeros_like(var_h)).to(h.dtype)
        return aggregator.stats_proj(torch.cat((att_p, max_p, std_p), dim=-1)), weights.squeeze(-1)

    logits = aggregator.attention(features).float()
    if pad is not None:
        logits = logits.masked_fill(pad[..., None], float("-inf"))
    weights = logits.softmax(dim=1)
    return (weights.to(features.dtype) * features).sum(1), weights.squeeze(-1)


def _run_mil_windows(clip_tensor: torch.Tensor, windows: list[list[int]], aggregator,
                     task_head: torch.nn.Sequential, task: str, valid_count: int | None = None):
    """Run MIL aggregator + LayerNorm + Linear over all windows using pre-encoded sentences."""
    n_sent = clip_tensor.shape[0]
    device = clip_tensor.device
    ln_layer, linear_layer = task_head[0], task_head[-1]
    win_logits, win_penult = [], []
    attn_sum = torch.zeros(n_sent, device=device, dtype=torch.float32)
    attn_cnt = torch.zeros(n_sent, device=device, dtype=torch.float32)

    for win_idxs in windows:
        seq = clip_tensor[win_idxs].unsqueeze(0)  # [1, K, D]
        pad = None
        if valid_count is not None and valid_count < len(win_idxs):
            pad = (torch.arange(len(win_idxs), device=device) >= valid_count).unsqueeze(0)
        agg, w = _aggregate_with_attention(aggregator, seq, padding_mask=pad)
        penult = ln_layer(agg)
        win_penult.append(penult)
        win_logits.append(linear_layer(penult))
        w_vec = w[0].float()
        for pos, s_idx in enumerate(win_idxs):
            attn_sum[s_idx] += w_vec[pos]
            attn_cnt[s_idx] += 1.0

    logits = average_window_outputs(win_logits, task)[0]
    penult_feat = torch.stack(win_penult, dim=0).mean(0)[0]
    clip_attn = attn_sum / attn_cnt.clamp_min(1.0)
    return penult_feat, logits, clip_attn


def _localize_args(raw_args: dict) -> dict:
    """Rewrite legacy machine CSV/root paths to local workspace paths without touching disk."""
    args = copy.deepcopy(raw_args)
    data = args.get("data", {})
    if "datasets" in data:
        localized = []
        for entry in data["datasets"]:
            p = Path(entry)
            if p.is_file():
                localized.append(str(p))
            elif (ROOT / entry).is_file():
                localized.append(str(ROOT / entry))
            elif (SPLITS_DIR / p.name).is_file():
                localized.append(str(SPLITS_DIR / p.name))
            else:
                raise FileNotFoundError(f"Cannot locate dataset CSV: {entry}")
        data["datasets"] = localized
    # Always resolve media roots from local CONFIGS/datasets.csv
    data["rootpaths"] = None
    return args


def _load_run_args(run_dir: Path, checkpoint: dict) -> dict:
    if isinstance(checkpoint.get("args"), dict) and checkpoint["args"]:
        return _localize_args(checkpoint["args"])
    for cand in sorted(run_dir.glob("params-finetune_*.yaml")):
        return _localize_args(yaml.safe_load(cand.read_text(encoding="utf-8")))
    raise FileNotFoundError(f"Neither checkpoint['args'] nor params-finetune_*.yaml found in {run_dir}")


def _atomic_save_npy(target: Path, payload: dict):
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as handle:
            np.save(handle, payload, allow_pickle=True)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def _verify_against_eval_csv(run_dir: Path, task: str, labels: np.ndarray, preds: np.ndarray) -> str:
    ref_csv = run_dir / "logs/eval_best_predict.csv"
    if not ref_csv.is_file():
        return "no_ref_csv"
    try:
        with ref_csv.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(labels):
            return f"N_MISMATCH({len(labels)}!={len(rows)})"
        if task == "classification":
            ref_acc = float(np.mean([int(float(r["true_label"])) == int(float(r["predicted_label"])) for r in rows]))
            cur_acc = float(np.mean(labels == preds))
            return f"acc={cur_acc:.4f}(d={abs(cur_acc - ref_acc):.4f})"
        if task == "regression":
            ref_mae = float(np.mean([abs(float(r["target"]) - float(r["prediction"])) for r in rows]))
            cur_mae = float(np.mean(np.abs(labels.reshape(-1) - preds.reshape(-1))))
            return f"mae={cur_mae:.4f}(d={abs(cur_mae - ref_mae):.4f})"
        return f"N={len(rows)}(ok)"
    except Exception as exc:
        return f"check_err({exc})"


def _seed_eval(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Family 1: Audio (emotion2vec-plus-large & FaVoR-A)
# ---------------------------------------------------------------------------

def _extract_audio(run_dir: Path, ckpt: dict, args: dict, device: torch.device, num_workers: int, batch_size: int | None):
    data = args["data"]
    task = data.get("task", "classification").lower()
    num_class = 1 if task == "regression" else int(data["num_class"])
    model_cfg = dict(args["model"])
    model_cfg.setdefault("audio", {
        "sample_rate": data.get("sample_rate", 16000),
        "process_seconds": data.get("process_seconds", 4.0),
        "max_process_seconds": data.get("process_seconds", 4.0),
    })
    model = AudioFineTuneModel(model_cfg, task, num_class=num_class if task != "regression" else None)
    model.backbone.load_state_dict(ckpt["encoder"], strict=True)
    model.head.load_state_dict(ckpt["task_head"], strict=True)
    model = model.to(device).eval()

    base_ds = AudioCSVDataset(
        data["datasets"], 1,
        root_paths=None,
        label_column=data["label_column"],
        task=task,
        num_class=num_class if task != "regression" else None,
        sample_rate=int(data.get("sample_rate", 16000)),
        process_seconds=float(data.get("process_seconds", 4.0)),
        num_clips=int(data.get("num_clips", 1)),
    )
    dataset = as_sentence_instances(base_ds, data, "audio", False)
    bs = int(batch_size or (4 if model.instance_enabled else max(16, int(data.get("batch_size", 16)))))
    loader = DataLoader(
        dataset, batch_size=bs, shuffle=False, num_workers=num_workers,
        collate_fn=getattr(dataset, "collate_fn", None),
        multiprocessing_context="spawn" if num_workers else None,
        timeout=180 if num_workers else 0, pin_memory=True,
    )

    dtype_name = str(args.get("meta", {}).get("dtype", "bfloat16")).lower()
    mixed = device.type == "cuda" and dtype_name in {"bfloat16", "float16"}
    amp_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    _seed_eval(int(args.get("meta", {}).get("seed", 239)))

    feats, logits, labels, ids = [], [], [], []
    clip_feats, clip_attns, clip_ids, enc_means, bb_feats = [], [], [], [], []
    enc_bs = 32

    with torch.no_grad():
        for batch in loader:
            if model.instance_enabled:
                for sample in batch["instance_samples"]:
                    sent_clips = [s[0] for s in sample["sentences"]]  # list of [crops, L]
                    sent_paths = [s[2] for s in sample["sentences"]]
                    n_sent = len(sent_clips)
                    crops, length = sent_clips[0].shape
                    flat_wav = torch.stack(sent_clips, dim=0).reshape(n_sent * crops, length)
                    parts = []
                    for st in range(0, len(flat_wav), enc_bs):
                        chunk = flat_wav[st:st + enc_bs].to(device, non_blocking=True)
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                            parts.append(model.backbone.extract_features(chunk, pool=True))
                    clip_tensor = torch.cat(parts, dim=0).reshape(n_sent, crops, -1).mean(1)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                        penult, logit, attn = _run_mil_windows(
                            clip_tensor, sample["windows"],
                            model.head.instance_aggregator, model.head.task_head, task,
                        )
                    feats.append(penult.float().cpu().numpy())
                    logits.append(logit.float().cpu().numpy())
                    labels.append(sample["label"].numpy())
                    ids.append(sample["instance_id"])
                    clip_feats.append(clip_tensor.to(torch.float16).cpu().numpy())
                    clip_attns.append(attn.float().cpu().numpy())
                    clip_ids.append(sent_paths)
                    enc_means.append(clip_tensor.float().mean(0).cpu().numpy())
            else:
                clips, y, batch_paths = batch
                clips = clips.to(device, non_blocking=True)
                b, num_clips, length = clips.shape
                wavs = clips.reshape(b * num_clips, length)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                    if model.layer_weighted:
                        _, layers, _ = model.backbone(wavs, return_all_layers=True, return_block_outputs=True)
                        pooled_l = torch.stack([t.mean(dim=1, dtype=torch.float32) for t in layers], dim=1)
                        layer_feats = pooled_l.reshape(b, num_clips, len(layers), -1).mean(dim=1)
                        w = model.head.layer_logits.softmax(dim=0)
                        pooled = (layer_feats * w[:, None]).sum(dim=1)
                        penult = model.head.output[:-1](pooled)
                        out = model.head.output[-1](penult)
                    else:
                        raw_f = model.backbone.extract_features(wavs, pool=True).reshape(b, num_clips, -1)
                        q = model.head.query.expand(b, -1, -1)
                        attn_out, _ = model.head.attention(q, raw_f, raw_f, need_weights=False)
                        pooled = model.head.norm(attn_out.squeeze(1))
                        penult = model.head.output[:-1](pooled)
                        out = model.head.output[-1](penult)
                feats.extend(penult.float().cpu().numpy())
                bb_feats.extend(pooled.float().cpu().numpy())
                logits.extend(out.float().cpu().numpy())
                labels.extend(y.numpy())
                ids.extend(batch_paths)

    linear = model.head.task_head[-1] if model.instance_enabled else model.head.output[-1]
    extra = (
        dict(clip_features=clip_feats, clip_attention=clip_attns, clip_ids=clip_ids,
             encoder_mean_features=np.asarray(enc_means, dtype=np.float32))
        if model.instance_enabled
        else dict(backbone_features=np.asarray(bb_feats, dtype=np.float32))
    )
    return dict(
        modality="audio",
        level="instance" if model.instance_enabled else "clip",
        pooling=(args["model"].get("instance_aggregator") or {}).get("pooling", "none"),
        features=np.asarray(feats, dtype=np.float32),
        logits=np.asarray(logits, dtype=np.float32),
        labels=np.asarray(labels),
        ids=np.asarray(ids),
        head_weight=linear.weight.detach().float().cpu().numpy(),
        head_bias=linear.bias.detach().float().cpu().numpy(),
        extra=extra,
    )


# ---------------------------------------------------------------------------
# Family 2: Video (vjepa2-vit-large & FaVoR-V)
# ---------------------------------------------------------------------------

def _extract_video(run_dir: Path, ckpt: dict, args: dict, device: torch.device, num_workers: int, batch_size: int | None):
    data = args["data"]
    mcfg = args["model"]
    task = data.get("task", "classification").lower()
    num_class = 1 if task == "regression" else int(data["num_class"])
    max_frames = max(data["dataset_fpcs"])
    reg_head = mcfg.get("regression_head", "attentive") if task == "regression" else "attentive"

    encoder, task_head = build_video_model(
        None,
        model_name=mcfg["model_name"],
        crop_size=data.get("crop_size", 224),
        patch_size=data.get("patch_size", 16),
        max_num_frames=max_frames,
        tubelet_size=data.get("tubelet_size", 2),
        task=task,
        num_class=num_class if task != "regression" else None,
        out_layers=mcfg["out_layers"],
        classifier_depth=mcfg.get("classifier_depth", 1),
        classifier_num_heads=mcfg.get("classifier_num_heads"),
        uniform_power=mcfg.get("uniform_power", False),
        use_activation_checkpointing=False,
        use_rope=mcfg.get("use_rope", False),
        use_sdpa=mcfg.get("use_sdpa", True),
        use_silu=mcfg.get("use_silu", False),
        wide_silu=mcfg.get("wide_silu", True),
        instance_aggregator=mcfg.get("instance_aggregator"),
        regression_head=reg_head,
    )
    encoder.load_state_dict(ckpt["encoder"], strict=True)
    task_head.load_state_dict(ckpt["task_head"], strict=True)
    encoder = encoder.to(device).eval()
    task_head = task_head.to(device).eval()

    base_ds = VideoCSVDataset(
        data["datasets"], 1,
        label_column=data["label_column"],
        task=task,
        root_paths=None,
        num_class=num_class if task != "regression" else None,
        frames_per_clip=max_frames,
        fps=data.get("fps"),
        frame_step=data.get("frame_step"),
        transform=make_finetune_transforms(False, data.get("crop_size", 224)),
        num_clips=int(data.get("num_clips", 1)),
    )
    dataset = as_sentence_instances(base_ds, data, "video", False)
    bs = int(batch_size or (2 if encoder.instance_enabled else max(16, int(data.get("val_batch_size", data.get("batch_size", 16))))))
    loader = DataLoader(
        dataset, batch_size=bs, shuffle=False, num_workers=num_workers,
        collate_fn=getattr(dataset, "collate_fn", None),
        multiprocessing_context="spawn" if num_workers else None,
        timeout=180 if num_workers else 0, pin_memory=True,
    )

    dtype_name = str(args.get("meta", {}).get("dtype", "bfloat16")).lower()
    mixed = device.type == "cuda" and dtype_name in {"bfloat16", "float16"}
    amp_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    _seed_eval(int(args.get("meta", {}).get("seed", 239)))

    feats, logits, labels, ids = [], [], [], []
    clip_feats, clip_attns, clip_ids, enc_means, bb_feats = [], [], [], [], []
    enc_bs = 16

    with torch.no_grad():
        for batch in loader:
            if encoder.instance_enabled:
                for sample in batch["instance_samples"]:
                    sent_clips = [s[0] for s in sample["sentences"]]  # list of [num_clips][num_views][C,T,H,W]
                    sent_paths = [s[3] for s in sample["sentences"]]
                    n_sent = len(sent_clips)
                    n_c = len(sent_clips[0])
                    n_v = len(sent_clips[0][0])
                    parts = []
                    for st in range(0, n_sent, enc_bs):
                        sub = sent_clips[st:st + enc_bs]
                        stacked = [
                            [torch.stack([s[c][v] for s in sub], dim=0).unsqueeze(0).to(device, non_blocking=True)
                             for v in range(n_v)]
                            for c in range(n_c)
                        ]
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                            parts.append(encoder(stacked)[0].squeeze(0))  # [sub_len, D]
                    clip_tensor = torch.cat(parts, dim=0)  # [S_i, D]
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                        penult, logit, attn = _run_mil_windows(
                            clip_tensor, sample["windows"],
                            task_head.instance_aggregator, task_head.task_head, task,
                        )
                    feats.append(penult.float().cpu().numpy())
                    logits.append(logit.float().cpu().numpy())
                    labels.append(sample["label"].numpy())
                    ids.append(sample["instance_id"])
                    clip_feats.append(clip_tensor.to(torch.float16).cpu().numpy())
                    clip_attns.append(attn.float().cpu().numpy())
                    clip_ids.append(sent_paths)
                    enc_means.append(clip_tensor.float().mean(0).cpu().numpy())
            else:
                clips, y, _, batch_paths = batch
                clips = [[v.to(device, non_blocking=True) for v in clip] for clip in clips]
                with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                    encoded_views = encoder(clips)
                    b = encoded_views[0].shape[0]
                    tokens = torch.cat(encoded_views, dim=0)
                    if encoder.pool_each_layer:
                        w = task_head.layer_logits.softmax(dim=0)
                        pooled = (tokens * w[:, None]).sum(dim=1)
                        penult_all = task_head.output[:-1](pooled)
                        out_all = task_head.output[-1](penult_all)
                        penult = penult_all.reshape(len(encoded_views), b, -1).mean(dim=0)
                        pooled_m = pooled.reshape(len(encoded_views), b, -1).mean(dim=0)
                        out = out_all.reshape(len(encoded_views), b, -1).mean(dim=0)
                        bb_feats.extend(pooled_m.float().cpu().numpy())
                    else:
                        penult_all = task_head.pooler(tokens).squeeze(1)
                        out_all = task_head.linear(penult_all)
                        penult = penult_all.reshape(len(encoded_views), b, -1).mean(dim=0)
                        out = out_all.reshape(len(encoded_views), b, -1).mean(dim=0)
                feats.extend(penult.float().cpu().numpy())
                logits.extend(out.float().cpu().numpy())
                labels.extend(y.numpy())
                ids.extend(batch_paths)

    if encoder.instance_enabled:
        linear = task_head.task_head[-1]
        extra = dict(clip_features=clip_feats, clip_attention=clip_attns, clip_ids=clip_ids,
                     encoder_mean_features=np.asarray(enc_means, dtype=np.float32))
    elif encoder.pool_each_layer:
        linear = task_head.output[-1]
        extra = dict(backbone_features=np.asarray(bb_feats, dtype=np.float32))
    else:
        linear = task_head.linear
        extra = {}

    return dict(
        modality="video",
        level="instance" if encoder.instance_enabled else "clip",
        pooling=(mcfg.get("instance_aggregator") or {}).get("pooling", "none"),
        features=np.asarray(feats, dtype=np.float32),
        logits=np.asarray(logits, dtype=np.float32),
        labels=np.asarray(labels),
        ids=np.asarray(ids),
        head_weight=linear.weight.detach().float().cpu().numpy(),
        head_bias=linear.bias.detach().float().cpu().numpy(),
        extra=extra,
    )


# ---------------------------------------------------------------------------
# Family 3: Audio-Visual (FaVoR-VA v1 & v2_p2_30k)
# ---------------------------------------------------------------------------

def _va_encode_clips_with_gates(model: VAFinetuner, view: dict):
    """Mirror VAFinetuner._encode_clips while also capturing modality skip gates when available."""
    if model.head_type != "attentive_gated":
        return model.va.encode_view(view), None
    encoded = model.va.encode_view(view, return_dict=True)
    reps, gates_out = {}, {}
    for mode in model.va.enabled_modes:
        reader = model.readers[mode]
        fused = encoded[mode]
        latents = fused["latents"]
        v_tok, a_tok = fused["video_tokens"], fused["audio_tokens"]
        v_valid, a_valid = fused["valid_masks"]["video"], fused["valid_masks"]["audio"]
        seq = torch.cat((latents, v_tok, a_tok), dim=1)
        m_pad = torch.zeros(latents.shape[:2], dtype=torch.bool, device=latents.device)
        key_mask = torch.cat((m_pad, ~v_valid, ~a_valid), dim=1)
        q = reader.queries.expand(seq.shape[0], -1, -1)
        for layer in reader.layers:
            q = q + layer["ca"](q, seq, key_mask=key_mask)
            q = q + layer["ffn"](q)
        h_av = reader.out_proj(q.flatten(1))
        v_has = v_valid.any(dim=1, keepdim=True).to(h_av.dtype)
        a_has = a_valid.any(dim=1, keepdim=True).to(h_av.dtype)
        h_v = reader.v_norm(reader._masked_mean(fused["unimodal_bypass"]["v_seq"], v_valid)) * v_has
        h_a = reader.a_norm(reader._masked_mean(fused["unimodal_bypass"]["a_seq"], a_valid)) * a_has
        gates = torch.sigmoid(reader.gate(torch.cat((h_av, h_v, h_a), dim=-1)))  # [B, 2]
        reps[mode] = h_av + gates[:, 0:1] * h_v + gates[:, 1:2] * h_a
        gates_out[mode] = gates
    return reps, gates_out


def _extract_va(run_dir: Path, ckpt: dict, args: dict, device: torch.device, num_workers: int, batch_size: int | None):
    data = args["data"]
    fcfg = dict(args.get("finetune", {}))
    if "instance_aggregator" in args["model"]:
        fcfg["instance_aggregator"] = args["model"]["instance_aggregator"]
    task = data.get("task", "classification").lower()
    num_class = 1 if task == "regression" else int(data["num_class"])

    va = build_va_lejepa(args["model"], data)
    model = VAFinetuner(va, num_class, fcfg)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    val_ds = AVCSVDataset(data, 1, False)
    filter_paired_datasets((("validation", val_ds),), run_dir / "logs/filtered_pairs_extract.csv",
                           workers=min(8, max(2, num_workers)), minimum_seconds=float(data.get("minimum_seconds", 0.1)))
    prepare_sync_metadata((val_ds,), data, sync_preflight_path(data, run_dir), rank=0,
                          workers=min(8, max(2, num_workers)))
    target_norm = None
    if task == "regression" and bool(args.get("optimization", {}).get("normalize_target", False)):
        train_ds = AVCSVDataset(data, 0, True)
        tr_vals = np.asarray(train_ds.labels, dtype=np.float64)
        target_norm = (float(tr_vals.mean()), float(max(tr_vals.std(), 1e-6)))

    dataset = as_sentence_instances(val_ds, data, "audio-video", False)
    bs = int(batch_size or (2 if model.instance_enabled else max(8, int(data.get("batch_size", 8)))))
    loader = DataLoader(
        dataset, batch_size=bs, shuffle=False, num_workers=num_workers,
        collate_fn=getattr(dataset, "collate_fn", collate_va_lejepa),
        multiprocessing_context="spawn" if num_workers else None,
        timeout=180 if num_workers else 0, pin_memory=True,
    )

    dtype_name = str(args.get("meta", {}).get("dtype", "bfloat16")).lower()
    mixed = device.type == "cuda" and dtype_name in {"bfloat16", "float16"}
    amp_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    _seed_eval(int(args.get("meta", {}).get("seed", 0)))

    primary_mode = "va" if "va" in model.va.enabled_modes else model.va.enabled_modes[0]
    feats, logits, labels, ids = [], [], [], []
    clip_feats, clip_attns, clip_ids, enc_means, gate_rows = [], [], [], [], []
    enc_bs = 12

    def _denorm(t: torch.Tensor) -> torch.Tensor:
        if task != "regression" or target_norm is None:
            return t
        return t * target_norm[1] + target_norm[0]

    def _head_split(head_mod):
        if isinstance(head_mod, torch.nn.Sequential):
            return head_mod[0], head_mod[-1]
        return torch.nn.Identity(), head_mod

    with torch.no_grad():
        for batch in loader:
            if model.instance_enabled:
                for sample in batch.get("instance_samples", ()):
                    sents = sample["sentences"]
                    n_sent = len(sents)
                    sent_paths = [s["video_path"] for s in sents]
                    mode_parts = {m: [] for m in model.va.enabled_modes}
                    gate_parts = []
                    for st in range(0, n_sent, enc_bs):
                        sub_view = collate_va_lejepa(sents[st:st + enc_bs])["global"]
                        sub_view = to_device(sub_view, device)
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                            reps, gates = _va_encode_clips_with_gates(model, sub_view)
                        for m in model.va.enabled_modes:
                            mode_parts[m].append(reps[m])
                        if gates is not None:
                            gate_parts.append(gates[primary_mode])
                    clip_by_mode = {m: torch.cat(mode_parts[m], dim=0) for m in model.va.enabled_modes}
                    valid_cnt = sample.get("valid_count")
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                        ln_p, lin_p = _head_split(model.heads[primary_mode])
                        penult, primary_logit, attn = _run_mil_windows(
                            clip_by_mode[primary_mode], sample["windows"],
                            model.instance_aggregators[primary_mode],
                            torch.nn.Sequential(ln_p, lin_p), task, valid_count=valid_cnt,
                        )
                        if len(model.va.enabled_modes) == 1:
                            out_logit = primary_logit
                        else:
                            win_outs = []
                            for win_idxs in sample["windows"]:
                                pad = None
                                if valid_cnt is not None and valid_cnt < len(win_idxs):
                                    pad = (torch.arange(len(win_idxs), device=device) >= valid_cnt).unsqueeze(0)
                                w_reps = {
                                    m: _aggregate_with_attention(
                                        model.instance_aggregators[m], clip_by_mode[m][win_idxs].unsqueeze(0), pad
                                    )[0]
                                    for m in model.va.enabled_modes
                                }
                                if model.strategy == "separate_logits":
                                    br = [model.heads[m](w_reps[m]) for m in model.va.enabled_modes]
                                    win_outs.append(sum(model.branch_weights[i] * br[i] for i in range(len(br))))
                                else:
                                    toks = torch.stack([w_reps[m] for m in model.va.enabled_modes], 1) + model.branch_embedding
                                    seq = torch.cat((model.task_token.expand(1, -1, -1), toks), 1)
                                    win_outs.append(model.head(model.aggregator(seq)[:, 0]))
                            out_logit = average_window_outputs(win_outs, task)[0]
                    feats.append(penult.float().cpu().numpy())
                    logits.append(_denorm(out_logit.float()).cpu().numpy())
                    labels.append(sample["label"].numpy())
                    ids.append(sample["instance_id"])
                    clip_feats.append(clip_by_mode[primary_mode].to(torch.float16).cpu().numpy())
                    clip_attns.append(attn.float().cpu().numpy())
                    clip_ids.append(sent_paths)
                    enc_means.append(clip_by_mode[primary_mode].float().mean(0).cpu().numpy())
                    if gate_parts:
                        gate_rows.append(torch.cat(gate_parts, dim=0).float().mean(0).cpu().numpy())
            else:
                if "global" not in batch:
                    continue
                view = to_device(batch["global"], device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                    reps, gates = _va_encode_clips_with_gates(model, view)
                    ln_p, lin_p = _head_split(model.heads[primary_mode])
                    if len(model.va.enabled_modes) == 1:
                        penult = ln_p(reps[primary_mode])
                        out_logit = lin_p(penult)
                    elif model.strategy == "separate_logits":
                        penult = ln_p(reps[primary_mode])
                        br = [model.heads[m](reps[m]) for m in model.va.enabled_modes]
                        out_logit = sum(model.branch_weights[i] * br[i] for i in range(len(br)))
                    else:
                        toks = torch.stack([reps[m] for m in model.va.enabled_modes], 1) + model.branch_embedding
                        seq = torch.cat((model.task_token.expand(toks.shape[0], -1, -1), toks), 1)
                        penult = model.aggregator(seq)[:, 0]
                        out_logit = model.head(penult)
                feats.extend(penult.float().cpu().numpy())
                logits.extend(_denorm(out_logit.float()).cpu().numpy())
                labels.extend(batch["label"].cpu().numpy())
                ids.extend(batch["video_path"])
                if gates is not None:
                    gate_rows.extend(gates[primary_mode].float().cpu().numpy())

    if len(model.va.enabled_modes) > 1 and model.strategy == "transformer":
        linear = model.head
    else:
        _, linear = _head_split(model.heads[primary_mode])

    extra = {}
    if model.instance_enabled:
        extra.update(
            clip_features=clip_feats, clip_attention=clip_attns, clip_ids=clip_ids,
            encoder_mean_features=np.asarray(enc_means, dtype=np.float32),
        )
    if gate_rows:
        extra["modality_gates"] = np.asarray(gate_rows, dtype=np.float32)

    return dict(
        modality="audio-video",
        level="instance" if model.instance_enabled else "clip",
        pooling=(fcfg.get("instance_aggregator") or {}).get("pooling", "none"),
        features=np.asarray(feats, dtype=np.float32),
        logits=np.asarray(logits, dtype=np.float32),
        labels=np.asarray(labels),
        ids=np.asarray(ids),
        head_weight=linear.weight.detach().float().cpu().numpy(),
        head_bias=linear.bias.detach().float().cpu().numpy(),
        extra=extra,
    )


# ---------------------------------------------------------------------------
# Worker & Multi-GPU Orchestrator
# ---------------------------------------------------------------------------

def _infer_app_family(args: dict, ckpt: dict) -> str:
    app = str(args.get("app", "")).lower()
    if app in {"finetune_a", "finetune_v", "finetune_va"}:
        return app
    mod = str(ckpt.get("modality", "")).lower()
    if mod == "audio":
        return "finetune_a"
    if "finetune" in args or "fusion" in args.get("model", {}):
        return "finetune_va"
    return "finetune_v"


def _extract_single_run(run_dir: Path, device: torch.device, num_workers: int,
                        batch_size: int | None, overwrite: bool) -> bool:
    run_dir = Path(run_dir).resolve()
    try:
        rel = run_dir.relative_to(ROOT)
    except ValueError:
        rel = run_dir
    out_path = run_dir / "features.npy"
    ckpt_path = run_dir / "best.pt"
    if out_path.exists() and not overwrite:
        print(f"[SKIP] {rel}", flush=True)
        return True
    if not ckpt_path.is_file():
        print(f"[MISS] {ckpt_path}", flush=True)
        return False

    t0 = perf_counter()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = _load_run_args(run_dir, ckpt)
    family = _infer_app_family(args, ckpt)

    handlers = dict(finetune_a=_extract_audio, finetune_v=_extract_video, finetune_va=_extract_va)
    out = handlers[family](run_dir, ckpt, args, device, num_workers, batch_size)

    task = args["data"].get("task", "classification").lower()
    num_class = 1 if task == "regression" else int(args["data"]["num_class"])
    logits_arr = out["logits"]
    if logits_arr.ndim == 1:
        logits_arr = logits_arr[:, None]
    if not np.isfinite(out["features"]).all() or not np.isfinite(logits_arr).all():
        raise FloatingPointError(f"Nonfinite features/logits in {run_dir}")

    metrics, preds, probs = _metrics_for(task, out["labels"], logits_arr, num_class)
    task_name = f"{run_dir.parent.name}/{run_dir.name}"

    payload = dict(
        features=out["features"],
        logits=logits_arr,
        probs=None if probs is None else np.asarray(probs, dtype=np.float32),
        preds=np.asarray(preds),
        labels=out["labels"],
        ids=out["ids"],
        head_weight=out["head_weight"],
        head_bias=out["head_bias"],
        meta=dict(
            schema_version=SCHEMA_VERSION,
            app_family=family,
            model_id=args.get("model", {}).get("name") or args.get("model", {}).get("model_name") or family,
            run_dir=str(rel),
            task_name=task_name,
            task_type=task,
            modality=out["modality"],
            split="test",
            level=out["level"],
            pooling=out["pooling"],
            num_samples=int(len(out["ids"])),
            feature_dim=int(out["features"].shape[-1]),
            num_class=int(num_class),
            checkpoint=str(ckpt_path),
            metrics={k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()},
        ),
    )
    payload.update(out["extra"])
    _atomic_save_npy(out_path, payload)

    check = _verify_against_eval_csv(run_dir, task, out["labels"], preds)
    dt = perf_counter() - t0
    print(
        f"[OK] {device} | {rel} | N={len(out['ids'])} D={out['features'].shape[-1]} "
        f"level={out['level']} | {check} | {dt:.1f}s",
        flush=True,
    )
    del ckpt
    torch.cuda.empty_cache()
    return True


def extract_single_run(
    run_dir: Path,
    device: torch.device | str | None = None,
    num_workers: int = 4,
    batch_size: int | None = None,
    overwrite: bool = True,
) -> bool:
    """Public helper to extract schema_version=1 features.npy from run_dir/best.pt."""
    os.environ.setdefault("USE_TF", "0")
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    return _extract_single_run(Path(run_dir), device, num_workers, batch_size, overwrite)


def run_worker(run_dirs: list[Path], device_str: str, num_workers: int,
               batch_size: int | None, overwrite: bool):
    os.environ.setdefault("USE_TF", "0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    device = torch.device(device_str)
    failures = 0
    for run_dir in run_dirs:
        try:
            _extract_single_run(run_dir, device, num_workers, batch_size, overwrite)
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {device_str} | {run_dir} | {type(exc).__name__}: {exc}", flush=True)
            torch.cuda.empty_cache()
    if failures:
        sys.exit(1)


def _core_28_tasks() -> set[str]:
    core_m = set(mental_core_tasks(ROOT))
    core_o = {r["task_id"] for r in read_tasks(ROOT) if r["scope"] != "mental" and "va" in r["modalities"].split("|")}
    return core_m | core_o


def discover_run_dirs(roots: list[Path], scope: str, task_filter: set[str] | None, overwrite: bool):
    core28 = _core_28_tasks()
    pending, skipped = [], 0
    for root in roots:
        base = root if root.is_absolute() else ROOT / root
        if not base.exists():
            continue
        for ckpt in sorted(base.rglob("best.pt")):
            run_dir = ckpt.parent
            # Match task name against either leaf dir or parent/leaf
            leaf = run_dir.name
            scope_leaf = f"{run_dir.parent.name}/{leaf}"
            if task_filter and leaf not in task_filter and scope_leaf not in task_filter:
                continue
            if scope == "core28" and leaf not in core28 and run_dir.parent.name not in core28:
                continue
            if (run_dir / "features.npy").exists() and not overwrite:
                skipped += 1
                continue
            pending.append(run_dir)
    # Prioritize heavier mental/video runs first for optimal multi-GPU load balance
    pending.sort(key=lambda d: (0 if "vjepa" in str(d) or "finetune_v" in str(d) or "finetune_va" in str(d) else 1,
                                0 if "mental" in str(d) else 1, str(d)))
    return pending, skipped


def orchestrate(args):
    task_filter = set(args.tasks) if args.tasks else None
    pending, skipped = discover_run_dirs(args.roots, args.scope, task_filter, args.overwrite)
    chunks = [pending[i:i + args.chunk_size] for i in range(0, len(pending), args.chunk_size)]
    print(
        f"PLAN scope={args.scope} gpus={args.gpus} slots={len(args.gpus)} "
        f"chunks={len(chunks)} pending_runs={len(pending)} skipped_existing={skipped}",
        flush=True,
    )
    if not chunks:
        print("Nothing to extract — all matching features.npy already exist.", flush=True)
        return

    queue: Queue = Queue()
    for ch in chunks:
        queue.put(ch)
    failed = []
    t_start = perf_counter()

    def gpu_slot(slot_idx: int, gpu_id: int):
        while True:
            try:
                dirs = queue.get_nowait()
            except Empty:
                return
            cmd = [
                sys.executable, "-B", "-m", "app.extract_features",
                "--worker",
                "--device", "cuda:0",
                "--num-workers", str(args.num_workers),
                "--run-dirs", *[str(d) for d in dirs],
            ]
            if args.batch_size:
                cmd.extend(["--batch-size", str(args.batch_size)])
            if args.overwrite:
                cmd.append("--overwrite")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
                       CUDA_VISIBLE_DEVICES=str(gpu_id), USE_TF="0")
            print(f"[DISPATCH] slot={slot_idx} gpu={gpu_id} | {len(dirs)} runs (rem_chunks={queue.qsize()})", flush=True)
            proc = subprocess.run(cmd, cwd=ROOT, env=env)
            if proc.returncode != 0:
                failed.append([str(d) for d in dirs])
            queue.task_done()

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futs = [pool.submit(gpu_slot, i, g) for i, g in enumerate(args.gpus)]
        for f in as_completed(futs):
            f.result()

    print(f"DONE elapsed={(perf_counter() - t_start) / 60:.1f}min failed_chunks={len(failed)}", flush=True)
    if failed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    parser.add_argument("--run-dirs", nargs="+", type=Path, help=argparse.SUPPRESS)

    parser.add_argument("--roots", nargs="+", type=Path, default=[
        Path("OUTPUT/baselines/finetune/emotion2vec-plus-large/direct"),
        Path("OUTPUT/baselines/finetune/vjepa2-vit-large/direct"),
    ], help="Root directories to scan recursively for best.pt")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 4, 5])
    parser.add_argument("--scope", choices=["core28", "all"], default="core28")
    parser.add_argument("--tasks", nargs="+", help="Optional task filter (e.g. mental/RESULT-total or RESULT-total)")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.run_dirs, args.device, args.num_workers, args.batch_size, args.overwrite)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
