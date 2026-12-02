"""Unified periodic frozen-representation evaluator for V / A / VA pretraining.

Reuses all 13 metrics from METRIC/ (metrics.py, extra_metrics.py, scripts/score20.py):
  rankme, feature_variance, top1_singular_energy, logme, hscore,
  ridge_probe, linear_probe, parc_pca32, transrate, gbc_pca32,
  sfda_pca32, knn_probe, label_cka.

Design:
  - Controlled by `metric_eval.tasks` (task_ids matching CONFIGS/tasks/finetune/tasks.csv).
    Empty/null `tasks` -> immediate no-op.
  - Deterministic 20% sampling on `split=0` (train split only; subject-level for clinical),
    cached under `ai_cache/pretrain_metric_eval/` so every checkpoint & modality uses the
    exact same sample set.
  - Single-pass feature extraction per dataset across all tasks sharing that dataset;
    for VA models with `include_unimodal=true`, extracts `va`, `v`, and `a` in ONE forward pass.
  - Multi-GPU DDP feature extraction + multi-process CPU metric scoring on rank 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import multiprocessing
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = ROOT / "METRIC"
METRIC_SCRIPTS_DIR = METRIC_DIR / "scripts"
for _p in (str(METRIC_DIR), str(METRIC_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extra_metrics as metric_extra  # noqa: E402
import metrics as metric_core  # noqa: E402
import score20 as metric_score20  # noqa: E402

LOGGER = logging.getLogger(__name__)
ALL_METRICS = list(metric_core.METRICS) + list(metric_extra.EXTRA)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1, 1)


def _subject_id(path_str: str) -> str:
    stem = Path(str(path_str)).stem
    return re.sub(r"-s\d+$", "", stem)


def _load_dataset_roots(datasets_csv: Path) -> dict[str, str]:
    roots = {}
    with datasets_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            split_csv = (row.get("split_csv") or "").strip()
            root_path = (row.get("root_path") or "").strip()
            if split_csv:
                roots[split_csv] = root_path
                roots[Path(split_csv).stem] = root_path
    return roots


def _resolve_tasks(cfg: dict) -> tuple[list[dict], dict[str, list[dict]], dict[str, str]]:
    task_ids = cfg.get("tasks") or []
    if not task_ids:
        return [], {}, {}
    catalog_path = Path(cfg.get("catalog", "CONFIGS/tasks/finetune/tasks.csv"))
    if not catalog_path.is_absolute():
        catalog_path = ROOT / catalog_path
    with catalog_path.open(encoding="utf-8-sig", newline="") as f:
        catalog = {row["task_id"].strip(): row for row in csv.DictReader(f)}

    selected = []
    missing = []
    for tid in task_ids:
        tid = str(tid).strip()
        if tid in catalog:
            selected.append(catalog[tid])
        else:
            missing.append(tid)
    if missing:
        raise ValueError(f"metric_eval.tasks not found in {catalog_path}: {missing}")

    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_dataset[row["dataset"].strip()].append(row)
    roots = _load_dataset_roots(ROOT / "CONFIGS/datasets.csv")
    return selected, dict(by_dataset), roots


def _prepare_sampled_dataset(
    dataset_name: str,
    tasks: list[dict],
    sample_fraction: float,
    seed: int,
    cache_dir: Path,
) -> Path:
    """Deterministically sample `sample_fraction` of `split=0` training rows (cached)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(tasks[0]["csv_path"])
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    task_sig = hashlib.sha256(",".join(sorted(t["task_id"] for t in tasks)).encode()).hexdigest()[:10]
    pct = int(round(sample_fraction * 100))
    out_csv = cache_dir / f"{dataset_name}_train_f{pct}_s{seed}_{task_sig}.csv"
    if out_csv.is_file() and out_csv.stat().st_size > 0:
        return out_csv

    df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
    # Keep rows that are in training split ('0') for at least one selected task.
    train_mask = np.zeros(len(df), dtype=bool)
    for t in tasks:
        scol = t["label_column"].strip() + "_split"
        if scol in df.columns:
            train_mask |= df[scol].str.strip().eq("0").to_numpy()
        elif "split" in df.columns:
            train_mask |= df["split"].str.strip().eq("0").to_numpy()

    sub = df.loc[train_mask].reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError(f"{dataset_name}: zero split=0 rows found in {csv_path}")

    is_clinical = "临床" in dataset_name
    if is_clinical:
        path_col = "video_path" if "video_path" in sub.columns else "audio_path"
        sub["_subject"] = sub[path_col].map(_subject_id)
        uniq_subjects = np.array(sorted(sub["_subject"].unique()))
        n_pick = max(5, int(round(len(uniq_subjects) * sample_fraction)))
        rng = np.random.default_rng(seed + (int(hashlib.md5(dataset_name.encode()).hexdigest()[:8], 16) % 100000))
        picked = set(rng.choice(uniq_subjects, size=min(n_pick, len(uniq_subjects)), replace=False).tolist())
        sampled = sub[sub["_subject"].isin(picked)].reset_index(drop=True)
    else:
        n_pick = max(10, int(round(len(sub) * sample_fraction)))
        rng = np.random.default_rng(seed + (int(hashlib.md5(dataset_name.encode()).hexdigest()[:8], 16) % 100000))
        idx = np.sort(rng.choice(len(sub), size=min(n_pick, len(sub)), replace=False))
        sampled = sub.iloc[idx].reset_index(drop=True)
        sampled["_subject"] = ""

    tmp = out_csv.with_suffix(f".tmp.{os.getpid()}.csv")
    sampled.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    return out_csv


def _resolve_media(path_str: str, root_path: str) -> str:
    p = str(path_str).strip()
    if not p or os.path.isabs(p):
        return p
    return os.path.join(root_path, p) if root_path else p


# ---------------------------------------------------------------------------
# Fast modality-specific datasets for single-pass extraction
# ---------------------------------------------------------------------------

class _VideoOnlyDataset(Dataset):
    def __init__(self, csv_path: Path, root_path: str, num_frames: int = 48, fps: float = 8.0, size: int = 112):
        df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
        self.paths = [_resolve_media(p, root_path) for p in df["video_path"].tolist()]
        self.num_frames = int(num_frames)
        self.fps = float(fps)
        self.size = int(size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        import av
        av.logging.set_level(av.logging.PANIC)
        path = self.paths[idx]
        try:
            with av.open(path) as container:
                if not container.streams.video:
                    return idx, None
                stream = container.streams.video[0]
                stream.thread_count = 1
                src_fps = float(stream.average_rate) if stream.average_rate else 25.0
                target_dur = self.num_frames / self.fps
                max_src = max(1, int(round(target_dur * src_fps)) + 2)
                # Precompute target frame indices when stream duration is known to skip unneeded RGB conversions.
                est_frames = int(stream.frames or 0)
                if est_frames <= 0 and stream.duration and stream.time_base:
                    est_frames = int(round(float(stream.duration * stream.time_base) * src_fps))
                if est_frames > 0:
                    total_cap = min(est_frames, max_src)
                    avail_dur = total_cap / max(src_fps, 1.0)
                    if avail_dur >= target_dur:
                        times = np.linspace(0.0, target_dur, self.num_frames, endpoint=False)
                        pick = np.clip(np.rint(times * src_fps).astype(int), 0, total_cap - 1)
                    else:
                        n_valid = max(1, min(self.num_frames, int(round(avail_dur * self.fps))))
                        pick = np.clip(np.linspace(0, total_cap - 1, n_valid).astype(int), 0, total_cap - 1)
                    need = set(pick.tolist())
                    max_need = max(need)
                    picked_map = {}
                    for i, f in enumerate(container.decode(stream)):
                        if i in need:
                            picked_map[i] = f.to_ndarray(format="rgb24")
                        if i >= max_need:
                            break
                    if not picked_map:
                        return idx, None
                    last_valid = max(picked_map.keys())
                    frames_sel = [picked_map.get(int(p), picked_map[last_valid]) for p in pick]
                else:
                    raw_frames = []
                    for i, f in enumerate(container.decode(stream)):
                        raw_frames.append(f.to_ndarray(format="rgb24"))
                        if i + 1 >= max_src:
                            break
                    if not raw_frames:
                        return idx, None
                    total = len(raw_frames)
                    avail_dur = total / max(src_fps, 1.0)
                    if avail_dur >= target_dur:
                        times = np.linspace(0.0, target_dur, self.num_frames, endpoint=False)
                        pick = np.clip(np.rint(times * src_fps).astype(int), 0, total - 1)
                    else:
                        n_valid = max(1, min(self.num_frames, int(round(avail_dur * self.fps))))
                        pick = np.clip(np.linspace(0, total - 1, n_valid).astype(int), 0, total - 1)
                    frames_sel = [raw_frames[i] for i in pick]
            arr = np.stack(frames_sel, axis=0)  # [T_v, H, W, 3]
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)  # [T_v, 3, H, W]
            if t.shape[-2:] != (self.size, self.size):
                t = F.interpolate(t, size=(self.size, self.size), mode="bilinear", align_corners=False)
            t = t.permute(1, 0, 2, 3)  # [3, T_v, H, W]
            t = (t - IMAGENET_MEAN) / IMAGENET_STD
            if t.shape[1] < self.num_frames:
                pad = torch.zeros(3, self.num_frames - t.shape[1], self.size, self.size, dtype=t.dtype)
                t = torch.cat((t, pad), dim=1)
            return idx, t[:, : self.num_frames]
        except Exception:
            return idx, None


class _AudioOnlyDataset(Dataset):
    def __init__(self, csv_path: Path, root_path: str, sample_rate: int = 16000, max_seconds: float = 6.0):
        df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
        self.paths = [_resolve_media(p, root_path) for p in df["audio_path"].tolist()]
        self.sample_rate = int(sample_rate)
        self.max_len = int(round(sample_rate * max_seconds))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        import soundfile as sf
        path = self.paths[idx]
        try:
            try:
                wav, sr = sf.read(path, dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                t = torch.from_numpy(wav)
            except Exception:
                import torchaudio
                t, sr = torchaudio.load(path)
                t = t.float().mean(dim=0)
            if sr != self.sample_rate:
                import torchaudio.functional as AF
                t = AF.resample(t.unsqueeze(0), sr, self.sample_rate).squeeze(0)
            if t.numel() < 160:
                return idx, None, 0
            if t.numel() > self.max_len:
                t = t[: self.max_len]
            valid_len = int(t.numel())
            # Match AudioLeJEPA / VALeJEPA per-clip layer norm over valid samples.
            t = (t - t.mean()) / (t.std(unbiased=False).clamp_min(1e-5))
            if valid_len < self.max_len:
                out = torch.zeros(self.max_len, dtype=torch.float32)
                out[:valid_len] = t
            else:
                out = t
            return idx, out, valid_len
        except Exception:
            return idx, None, 0


class _IndexedVA(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        return idx, self.ds[idx]


def _collate_video(batch):
    good = [(i, x) for i, x in batch if x is not None]
    if not good:
        return [], None
    return [i for i, _ in good], torch.stack([x for _, x in good], dim=0)


def _collate_audio(batch):
    good = [(i, x, l) for i, x, l in batch if x is not None and l > 0]
    if not good:
        return [], None, None
    return (
        [i for i, _, _ in good],
        torch.stack([x for _, x, _ in good], dim=0),
        torch.tensor([l for _, _, l in good], dtype=torch.long),
    )


def _collate_va(batch):
    from datasets.va_lejepa.collate import collate_views
    good = [(i, s["global"]) for i, s in batch if isinstance(s, dict) and "decode_error" not in s and "global" in s]
    if not good:
        return [], None
    return [i for i, _ in good], collate_views([v for _, v in good])


# ---------------------------------------------------------------------------
# Unified forward feature extraction across all 5 pretraining models
# ---------------------------------------------------------------------------

def _unwrap(m):
    while hasattr(m, "module"):
        m = m.module
    return m


def _pool_video_output(out: torch.Tensor) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        out = out[-1]
    if out.ndim == 3:
        return out.mean(dim=1)
    return out


def _forward_video_batch(model, x: torch.Tensor) -> dict[str, np.ndarray]:
    raw = _unwrap(model)
    if hasattr(raw, "encode") and callable(raw.encode):
        z = raw.encode(x)
    else:
        # MultiSeqWrapper (pretrain_v) or VisionTransformer
        try:
            z = raw(x)
        except Exception:
            z = raw([x])[0]
    z = _pool_video_output(z)
    return {"v": z.float().cpu().numpy()}


def _forward_audio_batch(model, wav: torch.Tensor, lengths: torch.Tensor) -> dict[str, np.ndarray]:
    raw = _unwrap(model)
    if hasattr(raw, "encoder") and hasattr(raw.encoder, "backbone"):
        # AudioLeJEPA
        z = raw.encoder(wav, lengths)
    elif hasattr(raw, "encoder") and hasattr(raw.encoder, "extract_features"):
        # AudioJEPA (pretrain_a)
        feats, pad_mask = raw.encoder.extract_features(wav, lengths, pool=False)
        valid = (~pad_mask).unsqueeze(-1).float() if pad_mask is not None else torch.ones_like(feats[..., :1])
        z = (feats * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    elif hasattr(raw, "backbone") and hasattr(raw, "default_pooling"):
        z = raw(wav, lengths)
    elif hasattr(raw, "extract_features"):
        # Raw AudioBackbone (official emotion2vec)
        feats, pad_mask = raw.extract_features(wav, lengths, pool=False)
        valid = (~pad_mask).unsqueeze(-1).float() if pad_mask is not None else torch.ones_like(feats[..., :1])
        z = (feats * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    else:
        out = raw(wav, lengths)
        if isinstance(out, tuple):
            feats, pad_mask = out[0], out[-1]
        else:
            feats, pad_mask = out, None
        valid = (~pad_mask).unsqueeze(-1).float() if pad_mask is not None else torch.ones_like(feats[..., :1])
        z = (feats * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    return {"a": z.float().cpu().numpy()}


def _forward_va_batch(model, view: dict, va_branch: str, include_unimodal: bool) -> dict[str, np.ndarray]:
    raw = _unwrap(model)
    out = {}
    if getattr(raw, "bridge", "concat_transformer") == "bicross_bottleneck":
        rep = raw.encode_view(view, return_dict=True)
        fused = rep[va_branch]
        out["va"] = fused["pooled"].float().cpu().numpy()
        if include_unimodal:
            # Extract raw V and A encoder pooled features from the SAME forward pass!
            v_last = fused["v_tok_layers"][-1]  # [B, T, 49, 1024]
            v_pad = view.get("video_padding_mask")
            v_frame = v_last.mean(dim=2)  # [B, T, 1024]
            if v_pad is not None:
                vm = (~v_pad).unsqueeze(-1).float()
                v_pool = (v_frame * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
            else:
                v_pool = v_frame.mean(dim=1)
            a_last = fused["a_tok_layers"][-1]  # [B, L_a, 1024]
            a_len = view.get("audio_lengths")
            if a_len is not None:
                backbone = getattr(getattr(raw, "audio_encoder", None), "backbone", None)
                if backbone is not None and hasattr(backbone, "token_lengths"):
                    a_steps = backbone.token_lengths(a_len).clamp(1, a_last.shape[1])
                else:
                    a_steps = (a_len.float() / 320.0).ceil().long().clamp(1, a_last.shape[1])
                arange = torch.arange(a_last.shape[1], device=a_last.device).unsqueeze(0)
                am = (arange < a_steps.unsqueeze(1)).unsqueeze(-1).float()
                a_pool = (a_last * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)
            else:
                a_pool = a_last.mean(dim=1)
            out["v"] = v_pool.float().cpu().numpy()
            out["a"] = a_pool.float().cpu().numpy()
    else:
        if include_unimodal:
            from models.va_lejepa.encoders import video_token_output, audio_token_output
            from models.va_lejepa.temporal_alignment import align_audio_to_video
            video = video_token_output(raw.video_encoder, view)
            audio = audio_token_output(raw.audio_encoder, view, raw.sample_rate, False)
            aligned = align_audio_to_video(
                video, audio,
                torch.zeros_like(view["start_time"], dtype=torch.float64),
                (view["end_time"] - view["start_time"]).double(),
            )
            out["va"] = raw.fusion_adapters[va_branch](aligned, raw.input_adapters[va_branch]).float().cpu().numpy()
            vm = (~video.padding_mask).unsqueeze(-1).float()
            out["v"] = ((video.tokens.mean(dim=2) * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)).float().cpu().numpy()
            am = (~audio.padding_mask).unsqueeze(-1).float()
            out["a"] = ((audio.tokens * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)).float().cpu().numpy()
        else:
            out["va"] = raw.encode_view(view)[va_branch].float().cpu().numpy()
    return out


def _extract_dataset_features(
    model,
    modality: str,
    csv_path: Path,
    root_path: str,
    cfg: dict,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, np.ndarray]:
    """Single-pass (optionally DDP-sharded) feature extraction for one dataset."""
    bs = int(cfg.get("batch_size", 16))
    nw = int(cfg.get("num_workers", 8))
    va_branch = str(cfg.get("va_branch", "feature"))
    include_unimodal = bool(cfg.get("include_unimodal", True))
    v_frames = int(cfg.get("video_frames", 48))
    v_fps = float(cfg.get("video_fps", 8))
    v_size = int(cfg.get("video_size", 112))
    a_sec = float(cfg.get("audio_seconds", 6.0))
    sr = int(cfg.get("sample_rate", 16000))

    if modality == "video":
        full_ds = _VideoOnlyDataset(csv_path, root_path, num_frames=v_frames, fps=v_fps, size=v_size)
        collate_fn = _collate_video
    elif modality == "audio":
        full_ds = _AudioOnlyDataset(csv_path, root_path, sample_rate=sr, max_seconds=a_sec)
        collate_fn = _collate_audio
    elif modality == "audio-video":
        from datasets.va_lejepa.dataset import VALeJEPADataset
        raw_model = _unwrap(model)
        short_full = bool(cfg.get("short_video_full_frames", getattr(raw_model, "bridge", "") == "bicross_bottleneck"))
        settings = dict(
            datasets=[str(csv_path)], root=root_path, sample_rate=sr, local_views=0,
            global_seconds=v_frames / v_fps, local_seconds=2.0, video_fps=v_fps,
            short_video_full_frames=short_full,
            video_frames_global=v_frames, video_frames_local=16, video_global_size=v_size,
            short_policy="zero_pad", minimum_seconds=0.1, normalize_audio=True,
            load_landmarks=False, on_decode_error="skip",
            sync=dict(
                strict=True, require_same_source_id=True, require_same_start=True,
                require_same_duration=True, duration_tolerance_seconds=0.5,
                duration_tolerance_frames=2, offset_tolerance_seconds=0.1, on_mismatch="error",
            ),
        )
        full_ds = _IndexedVA(VALeJEPADataset(settings, training=False))
        collate_fn = _collate_va
    else:
        raise ValueError(f"Unsupported modality: {modality}")

    n_total = len(full_ds)
    shard_indices = list(range(rank, n_total, world_size))
    shard_ds = Subset(full_ds, shard_indices) if world_size > 1 else full_ds
    loader = DataLoader(
        shard_ds, batch_size=bs, shuffle=False, num_workers=nw,
        collate_fn=collate_fn, pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    local_chunks: dict[str, list[tuple[list[int], np.ndarray]]] = defaultdict(list)
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for batch in loader:
            if modality == "video":
                idxs, x = batch
                if not idxs:
                    continue
                x = x.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = _forward_video_batch(model, x)
            elif modality == "audio":
                idxs, wav, lens = batch
                if not idxs:
                    continue
                wav = wav.to(device, non_blocking=True)
                lens = lens.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = _forward_audio_batch(model, wav, lens)
            else:
                from datasets.va_lejepa.collate import to_device
                idxs, view = batch
                if not idxs:
                    continue
                view = to_device(view, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = _forward_va_batch(model, view, va_branch, include_unimodal)
            for k, arr in out.items():
                local_chunks[k].append((idxs, arr))

    # Gather across DDP ranks onto rank 0.
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(dict(local_chunks), gathered, dst=0)
        if rank != 0:
            return {}
        merged_chunks: dict[str, list[tuple[list[int], np.ndarray]]] = defaultdict(list)
        for part in gathered:
            for k, lst in part.items():
                merged_chunks[k].extend(lst)
    else:
        merged_chunks = local_chunks

    result: dict[str, np.ndarray] = {}
    for k, lst in merged_chunks.items():
        if not lst:
            continue
        dim = lst[0][1].shape[1]
        mat = np.full((n_total, dim), np.nan, dtype=np.float32)
        for idxs, arr in lst:
            mat[idxs] = arr
        result[k] = mat
    return result


# ---------------------------------------------------------------------------
# Exact reuse of all 13 METRIC/ scores per (dataset, stream)
# ---------------------------------------------------------------------------

def _extract_labels(df: pd.DataFrame, task: dict) -> tuple[np.ndarray, np.ndarray]:
    col = task["label_column"].strip()
    scol = col + "_split"
    if scol in df.columns:
        active = df[scol].str.strip().eq("0") & df[col].notna() & df[col].str.strip().ne("")
    elif "split" in df.columns:
        active = df["split"].str.strip().eq("0") & df[col].notna() & df[col].str.strip().ne("")
    else:
        active = df[col].notna() & df[col].str.strip().ne("")

    ttype = task["task_type"].strip()
    if ttype == "multi_label_classification":
        num_c = int(task["num_class"])
        y = np.zeros((len(df), num_c), dtype=np.int8)
        act = active.to_numpy().copy()
        for i, raw in enumerate(df[col].to_numpy()):
            if not act[i]:
                continue
            try:
                toks = [int(t) - 1 for t in str(raw).split("|") if t.strip()]
                if not toks or min(toks) < 0 or max(toks) >= num_c:
                    raise ValueError
                y[i, toks] = 1
            except Exception:
                act[i] = False
        return y, act

    v = pd.to_numeric(df[col], errors="coerce")
    act = active.to_numpy() & np.isfinite(v.to_numpy(float))
    if ttype == "classification":
        num_c = int(task["num_class"])
        act = act & v.between(1, num_c).to_numpy() & ((v % 1) == 0).to_numpy()
        return (v.fillna(1).to_numpy(float) - 1).astype(int), act
    return v.fillna(0).to_numpy(float), act


def _build_fold_ids(df: pd.DataFrame, valid: np.ndarray, dataset_name: str, seed: int) -> np.ndarray:
    fold_ids = np.full(len(df), -1, dtype=np.int8)
    ids = np.flatnonzero(valid)
    is_grouped = ("临床" in dataset_name) or dataset_name.endswith(("_LV", "_LA"))
    groups = None
    if is_grouped:
        if "_subject" in df.columns and (df["_subject"].iloc[ids] != "").all():
            groups = df["_subject"].to_numpy()
        else:
            for col in ("video_path", "audio_path"):
                if col in df.columns and (df[col].iloc[ids] != "").all():
                    groups = np.asarray([_subject_id(p) for p in df[col].tolist()], dtype=object)
                    break
    if groups is not None and len(np.unique(groups[ids])) >= 2:
        n_splits = min(5, len(np.unique(groups[ids])))
        splits = GroupKFold(n_splits=n_splits).split(ids, groups=groups[ids])
    else:
        splits = KFold(n_splits=5, shuffle=True, random_state=seed).split(ids)
    for f, (_, va) in enumerate(splits):
        fold_ids[ids[va]] = f
    return fold_ids


def _init_metric_worker() -> None:
    """Limit per-worker BLAS threads before heavy numerical ops run."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _parc_capped(reduced: np.ndarray, yt: np.ndarray, seed: int, max_n: int = 2000) -> float:
    """Exact PARC on PCA-32, capped via unbiased stratified sampling to <=max_n rows."""
    n = len(yt)
    if n <= max_n:
        return float(metric_extra.parc(reduced, yt))
    rng = np.random.default_rng(seed)
    classes, inv = np.unique(yt, return_inverse=True)
    n_cls = len(classes)
    if n_cls < 2:
        return np.nan
    c_indices = [np.flatnonzero(inv == c) for c in range(n_cls)]
    counts = np.asarray([len(idx) for idx in c_indices], dtype=np.int64)
    # Exact largest-remainder stratified quotas summing to min(max_n, n).
    target = min(max_n, n)
    raw = counts * (target / float(n))
    quotas = np.minimum(counts, np.maximum(np.floor(raw).astype(np.int64), np.minimum(counts, 2)))
    while quotas.sum() > target:
        over = np.flatnonzero(quotas > np.minimum(counts, 2))
        if len(over) == 0:
            over = np.flatnonzero(quotas > 1)
        if len(over) == 0:
            break
        drop_c = over[np.argmax(quotas[over] - raw[over])]
        quotas[drop_c] -= 1
    rem = int(target - quotas.sum())
    if rem > 0:
        headroom = counts - quotas
        frac = np.where(headroom > 0, raw - quotas, -np.inf)
        for c in np.argsort(-frac):
            if rem <= 0:
                break
            add = min(rem, int(headroom[c]))
            if add > 0:
                quotas[c] += add
                rem -= add
    picks = [rng.choice(c_indices[c], size=int(quotas[c]), replace=False) for c in range(n_cls) if quotas[c] > 0]
    sel = np.sort(np.concatenate(picks))
    return float(metric_extra.parc(reduced[sel], yt[sel]))


def _score_nonprobe_job(payload: tuple) -> list[dict]:
    """Worker: compute 10 non-probe METRIC/ scores (sharing SVD per mask; PARC capped at N<=2000)."""
    _init_metric_worker()
    dataset_name, stream_name, csv_path, x, tasks, seed, tag = payload

    df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
    valid = np.isfinite(x).all(axis=1)
    if valid.sum() < 5:
        return []

    rows = []
    shared_cache = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for task in tasks:
            t0 = time.perf_counter()
            y, active = _extract_labels(df, task)
            active = active & valid
            idx = np.flatnonzero(active)
            ttype = task["task_type"].strip()
            tid = task["task_id"].strip()
            row = {
                "tag": tag,
                "stream": stream_name,
                "dataset": dataset_name,
                "task_id": tid,
                "scope": task["scope"].strip(),
                "task_type": ttype,
                "n_sample": int(len(idx)),
                "n_valid_dataset": int(valid.sum()),
            }
            for m in ALL_METRICS:
                row[m] = np.nan
            if len(idx) < 5 or (ttype == "classification" and len(np.unique(y[active])) < 2):
                row["score_seconds"] = time.perf_counter() - t0
                rows.append(row)
                continue

            ckey = hashlib.sha256(np.packbits(active).tobytes()).hexdigest()
            if ckey not in shared_cache:
                try:
                    shared_cache[ckey] = metric_score20.Shared(x, idx)
                except Exception:
                    shared_cache[ckey] = None
            sh = shared_cache[ckey]
            if sh is None:
                row["score_seconds"] = time.perf_counter() - t0
                rows.append(row)
                continue
            yt = y[active]
            t_seed = seed + (int(hashlib.md5(tid.encode()).hexdigest()[:8], 16) % 100000)

            funcs = {
                "rankme": lambda: sh.rankme,
                "feature_variance": lambda: sh.variance,
                "top1_singular_energy": lambda: sh.energy,
                "logme": lambda: metric_score20.evidence(sh.u, sh.s, yt, ttype, sh.d),
                "hscore": lambda: sh.hscore(yt, ttype),
            }
            if ttype in ("classification", "regression"):
                funcs["label_cka"] = lambda: sh.label_cka(yt, ttype)
            if ttype == "classification":
                funcs.update(
                    parc_pca32=lambda: _parc_capped(sh.reduced, yt, t_seed, max_n=2000),
                    transrate=lambda: metric_extra.transrate(sh.x, yt),
                    gbc_pca32=lambda: metric_extra.gbc(sh.reduced, yt),
                    sfda_pca32=lambda: metric_extra.sfda(sh.reduced, yt),
                )

            for m, fn in funcs.items():
                try:
                    row[m] = float(fn())
                except Exception:
                    row[m] = np.nan
            row["score_seconds"] = time.perf_counter() - t0
            rows.append(row)
    return rows


def _score_fast_probes_group_cpu(payload: tuple) -> list[tuple[str, str, dict, float]]:
    """Worker: compute 5-fold ridge_probe + knn_probe for all tasks of one (dataset, stream).

    Grouping avoids pickling the feature matrix once per task and shares per-fold
    StandardScaler + kNN neighbor indices across tasks with the same active mask.
    """
    _init_metric_worker()
    from scipy.stats import mode as scipy_mode
    from sklearn.linear_model import Ridge, RidgeClassifier
    from sklearn.metrics import f1_score, mean_absolute_error
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    dataset_name, stream_name, csv_path, x, tasks, seed, tag = payload
    df = pd.read_csv(csv_path, dtype=str, low_memory=False).fillna("")
    valid = np.isfinite(x).all(axis=1)
    if valid.sum() < 5:
        return [(stream_name, t["task_id"].strip(), {}, 0.0) for t in tasks]

    fold_ids = _build_fold_ids(df, valid, dataset_name, seed)
    fold_cache = {}
    results = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for task in tasks:
            t0 = time.perf_counter()
            tid = task["task_id"].strip()
            y, active = _extract_labels(df, task)
            active = active & valid
            ttype = task["task_type"].strip()
            if active.sum() < 5 or (ttype == "classification" and len(np.unique(y[active])) < 2):
                results.append((stream_name, tid, {}, time.perf_counter() - t0))
                continue

            names = ["ridge_probe"] + ([] if ttype == "multi_label_classification" else ["knn_probe"])
            preds = {k: np.full_like(y, np.nan, dtype=float) for k in names}
            for f in range(5):
                tr = active & (fold_ids != f)
                va = active & (fold_ids == f)
                if not va.any() or tr.sum() < 2 or (ttype == "classification" and len(np.unique(y[tr])) < 2):
                    continue
                fkey = (hashlib.sha256(np.packbits(tr).tobytes()).hexdigest(), hashlib.sha256(np.packbits(va).tobytes()).hexdigest())
                entry = fold_cache.get(fkey)
                if entry is None:
                    scaler = StandardScaler().fit(x[tr])
                    entry = {"x_tr": scaler.transform(x[tr]), "x_va": scaler.transform(x[va]), "nn_idx": None}
                    fold_cache[fkey] = entry
                x_tr, x_va = entry["x_tr"], entry["x_va"]
                y_tr = y[tr]
                try:
                    mdl = Ridge(alpha=1.0) if ttype == "regression" else RidgeClassifier(alpha=1.0)
                    if ttype == "multi_label_classification":
                        mdl = OneVsRestClassifier(mdl)
                    mdl.fit(x_tr, y_tr)
                    preds["ridge_probe"][va] = mdl.predict(x_va)
                except Exception:
                    pass
                if "knn_probe" in preds:
                    try:
                        if entry["nn_idx"] is None:
                            nn = NearestNeighbors(n_neighbors=min(5, len(x_tr)), metric="cosine", algorithm="brute", n_jobs=1).fit(x_tr)
                            entry["nn_idx"] = nn.kneighbors(x_va, return_distance=False)
                        near = y_tr[entry["nn_idx"]]
                        preds["knn_probe"][va] = near.mean(axis=1) if ttype == "regression" else scipy_mode(near, axis=1, keepdims=False).mode
                    except Exception:
                        pass

            out = {}
            for name, pred in preds.items():
                if not np.isfinite(pred[active]).all():
                    out[name] = np.nan
                elif ttype == "regression":
                    out[name] = -float(mean_absolute_error(y[active], pred[active]))
                else:
                    out[name] = float(f1_score(y[active], pred[active], average="macro", zero_division=0))
            results.append((stream_name, tid, out, time.perf_counter() - t0))
    return results


def _gpu_linear_probe_5fold(
    x: np.ndarray,
    y: np.ndarray,
    active: np.ndarray,
    fold_ids: np.ndarray,
    ttype: str,
    device: torch.device,
) -> float:
    """Exact L2-regularized (C=1.0) linear_probe on GPU via PyTorch L-BFGS / near-OLS ridge."""
    from sklearn.metrics import f1_score, mean_absolute_error

    if active.sum() < 5 or (ttype == "classification" and len(np.unique(y[active])) < 2):
        return float("nan")
    pred = np.full_like(y, np.nan, dtype=float)
    use_dev = device if device.type == "cuda" else torch.device("cpu")

    for f in range(5):
        tr = active & (fold_ids != f)
        va = active & (fold_ids == f)
        if not va.any() or tr.sum() < 2 or (ttype == "classification" and len(np.unique(y[tr])) < 2):
            continue
        x_tr_np = np.asarray(x[tr], dtype=np.float32)
        x_va_np = np.asarray(x[va], dtype=np.float32)
        mu = x_tr_np.mean(axis=0, keepdims=True)
        sd = x_tr_np.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        x_tr = torch.from_numpy((x_tr_np - mu) / sd).to(use_dev)
        x_va = torch.from_numpy((x_va_np - mu) / sd).to(use_dev)
        n_tr = x_tr.shape[0]

        if ttype == "regression":
            y_tr = torch.from_numpy(np.asarray(y[tr], dtype=np.float32)).to(use_dev).unsqueeze(1)
            with torch.no_grad():
                y_mean = y_tr.mean(dim=0, keepdim=True)
                y_c = y_tr - y_mean
                d_feat = x_tr.shape[1]
                # Near-OLS linear probe (alpha=1e-4) distinct from ridge_probe (alpha=1.0).
                alpha = 1e-4
                if n_tr >= d_feat:
                    gram = x_tr.T @ x_tr + alpha * torch.eye(d_feat, device=use_dev, dtype=torch.float32)
                    w = torch.linalg.solve(gram, x_tr.T @ y_c)
                else:
                    gram = x_tr @ x_tr.T + alpha * torch.eye(n_tr, device=use_dev, dtype=torch.float32)
                    w = x_tr.T @ torch.linalg.solve(gram, y_c)
                p_va = (x_va @ w + y_mean).squeeze(1).cpu().numpy()
            pred[va] = p_va
        elif ttype == "classification":
            classes, y_idx = np.unique(y[tr], return_inverse=True)
            n_cls = len(classes)
            if n_cls == 2:
                # Single-vector binary logistic regression matches sklearn LogisticRegression(C=1.0) exactly.
                y_bin = torch.from_numpy(y_idx.astype(np.float32)).to(use_dev)
                w = torch.zeros((x_tr.shape[1],), device=use_dev, dtype=torch.float32, requires_grad=True)
                b = torch.zeros((), device=use_dev, dtype=torch.float32, requires_grad=True)
                opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    logits = x_tr @ w + b
                    loss = F.binary_cross_entropy_with_logits(logits, y_bin, reduction="mean") + (0.5 / n_tr) * (w * w).sum()
                    loss.backward()
                    return loss

                opt.step(closure)
                with torch.no_grad():
                    p_idx = ((x_va @ w + b) > 0.0).long().cpu().numpy()
            else:
                y_tr = torch.from_numpy(y_idx.astype(np.int64)).to(use_dev)
                w = torch.zeros((x_tr.shape[1], n_cls), device=use_dev, dtype=torch.float32, requires_grad=True)
                b = torch.zeros((n_cls,), device=use_dev, dtype=torch.float32, requires_grad=True)
                opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    logits = x_tr @ w + b
                    loss = F.cross_entropy(logits, y_tr, reduction="mean") + (0.5 / n_tr) * (w * w).sum()
                    loss.backward()
                    return loss

                opt.step(closure)
                with torch.no_grad():
                    p_idx = (x_va @ w + b).argmax(dim=1).cpu().numpy()
            pred[va] = classes[p_idx]
        else:  # multi_label_classification: solve all K OvR binary classifiers simultaneously on GPU!
            y_tr_np = np.asarray(y[tr], dtype=np.float32)
            n_k = y_tr_np.shape[1]
            y_tr = torch.from_numpy(y_tr_np).to(use_dev)
            w = torch.zeros((x_tr.shape[1], n_k), device=use_dev, dtype=torch.float32, requires_grad=True)
            b = torch.zeros((n_k,), device=use_dev, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                logits = x_tr @ w + b
                loss = F.binary_cross_entropy_with_logits(logits, y_tr, reduction="mean") * n_k + (0.5 / n_tr) * (w * w).sum()
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                p_va = ((x_va @ w + b) > 0.0).float().cpu().numpy()
            pred[va] = p_va

    if not np.isfinite(pred[active]).all():
        return float("nan")
    if ttype == "regression":
        return -float(mean_absolute_error(y[active], pred[active]))
    return float(f1_score(y[active], pred[active], average="macro", zero_division=0))


DOWN_PLOT_SPECS = [
    ("rankme", "↑"),
    ("feature_variance", "↑"),
    ("top1_singular_energy", "↓"),
    ("logme", "↑"),
    ("hscore", "↑"),
    ("parc_pca32", "↑"),
    ("transrate", "↑"),
    ("gbc_pca32", "↑"),
    ("sfda_pca32", "↑"),
    ("label_cka", "↑"),
    ("ridge_cls_f1", "↑"),
    ("linear_cls_f1", "↑"),
    ("knn_cls_f1", "↑"),
    ("ridge_reg_mae", "↓"),
    ("linear_reg_mae", "↓"),
    ("knn_reg_mae", "↓"),
]


def _parse_step_num(tag: str) -> int:
    m = re.search(r"(\d+)", str(tag))
    return int(m.group(1)) if m else 0


def _summarize_task_df(task_df: pd.DataFrame, tag: str, modality: str, sample_fraction: float,
                       n_clips: int, extract_sec: float, score_sec: float, total_sec: float) -> list[dict]:
    summary_rows = []
    for stream_name, g in task_df.groupby("stream", sort=True):
        ds_means = g.groupby("dataset")[ALL_METRICS].mean()
        cls_g = g[g["task_type"] != "regression"]
        reg_g = g[g["task_type"] == "regression"]
        srow = {
            "tag": tag,
            "modality": modality,
            "stream": stream_name,
            "sample_fraction": sample_fraction,
            "n_datasets": int(g["dataset"].nunique()),
            "n_tasks": int(len(g)),
            "n_clips": n_clips,
            "extract_seconds": round(extract_sec, 2),
            "score_seconds": round(score_sec, 2),
            "total_seconds": round(total_sec, 2),
            "ridge_cls_f1": float(cls_g["ridge_probe"].mean()) if len(cls_g) and cls_g["ridge_probe"].notna().any() else np.nan,
            "linear_cls_f1": float(cls_g["linear_probe"].mean()) if len(cls_g) and cls_g["linear_probe"].notna().any() else np.nan,
            "knn_cls_f1": float(cls_g["knn_probe"].mean()) if len(cls_g) and cls_g["knn_probe"].notna().any() else np.nan,
            "ridge_reg_mae": float(-reg_g["ridge_probe"].mean()) if len(reg_g) and reg_g["ridge_probe"].notna().any() else np.nan,
            "linear_reg_mae": float(-reg_g["linear_probe"].mean()) if len(reg_g) and reg_g["linear_probe"].notna().any() else np.nan,
            "knn_reg_mae": float(-reg_g["knn_probe"].mean()) if len(reg_g) and reg_g["knn_probe"].notna().any() else np.nan,
        }
        mixed_probe_units = (len(cls_g) > 0) and (len(reg_g) > 0)
        for m in ALL_METRICS:
            if mixed_probe_units and m in {"ridge_probe", "linear_probe", "knn_probe"}:
                # Never mix classification F1 and regression -MAE into one mean; use *_cls_f1 / *_reg_mae.
                srow[f"{m}_task_mean"] = np.nan
                srow[f"{m}_ds_mean"] = np.nan
            else:
                srow[f"{m}_task_mean"] = float(g[m].mean()) if g[m].notna().any() else np.nan
                srow[f"{m}_ds_mean"] = float(ds_means[m].mean()) if ds_means[m].notna().any() else np.nan
        summary_rows.append(srow)
    return summary_rows


def _write_down_metric_files(logs_dir: Path, step_num: int, summary_rows: list[dict]) -> None:
    """Upsert rows into logs/down_metric.csv (positive cls_f1 & reg_mae) and re-render logs/down_metric.png."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = logs_dir / "down_metric.csv"
    png_path = logs_dir / "down_metric.png"
    metric_cols = [m for m, _ in DOWN_PLOT_SPECS]

    new_rows = []
    for srow in summary_rows:
        r = {"step": int(step_num), "stream": srow["stream"]}
        for m in metric_cols:
            r[m] = srow[m] if m in srow else srow.get(f"{m}_task_mean", np.nan)
        r["extract_seconds"] = srow.get("extract_seconds", np.nan)
        r["score_seconds"] = srow.get("score_seconds", np.nan)
        new_rows.append(r)
    new_df = pd.DataFrame(new_rows)
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        old_df = pd.read_csv(csv_path)
        # Keep only compatible schema if migrating from earlier column layout.
        if "ridge_cls_f1" in old_df.columns:
            df = pd.concat([old_df, new_df], ignore_index=True)
            df = df.drop_duplicates(subset=["step", "stream"], keep="last")
        else:
            df = new_df
    else:
        df = new_df
    df["step"] = pd.to_numeric(df["step"], errors="coerce").fillna(0).astype(int)
    df = df.sort_values(["step", "stream"]).reset_index(drop=True)
    cols = ["step", "stream", *metric_cols, "extract_seconds", "score_seconds"]
    df = df[[c for c in cols if c in df.columns]]
    tmp_csv = csv_path.with_suffix(f".tmp.{os.getpid()}.csv")
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, csv_path)

    # Plot 4x4 grid (10 representation metrics + 3 cls_f1↑ + 3 reg_mae↓) into logs/down_metric.png.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 4, figsize=(17.6, 12.0), dpi=130)
        axes_flat = axes.ravel()
        palette = {"va": "#1f77b4", "v": "#ff7f0e", "a": "#2ca02c"}
        streams = sorted(df["stream"].dropna().unique().tolist())

        for idx, (m, direction) in enumerate(DOWN_PLOT_SPECS):
            ax = axes_flat[idx]
            for st in streams:
                sub = df[df["stream"] == st].sort_values("step")
                ys = pd.to_numeric(sub[m], errors="coerce")
                valid = ys.notna()
                if valid.any():
                    ax.plot(
                        sub.loc[valid, "step"], ys.loc[valid],
                        marker="o", linewidth=1.8, markersize=4.5,
                        color=palette.get(st), label=st,
                    )
            ax.set_title(f"{m} ({direction})", fontsize=10, fontweight="bold")
            ax.set_xlabel("step", fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.tick_params(labelsize=8)
            if len(streams) > 1 or idx == 0:
                ax.legend(fontsize=8, frameon=False)

        fig.suptitle(f"Downstream 20% Metrics ({len(df['step'].unique())} checkpoints)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        tmp_png = png_path.with_suffix(f".tmp.{os.getpid()}.png")
        fig.savefig(tmp_png)
        plt.close(fig)
        os.replace(tmp_png, png_path)
    except Exception as exc:
        LOGGER.warning("Failed to render %s: %s", png_path, exc)


# ---------------------------------------------------------------------------
# Main public hook for all 5 pretraining apps
# ---------------------------------------------------------------------------

def run_pretrain_metric_eval(
    model,
    modality: str,
    args: dict,
    out_dir: str | Path,
    tag: str,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    step_num: int | None = None,
) -> dict | None:
    """Run periodic frozen-representation evaluation if `args['metric_eval']['tasks']` is non-empty.

    Safe under DDP (all ranks participate in feature extraction, rank 0 scores & writes CSVs).
    Restores model train/eval state before returning.
    """
    cfg = args.get("metric_eval") or {}
    tasks_list = cfg.get("tasks") or []
    if not tasks_list:
        return None

    t_total_start = time.perf_counter()
    selected, by_dataset, roots = _resolve_tasks(cfg)
    sample_fraction = float(cfg.get("sample_fraction", 0.20))
    seed = int(cfg.get("seed", 42))
    cache_dir = Path(cfg.get("cache_dir", "ai_cache/pretrain_metric_eval"))
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    # Rank 0 prepares deterministic 20% sampled CSVs first, then syncs.
    sampled_csvs: dict[str, Path] = {}
    if rank == 0:
        for ds_name, ds_tasks in sorted(by_dataset.items()):
            sampled_csvs[ds_name] = _prepare_sampled_dataset(ds_name, ds_tasks, sample_fraction, seed, cache_dir)
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        obj_list = [sampled_csvs]
        dist.broadcast_object_list(obj_list, src=0)
        sampled_csvs = obj_list[0]

    raw = _unwrap(model)
    prev_modes = [(m, m.training) for m in raw.modules()]
    raw.eval()
    t_ext_start = time.perf_counter()
    feats_by_ds: dict[str, dict[str, np.ndarray]] = {}
    try:
        for ds_name in sorted(by_dataset.keys()):
            root_path = roots.get(ds_name, roots.get(by_dataset[ds_name][0]["csv_path"], ""))
            feats_by_ds[ds_name] = _extract_dataset_features(
                raw, modality, sampled_csvs[ds_name], root_path, cfg, device, rank, world_size
            )
    finally:
        for mod, was_tr in prev_modes:
            mod.train(was_tr)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    extract_sec = time.perf_counter() - t_ext_start

    # Prepare file-based sync marker so non-rank-0 never hits NCCL barrier timeout during CPU scoring.
    eval_dir = Path(out_dir) / "metric_eval"
    done_marker = eval_dir / f".sync_{tag}.done"
    if rank == 0:
        eval_dir.mkdir(parents=True, exist_ok=True)
        if done_marker.exists():
            done_marker.unlink()
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()

    summary_rows = []
    if rank == 0:
        marker_status = "err\n"
        try:
            t_score_start = time.perf_counter()
            nonprobe_jobs = []
            probe_group_jobs = []
            for ds_name, streams in feats_by_ds.items():
                for stream_name, mat in streams.items():
                    job = (ds_name, stream_name, str(sampled_csvs[ds_name]), mat, by_dataset[ds_name], seed, tag)
                    nonprobe_jobs.append(job)
                    probe_group_jobs.append(job)

            LOGGER.info(
                "[metric_eval] tag=%s extracted in %.1fs; scoring %d non-probe + %d grouped CPU probe jobs + GPU linear_probe (workers=%d)...",
                tag, extract_sec, len(nonprobe_jobs), len(probe_group_jobs), int(cfg.get("metric_workers", 16)),
            )
            metric_workers = max(1, int(cfg.get("metric_workers", 16)))
            all_rows = []
            probe_res = []
            if metric_workers == 1:
                for job in nonprobe_jobs:
                    all_rows.extend(_score_nonprobe_job(job))
                for job in probe_group_jobs:
                    probe_res.extend(_score_fast_probes_group_cpu(job))
            else:
                mp_ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=min(metric_workers, max(len(nonprobe_jobs) + len(probe_group_jobs), 1)),
                    mp_context=mp_ctx,
                    initializer=_init_metric_worker,
                ) as ex:
                    fut_np = ex.map(_score_nonprobe_job, nonprobe_jobs)
                    fut_pr = ex.map(_score_fast_probes_group_cpu, probe_group_jobs)
                    for part in fut_np:
                        all_rows.extend(part)
                    for part in fut_pr:
                        probe_res.extend(part)

            row_map = {(r["stream"], r["task_id"]): r for r in all_rows}
            for stream_name, tid, vals, sec in probe_res:
                r = row_map.get((stream_name, tid))
                if r is not None:
                    r.update(vals)
                    r["score_seconds"] = float(r.get("score_seconds", 0.0)) + sec

            # Exact GPU L2 linear_probe across all (dataset, stream, task) on rank 0 (~100x faster than CPU).
            ds_dfs = {ds_name: pd.read_csv(sampled_csvs[ds_name], dtype=str, low_memory=False).fillna("") for ds_name in feats_by_ds}
            for ds_name, streams in feats_by_ds.items():
                df_ds = ds_dfs[ds_name]
                for stream_name, mat in streams.items():
                    valid = np.isfinite(mat).all(axis=1)
                    if valid.sum() < 5:
                        continue
                    fold_ids = _build_fold_ids(df_ds, valid, ds_name, seed)
                    for task in by_dataset[ds_name]:
                        t_lp = time.perf_counter()
                        tid = task["task_id"].strip()
                        y, active = _extract_labels(df_ds, task)
                        active = active & valid
                        try:
                            lp_val = _gpu_linear_probe_5fold(mat, y, active, fold_ids, task["task_type"].strip(), device)
                        except Exception:
                            lp_val = float("nan")
                        r = row_map.get((stream_name, tid))
                        if r is not None:
                            r["linear_probe"] = lp_val
                            r["score_seconds"] = float(r.get("score_seconds", 0.0)) + (time.perf_counter() - t_lp)
            if device.type == "cuda":
                torch.cuda.empty_cache()

            score_sec = time.perf_counter() - t_score_start
            total_sec = time.perf_counter() - t_total_start

            task_df = pd.DataFrame(all_rows)
            task_csv = eval_dir / f"{tag}_tasks.csv"
            tmp_task = task_csv.with_suffix(f".tmp.{os.getpid()}.csv")
            task_df.to_csv(tmp_task, index=False)
            os.replace(tmp_task, task_csv)

            n_clips = int(sum(int(np.isfinite(next(iter(s.values()))).all(axis=1).sum()) for s in feats_by_ds.values() if s))
            if len(task_df) > 0:
                summary_rows = _summarize_task_df(task_df, tag, modality, sample_fraction, n_clips, extract_sec, score_sec, total_sec)
            else:
                LOGGER.warning("[metric_eval] tag=%s produced zero valid task rows", tag)
                summary_rows = []
            for srow in summary_rows:
                LOGGER.info(
                    "[metric_eval] tag=%s stream=%s clips=%d tasks=%d extract=%.1fs score=%.1fs | "
                    "rankme=%.2f cls_f1(lin/ridge/knn)=%.3f/%.3f/%.3f reg_mae(lin/ridge/knn)=%.3f/%.3f/%.3f hscore=%.3f cka=%.4f",
                    tag, srow["stream"], n_clips, srow["n_tasks"], extract_sec, score_sec,
                    srow["rankme_task_mean"], srow["linear_cls_f1"], srow["ridge_cls_f1"], srow["knn_cls_f1"],
                    srow["linear_reg_mae"], srow["ridge_reg_mae"], srow["knn_reg_mae"],
                    srow["hscore_task_mean"], srow["label_cka_task_mean"],
                )

            if summary_rows:
                summary_csv = eval_dir / "summary.csv"
                sum_df = pd.DataFrame(summary_rows)
                if summary_csv.is_file():
                    old = pd.read_csv(summary_csv)
                    sum_df = pd.concat([old, sum_df], ignore_index=True)
                    sum_df = sum_df.drop_duplicates(subset=["tag", "stream"], keep="last")
                tmp_sum = summary_csv.with_suffix(f".tmp.{os.getpid()}.csv")
                sum_df.to_csv(tmp_sum, index=False)
                os.replace(tmp_sum, summary_csv)

                resolved_step = _parse_step_num(tag) if step_num is None else int(step_num)
                _write_down_metric_files(Path(out_dir) / "logs", resolved_step, summary_rows)
            marker_status = "ok\n"
        finally:
            tmp_marker = done_marker.with_name(f".{done_marker.name}.tmp.{os.getpid()}")
            tmp_marker.write_text(marker_status, encoding="utf-8")
            os.replace(tmp_marker, done_marker)
    elif world_size > 1 and dist.is_available() and dist.is_initialized():
        while not done_marker.exists():
            time.sleep(0.5)
        if done_marker.read_text(encoding="utf-8").strip() != "ok":
            raise RuntimeError(f"metric_eval failed on rank 0 (tag={tag})")

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()
        if rank == 0 and done_marker.exists():
            done_marker.unlink()
    return {"extract_seconds": extract_sec, "summary": summary_rows} if rank == 0 else None


# ---------------------------------------------------------------------------
# Standalone CLI for testing any v / a / va checkpoint directly
# ---------------------------------------------------------------------------

def _load_ckpt_model(modality: str, ckpt_path: Path, cfg: dict, device: torch.device):
    import main as metric_main  # METRIC/main.py
    mc = {
        "video_size": int(cfg.get("video_size", 112)),
        "video_frames": int(cfg.get("video_frames", 48)),
        "video_fps": int(cfg.get("video_fps", 8)),
        "va_branch": str(cfg.get("va_branch", "feature")),
    }
    model, _, _ = metric_main.build_model(ckpt_path, modality, mc, device)
    return model


def _cli():
    import yaml
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s][%(asctime)s] %(message)s")
    p = argparse.ArgumentParser(description="Run 20% 13-metric pretrain evaluation on a V / A / VA checkpoint.")
    p.add_argument("--modality", required=True, choices=("video", "audio", "audio-video"))
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--tag", default=None)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--config", type=Path, default=ROOT / "CONFIGS/tasks/pretrain/metric_eval.yaml")
    p.add_argument("--sample-fraction", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--metric-workers", type=int, default=None)
    p.add_argument("--no-unimodal", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    # Optional DDP support when launched via torchrun --nproc_per_node=N.
    rank, world_size = 0, 1
    if "LOCAL_RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    eval_cfg = dict(raw_cfg.get("metric_eval", raw_cfg))
    if args.sample_fraction is not None:
        eval_cfg["sample_fraction"] = args.sample_fraction
    if args.batch_size is not None:
        eval_cfg["batch_size"] = args.batch_size
    if args.num_workers is not None:
        eval_cfg["num_workers"] = args.num_workers
    if args.metric_workers is not None:
        eval_cfg["metric_workers"] = args.metric_workers
    if args.no_unimodal:
        eval_cfg["include_unimodal"] = False

    t0 = time.perf_counter()
    model = _load_ckpt_model(args.modality, args.ckpt, eval_cfg, device)
    if rank == 0:
        LOGGER.info("Loaded %s checkpoint %s in %.1fs (world_size=%d)", args.modality, args.ckpt, time.perf_counter() - t0, world_size)
    tag = args.tag or args.ckpt.stem
    res = run_pretrain_metric_eval(
        model, args.modality, {"metric_eval": eval_cfg}, args.output, tag, device,
        rank=rank, world_size=world_size, step_num=args.step,
    )
    if rank == 0 and res and res.get("summary"):
        print(pd.DataFrame(res["summary"]).to_string(index=False))
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    _cli()
