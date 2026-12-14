"""Extract test-set features, MIL attention, and predictions for visualization.

Saves one atomic ``features.npy`` per finetuned run under
``OUTPUT/baselines/finetune/<model>/<route>/<task>/features.npy``.

Schema of ``np.load(path, allow_pickle=True).item()``:
  Common fields (both clip-level and instance-level tasks):
    - features:     float32 [N, D]  Penultimate representation feeding the final
                                    linear classifier (post-MIL + LayerNorm for
                                    instance-level; encoder readout for clip-level).
    - logits:       float32 [N, C]  Raw model logits (exact match to evaluation).
    - probs:        float32 [N, C]  Softmax / sigmoid probabilities (None for regression).
    - preds:        ndarray [N]     Predicted class indices, multi-label bits, or values.
    - labels:       ndarray [N]     Ground-truth targets.
    - ids:          ndarray [N]     Sample / session identifiers (aligned with infer.csv).
    - head_weight:  float32 [C, D]  Final linear layer weight matrix.
    - head_bias:    float32 [C]     Final linear layer bias vector.
    - meta:         dict            Model, task, modality, level, split, metrics, schema_version.
  Additional fields for instance-level (multi-clip MIL) tasks (level == 'instance'):
    - clip_features:          list[float16 [S_i, D]]  Per-sentence encoder embeddings.
    - clip_attention:         list[float32 [S_i]]     Per-sentence MIL attention weights.
    - clip_ids:               list[list[str]]         Per-sentence media paths.
    - encoder_mean_features:  float32 [N, D]          Unweighted mean of clip_features.

Usage:
  # Orchestrate across all 8 GPUs (skips existing features.npy and leavjepa-large):
  python -m BASELINES.extract_features --gpus 0 1 2 3 4 5 6 7 --scope all

  # Restrict to specific models/tasks or overwrite:
  python -m BASELINES.extract_features --gpus 2 3 --models wavlm-large --tasks mental/RESULT-total
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from BASELINES.common.data import MediaDataset, _csv_rows, configure_instances, read_rows
from BASELINES.common.experiments import mental_core_task_names, task_catalog, task_config
from BASELINES.common.launch import python_environment
from BASELINES.common.mental_precheck import MANIFEST as MENTAL_MANIFEST, load_mental_precheck
from BASELINES.common.paths import OUTPUT_ROOT, ROOT, path as resolve_path
from BASELINES.common.runtime import evaluation_rng, load_config, load_file, move
from BASELINES.finetune.trainer import metrics_for
from datasets.audio_jepa.finetune_dataset import AudioCSVDataset
from datasets.common.instances import sample_sentence_indices, sentence_windows
from datasets.common.paths import get_dataset_paths
from datasets.va_lejepa.pair_filter import _media_readable, paired_media_readable
from utils.finetune_catalog import read_tasks
from utils.instance_evaluation import average_window_outputs

CONFIG_DIR = ROOT / "BASELINES/finetune/configs"
FINETUNE_ROOT = OUTPUT_ROOT / "finetune"
SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Dataset & Model Feature Extraction Helpers
# ---------------------------------------------------------------------------

class TrackedMediaDataset(MediaDataset):
    """MediaDataset subclass that also returns exact clip_ids per sample.

    Preserves MediaDataset.__getitem__ RNG consumption bit-for-bit.
    """

    def __getitem__(self, index):
        rows = self.rows[index]
        count = int(self.cfg.get("num_sentence", 0))
        indices = list(range(len(rows)))
        if self.training:
            selected = sample_sentence_indices(indices, count) if count else indices
            windows = [list(range(len(selected)))]
        else:
            stride = int(self.cfg.get("sentence_eval_stride", 1))
            if count and stride == -1:
                selected = sample_sentence_indices(indices, count)
                windows = [list(range(len(selected)))]
            else:
                selected = indices
                windows = sentence_windows(indices, count, stride) if count else [indices]
        decoded = {i: self._decode(rows[i]) for i in set(selected)}
        clip_ids = [rows[i].get("video_path") or rows[i]["audio_path"] for i in selected]
        return dict(
            sentences=[decoded[i] for i in selected],
            windows=windows,
            clip_ids=clip_ids,
            label=self.labels[index] if self.supervised else None,
            id=self.samples[index],
        )


def _aggregate_with_attention(aggregator, features: torch.Tensor):
    """Mirror InstanceAggregator.forward while also returning MIL attention weights [B, N]."""
    b, n, _ = features.shape
    if aggregator.pooling == "mean":
        weights = torch.full((b, n), 1.0 / n, device=features.device, dtype=torch.float32)
        return features.mean(1), weights
    if aggregator.pooling == "transformer_stats":
        h = aggregator.encoder(features)
        weights = aggregator.attention(h).float().softmax(dim=1)
        att_p = (weights.to(h.dtype) * h).sum(1)
        max_p = h.max(dim=1).values
        if n > 1:
            std_p = (h.float().var(dim=1, unbiased=False) + 1e-12).sqrt().to(h.dtype)
        else:
            std_p = torch.zeros_like(att_p)
        pooled = aggregator.stats_proj(torch.cat((att_p, max_p, std_p), dim=-1))
        return pooled, weights.squeeze(-1)
    weights = aggregator.attention(features).float().softmax(dim=1)
    pooled = (weights.to(features.dtype) * features).sum(1)
    return pooled, weights.squeeze(-1)


def _forward_extract_batch(model, samples: list[dict], task: str, device: torch.device):
    """Exact mirror of TaskModel.predict_samples returning features, attention, and logits."""
    requests, layouts, prepared_cache, encoded_cache = [], [], {}, {}
    frames = getattr(model.encoder, "kind", None) in ("dinov2", "dinov3", "clip")
    native_batch = getattr(model.encoder, "batch_inputs", None)

    for sample_idx, sample in enumerate(samples):
        sentences = []
        for clips in sample["sentences"]:
            clip_indices = []
            for clip_idx, clip in enumerate(clips):
                key = (sample_idx, id(clips), clip_idx)
                if key not in prepared_cache:
                    prepared_cache[key] = move(model.prepare(clip), device)
                if key not in encoded_cache:
                    encoded_cache[key] = len(requests)
                    requests.append(prepared_cache[key])
                clip_indices.append(encoded_cache[key])
            sentences.append(clip_indices)
        layouts.append(sentences)

    groups = defaultdict(list)
    for i, prepared in enumerate(requests):
        key = () if native_batch else tuple(
            (k, tuple(v.shape if frames else v.shape[1:]), v.dtype) for k, v in prepared.items()
        )
        groups[key].append(i)

    encoded = [None] * len(requests)
    for indices in groups.values():
        for start in range(0, len(indices), model.encoder_batch_size):
            selected = indices[start:start + model.encoder_batch_size]
            inputs = (
                native_batch([requests[i] for i in selected])
                if native_batch
                else {
                    k: (torch.stack if frames else torch.cat)([requests[i][k] for i in selected], dim=0)
                    for k in requests[selected[0]]
                }
            )
            values = model.encoder(inputs)
            if values.shape[0] != len(selected):
                raise ValueError("Encoder batch/readout axis mismatch")
            for i, value in zip(selected, values.split(1)):
                encoded[i] = value

    results = []
    for sample, layout in zip(samples, layouts):
        if model.instance_level:
            sent_feats = [torch.stack([encoded[i] for i in idxs]).mean(0) for idxs in layout]
            n_sent = len(sent_feats)
            clip_tensor = torch.cat(sent_feats, dim=0)  # [S_i, D]
            win_logits, win_penult = [], []
            attn_sum = torch.zeros(n_sent, device=device, dtype=torch.float32)
            attn_cnt = torch.zeros(n_sent, device=device, dtype=torch.float32)

            ln_layer = model.head.task_head[0]
            linear_layer = model.head.task_head[-1]
            for win_idxs in sample["windows"]:
                seq = torch.stack([sent_feats[i] for i in win_idxs], dim=1)  # [1, K, D]
                agg, w = _aggregate_with_attention(model.head.instance_aggregator, seq)
                penult = ln_layer(agg)
                win_penult.append(penult)
                win_logits.append(linear_layer(penult))
                w_vec = w[0].float()
                for pos, s_idx in enumerate(win_idxs):
                    attn_sum[s_idx] += w_vec[pos]
                    attn_cnt[s_idx] += 1.0

            logits = average_window_outputs(win_logits, task)[0]
            penult_feat = torch.stack(win_penult, dim=0).mean(0)[0]
            clip_attn = (attn_sum / attn_cnt.clamp_min(1.0))
            results.append(dict(
                feature=penult_feat.detach().float().cpu().numpy(),
                logit=logits.detach().float().cpu().numpy(),
                clip_features=clip_tensor.detach().to(torch.float16).cpu().numpy(),
                clip_attention=clip_attn.detach().float().cpu().numpy(),
                encoder_mean=clip_tensor.detach().float().mean(0).cpu().numpy(),
                clip_ids=list(sample["clip_ids"]),
            ))
        else:
            sent_feats = [torch.stack([encoded[i] for i in idxs]).mean(0) for idxs in layout]
            sent_logits = [
                average_window_outputs([model.head(encoded[i]) for i in idxs], task)
                for idxs in layout
            ]
            win_logits = [
                average_window_outputs([sent_logits[i] for i in win_idxs], task)
                for win_idxs in sample["windows"]
            ]
            logits = average_window_outputs(win_logits, task)[0]
            penult_feat = torch.stack(sent_feats, dim=0).mean(0)[0]
            results.append(dict(
                feature=penult_feat.detach().float().cpu().numpy(),
                logit=logits.detach().float().cpu().numpy(),
            ))
    return results


def _read_test_rows(data_cfg: dict, modality: str) -> list[dict]:
    """Read ONLY split==1 (test) rows with parallel readability checks (exact parity with read_rows)."""
    manifests = data_cfg["datasets"]
    roots = data_cfg.get("rootpaths") or get_dataset_paths(manifests)
    required = ("audio", "video") if data_cfg.get("cohort", "paired") == "paired" or modality == "audio-video" else (modality,)
    parser = object.__new__(AudioCSVDataset)
    parser.task, parser.num_class = data_cfg["task"], int(data_cfg.get("num_class", 1))

    candidates = []
    for manifest, root in zip(manifests, roots):
        manifest_path = resolve_path(manifest)
        excluded = None
        if (required == ("audio", "video") and not data_cfg.get("video_column")
                and manifest_path == resolve_path(MENTAL_MANIFEST)):
            precheck = load_mental_precheck(root)
            key = "invalid_av_rows" if modality == "audio-video" else "invalid_paired_rows"
            excluded = set(precheck[key])
        stat = manifest_path.stat()
        for index, source in enumerate(_csv_rows(str(manifest_path), stat.st_size, stat.st_mtime_ns)):
            if source.get(data_cfg["label_column"] + "_split", "") != "1":
                continue
            row = dict(source)
            row["_split"] = 1
            if data_cfg.get("video_column"):
                row["video_path"] = row[data_cfg["video_column"]]
            if any(not row.get(m + "_path", "").strip() for m in required):
                continue
            for field in ("audio_path", "video_path"):
                if row.get(field):
                    value = Path(row[field])
                    row[field] = str(value if value.is_absolute() else resolve_path(root) / value)
            if excluded is not None:
                if index in excluded:
                    continue
                candidates.append((row, True, manifest))
            else:
                candidates.append((row, False, manifest))

    def _check(item):
        row, prechecked, manifest = item
        if not prechecked:
            if modality == "audio-video":
                if not paired_media_readable(row):
                    return None
            elif not all(_media_readable(row[m + "_path"], m == "video") for m in required):
                return None
        row["_manifest"] = str(manifest)
        row["_label"] = parser._parse_label(row[data_cfg["label_column"]], manifest, 2)
        return row

    need_probe = any(not c[1] for c in candidates)
    if need_probe and len(candidates) > 16:
        with ThreadPoolExecutor(max_workers=16) as pool:
            checked = list(pool.map(_check, candidates))
    else:
        checked = [_check(c) for c in candidates]
    return [r for r in checked if r is not None]


def _build_test_loader(cfg: dict, spec: dict, num_workers: int, batch_size: int | None):
    data = cfg["data"]
    if data["task"] == "regression":
        data["num_class"] = 1
    configure_instances(cfg, spec["modality"])
    test_rows = _read_test_rows(data, spec["modality"])
    if not test_rows:
        raise ValueError(f"Task {cfg.get('task_name')} has no test split")
    dataset = TrackedMediaDataset(test_rows, data, spec, training=False)
    bs = int(batch_size or data.get("batch_size", 8))
    if int(data.get("num_sentence", 0)) > 0:
        bs = min(bs, int(cfg.get("instance_batch_limit", 4)))
    bs = max(bs, int(spec.get("minimum_batch_size", 1)))
    generator = torch.Generator().manual_seed(int(cfg.get("seed", 42)))
    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list,
        generator=generator,
        persistent_workers=False,
        multiprocessing_context="spawn" if num_workers else None,
        timeout=180 if num_workers else 0,
        pin_memory=True,
    )
    return loader


def _head_params(model):
    linear = model.head.task_head[-1] if model.instance_level else model.head
    w = linear.weight.detach().float().cpu().numpy()
    b = linear.bias.detach().float().cpu().numpy()
    return w, b


def _atomic_save_npy(target: Path, payload: dict):
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as handle:
            np.save(handle, payload, allow_pickle=True)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def _merge_eval_protocol(cfg: dict, saved_cfg: dict):
    """Sync evaluation-critical protocol keys from best.pt while keeping local paths."""
    saved_data = saved_cfg.get("data", {})
    for key in ("task", "label_column", "num_class", "datasets", "num_sentence",
                "sentence_eval_stride", "cohort", "video_column", "eval_clips"):
        if key in saved_data:
            cfg["data"][key] = saved_data[key]
    saved_inst = saved_cfg.get("model", {}).get("instance_aggregator")
    if saved_inst is not None:
        cfg["model"]["instance_aggregator"] = saved_inst
    elif "instance_aggregator" in cfg["model"]:
        cfg["model"].pop("instance_aggregator", None)
    if "precision" in saved_cfg:
        cfg["precision"] = saved_cfg["precision"]


def _verify_against_metrics_json(run_dir: Path, metrics: dict, n_samples: int) -> str:
    mpath = run_dir / "metrics.json"
    if not mpath.exists():
        return "no_metrics_json"
    try:
        report = json.loads(mpath.read_text(encoding="utf-8"))
        ref = (report.get("evaluations") or {}).get("test", {}).get("metrics")
        if ref is None:
            ref = report.get("best", {}).get("metrics")
        if not ref:
            return "no_ref"
        if "samples" in ref and int(ref["samples"]) != int(n_samples):
            return f"SAMPLE_MISMATCH({n_samples}!={ref['samples']})"
        for k in ("roc_auc", "macro_f1", "accuracy", "mae"):
            if k in ref and k in metrics:
                diff = abs(float(ref[k]) - float(metrics[k]))
                return f"{k}={metrics[k]:.4f}(d={diff:.4f})"
        return "ok"
    except Exception as exc:
        return f"check_err({exc})"


# ---------------------------------------------------------------------------
# Worker Entrypoint (runs inside each model's exact Python environment)
# ---------------------------------------------------------------------------

def extract_from_model(
    run_dir: Path,
    cfg: dict,
    model,
    device: torch.device,
    checkpoint_path: Path | None = None,
    num_workers: int = 4,
    batch_size: int | None = None,
    overwrite: bool = True,
) -> bool:
    """Extract schema_version=1 features.npy into run_dir using an already-loaded best.pt model."""
    run_dir = Path(run_dir).resolve()
    out_path = run_dir / "features.npy"
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else (run_dir / "best.pt")
    if out_path.exists() and not overwrite:
        return True

    t0 = perf_counter()
    model = model.to(device).eval()
    loader = _build_test_loader(cfg, model.input_spec, num_workers, batch_size)
    task = cfg["data"]["task"]
    precision = cfg.get("precision", "bfloat16")
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16

    feats, logits, labels, ids = [], [], [], []
    clip_feats, clip_attns, clip_ids, enc_means = [], [], [], []

    with evaluation_rng(loader), torch.no_grad():
        for batch in loader:
            with torch.autocast(device.type, enabled=precision != "float32", dtype=amp_dtype):
                out_batch = _forward_extract_batch(model, batch, task, device)
            if any(
                (not np.isfinite(item["feature"]).all()) or (not np.isfinite(item["logit"]).all())
                for item in out_batch
            ):
                with torch.autocast(device.type, enabled=False):
                    out_batch = _forward_extract_batch(model, batch, task, device)
            for sample, item in zip(batch, out_batch):
                feats.append(item["feature"])
                logits.append(item["logit"])
                labels.append(sample["label"])
                ids.append(sample["id"])
                if model.instance_level:
                    clip_feats.append(item["clip_features"])
                    clip_attns.append(item["clip_attention"])
                    clip_ids.append(item["clip_ids"])
                    enc_means.append(item["encoder_mean"])

    features_arr = np.asarray(feats, dtype=np.float32)
    logits_arr = np.asarray(logits, dtype=np.float32)
    if logits_arr.ndim == 1:
        logits_arr = logits_arr[:, None]
    labels_arr = np.asarray(labels)
    ids_arr = np.asarray(ids)
    if len(ids_arr) != len(loader.dataset):
        raise AssertionError(f"Expected {len(loader.dataset)} test samples, got {len(ids_arr)}")
    if not np.isfinite(features_arr).all() or not np.isfinite(logits_arr).all():
        raise FloatingPointError("Nonfinite features or logits after fp32 fallback")

    metrics, preds, probs = metrics_for(task, labels_arr, logits_arr, int(cfg["data"]["num_class"]))
    head_w, head_b = _head_params(model)
    route_name = run_dir.parents[1].name if run_dir.parent.name in ("mental", "ordinary") else run_dir.parent.name
    task_name = str(cfg.get("task_name") or run_dir.name)

    payload = dict(
        features=features_arr,
        logits=logits_arr,
        probs=None if probs is None else np.asarray(probs, dtype=np.float32),
        preds=np.asarray(preds),
        labels=labels_arr,
        ids=ids_arr,
        head_weight=head_w,
        head_bias=head_b,
        meta=dict(
            schema_version=SCHEMA_VERSION,
            model_id=cfg["model"]["id"],
            model_kind=cfg["model"]["kind"],
            route=route_name,
            task_name=task_name,
            task_type=task,
            modality=model.input_spec["modality"],
            split="test",
            level="instance" if model.instance_level else "clip",
            pooling=(cfg["model"].get("instance_aggregator") or {}).get("pooling", "none"),
            num_samples=int(len(ids_arr)),
            feature_dim=int(features_arr.shape[-1]),
            num_class=int(cfg["data"]["num_class"]),
            checkpoint=str(ckpt_path),
            metrics={k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()},
        ),
    )
    if model.instance_level:
        payload.update(
            clip_features=clip_feats,
            clip_attention=clip_attns,
            clip_ids=clip_ids,
            encoder_mean_features=np.asarray(enc_means, dtype=np.float32),
        )
    _atomic_save_npy(out_path, payload)
    check = _verify_against_metrics_json(run_dir, metrics, len(ids_arr))
    dt = perf_counter() - t0
    print(
        f"[OK] {device} | {cfg['model']['id']}/{route_name}/{task_name} "
        f"| N={len(ids_arr)} D={features_arr.shape[-1]} level={payload['meta']['level']} "
        f"| {check} | {dt:.1f}s",
        flush=True,
    )
    return True


def run_worker(config_path: Path, run_dirs: list[Path], device_str: str,
               num_workers: int, batch_size: int | None, overwrite: bool):
    from BASELINES.build_model import build_model

    os.environ.setdefault("USE_TF", "0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    device = torch.device(device_str)
    base_cfg = load_config(config_path)

    # Cache the built backbone encoder across tasks within the same worker process!
    cached_encoder = None
    failures = 0

    leaf_to_task = {k.split("/", 1)[-1]: k for k in task_catalog()}

    for run_dir in run_dirs:
        out_path = run_dir / "features.npy"
        ckpt_path = run_dir / "best.pt"
        if run_dir.parent.name in ("mental", "ordinary"):
            task_name = f"{run_dir.parent.name}/{run_dir.name}"
            route_name = run_dir.parents[1].name
        else:
            task_name = leaf_to_task.get(run_dir.name, run_dir.name)
            route_name = run_dir.parent.name
        if out_path.exists() and not overwrite:
            print(f"[SKIP] {base_cfg['model']['id']}/{route_name}/{task_name}", flush=True)
            continue
        if not ckpt_path.exists():
            print(f"[MISS] {ckpt_path}", flush=True)
            continue

        t0 = perf_counter()
        try:
            checkpoint = load_file(ckpt_path)
            saved_cfg = checkpoint["config"]
            modality = saved_cfg.get("native_input", {}).get("modality", "audio-video")
            cfg = task_config(base_cfg, task_name, modality)
            _merge_eval_protocol(cfg, saved_cfg)

            if cached_encoder is None:
                model = build_model(cfg, initialize=False)
                cached_encoder = model.encoder
            else:
                from BASELINES.build_model import TaskModel
                configure_instances(cfg, cached_encoder.input_spec["modality"])
                outputs = 1 if cfg["data"]["task"] == "regression" else int(cfg["data"]["num_class"])
                model = TaskModel(
                    cached_encoder,
                    outputs,
                    cfg["model"].get("instance_aggregator"),
                    cfg["model"].get("encoder_batch_size", 8),
                )
            # No-grad bf16 inference needs no activation checkpoints -> raise encoder batch size safely
            default_ebs = int(cfg["model"].get("encoder_batch_size", 8))
            model.encoder_batch_size = max(default_ebs, 32 if model.input_spec["modality"] == "audio" else 16)

            model.load_state_dict(checkpoint["model"], strict=True)
            model = model.to(device).eval()

            loader = _build_test_loader(cfg, model.input_spec, num_workers, batch_size)
            task = cfg["data"]["task"]
            precision = cfg.get("precision", "bfloat16")
            amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16

            feats, logits, labels, ids = [], [], [], []
            clip_feats, clip_attns, clip_ids, enc_means = [], [], [], []

            with evaluation_rng(loader), torch.no_grad():
                for batch in loader:
                    with torch.autocast(device.type, enabled=precision != "float32", dtype=amp_dtype):
                        out_batch = _forward_extract_batch(model, batch, task, device)
                    # Automatic fp32 fallback on rare bf16/fp16 overflow (mirrors trainer.py)
                    if any(
                        (not np.isfinite(item["feature"]).all()) or (not np.isfinite(item["logit"]).all())
                        for item in out_batch
                    ):
                        with torch.autocast(device.type, enabled=False):
                            out_batch = _forward_extract_batch(model, batch, task, device)
                    for sample, item in zip(batch, out_batch):
                        feats.append(item["feature"])
                        logits.append(item["logit"])
                        labels.append(sample["label"])
                        ids.append(sample["id"])
                        if model.instance_level:
                            clip_feats.append(item["clip_features"])
                            clip_attns.append(item["clip_attention"])
                            clip_ids.append(item["clip_ids"])
                            enc_means.append(item["encoder_mean"])

            features_arr = np.asarray(feats, dtype=np.float32)
            logits_arr = np.asarray(logits, dtype=np.float32)
            if logits_arr.ndim == 1:
                logits_arr = logits_arr[:, None]
            labels_arr = np.asarray(labels)
            ids_arr = np.asarray(ids)

            if len(ids_arr) != len(loader.dataset):
                raise AssertionError(f"Expected {len(loader.dataset)} test samples, got {len(ids_arr)}")
            if not np.isfinite(features_arr).all() or not np.isfinite(logits_arr).all():
                raise FloatingPointError("Nonfinite features or logits after fp32 fallback")

            metrics, preds, probs = metrics_for(task, labels_arr, logits_arr, int(cfg["data"]["num_class"]))
            head_w, head_b = _head_params(model)

            payload = dict(
                features=features_arr,
                logits=logits_arr,
                probs=None if probs is None else np.asarray(probs, dtype=np.float32),
                preds=np.asarray(preds),
                labels=labels_arr,
                ids=ids_arr,
                head_weight=head_w,
                head_bias=head_b,
                meta=dict(
                    schema_version=SCHEMA_VERSION,
                    model_id=cfg["model"]["id"],
                    model_kind=cfg["model"]["kind"],
                    route=route_name,
                    task_name=task_name,
                    task_type=task,
                    modality=model.input_spec["modality"],
                    split="test",
                    level="instance" if model.instance_level else "clip",
                    pooling=(cfg["model"].get("instance_aggregator") or {}).get("pooling", "none"),
                    num_samples=int(len(ids_arr)),
                    feature_dim=int(features_arr.shape[-1]),
                    num_class=int(cfg["data"]["num_class"]),
                    checkpoint=str(ckpt_path),
                    metrics={k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()},
                ),
            )
            if model.instance_level:
                payload.update(
                    clip_features=clip_feats,
                    clip_attention=clip_attns,
                    clip_ids=clip_ids,
                    encoder_mean_features=np.asarray(enc_means, dtype=np.float32),
                )

            _atomic_save_npy(out_path, payload)
            check = _verify_against_metrics_json(run_dir, metrics, len(ids_arr))
            dt = perf_counter() - t0
            print(
                f"[OK] {device_str} | {cfg['model']['id']}/{route_name}/{task_name} "
                f"| N={len(ids_arr)} D={features_arr.shape[-1]} level={payload['meta']['level']} "
                f"| {check} | {dt:.1f}s",
                flush=True,
            )
            del checkpoint, loader
            torch.cuda.empty_cache()
        except Exception as exc:
            failures += 1
            print(
                f"[FAIL] {device_str} | {base_cfg['model']['id']}/{route_name}/{task_name} "
                f"| {type(exc).__name__}: {exc}",
                flush=True,
            )
            torch.cuda.empty_cache()

    if failures:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Multi-GPU Orchestrator
# ---------------------------------------------------------------------------

def _core_28_tasks() -> set[str]:
    core_mental = set(mental_core_task_names())
    core_ord = {
        "ordinary/" + r["task_id"]
        for r in read_tasks(ROOT)
        if r["scope"] != "mental" and "va" in r["modalities"].split("|")
    }
    return core_mental | core_ord


def discover_jobs(
    scope: str,
    model_filter: set[str] | None,
    task_filter: set[str] | None,
    exclude_models: set[str],
    overwrite: bool,
    chunk_size: int,
):
    """Map every on-disk best.pt (29 models) to its local config & Python env, chunked for load balance."""
    cfg_map = {}
    for cfg_file in sorted(CONFIG_DIR.glob("*.yaml")):
        if cfg_file.stem == "defaults":
            continue
        cfg = load_config(cfg_file)
        mid = cfg["model"]["id"]
        if mid in exclude_models:
            continue
        if model_filter and mid not in model_filter and cfg_file.stem not in model_filter:
            continue
        route = (
            "direct"
            if not cfg["model"].get("encoder_checkpoint")
            else (
                "scratch-pretrained"
                if cfg["model"]["kind"] in ("audiomae", "leavjepa", "avsiam_large", "socialmae")
                else "continued-pretrained"
            )
        )
        cfg_map[(mid, route)] = (cfg_file, cfg.get("python", sys.executable), cfg["model"]["kind"])

    core28 = _core_28_tasks()
    leaf_to_task = {k.split("/", 1)[-1]: k for k in task_catalog()}
    grouped = defaultdict(list)  # (mid, route, tier) -> [run_dir]
    skipped = 0

    for (mid, route), (cfg_file, py_bin, kind) in sorted(cfg_map.items()):
        root = FINETUNE_ROOT / mid / route
        if not root.is_dir():
            continue
        for ckpt in sorted(root.glob("*/best.pt")):
            run_dir = ckpt.parent
            tname = leaf_to_task.get(run_dir.name, run_dir.name)
            if task_filter and tname not in task_filter and run_dir.name not in task_filter:
                continue
            if scope == "core28" and tname not in core28:
                continue
            if (run_dir / "features.npy").exists() and not overwrite:
                skipped += 1
                continue
            tier = 0 if tname in core28 else 1
            grouped[(tier, mid, route)].append(run_dir)

    # Build chunks: core28 first, heavy video/AV models first within each tier (optimal LPT scheduling)
    heavy_kinds = {"avhubert", "languagebind", "videomae", "vjepa21", "hiera", "maskfeat", "maedfer",
                   "dinov2", "dinov3", "clip", "cavmae", "socialmae", "avsiam", "avsiam_large"}
    jobs = []
    for (tier, mid, route), dirs in sorted(
        grouped.items(),
        key=lambda kv: (kv[0][0], 0 if cfg_map[(kv[0][1], kv[0][2])][2] in heavy_kinds else 1, kv[0][1], kv[0][2]),
    ):
        cfg_file, py_bin, kind = cfg_map[(mid, route)]
        # Put mental (heavier) before ordinary inside each model
        dirs.sort(key=lambda d: (0 if leaf_to_task.get(d.name, "").startswith("mental/") else 1, d.name))
        for start in range(0, len(dirs), chunk_size):
            jobs.append((cfg_file, py_bin, mid, route, dirs[start:start + chunk_size]))
    return jobs, skipped


def orchestrate(args):
    exclude = set(args.exclude_models or ())
    model_filter = set(args.models) if args.models else None
    task_filter = set(args.tasks) if args.tasks else None
    jobs, skipped = discover_jobs(
        scope=args.scope,
        model_filter=model_filter,
        task_filter=task_filter,
        exclude_models=exclude,
        overwrite=args.overwrite,
        chunk_size=args.chunk_size,
    )
    total_runs = sum(len(j[4]) for j in jobs)
    print(
        f"PLAN scope={args.scope} gpus={args.gpus} slots={len(args.gpus)} "
        f"chunks={len(jobs)} pending_runs={total_runs} skipped_existing={skipped}",
        flush=True,
    )
    if not jobs:
        print("Nothing to extract — all target features.npy files already exist.", flush=True)
        return

    queue: Queue = Queue()
    for job in jobs:
        queue.put(job)

    failed_chunks = []
    t_start = perf_counter()

    def gpu_slot(slot_idx: int, gpu_id: int):
        while True:
            try:
                cfg_file, py_bin, mid, route, dirs = queue.get_nowait()
            except Empty:
                return
            cmd = [
                str(py_bin), "-B", "-m", "BASELINES.extract_features",
                "--worker",
                "--config", str(cfg_file),
                "--device", "cuda:0",
                "--num-workers", str(args.num_workers),
                "--run-dirs", *[str(d) for d in dirs],
            ]
            if args.batch_size:
                cmd.extend(["--batch-size", str(args.batch_size)])
            if args.overwrite:
                cmd.append("--overwrite")
            env = python_environment(str(py_bin))
            # Ensure isolated venv binaries and conda ffprobe/ffmpeg are both on PATH
            host_bin = str(Path(sys.executable).parent)
            py_dir = str(Path(py_bin).parent)
            env["PATH"] = os.pathsep.join([py_dir, env.get("PATH", ""), host_bin])
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["USE_TF"] = "0"
            print(
                f"[DISPATCH] slot={slot_idx} gpu={gpu_id} | {mid}/{route} ({len(dirs)} tasks, rem_chunks={queue.qsize()})",
                flush=True,
            )
            proc = subprocess.run(cmd, cwd=ROOT, env=env)
            if proc.returncode != 0:
                failed_chunks.append((mid, route, [str(d) for d in dirs]))
            queue.task_done()

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futs = [pool.submit(gpu_slot, idx, gid) for idx, gid in enumerate(args.gpus)]
        for fut in as_completed(futs):
            fut.result()

    elapsed = (perf_counter() - t_start) / 60.0
    print(f"DONE elapsed={elapsed:.1f}min failed_chunks={len(failed_chunks)}", flush=True)
    if failed_chunks:
        for mid, route, dirs in failed_chunks:
            print(f"  FAILED: {mid}/{route} -> {dirs}", flush=True)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    parser.add_argument("--run-dirs", nargs="+", type=Path, help=argparse.SUPPRESS)

    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7],
                        help="GPU slot list (repeat an idle GPU ID, e.g. 2 2 3 3, for 2 slots on that GPU)")
    parser.add_argument("--scope", choices=["core28", "all"], default="all",
                        help="Extract 28 core tasks only, or all checkpoints (core28 prioritized first)")
    parser.add_argument("--models", nargs="+", help="Optional model IDs or config stems to include")
    parser.add_argument("--exclude-models", nargs="+", default=["leavjepa-large"],
                        help="Model IDs to skip (default: leavjepa-large)")
    parser.add_argument("--tasks", nargs="+", help="Optional explicit task names, e.g. mental/RESULT-total")
    parser.add_argument("--chunk-size", type=int, default=7, help="Tasks per worker invocation (amortizes model load)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per GPU slot")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for inference batch size")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing features.npy files")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.config, args.run_dirs, args.device, args.num_workers, args.batch_size, args.overwrite)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
