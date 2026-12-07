"""Prediction loading, fast metric evaluation, 1,000x Bootstrap 95% CI, and paired Bootstrap tests."""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .specs import METRICS_BY_TYPE, ResolvedPred


@dataclass
class PredictionArray:
    """Normalized per-sample test predictions ready for fast vectorized metrics & bootstrap."""
    sample_ids: list[str]
    task_type: str
    y_true: np.ndarray            # (N,) int for cls, (N,) float for reg, (N, C) int for multilabel
    y_pred: np.ndarray            # (N,) int for cls, (N,) float for reg, (N, C) int for multilabel
    y_prob: Optional[np.ndarray]  # (N, C) float for cls/multilabel, None for reg
    num_classes: int = 0


def normalize_sample_id(raw_path: str) -> str:
    """Normalize cross-machine & cross-modality paths (audio .wav vs video .mp4) to a canonical ID."""
    p = raw_path.strip().replace("\\", "/")
    parts = [seg for seg in p.split("/") if seg]
    if not parts:
        return p
    stem = Path(parts[-1]).stem
    # RAVDESS uses leading modality code 01 (AV) / 02 (video-only) / 03 (audio-only)
    if re.fullmatch(r"0[123](-\d{2}){6}", stem):
        stem = "00" + stem[2:]
    # Preserve hospital/site prefix for clinical mental samples if present
    non_media = [seg for seg in parts[:-1] if seg not in ("videos", "audios", "face_videos")]
    if non_media:
        return f"{non_media[-1]}/{stem}"
    return stem


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def _parse_pipe_indices(val: str, num_classes: int, one_indexed: bool = False) -> np.ndarray:
    vec = np.zeros(num_classes, dtype=np.int8)
    s = (val or "").strip()
    if not s:
        return vec
    offset = 1 if one_indexed else 0
    for tok in s.split("|"):
        tok = tok.strip()
        if tok:
            idx = int(float(tok)) - offset
            if 0 <= idx < num_classes:
                vec[idx] = 1
    return vec


def load_predictions(resolved: ResolvedPred, task_type: str) -> PredictionArray:
    """Load per-sample predictions from infer.csv / eval_best_predict.csv."""
    with resolved.csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        has_epoch = "epoch" in fieldnames
        rows = []
        if has_epoch and resolved.epoch is not None:
            target_ep = str(resolved.epoch)
            for row in reader:
                if (row.get("epoch") or "").strip() == target_ep:
                    rows.append(row)
        else:
            all_rows = list(reader)
            if has_epoch and all_rows:
                # Fallback to last recorded epoch if best_epoch unavailable
                last_ep = all_rows[-1].get("epoch", "").strip()
                rows = [r for r in all_rows if r.get("epoch", "").strip() == last_ep]
            else:
                rows = all_rows

    if not rows:
        raise ValueError(f"No rows loaded from {resolved.csv_path} (epoch={resolved.epoch})")

    path_col = "path" if "path" in fieldnames else ("video_path" if "video_path" in fieldnames else fieldnames[0])
    sample_ids = [normalize_sample_id(r[path_col]) for r in rows]

    if task_type == "regression":
        t_col = "target" if "target" in fieldnames else "true_label"
        p_col = "prediction" if "prediction" in fieldnames else "predicted_label"
        y_true = np.array([float(r[t_col]) for r in rows], dtype=np.float64)
        y_pred = np.array([float(r[p_col]) for r in rows], dtype=np.float64)
        return PredictionArray(sample_ids, task_type, y_true, y_pred, None, 0)

    prob_cols = sorted(
        [c for c in fieldnames if c.startswith("prob_")],
        key=lambda c: int(c.split("_")[1]),
    )
    logit_cols = sorted(
        [c for c in fieldnames if c.startswith("logit_")],
        key=lambda c: int(c.split("_")[1]),
    )
    num_classes = len(prob_cols) or len(logit_cols)
    if prob_cols:
        y_prob = np.array([[float(r[c]) for c in prob_cols] for r in rows], dtype=np.float64)
    elif logit_cols:
        logits = np.array([[float(r[c]) for c in logit_cols] for r in rows], dtype=np.float64)
        y_prob = _sigmoid(logits) if task_type == "multilabel" else _softmax(logits)
    else:
        raise ValueError(f"No prob_* or logit_* columns in {resolved.csv_path}")

    if task_type == "classification":
        y_true = np.array([int(float(r["true_label"])) for r in rows], dtype=np.int64)
        if "predicted_label" in fieldnames and rows[0]["predicted_label"].strip() != "":
            y_pred = np.array([int(float(r["predicted_label"])) for r in rows], dtype=np.int64)
        else:
            y_pred = np.argmax(y_prob, axis=1).astype(np.int64)
        return PredictionArray(sample_ids, task_type, y_true, y_pred, y_prob, num_classes)

    # multilabel: detect 1-indexed pipe labels (e.g. 1..23 for MER242526-26openset)
    raw_indices = [
        int(float(tok.strip()))
        for r in rows
        for tok in (r["true_label"] or "").split("|")
        if tok.strip()
    ]
    one_indexed = bool(raw_indices) and (max(raw_indices) == num_classes and min(raw_indices) >= 1)
    y_true = np.vstack([_parse_pipe_indices(r["true_label"], num_classes, one_indexed) for r in rows])
    y_pred = (y_prob >= 0.5).astype(np.int8)
    return PredictionArray(sample_ids, task_type, y_true, y_pred, y_prob, num_classes)


# ---------- Fast exact metric kernels ----------

def _binary_auc_ap(y_bin: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Exact tie-aware ROC-AUC and Average Precision matching scikit-learn to ~1e-15."""
    n = len(y_bin)
    pos = float(y_bin.sum())
    neg = n - pos
    if pos <= 0 or neg <= 0:
        return float("nan"), float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_s = y_bin[order]
    s_s = scores[order]
    distinct = np.flatnonzero(s_s[:-1] != s_s[1:])
    idx = np.empty(len(distinct) + 1, dtype=np.int64)
    idx[:-1] = distinct
    idx[-1] = n - 1
    tps = np.cumsum(y_s, dtype=np.float64)[idx]
    fps = (idx + 1).astype(np.float64) - tps
    # Exact Average Precision
    dtp = np.empty_like(tps)
    dtp[0] = tps[0]
    dtp[1:] = tps[1:] - tps[:-1]
    ap = float(np.sum((dtp / pos) * (tps / (tps + fps))))
    # Exact ROC-AUC via trapezoidal rule
    tpr_prev = np.empty_like(tps)
    tpr_prev[0] = 0.0
    tpr_prev[1:] = tps[:-1] / pos
    tpr_curr = tps / pos
    fpr_prev = np.empty_like(fps)
    fpr_prev[0] = 0.0
    fpr_prev[1:] = fps[:-1] / neg
    fpr_curr = fps / neg
    auc = float(np.sum((fpr_curr - fpr_prev) * (tpr_prev + tpr_curr) * 0.5))
    return auc, ap


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, num_classes: int
) -> dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {m.key: float("nan") for m in METRICS_BY_TYPE["classification"]}

    # Confusion matrix via bincount (exact & ~50x faster than sklearn per-bootstrap)
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)   # true support per class
    col_sum = cm.sum(axis=0).astype(np.float64)   # predicted support per class
    present = row_sum > 0

    acc = float(tp.sum() / n)
    rec_c = np.divide(tp, row_sum, out=np.zeros_like(tp), where=row_sum > 0)
    prec_c = np.divide(tp, col_sum, out=np.zeros_like(tp), where=col_sum > 0)
    f1_denom = prec_c + rec_c
    f1_c = np.divide(2.0 * prec_c * rec_c, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)
    union_c = row_sum + col_sum - tp
    jacc_c = np.divide(tp, union_c, out=np.zeros_like(tp), where=union_c > 0)

    # Match utils/classification_metrics.py: labels=range(num_classes), zero_division=0
    bacc = float(rec_c[present].mean()) if present.any() else float("nan")
    prec_macro = float(prec_c.mean())
    rec_macro = float(rec_c.mean())
    f1_macro = float(f1_c.mean())
    jacc_macro = float(jacc_c.mean())

    # Cohen's Kappa
    pe = float(np.dot(row_sum, col_sum) / (n * n))
    kappa = float((acc - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else 0.0

    # Multiclass Matthews Correlation Coefficient (Gorodkin generalization, exact match to sklearn)
    c_val = float(tp.sum())
    s_val = float(n)
    cov_xy = c_val * s_val - float(np.dot(col_sum, row_sum))
    cov_xx = s_val * s_val - float(np.dot(col_sum, col_sum))
    cov_yy = s_val * s_val - float(np.dot(row_sum, row_sum))
    mcc_denom = math.sqrt(max(cov_xx * cov_yy, 0.0))
    mcc = float(cov_xy / mcc_denom) if mcc_denom > 1e-12 else 0.0

    # Macro OvR AUC & Macro AP
    aucs, aps = [], []
    for c in range(num_classes):
        y_bin = (y_true == c)
        pos = int(y_bin.sum())
        if 0 < pos < n:
            auc_c, ap_c = _binary_auc_ap(y_bin, y_prob[:, c])
            aucs.append(auc_c)
            aps.append(ap_c)
    auc_macro = float(np.mean(aucs)) if aucs else float("nan")
    ap_macro = float(np.mean(aps)) if aps else float("nan")

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "jaccard_macro": jacc_macro,
        "cohen_kappa": kappa,
        "matthews_corrcoef": mcc,
        "auc_ovr_macro": auc_macro,
        "average_precision_macro": ap_macro,
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {m.key: float("nan") for m in METRICS_BY_TYPE["regression"]}
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - 2)) if (n > 2 and not math.isnan(r2)) else float("nan")
    return {"mae": mae, "rmse": rmse, "mse": mse, "r2": r2, "adjusted_r2": adj_r2}


def compute_multilabel_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    n, c_num = y_true.shape
    if n == 0:
        return {m.key: float("nan") for m in METRICS_BY_TYPE["multilabel"]}
    hamming = float(np.mean(y_true != y_pred))
    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0).astype(np.float64)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0).astype(np.float64)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0).astype(np.float64)

    prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_c = np.divide(2.0 * tp, 2.0 * tp + fp + fn, out=np.zeros_like(tp), where=(2.0 * tp + fp + fn) > 0)
    jacc_c = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)

    aucs, aps = [], []
    for c in range(c_num):
        y_bin = y_true[:, c]
        pos = int(y_bin.sum())
        if 0 < pos < n:
            auc_c, ap_c = _binary_auc_ap(y_bin, y_prob[:, c])
            aucs.append(auc_c)
            aps.append(ap_c)

    return {
        "hamming_loss": hamming,
        "precision_macro": float(np.mean(prec_c)),
        "recall_macro": float(np.mean(rec_c)),
        "f1_macro": float(np.mean(f1_c)),
        "jaccard_macro": float(np.mean(jacc_c)),
        "auc_ovr_macro": float(np.mean(aucs)) if aucs else float("nan"),
        "average_precision_macro": float(np.mean(aps)) if aps else float("nan"),
    }


def compute_metrics(arr: PredictionArray, idx: Optional[np.ndarray] = None) -> dict[str, float]:
    yt = arr.y_true if idx is None else arr.y_true[idx]
    yp = arr.y_pred if idx is None else arr.y_pred[idx]
    if arr.task_type == "regression":
        return compute_regression_metrics(yt, yp)
    ypr = arr.y_prob if idx is None else arr.y_prob[idx]
    if arr.task_type == "classification":
        return compute_classification_metrics(yt, yp, ypr, arr.num_classes)
    return compute_multilabel_metrics(yt, yp, ypr)


# ---------- Bootstrap 95% CI & Two-Sided Zero-Centered Paired Bootstrap Test ----------

def bootstrap_ci(
    arr: PredictionArray, n_boot: int = 1000, seed: int = 42
) -> dict[str, dict[str, float]]:
    """Compute point estimates and percentile 95% CI from n_boot resamples."""
    point = compute_metrics(arr)
    n = len(arr.sample_ids)
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    metric_keys = list(point.keys())
    samples = {k: np.empty(n_boot, dtype=np.float64) for k in metric_keys}

    for b in range(n_boot):
        m = compute_metrics(arr, boot_indices[b])
        for k in metric_keys:
            samples[k][b] = m[k]

    out: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        vals = samples[k]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            lo, hi = np.percentile(valid, [2.5, 97.5])
            out[k] = {"point": point[k], "ci_lo": float(lo), "ci_hi": float(hi)}
        else:
            out[k] = {"point": point[k], "ci_lo": float("nan"), "ci_hi": float("nan")}
    return out


def align_predictions(a: PredictionArray, b: PredictionArray) -> tuple[PredictionArray, PredictionArray]:
    """Align two PredictionArrays on the strict sorted intersection of sample IDs."""
    map_a: dict[str, int] = {}
    for i, sid in enumerate(a.sample_ids):
        map_a.setdefault(sid, i)
    map_b: dict[str, int] = {}
    for i, sid in enumerate(b.sample_ids):
        map_b.setdefault(sid, i)
    common = sorted(map_a.keys() & map_b.keys())
    if not common:
        raise ValueError("No overlapping sample IDs between model and reference predictions")
    idx_a = np.array([map_a[s] for s in common], dtype=np.int64)
    idx_b = np.array([map_b[s] for s in common], dtype=np.int64)
    sub_a = PredictionArray(
        common, a.task_type, a.y_true[idx_a], a.y_pred[idx_a],
        a.y_prob[idx_a] if a.y_prob is not None else None, a.num_classes,
    )
    sub_b = PredictionArray(
        common, b.task_type, b.y_true[idx_b], b.y_pred[idx_b],
        b.y_prob[idx_b] if b.y_prob is not None else None, b.num_classes,
    )
    return sub_a, sub_b


def significance_label(p_val: float) -> str:
    if math.isnan(p_val):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "NS"


def paired_bootstrap_test(
    model_arr: PredictionArray,
    ref_arr: PredictionArray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[int, dict[str, dict[str, object]]]:
    """Two-sided zero-centered paired bootstrap test against ref_arr.

    Under H0, bootstrap differences are zero-centered: d_tilde = d_b - mean(d_b).
    Two-sided p-value: (1 + sum(|d_tilde| >= |d_obs|)) / (B + 1).
    """
    al_m, al_r = align_predictions(model_arr, ref_arr)
    n = len(al_m.sample_ids)
    obs_m = compute_metrics(al_m)
    obs_r = compute_metrics(al_r)
    metric_keys = list(obs_m.keys())
    obs_diff = {k: obs_m[k] - obs_r[k] for k in metric_keys}

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    diffs = {k: np.empty(n_boot, dtype=np.float64) for k in metric_keys}

    for b in range(n_boot):
        idx = boot_indices[b]
        mm = compute_metrics(al_m, idx)
        mr = compute_metrics(al_r, idx)
        for k in metric_keys:
            diffs[k][b] = mm[k] - mr[k]

    results: dict[str, dict[str, object]] = {}
    for k in metric_keys:
        d_obs = obs_diff[k]
        arr_d = diffs[k]
        valid = arr_d[~np.isnan(arr_d)]
        if math.isnan(d_obs) or len(valid) == 0:
            p_val = float("nan")
        else:
            centered = valid - float(np.mean(valid))
            exceed = int(np.sum(np.abs(centered) >= abs(d_obs) - 1e-12))
            p_val = float((1 + exceed) / (len(valid) + 1))
        results[k] = {
            "diff": float(d_obs),
            "p_value": p_val,
            "sig": significance_label(p_val),
        }
    return n, results
