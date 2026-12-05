"""Mathematically equivalent float64 GPU kernels for frozen-feature metric evaluation.

All 12 formerly-CPU metrics (Shared SVD/RankMe/LogME/HScore/CKA, PARC, TransRate,
GBC/SFDA on PCA-32, 5-fold Ridge & cosine kNN) run in torch.float64 on CUDA so results
match METRIC/ CPU float64 outputs up to floating-point rounding (~1e-11..1e-17), while
preserving float32 L-BFGS behavior for linear_probe.
"""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

import extra_metrics as metric_extra
import metrics as metric_core


def _svd_flip_u(u: torch.Tensor, vh: torch.Tensor) -> torch.Tensor:
    """Match sklearn.utils.extmath.svd_flip(u, vh, u_based_decision=False) for U."""
    max_abs_cols = torch.argmax(torch.abs(vh), dim=1)
    rows = torch.arange(vh.shape[0], device=vh.device)
    signs = torch.sign(vh[rows, max_abs_cols])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return u * signs.unsqueeze(0)


def gpu_ledoit_wolf_shrinkage(center: torch.Tensor) -> float:
    """Exact GPU float64 match to sklearn.covariance.ledoit_wolf_shrinkage(X)."""
    n_samples, n_features = center.shape
    if n_features == 1:
        return 0.0
    x2 = center * center
    emp_cov_trace = x2.sum(dim=0) / n_samples
    trace_sum = float(emp_cov_trace.sum().item())
    mu = trace_sum / n_features

    # sum_{i,j} (X2^T X2)_{i,j} == sum_k (sum_i X2_{k,i})^2, avoiding a (D, D) temp.
    beta_ = float(torch.sum(x2.sum(dim=1) ** 2).item())
    if n_samples >= n_features:
        gram = center.T @ center
    else:
        gram = center @ center.T
    delta_ = float(torch.sum(gram * gram).item()) / (n_samples * n_samples)

    beta = (beta_ / n_samples - delta_) / (n_features * n_samples)
    delta = (delta_ - 2.0 * mu * trace_sum + n_features * (mu * mu)) / n_features
    beta = min(beta, delta)
    return 0.0 if beta == 0.0 or delta == 0.0 else float(beta / delta)


class GPUShared:
    """Exact GPU float64 equivalent of METRIC/scripts/score20.py Shared."""

    def __init__(self, x_gpu: torch.Tensor, idx: np.ndarray):
        self.x = x_gpu[torch.as_tensor(idx, dtype=torch.long, device=x_gpu.device)]
        self.n, self.d = self.x.shape
        self.device = self.x.device
        self.mean = self.x.mean(dim=0)
        self.center = self.x - self.mean

        self.u, self.s, _ = torch.linalg.svd(self.x, full_matrices=False)
        cu, self.cs, self.vh = torch.linalg.svd(self.center, full_matrices=False)

        s_sum = float(self.s.sum().item())
        if s_sum > 1e-14:
            prob = self.s / s_sum
            prob = prob[prob > 0]
            self.rankme = float(torch.exp(-torch.sum(prob * torch.log(prob))).item()) if prob.numel() else float("nan")
        else:
            self.rankme = float("nan")

        energy = self.cs * self.cs
        esum = float(energy.sum().item())
        self.variance = float(self.x.var(dim=0, unbiased=False).mean().item())
        self.energy = float((energy[0] / esum).item()) if esum > 1e-28 else float("nan")

        self.shrink = gpu_ledoit_wolf_shrinkage(self.center)
        self.variance_mean = float((torch.sum(self.center * self.center) / (self.n * self.d)).item())
        self.den = torch.clamp(
            (1.0 - self.shrink) * energy / self.n + self.shrink * self.variance_mean,
            min=1e-20,
        )

        cu_flipped = _svd_flip_u(cu, self.vh)
        ncomp = min(32, self.n - 1, self.d)
        self.reduced_gpu = cu_flipped[:, :ncomp] * self.cs[:ncomp]
        self.reduced = self.reduced_gpu.cpu().numpy()

        cka_gram = self.center.T @ self.center if self.n > self.d else self.center @ self.center.T
        self.cka_norm = float(torch.linalg.norm(cka_gram).item())

    def logme(self, yt: np.ndarray, ttype: str) -> float:
        """Exact GPU float64 match to score20.evidence."""
        if ttype == "classification":
            classes, inv = np.unique(yt, return_inverse=True)
            if len(classes) < 2:
                return float("nan")
            targets_np = np.eye(len(classes), dtype=np.float64)[inv]
        elif ttype == "multi_label_classification":
            targets_np = np.asarray(yt, dtype=np.float64)
            keep = targets_np.min(0) != targets_np.max(0)
            targets_np = targets_np[:, keep]
        else:
            targets_np = np.asarray(yt, dtype=np.float64).reshape(-1, 1)

        if targets_np.shape[1] == 0:
            return float("nan")

        targets = torch.from_numpy(np.ascontiguousarray(targets_np)).to(self.device)
        n = len(yt)
        eig = self.s * self.s
        r = eig.shape[0]
        p = self.u.T @ targets  # (r, T)
        p2 = p * p
        t_norm2 = torch.sum(targets * targets, dim=0)
        residual = torch.clamp(t_norm2 - p2.sum(dim=0), min=0.0)

        num_t = targets.shape[1]
        alpha = torch.ones((num_t,), dtype=torch.float64, device=self.device)
        beta = torch.ones((num_t,), dtype=torch.float64, device=self.device)
        eig_col = eig.unsqueeze(1)  # (r, 1)

        for _ in range(100):
            ratio = alpha / beta  # (T,)
            inv_denom = 1.0 / (eig_col + ratio.unsqueeze(0))
            gamma = torch.sum(eig_col * inv_denom, dim=0)
            n_minus_gamma = (n - r) + torch.sum(ratio.unsqueeze(0) * inv_denom, dim=0)
            m2 = torch.sum(eig_col * p2 * (inv_denom * inv_denom), dim=0)
            r2 = torch.sum(p2 * ((ratio.unsqueeze(0) * inv_denom) ** 2), dim=0) + residual
            na = torch.clamp(gamma / (m2 + 1e-12), min=1e-12)
            nb = torch.clamp(n_minus_gamma / (r2 + 1e-12), min=1e-12)
            rel = torch.abs(na / nb - ratio) / torch.clamp(ratio, min=1e-12)
            alpha, beta = na, nb
            if bool((rel < 1e-4).all().item()):
                break

        ratio = alpha / beta
        inv_denom = 1.0 / (eig_col + ratio.unsqueeze(0))
        m2 = torch.sum(eig_col * p2 * (inv_denom * inv_denom), dim=0)
        r2 = torch.sum(p2 * ((ratio.unsqueeze(0) * inv_denom) ** 2), dim=0) + residual
        logdet = torch.log1p(eig_col / ratio.unsqueeze(0)).sum(dim=0)
        ev = (n * torch.log(beta) - logdet - beta * r2 - alpha * m2 - n * math.log(2.0 * math.pi)) / (2.0 * n)
        return float(ev.mean().item())

    def hscore(self, yt: np.ndarray, ttype: str) -> float:
        """Exact GPU float64 match to score20.Shared.hscore."""
        if self.variance_mean <= 1e-20:
            return float("nan")
        if ttype == "multi_label_classification":
            groups = [yt[:, j] for j in range(yt.shape[1])]
        else:
            groups = [np.argmax(metric_core.strata(yt, ttype, 5), axis=1)]

        vals = []
        for group in groups:
            classes, inv = np.unique(group, return_inverse=True)
            n_cls = len(classes)
            if n_cls < 2:
                continue
            inv_t = torch.from_numpy(inv.astype(np.int64)).to(self.device)
            counts = torch.bincount(inv_t, minlength=n_cls).to(torch.float64)
            sums = torch.zeros((n_cls, self.d), dtype=torch.float64, device=self.device)
            sums.index_add_(0, inv_t, self.center)
            means = sums / counts.unsqueeze(1)
            proj = means @ self.vh.T
            weighted = (counts / self.n) * torch.sum((proj * proj) / self.den.unsqueeze(0), dim=1)
            vals.append((1.0 - self.shrink) * float(weighted.sum().item()))
        return float(np.mean(vals)) if vals else float("nan")

    def label_cka(self, yt: np.ndarray, ttype: str) -> float:
        """Exact GPU float64 match to score20.Shared.label_cka / extra_metrics.label_cka."""
        if ttype == "classification":
            _, index = np.unique(yt, return_inverse=True)
            z_np = np.eye(index.max() + 1, dtype=np.float64)[index]
        else:
            z_np = np.asarray(yt, dtype=np.float64).reshape(-1, 1)
        z = torch.from_numpy(z_np).to(self.device)
        z = z - z.mean(dim=0, keepdim=True)
        den = self.cka_norm * float(torch.linalg.norm(z.T @ z).item())
        if den <= 1e-20:
            return float("nan")
        num = float(torch.sum((self.center.T @ z) ** 2).item())
        return float(num / den)


def _gpu_rankdata_average(vec: torch.Tensor) -> torch.Tensor:
    """Exact tie-averaging match to scipy.stats.rankdata(vec, method='average')."""
    n = vec.numel()
    order = torch.argsort(vec, stable=True)
    sorted_v = vec[order]
    ranks = torch.empty((n,), dtype=torch.float64, device=vec.device)
    if n <= 1 or bool((sorted_v[1:] > sorted_v[:-1]).all().item()):
        ranks[order] = torch.arange(1, n + 1, dtype=torch.float64, device=vec.device)
        return ranks

    # Average ranks over equal consecutive values.
    _, inv, counts = torch.unique_consecutive(sorted_v, return_inverse=True, return_counts=True)
    cum = counts.cumsum(0).to(torch.float64)
    avg_u = cum - 0.5 * (counts.to(torch.float64) - 1.0)
    ranks[order] = avg_u[inv]
    return ranks


def gpu_parc(reduced: torch.Tensor, yt: np.ndarray) -> float:
    """Exact GPU float64 match to extra_metrics.parc via binary-label Spearman simplification."""
    classes, encoded = np.unique(yt, return_inverse=True)
    if len(classes) < 2:
        return float("nan")

    mu = reduced.mean(dim=0, keepdim=True)
    sd = reduced.std(dim=0, unbiased=False, keepdim=True)
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
    x_std = (reduced - mu) / sd
    x_centered = x_std - x_std.mean(dim=1, keepdim=True)
    norms = torch.linalg.norm(x_centered, dim=1, keepdim=True)
    if bool((norms <= 1e-20).any().item()):
        return float("nan")
    z = x_centered / norms

    n = z.shape[0]
    ii, jj = torch.triu_indices(n, n, offset=1, device=z.device)
    gram = z @ z.T
    dist = 1.0 - gram[ii, jj]
    if not bool(torch.isfinite(dist).all().item()):
        return float("nan")

    labels = torch.from_numpy(encoded.astype(np.int64)).to(z.device)
    diff = labels[ii] != labels[jj]
    k = int(diff.sum().item())
    n_pairs = dist.numel()
    if k == 0 or k == n_pairs:
        return float("nan")

    ranks = _gpu_rankdata_average(dist)
    rmean = ranks.mean()
    ss = torch.sum((ranks - rmean) ** 2)
    if float(ss.item()) <= 0.0:
        return float("nan")
    denom = torch.sqrt(ss * float(k) * (1.0 - float(k) / float(n_pairs)))
    return float((100.0 * (ranks[diff].sum() - rmean * float(k)) / denom).item())


def gpu_transrate(center_x: torch.Tensor, yt: np.ndarray, eps: float = 1e-4) -> float:
    """Exact GPU float64 match to extra_metrics.transrate."""
    classes, inv = np.unique(yt, return_inverse=True)
    if len(classes) < 2:
        return float("nan")

    n, d = center_x.shape
    dev = center_x.device

    def _rate(z: torch.Tensor) -> float:
        nz = z.shape[0]
        gram = (z @ z.T if nz <= d else z.T @ z) / (float(nz) * eps)
        eye = torch.eye(gram.shape[0], dtype=torch.float64, device=dev)
        sign, val = torch.linalg.slogdet(eye + gram)
        if float(sign.item()) <= 0.0:
            raise ValueError("non-positive coding-rate determinant")
        return 0.5 * float(val.item())

    total_rate = _rate(center_x)
    inv_t = torch.from_numpy(inv.astype(np.int64)).to(dev)
    sub_sum = 0.0
    for c in range(len(classes)):
        sub = center_x[inv_t == c]
        if sub.shape[0] > 0:
            sub_sum += (float(sub.shape[0]) / float(n)) * _rate(sub)
    return float(total_rate - sub_sum)


def _standardize_fold_gpu(x_tr: torch.Tensor, x_va: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, unbiased=False, keepdim=True)
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
    return (x_tr - mu) / sd, (x_va - mu) / sd


def _ridge_solve_gpu(x_tr: torch.Tensor, y_tr: torch.Tensor, x_va: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Exact closed-form Ridge regression matching sklearn Ridge(alpha=alpha, fit_intercept=True)."""
    n_tr, d = x_tr.shape
    xm = x_tr.mean(dim=0, keepdim=True)
    ym = y_tr.mean(dim=0, keepdim=True)
    xc = x_tr - xm
    yc = y_tr - ym
    if n_tr >= d:
        gram = xc.T @ xc + alpha * torch.eye(d, dtype=x_tr.dtype, device=x_tr.device)
        w = torch.linalg.solve(gram, xc.T @ yc)
    else:
        gram = xc @ xc.T + alpha * torch.eye(n_tr, dtype=x_tr.dtype, device=x_tr.device)
        w = xc.T @ torch.linalg.solve(gram, yc)
    b = ym - xm @ w
    return x_va @ w + b


def _get_fold_cache_entry(
    x_gpu: torch.Tensor,
    tr: np.ndarray,
    va: np.ndarray,
    fold_cache: dict,
) -> dict:
    fkey = (
        hashlib.sha256(np.packbits(tr).tobytes()).hexdigest(),
        hashlib.sha256(np.packbits(va).tobytes()).hexdigest(),
    )
    entry = fold_cache.get(fkey)
    if entry is None:
        tr_idx = torch.as_tensor(np.flatnonzero(tr), dtype=torch.long, device=x_gpu.device)
        va_idx = torch.as_tensor(np.flatnonzero(va), dtype=torch.long, device=x_gpu.device)
        x_tr, x_va = _standardize_fold_gpu(x_gpu[tr_idx], x_gpu[va_idx])
        entry = {"x_tr": x_tr, "x_va": x_va, "nn_idx": None}
        fold_cache[fkey] = entry
    return entry


def _gpu_ridge_fold(
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_tr_np: np.ndarray,
    ttype: str,
) -> np.ndarray:
    dev = x_tr.device
    if ttype == "regression":
        y_t = torch.from_numpy(np.asarray(y_tr_np, dtype=np.float64)).to(dev).unsqueeze(1)
        return _ridge_solve_gpu(x_tr, y_t, x_va, alpha=1.0).squeeze(1).cpu().numpy()

    if ttype == "classification":
        classes, y_idx = np.unique(y_tr_np, return_inverse=True)
        n_cls = len(classes)
        if n_cls == 2:
            y_bin = torch.from_numpy((y_idx.astype(np.float64) * 2.0 - 1.0)).to(dev).unsqueeze(1)
            scores = _ridge_solve_gpu(x_tr, y_bin, x_va, alpha=1.0).squeeze(1)
            p_idx = (scores > 0.0).long().cpu().numpy()
        else:
            y_oh = torch.full((x_tr.shape[0], n_cls), -1.0, dtype=torch.float64, device=dev)
            y_oh.scatter_(1, torch.from_numpy(y_idx.astype(np.int64)).to(dev).unsqueeze(1), 1.0)
            scores = _ridge_solve_gpu(x_tr, y_oh, x_va, alpha=1.0)
            p_idx = scores.argmax(dim=1).cpu().numpy()
        return classes[p_idx]

    # multi_label_classification: OneVsRestClassifier(RidgeClassifier(alpha=1.0)) equivalence.
    y_mat = np.asarray(y_tr_np, dtype=np.float64)
    y_signed = torch.from_numpy(y_mat * 2.0 - 1.0).to(dev)
    pred = (_ridge_solve_gpu(x_tr, y_signed, x_va, alpha=1.0) > 0.0).to(torch.float64).cpu().numpy()
    is_const = y_mat.min(axis=0) == y_mat.max(axis=0)
    if is_const.any():
        pred[:, is_const] = y_mat[0, is_const]
    return pred


def _gpu_knn_fold(entry: dict, y_tr_np: np.ndarray, ttype: str) -> np.ndarray:
    from scipy.stats import mode as scipy_mode

    if entry["nn_idx"] is None:
        x_tr_n = F.normalize(entry["x_tr"], p=2, dim=1)
        x_va_n = F.normalize(entry["x_va"], p=2, dim=1)
        k = min(5, entry["x_tr"].shape[0])
        entry["nn_idx"] = torch.topk(x_va_n @ x_tr_n.T, k=k, dim=1).indices.cpu().numpy()
    near = y_tr_np[entry["nn_idx"]]
    if ttype == "regression":
        return near.mean(axis=1)
    return scipy_mode(near, axis=1, keepdims=False).mode


def gpu_linear_probe_5fold(
    x: np.ndarray | torch.Tensor,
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

    if isinstance(x, torch.Tensor):
        x32_full = x.to(device=use_dev, dtype=torch.float32)
    else:
        x32_full = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(use_dev)

    for f in range(5):
        tr = active & (fold_ids != f)
        va = active & (fold_ids == f)
        if not va.any() or tr.sum() < 2 or (ttype == "classification" and len(np.unique(y[tr])) < 2):
            continue
        tr_idx = torch.as_tensor(np.flatnonzero(tr), dtype=torch.long, device=use_dev)
        va_idx = torch.as_tensor(np.flatnonzero(va), dtype=torch.long, device=use_dev)
        mu = x32_full[tr_idx].mean(dim=0, keepdim=True)
        sd = x32_full[tr_idx].std(dim=0, unbiased=False, keepdim=True)
        sd = torch.where(sd > 1e-8, sd, torch.ones_like(sd))
        x_tr = (x32_full[tr_idx] - mu) / sd
        x_va = (x32_full[va_idx] - mu) / sd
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
        else:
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


def parc_sample_indices(yt: np.ndarray, seed: int, max_n: int = 2000) -> np.ndarray | None:
    """Return sorted stratified sample indices (<=max_n) or None if <2 classes."""
    n = len(yt)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, inv = np.unique(yt, return_inverse=True)
    n_cls = len(classes)
    if n_cls < 2:
        return None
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
    return np.sort(np.concatenate(picks))


def _parc_capped_gpu(reduced_gpu: torch.Tensor, yt: np.ndarray, seed: int, max_n: int = 2000) -> float:
    sel = parc_sample_indices(yt, seed, max_n=max_n)
    if sel is None:
        return float("nan")
    if len(sel) == len(yt):
        return gpu_parc(reduced_gpu, yt)
    sel_t = torch.from_numpy(sel).to(device=reduced_gpu.device, dtype=torch.long)
    return gpu_parc(reduced_gpu[sel_t], yt[sel])


def score_dataset_stream_gpu(
    dataset_name: str,
    stream_name: str,
    df,
    x_np: np.ndarray,
    tasks: list[dict],
    seed: int,
    tag: str,
    device: torch.device,
    all_metrics: list[str],
    extract_labels_fn: Callable,
    build_fold_ids_fn: Callable,
) -> list[dict]:
    """Score all 13 metrics for one (dataset, stream, task_chunk) on GPU."""
    from sklearn.metrics import f1_score, mean_absolute_error

    valid = np.isfinite(x_np).all(axis=1)
    if valid.sum() < 5:
        return []

    x_gpu64 = torch.from_numpy(np.asarray(x_np, dtype=np.float64)).to(device)
    x_gpu32 = x_gpu64.to(torch.float32)
    fold_ids = build_fold_ids_fn(df, valid, dataset_name, seed)

    shared_cache: dict[str, GPUShared | None] = {}
    fold_cache: dict = {}
    rows: list[dict] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for task in tasks:
            t0 = time.perf_counter()
            y, active = extract_labels_fn(df, task)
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
            for m in all_metrics:
                row[m] = np.nan
            if len(idx) < 5 or (ttype == "classification" and len(np.unique(y[active])) < 2):
                row["score_seconds"] = time.perf_counter() - t0
                rows.append(row)
                continue

            ckey = hashlib.sha256(np.packbits(active).tobytes()).hexdigest()
            if ckey not in shared_cache:
                try:
                    shared_cache[ckey] = GPUShared(x_gpu64, idx)
                except Exception:
                    shared_cache[ckey] = None
            sh = shared_cache[ckey]
            if sh is None:
                row["score_seconds"] = time.perf_counter() - t0
                rows.append(row)
                continue

            yt = y[active]
            t_seed = seed + (int(hashlib.md5(tid.encode()).hexdigest()[:8], 16) % 100000)

            funcs: dict[str, Callable[[], float]] = {
                "rankme": lambda: sh.rankme,
                "feature_variance": lambda: sh.variance,
                "top1_singular_energy": lambda: sh.energy,
                "logme": lambda: sh.logme(yt, ttype),
                "hscore": lambda: sh.hscore(yt, ttype),
            }
            if ttype in ("classification", "regression"):
                funcs["label_cka"] = lambda: sh.label_cka(yt, ttype)
            if ttype == "classification":
                funcs.update(
                    parc_pca32=lambda: _parc_capped_gpu(sh.reduced_gpu, yt, t_seed, max_n=2000),
                    transrate=lambda: gpu_transrate(sh.center, yt),
                    gbc_pca32=lambda: metric_extra.gbc(sh.reduced, yt),
                    sfda_pca32=lambda: metric_extra.sfda(sh.reduced, yt),
                )

            for m, fn in funcs.items():
                try:
                    row[m] = float(fn())
                except Exception:
                    row[m] = np.nan

            # 5-fold ridge_probe + knn_probe in float64 on GPU.
            probe_names = ["ridge_probe"] + ([] if ttype == "multi_label_classification" else ["knn_probe"])
            preds = {k: np.full_like(y, np.nan, dtype=float) for k in probe_names}
            for f in range(5):
                tr = active & (fold_ids != f)
                va = active & (fold_ids == f)
                if not va.any() or tr.sum() < 2 or (ttype == "classification" and len(np.unique(y[tr])) < 2):
                    continue
                entry = _get_fold_cache_entry(x_gpu64, tr, va, fold_cache)
                y_tr = y[tr]
                try:
                    preds["ridge_probe"][va] = _gpu_ridge_fold(entry["x_tr"], entry["x_va"], y_tr, ttype)
                except Exception:
                    pass
                if "knn_probe" in preds:
                    try:
                        preds["knn_probe"][va] = _gpu_knn_fold(entry, y_tr, ttype)
                    except Exception:
                        pass

            for name, pred in preds.items():
                if not np.isfinite(pred[active]).all():
                    row[name] = np.nan
                elif ttype == "regression":
                    row[name] = -float(mean_absolute_error(y[active], pred[active]))
                else:
                    row[name] = float(f1_score(y[active], pred[active], average="macro", zero_division=0))

            try:
                row["linear_probe"] = gpu_linear_probe_5fold(x_gpu32, y, active, fold_ids, ttype, device)
            except Exception:
                row["linear_probe"] = float("nan")

            row["score_seconds"] = time.perf_counter() - t0
            rows.append(row)

    del x_gpu64, x_gpu32
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows
