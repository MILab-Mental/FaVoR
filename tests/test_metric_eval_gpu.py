"""Mathematical-equivalence & DDP sharding tests for utils/metric_eval_gpu.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from utils import pretrain_metric_eval as pme
from utils.metric_eval_gpu import (
    GPUShared,
    gpu_ledoit_wolf_shrinkage,
    gpu_parc,
    gpu_transrate,
    score_dataset_stream_gpu,
)


def _cpu_ref_dataframe(n: int = 240, seed: int = 7) -> tuple[pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "split": ["0"] * n,
            "_subject": [f"subj_{i % 15}" for i in range(n)],
            "cls_bin": rng.integers(1, 3, size=n).astype(str),
            "cls_multi": rng.integers(1, 6, size=n).astype(str),
            "reg_y": rng.normal(10.0, 3.0, size=n).round(4).astype(str),
            "ml_y": [
                "|".join(str(c) for c in sorted(rng.choice(np.arange(1, 7), size=rng.integers(1, 3), replace=False)))
                for _ in range(n)
            ],
        }
    )
    # Force one constant column in ml_y to test OneVsRest constant-column parity.
    df["ml_y"] = [f"{row}|6" if "|6" not in row else row for row in df["ml_y"]]
    # Leave some missing labels so tasks produce distinct active masks.
    df.loc[0:9, "cls_multi"] = ""
    df.loc[5:14, "reg_y"] = ""

    tasks = [
        {"task_id": "t_bin", "scope": "s", "label_column": "cls_bin", "task_type": "classification", "num_class": "2"},
        {"task_id": "t_multi", "scope": "s", "label_column": "cls_multi", "task_type": "classification", "num_class": "5"},
        {"task_id": "t_reg", "scope": "s", "label_column": "reg_y", "task_type": "regression", "num_class": "1"},
        {"task_id": "t_ml", "scope": "s", "label_column": "ml_y", "task_type": "multi_label_classification", "num_class": "6"},
    ]
    return df, tasks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU float64 parity tests")
def test_gpu_float64_end_to_end_parity_over_and_under_determined(tmp_path: Path):
    """Compare all 13 metrics between CPU reference and GPU float64 for both N > D and N < D."""
    import extra_metrics as metric_extra
    import score20 as metric_score20

    dev = torch.device("cuda:0")
    for n, d in [(240, 64), (120, 256)]:
        rng = np.random.default_rng(100 + n)
        df, tasks = _cpu_ref_dataframe(n=n, seed=100 + n)
        csv_path = tmp_path / f"ds_{n}.csv"
        df.to_csv(csv_path, index=False)

        x_np = rng.standard_normal((n, d), dtype=np.float32)
        # Inject one NaN row to test valid-mask filtering parity.
        x_np[3, 0] = np.nan

        # CPU reference via existing rank-0 CPU path (workers=1).
        feats = {"test_LV": {"va": x_np}}
        by_ds = {"test_LV": tasks}
        cpu_rows = pme._score_cpu_rank0(
            feats, {"test_LV": csv_path}, by_ds, seed=42, tag="t", cfg={"metric_workers": 1}, device=dev
        )
        gpu_rows = score_dataset_stream_gpu(
            dataset_name="test_LV",
            stream_name="va",
            df=df,
            x_np=x_np,
            tasks=tasks,
            seed=42,
            tag="t",
            device=dev,
            all_metrics=pme.ALL_METRICS,
            extract_labels_fn=pme._extract_labels,
            build_fold_ids_fn=pme._build_fold_ids,
        )
        cpu_by_tid = {r["task_id"]: r for r in cpu_rows}
        gpu_by_tid = {r["task_id"]: r for r in gpu_rows}
        assert set(cpu_by_tid) == set(gpu_by_tid)

        for tid in cpu_by_tid:
            rc, rg = cpu_by_tid[tid], gpu_by_tid[tid]
            for m in pme.ALL_METRICS:
                vc, vg = rc[m], rg[m]
                if np.isnan(vc):
                    assert np.isnan(vg), f"n={n},d={d},tid={tid},m={m}: cpu nan vs gpu {vg}"
                else:
                    tol = 1e-4 if m == "linear_probe" else 1e-6
                    assert np.isclose(vc, vg, rtol=tol, atol=tol), (
                        f"n={n},d={d},tid={tid},m={m}: cpu={vc} vs gpu={vg}"
                    )

        # Direct check on shrinkage & transrate with ties.
        valid = np.isfinite(x_np).all(axis=1)
        idx = np.flatnonzero(valid)
        sh_cpu = metric_score20.Shared(x_np, idx)
        sh_gpu = GPUShared(torch.from_numpy(x_np.astype(np.float64)).to(dev), idx)
        assert np.isclose(sh_cpu.shrink, gpu_ledoit_wolf_shrinkage(sh_gpu.center), rtol=1e-12, atol=1e-12)
        y_cls = df.loc[idx, "cls_multi"].replace("", "1").to_numpy()
        assert np.isclose(metric_extra.transrate(sh_cpu.x, y_cls), gpu_transrate(sh_gpu.center, y_cls), rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU PARC tie test")
def test_gpu_parc_exact_with_duplicate_rows():
    """Ensure average-tie rank handling matches scipy.stats.rankdata exactly and PARC matches within ULP tie jitter."""
    import extra_metrics as metric_extra
    from scipy.stats import rankdata
    from utils.metric_eval_gpu import _gpu_rankdata_average

    dev = torch.device("cuda:0")
    v = torch.tensor([0.5, 0.1, 0.2, 0.2, 0.5, 0.5], dtype=torch.float64, device=dev)
    assert np.allclose(_gpu_rankdata_average(v).cpu().numpy(), rankdata(v.cpu().numpy(), method="average"), atol=1e-12)

    rng = np.random.default_rng(19)
    xr = rng.standard_normal((120, 16), dtype=np.float64)
    yr = rng.integers(0, 4, size=120)
    assert np.isclose(metric_extra.parc(xr, yr), gpu_parc(torch.from_numpy(xr).to(dev), yr), rtol=1e-11, atol=1e-11)

    # Duplicate rows can trigger ~1e-16 FMA dot-product differences on identical pairs, shifting ties slightly.
    xr[10:20] = xr[0:10]
    ref = metric_extra.parc(xr, yr)
    got = gpu_parc(torch.from_numpy(xr).to(dev), yr)
    assert np.isclose(ref, got, rtol=1e-4, atol=1e-4)


def test_build_gpu_score_payloads_balances_clinical_tasks():
    """Verify multi-task clinical dataset is split cleanly across 2 GPUs."""
    clinical_tasks = [
        {"task_id": f"c_{i}", "scope": "s", "label_column": "y", "task_type": "classification", "num_class": "2"}
        for i in range(13)
    ]
    public_tasks = [
        {"task_id": "p_ml", "scope": "s", "label_column": "y", "task_type": "multi_label_classification", "num_class": "23"},
        {"task_id": "p_cls", "scope": "s", "label_column": "y", "task_type": "classification", "num_class": "6"},
    ]
    feats_by_ds = {
        "3_私有临床数据_LV": {s: np.zeros((1000, 8), dtype=np.float32) for s in ("a", "v", "va")},
        "2_MER242526_SV": {s: np.zeros((500, 8), dtype=np.float32) for s in ("a", "v", "va")},
    }
    by_dataset = {"3_私有临床数据_LV": clinical_tasks, "2_MER242526_SV": public_tasks}
    buckets = pme._build_gpu_score_payloads(feats_by_ds, by_dataset, world_size=2)
    assert len(buckets) == 2

    clin_counts = [
        sum(len(chunk) for ds, _, chunk in b["jobs"] if ds == "3_私有临床数据_LV")
        for b in buckets
    ]
    assert sorted(clin_counts) == [19, 20]
    total_tasks = sum(len(chunk) for b in buckets for _, _, chunk in b["jobs"])
    assert total_tasks == 13 * 3 + 2 * 3
