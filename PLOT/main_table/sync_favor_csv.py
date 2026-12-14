#!/usr/bin/env python3
"""Sync all 10 rows of OUTPUT/figs/结果图表/FAVOR结果.csv directly from OUTPUT/favors."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .metrics import compute_metrics, load_predictions
from .specs import BASELINES_FT, FAVORS_ROOT, MODELS, RESULTS_ROOT, TASK_BY_NAME, ResolvedPred

_COMP_ALIAS = {
    "eat_da": "EAT (Domain Adaption)",
    "wavjepa_da": "WavJEPA (Domain Adaption)",
    "audiomae_da": "AudioMAE Large (Domain Adaption from Scratch)",
    "videomae_da": "VideoMAE (Domain Adaption)",
    "maskfeat_da": "MaskFeat (Domain Adaption)",
    "cavmae_da": "CAV-MAE Scale++ (Domain Adaption)",
    "avsiam_da": "AVSiam Large (Domain Adaption from Scratch)",
    "socialmae_da": "Social-MAE (Domain Adaption from Scratch)",
    "leavjepa_da": "LeAVJEPA (Domain Adaption from Scratch)",
    "favor_a": "FaVoR (A)",
    "favor_v": "FaVoR (V)",
    "favor_va": "FaVoR (VA)",
}

# Regression task names across all 71 tasks
REGRESSION_TASKS = {
    "CREMA-D-intensity", "IEMOCAP-valence", "IEMOCAP-activation", "IEMOCAP-dominance",
    "MER2023-pos-intensity", "MER242526-pos-intensity", "AVEC2014-PHQ",
    "CNSCED-intensity", "EMNS-intensity", "EMOVIE-pos-intensity",
    "CMDC-PHQ", "CMDC-HAMD", "EATD-Corpus-SDS", "PDCH-HAMD",
}
MULTILABEL_TASKS = {"MER242526-26openset", "CNSCED-emotion", "M3ED-emotion"}


def _task_type(col: str) -> str:
    if col in REGRESSION_TASKS:
        return "regression"
    if col in MULTILABEL_TASKS:
        return "multilabel"
    return "classification"


def _resolve_favor_row_csv(row_model: str, row_route: str, task: str) -> Path | None:
    t_type = _task_type(task)
    # Determine scope (mental vs ordinary)
    is_mental = (
        task.startswith(("DSM-", "DSMxSCL-", "SCL-", "RESULT-"))
        or task in ("MINI", "MOAS", "PAYKEL")
    )
    scope = "mental" if is_mental else "ordinary"

    if "FaVoR（A）" in row_model:
        p_new = FAVORS_ROOT / "finetune/audio/formal_3ep_lr5e6" / task / "logs/eval_best_predict.csv"
        if p_new.is_file():
            return p_new
        exp = "jepa-2to6s-instance8-attention" if is_mental else (
            "favor-2to6s-layer-weighted" if t_type == "regression" else "favor-2to6s"
        )
        p = FAVORS_ROOT / "finetune/audio/legacy" / scope / task / exp / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "emotion2vec" in row_model:
        p = BASELINES_FT / "emotion2vec-plus-large/direct" / scope / task / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "FaVoR（V）" in row_model:
        p_new = FAVORS_ROOT / "finetune/video/formal_3ep_lr15e6" / task / "logs/eval_best_predict.csv"
        if p_new.is_file():
            return p_new
        exp = "instance-sentences8" if is_mental else (
            "FaVoR-112px-48f-8fps-e5-layer-weighted" if t_type == "regression" else "FaVoR-112px-48f-8fps-e5"
        )
        p = FAVORS_ROOT / "finetune/video/legacy" / scope / task / exp / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "V-JEPA 2" in row_model:
        p = BASELINES_FT / "vjepa2-vit-large/direct" / scope / task / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "FaVoR（VA）" in row_model:
        route_map = {
            "anxiety-best": [FAVORS_ROOT / "finetune/va/legacy/mental-transfer" / task / "anxiety-best/logs/eval_best_predict.csv"],
            "depression-best": [FAVORS_ROOT / "finetune/va/legacy/mental-transfer" / task / "depression-best/logs/eval_best_predict.csv"],
            "total-best": [
                FAVORS_ROOT / "finetune/va/legacy/mental-transfer" / task / "total-best/logs/eval_best_predict.csv",
                FAVORS_ROOT / "finetune/va/legacy/ordinary" / task / "total-best-b16/logs/eval_best_predict.csv",
            ],
            "v2_core": [FAVORS_ROOT / "archive_ablation/p1_eval/v2_core" / task / "logs/eval_best_predict.csv"],
            "v2_leakctrl": [FAVORS_ROOT / "archive_ablation/p1_eval/v2_leakctrl" / task / "logs/eval_best_predict.csv"],
            "v2_p2_30k": [FAVORS_ROOT / "finetune/va/v2_30k" / task / "logs/eval_best_predict.csv"],
            "v2_p2_30k_opt": [FAVORS_ROOT / "finetune/va/v2_30k_opt" / task / "logs/eval_best_predict.csv"],
        }
        for p in route_map.get(row_route, []):
            if p.is_file():
                return p
    return None


def _format_cell(pred_path: Path, t_type: str) -> str:
    arr = load_predictions(ResolvedPred(pred_path), t_type)
    m = compute_metrics(arr)
    if t_type == "regression":
        return f"{m['mae']:.4f}/{m['rmse']:.4f}/{m['r2']:.4f}"
    if t_type == "multilabel":
        exact_acc = float((arr.y_true == arr.y_pred).all(axis=1).mean()) * 100.0
        return f"{exact_acc:.2f}/{m['f1_macro']*100:.2f}/{m['auc_ovr_macro']:.4f}"
    return f"{m['accuracy']*100:.2f}/{m['f1_macro']*100:.2f}/{m['auc_ovr_macro']:.4f}"


def _rank_key(cell: str, t_type: str) -> float | None:
    parts = re.sub(r"\*", "", cell.strip()).split("/")
    if len(parts) != 3 or cell.strip() == "-/-/-":
        return None
    try:
        return -float(parts[0]) if t_type == "regression" else float(parts[1])
    except ValueError:
        return None


def _rebold_columns(rows: list[list[str]], start_col: int) -> None:
    header = rows[0]
    for c_idx in range(start_col, len(header)):
        t_type = _task_type(header[c_idx].strip())
        best_score = None
        for r_idx in range(1, len(rows)):
            cell = re.sub(r"\*", "", rows[r_idx][c_idx].strip())
            rows[r_idx][c_idx] = cell
            sc = _rank_key(cell, t_type)
            if sc is not None and (best_score is None or sc > best_score):
                best_score = sc
        if best_score is not None:
            for r_idx in range(1, len(rows)):
                sc = _rank_key(rows[r_idx][c_idx], t_type)
                if sc is not None and abs(sc - best_score) < 1e-9:
                    rows[r_idx][c_idx] = f"**{rows[r_idx][c_idx]}**"


def sync_favor_csv() -> int:
    fav_csv = RESULTS_ROOT / "FAVOR结果.csv"
    with fav_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    changed = 0

    # Ensure v2_p2_30k_opt row exists
    if not any(len(r) >= 2 and r[1].strip() == "v2_p2_30k_opt" for r in rows[1:]):
        rows.append(["FaVoR（VA）", "v2_p2_30k_opt"] + ["-/-/-"] * (len(header) - 2))

    # 1. Refresh every cell whose eval_best_predict.csv exists in OUTPUT/favors
    for r_idx in range(1, len(rows)):
        row = rows[r_idx]
        if len(row) < 3:
            continue
        rmodel, rroute = row[0].strip(), row[1].strip()
        if "FaVoR（A）" in rmodel and rroute != "formal_3ep_lr5e6":
            row[1] = "formal_3ep_lr5e6"
            rroute = row[1]
        elif "FaVoR（V）" in rmodel and rroute != "formal_3ep_lr15e6":
            row[1] = "formal_3ep_lr15e6"
            rroute = row[1]
        for c_idx, col in enumerate(header[2:], 2):
            task = col.strip()
            p = _resolve_favor_row_csv(rmodel, rroute, task)
            if p is None:
                continue
            new_val = _format_cell(p, _task_type(task))
            old_clean = re.sub(r"\*", "", row[c_idx].strip())
            if new_val != old_clean:
                print(f"  [UPDATE] {rmodel} | {rroute[:24]} | {task}: {old_clean} -> {new_val}")
                changed += 1
            row[c_idx] = new_val

    # 2. Re-apply **bold** on best per-column cell (max F1 for cls/ml, min MAE for reg)
    _rebold_columns(rows, start_col=2)

    with fav_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"[SYNC FAVOR] updated {changed} cell values in {fav_csv}")
    return changed


def sync_comparison_csv(all_results: dict) -> int:
    """Sync all 28 core tasks in 对比模型结果.csv directly from results_bootstrap.json."""
    comp_csv = RESULTS_ROOT / "对比模型结果.csv"
    with comp_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    header = [h.strip() for h in rows[0]]
    col_idx = {name: i for i, name in enumerate(header)}
    row_by_name = {r[0].strip(): r for r in rows[1:] if r}
    changed = 0

    for model in MODELS:
        csv_name = _COMP_ALIAS.get(model.key, model.display)
        row = row_by_name.get(csv_name)
        if row is None:
            continue
        for tname, tres in all_results.items():
            if tname not in col_idx or model.key not in tres:
                continue
            task = TASK_BY_NAME[tname]
            md = tres[model.key]["metrics"]
            if task.task_type == "regression":
                val = f"{md['mae']['point']:.4f}/{md['rmse']['point']:.4f}/{md['r2']['point']:.4f}"
            elif task.task_type == "multilabel":
                old_first = re.sub(r"\*", "", row[col_idx[tname]].strip()).split("/")[0]
                val = f"{old_first}/{md['f1_macro']['point']*100:.2f}/{md['auc_ovr_macro']['point']:.4f}"
            else:
                val = f"{md['accuracy']['point']*100:.2f}/{md['f1_macro']['point']*100:.2f}/{md['auc_ovr_macro']['point']:.4f}"
            old_clean = re.sub(r"\*", "", row[col_idx[tname]].strip())
            if val != old_clean:
                changed += 1
            row[col_idx[tname]] = val

    _rebold_columns(rows, start_col=1)
    with comp_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"[SYNC COMP] updated {changed} cell values in {comp_csv}")
    return changed


if __name__ == "__main__":
    sync_favor_csv()
