#!/usr/bin/env python3
"""Sync all 10 rows of OUTPUT/figs/结果图表/FAVOR结果.csv directly from OUTPUT/favors."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .metrics import compute_metrics, load_predictions
from .specs import BASELINES_FT, FAVORS_ROOT, RESULTS_ROOT, ResolvedPred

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
        exp = "jepa-2to6s-instance8-attention" if is_mental else (
            "favor-2to6s-layer-weighted" if t_type == "regression" else "favor-2to6s"
        )
        p = FAVORS_ROOT / "finetune_a" / scope / task / exp / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "emotion2vec" in row_model:
        p = BASELINES_FT / "emotion2vec-plus-large/direct" / scope / task / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "FaVoR（V）" in row_model:
        exp = "instance-sentences8" if is_mental else (
            "FaVoR-112px-48f-8fps-e5-layer-weighted" if t_type == "regression" else "FaVoR-112px-48f-8fps-e5"
        )
        p = FAVORS_ROOT / "finetune_v" / scope / task / exp / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "V-JEPA 2" in row_model:
        p = BASELINES_FT / "vjepa2-vit-large/direct" / scope / task / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if "FaVoR（VA）" in row_model:
        route_map = {
            "anxiety-best": [FAVORS_ROOT / "finetune_va/mental-transfer" / task / "anxiety-best/logs/eval_best_predict.csv"],
            "depression-best": [FAVORS_ROOT / "finetune_va/mental-transfer" / task / "depression-best/logs/eval_best_predict.csv"],
            "total-best": [
                FAVORS_ROOT / "finetune_va/mental-transfer" / task / "total-best/logs/eval_best_predict.csv",
                FAVORS_ROOT / "finetune_va/ordinary" / task / "total-best-b16/logs/eval_best_predict.csv",
            ],
            "v2_core": [FAVORS_ROOT / "p1_eval/v2_core" / task / "logs/eval_best_predict.csv"],
            "v2_leakctrl": [FAVORS_ROOT / "p1_eval/v2_leakctrl" / task / "logs/eval_best_predict.csv"],
            "v2_p2_30k": [FAVORS_ROOT / "p2_eval/v2_30k" / task / "logs/eval_best_predict.csv"],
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


def sync_favor_csv() -> int:
    fav_csv = RESULTS_ROOT / "FAVOR结果.csv"
    with fav_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    changed = 0

    # 1. Refresh every cell whose eval_best_predict.csv exists in OUTPUT/favors
    for r_idx in range(1, len(rows)):
        row = rows[r_idx]
        if len(row) < 3:
            continue
        rmodel, rroute = row[0].strip(), row[1].strip()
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

    # 2. Re-apply **bold** on the best primary metric (3rd slot) per column
    for c_idx in range(2, len(header)):
        best_score = None
        for r_idx in range(1, len(rows)):
            cell = re.sub(r"\*", "", rows[r_idx][c_idx].strip())
            rows[r_idx][c_idx] = cell
            parts = cell.split("/")
            if len(parts) == 3 and cell != "-/-/-":
                try:
                    sc = float(parts[2])
                    if best_score is None or sc > best_score:
                        best_score = sc
                except ValueError:
                    pass
        if best_score is not None:
            for r_idx in range(1, len(rows)):
                cell = rows[r_idx][c_idx]
                parts = cell.split("/")
                if len(parts) == 3 and cell != "-/-/-":
                    try:
                        if abs(float(parts[2]) - best_score) < 1e-9:
                            rows[r_idx][c_idx] = f"**{cell}**"
                    except ValueError:
                        pass

    with fav_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"[SYNC FAVOR] updated {changed} cell values in {fav_csv}")
    return changed


if __name__ == "__main__":
    sync_favor_csv()
