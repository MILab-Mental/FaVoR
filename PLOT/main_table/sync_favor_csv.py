#!/usr/bin/env python3
"""Build and sync the single master results table OUTPUT/favors/results_all.csv (41 rows x 71 tasks).

Layout:
  - Columns: model, route, <28 core tasks>, <43 extended tasks>
    * 28 core tasks order:
        13 Mental Core (RESULT-total / Depression / Anxiety first, then MINI, SCL/DSM, 6 DSMxSCL)
        -> 1 Open-source Mental (AVEC2014-PHQ)
        -> 8 Open-source Emotion Cls (7 cls + MER242526-26openset)
        -> 6 Open-source Emotion Reg
    * 43 extended tasks order:
        25 Mental non-core -> 7 Open-source Audio Mental -> 8 Audio Emotion Cls -> 3 Audio Emotion Reg
  - Rows (32 baselines + 9 FaVoR = 41 rows):
        32 competing baselines (13 Audio + 11 Video + 8 AV, route = direct / continued-pretrained / scratch-pretrained)
        + FaVoR (A) [formal_3ep_lr5e6]
        + FaVoR (V) [v2_bal_bs256_lr5e6_step-10000]
        + 7 FaVoR (VA) routes [anxiety-best, depression-best, total-best, v2_core, v2_leakctrl, v2_p2_30k, v2_p2_30k_opt]
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

from .metrics import compute_metrics, load_predictions
from .specs import BASELINES_FT, FAVORS_ROOT, MODELS, RESULTS_ALL_CSV, TASK_BY_NAME, ResolvedPred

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

# Canonical 71-task column order (28 core first, then 43 extended)
CORE_28_TASKS: tuple[str, ...] = (
    # 1. 13 Mental Core (3 RESULT-* first)
    "RESULT-total",
    "RESULT-Depression",
    "RESULT-Anxiety",
    "MINI",
    "SCL-Overall",
    "DSM-SuicidalIdeation",
    "DSM-SleepProblems",
    "DSMxSCL-Depression",
    "DSMxSCL-Anxiety",
    "DSMxSCL-SomaticSymptoms",
    "DSMxSCL-ObsessiveCompulsive",
    "DSMxSCL-AngerHostility",
    "DSMxSCL-PersonalityInterpersonal",
    # 2. 1 Open-source Mental
    "AVEC2014-PHQ",
    # 3. 8 Open-source Emotion Classification (7 cls + 1 openset)
    "RAVDESS-emotion",
    "CREMA-D-emotion",
    "MER2023-emotion",
    "MER242526-emotion",
    "EmotionTalk-emotion",
    "IEMOCAP-emotion",
    "RAVDESS-intensity",
    "MER242526-26openset",
    # 4. 6 Open-source Emotion Regression
    "CREMA-D-intensity",
    "MER2023-pos-intensity",
    "MER242526-pos-intensity",
    "IEMOCAP-valence",
    "IEMOCAP-activation",
    "IEMOCAP-dominance",
)

EXTENDED_43_TASKS: tuple[str, ...] = (
    # 25 Mental non-core
    "DSM-Depression",
    "DSM-Anger",
    "DSM-Mania",
    "DSM-Anxiety",
    "DSM-SomaticSymptoms",
    "DSM-Psychosis",
    "DSM-MemoryProblems",
    "DSM-RepetitiveThoughtsBehaviors",
    "DSM-Dissociation",
    "DSM-PersonalityFunctioning",
    "DSM-SubstanceUse",
    "SCL-Somatization",
    "SCL-ObsessiveCompulsive",
    "SCL-InterpersonalSensitivity",
    "SCL-Depression",
    "SCL-Anxiety",
    "SCL-Hostility",
    "SCL-PhobicAnxiety",
    "SCL-ParanoidIdeation",
    "SCL-Psychoticism",
    "DSMxSCL-PhobicAnxiety",
    "DSMxSCL-Psychosis",
    "DSMxSCL-PsychosisParanoidExpanded",
    "PAYKEL",
    "MOAS",
    # 7 Open-source Audio Mental
    "Androids-Corpus-label",
    "CMDC-label",
    "CMDC-PHQ",
    "CMDC-HAMD",
    "EATD-Corpus-SDS",
    "MODMA-label",
    "PDCH-HAMD",
    # 8 Open-source Audio Emotion Cls
    "ASVP-ESD-emotion",
    "ASVP-ESD-intensity",
    "CASIA-emotion",
    "CNSCED-emotion",
    "CSEMOTIONS-emotion",
    "EMNS-emotion",
    "ESD-Chinese-emotion",
    "M3ED-emotion",
    # 3 Open-source Audio Emotion Reg
    "CNSCED-intensity",
    "EMNS-intensity",
    "EMOVIE-pos-intensity",
)

ALL_71_TASKS: tuple[str, ...] = CORE_28_TASKS + EXTENDED_43_TASKS

REGRESSION_TASKS = {
    "CREMA-D-intensity", "IEMOCAP-valence", "IEMOCAP-activation", "IEMOCAP-dominance",
    "MER2023-pos-intensity", "MER242526-pos-intensity", "AVEC2014-PHQ",
    "CNSCED-intensity", "EMNS-intensity", "EMOVIE-pos-intensity",
    "CMDC-PHQ", "CMDC-HAMD", "EATD-Corpus-SDS", "PDCH-HAMD",
}
MULTILABEL_TASKS = {"MER242526-26openset", "CNSCED-emotion", "M3ED-emotion"}

FAVOR_VA_ROUTES: tuple[str, ...] = (
    "anxiety-best",
    "depression-best",
    "total-best",
    "v2_core",
    "v2_leakctrl",
    "v2_p2_30k",
    "v2_p2_30k_opt",
)


def _task_type(col: str) -> str:
    if col in REGRESSION_TASKS:
        return "regression"
    if col in MULTILABEL_TASKS:
        return "multilabel"
    return "classification"


def _is_mental(task: str) -> bool:
    return task.startswith(("DSM-", "DSMxSCL-", "SCL-", "RESULT-")) or task in ("MINI", "MOAS", "PAYKEL")


def _format_from_pred_csv(pred_path: Path, t_type: str) -> str:
    arr = load_predictions(ResolvedPred(pred_path), t_type)
    m = compute_metrics(arr)
    if t_type == "regression":
        return f"{m['mae']:.4f}/{m['rmse']:.4f}/{m['r2']:.4f}"
    if t_type == "multilabel":
        exact_acc = float((arr.y_true == arr.y_pred).all(axis=1).mean()) * 100.0
        return f"{exact_acc:.2f}/{m['f1_macro']*100:.2f}/{m['auc_ovr_macro']:.4f}"
    return f"{m['accuracy']*100:.2f}/{m['f1_macro']*100:.2f}/{m['auc_ovr_macro']:.4f}"


def _format_from_metrics_json(mf: Path, t_type: str) -> str | None:
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        ev = (data.get("evaluations") or {}).get("test") or {}
        if ev.get("scope", "full") != "full":
            return None
        m = ev.get("metrics") or {}
    except Exception:
        return None
    fields = ("mae", "rmse", "r2") if t_type == "regression" else ("accuracy", "f1_macro", "auc_ovr_macro")
    parts = []
    for i, f in enumerate(fields):
        v = m.get(f)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        if t_type != "regression" and i < 2:
            parts.append(f"{v * 100.0:.2f}")
        else:
            parts.append(f"{v:.4f}")
    return "/".join(parts)


def _format_from_bootstrap(md: dict, t_type: str, fallback_first: str = "0.00") -> str:
    if t_type == "regression":
        return f"{md['mae']['point']:.4f}/{md['rmse']['point']:.4f}/{md['r2']['point']:.4f}"
    if t_type == "multilabel":
        return f"{fallback_first}/{md['f1_macro']['point']*100:.2f}/{md['auc_ovr_macro']['point']:.4f}"
    return f"{md['accuracy']['point']*100:.2f}/{md['f1_macro']['point']*100:.2f}/{md['auc_ovr_macro']['point']:.4f}"


def _resolve_baseline_cell(bl_dir: str, bl_route: str, task: str) -> str | None:
    td = BASELINES_FT / bl_dir / bl_route / task
    if not td.is_dir():
        return None
    t_type = _task_type(task)
    mf = td / "metrics.json"
    if mf.is_file():
        val = _format_from_metrics_json(mf, t_type)
        if val is not None:
            return val
    pred = td / "logs/eval_best_predict.csv"
    if pred.is_file() and pred.stat().st_size > 0:
        return _format_from_pred_csv(pred, t_type)
    return None


def _resolve_favor_pred_csv(model_name: str, route: str, task: str) -> Path | None:
    t_type = _task_type(task)
    mental = _is_mental(task)

    if model_name == "FaVoR (A)":
        p_new = FAVORS_ROOT / "finetune/audio/formal_3ep_lr5e6" / task / "logs/eval_best_predict.csv"
        if p_new.is_file():
            return p_new
        exp = "jepa-2to6s-instance8-attention" if mental else (
            "favor-2to6s-layer-weighted" if t_type == "regression" else "favor-2to6s"
        )
        p = FAVORS_ROOT / "finetune/audio" / exp / task / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if model_name == "FaVoR (V)":
        p_new = FAVORS_ROOT / "finetune/video/v2_bal_bs256_lr5e6_step-10000" / task / "logs/eval_best_predict.csv"
        if p_new.is_file():
            return p_new
        exp = "instance-sentences8" if mental else (
            "FaVoR-112px-48f-8fps-e5-layer-weighted" if t_type == "regression" else "FaVoR-112px-48f-8fps-e5"
        )
        p = FAVORS_ROOT / "finetune/video" / exp / task / "logs/eval_best_predict.csv"
        return p if p.is_file() else None

    if model_name == "FaVoR (VA)":
        route_map = {
            "anxiety-best": [FAVORS_ROOT / "finetune/va/anxiety-best" / task / "logs/eval_best_predict.csv"],
            "depression-best": [FAVORS_ROOT / "finetune/va/depression-best" / task / "logs/eval_best_predict.csv"],
            "total-best": [
                FAVORS_ROOT / "finetune/va/total-best" / task / "logs/eval_best_predict.csv",
                FAVORS_ROOT / "finetune/va/total-best-b16" / task / "logs/eval_best_predict.csv",
            ],
            "v2_core": [FAVORS_ROOT / "archive_ablation/p1_eval/v2_core" / task / "logs/eval_best_predict.csv"],
            "v2_leakctrl": [FAVORS_ROOT / "archive_ablation/p1_eval/v2_leakctrl" / task / "logs/eval_best_predict.csv"],
            "v2_p2_30k": [FAVORS_ROOT / "finetune/va/v2_30k" / task / "logs/eval_best_predict.csv"],
            "v2_p2_30k_opt": [FAVORS_ROOT / "finetune/va/v2_30k_opt" / task / "logs/eval_best_predict.csv"],
        }
        for p in route_map.get(route, []):
            if p.is_file():
                return p
    return None


def _rank_key(cell: str, t_type: str, policy: str = "best_f1_mae") -> float | None:
    cleaned = re.sub(r"\*", "", (cell or "").strip())
    parts = cleaned.split("/")
    if len(parts) != 3 or cleaned in ("-/-/-", "---", "N/A"):
        return None
    try:
        if policy == "best_auc_r2":
            return float(parts[2])
        return -float(parts[0]) if t_type == "regression" else float(parts[1])
    except ValueError:
        return None


def _rebold_columns(rows: list[list[str]], start_col: int = 2) -> None:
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


def _row_specs() -> list[tuple[str, str, str | None, str, str]]:
    """Return all 41 canonical rows: (display_name, route, model_key_or_none, bl_dir, bl_route)."""
    specs: list[tuple[str, str, str | None, str, str]] = []
    # 32 baselines (Audio 13 -> Video 11 -> AV 8)
    for m in MODELS:
        if m.source != "baseline":
            continue
        disp = _COMP_ALIAS.get(m.key, m.display)
        specs.append((disp, m.bl_route, m.key, m.bl_dir, m.bl_route))
    # 9 FaVoR rows
    specs.append(("FaVoR (A)", "formal_3ep_lr5e6", "favor_a", "", ""))
    specs.append(("FaVoR (V)", "v2_bal_bs256_lr5e6_step-10000", "favor_v", "", ""))
    for r in FAVOR_VA_ROUTES:
        specs.append(("FaVoR (VA)", r, None, "", ""))
    return specs


def sync_results_all_csv(all_results: dict | None = None, out_csv: Path = RESULTS_ALL_CSV) -> int:
    """Build or refresh OUTPUT/favors/results_all.csv (41 rows x 71 tasks)."""
    existing: dict[tuple[str, str], dict[str, str]] = {}
    if out_csv.is_file():
        with out_csv.open(encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                m = (r.get("model") or "").strip()
                rt = (r.get("route") or "").strip()
                existing[(m, rt)] = {k.strip(): re.sub(r"\*", "", (v or "").strip()) for k, v in r.items()}

    header = ["model", "route", *ALL_71_TASKS]
    rows: list[list[str]] = [header]
    changed = 0

    for disp, route, mkey, bl_dir, bl_route in _row_specs():
        prev_row = existing.get((disp, route), {})
        out_row = [disp, route]
        for task in ALL_71_TASKS:
            t_type = _task_type(task)
            val: str | None = None
            # 1. Exact bootstrap point estimates for the 28 core tasks when provided
            if all_results is not None and mkey is not None and task in all_results and mkey in all_results[task]:
                prev_first = (prev_row.get(task) or "0.00/-/-").split("/")[0]
                if t_type == "multilabel" and prev_first in ("-", ""):
                    prev_first = "0.00"
                val = _format_from_bootstrap(all_results[task][mkey]["metrics"], t_type, fallback_first=prev_first)
            # 2. Direct disk scan for baselines or FaVoR routes
            if val is None:
                if bl_dir:
                    val = _resolve_baseline_cell(bl_dir, bl_route, task)
                else:
                    p = _resolve_favor_pred_csv(disp, route, task)
                    if p is not None:
                        val = _format_from_pred_csv(p, t_type)
            # 3. Fallback to previous cell or unstarted marker
            if val is None:
                val = prev_row.get(task) or "-/-/-"
            old_val = prev_row.get(task) or "-/-/-"
            if val != old_val:
                changed += 1
            out_row.append(val)
        rows.append(out_row)

    _rebold_columns(rows, start_col=2)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"[SYNC ALL] wrote {len(rows)-1} rows x {len(ALL_71_TASKS)} tasks -> {out_csv} (changed={changed})")
    return changed


def load_collapsed_results(
    csv_path: Path = RESULTS_ALL_CSV,
    policy: str | None = None,
) -> tuple[list[str], dict[str, dict[str, tuple[float, float, float]]]]:
    """Load the unified 41-row table and collapse the 7 FaVoR (VA) rows into 1 model entry (35 models total)."""
    pol = (policy or os.environ.get("FAVOR_VA_ROUTE", "best_f1_mae")).strip()
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    va_scores: dict[str, float] = {}

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        task_cols = [c.strip() for c in (reader.fieldnames or []) if c.strip() not in ("model", "route")]
        for row in reader:
            model = (row.get("model") or "").strip()
            route = (row.get("route") or "").strip()
            is_va = (model == "FaVoR (VA)")
            if is_va and pol in FAVOR_VA_ROUTES and route != pol:
                continue
            bucket = out.setdefault(model, {})
            for task in task_cols:
                cell = re.sub(r"\*", "", (row.get(task) or "").strip())
                if not cell or cell in ("-/-/-", "～/～/～", "---", "N/A"):
                    continue
                parts = cell.split("/")
                if len(parts) != 3:
                    continue
                try:
                    triplet = (float(parts[0]), float(parts[1]), float(parts[2]))
                except ValueError:
                    continue
                if any(not math.isfinite(v) for v in triplet):
                    continue
                if not is_va or pol in FAVOR_VA_ROUTES:
                    bucket[task] = triplet
                else:
                    sc = _rank_key(cell, _task_type(task), pol)
                    if sc is not None and (task not in va_scores or sc > va_scores[task]):
                        va_scores[task] = sc
                        bucket[task] = triplet
    return task_cols, out


def sync_favor_csv() -> int:
    """Refresh OUTPUT/favors/results_all.csv from disk."""
    return sync_results_all_csv(all_results=None)


def sync_comparison_csv(all_results: dict) -> int:
    """Sync bootstrap point estimates into OUTPUT/favors/results_all.csv."""
    return sync_results_all_csv(all_results=all_results)


if __name__ == "__main__":
    sync_results_all_csv()
