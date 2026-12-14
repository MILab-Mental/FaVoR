#!/usr/bin/env python3
"""Auto-generate Table 2, concise LaTeX numeric macros (numbers.tex), and a diff audit.

Single source of truth:
  - OUTPUT/figs/主表/results_bootstrap.json  (35x28 point estimates, 95% CIs, paired P values)
  - PLOT/secondary_figures/clinical_data.py  (participant-level subgroup, calibration, utility)
  - OUTPUT/interpretability/analysis_summary.json  (probability correlations & cross-passage ICC)
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from PLOT.main_table.specs import MODELS, TASK_BY_NAME, TASKS
from PLOT.secondary_figures.clinical_data import (
    CLINICAL_TASKS_13,
    calibration_summary,
    cluster_bootstrap_metrics,
    load_task_predictions,
    operating_point_metrics,
    participant_aggregate,
)
from utils.finetune_catalog import read_tasks

BOOT_JSON = ROOT / "OUTPUT/figs/主表/results_bootstrap.json"
INTERP_JSON = ROOT / "OUTPUT/interpretability/analysis_summary.json"
PAPER_DIR = ROOT / "OUTPUT/paper"
TABLE2_TEX = PAPER_DIR / "tables/main_tables/table2_benchmark_summary.tex"
NUMBERS_TEX = PAPER_DIR / "sections/numbers.tex"
AUDIT_MD = ROOT / "ai_cache/paper_sync_diff.md"

CLIN13 = [t.name for t in TASKS[:13]]
EMO7 = [t.name for t in TASKS[13:20]]
PUB15 = [t.name for t in TASKS[13:]]
REG6 = [t.name for t in TASKS[21:27]]  # 6 affective regressions (excl. AVEC2014-PHQ)

BASE_SHORT = {
    "cavmae": "CAV-MAE S++",
    "cavmae_da": "CAV-MAE (DA)",
    "avsiam_da": "AVSiam-L (DA-S)",
    "audiomae_da": "AudioMAE-L (DA-S)",
    "leavjepa_da": "LeAVJEPA (DA-S)",
    "socialmae_da": "Social-MAE (DA-S)",
    "eat_da": "EAT (DA)",
    "wavjepa_da": "WavJEPA (DA)",
    "videomae_da": "VideoMAE (DA)",
    "maskfeat_da": "MaskFeat (DA)",
}

TABLE2_TASKS: list[tuple[str, str]] = [
    # Panel A: 13 clinical classification tasks
    ("RESULT-total", "Clinician-assessed overall disorder"),
    ("RESULT-Depression", "Clinician-assessed depression"),
    ("RESULT-Anxiety", "Clinician-assessed anxiety"),
    ("MINI", "MINI suicidality (3-class)"),
    ("SCL-Overall", "SCL-90 global distress"),
    ("DSM-SuicidalIdeation", "DSM-5 suicidal ideation"),
    ("DSM-SleepProblems", "DSM-5 sleep problems"),
    ("DSMxSCL-Depression", r"DSM-5 $\times$ SCL-90 depression"),
    ("DSMxSCL-Anxiety", r"DSM-5 $\times$ SCL-90 anxiety"),
    ("DSMxSCL-SomaticSymptoms", r"DSM-5 $\times$ SCL-90 somatic"),
    ("DSMxSCL-ObsessiveCompulsive", r"DSM-5 $\times$ SCL-90 OCD"),
    ("DSMxSCL-AngerHostility", r"DSM-5 $\times$ SCL-90 anger/hostility"),
    ("DSMxSCL-PersonalityInterpersonal", r"DSM-5 $\times$ SCL-90 interpersonal"),
    # Panel B1: 7 public discrete emotion classification tasks
    ("RAVDESS-emotion", "RAVDESS Emotion (8-class)"),
    ("CREMA-D-emotion", "CREMA-D Emotion (6-class)"),
    ("MER2023-emotion", "MER2023 Emotion (6-class)"),
    ("MER242526-emotion", "MER242526 Emotion (6-class)"),
    ("EmotionTalk-emotion", "EmotionTalk Emotion (7-class)"),
    ("IEMOCAP-emotion", "IEMOCAP Emotion (9-class)"),
    ("RAVDESS-intensity", "RAVDESS Intensity (2-class)"),
    # Panel B2: 1 public open-set multi-label task
    ("MER242526-26openset", "MER242526 Open-Set (23-label)"),
    # Panel B3: 7 public continuous regression tasks
    ("CREMA-D-intensity", "CREMA-D Intensity"),
    ("MER2023-pos-intensity", "MER2023 Valence Intensity"),
    ("MER242526-pos-intensity", "MER242526 Valence Intensity"),
    ("IEMOCAP-valence", "IEMOCAP Valence"),
    ("IEMOCAP-activation", "IEMOCAP Activation"),
    ("IEMOCAP-dominance", "IEMOCAP Dominance"),
    ("AVEC2014-PHQ", "AVEC2014-PHQ (Depression)"),
]

# 3-metric triplets per task type: (metric_key, scale, decimals, higher_is_better)
TABLE2_TRIPLETS: dict[str, tuple[tuple[str, float, int, bool], ...]] = {
    "classification": (
        ("accuracy", 100.0, 2, True),
        ("f1_macro", 100.0, 2, True),
        ("auc_ovr_macro", 1.0, 3, True),
    ),
    "multilabel": (
        ("average_precision_macro", 100.0, 2, True),
        ("f1_macro", 100.0, 2, True),
        ("auc_ovr_macro", 1.0, 3, True),
    ),
    "regression": (
        ("mae", 1.0, 2, False),
        ("rmse", 1.0, 2, False),
        ("r2", 1.0, 3, True),
    ),
}


def _pt(boot: dict, task: str, model: str, metric: str, scale: float = 1.0) -> float:
    return float(boot[task][model]["metrics"][metric]["point"]) * scale


def _ci(boot: dict, task: str, model: str, metric: str, scale: float = 1.0, dec: int = 3) -> str:
    md = boot[task][model]["metrics"][metric]
    return f"{md['ci_lo']*scale:.{dec}f}--{md['ci_hi']*scale:.{dec}f}"


def _pval(boot: dict, task: str, model: str, metric: str) -> float:
    return float(boot[task][model]["metrics"][metric]["p_value"])


def _fmt_p(p: float) -> str:
    if math.isnan(p):
        return "---"
    if p < 0.001:
        return r"$<0.001$"
    if p < 0.01:
        return f"${p:.3f}$"
    if p < 0.05:
        return f"${p:.3f}$"
    return f"${p:.2f}$"


def _fmt_p_text(p: float) -> str:
    if p < 0.001:
        return r"<0.001"
    if p < 0.05:
        return f"={p:.3f}"
    return f"={p:.2f}"


def _best_baseline(boot: dict, task: str, metric: str, higher: bool) -> tuple[str, str]:
    cands = []
    for m in MODELS:
        if m.is_ours or m.key not in boot[task]:
            continue
        v = boot[task][m.key]["metrics"][metric]["point"]
        cands.append((v if higher else -v, m.key, BASE_SHORT.get(m.key, m.display)))
    cands.sort(reverse=True)
    return cands[0][1], cands[0][2]


def _train_counts() -> dict[str, int]:
    from datasets.common.instances import sentence_identity

    catalog = {r["task_id"]: r for r in read_tasks(ROOT)}
    by_csv: dict[Path, list[str]] = {}
    for t in TASKS:
        p = ROOT / catalog[t.name]["csv_path"]
        by_csv.setdefault(p, []).append(t.name)
    out: dict[str, int] = {}
    for csv_path, tnames in by_csv.items():
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        is_lv = csv_path.stem.endswith("_LV")
        pcol = "video_path" if "video_path" in df.columns else "audio_path"
        for t in tnames:
            col = f"{catalog[t]['label_column']}_split"
            if TASK_BY_NAME[t].scope == "mental":
                sub = df.loc[df[col] == 0, pcol].dropna()
                out[t] = len({sentence_identity(str(x))[0] for x in sub})
            else:
                out[t] = int((df[col] == 0).sum())
    return out


def _composite6(boot: dict, model: str) -> float:
    parts = [
        np.mean([_pt(boot, t, model, "accuracy", 100) for t in CLIN13]),
        np.mean([_pt(boot, t, model, "f1_macro", 100) for t in CLIN13]),
        np.mean([_pt(boot, t, model, "auc_ovr_macro", 100) for t in CLIN13]),
        np.mean([_pt(boot, t, model, "accuracy", 100) for t in EMO7]),
        np.mean([_pt(boot, t, model, "f1_macro", 100) for t in EMO7]),
        np.mean([_pt(boot, t, model, "auc_ovr_macro", 100) for t in EMO7]),
    ]
    return float(np.mean(parts))


def _sig_tex(sig: str) -> str:
    if not sig:
        return ""
    if sig == "NS":
        return r"~{\tiny (NS)}"
    return rf"~($^{{{sig}}}$)"


def _ci_box(boot: dict, task: str, model: str, metric: str, scale: float, dec: int) -> str:
    md = boot[task][model]["metrics"][metric]
    return rf"{{\tiny [{md['ci_lo']*scale:.{dec}f}, {md['ci_hi']*scale:.{dec}f}]}}"


def _best_group_baseline(boot: dict, tasks: list[str], metric: str, higher: bool) -> tuple[str, str]:
    cands = []
    for m in MODELS:
        if m.is_ours:
            continue
        vals = [boot[t][m.key]["metrics"][metric]["point"] for t in tasks if m.key in boot[t]]
        if len(vals) != len(tasks):
            continue
        v = float(np.mean(vals))
        cands.append((v if higher else -v, m.key, BASE_SHORT.get(m.key, m.display)))
    cands.sort(reverse=True)
    return cands[0][1], cands[0][2]


def _render_mean_row(boot: dict, label: str, tasks: list[str], triplet: list[tuple], sel_metric: str, sel_higher: bool) -> str:
    bkey, bname = _best_group_baseline(boot, tasks, sel_metric, sel_higher)
    va_pts, bs_pts = [], []
    for mkey, scale, dec, higher in triplet:
        va_v = float(np.mean([_pt(boot, t, "favor_va", mkey, scale) for t in tasks]))
        bs_v = float(np.mean([_pt(boot, t, bkey, mkey, scale) for t in tasks]))
        va_s = f"{va_v:.{dec}f}"
        bs_s = f"{bs_v:.{dec}f}"
        if (va_v >= bs_v) if higher else (va_v <= bs_v):
            va_s = rf"\textbf{{{va_s}}}"
        else:
            bs_s = rf"\textbf{{{bs_s}}}"
        va_pts.append(va_s)
        bs_pts.append(bs_s)
    return rf"\textbf{{{label}}} & --- & {' & '.join(va_pts)} & \textit{{{bname}}} & {' & '.join(bs_pts)} \\"


def render_table2(boot: dict, n_train: dict[str, int]) -> list[str]:
    """Render 3-metric Table 2 with 95% CIs below point estimates and single-model group mean summaries."""
    flags: list[str] = []
    lines = [
        r"\begin{table*}[p]",
        r"\centering",
        (
            r"\caption{\textbf{Three-metric benchmark performance of \favorVA{} versus the strongest competing baseline across all \nCoreTasks{} core tasks (\nClinicalTasks{} clinical mental health tasks and \nPublicTasks{} public affective and mental health benchmarks).} "
            r"For each task, the first row reports point estimates across three canonical metrics (Acc, F1, and AUROC for classification; AP, F1, and AUROC for open-set multi-label recognition; MAE, RMSE, and $R^2$ for regression) and the second row reports 95\% confidence intervals (CIs) from 1,000 bootstrap replicates. "
            r"Per-task rows compare \favorVA{} against the highest-scoring individual model among all \nBaselines{} competing baselines on that task (selected by Macro-F1 for classification/multi-label or MAE for regression; spanning 10 distinct models across Panel~A), whereas summary mean rows compare \favorVA{} against the strongest single competing baseline averaged across the entire task group; complete \nModels{}-model tables appear in Supplementary Section~\ref{sec:supp-full-results}. "
            r"Columns $n_{\text{tr}}/n_{\text{ev}}$ report training and evaluation counts (reading sessions for Panel~A; utterance clips for Panel~B). "
            r"Better scores per metric between \favorVA{} and the competing baseline are in \textbf{bold}. "
            r"Two-sided paired bootstrap significance against \favorVA{}: $^*$ $P<0.05$, $^{**}$ $P<0.01$, $^{***}$ $P<0.001$, NS $P\ge 0.05$. "
            r"Abbreviations: CAV-MAE S++, CAV-MAE Scale++; DA, continued domain adaptation; DA-S, from-scratch domain adaptation.}"
        ),
        r"\label{tab:main_results_summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\renewcommand{\arraystretch}{0.93}",
        r"\sbox0{%",
        r"\begin{tabular}{@{}lr lll l lll@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{\favorVA{}}} & \multicolumn{4}{c}{\textbf{Strongest Competing Baseline}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-9}",
        r"\textbf{Task} & \textbf{$n_{\text{tr}}/n_{\text{ev}}$} & \textbf{Acc (\%)$\uparrow$} & \textbf{F1 (\%)$\uparrow$} & \textbf{AUROC$\uparrow$} & \textbf{Model} & \textbf{Acc (\%)$\uparrow$} & \textbf{F1 (\%)$\uparrow$} & \textbf{AUROC$\uparrow$} \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{\textbf{Panel A: Internal Clinical Mental Health Screening (13 Core Tasks; Overall Eligible Scorability: \todo{Scorable \%})}}} \\",
    ]

    gaps = {4, 7}
    for idx, (tid, label) in enumerate(TABLE2_TASKS):
        if idx == 13:
            lines.append(r"\cmidrule(lr){1-9}")
            lines.append(_render_mean_row(boot, "Clinical 13-Task Mean", CLIN13, TABLE2_TRIPLETS["classification"], "f1_macro", True))
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{9}{@{}l}{\textit{\textbf{Panel B: Public Affective \& Mental Health Benchmarks (15 Core Tasks)}}} \\")
        elif idx == 20:
            lines.append(r"\cmidrule(lr){1-9}")
            lines.append(_render_mean_row(boot, "Emotion 7-Task Mean", EMO7, TABLE2_TRIPLETS["classification"], "f1_macro", True))
            lines.append(r"\cmidrule(lr){1-9}")
            lines.append(r"\textit{Open-Set Multi-Label} & & \textbf{AP (\%)$\uparrow$} & \textbf{F1 (\%)$\uparrow$} & \textbf{AUROC$\uparrow$} & \textbf{Model} & \textbf{AP (\%)$\uparrow$} & \textbf{F1 (\%)$\uparrow$} & \textbf{AUROC$\uparrow$} \\")
        elif idx == 21:
            lines.append(r"\cmidrule(lr){1-9}")
            lines.append(r"\textit{Continuous Regression} & & \textbf{MAE$\downarrow$} & \textbf{RMSE$\downarrow$} & \textbf{$R^2\uparrow$} & \textbf{Model} & \textbf{MAE$\downarrow$} & \textbf{RMSE$\downarrow$} & \textbf{$R^2\uparrow$} \\")
        elif idx == 27:
            lines.append(r"\cmidrule(lr){1-9}")
            lines.append(_render_mean_row(boot, "Affective 6-Task Mean", REG6, TABLE2_TRIPLETS["regression"], "mae", False))
            lines.append(r"\addlinespace[2pt]")
        elif idx in gaps:
            lines.append(r"\addlinespace[2pt]")

        ttype = TASK_BY_NAME[tid].task_type
        triplet = TABLE2_TRIPLETS[ttype]
        sel_metric, sel_higher = ("mae", False) if ttype == "regression" else ("f1_macro", True)
        bkey, bname = _best_baseline(boot, tid, sel_metric, sel_higher)
        n_ev = int(boot[tid]["favor_va"]["n_samples"])

        va_pts, va_cis, bs_pts, bs_cis = [], [], [], []
        for mkey, scale, dec, higher in triplet:
            va_v = _pt(boot, tid, "favor_va", mkey, scale)
            bs_v = _pt(boot, tid, bkey, mkey, scale)
            va_s = f"{va_v:.{dec}f}"
            bs_s = f"{bs_v:.{dec}f}"
            va_better = (va_v >= bs_v) if higher else (va_v <= bs_v)
            if va_better:
                va_s = rf"\textbf{{{va_s}}}"
            else:
                bs_s = rf"\textbf{{{bs_s}}}"
            sig = boot[tid][bkey]["metrics"][mkey].get("sig", "")
            va_pts.append(va_s)
            va_cis.append(_ci_box(boot, tid, "favor_va", mkey, scale, dec))
            bs_pts.append(bs_s + _sig_tex(sig))
            bs_cis.append(_ci_box(boot, tid, bkey, mkey, scale, dec))

        lines.append(
            f"{label} & {n_train[tid]:,}/{n_ev:,} & {' & '.join(va_pts)} & {bname} & {' & '.join(bs_pts)} \\\\[-1.0pt]"
        )
        lines.append(
            rf"{{\tiny 95\% CI}} & & {' & '.join(va_cis)} & & {' & '.join(bs_cis)} \\"
        )
        # Log summary line on primary selection metric
        p_sel = _pval(boot, tid, bkey, sel_metric)
        s_scale = 1.0 if sel_metric == "mae" else 100.0
        va_sel = _pt(boot, tid, "favor_va", sel_metric, s_scale)
        bs_sel = _pt(boot, tid, bkey, sel_metric, s_scale)
        win = (va_sel <= bs_sel) if sel_metric == "mae" else (va_sel >= bs_sel)
        flags.append(f"{tid:32s} | {sel_metric:8s}: VA={va_sel:.2f} vs {bname:18s}={bs_sel:.2f} | win={win} | P={p_sel:.4f}")

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textit{\textbf{Panel C: External Multi-Center Clinical Validation (Pending Locked-Model Evaluation)}}} \\",
        r"External Center 1 (Clinical) & ---/\todo{$n$} & \todo{TBD} & \todo{TBD} & \todo{TBD} & \todo{Best Baseline} & \todo{TBD} & \todo{TBD} & \todo{TBD} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>\textwidth\sbox0{\resizebox{\textwidth}{!}{\usebox0}}\fi",
        r"\ifdim\dimexpr\ht0+\dp0\relax>0.84\textheight\sbox0{\resizebox*{!}{0.84\textheight}{\usebox0}}\fi",
        r"\makebox[\textwidth][c]{\usebox0}",
        r"\end{table*}",
    ])
    TABLE2_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return flags


def _clinical_subgroup_and_utility(n_boot: int = 1000) -> dict[str, str]:
    """Compute exact participant-level subgroup, calibration, utility & error-profile macros."""
    m: dict[str, str] = {}
    sess_aucs, pt_aucs, p21_shifts, yr_shifts = [], [], [], []
    auprcs, briers, eces, se90s, ppv90s, sp90s, npv90s = [], [], [], [], [], [], []
    per_task_pt, per_task_util, per_task_clin, per_task_op = {}, {}, {}, {}

    for idx, (task, _) in enumerate(CLINICAL_TASKS_13):
        pred = load_task_predictions(task, "favor_va")
        sm = cluster_bootstrap_metrics(pred, n_boot=n_boot, seed=200 + idx, participant_level=False)
        pm = cluster_bootstrap_metrics(pred, n_boot=n_boot, seed=300 + idx, participant_level=True)
        sess_aucs.append(sm["auroc"])
        pt_aucs.append(pm["auroc"])
        per_task_pt[task] = pm

        # P2 - P1 and 2025 - 2024 shifts (matching Fig S4c/d)
        p1 = cluster_bootstrap_metrics(pred[pred["passage"] == 1], n_boot=200, seed=400 + idx, participant_level=True)
        p2 = cluster_bootstrap_metrics(pred[pred["passage"] == 2], n_boot=200, seed=450 + idx, participant_level=True)
        if np.isfinite(p1["auroc"]) and np.isfinite(p2["auroc"]):
            p21_shifts.append(p2["auroc"] - p1["auroc"])
        y24 = cluster_bootstrap_metrics(pred[pred["enroll_date"].dt.year == 2024], n_boot=200, seed=500 + idx, participant_level=True)
        y25 = cluster_bootstrap_metrics(pred[pred["enroll_date"].dt.year == 2025], n_boot=200, seed=550 + idx, participant_level=True)
        if np.isfinite(y24["auroc"]) and np.isfinite(y25["auroc"]):
            yr_shifts.append(y25["auroc"] - y24["auroc"])

        # Calibration & operating points (matching Table S5 exactly)
        agg = participant_aggregate(pred)
        y, p = agg["y_true"].to_numpy(dtype=int), agg["y_prob"].to_numpy(dtype=float)
        cal = calibration_summary(y, p, n_bins=6, strategy="quantile")
        op_in = operating_point_metrics(y, p, target_spec=0.90)
        op_out = operating_point_metrics(y, p, target_sens=0.90)
        auprcs.append(pm["auprc"])
        briers.append(cal["brier"])
        eces.append(cal["ece"])
        se90s.append(op_in["sensitivity"])
        ppv90s.append(op_in["ppv"])
        sp90s.append(op_out["specificity"])
        npv90s.append(op_out["npv"])
        per_task_util[task] = (pm, cal, op_in, op_out)

        # Within-site scopes
        c_only = pred[pred["source"].isin(["Outpatient", "Suicide-Risk", "Detoxification", "Rehabilitation"])]
        o_only = pred[pred["source"] == "Outpatient"]
        per_task_clin[task] = cluster_bootstrap_metrics(c_only, n_boot=n_boot, seed=600 + idx, participant_level=True)
        per_task_op[task] = cluster_bootstrap_metrics(o_only, n_boot=n_boot, seed=700 + idx, participant_level=True)

    # Exact Table S4 subgroup seeds for the 4 primary tasks
    t4 = ["RESULT-total", "SCL-Overall", "RESULT-Depression", "DSM-SuicidalIdeation"]
    preds4 = {t: load_task_predictions(t, "favor_va") for t in t4}

    def _sub(task: str, mask_fn, seed: int) -> dict:
        df = preds4[task]
        return cluster_bootstrap_metrics(df[mask_fn(df)], n_boot=n_boot, seed=seed, participant_level=True)

    m["ptMeanAuc"] = f"{np.mean(pt_aucs):.3f}"
    m["sessMeanAuc"] = f"{np.mean(sess_aucs):.3f}"
    m["ptSessDiff"] = f"{np.mean(pt_aucs) - np.mean(sess_aucs):+.3f}"
    m["pTwoPOneDiff"] = f"{np.mean(p21_shifts):+.3f}"
    m["yearDiff"] = f"{np.mean(yr_shifts):+.3f}"

    for tag, tk, t_idx in [("ptTot", "RESULT-total", 0), ("ptScl", "SCL-Overall", 1),
                           ("ptDep", "RESULT-Depression", 2), ("ptSui", "DSM-SuicidalIdeation", 3)]:
        r = _sub(tk, lambda d: pd.Series(True, index=d.index), 110 + t_idx)
        m[f"{tag}Auc"] = f"{r['auroc']:.3f}"
        m[f"{tag}Ci"] = f"{r['auroc_lo']:.3f}--{r['auroc_hi']:.3f}"

    # Key demographic / temporal subgroups (matching Table S4 seeds exactly)
    m["femTotAuc"] = f"{_sub('RESULT-total', lambda d: d['sex'] == 'Female', 150)['auroc']:.3f}"
    m["maleTotAuc"] = f"{_sub('RESULT-total', lambda d: d['sex'] == 'Male', 160)['auroc']:.3f}"
    m["femSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['sex'] == 'Female', 151)['auroc']:.3f}"
    m["maleSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['sex'] == 'Male', 161)['auroc']:.3f}"
    m["urbTotAuc"] = f"{_sub('RESULT-total', lambda d: d['residence'] == 'Urban', 260)['auroc']:.3f}"
    m["rurTotAuc"] = f"{_sub('RESULT-total', lambda d: d['residence'].isin(['Town', 'Rural']), 270)['auroc']:.3f}"
    m["urbSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['residence'] == 'Urban', 261)['auroc']:.3f}"
    m["rurSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['residence'].isin(['Town', 'Rural']), 271)['auroc']:.3f}"
    m["yrFourTotAuc"] = f"{_sub('RESULT-total', lambda d: d['enroll_date'].dt.year == 2024, 290)['auroc']:.3f}"
    m["yrFiveTotAuc"] = f"{_sub('RESULT-total', lambda d: d['enroll_date'].dt.year == 2025, 300)['auroc']:.3f}"
    m["ageYoungTotAuc"] = f"{_sub('RESULT-total', lambda d: d['age_group'] == '18–25 yr', 180)['auroc']:.3f}"
    m["ageYoungSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['age_group'] == '18–25 yr', 181)['auroc']:.3f}"
    m["ageOldTotAuc"] = f"{_sub('RESULT-total', lambda d: d['age_group'] == '>40 yr', 200)['auroc']:.3f}"
    m["ageOldSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['age_group'] == '>40 yr', 201)['auroc']:.3f}"
    m["eduHighTotAuc"] = f"{_sub('RESULT-total', lambda d: d['education'] == 'Bachelor or above', 240)['auroc']:.3f}"
    m["eduHighSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['education'] == 'Bachelor or above', 241)['auroc']:.3f}"
    m["eduLowTotAuc"] = f"{_sub('RESULT-total', lambda d: d['education'] == 'Middle school or below', 220)['auroc']:.3f}"
    m["eduLowSclAuc"] = f"{_sub('SCL-Overall', lambda d: d['education'] == 'Middle school or below', 221)['auroc']:.3f}"

    # Clinical-only & within-outpatient scopes (exact Table S4 seeds for the 4 primary tasks)
    for tag, tk, s_override in [("clinScl", "SCL-Overall", 121), ("clinDuDep", "DSMxSCL-Depression", None),
                                ("clinDep", "RESULT-Depression", 122), ("clinSui", "DSM-SuicidalIdeation", 123),
                                ("clinTot", "RESULT-total", 120)]:
        r = _sub(tk, lambda d: d["source"].isin(["Outpatient", "Suicide-Risk", "Detoxification", "Rehabilitation"]), s_override) if s_override else per_task_clin[tk]
        m[f"{tag}Auc"] = f"{r['auroc']:.3f}"
        m[f"{tag}Ci"] = f"{r['auroc_lo']:.3f}--{r['auroc_hi']:.3f}"
    for tag, tk, s_override in [("opDep", "RESULT-Depression", 132), ("opOcd", "DSMxSCL-ObsessiveCompulsive", None),
                                ("opSom", "DSMxSCL-SomaticSymptoms", None), ("opSui", "DSM-SuicidalIdeation", 133),
                                ("opScl", "SCL-Overall", 131)]:
        r = _sub(tk, lambda d: d["source"] == "Outpatient", s_override) if s_override else per_task_op[tk]
        m[f"{tag}Auc"] = f"{r['auroc']:.3f}"
        m[f"{tag}Ci"] = f"{r['auroc_lo']:.3f}--{r['auroc_hi']:.3f}"

    # Utility & calibration
    m["meanAuprc"] = f"{np.mean(auprcs):.3f}"
    m["meanBrier"] = f"{np.mean(briers):.3f}"
    m["meanEce"] = f"{np.mean(eces):.3f}"
    m["meanRuleInSens"] = f"{np.mean(se90s)*100:.1f}"
    m["meanRuleInPpv"] = f"{np.mean(ppv90s)*100:.1f}"
    m["meanRuleOutSpec"] = f"{np.mean(sp90s)*100:.1f}"
    m["meanRuleOutNpv"] = f"{np.mean(npv90s)*100:.1f}"
    for tag, tk in [("tot", "RESULT-total"), ("scl", "SCL-Overall"), ("duDep", "DSMxSCL-Depression"), ("dep", "RESULT-Depression"), ("sui", "DSM-SuicidalIdeation")]:
        pm, cal, op_in, op_out = per_task_util[tk]
        m[f"{tag}Auprc"] = f"{pm['auprc']:.3f}"
        m[f"{tag}AuprcCi"] = f"{pm['auprc_lo']:.3f}--{pm['auprc_hi']:.3f}"
        m[f"{tag}Brier"] = f"{cal['brier']:.3f}"
        m[f"{tag}Ece"] = f"{cal['ece']:.3f}"
        m[f"{tag}InSens"] = f"{op_in['sensitivity']*100:.1f}"
        m[f"{tag}InPpv"] = f"{op_in['ppv']*100:.1f}"
        m[f"{tag}OutSpec"] = f"{op_out['specificity']*100:.1f}"
        m[f"{tag}OutNpv"] = f"{op_out['npv']*100:.1f}"

    # Error-profile medians & Mann-Whitney P values on clinician depression (matching Fig S5e)
    agg_dep = participant_aggregate(preds4["RESULT-Depression"])
    y_d = agg_dep["y_true"].to_numpy(dtype=int)
    yh_d = agg_dep["y_pred"].to_numpy(dtype=int)
    err_scl, err_dsm = {}, {}
    for tag, mask in [("Tn", (y_d == 0) & (yh_d == 0)), ("Fp", (y_d == 0) & (yh_d == 1)),
                      ("Fn", (y_d == 1) & (yh_d == 0)), ("Tp", (y_d == 1) & (yh_d == 1))]:
        sub = agg_dep.loc[mask]
        scl_v = sub["scl90_total"].dropna()
        dsm_v = sub["dsm23_total"].dropna()
        err_scl[tag], err_dsm[tag] = scl_v, dsm_v
        m[f"err{tag}N"] = f"{len(scl_v)}"
        m[f"err{tag}Scl"] = f"{int(round(scl_v.median()))}" if len(scl_v) else "---"
        m[f"err{tag}Dsm"] = f"{int(round(dsm_v.median()))}" if len(dsm_v) else "---"
    m["errTnFpP"] = _fmt_p_text(float(stats.mannwhitneyu(err_scl["Tn"], err_scl["Fp"], alternative="two-sided").pvalue))
    m["errFnTpSclP"] = _fmt_p_text(float(stats.mannwhitneyu(err_scl["Fn"], err_scl["Tp"], alternative="two-sided").pvalue))
    m["errFnTpDsmP"] = _fmt_p_text(float(stats.mannwhitneyu(err_dsm["Fn"], err_dsm["Tp"], alternative="two-sided").pvalue))
    return m


def _interp_macros() -> dict[str, str]:
    """Read probability correlations and cross-passage ICC from analysis_summary.json."""
    if not INTERP_JSON.is_file():
        return {}
    s = json.loads(INTERP_JSON.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    corr_df = pd.read_csv(ROOT / "OUTPUT/interpretability/severity_correlations.csv")
    prob_rows = corr_df[corr_df["kind"] == "model_prob"]
    for tag, col in [("rhoScl", "SCL_Total"), ("rhoDsm", "DSM_Total"), ("rhoMini", "MINI_Score")]:
        vals = prob_rows.loc[prob_rows["scale"] == col, "rho"].dropna()
        if len(vals):
            out[f"{tag}Max"] = f"+{vals.max():.2f}"
            out[f"{tag}Min"] = f"+{vals.min():.2f}"
    rel = s.get("passage_shift", {}).get("reliability", {})
    for tag, key in [("Tot", "prob_RESULT-total"), ("Sui", "prob_DSM-SuicidalIdeation"), ("Dep", "prob_DSMxSCL-Depression")]:
        if key in rel:
            out[f"icc{tag}"] = f"{rel[key]['icc']:.3f}"
            out[f"agree{tag}"] = f"{rel[key]['binary_agreement']*100:.1f}"
    return out


def build_macros(boot: dict) -> dict[str, str]:
    m: dict[str, str] = {}

    # 1. Cross-domain 6-dim composite
    comps = {mod.key: _composite6(boot, mod.key) for mod in MODELS}
    va_c = comps["favor_va"]
    best_b_key = max((k for k in comps if not k.startswith("favor_")), key=lambda k: comps[k])
    best_b_name = next(BASE_SHORT.get(mod.key, mod.display) for mod in MODELS if mod.key == best_b_key)
    m["vaComp"] = f"{va_c:.2f}"
    m["bestBaseComp"] = f"{comps[best_b_key]:.2f}"
    m["bestBaseName"] = best_b_name
    m["vaCompGainBest"] = f"+{va_c - comps[best_b_key]:.2f}"
    for tag, mk in [("EtwoV", "emotion2vec"), ("Leav", "leavjepa_da"), ("Avs", "avsiam"),
                    ("CavDa", "cavmae_da"), ("Vjepa", "vjepa2"), ("V", "favor_v"), ("A", "favor_a")]:
        m[f"{tag[0].lower()}{tag[1:]}Comp"] = f"{comps[mk]:.2f}"
        m[f"vaCompGain{tag}"] = f"{va_c - comps[mk]:+.2f}"

    # 2. Clinical 13-task summary
    mh_auc = float(np.mean([_pt(boot, t, "favor_va", "auc_ovr_macro") for t in CLIN13]))
    mh_acc = float(np.mean([_pt(boot, t, "favor_va", "accuracy", 100) for t in CLIN13]))
    mh_f1 = float(np.mean([_pt(boot, t, "favor_va", "f1_macro", 100) for t in CLIN13]))
    mh_auc_v = float(np.mean([_pt(boot, t, "favor_v", "auc_ovr_macro") for t in CLIN13]))
    mh_auc_a = float(np.mean([_pt(boot, t, "favor_a", "auc_ovr_macro") for t in CLIN13]))
    mh_acc_v = float(np.mean([_pt(boot, t, "favor_v", "accuracy", 100) for t in CLIN13]))
    mh_acc_a = float(np.mean([_pt(boot, t, "favor_a", "accuracy", 100) for t in CLIN13]))
    mh_f1_v = float(np.mean([_pt(boot, t, "favor_v", "f1_macro", 100) for t in CLIN13]))
    mh_f1_a = float(np.mean([_pt(boot, t, "favor_a", "f1_macro", 100) for t in CLIN13]))
    m["mhAuc"] = f"{mh_auc:.3f}"
    m["mhAcc"] = f"{mh_acc:.2f}"
    m["mhFOne"] = f"{mh_f1:.2f}"
    m["mhAucV"] = f"{mh_auc_v:.3f}"
    m["mhAucA"] = f"{mh_auc_a:.3f}"
    m["mhFOneV"] = f"{mh_f1_v:.2f}"
    m["mhFOneA"] = f"{mh_f1_a:.2f}"
    m["mhGainVAuc"] = f"{(mh_auc - mh_auc_v)*100:+.2f}"
    m["mhGainAAuc"] = f"{(mh_auc - mh_auc_a)*100:+.2f}"
    m["mhGainVAcc"] = f"{mh_acc - mh_acc_v:+.2f}"
    m["mhGainAAcc"] = f"{mh_acc - mh_acc_a:+.2f}"
    m["mhGainVFOne"] = f"{mh_f1 - mh_f1_v:+.2f}"
    m["mhGainAFOne"] = f"{mh_f1 - mh_f1_a:+.2f}"
    for tag, mk in [("Vjepa", "vjepa2"), ("EtwoV", "emotion2vec"), ("Avh", "avhubert"),
                    ("Avs", "avsiam"), ("Leav", "leavjepa_da")]:
        b_acc = float(np.mean([_pt(boot, t, mk, "accuracy", 100) for t in CLIN13]))
        m[f"mhAccGain{tag}"] = f"{mh_acc - b_acc:+.2f}"
    cav_ns = sum(1 for t in CLIN13 if _pval(boot, t, "cavmae", "auc_ovr_macro") > 0.05)
    m["cavNsCount"] = str(cav_ns)

    # Individual clinical task AUROCs & CIs
    for tag, tk in [("tot", "RESULT-total"), ("scl", "SCL-Overall"), ("sui", "DSM-SuicidalIdeation"),
                    ("mini", "MINI"), ("dep", "RESULT-Depression"), ("anx", "RESULT-Anxiety"),
                    ("duDep", "DSMxSCL-Depression"), ("duOcd", "DSMxSCL-ObsessiveCompulsive"),
                    ("duSom", "DSMxSCL-SomaticSymptoms"), ("duAng", "DSMxSCL-AngerHostility"),
                    ("duAnx", "DSMxSCL-Anxiety"), ("duInt", "DSMxSCL-PersonalityInterpersonal"),
                    ("slp", "DSM-SleepProblems")]:
        m[f"{tag}Auc"] = f"{_pt(boot, tk, 'favor_va', 'auc_ovr_macro'):.3f}"
        m[f"{tag}Ci"] = _ci(boot, tk, "favor_va", "auc_ovr_macro", 1.0, 3)
    m["suiAcc"] = f"{_pt(boot, 'DSM-SuicidalIdeation', 'favor_va', 'accuracy', 100):.2f}"
    m["suiGainVAuc"] = f"{(_pt(boot, 'DSM-SuicidalIdeation', 'favor_va', 'auc_ovr_macro') - _pt(boot, 'DSM-SuicidalIdeation', 'favor_v', 'auc_ovr_macro'))*100:+.1f}"
    m["suiGainAAuc"] = f"{(_pt(boot, 'DSM-SuicidalIdeation', 'favor_va', 'auc_ovr_macro') - _pt(boot, 'DSM-SuicidalIdeation', 'favor_a', 'auc_ovr_macro'))*100:+.1f}"

    # 3. Public 15 benchmarks (ranked #1 on primary public metric: ACC for cls, F1 for openset, MAE for reg)
    pub_wins = 0
    for tid, _ in TABLE2_TASKS[13:]:
        ttype = TASK_BY_NAME[tid].task_type
        mkey = "mae" if ttype == "regression" else ("f1_macro" if ttype == "multilabel" else "accuracy")
        higher = mkey != "mae"
        bkey, _ = _best_baseline(boot, tid, mkey, higher)
        va_v, b_v = _pt(boot, tid, "favor_va", mkey), _pt(boot, tid, bkey, mkey)
        if (va_v >= b_v) if higher else (va_v <= b_v):
            pub_wins += 1
    m["pubWinCount"] = str(pub_wins)

    emo_acc = float(np.mean([_pt(boot, t, "favor_va", "accuracy", 100) for t in EMO7]))
    emo_auc = float(np.mean([_pt(boot, t, "favor_va", "auc_ovr_macro") for t in EMO7]))
    m["emoAcc"] = f"{emo_acc:.2f}"
    m["emoAuc"] = f"{emo_auc:.3f}"
    for tag, mk in [("Avh", "avhubert"), ("EtwoV", "emotion2vec"), ("Vjepa", "vjepa2"),
                    ("Leav", "leavjepa_da"), ("Cav", "cavmae")]:
        ba = float(np.mean([_pt(boot, t, mk, "accuracy", 100) for t in EMO7]))
        m[f"emoAcc{tag}"] = f"{ba:.2f}"
        m[f"emoGain{tag}"] = f"+{emo_acc - ba:.2f}"

    m["cremaAcc"] = f"{_pt(boot, 'CREMA-D-emotion', 'favor_va', 'accuracy', 100):.2f}"
    m["ravAcc"] = f"{_pt(boot, 'RAVDESS-emotion', 'favor_va', 'accuracy', 100):.2f}"
    m["ravGainAvh"] = f"+{_pt(boot, 'RAVDESS-emotion', 'favor_va', 'accuracy', 100) - _pt(boot, 'RAVDESS-emotion', 'avhubert', 'accuracy', 100):.2f}"
    m["ravPAvh"] = _fmt_p_text(_pval(boot, "RAVDESS-emotion", "avhubert", "accuracy"))
    m["ravIntAcc"] = f"{_pt(boot, 'RAVDESS-intensity', 'favor_va', 'accuracy', 100):.2f}"
    m["merTwoThreeAcc"] = f"{_pt(boot, 'MER2023-emotion', 'favor_va', 'accuracy', 100):.2f}"
    m["merTwoThreeGainAvh"] = f"+{_pt(boot, 'MER2023-emotion', 'favor_va', 'accuracy', 100) - _pt(boot, 'MER2023-emotion', 'avhubert', 'accuracy', 100):.2f}"
    m["merTwoThreePAvh"] = _fmt_p_text(_pval(boot, "MER2023-emotion", "avhubert", "accuracy"))
    m["emoTalkAcc"] = f"{_pt(boot, 'EmotionTalk-emotion', 'favor_va', 'accuracy', 100):.2f}"
    m["openSetFOne"] = f"{_pt(boot, 'MER242526-26openset', 'favor_va', 'f1_macro', 100):.2f}"

    reg_mae = float(np.mean([_pt(boot, t, "favor_va", "mae") for t in REG6]))
    reg_vj = float(np.mean([_pt(boot, t, "vjepa2", "mae") for t in REG6]))
    reg_avh = float(np.mean([_pt(boot, t, "avhubert", "mae") for t in REG6]))
    m["regMae"] = f"{reg_mae:.3f}"
    m["regMaeVjepa"] = f"{reg_vj:.3f}"
    m["regRedVjepa"] = f"{(1 - reg_mae / reg_vj)*100:.1f}"
    m["regMaeAvh"] = f"{reg_avh:.3f}"
    m["regRedAvh"] = f"{(1 - reg_mae / reg_avh)*100:.1f}"

    for tag, tk, bk in [("merTwoThreeMae", "MER2023-pos-intensity", "vjepa2_1"),
                        ("merTwoFourMae", "MER242526-pos-intensity", "vjepa2"),
                        ("iemDomMae", "IEMOCAP-dominance", "vjepa2")]:
        m[tag] = f"{_pt(boot, tk, 'favor_va', 'mae'):.2f}"
        m[f"{tag}Base"] = f"{_pt(boot, tk, bk, 'mae'):.2f}"
        m[f"{tag}P"] = _fmt_p_text(_pval(boot, tk, bk, "mae"))

    # Fig. 3b/c accuracy gains over V-JEPA 2
    for tag, tk in [("gCrema", "CREMA-D-emotion"), ("gIemocap", "IEMOCAP-emotion"),
                    ("gEmoTalk", "EmotionTalk-emotion"), ("gMerTwoThree", "MER2023-emotion"),
                    ("gRav", "RAVDESS-emotion"), ("gTot", "RESULT-total"),
                    ("gDep", "RESULT-Depression"), ("gAnx", "RESULT-Anxiety")]:
        diff = _pt(boot, tk, "favor_va", "accuracy", 100) - _pt(boot, tk, "vjepa2", "accuracy", 100)
        m[tag] = f"{diff:+.2f}"

    m.update(_clinical_subgroup_and_utility())
    m.update(_interp_macros())
    return m


def _read_existing_macros(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", path.read_text(encoding="utf-8")))


def write_numbers_tex(macros: dict[str, str]) -> dict[str, tuple[str, str]]:
    old = _read_existing_macros(NUMBERS_TEX)
    lines = [
        "% Auto-generated by PLOT/paper_sync.py — DO NOT EDIT BY HAND.",
        "% All performance numbers are derived from a single source of truth.",
        "",
    ]
    for k, v in macros.items():
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    NUMBERS_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {k: (old.get(k, "<new>"), v) for k, v in macros.items() if old.get(k) != v}


def sync_all() -> None:
    boot = json.loads(BOOT_JSON.read_text(encoding="utf-8"))
    n_train = _train_counts()
    t2_flags = render_table2(boot, n_train)
    macros = build_macros(boot)
    changed = write_numbers_tex(macros)

    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)
    report = [
        "# Paper Sync Audit",
        "",
        f"- Total macros: {len(macros)} (changed: {len(changed)})",
        f"- Table 2 written: `{TABLE2_TEX.relative_to(ROOT)}`",
        f"- Macros written: `{NUMBERS_TEX.relative_to(ROOT)}`",
        "",
        "## Table 2 Head-to-Head Summary",
        "```",
        *t2_flags,
        "```",
        "",
        "## Macro Changes",
        "```",
        *(f"{k:22s}: {o} -> {n}" for k, (o, n) in changed.items()),
        "```",
    ]
    AUDIT_MD.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[PAPER SYNC] Table 2 + {len(macros)} macros updated ({len(changed)} changed). Audit: {AUDIT_MD}")


if __name__ == "__main__":
    sync_all()
