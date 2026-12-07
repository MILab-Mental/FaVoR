"""Figure S4 (180 mm print-native, 5 panels a-e): Detailed subgroup forest plot with
inline N/AUROC readout, spectrum-wide vs within-clinic discrimination across 13 tasks,
paired Passage 1 vs 2 and Session vs Participant delta bars, 2024 vs 2025 temporal
stability, and 4-model subgroup comparison (FaVoR-VA/V/A + AV-HuBERT).

Output:
  OUTPUT/figs/副图/supp_clinical_subgroup_robustness.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PLOT.secondary_figures.clinical_data import (
    CLINICAL_TASKS_13,
    cluster_bootstrap_metrics,
    load_task_predictions,
)
from PLOT.secondary_figures.style import (
    BAND_BG,
    EDGE_COL,
    FS,
    INK,
    MODEL_FILLS,
    MUTED,
    UNI,
    add_panel_label,
    clean_axes,
    make_fig,
    save_figure,
    swatch_legend,
)

SHORT_TASK_13 = {
    "RESULT-total": "Overall dis.",
    "RESULT-Depression": "Clin. depr.",
    "RESULT-Anxiety": "Clin. anx.",
    "MINI": "MINI suic.",
    "SCL-Overall": "SCL-90 glob.",
    "DSM-SuicidalIdeation": "DSM suic.",
    "DSM-SleepProblems": "DSM sleep",
    "DSMxSCL-Depression": "Dual depr.",
    "DSMxSCL-Anxiety": "Dual anx.",
    "DSMxSCL-SomaticSymptoms": "Dual som.",
    "DSMxSCL-ObsessiveCompulsive": "Dual OCD",
    "DSMxSCL-AngerHostility": "Dual anger",
    "DSMxSCL-PersonalityInterpersonal": "Dual interp.",
}


def _subgroup_masks(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    return [
        ("All test", pd.Series(True, index=df.index)),
        ("Clinical sites", df["source"].isin(["Outpatient", "Suicide-Risk", "Detoxification", "Rehabilitation"])),
        ("Within-Outp.", df["source"] == "Outpatient"),
        ("Female", df["sex"] == "Female"),
        ("Male", df["sex"] == "Male"),
        ("Age 18–25", df["age_group"] == "18–25 yr"),
        ("Age 26–40", df["age_group"] == "26–40 yr"),
        ("Age >40", df["age_group"] == ">40 yr"),
        ("≤Middle sch.", df["education"] == "Middle school or below"),
        ("HS / College", df["education"] == "High school / College"),
        ("Bachelor+", df["education"] == "Bachelor or above"),
        ("Urban", df["residence"] == "Urban"),
        ("Town / Rural", df["residence"].isin(["Town", "Rural"])),
        ("Enrolled 2024", df["enroll_date"].dt.year == 2024),
        ("Enrolled 2025", df["enroll_date"].dt.year == 2025),
    ]


def _plot_subgroup_forest(ax, n_boot: int = 1000) -> None:
    pred_ov = load_task_predictions("RESULT-total", "favor_va")
    pred_scl = load_task_predictions("SCL-Overall", "favor_va")
    pred_dep = load_task_predictions("RESULT-Depression", "favor_va")

    specs = [
        ("Overall dis.", pred_ov, UNI["coral_deep"], UNI["rose"], "o", +0.21),
        ("SCL-90 glob.", pred_scl, UNI["aqua_deep"], UNI["aqua"], "s", 0.0),
        ("Clin. depr.", pred_dep, UNI["lavender_deep"], UNI["lavender"], "^", -0.21),
    ]

    sub_names = [name for name, _ in _subgroup_masks(pred_ov)]
    y_base = np.arange(len(sub_names))[::-1]

    for i in range(len(sub_names)):
        if i % 2 == 1:
            ax.axhspan(y_base[i] - 0.45, y_base[i] + 0.45, color=BAND_BG, zorder=0)
    for split_after in (2, 4, 7, 10, 12):
        ax.axhline(y_base[split_after] - 0.5, color="#D4D4D4", linewidth=0.48, zorder=1)

    ax.axvline(0.5, color="#8C8C8C", linestyle=(0, (3, 3)), linewidth=0.68, zorder=1)

    # Collect SCL-90 N(pos) and Overall/SCL AUROCs for right-side compact numeric readout
    ov_res = {}
    scl_res = {}
    for task_lbl, pred_df, deep, fill, marker, dy in specs:
        masks = dict(_subgroup_masks(pred_df))
        for i, name in enumerate(sub_names):
            sub = pred_df[masks[name]]
            if sub["case_id"].nunique() < 10:
                continue
            m = cluster_bootstrap_metrics(sub, n_boot=n_boot, seed=42 + i, participant_level=True)
            if np.isnan(m["auroc"]) or m["n_pos"] < 3 or (m["n_subj"] - m["n_pos"]) < 3:
                continue
            if task_lbl == "Overall dis.":
                ov_res[i] = m
            elif task_lbl == "SCL-90 glob.":
                scl_res[i] = m
            yi = y_base[i] + dy
            ax.plot([m["auroc_lo"], m["auroc_hi"]], [yi, yi], color=deep, linewidth=0.95, alpha=0.88, zorder=3)
            ax.scatter(
                [m["auroc"]], [yi], color=fill, marker=marker, s=18,
                edgecolor=deep, linewidth=0.72,
                label=task_lbl if i == 0 else None, zorder=4,
            )

    # Compact inline numeric column on the right (Overall / SCL-90 AUROC)
    ax.text(1.03, len(sub_names) - 0.2, "Ov / SCL", ha="left", va="bottom", fontsize=FS["annot"], color=MUTED, fontweight="bold")
    for i in range(len(sub_names)):
        s_ov = f"{ov_res[i]['auroc']:.2f}" if i in ov_res else "--"
        s_sc = f"{scl_res[i]['auroc']:.2f}" if i in scl_res else "--"
        ax.text(1.03, y_base[i], f"{s_ov}/{s_sc}", ha="left", va="center", fontsize=FS["annot"], color=INK)

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y_base)
    ax.set_yticklabels(sub_names, fontsize=FS["annot"])
    ax.set_xlim(0.42, 1.19)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(-0.6, len(sub_names) - 0.25)
    ax.set_xlabel("Participant-level AUROC (95% cluster CI)", fontsize=FS["label"])
    ax.set_title("Subgroup discrimination across demographic & temporal strata", fontsize=FS["title"], fontweight="normal", pad=16)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.42, 1.01), ncol=3, frameon=False,
        fontsize=FS["annot"], handlelength=0.9, columnspacing=0.7,
    )
    add_panel_label(ax, "a", dx=-0.30, dy=1.09)


def _plot_within_site_dumbbell(ax) -> None:
    rows = []
    for task, _ in CLINICAL_TASKS_13:
        pred = load_task_predictions(task, "favor_va")
        ov = cluster_bootstrap_metrics(pred, n_boot=200, participant_level=True)
        clin = pred[pred["source"].isin(["Outpatient", "Suicide-Risk", "Detoxification", "Rehabilitation"])]
        cm = cluster_bootstrap_metrics(clin, n_boot=200, participant_level=True)
        outp = pred[pred["source"] == "Outpatient"]
        om = cluster_bootstrap_metrics(outp, n_boot=200, participant_level=True)
        rows.append({
            "label": SHORT_TASK_13[task],
            "overall": ov["auroc"],
            "clinical": cm["auroc"],
            "outpatient": om["auroc"],
        })
    rdf = pd.DataFrame(rows)
    y = np.arange(len(rdf))[::-1]

    for split_after in (3, 6):
        ax.axhline(y[split_after] - 0.5, color="#D4D4D4", linewidth=0.48, linestyle=(0, (3, 3)), zorder=1)
    for yi, r in zip(y, rdf.itertuples()):
        ax.plot([r.outpatient, r.overall], [yi, yi], color="#C8CDD5", linewidth=1.1, zorder=2)
        ax.text(r.overall + 0.014, yi, f"{r.overall:.2f}", va="center", ha="left", fontsize=FS["annot"], color=UNI["coral_deep"])
        ax.text(r.outpatient - 0.014, yi, f"{r.outpatient:.2f}", va="center", ha="right", fontsize=FS["annot"], color=UNI["sage_deep"])

    ax.scatter(rdf["overall"], y, color=UNI["rose"], edgecolor=UNI["coral_deep"], linewidth=0.8, s=26, zorder=4, label="Full cohort")
    ax.scatter(rdf["clinical"], y, color=UNI["aqua"], edgecolor=UNI["aqua_deep"], linewidth=0.8, marker="s", s=22, zorder=4, label="Clinical sites")
    ax.scatter(rdf["outpatient"], y, color=UNI["sage"], edgecolor=UNI["sage_deep"], linewidth=0.8, marker="D", s=19, zorder=4, label="Outpatient")
    ax.axvline(0.5, color="#8C8C8C", linestyle=(0, (3, 3)), linewidth=0.68, zorder=1)

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(rdf["label"], fontsize=FS["annot"])
    ax.set_xlim(0.45, 1.04)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Participant-level AUROC (FaVoR-VA)", fontsize=FS["label"])
    ax.set_title("Spectrum-wide vs within-clinic AUROC (13 tasks)", fontsize=FS["title"], fontweight="normal", pad=16)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, frameon=False,
        fontsize=FS["annot"], handlelength=0.8, columnspacing=0.55,
    )
    add_panel_label(ax, "b", dx=-0.28, dy=1.09)


def _plot_passage_and_agg_deltas(ax) -> None:
    d_p, d_a, labels = [], [], []
    for task, _ in CLINICAL_TASKS_13:
        pred = load_task_predictions(task, "favor_va")
        m1 = cluster_bootstrap_metrics(pred[pred["passage"] == 1], n_boot=50, participant_level=False)["auroc"]
        m2 = cluster_bootstrap_metrics(pred[pred["passage"] == 2], n_boot=50, participant_level=False)["auroc"]
        ms = cluster_bootstrap_metrics(pred, n_boot=50, participant_level=False)["auroc"]
        mp = cluster_bootstrap_metrics(pred, n_boot=50, participant_level=True)["auroc"]
        d_p.append(m2 - m1)
        d_a.append(mp - ms)
        labels.append(SHORT_TASK_13[task])

    d_p = np.asarray(d_p)
    d_a = np.asarray(d_a)
    y = np.arange(len(labels))[::-1]
    h = 0.36

    ax.axvline(0.0, color=INK, linewidth=0.65, zorder=2)
    ax.axvspan(-0.02, 0.02, color=UNI["aqua_tint"], alpha=0.70, zorder=0)
    ax.barh(y + h / 2, d_p, height=h, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.38, zorder=3)
    ax.barh(y - h / 2, d_a, height=h, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.38, zorder=3)

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FS["annot"])
    ax.set_xlim(-0.042, 0.032)
    ax.set_xlabel("Δ AUROC", fontsize=FS["label"])
    ax.set_title("Passage & aggregation stability", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [(f"P2−P1 ({d_p.mean():+.3f})", UNI["aqua"]), (f"Subj−Sess ({d_a.mean():+.3f})", UNI["rose"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.48, 1.01),
        columnspacing=0.55,
    )
    add_panel_label(ax, "c", dx=-0.36, dy=1.10)


def _plot_temporal_stability(ax) -> None:
    y24, y25, labels = [], [], []
    for task, _ in CLINICAL_TASKS_13:
        pred = load_task_predictions(task, "favor_va")
        m24 = cluster_bootstrap_metrics(pred[pred["enroll_date"].dt.year == 2024], n_boot=50, participant_level=True)["auroc"]
        m25 = cluster_bootstrap_metrics(pred[pred["enroll_date"].dt.year == 2025], n_boot=50, participant_level=True)["auroc"]
        y24.append(m24)
        y25.append(m25)
        labels.append(SHORT_TASK_13[task])

    y24 = np.asarray(y24)
    y25 = np.asarray(y25)
    y = np.arange(len(labels))[::-1]
    for yi, a, b in zip(y, y24, y25):
        ax.plot([a, b], [yi, yi], color="#C8CDD5", linewidth=1.05, zorder=2)
    ax.scatter(y24, y, color=UNI["aqua"], edgecolor=UNI["aqua_deep"], linewidth=0.75, s=24, zorder=4, label="2024")
    ax.scatter(y25, y, color=UNI["peach"], edgecolor=UNI["peach_deep"], linewidth=0.75, marker="s", s=21, zorder=4, label="2025")

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.68, 0.99)
    ax.set_xlabel("Participant-level AUROC", fontsize=FS["label"])
    ax.set_title(f"2024 vs 2025 (Δ={np.nanmean(y25 - y24):+.3f})", fontsize=FS["title"], fontweight="normal", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=FS["annot"])
    add_panel_label(ax, "d", dx=-0.16, dy=1.10)


def _plot_4model_subgroups(ax) -> None:
    subgroups = [
        ("All test", lambda d: pd.Series(True, index=d.index)),
        ("Clin. sites", lambda d: d["source"].isin(["Outpatient", "Suicide-Risk", "Detoxification", "Rehabilitation"])),
        ("Female", lambda d: d["sex"] == "Female"),
        ("Male", lambda d: d["sex"] == "Male"),
        ("18–25 yr", lambda d: d["age_group"] == "18–25 yr"),
        ("26–40 yr", lambda d: d["age_group"] == "26–40 yr"),
        (">40 yr", lambda d: d["age_group"] == ">40 yr"),
        ("Urban", lambda d: d["residence"] == "Urban"),
        ("Town/Rural", lambda d: d["residence"].isin(["Town", "Rural"])),
    ]
    models = [
        ("favor_va", "FaVoR-VA", MODEL_FILLS["favor_va"]),
        ("favor_v", "FaVoR-V", MODEL_FILLS["favor_v"]),
        ("favor_a", "FaVoR-A", MODEL_FILLS["favor_a"]),
        ("avhubert", "AV-HuBERT", MODEL_FILLS["avhubert"]),
    ]

    preds = {k: load_task_predictions("SCL-Overall", k) for k, _, _ in models}
    x = np.arange(len(subgroups))
    w = 0.20

    for m_idx, (mkey, _, fill) in enumerate(models):
        vals = [
            cluster_bootstrap_metrics(preds[mkey][fn(preds[mkey])], n_boot=50, participant_level=True)["auroc"]
            for _, fn in subgroups
        ]
        off = (m_idx - 1.5) * w
        ax.bar(x + off, vals, width=w, color=fill, edgecolor=EDGE_COL, linewidth=0.38, zorder=3)

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in subgroups], rotation=28, ha="right", fontsize=FS["annot"])
    ax.set_ylim(0.60, 0.98)
    ax.set_ylabel("AUROC (SCL-90 global)", fontsize=FS["label"])
    ax.set_title("Multimodal vs unimodal & AV-HuBERT across subgroups", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [(lbl, fill) for _, lbl, fill in models],
        ncol=4, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.50, 1.01),
        columnspacing=0.65,
    )
    add_panel_label(ax, "e", dx=-0.16, dy=1.10)


def generate() -> Path:
    fig = make_fig(height_mm=166.0)

    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.0], hspace=0.34)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.15, 1.0], wspace=0.34)
    _plot_subgroup_forest(fig.add_subplot(row1[0, 0]), n_boot=1000)
    _plot_within_site_dumbbell(fig.add_subplot(row1[0, 1]))

    row2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[0.85, 0.65, 1.25], wspace=0.30)
    _plot_passage_and_agg_deltas(fig.add_subplot(row2[0, 0]))
    _plot_temporal_stability(fig.add_subplot(row2[0, 1]))
    _plot_4model_subgroups(fig.add_subplot(row2[0, 2]))

    return save_figure(fig, "supp_clinical_subgroup_robustness")


if __name__ == "__main__":
    generate()
