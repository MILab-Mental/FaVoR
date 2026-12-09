"""Figure S5 (180 mm print-native, 5 panels a-e): Precision-Recall curves (6 endpoints),
6-quantile calibration with 95% binomial CIs & predicted-risk distribution, Decision
Curve Analysis (DCA) with shaded net-benefit gain, rule-in/rule-out operating points
across all 13 tasks, and misclassification severity audit with Mann-Whitney brackets.

Output:
  OUTPUT/figs/副图/supp_clinical_utility_errors.pdf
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
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve

from PLOT.secondary_figures.clinical_data import (
    CLINICAL_TASKS_13,
    calibration_summary,
    decision_curve_net_benefit,
    load_task_predictions,
    operating_point_metrics,
    participant_aggregate,
)
from PLOT.secondary_figures.style import (
    EDGE_COL,
    FS,
    GRID,
    INK,
    MODEL_COLORS,
    TASK_COLORS,
    UNI,
    add_panel_label,
    add_sig_bracket,
    clean_axes,
    make_fig,
    save_figure,
    swatch_legend,
)

PRIMARY_6 = [
    ("RESULT-total", "Overall dis."),
    ("SCL-Overall", "SCL-90 glob."),
    ("MINI", "MINI suicide"),
    ("DSM-SuicidalIdeation", "DSM suic."),
    ("DSMxSCL-Depression", "Dual depr."),
    ("RESULT-Depression", "Clin. depr."),
]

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


def _plot_pr_curves(ax) -> None:
    for idx, (task, label) in enumerate(PRIMARY_6):
        agg = participant_aggregate(load_task_predictions(task, "favor_va"))
        y = agg["y_true"].to_numpy(dtype=int)
        p = agg["y_prob"].to_numpy(dtype=float)
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        prev = y.mean()
        col = TASK_COLORS[idx]
        ax.plot(rec, prec, color=col, linewidth=1.25, label=f"{label} ({ap:.2f}; {prev:.2f})", zorder=4)
        ax.axhline(prev, color=col, linestyle=(0, (2, 2)), linewidth=0.55, alpha=0.40, zorder=2)

    clean_axes(ax, grid_axis="both")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Recall (sensitivity)", fontsize=FS["label"])
    ax.set_ylabel("Precision (PPV)", fontsize=FS["label"])
    ax.set_title("Precision-Recall (AUPRC; prev.)", fontsize=FS["title"], fontweight="normal", pad=5)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=FS["annot"], handlelength=1.1, labelspacing=0.22)
    add_panel_label(ax, "a", dx=-0.18, dy=1.06)


def _plot_calibration_with_dist(fig: plt.Figure, gs_slot) -> None:
    sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_slot, height_ratios=[3.2, 1.0], hspace=0.08)
    ax = fig.add_subplot(sub[0, 0])
    ax_h = fig.add_subplot(sub[1, 0], sharex=ax)

    ax.plot([0, 1], [0, 1], color="#8C8C8C", linestyle=(0, (3, 3)), linewidth=0.85, zorder=2)
    for idx, (task, label) in enumerate(PRIMARY_6[:4]):
        agg = participant_aggregate(load_task_predictions(task, "favor_va"))
        y = agg["y_true"].to_numpy(dtype=int)
        p = agg["y_prob"].to_numpy(dtype=float)
        cal = calibration_summary(y, p, n_bins=6, strategy="quantile")
        col = TASK_COLORS[idx]
        # Binomial 95% CI per quantile bin
        fp, cnt = cal["frac_pos"], cal["counts"]
        se = np.sqrt(np.maximum(fp * (1.0 - fp), 1e-4) / np.maximum(cnt, 1))
        ax.errorbar(
            cal["mean_pred"], fp, yerr=1.96 * se,
            color=col, linewidth=1.15, elinewidth=0.65, capsize=1.6,
            marker="o", markersize=2.8, markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.85,
            label=f"{label} (B={cal['brier']:.2f}, E={cal['ece']:.2f})",
            zorder=4,
        )

    clean_axes(ax, grid_axis="both")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.tick_params(axis="x", labelbottom=False)
    ax.set_ylabel("Observed positive frac.", fontsize=FS["label"])
    ax.set_title("Calibration (6 quantiles ± 95% CI)", fontsize=FS["title"], fontweight="normal", pad=5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=FS["annot"], handlelength=1.1, labelspacing=0.22)
    add_panel_label(ax, "b", dx=-0.18, dy=1.07)

    # Bottom predicted risk histogram for primary endpoint (Overall disorder)
    agg0 = participant_aggregate(load_task_predictions("RESULT-total", "favor_va"))
    bins = np.linspace(0, 1, 17)
    ax_h.hist(agg0.loc[agg0["y_true"] == 0, "y_prob"], bins=bins, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.35, alpha=0.85, label="Neg.")
    ax_h.hist(agg0.loc[agg0["y_true"] == 1, "y_prob"], bins=bins, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.35, alpha=0.72, label="Pos.")
    clean_axes(ax_h, grid_axis="y")
    ax_h.set_xlabel("Predicted probability", fontsize=FS["label"])
    ax_h.set_ylabel("n", fontsize=FS["annot"])
    ax_h.legend(loc="upper center", ncol=2, frameon=False, fontsize=FS["annot"], handlelength=0.8)


def _plot_dca_dual(fig: plt.Figure, gs_slot) -> None:
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.24)
    thresholds = np.linspace(0.05, 0.85, 81)
    models = [
        ("favor_va", "FaVoR-VA", MODEL_COLORS["favor_va"], "-"),
        ("favor_v", "FaVoR-V", MODEL_COLORS["favor_v"], "-"),
        ("favor_a", "FaVoR-A", MODEL_COLORS["favor_a"], "-"),
        ("avhubert", "AV-HuBERT", MODEL_COLORS["avhubert"], "--"),
    ]
    panels = [
        ("RESULT-total", "DCA: Overall disorder", 0.70),
        ("SCL-Overall", "DCA: SCL-90 global", 0.36),
    ]

    for idx, (task, title, ymax) in enumerate(panels):
        ax = fig.add_subplot(sub[0, idx])
        nb_all_ref = None
        nb_va = None
        for mkey, mlbl, col, ls in models:
            agg = participant_aggregate(load_task_predictions(task, mkey))
            y = agg["y_true"].to_numpy(dtype=int)
            p = agg["y_prob"].to_numpy(dtype=float)
            nb_mod, nb_all = decision_curve_net_benefit(y, p, thresholds)
            if nb_all_ref is None:
                nb_all_ref = nb_all
            if mkey == "favor_va":
                nb_va = nb_mod
            ax.plot(thresholds, nb_mod, color=col, linestyle=ls, linewidth=1.2, label=mlbl, zorder=4)

        # Shade net-benefit gain of FaVoR-VA over Treat-all / Treat-none baseline
        base = np.maximum(nb_all_ref, 0.0)
        ax.fill_between(thresholds, base, nb_va, where=(nb_va > base), color=UNI["rose"], alpha=0.24, zorder=2)
        ax.plot(thresholds, nb_all_ref, color="#777777", linestyle=(0, (2, 2)), linewidth=0.9, label="Treat all", zorder=3)
        ax.axhline(0.0, color=INK, linestyle="-", linewidth=0.65, label="Treat none", zorder=2)

        clean_axes(ax, grid_axis="both")
        ax.set_xlim(0.05, 0.85)
        ax.set_ylim(-0.05, ymax)
        ax.set_xlabel("Threshold probability", fontsize=FS["label"])
        if idx == 0:
            ax.set_ylabel("Net clinical benefit", fontsize=FS["label"])
            add_panel_label(ax, "c", dx=-0.28, dy=1.08)
        ax.set_title(title, fontsize=FS["title"], fontweight="normal", pad=5)
        if idx == 1:
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=FS["annot"], handlelength=1.1, labelspacing=0.20)


def _plot_operating_points_13(ax) -> None:
    sens90, spec90, ppv90, npv90, labels = [], [], [], [], []
    for task, _ in CLINICAL_TASKS_13:
        agg = participant_aggregate(load_task_predictions(task, "favor_va"))
        y = agg["y_true"].to_numpy(dtype=int)
        p = agg["y_prob"].to_numpy(dtype=float)
        op_sp = operating_point_metrics(y, p, target_spec=0.90)
        op_se = operating_point_metrics(y, p, target_sens=0.90)
        sens90.append(op_sp["sensitivity"] * 100.0)
        ppv90.append(op_sp["ppv"] * 100.0)
        spec90.append(op_se["specificity"] * 100.0)
        npv90.append(op_se["npv"] * 100.0)
        labels.append(SHORT_TASK_13[task])

    y = np.arange(len(labels))[::-1]
    h = 0.36
    for split_after in (3, 6):
        ax.axhline(y[split_after] - 0.5, color="#D4D4D4", linewidth=0.48, linestyle=(0, (3, 3)), zorder=1)

    ax.barh(y + h / 2, sens90, height=h, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.36, zorder=3)
    ax.barh(y - h / 2, spec90, height=h, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.36, zorder=3)
    for yi, s1, s2 in zip(y, sens90, spec90):
        ax.text(s1 + 1.5, yi + h / 2, f"{s1:.0f}%", va="center", ha="left", fontsize=FS["annot"], color=UNI["coral_deep"])
        ax.text(s2 + 1.5, yi - h / 2, f"{s2:.0f}%", va="center", ha="left", fontsize=FS["annot"], color=UNI["aqua_deep"])

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FS["annot"])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Operating performance (%)", fontsize=FS["label"])
    ax.set_title("Rule-in & rule-out operating points (13 tasks)", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [("Sens. at 90% spec.", UNI["rose"]), ("Spec. at 90% sens.", UNI["aqua"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.45, 1.01),
    )
    add_panel_label(ax, "d", dx=-0.30, dy=1.10)


def _plot_error_severity_brackets(fig: plt.Figure, gs_slot) -> None:
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.28)
    rng = np.random.default_rng(12)
    agg = participant_aggregate(load_task_predictions("RESULT-Depression", "favor_va"))
    agg["outcome"] = np.where(
        (agg["y_true"] == 0) & (agg["y_pred"] == 0), "TN",
        np.where(
            (agg["y_true"] == 0) & (agg["y_pred"] == 1), "FP",
            np.where((agg["y_true"] == 1) & (agg["y_pred"] == 0), "FN", "TP"),
        ),
    )

    order = ["TN", "FP", "FN", "TP"]
    fills = {"TN": UNI["aqua"], "FP": UNI["peach"], "FN": UNI["sage"], "TP": UNI["rose"]}
    deeps = {"TN": UNI["aqua_deep"], "FP": UNI["peach_deep"], "FN": UNI["sage_deep"], "TP": UNI["coral_deep"]}

    metrics = [
        ("scl90_total", "SCL-90 total (90–450)", "Error profile: SCL-90", 80, 495, 160.0, 395, 438, 10),
        ("dsm23_total", "DSM-23 total (0–92)", "Error profile: DSM-23", -3, 112, None, 85, 97, 2.5),
    ]

    for idx, (col_name, ylabel, title, ymin, ymax, cutoff, y_b1, y_b2, bh) in enumerate(metrics):
        ax = fig.add_subplot(sub[0, idx])
        if cutoff is not None:
            ax.axhline(cutoff, color=UNI["coral_deep"], linestyle=(0, (3, 2)), linewidth=0.75, alpha=0.85, zorder=2)

        grp_vals = {}
        for i, grp in enumerate(order):
            vals = agg.loc[agg["outcome"] == grp, col_name].dropna().to_numpy()
            grp_vals[grp] = vals
            ax.boxplot(
                vals, positions=[i], widths=0.48, patch_artist=True, showfliers=False,
                medianprops={"color": INK, "linewidth": 1.1},
                boxprops={"facecolor": fills[grp], "alpha": 0.90, "edgecolor": EDGE_COL, "linewidth": 0.55},
                whiskerprops={"color": EDGE_COL, "linewidth": 0.55},
                capprops={"color": EDGE_COL, "linewidth": 0.55},
                zorder=3,
            )
            jit = rng.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jit, vals, s=7.5, color=deeps[grp], alpha=0.45, edgecolors="none", zorder=2)

        p_tn_fp = stats.mannwhitneyu(grp_vals["TN"], grp_vals["FP"]).pvalue
        p_fn_tp = stats.mannwhitneyu(grp_vals["FN"], grp_vals["TP"]).pvalue
        add_sig_bracket(ax, 0, 1, y_b1, bh, "P<0.001" if p_tn_fp < 0.001 else f"P={p_tn_fp:.2f}")
        add_sig_bracket(ax, 2, 3, y_b2, bh, "P<0.01" if p_fn_tp < 0.01 else f"P={p_fn_tp:.2f}")

        clean_axes(ax, grid_axis="y")
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels([f"{g}\n(n={len(grp_vals[g])})" for g in order])
        ax.set_ylabel(ylabel, fontsize=FS["label"])
        ax.set_ylim(ymin, ymax)
        ax.set_title(title, fontsize=FS["title"], fontweight="normal", pad=5)
        if idx == 0:
            add_panel_label(ax, "e", dx=-0.28, dy=1.08)


def generate() -> Path:
    fig = make_fig(height_mm=162.0)

    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.05], hspace=0.34)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.0, 1.0, 1.35], wspace=0.28)
    _plot_pr_curves(fig.add_subplot(row1[0, 0]))
    _plot_calibration_with_dist(fig, row1[0, 1])
    _plot_dca_dual(fig, row1[0, 2])

    row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 1.15], wspace=0.28)
    _plot_operating_points_13(fig.add_subplot(row2[0, 0]))
    _plot_error_severity_brackets(fig, row2[0, 1])

    return save_figure(fig, "supp_clinical_utility_errors")


if __name__ == "__main__":
    generate()
