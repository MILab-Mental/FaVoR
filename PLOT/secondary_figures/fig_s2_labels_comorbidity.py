"""Figure S2 (180 mm print-native, 5 panels a-e): Train/test split balance across 13
canonical endpoints, sex-stratified 15 clinician domains with significance tests,
comorbidity count vs clinician diagnosis, Top-12 UpSet intersections, and phi heatmap.

Output:
  OUTPUT/figs/副图/supp_clinical_labels_comorbidity.pdf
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
from scipy import stats

from PLOT.secondary_figures.clinical_data import (
    CLINICAL_TASKS_13,
    CLINICIAN_DOMAINS_15,
    load_clinical_cohort,
    smd_binary,
)
from PLOT.secondary_figures.style import (
    BAND_BG,
    CORR_CMAP,
    EDGE_COL,
    FS,
    INK,
    MUTED,
    SPINE,
    UNI,
    add_panel_label,
    clean_axes,
    make_fig,
    save_figure,
    swatch_legend,
)

SHORT_TASK_13 = {
    "RESULT-total": "Overall disorder",
    "RESULT-Depression": "Clinician depression",
    "RESULT-Anxiety": "Clinician anxiety",
    "MINI": "MINI suicide (any)",
    "SCL-Overall": "SCL-90 global",
    "DSM-SuicidalIdeation": "DSM-5 suicidal id.",
    "DSM-SleepProblems": "DSM-5 sleep",
    "DSMxSCL-Depression": "Dual depression",
    "DSMxSCL-Anxiety": "Dual anxiety",
    "DSMxSCL-SomaticSymptoms": "Dual somatic",
    "DSMxSCL-ObsessiveCompulsive": "Dual OCD",
    "DSMxSCL-AngerHostility": "Dual anger/host.",
    "DSMxSCL-PersonalityInterpersonal": "Dual interpersonal",
}


def _binarize_task(series: pd.Series, task: str) -> pd.Series:
    if task == "MINI":
        return series.map(lambda v: np.nan if pd.isna(v) else (1.0 if v >= 2.0 else 0.0))
    return series


def _plot_train_test_balance(ax, df: pd.DataFrame) -> None:
    rows = []
    for task, _ in CLINICAL_TASKS_13:
        scol = f"{task}_split"
        y = _binarize_task(df[task], task)
        tr = y[df[scol] == "train"].dropna()
        te = y[df[scol] == "test"].dropna()
        p_tr, p_te = float(tr.mean()), float(te.mean())
        rows.append({
            "label": SHORT_TASK_13[task],
            "tr": p_tr * 100.0,
            "te": p_te * 100.0,
            "n_pos": int(tr.sum() + te.sum()),
            "n_tot": len(tr) + len(te),
            "smd": smd_binary(p_tr, p_te),
        })
    rdf = pd.DataFrame(rows)
    y_pos = np.arange(len(rdf))[::-1]
    h = 0.36

    for split_after in (3, 6):
        ax.axhline(y_pos[split_after] - 0.5, color="#CCCCCC", linewidth=0.50, linestyle=(0, (3, 3)), zorder=1)

    ax.barh(y_pos + h / 2, rdf["tr"], height=h, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.38, zorder=3)
    ax.barh(y_pos - h / 2, rdf["te"], height=h, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.38, zorder=3)

    for yi, r in zip(y_pos, rdf.itertuples()):
        xmax = max(r.tr, r.te)
        ax.text(
            xmax + 1.5, yi, f"{r.n_pos}/{r.n_tot} (SMD {r.smd:.2f})",
            va="center", ha="left", fontsize=FS["annot"], color=MUTED,
        )

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rdf["label"])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Positive prevalence (%)", fontsize=FS["label"])
    ax.set_title("Train vs test balance (13 tasks; n+/N, SMD)", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [("Train (80%)", UNI["aqua"]), ("Test (20%)", UNI["rose"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.42, 1.01),
    )
    add_panel_label(ax, "a", dx=-0.38, dy=1.10)


def _plot_clinician_domains_sex(ax, df: pd.DataFrame) -> None:
    sub = df.dropna(subset=["sex"])
    rows = []
    for col, label in CLINICIAN_DOMAINS_15:
        all_v = df[col].dropna()
        f_v = sub.loc[sub["sex"] == "Female", col].dropna()
        m_v = sub.loc[sub["sex"] == "Male", col].dropna()
        ct = [[int((f_v == 1).sum()), int((f_v == 0).sum())], [int((m_v == 1).sum()), int((m_v == 0).sum())]]
        pval = stats.fisher_exact(ct)[1] if min(sum(ct[0]), sum(ct[1])) > 0 else 1.0
        rows.append({
            "label": label,
            "overall": float(all_v.mean()) * 100.0,
            "female": float(f_v.mean()) * 100.0,
            "male": float(m_v.mean()) * 100.0,
            "p": pval,
        })
    rdf = pd.DataFrame(rows).sort_values("overall", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(rdf))
    h = 0.37

    ax.barh(y_pos + h / 2, rdf["female"], height=h, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.35, zorder=3)
    ax.barh(y_pos - h / 2, rdf["male"], height=h, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.35, zorder=3)

    for yi, r in zip(y_pos, rdf.itertuples()):
        xmax = max(r.female, r.male)
        star = "***" if r.p < 1e-3 else ("**" if r.p < 1e-2 else ("*" if r.p < 5e-2 else ""))
        ax.text(
            xmax + 1.0, yi, f"{r.overall:.1f}%{star}",
            va="center", ha="left", fontsize=FS["annot"],
            color=UNI["coral_deep"] if star else MUTED,
            fontweight="bold" if star else "normal",
        )

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rdf["label"])
    ax.set_xlim(0, 62)
    ax.set_xlabel("Clinician prevalence (%)", fontsize=FS["label"])
    ax.set_title("15 clinician domains by sex (*P<0.05, ***P<0.001)", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [("Female", UNI["rose"]), ("Male", UNI["aqua"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.45, 1.01),
    )
    add_panel_label(ax, "b", dx=-0.34, dy=1.10)


def _plot_comorbidity_burden_gradient(ax, df: pd.DataFrame) -> None:
    sub = df.dropna(subset=["n_core_syndromes", "RESULT-total"]).copy()
    sub["k"] = sub["n_core_syndromes"].astype(int)
    ks = np.arange(0, 8)
    n_pos = np.array([int(((sub["k"] == k) & (sub["RESULT-total"] == 1)).sum()) for k in ks])
    n_neg = np.array([int(((sub["k"] == k) & (sub["RESULT-total"] == 0)).sum()) for k in ks])
    tot = n_pos + n_neg
    rate = 100.0 * n_pos / np.maximum(tot, 1)

    ax.bar(ks, n_neg, width=0.66, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.40, zorder=3)
    ax.bar(ks, n_pos, bottom=n_neg, width=0.66, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.40, zorder=3)
    for k, t in zip(ks, tot):
        ax.text(k, t + 8, f"{t}", ha="center", va="bottom", fontsize=FS["annot"], color=INK)

    ax2 = ax.twinx()
    ax2.plot(
        ks, rate, color=UNI["coral_deep"], linewidth=1.15, marker="o", markersize=2.8,
        markerfacecolor="white", markeredgecolor=UNI["coral_deep"], markeredgewidth=0.85, zorder=5,
    )
    ax2.set_ylabel("Clinician overall + (%)", fontsize=FS["label"], color=UNI["coral_deep"])
    ax2.tick_params(axis="y", labelsize=FS["tick"], colors=UNI["coral_deep"])
    ax2.set_ylim(0, 114)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(UNI["coral_deep"])
    ax2.spines["right"].set_linewidth(0.58)

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(0, tot.max() * 1.18)
    ax.set_xlabel("Concurrent core syndromes (0–7)", fontsize=FS["label"])
    ax.set_ylabel("Participants (n)", fontsize=FS["label"])
    ax.set_title(f"Comorbidity load vs. diagnosis (n={len(sub)})", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [("Clin. negative", UNI["aqua"]), ("Clin. positive", UNI["rose"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.48, 1.01),
    )
    add_panel_label(ax, "c", dx=-0.28, dy=1.12)


def _plot_upset_top12(fig: plt.Figure, gs_slot, df: pd.DataFrame) -> None:
    syndrome_cols = [
        ("DSM-SleepProblems", "Sleep"),
        ("DSMxSCL-Depression", "Depression"),
        ("DSMxSCL-ObsessiveCompulsive", "OCD"),
        ("DSMxSCL-Anxiety", "Anxiety"),
        ("DSM-SuicidalIdeation", "Suicidal id."),
        ("DSMxSCL-AngerHostility", "Anger/Host."),
        ("DSMxSCL-SomaticSymptoms", "Somatic"),
    ]
    cols = [c for c, _ in syndrome_cols]
    labels = [l for _, l in syndrome_cols]
    mat = df[cols].dropna().astype(int)

    order = np.argsort(-mat.sum(axis=0).to_numpy())
    cols = [cols[i] for i in order]
    labels = [labels[i] for i in order]
    mat = mat[cols]
    marg_counts = mat.sum(axis=0).to_numpy()

    pos_mat = mat[mat.sum(axis=1) > 0]
    combos = (
        pos_mat.groupby(cols, sort=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    sub = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_slot,
        height_ratios=[1.15, 1.0], width_ratios=[0.36, 1.0],
        hspace=0.08, wspace=0.48,
    )
    ax_bar = fig.add_subplot(sub[0, 1])
    ax_mat = fig.add_subplot(sub[1, 1], sharex=ax_bar)
    ax_left = fig.add_subplot(sub[1, 0], sharey=ax_mat)

    x = np.arange(len(combos))
    k_syn = combos[cols].sum(axis=1).to_numpy()
    bar_colors = [UNI["aqua"] if k == 1 else (UNI["peach"] if k <= 3 else UNI["rose"]) for k in k_syn]

    ax_bar.bar(x, combos["count"], width=0.62, color=bar_colors, edgecolor=EDGE_COL, linewidth=0.40, zorder=3)
    for xi, cnt in zip(x, combos["count"]):
        ax_bar.text(xi, cnt + 2.0, f"{cnt}", ha="center", va="bottom", fontsize=FS["annot"], color=INK)
    clean_axes(ax_bar, grid_axis="y")
    ax_bar.set_ylim(0, combos["count"].max() * 1.24)
    ax_bar.set_ylabel("Participants", fontsize=FS["label"])
    ax_bar.tick_params(axis="x", labelbottom=False, length=0)
    ax_bar.set_title(
        f"Top 12 comorbidity patterns (n={len(pos_mat)} symptomatic)",
        fontsize=FS["title"], fontweight="normal", pad=8, loc="left", x=-0.18,
    )
    swatch_legend(
        ax_bar,
        [("1 synd.", UNI["aqua"]), ("2–3 synd.", UNI["peach"]), ("≥4 synd.", UNI["rose"])],
        ncol=1, fontsize=FS["annot"], loc="upper right",
        handlelength=0.85, handleheight=0.85,
    )

    n_s = len(cols)
    y_rows = np.arange(n_s)[::-1]
    for r_idx in range(n_s):
        if r_idx % 2 == 1:
            ax_mat.axhspan(y_rows[r_idx] - 0.45, y_rows[r_idx] + 0.45, color=BAND_BG, zorder=0)

    for xi in x:
        active_y = []
        for r_idx, c in enumerate(cols):
            yi = y_rows[r_idx]
            if int(combos.loc[xi, c]) == 1:
                active_y.append(yi)
                ax_mat.scatter([xi], [yi], s=18, color=INK, zorder=4)
            else:
                ax_mat.scatter([xi], [yi], s=11, color="#DCDCDC", zorder=3)
        if len(active_y) > 1:
            ax_mat.plot([xi, xi], [min(active_y), max(active_y)], color=INK, linewidth=0.95, zorder=3)

    ax_mat.set_ylim(-0.6, n_s - 0.4)
    ax_mat.set_xlim(-0.6, len(combos) - 0.4)
    ax_mat.set_yticks(y_rows)
    ax_mat.set_yticklabels(labels, fontsize=FS["tick"])
    ax_mat.set_xticks(x)
    ax_mat.set_xticklabels([f"{i+1}" for i in range(len(combos))], fontsize=FS["annot"])
    ax_mat.set_xlabel("Pattern rank", fontsize=FS["label"])
    for sp in ("top", "right", "left"):
        ax_mat.spines[sp].set_visible(False)
    ax_mat.spines["bottom"].set_linewidth(0.58)
    ax_mat.spines["bottom"].set_color(SPINE)
    ax_mat.tick_params(axis="y", length=0, pad=3)

    ax_left.barh(y_rows, marg_counts, height=0.58, color=UNI["sage"], edgecolor=EDGE_COL, linewidth=0.40, zorder=3)
    for yi, cnt in zip(y_rows, marg_counts):
        ax_left.text(cnt + 18, yi, f"{cnt}", va="center", ha="right", fontsize=FS["annot"], color=INK)
    ax_left.set_xlim(marg_counts.max() * 1.48, 0)
    ax_left.set_yticks(y_rows)
    ax_left.tick_params(axis="y", labelleft=False, labelright=False, length=0)
    ax_left.set_xlabel("Total +", fontsize=FS["annot"])
    for sp in ("top", "left", "right"):
        ax_left.spines[sp].set_visible(False)
    ax_left.spines["bottom"].set_linewidth(0.58)
    ax_left.spines["bottom"].set_color(SPINE)

    ax_lbl = fig.add_subplot(sub[0, 0])
    ax_lbl.axis("off")
    ax_lbl.text(-0.12, 1.04, "d", transform=ax_lbl.transAxes, fontsize=FS["panel"], fontweight="bold", color=INK)


def _plot_phi_heatmap(ax, df: pd.DataFrame) -> None:
    short_hm = [
        "Overall", "Clin. Depr.", "Clin. Anx.", "MINI Suic.",
        "SCL Glob.", "DSM Suic.", "DSM Sleep",
        "Dual Depr.", "Dual Anx.", "Dual Som.", "Dual OCD", "Dual Ang.", "Dual Int.",
    ]
    mat = pd.DataFrame({t: _binarize_task(df[t], t) for t, _ in CLINICAL_TASKS_13})
    corr = mat.corr(method="pearson").to_numpy()

    im = ax.imshow(corr, cmap=CORR_CMAP, vmin=-0.35, vmax=1.0, aspect="auto")
    n = len(short_hm)
    # Crisp white cell borders + dark group dividers (4 | 3 | 6) matching supp_behavioral_corr_shap.pdf
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.65)
    ax.tick_params(which="minor", length=0)
    for div in (3.5, 6.5):
        ax.axhline(div, color=SPINE, linewidth=0.95, zorder=4)
        ax.axvline(div, color=SPINE, linewidth=0.95, zorder=4)

    for i in range(n):
        for j in range(n):
            val = corr[i, j]
            if np.isnan(val):
                continue
            txt_col = "white" if val >= 0.72 else INK
            s = "1.0" if i == j else f"{val:.2f}".replace("0.", ".")
            ax.text(j, i, s, ha="center", va="center", fontsize=5.1, color=txt_col)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(short_hm, rotation=42, ha="right", fontsize=FS["annot"])
    ax.set_yticklabels(short_hm, fontsize=FS["annot"])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.58)
        sp.set_color(SPINE)
    ax.set_title("Pairwise comorbidity φ (3 canonical task blocks)", fontsize=FS["title"], fontweight="normal", pad=6)

    cbar = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cbar.set_label("Phi coefficient", fontsize=FS["annot"])
    cbar.ax.tick_params(labelsize=FS["annot"])
    cbar.outline.set_linewidth(0.48)
    add_panel_label(ax, "e", dx=-0.26, dy=1.06)


def generate() -> Path:
    df = load_clinical_cohort()
    fig = make_fig(height_mm=166.0)

    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.08], hspace=0.34)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.12, 1.0, 0.86], wspace=0.42)
    _plot_train_test_balance(fig.add_subplot(row1[0, 0]), df)
    _plot_clinician_domains_sex(fig.add_subplot(row1[0, 1]), df)
    _plot_comorbidity_burden_gradient(fig.add_subplot(row1[0, 2]), df)

    row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 1.12], wspace=0.34)
    _plot_upset_top12(fig, row2[0, 0], df)
    _plot_phi_heatmap(fig.add_subplot(row2[0, 1]), df)

    return save_figure(fig, "supp_clinical_labels_comorbidity")


if __name__ == "__main__":
    generate()
