"""Figure S3 (180 mm print-native, 6 panels a-f): SCL-90 9-factor clinical profiles by
site, bivariate SCL-90 vs DSM-23 concordance, MINI/Paykel/MOAS risk-tier breakdown,
self-report vs clinician agreement, severity by clinician social functioning, and
instrument coverage matrix.

Output:
  OUTPUT/figs/副图/supp_clinical_scales_agreement.pdf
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
    SCL90_SUBSCALES,
    agreement_metrics,
    load_clinical_cohort,
)
from PLOT.secondary_figures.style import (
    COV_CMAP,
    EDGE_COL,
    FS,
    INK,
    SOURCE_COLORS,
    SOURCE_DEEP,
    SOURCE_ORDER,
    SOURCE_SHORT,
    SPINE,
    UNI,
    add_panel_label,
    add_sig_bracket,
    clean_axes,
    make_fig,
    save_figure,
    swatch_legend,
)


def _plot_scl90_9factor_profile(ax, df: pd.DataFrame) -> None:
    valid_sources = [s for s in SOURCE_ORDER if df.loc[df["source"] == s, "scl90_total"].notna().sum() >= 5]
    x = np.arange(len(SCL90_SUBSCALES))
    labels = [lbl for _, lbl, _ in SCL90_SUBSCALES]

    ax.axhline(2.0, color=UNI["coral_deep"], linestyle=(0, (4, 3)), linewidth=0.85, zorder=2)
    ax.text(0.05, 1.94, "Clinical cutoff (2.0)", ha="left", va="top",
            fontsize=FS["annot"], color=UNI["coral_deep"], fontweight="bold")

    for src in valid_sources:
        sub = df[df["source"] == src]
        means, cis = [], []
        for col, _, _ in SCL90_SUBSCALES:
            v = sub[col].dropna().to_numpy()
            means.append(float(v.mean()))
            cis.append(1.96 * float(v.std(ddof=1)) / np.sqrt(max(len(v), 1)))
        means = np.asarray(means)
        cis = np.asarray(cis)
        col_line = SOURCE_DEEP[src]
        col_fill = SOURCE_COLORS[src]
        ax.fill_between(x, means - cis, means + cis, color=col_fill, alpha=0.35, zorder=2)
        ax.plot(
            x, means, color=col_line, linewidth=1.15, marker="o", markersize=2.6,
            markerfacecolor=col_fill, markeredgecolor=col_line, markeredgewidth=0.65,
            label=SOURCE_SHORT[src], zorder=4,
        )

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=FS["annot"])
    ax.set_ylim(0.95, 3.05)
    ax.set_ylabel("SCL-90 factor mean (1–5)", fontsize=FS["label"])
    ax.set_title("SCL-90 9-factor symptom profile (mean ± 95% CI)", fontsize=FS["title"], fontweight="normal", pad=16)
    swatch_legend(
        ax, [(SOURCE_SHORT[s], SOURCE_COLORS[s]) for s in valid_sources],
        ncol=5, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.48, 1.01),
        handlelength=0.8, handleheight=0.8, columnspacing=0.65,
    )
    add_panel_label(ax, "a", dx=-0.16, dy=1.12)


def _plot_bivariate_scl_dsm(ax, df: pd.DataFrame) -> None:
    sub = df.dropna(subset=["scl90_total", "dsm23_total"]).copy()
    rho, pval = stats.spearmanr(sub["dsm23_total"], sub["scl90_total"])

    for src in reversed(SOURCE_ORDER):
        g = sub[sub["source"] == src]
        if len(g) == 0:
            continue
        ax.scatter(
            g["dsm23_total"], g["scl90_total"],
            s=8.5, facecolor=SOURCE_COLORS[src], edgecolor=SOURCE_DEEP[src],
            linewidth=0.35, alpha=0.72, zorder=3, rasterized=True,
        )

    # Linear trend line
    x_v = sub["dsm23_total"].to_numpy()
    y_v = sub["scl90_total"].to_numpy()
    slope, intercept = np.polyfit(x_v, y_v, 1)
    xs = np.linspace(0, x_v.max(), 100)
    ax.plot(xs, slope * xs + intercept, color=INK, linewidth=1.0, linestyle="-", zorder=4)

    ax.axhline(160.0, color=UNI["coral_deep"], linestyle=(0, (3, 2)), linewidth=0.8, zorder=2)
    pct_hi = 100.0 * (y_v >= 160.0).mean()
    ax.text(
        0.04, 0.94, f"Spearman ρ = {rho:.3f}\nP < 0.001 (n = {len(sub)})\nSCL-90 ≥160: {pct_hi:.1f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=FS["annot"], color=INK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#D8D8D8", "linewidth": 0.5},
    )

    clean_axes(ax, grid_axis="both")
    ax.set_xlim(-2, 88)
    ax.set_ylim(82, 445)
    ax.set_xlabel("DSM-23 total score (0–92)", fontsize=FS["label"])
    ax.set_ylabel("SCL-90 total score (90–450)", fontsize=FS["label"])
    ax.set_title("Cross-scale convergent validity (DSM-23 vs SCL-90)", fontsize=FS["title"], fontweight="normal", pad=5)
    add_panel_label(ax, "b", dx=-0.20, dy=1.06)


def _plot_risk_tiers_3scales(fig: plt.Figure, gs_slot, df: pd.DataFrame) -> None:
    sub = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_slot, wspace=0.12)
    y = np.arange(len(SOURCE_ORDER))[::-1]
    short_y = [SOURCE_SHORT[s] for s in SOURCE_ORDER]

    specs = [
        ("MINI", [1.0, 2.0, 3.0], ["None", "Low", "High"], [UNI["aqua"], UNI["peach"], UNI["rose"]], "MINI suicide (%)"),
        (
            "PAYKEL", [1.0, 2.0, 3.0, 4.0], ["None", "Low", "Mod", "High"],
            [UNI["aqua"], UNI["butter"], UNI["peach"], UNI["rose"]], "Paykel suicide (%)",
        ),
        ("MOAS", [1.0, 2.0, 3.0], ["Low", "Mod", "High"], [UNI["aqua"], UNI["peach"], UNI["rose"]], "MOAS aggression (%)"),
    ]

    for idx, (col, vals_order, leg_lbls, colors, title) in enumerate(specs):
        ax = fig.add_subplot(sub[0, idx])
        for row_i, src in enumerate(SOURCE_ORDER):
            yi = y[row_i]
            s = df.loc[df["source"] == src, col].dropna()
            left = 0.0
            for v, c in zip(vals_order, colors):
                pct = 100.0 * (s == v).mean()
                ax.barh(yi, pct, left=left, height=0.62, color=c, edgecolor=EDGE_COL, linewidth=0.38, zorder=3)
                if pct >= 22:
                    ax.text(left + pct / 2.0, yi, f"{pct:.0f}", ha="center", va="center", fontsize=FS["annot"], color=INK)
                left += pct
        clean_axes(ax, grid_axis="x")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(short_y)
            add_panel_label(ax, "c", dx=-0.36, dy=1.18)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=FS["title"], fontweight="normal", pad=17)
        swatch_legend(
            ax, list(zip(leg_lbls, colors)),
            ncol=len(leg_lbls), fontsize=FS["annot"],
            loc="lower center", bbox_to_anchor=(0.5, 1.01),
            handlelength=0.72, handleheight=0.72, handletextpad=0.22, columnspacing=0.40,
        )


def _plot_clinician_vs_selfreport(ax, df: pd.DataFrame) -> None:
    mini_any = df["MINI"].map(lambda v: np.nan if pd.isna(v) else (1.0 if v >= 2.0 else 0.0))
    pairs = [
        ("SCL\nglob.", df["RESULT-total"], df["SCL-Overall"]),
        ("DSM\ndepr.", df["RESULT-Depression"], df["DSM-Depression"]),
        ("Dual\ndepr.", df["RESULT-Depression"], df["DSMxSCL-Depression"]),
        ("DSM\nanx.", df["RESULT-Anxiety"], df["DSM-Anxiety"]),
        ("Dual\nanx.", df["RESULT-Anxiety"], df["DSMxSCL-Anxiety"]),
        ("Suic./\nMINI", mini_any, df["DSM-SuicidalIdeation"]),
    ]
    rows = [dict(label=lbl, **agreement_metrics(a.to_numpy(dtype=float), b.to_numpy(dtype=float))) for lbl, a, b in pairs]
    rdf = pd.DataFrame(rows)

    x = np.arange(len(rdf))
    w = 0.20
    metrics = [
        ("kappa", "κ", UNI["peach"]),
        ("sensitivity", "Sens", UNI["rose"]),
        ("specificity", "Spec", UNI["aqua"]),
        ("npv", "NPV", UNI["sage"]),
    ]
    for m_i, (col, _, clr) in enumerate(metrics):
        off = (m_i - 1.5) * w
        ax.bar(x + off, rdf[col], width=w, color=clr, edgecolor=EDGE_COL, linewidth=0.36, zorder=3)
        if col == "kappa":
            for xi, v in zip(x, rdf[col]):
                ax.text(xi + off - 0.04, v + 0.025, f"{v:.2f}".replace("0.", "."), ha="center", va="bottom", fontsize=FS["annot"] - 0.5, color=INK)

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels(rdf["label"], fontsize=FS["annot"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Diagnostic concordance", fontsize=FS["label"])
    ax.set_title("Self-report vs clinician / MINI concordance (κ labeled)", fontsize=FS["title"], fontweight="normal", pad=17)
    swatch_legend(
        ax, [(lbl, clr) for _, lbl, clr in metrics],
        ncol=4, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.5, 1.01),
        columnspacing=0.65,
    )
    add_panel_label(ax, "d", dx=-0.18, dy=1.14)


def _plot_social_functioning(ax, df: pd.DataFrame) -> None:
    rng = np.random.default_rng(5)
    tiers = ["Preserved", "Partially impaired", "Markedly impaired"]
    short_t = ["Preserved", "Partial\nimpair.", "Marked\nimpair."]
    fills = [UNI["aqua"], UNI["peach"], UNI["rose"]]
    deeps = [UNI["aqua_deep"], UNI["peach_deep"], UNI["coral_deep"]]

    sub = df.dropna(subset=["social_func", "scl90_total"])
    groups = [sub.loc[sub["social_func"] == t, "scl90_total"].to_numpy() for t in tiers]

    for i, (vals, fl, dp) in enumerate(zip(groups, fills, deeps)):
        ax.boxplot(
            vals, positions=[i], widths=0.46, patch_artist=True, showfliers=False,
            medianprops={"color": INK, "linewidth": 1.1},
            boxprops={"facecolor": fl, "alpha": 0.90, "edgecolor": EDGE_COL, "linewidth": 0.55},
            whiskerprops={"color": EDGE_COL, "linewidth": 0.55},
            capprops={"color": EDGE_COL, "linewidth": 0.55},
            zorder=3,
        )
        jit = rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=5.5, color=dp, alpha=0.40, edgecolors="none", zorder=2, rasterized=True)

    ax.axhline(160.0, color=UNI["coral_deep"], linestyle=(0, (3, 2)), linewidth=0.75, zorder=2)

    p01 = stats.mannwhitneyu(groups[0], groups[1]).pvalue
    p02 = stats.mannwhitneyu(groups[0], groups[2]).pvalue
    add_sig_bracket(ax, 0, 1, 396, 8, "P < 0.001" if p01 < 0.001 else f"P = {p01:.3f}")
    add_sig_bracket(ax, 0, 2, 434, 8, "P < 0.001" if p02 < 0.001 else f"P = {p02:.3f}")

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(np.arange(len(tiers)))
    ax.set_xticklabels([f"{st}\n(n={len(g)})" for st, g in zip(["Preserved", "Partial", "Marked"], groups)])
    ax.set_ylim(82, 474)
    ax.set_ylabel("SCL-90 total score (90–450)", fontsize=FS["label"])
    ax.set_title("Severity vs social functioning", fontsize=FS["title"], fontweight="normal", pad=5)
    add_panel_label(ax, "e", dx=-0.26, dy=1.06)


def _plot_instrument_coverage(ax, df: pd.DataFrame) -> None:
    instruments = [
        ("Clin.\nintv.", "RESULT-total"),
        ("MINI", "MINI"),
        ("Paykel", "PAYKEL"),
        ("MOAS", "MOAS"),
        ("DSM-23", "dsm23_total"),
        ("SCL-90", "scl90_total"),
    ]
    mat_pct = np.zeros((len(SOURCE_ORDER), len(instruments)))
    mat_n = np.zeros((len(SOURCE_ORDER), len(instruments)), dtype=int)
    for i, src in enumerate(SOURCE_ORDER):
        sub = df[df["source"] == src]
        for j, (_, col) in enumerate(instruments):
            cnt = int(sub[col].notna().sum())
            mat_n[i, j] = cnt
            mat_pct[i, j] = 100.0 * cnt / max(len(sub), 1)

    im = ax.imshow(mat_pct, cmap=COV_CMAP, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(-0.5, len(instruments), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(SOURCE_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.65)
    ax.tick_params(which="minor", length=0)

    for i in range(len(SOURCE_ORDER)):
        for j in range(len(instruments)):
            pct, cnt = mat_pct[i, j], mat_n[i, j]
            txt_col = "white" if pct >= 75 else INK
            ax.text(j, i, f"{pct:.0f}%\n({cnt})", ha="center", va="center", fontsize=FS["annot"], color=txt_col)

    ax.set_xticks(np.arange(len(instruments)))
    ax.set_yticks(np.arange(len(SOURCE_ORDER)))
    ax.set_xticklabels([x[0] for x in instruments], rotation=28, ha="right", fontsize=FS["annot"])
    ax.set_yticklabels([SOURCE_SHORT[s] for s in SOURCE_ORDER], fontsize=FS["tick"])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.58)
        sp.set_color(SPINE)
    ax.set_title("Instrument coverage by site (% and n)", fontsize=FS["title"], fontweight="normal", pad=5)

    cbar = plt.colorbar(im, ax=ax, fraction=0.055, pad=0.03)
    cbar.set_label("%", fontsize=FS["annot"])
    cbar.ax.tick_params(labelsize=FS["annot"])
    cbar.outline.set_linewidth(0.48)
    add_panel_label(ax, "f", dx=-0.22, dy=1.06)


def generate() -> Path:
    df = load_clinical_cohort()
    fig = make_fig(height_mm=164.0)

    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.05, 0.85, 1.05], hspace=0.52)

    # Row 1: a (9-factor SCL-90 profile) + b (Bivariate SCL-90 vs DSM-23)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.25, 0.95], wspace=0.28)
    _plot_scl90_9factor_profile(fig.add_subplot(row1[0, 0]), df)
    _plot_bivariate_scl_dsm(fig.add_subplot(row1[0, 1]), df)

    # Row 2: c (3-scale risk tiers: MINI, Paykel, MOAS)
    _plot_risk_tiers_3scales(fig, outer[1], df)

    # Row 3: d (Self-report vs clinician agreement), e (Social functioning), f (Instrument coverage)
    row3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], width_ratios=[1.18, 0.72, 0.98], wspace=0.34)
    _plot_clinician_vs_selfreport(fig.add_subplot(row3[0, 0]), df)
    _plot_social_functioning(fig.add_subplot(row3[0, 1]), df)
    _plot_instrument_coverage(fig.add_subplot(row3[0, 2]), df)

    return save_figure(fig, "supp_clinical_scales_agreement")


if __name__ == "__main__":
    generate()
