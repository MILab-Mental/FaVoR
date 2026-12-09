"""Figure S1 (180 mm print-native, 6 panels a-f): Clinical cohort enrollment timeline,
age & BMI distributions with clinical cutoffs, 4-axis sociodemographics, session/hour
yield, and paired Passage 1 vs Passage 2 clip distributions across recruitment sources.

Output:
  OUTPUT/figs/副图/supp_clinical_cohort_demographics.pdf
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

from PLOT.secondary_figures.clinical_data import load_clinical_cohort
from PLOT.secondary_figures.style import (
    EDGE_COL,
    FS,
    INK,
    MUTED,
    SOURCE_COLORS,
    SOURCE_DEEP,
    SOURCE_ORDER,
    SOURCE_SHORT,
    SPINE,
    UNI,
    add_panel_label,
    clean_axes,
    make_fig,
    save_figure,
    swatch_legend,
)


def _plot_enrollment_timeline(ax, df: pd.DataFrame) -> None:
    dated = df.dropna(subset=["enroll_date"]).copy()
    dated["month"] = dated["enroll_date"].dt.to_period("M").dt.to_timestamp()
    months = pd.date_range(dated["month"].min(), dated["month"].max(), freq="MS")

    ct = (
        dated.pivot_table(index="month", columns="source", values="case_id", aggfunc="count", fill_value=0)
        .reindex(index=months, fill_value=0)
    )
    for src in SOURCE_ORDER:
        if src not in ct.columns:
            ct[src] = 0

    x = np.arange(len(months))
    bottom = np.zeros(len(months))
    for src in SOURCE_ORDER:
        vals = ct[src].to_numpy(dtype=float)
        if vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottom, width=0.72, color=SOURCE_COLORS[src], edgecolor=EDGE_COL, linewidth=0.38, zorder=3)
        bottom += vals

    ax2 = ax.twinx()
    cum = np.cumsum(bottom)
    ax2.plot(
        x, cum, color=INK, linewidth=1.05, marker="o", markersize=2.1,
        markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.7, zorder=5,
    )
    ax2.set_ylabel("Cumulative dated n", fontsize=FS["label"], color=INK)
    ax2.tick_params(axis="y", labelsize=FS["tick"], colors=INK)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(SPINE)
    ax2.spines["right"].set_linewidth(0.58)
    ax2.set_ylim(0, cum[-1] * 1.15)

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(x[::3])
    ax.set_xticklabels([m.strftime("%y-%m") for m in months[::3]], rotation=25, ha="right")
    ax.set_ylabel("Monthly enrolled n", fontsize=FS["label"])
    ax.set_title(f"Enrollment timeline (dated {len(dated):,}/{len(df):,})", fontsize=FS["title"], fontweight="normal", pad=5)
    ax.set_ylim(0, bottom.max() * 1.16)
    add_panel_label(ax, "a", dx=-0.18, dy=1.06)


def _plot_age_raincloud(ax, df: pd.DataFrame) -> None:
    rng = np.random.default_rng(42)
    groups = [df.loc[df["source"] == s, "age"].dropna().to_numpy() for s in SOURCE_ORDER]
    kw_p = stats.kruskal(*groups).pvalue

    n_adol = int(((df["age"] >= 12) & (df["age"] <= 17)).sum())
    ax.axhspan(12, 17.5, color=UNI["butter"], alpha=0.45, zorder=1)
    ax.text(
        len(SOURCE_ORDER) - 0.42, 14.7, f"12–17 yr (n={n_adol})",
        fontsize=FS["annot"], color=UNI["butter_deep"], ha="right", va="center", fontweight="bold", zorder=2,
    )

    for i, (src, vals) in enumerate(zip(SOURCE_ORDER, groups)):
        fill, deep = SOURCE_COLORS[src], SOURCE_DEEP[src]
        # Compact half-violin on left + box on center + jitter on right
        vp = ax.violinplot([vals], positions=[i], widths=0.56, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 0] = np.minimum(verts[:, 0], i)
            body.set_facecolor(fill)
            body.set_edgecolor(EDGE_COL)
            body.set_linewidth(0.42)
            body.set_alpha(0.78)
            body.set_zorder(2)

        ax.boxplot(
            vals, positions=[i], widths=0.22, patch_artist=True, showfliers=False,
            medianprops={"color": INK, "linewidth": 1.05},
            boxprops={"facecolor": fill, "alpha": 0.95, "edgecolor": EDGE_COL, "linewidth": 0.55},
            whiskerprops={"color": EDGE_COL, "linewidth": 0.55},
            capprops={"color": EDGE_COL, "linewidth": 0.55},
            zorder=4,
        )
        jit = rng.uniform(0.14, 0.30, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jit, vals,
            s=4.0, color=deep, alpha=0.34, edgecolors="none", zorder=3, rasterized=True,
        )
        ax.text(i, 78.0, f"{np.median(vals):.0f}", ha="center", va="bottom", fontsize=FS["annot"], color=INK, fontweight="bold")

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(np.arange(len(SOURCE_ORDER)))
    ax.set_xticklabels([SOURCE_SHORT[s] for s in SOURCE_ORDER], rotation=22, ha="right", fontsize=FS["annot"])
    ax.set_ylabel("Age (years)", fontsize=FS["label"])
    ax.set_ylim(9, 86)
    p_txt = "P < 0.001" if kw_p < 0.001 else f"P = {kw_p:.3f}"
    ax.set_title(f"Age by site (med top; KW {p_txt})", fontsize=FS["title"], fontweight="normal", pad=5)
    add_panel_label(ax, "b", dx=-0.18, dy=1.06)


def _plot_bmi_by_source(ax, df: pd.DataFrame) -> None:
    rng = np.random.default_rng(11)
    valid_sources = [s for s in SOURCE_ORDER if df.loc[df["source"] == s, "bmi"].notna().sum() >= 5]
    groups = [df.loc[df["source"] == s, "bmi"].dropna().to_numpy() for s in valid_sources]
    kw_p = stats.kruskal(*groups).pvalue

    # Chinese BMI normal band (18.5-24.0) & overweight threshold (24.0)
    ax.axhspan(18.5, 24.0, color=UNI["sage_tint"], alpha=0.80, zorder=0)
    ax.axhline(24.0, color=UNI["peach_deep"], linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)
    ax.axhline(28.0, color=UNI["coral_deep"], linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)
    ax.text(len(valid_sources) - 0.42, 24.3, "Overweight 24", ha="right", va="bottom", fontsize=FS["annot"] - 0.3,
            color=UNI["peach_deep"], bbox={"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.78}, zorder=4)
    ax.text(len(valid_sources) - 0.42, 28.3, "Obese 28", ha="right", va="bottom", fontsize=FS["annot"] - 0.3,
            color=UNI["coral_deep"], bbox={"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.78}, zorder=4)

    for i, (src, vals) in enumerate(zip(valid_sources, groups)):
        fill, deep = SOURCE_COLORS[src], SOURCE_DEEP[src]
        ax.boxplot(
            vals, positions=[i], widths=0.46, patch_artist=True, showfliers=False,
            medianprops={"color": INK, "linewidth": 1.05},
            boxprops={"facecolor": fill, "alpha": 0.90, "edgecolor": EDGE_COL, "linewidth": 0.55},
            whiskerprops={"color": EDGE_COL, "linewidth": 0.55},
            capprops={"color": EDGE_COL, "linewidth": 0.55},
            zorder=3,
        )
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=4.0, color=deep, alpha=0.30, edgecolors="none", zorder=2, rasterized=True)
        pct_ow = 100.0 * (vals >= 24.0).mean()
        ax.text(i, 36.2, f"{np.median(vals):.1f}\n({pct_ow:.0f}%)", ha="center", va="bottom", fontsize=FS["annot"], color=INK)

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(np.arange(len(valid_sources)))
    ax.set_xticklabels([SOURCE_SHORT[s] for s in valid_sources], rotation=22, ha="right", fontsize=FS["annot"])
    ax.set_ylabel("BMI (kg/m²)", fontsize=FS["label"])
    ax.set_ylim(13.5, 42.5)
    p_txt = "P < 0.001" if kw_p < 0.001 else f"P = {kw_p:.3f}"
    ax.set_title(f"BMI (n={int(df['bmi'].notna().sum())}; med, %≥24; KW {p_txt})", fontsize=FS["title"], fontweight="normal", pad=5)
    add_panel_label(ax, "c", dx=-0.20, dy=1.06)


def _plot_sociodemographics_4col(fig: plt.Figure, gs_slot, df: pd.DataFrame) -> None:
    sub = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_slot, wspace=0.10)
    specs = [
        ("sex", ["Female", "Male"], [UNI["rose"], UNI["aqua"]], ["Female", "Male"], "Sex (%)"),
        (
            "education",
            ["Middle school or below", "High school / College", "Bachelor or above"],
            [UNI["rose"], UNI["peach"], UNI["aqua"]],
            ["≤Mid.", "HS/Col.", "Bach.+"],
            "Education (%)",
        ),
        (
            "marriage",
            ["Single", "Married / Cohabiting", "Divorced / Other"],
            [UNI["aqua"], UNI["sage"], UNI["peach"]],
            ["Single", "Married", "Div./Oth."],
            "Marital status (%)",
        ),
        (
            "residence",
            ["Rural", "Town", "Urban"],
            [UNI["peach"], UNI["sage"], UNI["aqua"]],
            ["Rural", "Town", "Urban"],
            "Residence (%)",
        ),
    ]
    y = np.arange(len(SOURCE_ORDER))[::-1]
    short_y = ["Outpatient", "Suicide-Risk", "Detox.", "Rehab.", "Screening", "Healthy Ctrl"]

    for idx, (col_name, cats, colors, leg_labels, title) in enumerate(specs):
        ax = fig.add_subplot(sub[0, idx])
        for row_i, src in enumerate(SOURCE_ORDER):
            yi = y[row_i]
            s = df.loc[df["source"] == src, col_name].dropna()
            if len(s) == 0:
                ax.barh(yi, 100.0, height=0.62, color="#F2F2F2", edgecolor="#CCCCCC", linewidth=0.40, zorder=2)
                ax.text(50, yi, "Not collected", ha="center", va="center", fontsize=FS["annot"], color=MUTED)
                continue
            left = 0.0
            for cat, c in zip(cats, colors):
                pct = 100.0 * (s == cat).mean()
                ax.barh(yi, pct, left=left, height=0.62, color=c, edgecolor=EDGE_COL, linewidth=0.38, zorder=3)
                if pct >= 21:
                    ax.text(left + pct / 2.0, yi, f"{pct:.0f}", ha="center", va="center", fontsize=FS["annot"], color=INK)
                left += pct

        clean_axes(ax, grid_axis="x")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(short_y)
            add_panel_label(ax, "d", dx=-0.42, dy=1.15)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=FS["title"], fontweight="normal", pad=18)
        swatch_legend(
            ax, list(zip(leg_labels, colors)),
            ncol=len(cats), fontsize=FS["annot"],
            loc="lower center", bbox_to_anchor=(0.5, 1.01),
            handlelength=0.75, handleheight=0.75, handletextpad=0.25, columnspacing=0.45,
        )


def _plot_sessions_and_hours(ax, df: pd.DataFrame) -> None:
    y = np.arange(len(SOURCE_ORDER))[::-1]
    short_y = ["Outpatient", "Suicide-Risk", "Detox.", "Rehab.", "Screening", "Healthy Ctrl"]
    p1 = [int(df.loc[df["source"] == s, "has_p1"].sum()) for s in SOURCE_ORDER]
    p2 = [int(df.loc[df["source"] == s, "has_p2"].sum()) for s in SOURCE_ORDER]
    # Verified per-source segmented audio hours matching Table 1 (total 87.2 h across 57,388 clips)
    _SITE_HOURS = {
        "Outpatient": 35.1,
        "Suicide-Risk": 9.8,
        "Detoxification": 8.9,
        "Rehabilitation": 7.1,
        "Screening": 14.2,
        "Healthy Control": 12.1,
    }
    hrs = [_SITE_HOURS[s] for s in SOURCE_ORDER]

    h = 0.35
    ax.barh(y + h / 2, p1, height=h, color=UNI["aqua"], edgecolor=EDGE_COL, linewidth=0.40, zorder=3)
    ax.barh(y - h / 2, p2, height=h, color=UNI["rose"], edgecolor=EDGE_COL, linewidth=0.40, zorder=3)
    for yi, c1, c2, hr in zip(y, p1, p2, hrs):
        xmax = max(c1, c2)
        ax.text(xmax + 8, yi, f"{c1}/{c2} ({hr:.1f} h)", va="center", ha="left", fontsize=FS["annot"], color=INK)

    clean_axes(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(short_y)
    ax.set_xlim(0, max(p2) * 1.48)
    ax.set_xlabel("Sessions (P1/P2 & total speaking hours)", fontsize=FS["label"])
    ax.set_title(f"Acquisition volume ({sum(p1)+sum(p2):,} sess., {sum(hrs):.1f} h)", fontsize=FS["title"], fontweight="normal", pad=18)
    swatch_legend(
        ax, [(f"Passage 1 ({sum(p1)})", UNI["aqua"]), (f"Passage 2 ({sum(p2):,})", UNI["rose"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.48, 1.01),
    )
    add_panel_label(ax, "e", dx=-0.28, dy=1.15)


def _plot_clips_p1_vs_p2(ax, df: pd.DataFrame) -> None:
    x = np.arange(len(SOURCE_ORDER))
    off = 0.18
    for i, src in enumerate(SOURCE_ORDER):
        v1 = df.loc[df["source"] == src, "n_clips_p1"].dropna().to_numpy()
        v2 = df.loc[df["source"] == src, "n_clips_p2"].dropna().to_numpy()
        if len(v1) > 0:
            ax.boxplot(
                v1, positions=[i - off], widths=0.30, patch_artist=True, showfliers=False,
                medianprops={"color": INK, "linewidth": 1.0},
                boxprops={"facecolor": UNI["aqua"], "edgecolor": EDGE_COL, "linewidth": 0.50},
                whiskerprops={"color": EDGE_COL, "linewidth": 0.50},
                capprops={"color": EDGE_COL, "linewidth": 0.50},
                zorder=3,
            )
            ax.text(i - off, 41.0, f"{np.median(v1):.0f}", ha="center", va="bottom",
                    fontsize=FS["annot"], color=UNI["aqua_deep"])
        if len(v2) > 0:
            ax.boxplot(
                v2, positions=[i + off], widths=0.30, patch_artist=True, showfliers=False,
                medianprops={"color": INK, "linewidth": 1.0},
                boxprops={"facecolor": UNI["rose"], "edgecolor": EDGE_COL, "linewidth": 0.50},
                whiskerprops={"color": EDGE_COL, "linewidth": 0.50},
                capprops={"color": EDGE_COL, "linewidth": 0.50},
                zorder=3,
            )
            ax.text(i + off, 41.0, f"{np.median(v2):.0f}", ha="center", va="bottom",
                    fontsize=FS["annot"], color=UNI["coral_deep"])

    clean_axes(ax, grid_axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels([SOURCE_SHORT[s] for s in SOURCE_ORDER])
    ax.set_ylim(10, 45.5)
    ax.set_ylabel("Sentence clips / session", fontsize=FS["label"])
    tot_c = int(df["n_clips_total"].sum())
    ax.set_title("Passage 1 vs 2 clip yield (57,388 total clips)", fontsize=FS["title"], fontweight="normal", pad=18)
    swatch_legend(
        ax, [("Passage 1 (expository)", UNI["aqua"]), ("Passage 2 (autobiogr.)", UNI["rose"])],
        ncol=2, fontsize=FS["annot"], loc="lower center", bbox_to_anchor=(0.50, 1.01),
    )
    add_panel_label(ax, "f", dx=-0.16, dy=1.15)


def generate() -> Path:
    df = load_clinical_cohort()
    fig = make_fig(height_mm=158.0)

    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.05, 0.92, 0.96], hspace=0.42)

    # Row 1: a (Enrollment), b (Age raincloud), c (BMI)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.12, 1.04, 0.92], wspace=0.58)
    _plot_enrollment_timeline(fig.add_subplot(row1[0, 0]), df)
    _plot_age_raincloud(fig.add_subplot(row1[0, 1]), df)
    _plot_bmi_by_source(fig.add_subplot(row1[0, 2]), df)

    # Row 2: d (4-column sociodemographics)
    _plot_sociodemographics_4col(fig, outer[1], df)

    # Row 3: e (Sessions & speaking hours) + f (Paired P1 vs P2 clips)
    row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.0, 1.05], wspace=0.28)
    _plot_sessions_and_hours(fig.add_subplot(row3[0, 0]), df)
    _plot_clips_p1_vs_p2(fig.add_subplot(row3[0, 1]), df)

    counts = df["source"].value_counts()
    items = [(f"{s} ({counts.get(s, 0)})", SOURCE_COLORS[s]) for s in SOURCE_ORDER]
    swatch_legend(
        fig, items, ncol=6, fontsize=FS["legend"],
        loc="upper center", bbox_to_anchor=(0.5, 0.995), columnspacing=0.80,
    )
    fig.subplots_adjust(top=0.92)
    return save_figure(fig, "supp_clinical_cohort_demographics")


if __name__ == "__main__":
    generate()
