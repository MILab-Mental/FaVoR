"""Shared LaTeX formatting and booktabs export helpers matching OUTPUT/paper/tables/."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from PLOT.secondary_figures.style import TABLE_OUT_DIR


def tex_escape(text: str) -> str:
    s = str(text)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("_", r"\_")
    s = s.replace("#", r"\#")
    s = s.replace("≥", r"$\ge$")
    s = s.replace("≤", r"$\le$")
    s = s.replace("–", "--")
    return s


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def fmt_n_pct(n: int, denom: int) -> str:
    if denom <= 0:
        return "---"
    pct = 100.0 * n / denom
    return f"{n:,} ({pct:.1f}\\%)"


def fmt_med_iqr(series: pd.Series, decimals: int = 1) -> str:
    vals = series.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return "---"
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    return f"{med:.{decimals}f} ({q25:.{decimals}f}--{q75:.{decimals}f})"


def fmt_mean_sd(series: pd.Series, decimals: int = 1) -> str:
    vals = series.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return "---"
    return f"${vals.mean():.{decimals}f} \\pm {vals.std(ddof=1):.{decimals}f}$"


def fmt_pval(p: float) -> str:
    if np.isnan(p):
        return "---"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.3f}$"


def fmt_ci(val: float, lo: float, hi: float, decimals: int = 3) -> str:
    if np.isnan(val):
        return "---"
    if np.isnan(lo) or np.isnan(hi):
        return f"{val:.{decimals}f}"
    return f"{val:.{decimals}f} ({lo:.{decimals}f}--{hi:.{decimals}f})"


def mannwhitney_p(a: pd.Series, b: pd.Series) -> float:
    x = a.dropna().to_numpy(dtype=float)
    y = b.dropna().to_numpy(dtype=float)
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def kruskal_p(groups: Sequence[pd.Series]) -> float:
    arrs = [g.dropna().to_numpy(dtype=float) for g in groups]
    arrs = [a for a in arrs if len(a) >= 2]
    if len(arrs) < 2:
        return np.nan
    return float(stats.kruskal(*arrs).pvalue)


def chi2_p(series: pd.Series, group: pd.Series) -> float:
    ct = pd.crosstab(series, group)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    return float(stats.chi2_contingency(ct)[1])


def write_booktabs_table(
    filename: str,
    caption_title: str,
    caption_body: str,
    label: str,
    col_spec: str,
    header_lines: Sequence[str],
    rows: Sequence[Sequence[str] | str],
    out_dir: Path | None = None,
    resize_to_textwidth: bool = True,
    font_cmd: str = r"\scriptsize",
    env: str = "table*",
) -> Path:
    """Write a standalone journal-grade booktabs table with multi-row header support."""
    target = out_dir or TABLE_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    path = target / filename

    lines = [
        f"\\begin{{{env}}}[tbp]",
        r"\centering",
        f"\\caption{{\\textbf{{{caption_title}}} {caption_body}}}",
        f"\\label{{{label}}}",
        font_cmd,
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\renewcommand{\arraystretch}{1.08}",
    ]
    if resize_to_textwidth:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    for hline in header_lines:
        lines.append(hline)
    lines.append(r"\midrule")

    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if resize_to_textwidth:
        lines.append(r"}")
    lines.append(f"\\end{{{env}}}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[SAVED] {path}")
    return path
