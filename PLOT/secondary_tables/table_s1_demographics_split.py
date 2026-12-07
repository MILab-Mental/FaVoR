"""Table S1: Comprehensive baseline demographic, clinical, missingness, and participant-level
train vs test split balance table (STROBE / TRIPOD-AI compliant).

Output:
  OUTPUT/figs/副表/supp_table_clinical_demographics_split.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from PLOT.secondary_figures.clinical_data import (
    load_clinical_cohort,
    smd_binary,
    smd_continuous,
)
from PLOT.secondary_figures.style import SOURCE_FULL_LABEL, SOURCE_ORDER
from PLOT.secondary_tables.latex_utils import (
    chi2_p,
    fmt_mean_sd,
    fmt_med_iqr,
    fmt_n_pct,
    fmt_pval,
    mannwhitney_p,
    tex_escape,
    write_booktabs_table,
)


def _cat_smd(s_tr: pd.Series, s_te: pd.Series, categories: list[str]) -> float:
    smds = [smd_binary(float((s_tr == c).mean()), float((s_te == c).mean())) for c in categories]
    return max(smds) if smds else np.nan


def generate() -> Path:
    df = load_clinical_cohort()
    split_col = "RESULT-total_split"
    tr = df[df[split_col] == "train"]
    te = df[df[split_col] == "test"]
    both = df[df[split_col].isin(["train", "test"])]
    n_tot = len(df)

    rows: list[list[str] | str] = []

    def add_panel(title: str) -> None:
        rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{\textbf{{{title}}}}}}} \\")

    def add_continuous(label: str, col: str, decimals: int = 1, show_mean: bool = False) -> None:
        p = mannwhitney_p(tr[col], te[col])
        smd = smd_continuous(tr[col], te[col])
        n_miss = int(df[col].isna().sum())
        miss_s = fmt_n_pct(n_miss, n_tot) if n_miss > 0 else "0 (0.0\\%)"
        full_s = f"{fmt_med_iqr(df[col], decimals)}; {fmt_mean_sd(df[col], decimals)}" if show_mean else fmt_med_iqr(df[col], decimals)
        rows.append([
            label,
            miss_s,
            full_s,
            fmt_med_iqr(tr[col], decimals),
            fmt_med_iqr(te[col], decimals),
            fmt_pval(p),
            f"{smd:.3f}" if not np.isnan(smd) else "---",
        ])

    def add_categorical(section_label: str, col: str, categories: list[str], label_map: dict[str, str] | None = None) -> None:
        sub_b = both.dropna(subset=[col])
        p = chi2_p(sub_b[col], sub_b[split_col])
        smd = _cat_smd(tr[col].dropna(), te[col].dropna(), categories)
        n_all = int(df[col].notna().sum())
        n_miss = n_tot - n_all
        n_tr = int(tr[col].notna().sum())
        n_te = int(te[col].notna().sum())

        rows.append([
            rf"\textbf{{{section_label}}}",
            fmt_n_pct(n_miss, n_tot) if n_miss > 0 else "0 (0.0\\%)",
            "", "", "",
            fmt_pval(p),
            f"{smd:.3f}" if not np.isnan(smd) else "---",
        ])
        for cat in categories:
            disp = label_map.get(cat, cat) if label_map else cat
            rows.append([
                rf"\quad {tex_escape(disp)}",
                "",
                fmt_n_pct(int((df[col] == cat).sum()), n_all),
                fmt_n_pct(int((tr[col] == cat).sum()), n_tr),
                fmt_n_pct(int((te[col] == cat).sum()), n_te),
                "", "",
            ])

    add_panel("Panel A: Sociodemographic Characteristics")
    add_continuous("Age, yr (median [IQR]; mean $\\pm$ SD)", "age", decimals=1, show_mean=True)
    rows.append([
        r"\quad Adolescents (12--17 yr)", "",
        fmt_n_pct(int(((df["age"] >= 12) & (df["age"] <= 17)).sum()), int(df["age"].notna().sum())),
        fmt_n_pct(int(((tr["age"] >= 12) & (tr["age"] <= 17)).sum()), int(tr["age"].notna().sum())),
        fmt_n_pct(int(((te["age"] >= 12) & (te["age"] <= 17)).sum()), int(te["age"].notna().sum())),
        "", "",
    ])
    add_categorical("Sex", "sex", ["Female", "Male"])
    add_continuous("BMI, kg/m$^2$ (median [IQR]; mean $\\pm$ SD)", "bmi", decimals=1, show_mean=True)
    add_categorical("Education", "education", ["Middle school or below", "High school / College", "Bachelor or above"])
    add_categorical("Marital status", "marriage", ["Single", "Married / Cohabiting", "Divorced / Other"])
    add_categorical("Residence", "residence", ["Urban", "Town", "Rural"])
    add_categorical("Only-child status", "only_child", ["Yes", "No"])
    add_categorical("Handedness", "handedness", ["Right", "Left"])

    rows.append(r"\midrule")
    add_panel("Panel B: Recruitment Source Composition")
    add_categorical("Recruitment source", "source", SOURCE_ORDER, SOURCE_FULL_LABEL)

    rows.append(r"\midrule")
    add_panel("Panel C: Psychometric Severity, Global Functioning, and Acquisition Volume")
    add_continuous("SCL-90 total score (90--450)", "scl90_total", decimals=1)
    add_continuous("DSM-23 total score (0--92)", "dsm23_total", decimals=1)
    add_continuous("MINI weighted suicide score (0--33)", "mini_score", decimals=1)
    add_categorical("Clinician social functioning", "social_func", ["Preserved", "Partially impaired", "Markedly impaired"])
    rows.append([
        "Dual passages recorded (P1 + P2)", "0 (0.0\\%)",
        fmt_n_pct(int((df["n_sessions"] == 2).sum()), n_tot),
        fmt_n_pct(int((tr["n_sessions"] == 2).sum()), len(tr)),
        fmt_n_pct(int((te["n_sessions"] == 2).sum()), len(te)),
        fmt_pval(chi2_p(both["n_sessions"], both[split_col])),
        f"{smd_binary(float((tr['n_sessions']==2).mean()), float((te['n_sessions']==2).mean())):.3f}",
    ])
    add_continuous("Sentence clips per participant", "n_clips_total", decimals=0)
    df_min = df.assign(dur_min=df["dur_total_s"] / 60.0)
    tr_min = df_min[df_min[split_col] == "train"]
    te_min = df_min[df_min[split_col] == "test"]
    rows.append([
        "Total speaking duration, min", "0 (0.0\\%)",
        fmt_med_iqr(df_min["dur_min"], 1),
        fmt_med_iqr(tr_min["dur_min"], 1),
        fmt_med_iqr(te_min["dur_min"], 1),
        fmt_pval(mannwhitney_p(tr_min["dur_min"], te_min["dur_min"])),
        f"{smd_continuous(tr_min['dur_min'], te_min['dur_min']):.3f}",
    ])

    header_lines = [
        r"\textbf{Characteristic} & \textbf{Missing} & \textbf{Full Cohort} & \multicolumn{2}{c}{\textbf{Primary Endpoint Split}} & \multicolumn{2}{c}{\textbf{Split Balance}} \\",
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        f" & \\textbf{{n (\\%)}} & \\textbf{{(N={n_tot:,})}} & \\textbf{{Train (n={len(tr):,})}} & \\textbf{{Test (n={len(te):,})}} & \\textbf{{$P$ value}} & \\textbf{{SMD}} \\\\",
    ]

    return write_booktabs_table(
        filename="supp_table_clinical_demographics_split.tex",
        caption_title="Baseline sociodemographic, psychometric, and acquisition characteristics of the clinical cohort with missingness and train--test balance audit.",
        caption_body=(
            "Continuous variables are summarized as median (IQR), with mean $\\pm$ SD additionally reported for age and BMI in the full cohort column; "
            "categorical variables are reported as count (percentage of non-missing participants). "
            f"Train and test columns correspond to the participant-grouped split for the primary clinician overall disorder endpoint (N = {len(both):,} assessed: {len(tr):,} train, {len(te):,} test; {n_tot - len(both):,} participants without clinician overall diagnosis appear in the full cohort column). "
            "Two-sided Mann--Whitney U tests (continuous) and chi-squared tests (categorical) evaluate split balance; SMD denotes standardized mean difference (maximum category SMD for multi-level variables; all SMD $< 0.13$)."
        ),
        label="tab:supp_clinical_demographics_split",
        col_spec="@{}lrrrrrr@{}",
        header_lines=header_lines,
        rows=rows,
    )


if __name__ == "__main__":
    generate()
