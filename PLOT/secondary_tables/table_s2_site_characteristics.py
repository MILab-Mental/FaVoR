"""Table S2: Site-stratified demographic, acquisition, diagnostic, and full 9-factor
SCL-90 / MINI / Paykel / MOAS characteristics across all 6 recruitment sources with
cross-site omnibus significance tests.

Output:
  OUTPUT/figs/副表/supp_table_clinical_by_source.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from PLOT.secondary_figures.clinical_data import SCL90_SUBSCALES, load_clinical_cohort
from PLOT.secondary_figures.style import SOURCE_ORDER
from PLOT.secondary_tables.latex_utils import (
    chi2_p,
    fmt_mean_sd,
    fmt_med_iqr,
    fmt_n_pct,
    fmt_pval,
    kruskal_p,
    write_booktabs_table,
)


def generate() -> Path:
    df = load_clinical_cohort()
    short_hdr = {
        "Outpatient": "Outpatient",
        "Suicide-Risk": "Suicide-Risk",
        "Detoxification": "Detoxification",
        "Rehabilitation": "Rehabilitation",
        "Screening": "Screening",
        "Healthy Control": "Healthy Control",
    }
    _SITE_CLIPS_HOURS = {
        "Outpatient": "23,102 (35.1)",
        "Suicide-Risk": "6,423 (9.8)",
        "Detoxification": "5,868 (8.9)",
        "Rehabilitation": "4,661 (7.1)",
        "Screening": "9,332 (14.2)",
        "Healthy Control": "8,002 (12.1)",
    }
    groups = [df[df["source"] == s] for s in SOURCE_ORDER]

    def row_across(label: str, fn, p_val: float | None = None) -> list[str]:
        p_str = "---" if p_val is None else fmt_pval(p_val)
        return [label] + [fn(g) for g in groups] + [p_str]

    def add_panel(title: str) -> str:
        return rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{\textbf{{{title}}}}}}} \\"

    rows: list[list[str] | str] = [
        add_panel("Panel A: Demographics and Acquisition Yield"),
        row_across("Participants, n (\\% of cohort)", lambda g: fmt_n_pct(len(g), len(df))),
        row_across("Age, yr (median, IQR)", lambda g: fmt_med_iqr(g["age"], 1), kruskal_p([g["age"] for g in groups])),
        row_across(
            "Adolescents 12--17 yr, n (\\%)",
            lambda g: fmt_n_pct(int(((g["age"] >= 12) & (g["age"] <= 17)).sum()), int(g["age"].notna().sum())),
            chi2_p((df["age"] <= 17).where(df["age"].notna()), df["source"]),
        ),
        row_across(
            "Female sex, n (\\%)",
            lambda g: fmt_n_pct(int((g["sex"] == "Female").sum()), int(g["sex"].notna().sum())),
            chi2_p(df["sex"], df["source"]),
        ),
        row_across("BMI, kg/m$^2$ (median, IQR)", lambda g: fmt_med_iqr(g["bmi"], 1), kruskal_p([g["bmi"] for g in groups])),
        row_across(
            "Bachelor degree or above, n (\\%)",
            lambda g: fmt_n_pct(int((g["education"] == "Bachelor or above").sum()), int(g["education"].notna().sum())),
            chi2_p(df["education"], df["source"]),
        ),
        row_across(
            "Urban residence, n (\\%)",
            lambda g: fmt_n_pct(int((g["residence"] == "Urban").sum()), int(g["residence"].notna().sum())),
            chi2_p(df["residence"], df["source"]),
        ),
        row_across("Sessions (P1 / P2), n", lambda g: f"{int(g['has_p1'].sum())} / {int(g['has_p2'].sum())}"),
        row_across("Sentence clips, n (speaking h)", lambda g: _SITE_CLIPS_HOURS[str(g["source"].iloc[0])]),
        r"\midrule",
        add_panel("Panel B: Clinician Diagnosis and Risk-Scale Tiers"),
        row_across(
            "Clinician interview coverage, n (\\%)",
            lambda g: fmt_n_pct(int(g["RESULT-total"].notna().sum()), len(g)),
        ),
        row_across(
            "Clinician overall disorder +, n (\\%)",
            lambda g: fmt_n_pct(int((g["RESULT-total"] == 1).sum()), int(g["RESULT-total"].notna().sum())),
            chi2_p(df["RESULT-total"], df["source"]),
        ),
        row_across(
            "Clinician depression +, n (\\%)",
            lambda g: fmt_n_pct(int((g["RESULT-Depression"] == 1).sum()), int(g["RESULT-Depression"].notna().sum())),
            chi2_p(df["RESULT-Depression"], df["source"]),
        ),
        row_across(
            "Clinician anxiety +, n (\\%)",
            lambda g: fmt_n_pct(int((g["RESULT-Anxiety"] == 1).sum()), int(g["RESULT-Anxiety"].notna().sum())),
            chi2_p(df["RESULT-Anxiety"], df["source"]),
        ),
        row_across(
            "MINI suicide risk ($\\ge$6), n (\\%)",
            lambda g: fmt_n_pct(int((g["MINI"] >= 2).sum()), int(g["MINI"].notna().sum())),
            chi2_p((df["MINI"] >= 2).where(df["MINI"].notna()), df["source"]),
        ),
        row_across(
            "Paykel mod./high suicide risk, n (\\%)",
            lambda g: fmt_n_pct(int((g["PAYKEL"] >= 3).sum()), int(g["PAYKEL"].notna().sum())),
            chi2_p((df["PAYKEL"] >= 3).where(df["PAYKEL"].notna()), df["source"]),
        ),
        row_across(
            "MOAS mod./high aggression, n (\\%)",
            lambda g: fmt_n_pct(int((g["MOAS"] >= 2).sum()), int(g["MOAS"].notna().sum())),
            chi2_p((df["MOAS"] >= 2).where(df["MOAS"].notna()), df["source"]),
        ),
        r"\midrule",
        add_panel("Panel C: Continuous Self-Report Severity Totals and 9 SCL-90 Clinical Factor Means (1--5 Scale)"),
        row_across("DSM-23 total (0--92), med (IQR)", lambda g: fmt_med_iqr(g["dsm23_total"], 1), kruskal_p([g["dsm23_total"] for g in groups])),
        row_across("SCL-90 total (90--450), med (IQR)", lambda g: fmt_med_iqr(g["scl90_total"], 1), kruskal_p([g["scl90_total"] for g in groups])),
    ]

    for fcol, flbl, _ in SCL90_SUBSCALES:
        rows.append(
            row_across(
                rf"\quad SCL-90 {flbl} (mean $\pm$ SD)",
                lambda g, c=fcol: fmt_mean_sd(g[c], 2),
                kruskal_p([g[fcol] for g in groups]),
            )
        )

    header_lines = [
        r"\textbf{Characteristic} & \multicolumn{6}{c}{\textbf{Recruitment Source}} & \textbf{Omnibus} \\",
        r"\cmidrule(lr){2-7}",
        " & " + " & ".join(f"\\textbf{{{short_hdr[s]} ({len(g)})}}" for s, g in zip(SOURCE_ORDER, groups)) + r" & \textbf{$P$ value} \\",
    ]
    return write_booktabs_table(
        filename="supp_table_clinical_by_source.tex",
        caption_title="Site-stratified demographic, acquisition, diagnostic, and psychometric profiles across all six clinical and control recruitment sources.",
        caption_body=(
            "Sources are ordered from highest clinical acuity to healthy controls. "
            "Percentages are computed among non-missing participants within each site; speaking hours represent total sentence-segmented audio-visual duration. "
            "Omnibus $P$ values evaluate heterogeneity across sites using Kruskal--Wallis tests (continuous) and chi-squared tests (categorical). "
            "Suicide-Risk crisis participants completed Passage~2 alongside clinician interview, MINI, Paykel, and MOAS evaluations; SCL-90 and DSM-23 scales were not administered at that site (---)."
        ),
        label="tab:supp_clinical_by_source",
        col_spec="@{}lrrrrrrr@{}",
        header_lines=header_lines,
        rows=rows,
    )


if __name__ == "__main__":
    generate()
