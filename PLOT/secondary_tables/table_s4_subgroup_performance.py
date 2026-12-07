"""Table S4: Multi-header subgroup, within-site, temporal, and passage discrimination of
FaVoR-VA across four primary clinical endpoints (1,000-replicate participant cluster CI).

Output:
  OUTPUT/figs/副表/supp_table_clinical_subgroups.tex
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
    cluster_bootstrap_metrics,
    load_task_predictions,
)
from PLOT.secondary_tables.latex_utils import (
    fmt_ci,
    write_booktabs_table,
)


def _cell(pred_df: pd.DataFrame, mask: pd.Series, n_boot: int = 1000, seed: int = 42) -> tuple[str, str, float]:
    sub = pred_df[mask]
    m = cluster_bootstrap_metrics(sub, n_boot=n_boot, seed=seed, participant_level=True)
    n_s, n_p = int(m["n_subj"]), int(m["n_pos"])
    cnt_str = f"{n_s} ({n_p})"
    if n_s < 8 or n_p < 2 or (n_s - n_p) < 2 or np.isnan(m["auroc"]):
        return cnt_str, "---", np.nan
    return cnt_str, fmt_ci(m["auroc"], m["auroc_lo"], m["auroc_hi"], decimals=3), float(m["auroc"])


def generate(n_boot: int = 1000) -> Path:
    tasks = [
        ("RESULT-total", "Overall Disorder"),
        ("SCL-Overall", "SCL-90 Global"),
        ("RESULT-Depression", "Clinician Depression"),
        ("DSM-SuicidalIdeation", "DSM-5 Suicidal Ideation"),
    ]
    preds = {t: load_task_predictions(t, "favor_va") for t, _ in tasks}

    strata = [
        ("PANEL", "Panel A: Spectrum Scope and Within-Site Discrimination"),
        ("Overall test cohort", lambda d: pd.Series(True, index=d.index)),
        ("Clinical sites only (excl. HC \\& Screening)", lambda d: d["source"].isin(["Outpatient", "Suicide-Risk", "Detoxification", "Rehabilitation"])),
        ("Within-Outpatient clinic only", lambda d: d["source"] == "Outpatient"),
        ("PANEL", "Panel B: Demographic and Socioeconomic Subgroups"),
        ("Sex: Female", lambda d: d["sex"] == "Female"),
        ("Sex: Male", lambda d: d["sex"] == "Male"),
        ("GAP", None),
        ("Age: 18--25 yr", lambda d: d["age_group"] == "18–25 yr"),
        ("Age: 26--40 yr", lambda d: d["age_group"] == "26–40 yr"),
        ("Age: $>$40 yr", lambda d: d["age_group"] == ">40 yr"),
        ("GAP", None),
        ("Education: Middle school or below", lambda d: d["education"] == "Middle school or below"),
        ("Education: High school / College", lambda d: d["education"] == "High school / College"),
        ("Education: Bachelor or above", lambda d: d["education"] == "Bachelor or above"),
        ("GAP", None),
        ("Residence: Urban", lambda d: d["residence"] == "Urban"),
        ("Residence: Town / Rural", lambda d: d["residence"].isin(["Town", "Rural"])),
        ("PANEL", "Panel C: Temporal Stability and Reading-Passage Reproducibility"),
        ("Enrollment period: 2024", lambda d: d["enroll_date"].dt.year == 2024),
        ("Enrollment period: 2025", lambda d: d["enroll_date"].dt.year == 2025),
        ("GAP", None),
        ("Passage 1 only (expository text)", lambda d: d["passage"] == 1),
        ("Passage 2 only (autobiographical text)", lambda d: d["passage"] == 2),
    ]

    rows: list[list[str] | str] = []
    demo_aucs: dict[str, list[float]] = {t: [] for t, _ in tasks}
    in_demo = False

    for idx, (label, fn) in enumerate(strata):
        if label == "PANEL":
            if rows:
                rows.append(r"\midrule")
            rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{\textbf{{{fn}}}}}}} \\")
            in_demo = "Panel B" in str(fn)
            continue
        if label == "GAP":
            rows.append(r"\addlinespace[2pt]")
            continue
        row = [label]
        for t_idx, (tkey, _) in enumerate(tasks):
            df_t = preds[tkey]
            cnt_s, auc_s, val = _cell(df_t, fn(df_t), n_boot=n_boot, seed=100 + idx * 10 + t_idx)
            if in_demo and not np.isnan(val):
                demo_aucs[tkey].append(val)
            row.extend([cnt_s, auc_s])
        rows.append(row)

    # Demographic range footer row
    rows.append(r"\midrule")
    foot = [r"\textbf{Demographic subgroup range (min--max)}"]
    for tkey, _ in tasks:
        vals = demo_aucs[tkey]
        foot.extend(["---", f"\\textbf{{{min(vals):.3f}--{max(vals):.3f}}}" if vals else "---"])
    rows.append(foot)

    header_lines = [
        (
            r"\textbf{Subgroup Stratum} & "
            r"\multicolumn{2}{c}{\textbf{Overall Disorder}} & "
            r"\multicolumn{2}{c}{\textbf{SCL-90 Global}} & "
            r"\multicolumn{2}{c}{\textbf{Clinician Depression}} & "
            r"\multicolumn{2}{c}{\textbf{DSM-5 Suicidal Ideation}} \\"
        ),
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}",
        (
            r" & \textbf{N (pos)} & \textbf{AUROC (95\% CI)} & \textbf{N (pos)} & \textbf{AUROC (95\% CI)} & "
            r"\textbf{N (pos)} & \textbf{AUROC (95\% CI)} & \textbf{N (pos)} & \textbf{AUROC (95\% CI)} \\"
        ),
    ]
    return write_booktabs_table(
        filename="supp_table_clinical_subgroups.tex",
        caption_title="Subgroup, within-site, temporal, and reading-passage discrimination of FaVoR-VA across four primary clinical endpoints.",
        caption_body=(
            "All metrics are evaluated at the participant level (averaging predicted probabilities across recorded passages per participant) with 95\\% confidence intervals obtained via 1,000-replicate participant-level cluster bootstrap. "
            "Cells report unique held-out test participants N (positive count) and AUROC (95\\% CI). "
            "Adolescents (12--17 yr) are omitted as a standalone stratum because all test-set adolescents evaluated for clinician overall disorder (9/9) were positive."
        ),
        label="tab:supp_clinical_subgroups",
        col_spec="@{}lrrrrrrrr@{}",
        header_lines=header_lines,
        rows=rows,
    )


if __name__ == "__main__":
    generate()
