"""Table S3: Self-report vs clinician diagnostic concordance (Part A) and multi-syndrome
comorbidity burden stratification with severity and model risk readouts (Part B).

Zero filler columns: Part A and Part B use dedicated matched column blocks cleanly inside
one unified table* float.
Output:
  OUTPUT/figs/副表/supp_table_scale_agreement_comorbidity.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from PLOT.secondary_figures.clinical_data import (
    agreement_metrics,
    load_clinical_cohort,
    load_task_predictions,
    participant_aggregate,
)
from PLOT.secondary_figures.style import TABLE_OUT_DIR
from PLOT.secondary_tables.latex_utils import fmt_med_iqr, fmt_n_pct


def generate() -> Path:
    df = load_clinical_cohort()
    mini_any = df["MINI"].map(lambda v: np.nan if np.isnan(v) else (1.0 if v >= 2.0 else 0.0))

    pairs = [
        ("SCL-90 global distress", "Clinician overall disorder", df["RESULT-total"], df["SCL-Overall"]),
        ("DSM-5 depression", "Clinician depression", df["RESULT-Depression"], df["DSM-Depression"]),
        ("SCL-90 depression", "Clinician depression", df["RESULT-Depression"], df["SCL-Depression"]),
        ("Dual DSM-5 $\\times$ SCL-90 depression", "Clinician depression", df["RESULT-Depression"], df["DSMxSCL-Depression"]),
        ("DSM-5 anxiety", "Clinician anxiety", df["RESULT-Anxiety"], df["DSM-Anxiety"]),
        ("SCL-90 anxiety", "Clinician anxiety", df["RESULT-Anxiety"], df["SCL-Anxiety"]),
        ("Dual DSM-5 $\\times$ SCL-90 anxiety", "Clinician anxiety", df["RESULT-Anxiety"], df["DSMxSCL-Anxiety"]),
        ("DSM-5 suicidal ideation", "MINI suicide risk ($\\ge$6)", mini_any, df["DSM-SuicidalIdeation"]),
        ("DSM-5 suicidal ideation", "Clinician suicidal ideation", df["result-8"], df["DSM-SuicidalIdeation"]),
        ("DSM-5 sleep problems", "Clinician sleep problems", df["result-10"], df["DSM-SleepProblems"]),
        ("Dual somatic symptoms", "Clinician somatic symptoms", df["result-6"], df["DSMxSCL-SomaticSymptoms"]),
        ("Dual OCD", "Clinician repetitive / OCD", df["result-12"], df["DSMxSCL-ObsessiveCompulsive"]),
    ]

    # Attach held-out FaVoR-VA overall risk probability for Part B clinical stratification
    pred_ov = participant_aggregate(load_task_predictions("RESULT-total", "favor_va"))[["case_id", "y_prob"]]
    csub = df.dropna(subset=["n_core_syndromes"]).reset_index(drop=True).merge(pred_ov, on="case_id", how="left")

    lines = [
        r"\begin{table*}[tbp]",
        r"\centering",
        (
            r"\caption{\textbf{Concordance between self-report screening scales and clinician reference standards (Panel~A) and clinical severity across multi-syndrome comorbidity strata (Panel~B).} "
            r"Panel~A evaluates binary agreement among participants completing both instruments, reporting paired sample size, Cohen's $\kappa$, overall agreement, sensitivity, specificity, PPV, and NPV relative to the clinician diagnosis or MINI interview. "
            r"Panel~B stratifies all $n=953$ participants with complete DSM-5 and SCL-90 assessments by the number of concurrent positive core syndromes (depression, anxiety, sleep problems, somatic symptoms, OCD, anger/hostility, and suicidal ideation), summarizing continuous scale severity, MINI suicide risk ($\ge 6$), clinician overall positivity, and held-out FaVoR-VA predicted disorder probability.}"
        ),
        r"\label{tab:supp_scale_agreement_comorbidity}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        # Panel A tabular
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{9}{@{}l}{\textit{\textbf{Panel A: Self-Report Screening Scales vs. Clinician / MINI Reference Standards}}} \\",
        r"\midrule",
        r"\textbf{Self-Report Scale} & \textbf{Reference Standard} & \textbf{Paired $n$} & \textbf{Cohen's $\kappa$} & \textbf{Agree.} & \textbf{Sens.} & \textbf{Spec.} & \textbf{PPV} & \textbf{NPV} \\",
        r"\midrule",
    ]
    for idx_p, (scale_lbl, ref_lbl, y_ref, y_test) in enumerate(pairs):
        if idx_p in (1, 4, 7):
            lines.append(r"\addlinespace[2pt]")
        m = agreement_metrics(y_ref.to_numpy(dtype=float), y_test.to_numpy(dtype=float))
        lines.append(
            f"{scale_lbl} & {ref_lbl} & {m['n']:,} & {m['kappa']:.3f} & {100.0*m['agreement']:.1f}\\% & "
            f"{100.0*m['sensitivity']:.1f}\\% & {100.0*m['specificity']:.1f}\\% & "
            f"{100.0*m['ppv']:.1f}\\% & {100.0*m['npv']:.1f}\\% \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\vspace{4pt}",
        # Panel B dedicated tabular (zero filler columns)
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{\textbf{Panel B: Multi-Syndrome Comorbidity Burden Across 7 Core Self-Report Domains (Complete $n=953$)}}} \\",
        r"\midrule",
        r"\textbf{Comorbidity Stratum} & \textbf{Cohort $n$ (\%)} & \textbf{SCL-90 Total} & \textbf{DSM-23 Total} & \textbf{MINI Risk ($\ge$6)} & \textbf{Clinician Overall +} & \textbf{FaVoR-VA Risk (Test)} \\",
        r"\midrule",
    ])

    n_c = len(csub)
    for grp_lbl, cond in [
        ("0 core syndromes (asymptomatic)", csub["n_core_syndromes"] == 0),
        ("1 core syndrome (isolated)", csub["n_core_syndromes"] == 1),
        ("2--3 core syndromes (moderate comorbidity)", (csub["n_core_syndromes"] >= 2) & (csub["n_core_syndromes"] <= 3)),
        ("4--5 core syndromes (high comorbidity)", (csub["n_core_syndromes"] >= 4) & (csub["n_core_syndromes"] <= 5)),
        ("6--7 core syndromes (pan-syndrome burden)", csub["n_core_syndromes"] >= 6),
    ]:
        g = csub[cond]
        clin_v = g["RESULT-total"].dropna()
        mini_v = g["MINI"].dropna()
        prob_v = g["y_prob"].dropna()
        lines.append(
            f"{grp_lbl} & {fmt_n_pct(len(g), n_c)} & {fmt_med_iqr(g['scl90_total'], 1)} & "
            f"{fmt_med_iqr(g['dsm23_total'], 1)} & {fmt_n_pct(int((mini_v >= 2).sum()), len(mini_v))} & "
            f"{fmt_n_pct(int((clin_v == 1).sum()), len(clin_v))} & {fmt_med_iqr(prob_v, 3)} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
        "",
    ])

    TABLE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_OUT_DIR / "supp_table_scale_agreement_comorbidity.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[SAVED] {path}")
    return path


if __name__ == "__main__":
    generate()
