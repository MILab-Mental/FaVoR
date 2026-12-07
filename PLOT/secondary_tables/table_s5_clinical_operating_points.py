"""Table S5: Full 13-endpoint clinical utility, participant-clustered discrimination,
6-quantile calibration, and rule-in/rule-out operating points with canonical 3-block
grouping and 13-task summary mean row.

Output:
  OUTPUT/figs/副表/supp_table_clinical_utility_calibration.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from PLOT.secondary_figures.clinical_data import (
    CLINICAL_TASKS_13,
    calibration_summary,
    cluster_bootstrap_metrics,
    load_task_predictions,
    operating_point_metrics,
    participant_aggregate,
)
from PLOT.secondary_tables.latex_utils import (
    fmt_ci,
    write_booktabs_table,
)

CLEAN_TASK_LABEL = {
    "RESULT-total": "Clinician overall disorder",
    "RESULT-Depression": "Clinician depression",
    "RESULT-Anxiety": "Clinician anxiety",
    "MINI": "MINI suicide risk (any, $\\ge$6)",
    "SCL-Overall": "SCL-90 global distress",
    "DSM-SuicidalIdeation": "DSM-5 suicidal ideation",
    "DSM-SleepProblems": "DSM-5 sleep problems",
    "DSMxSCL-Depression": "DSM-5 $\\times$ SCL-90 depression",
    "DSMxSCL-Anxiety": "DSM-5 $\\times$ SCL-90 anxiety",
    "DSMxSCL-SomaticSymptoms": "DSM-5 $\\times$ SCL-90 somatic",
    "DSMxSCL-ObsessiveCompulsive": "DSM-5 $\\times$ SCL-90 OCD",
    "DSMxSCL-AngerHostility": "DSM-5 $\\times$ SCL-90 anger/hostility",
    "DSMxSCL-PersonalityInterpersonal": "DSM-5 $\\times$ SCL-90 interpersonal",
}


def generate(n_boot: int = 1000) -> Path:
    rows: list[list[str] | str] = []
    acc = {k: [] for k in ("prev", "sess_auc", "subj_auc", "auprc", "brier", "ece", "se90", "ppv90", "sp90", "npv90")}

    block_headers = {
        0: "Panel A: Clinician Psychiatric Diagnoses and MINI Suicidality (4 Endpoints)",
        4: "Panel B: Single-Instrument Broad and High-Risk Screening (3 Endpoints)",
        7: "Panel C: Dual-Instrument Confirmed Syndromes (DSM-5 $\\times$ SCL-90; 6 Endpoints)",
    }

    for idx, (task, _) in enumerate(CLINICAL_TASKS_13):
        if idx in block_headers:
            if idx > 0:
                rows.append(r"\addlinespace[2pt]")
            rows.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{\textbf{{{block_headers[idx]}}}}}}} \\")

        pred = load_task_predictions(task, "favor_va")
        sess_m = cluster_bootstrap_metrics(pred, n_boot=n_boot, seed=200 + idx, participant_level=False)
        subj_m = cluster_bootstrap_metrics(pred, n_boot=n_boot, seed=300 + idx, participant_level=True)

        agg = participant_aggregate(pred)
        y = agg["y_true"].to_numpy(dtype=int)
        p = agg["y_prob"].to_numpy(dtype=float)

        cal = calibration_summary(y, p, n_bins=6, strategy="quantile")
        op_sp90 = operating_point_metrics(y, p, target_spec=0.90)
        op_se90 = operating_point_metrics(y, p, target_sens=0.90)

        acc["prev"].append(subj_m["prevalence"])
        acc["sess_auc"].append(sess_m["auroc"])
        acc["subj_auc"].append(subj_m["auroc"])
        acc["auprc"].append(subj_m["auprc"])
        acc["brier"].append(cal["brier"])
        acc["ece"].append(cal["ece"])
        acc["se90"].append(op_sp90["sensitivity"])
        acc["ppv90"].append(op_sp90["ppv"])
        acc["sp90"].append(op_se90["specificity"])
        acc["npv90"].append(op_se90["npv"])

        rows.append([
            CLEAN_TASK_LABEL[task],
            f"{subj_m['n_subj']} / {sess_m['n_rows']}",
            f"{100.0 * subj_m['prevalence']:.1f}\\%",
            fmt_ci(sess_m["auroc"], sess_m["auroc_lo"], sess_m["auroc_hi"], 3),
            fmt_ci(subj_m["auroc"], subj_m["auroc_lo"], subj_m["auroc_hi"], 3),
            fmt_ci(subj_m["auprc"], subj_m["auprc_lo"], subj_m["auprc_hi"], 3),
            f"{cal['brier']:.3f}",
            f"{cal['ece']:.3f}",
            f"{100.0 * op_sp90['sensitivity']:.1f}\\%",
            f"{100.0 * op_sp90['ppv']:.1f}\\%",
            f"{100.0 * op_se90['specificity']:.1f}\\%",
            f"{100.0 * op_se90['npv']:.1f}\\%",
        ])

    rows.append(r"\midrule")
    rows.append([
        r"\textbf{Mean across 13 clinical endpoints}",
        "---",
        f"\\textbf{{{100.0 * np.mean(acc['prev']):.1f}\\%}}",
        f"\\textbf{{{np.mean(acc['sess_auc']):.3f}}}",
        f"\\textbf{{{np.mean(acc['subj_auc']):.3f}}}",
        f"\\textbf{{{np.mean(acc['auprc']):.3f}}}",
        f"\\textbf{{{np.mean(acc['brier']):.3f}}}",
        f"\\textbf{{{np.mean(acc['ece']):.3f}}}",
        f"\\textbf{{{100.0 * np.mean(acc['se90']):.1f}\\%}}",
        f"\\textbf{{{100.0 * np.mean(acc['ppv90']):.1f}\\%}}",
        f"\\textbf{{{100.0 * np.mean(acc['sp90']):.1f}\\%}}",
        f"\\textbf{{{100.0 * np.mean(acc['npv90']):.1f}\\%}}",
    ])

    header_lines = [
        (
            r"\textbf{Clinical Endpoint} & \multicolumn{2}{c}{\textbf{Test Cohort}} & "
            r"\multicolumn{3}{c}{\textbf{Discrimination (95\% Cluster CI)}} & "
            r"\multicolumn{2}{c}{\textbf{Calibration}} & "
            r"\multicolumn{2}{c}{\textbf{Rule-In (@90\% Spec)}} & "
            r"\multicolumn{2}{c}{\textbf{Rule-Out (@90\% Sens)}} \\"
        ),
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10} \cmidrule(lr){11-12}",
        (
            r" & \textbf{Subj/Sess} & \textbf{Prev.} & \textbf{Session AUROC} & \textbf{Subj. AUROC} & "
            r"\textbf{Subj. AUPRC} & \textbf{Brier} & \textbf{ECE} & \textbf{Sens.} & \textbf{PPV} & "
            r"\textbf{Spec.} & \textbf{NPV} \\"
        ),
    ]
    return write_booktabs_table(
        filename="supp_table_clinical_utility_calibration.tex",
        caption_title="Participant-clustered discrimination, calibration, and rule-in/rule-out clinical operating points of FaVoR-VA across all 13 clinical endpoints.",
        caption_body=(
            "Endpoints follow the canonical three-block order of Table~\\ref{tab:main_results_summary}. "
            "Subj/Sess lists unique held-out test participants and total reading sessions. "
            "Session AUROC evaluates individual sessions with 1,000-replicate participant-cluster bootstrap 95\\% CIs to account for paired passages; "
            "Subj. AUROC, Subj. AUPRC, Brier score, expected calibration error (ECE, 6 quantile bins), and operating points are computed after averaging predicted probabilities per participant. "
            "Rule-in performance reports sensitivity and PPV at the highest threshold achieving $\\ge 90\\%$ specificity; rule-out performance reports specificity and NPV at $\\ge 90\\%$ sensitivity."
        ),
        label="tab:supp_clinical_utility_calibration",
        col_spec="@{}lrrrrrrrrrrr@{}",
        header_lines=header_lines,
        rows=rows,
    )


if __name__ == "__main__":
    generate()
