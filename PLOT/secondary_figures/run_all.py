"""Entrypoint to generate all clinical dataset secondary figures into OUTPUT/figs/副图/."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PLOT.secondary_figures import (
    fig_s1_cohort_demographics,
    fig_s2_labels_comorbidity,
    fig_s3_scales_agreement,
    fig_s4_subgroup_robustness,
    fig_s5_clinical_utility_errors,
)


def main() -> None:
    modules = [
        fig_s1_cohort_demographics,
        fig_s2_labels_comorbidity,
        fig_s3_scales_agreement,
        fig_s4_subgroup_robustness,
        fig_s5_clinical_utility_errors,
    ]
    for mod in modules:
        mod.generate()


if __name__ == "__main__":
    main()
