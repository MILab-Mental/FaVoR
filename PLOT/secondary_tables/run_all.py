"""Entrypoint to generate all clinical dataset LaTeX tables into OUTPUT/figs/副表/."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PLOT.secondary_tables import (
    table_s1_demographics_split,
    table_s2_site_characteristics,
    table_s3_scale_agreement,
    table_s4_subgroup_performance,
    table_s5_clinical_operating_points,
)


def main() -> None:
    modules = [
        table_s1_demographics_split,
        table_s2_site_characteristics,
        table_s3_scale_agreement,
        table_s4_subgroup_performance,
        table_s5_clinical_operating_points,
    ]
    for mod in modules:
        mod.generate()


if __name__ == "__main__":
    main()
