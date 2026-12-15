#!/usr/bin/env python3
"""One-command full rebuild of FaVoR tables, figures, clinical audits, macros, and PDF.

Usage:
    python PLOT/rebuild_paper.py                       # default: best_f1_mae across all routes
    python PLOT/rebuild_paper.py --route v2_p2_30k     # unify all 28 tasks to one single route
    python PLOT/rebuild_paper.py --skip-bootstrap      # reuse existing results_bootstrap.json
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "OUTPUT/paper"
PY = sys.executable


def _run(cmd: list[str], env: dict[str, str], desc: str) -> None:
    print(f"\n==> {desc}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _sync_dir(src: Path, dst: Path, pattern: str) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob(pattern)):
        shutil.copy2(f, dst / f.name)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--route", default="best_f1_mae",
                    help="FaVoR-VA route policy: best_f1_mae (default), best_auc_r2, or a fixed route name (e.g. v2_p2_30k)")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--skip-bootstrap", action="store_true", help="Skip 1000x bootstrap recomputation")
    ap.add_argument("--skip-figs", action="store_true", help="Skip figure regeneration")
    ap.add_argument("--skip-compile", action="store_true", help="Skip pdfLaTeX compilation")
    args = ap.parse_args()

    env = os.environ.copy()
    env["FAVOR_VA_ROUTE"] = args.route
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"[REBUILD] FAVOR_VA_ROUTE={args.route}", flush=True)

    # 1. Sync unified OUTPUT/favors/results_all.csv & compute 35x28 bootstrap + 28 detail tables
    _run([PY, "-m", "PLOT.main_table.sync_favor_csv"], env, "1/7 Sync OUTPUT/favors/results_all.csv")
    if not args.skip_bootstrap:
        _run([PY, "-m", "PLOT.main_table.generate", "--n-boot", "1000", "--workers", str(args.workers)],
             env, "2/7 Compute 35x28 bootstrap, 28 tables & sync results_all.csv")
    else:
        _run([PY, "-m", "PLOT.main_table.generate", "--render-only"],
             env, "2/7 Re-render 28 tables & sync results_all.csv (cached bootstrap)")
    n_t = _sync_dir(ROOT / "OUTPUT/figs/主表/tables/main_results", PAPER / "tables/main_results", "*.tex")
    print(f"    copied {n_t} detail tables -> OUTPUT/paper/tables/main_results/")

    # 2. Refresh interpretability probability correlations & ICC
    _run([PY, "PLOT/interpretability/analyze_clinical_explain.py"], env, "3/7 Refresh interpretability stats")

    # 3. Secondary clinical tables & figures
    _run([PY, "PLOT/secondary_tables/run_all.py"], env, "4/7 Regenerate clinical supplementary tables")
    n_st = _sync_dir(ROOT / "OUTPUT/figs/副表", PAPER / "tables/clinical", "supp_table_*.tex")
    print(f"    copied {n_st} clinical tables -> OUTPUT/paper/tables/clinical/")

    if not args.skip_figs:
        _run([PY, "PLOT/secondary_figures/run_all.py"], env, "5/7 Regenerate clinical supplementary figures")
        # fig5_full.pdf is manually maintained in OUTPUT/figs/主图/ and synced as-is below.
        for script in ("fig1_full.py", "fig2_full.py", "fig3_full.py", "fig4_full.py", "supp_figs.py"):
            _run([PY, f"PLOT/main_figs/{script}"], env, f"    plot {script}")
        n_m = _sync_dir(ROOT / "OUTPUT/figs/主图", PAPER / "figs", "fig*_full.pdf")
        n_s = _sync_dir(ROOT / "OUTPUT/figs/副图", PAPER / "figs", "*.pdf")
        print(f"    copied {n_m} main + {n_s} supp PDFs -> OUTPUT/paper/figs/")

    # 4. Auto-generate Table 2 & concise numbers.tex
    _run([PY, "PLOT/paper_sync.py"], env, "6/7 Generate Table 2 & sections/numbers.tex")

    # 5. Compile pdfLaTeX
    if not args.skip_compile:
        _run(["bash", "/mnt/sdb/SCULX/latex/compile_paper.sh"], env, "7/7 Compile pdfLaTeX")

    print("\n[REBUILD DONE]", flush=True)


if __name__ == "__main__":
    main()
