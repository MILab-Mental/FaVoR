#!/usr/bin/env python3
"""Parallel runner to compute 35x28 metrics, 1,000x Bootstrap 95% CIs, paired tests, and LaTeX tables.

Usage:
    python3 -m PLOT.main_table.generate --verify-only
    python3 -m PLOT.main_table.generate --n-boot 1000 --workers 32
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .latex import render_task_table
from .metrics import bootstrap_ci, compute_metrics, load_predictions, paired_bootstrap_test
from .sync_favor_csv import sync_comparison_csv
from .specs import (
    BASELINES_FT,
    METRICS_BY_TYPE,
    MODEL_BY_KEY,
    MODELS,
    OUT_ROOT,
    TASK_BY_NAME,
    TASKS,
    resolve_prediction,
)


def _eval_single_task(
    task_name: str, ref_key: str, n_boot: int, seed: int
) -> tuple[str, dict[str, Any]]:
    """Compute all 35 models' point estimates, 95% CIs, and paired tests for one task."""
    task = TASK_BY_NAME[task_name]
    ref_spec = MODEL_BY_KEY[ref_key]
    ref_res = resolve_prediction(ref_spec, task)
    ref_arr = load_predictions(ref_res, task.task_type) if ref_res else None

    task_out: dict[str, Any] = {}
    for m_idx, model in enumerate(MODELS):
        resolved = resolve_prediction(model, task)
        if resolved is None:
            continue
        arr = load_predictions(resolved, task.task_type)
        ci_res = bootstrap_ci(arr, n_boot=n_boot, seed=seed + m_idx)

        paired_n = len(arr.sample_ids)
        if ref_arr is not None and model.key != ref_key:
            paired_n, p_res = paired_bootstrap_test(arr, ref_arr, n_boot=n_boot, seed=seed)
            for k, pv in p_res.items():
                ci_res[k]["diff_vs_ref"] = pv["diff"]
                ci_res[k]["p_value"] = pv["p_value"]
                ci_res[k]["sig"] = pv["sig"]
        else:
            for k in ci_res:
                ci_res[k]["diff_vs_ref"] = 0.0
                ci_res[k]["p_value"] = float("nan")
                ci_res[k]["sig"] = ""

        task_out[model.key] = {
            "model": model.display,
            "modality": model.modality,
            "n_samples": len(arr.sample_ids),
            "paired_n": paired_n,
            "csv_path": str(resolved.csv_path),
            "route": resolved.route_note,
            "metrics": ci_res,
        }
    return task_name, task_out


def verify_against_metrics_json(task_names: list[str]) -> int:
    """Verify computed point estimates match saved baseline metrics.json within 1e-4."""
    checked = 0
    mismatches = 0
    max_err = 0.0
    for tname in task_names:
        task = TASK_BY_NAME[tname]
        metric_specs = METRICS_BY_TYPE[task.task_type]
        for model in MODELS:
            if model.source != "baseline":
                continue
            resolved = resolve_prediction(model, task)
            if resolved is None:
                continue
            mf = BASELINES_FT / model.bl_dir / model.bl_route / task.name / "metrics.json"
            if not mf.is_file():
                mf = BASELINES_FT / model.bl_dir / model.bl_route / task.scope / task.name / "metrics.json"
            if not mf.is_file():
                continue
            saved = (json.loads(mf.read_text(encoding="utf-8")).get("evaluations") or {}).get("test", {}).get("metrics")
            if not saved:
                continue
            arr = load_predictions(resolved, task.task_type)
            calc = compute_metrics(arr)
            checked += 1
            for ms in metric_specs:
                if ms.key not in saved:
                    continue
                v_saved = float(saved[ms.key])
                v_calc = float(calc[ms.key])
                if math.isnan(v_saved) and math.isnan(v_calc):
                    continue
                err = abs(v_saved - v_calc)
                if err > max_err:
                    max_err = err
                if err > 1e-4:
                    mismatches += 1
                    print(f"[MISMATCH] {model.key} / {tname} / {ms.key}: calc={v_calc:.6f} saved={v_saved:.6f} diff={err:.6f}")
    print(f"[VERIFY] checked={checked} baseline (model, task) pairs, mismatches(>1e-4)={mismatches}, max_abs_diff={max_err:.2e}")
    return mismatches


def export_outputs(
    all_results: dict[str, dict[str, Any]],
    task_names: list[str],
    ref_key: str,
    n_boot: int,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "tables" / "main_results"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw JSON
    json_path = out_dir / "results_bootstrap.json"
    json_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Flat CSV summary
    csv_path = out_dir / "summary_metrics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "task", "scope", "task_type", "model_key", "model", "modality",
            "n_samples", "paired_n", "metric", "point", "ci_lo", "ci_hi",
            "diff_vs_ref", "p_value", "sig",
        ])
        for tname in task_names:
            task = TASK_BY_NAME[tname]
            tres = all_results.get(tname, {})
            for model in MODELS:
                entry = tres.get(model.key)
                if not entry:
                    continue
                for ms in METRICS_BY_TYPE[task.task_type]:
                    md = entry["metrics"][ms.key]
                    writer.writerow([
                        tname, task.scope, task.task_type, model.key, model.display, model.modality,
                        entry["n_samples"], entry["paired_n"], ms.key,
                        f"{md['point']:.6f}" if not math.isnan(md["point"]) else "",
                        f"{md['ci_lo']:.6f}" if not math.isnan(md["ci_lo"]) else "",
                        f"{md['ci_hi']:.6f}" if not math.isnan(md["ci_hi"]) else "",
                        f"{md['diff_vs_ref']:.6f}" if not math.isnan(md["diff_vs_ref"]) else "",
                        f"{md['p_value']:.6f}" if not math.isnan(md["p_value"]) else "",
                        md["sig"],
                    ])

    # 3. Per-task LaTeX tables + master include file
    ref_model = MODEL_BY_KEY[ref_key]
    master_lines = [
        "% Auto-generated by PLOT/main_table/generate.py",
        "% Requires: \\usepackage{pdflscape,booktabs,makecell,graphicx}",
        "",
    ]
    for idx, tname in enumerate(task_names, 1):
        task = TASK_BY_NAME[tname]
        tex_content = render_task_table(task, all_results.get(tname, {}), ref_model, n_boot=n_boot)
        fname = f"{idx:02d}_{tname}.tex"
        (tex_dir / fname).write_text(tex_content, encoding="utf-8")
        master_lines.append(rf"\input{{tables/main_results/{fname}}}")

    (out_dir / "all_tables.tex").write_text("\n".join(master_lines) + "\n", encoding="utf-8")
    sync_comparison_csv(all_results)
    print(f"[EXPORT] wrote {json_path}, {csv_path}, and {len(task_names)} LaTeX tables in {tex_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="Subset of task names (default: all 28)")
    parser.add_argument("--reference", default="favor_va", choices=list(MODEL_BY_KEY), help="Paired bootstrap reference model")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap iterations (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workers", type=int, default=28, help="Parallel task workers")
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT, help="Output directory")
    parser.add_argument("--verify-only", action="store_true", help="Verify point estimates against baseline metrics.json and exit")
    parser.add_argument("--render-only", action="store_true", help="Re-render LaTeX tables from existing results_bootstrap.json")
    args = parser.parse_args()

    task_names = args.tasks if args.tasks else [t.name for t in TASKS]
    if args.verify_only:
        mismatches = verify_against_metrics_json(task_names)
        raise SystemExit(1 if mismatches else 0)
    if args.render_only:
        all_results = json.loads((args.out_dir / "results_bootstrap.json").read_text(encoding="utf-8"))
        export_outputs(all_results, task_names, args.reference, args.n_boot, args.out_dir)
        return

    t0 = time.time()
    all_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(task_names))) as pool:
        futs = {
            pool.submit(_eval_single_task, tn, args.reference, args.n_boot, args.seed + i * 1000): tn
            for i, tn in enumerate(task_names)
        }
        for fut in as_completed(futs):
            tn, res = fut.result()
            all_results[tn] = res
            print(f"[DONE] {tn:34s} models={len(res):2d}/35 ({time.time() - t0:.1f}s)", flush=True)

    export_outputs(all_results, task_names, args.reference, args.n_boot, args.out_dir)
    print(f"[ALL DONE] {len(task_names)} tasks in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
