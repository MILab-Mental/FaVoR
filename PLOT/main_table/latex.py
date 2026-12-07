"""LaTeX landscape table renderer for 35-model per-task evaluation tables."""
from __future__ import annotations

import math
from typing import Any

from .specs import METRICS_BY_TYPE, MODELS, MetricSpec, ModelSpec, TaskSpec


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def _sig_tex(sig: str) -> str:
    if not sig:
        return ""
    if sig == "NS":
        return r"~{\tiny (NS)}"
    return rf"~($^{{{sig}}}$)"


def _best_and_second(
    task_results: dict[str, Any], metric: MetricSpec
) -> tuple[float | None, float | None]:
    vals = []
    for m in MODELS:
        entry = task_results.get(m.key)
        if not entry:
            continue
        v = entry["metrics"].get(metric.key, {}).get("point")
        if v is not None and not math.isnan(v):
            vals.append(round(float(v), 4))
    unique_sorted = sorted(set(vals), reverse=metric.higher_is_better)
    best = unique_sorted[0] if len(unique_sorted) >= 1 else None
    second = unique_sorted[1] if len(unique_sorted) >= 2 else None
    return best, second


def _format_point(val: float, best: float | None, second: float | None, fmt: str) -> str:
    if val is None or math.isnan(val):
        return "--"
    s = format(val, fmt)
    r = round(val, 4)
    if best is not None and r == best:
        return rf"\textbf{{{s}}}"
    if second is not None and r == second:
        return rf"\underline{{{s}}}"
    return s


def _format_ci(lo: float, hi: float, fmt: str) -> str:
    if lo is None or hi is None or math.isnan(lo) or math.isnan(hi):
        return r"{\tiny --}"
    return rf"{{\tiny [{format(lo, fmt)}, {format(hi, fmt)}]}}"


def render_task_table(
    task: TaskSpec,
    task_results: dict[str, Any],
    ref_model: ModelSpec,
    n_boot: int = 1000,
) -> str:
    """Render one publication-ready landscape LaTeX table for a single task (35 models x metrics)."""
    metrics = METRICS_BY_TYPE[task.task_type]
    n_cols = 1 + len(metrics)

    # Determine N from reference model (or first available model)
    ref_entry = task_results.get(ref_model.key)
    n_samples = ref_entry["n_samples"] if ref_entry else next(
        (v["n_samples"] for v in task_results.values() if v), 0
    )

    best_second = {m.key: _best_and_second(task_results, m) for m in metrics}
    safe_label = task.name.replace(" ", "_")

    header_cells = [r"\textbf{Model}"] + [
        rf"\textbf{{{m.label}}} " + (r"$\uparrow$" if m.higher_is_better else r"$\downarrow$")
        for m in metrics
    ]

    lines = [
        r"\begin{table}[p]",
        r"\centering",
        (
            rf"\caption{{Quantitative comparison of 35 models on \textbf{{{_tex_escape(task.display)}}} "
            rf"($N={n_samples:,}$). Best results are in \textbf{{bold}} and second-best are \underline{{underlined}}. "
            rf"CI, confidence interval.}}"
        ),
        rf"\label{{tab:task_{safe_label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{0.96}",
        r"\sbox0{%",
        rf"\begin{{tabular}}{{@{{}}l*{{{len(metrics)}}}{{l}}@{{}}}}",
        r"\toprule",
        " & ".join(header_cells) + r" \\",
    ]

    modality_groups = [
        ("A", "Audio Models"),
        ("V", "Video Models"),
        ("VA", "Audio-Visual Models"),
    ]
    for mod_code, group_title in modality_groups:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{n_cols}}}{{c}}{{\textit{{{group_title}}}}} \\")
        lines.append(r"\midrule")
        prev_regime = None
        for model in (m for m in MODELS if m.modality == mod_code):
            regime = "favor" if model.is_ours else model.bl_route
            if prev_regime is not None and regime != prev_regime:
                lines.append(rf"\cmidrule(lr){{1-{n_cols}}}")
            prev_regime = regime
            entry = task_results.get(model.key)
            name_tex = _tex_escape(model.display)
            if model.is_ours:
                name_tex = rf"\textbf{{{name_tex}}}"
            if not entry:
                row_pt = [name_tex] + ["--"] * len(metrics)
                lines.append(" & ".join(row_pt) + r" \\")
                continue

            row_pt = [name_tex]
            row_ci = [r"{\tiny 95\% CI}"]
            for m in metrics:
                md = entry["metrics"][m.key]
                best, second = best_second[m.key]
                pt_str = _format_point(md["point"], best, second, m.fmt)
                sig_str = "" if model.key == ref_model.key else _sig_tex(md.get("sig", ""))
                row_pt.append(pt_str + sig_str)
                row_ci.append(_format_ci(md["ci_lo"], md["ci_hi"], m.fmt))
            lines.append(" & ".join(row_pt) + r" \\[-1.0pt]")
            lines.append(" & ".join(row_ci) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"\ifdim\wd0>1.06\textwidth\sbox0{\resizebox{1.06\textwidth}{!}{\usebox0}}\fi",
        r"\ifdim\dimexpr\ht0+\dp0\relax>0.85\textheight\sbox0{\resizebox*{!}{0.85\textheight}{\usebox0}}\fi",
        r"\makebox[\textwidth][c]{\usebox0}",
        r"",
        r"\vspace{0.8ex}",
        r"\raggedright",
        r"\footnotesize",
        (
            rf"For each model, the first row reports the point estimate and the second row reports its 95\% CI "
            rf"computed from the 2.5th and 97.5th percentiles of {n_boot:,} bootstrap resamples. "
            rf"Statistical significance was assessed via a two-sided zero-centered paired bootstrap test "
            rf"({n_boot:,} iterations) against {_tex_escape(ref_model.display)}: "
            r"$^*$, $^{**}$, and $^{***}$ indicate $P<0.05$, $P<0.01$, and $P<0.001$, respectively; "
            r"NS indicates $P \ge 0.05$."
        ),
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)
