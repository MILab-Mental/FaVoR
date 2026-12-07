"""Fig. 2 (Full) - a/b schematics, c/d full 13-Mental & 15-Emotion radars, e/f/g scatters, h 3x5 bars."""
import numpy as np
import common as C
import schematics as S

# Panel c: ALL 13 clinical Mental Core tasks (AUC-ROC %)
MENTAL_13 = [
    ("DSM Suicidal", "DSM-SuicidalIdeation"),
    ("DSM Sleep", "DSM-SleepProblems"),
    ("SCL Overall", "SCL-Overall"),
    ("DxS Depr.", "DSMxSCL-Depression"),
    ("DxS Anx.", "DSMxSCL-Anxiety"),
    ("DxS Somatic", "DSMxSCL-SomaticSymptoms"),
    ("DxS OCD", "DSMxSCL-ObsessiveCompulsive"),
    ("DxS Anger", "DSMxSCL-AngerHostility"),
    ("DxS Pers.", "DSMxSCL-PersonalityInterpersonal"),
    ("MINI", "MINI"),
    ("RES Total", "RESULT-total"),
    ("RES Depr.", "RESULT-Depression"),
    ("RES Anx.", "RESULT-Anxiety"),
]

# Panel d: ALL 15 Ordinary / Emotion tasks (cls: ACC %, openset: Macro-F1 %, reg: inverted MAE)
ORD_15 = [
    ("CREMA-D emo", "CREMA-D-emotion"),
    ("CREMA-D int*", "CREMA-D-intensity"),
    ("EmoTalk", "EmotionTalk-emotion"),
    ("IEMOCAP emo", "IEMOCAP-emotion"),
    ("IEMOCAP val*", "IEMOCAP-valence"),
    ("IEMOCAP act*", "IEMOCAP-activation"),
    ("IEMOCAP dom*", "IEMOCAP-dominance"),
    ("MER23 emo", "MER2023-emotion"),
    ("MER23 int*", "MER2023-pos-intensity"),
    ("MER24 emo", "MER242526-emotion"),
    ("MER24 int*", "MER242526-pos-intensity"),
    ("MER24 open", "MER242526-26openset"),
    ("RAVDESS emo", "RAVDESS-emotion"),
    ("RAVDESS int", "RAVDESS-intensity"),
    ("AVEC14 PHQ*", "AVEC2014-PHQ"),
]

BAR_LABELS = {
    "DSM-SuicidalIdeation": "DSM Suicidal",
    "DSM-SleepProblems": "DSM Sleep",
    "SCL-Overall": "SCL-90 Overall",
    "DSMxSCL-Depression": "DSM×SCL Depr.",
    "DSMxSCL-Anxiety": "DSM×SCL Anx.",
    "DSMxSCL-SomaticSymptoms": "DSM×SCL Somatic",
    "DSMxSCL-ObsessiveCompulsive": "DSM×SCL OCD",
    "DSMxSCL-AngerHostility": "DSM×SCL Anger",
    "DSMxSCL-PersonalityInterpersonal": "DSM×SCL Pers.",
    "MINI": "MINI Diagnosis",
    "RESULT-total": "RESULT Total",
    "RESULT-Depression": "RESULT Depr.",
    "RESULT-Anxiety": "RESULT Anx.",
}

COL_X = [(48, 416), (486, 854), (924, 1292), (1362, 1730), (1798, 2164)]
ROW_Y = [(1758, 1966), (2024, 2232), (2290, 2498)]


def _ord_metric(model: str, task: str) -> float:
    kind = C.TASKS[task]["task_type"]
    if kind == "regression":
        return C.value(model, task, C.MAE)
    if kind == "multi_label_classification":
        return C.value(model, task, C.F1)
    return C.value(model, task, C.ACC)


def main():
    cv = C.Canvas(2166, 2635, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 862, 4), ("c", 2, 418), ("d", 1092, 418),
                     ("e", 2, 1180), ("f", 726, 1180), ("g", 1450, 1180), ("h", 2, 1712)]:
        cv.label(ch, x, y)

    # Row 1 (a, b): clean Instance-8 MIL schematic & open slot for qualitative clinical saliency frames
    S.draw_fig2_panel_a(cv)
    cv.placeholder(903, 22, 2135, 396, "Clinical interview qualitative attention & saliency frames\n(reserved for de-identified clinical samples)", r=14)

    # Row 2 (c, d): 50/50 split — 13 Mental Core radar (AUC %) & 15 Emotion/Ordinary radar
    cv.text(542, 434, "Mental-health core tasks (13 tasks, AUC %)", fontsize=6.4, weight="bold")
    ax_c = cv.ax(70, 452, 1015, 1075)
    series_c = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    C.radar(ax_c, [lbl for lbl, _ in MENTAL_13], series_c, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt="{:.1f}", tick_size=3.8, label_size=4.9,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR)

    cv.text(1624, 434, "Affective & ordinary benchmarks (15 tasks; *MAE inverted)", fontsize=6.4, weight="bold")
    ax_d = cv.ax(1151, 452, 2096, 1075)
    series_d = {m: [_ord_metric(m, t) for _, t in ORD_15] for m in C.MODELS_FULL}
    inv_d = [C.TASKS[t]["task_type"] == "regression" for _, t in ORD_15]
    fmts_d = [("{:.2f}" if t != "AVEC2014-PHQ" else "{:.1f}") if is_reg else "{:.1f}"
              for (_, t), is_reg in zip(ORD_15, inv_d)]
    C.radar(ax_d, [lbl for lbl, _ in ORD_15], series_d, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt=fmts_d, tick_size=3.7, label_size=4.7,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR, invert=inv_d)

    # Shared full-width 2 x 8 hollow legend under c & d
    C.centered_legend(cv, 1088, 1110, C.MODELS_FULL, [8, 8], hollow=True, size=5.2, dy=33,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS)

    # Row 3 (e, f, g): 3-column MARS Fig. 2c-style per-task scatter distributions (13 + 8 + 7 = 28 core tasks!)
    from scipy.stats import wilcoxon
    base_models = [m for m in C.MODELS_FULL if not m.startswith("FaVoR")]

    def _wilcoxon_vs_best(score_map):
        best_b = max(base_models, key=lambda m: float(np.nanmean(score_map[m])))
        try:
            return float(wilcoxon(score_map["FaVoR (VA)"], score_map[best_b]).pvalue)
        except Exception:
            return float("nan")

    # e: Clinical mental health (13 tasks, AUC %)
    ax_e = cv.ax(84, 1218, 698, 1568)
    scores_e = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_e, C.MODELS_FULL, scores_e,
                         "Clinical mental health (13 tasks, AUC %)", "AUC (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_e),
                         compact=True, ylim=(60.0, 104.0, 10.0))

    # f: Affective classification (8 tasks: 7 single-label + MER242526-26openset multi-label, Macro-F1 %)
    ax_f = cv.ax(816, 1218, 1428, 1568)
    emo_cls8 = [t for _, t in ORD_15 if C.TASKS[t]["task_type"] in ("classification", "multi_label_classification")]
    scores_f = {m: [C.value(m, t, C.F1) for t in emo_cls8] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_f, C.MODELS_FULL, scores_f,
                         f"Affective classification ({len(emo_cls8)} tasks, Macro-F1 %)", "Macro-F1 (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_f),
                         compact=True, ylim=(0.0, 110.0, 20.0))

    # g: Affective & mental regression (7 tasks: 6 affective intensity/V-A-D + AVEC2014-PHQ, R² %)
    ax_g = cv.ax(1544, 1218, 2148, 1568)
    reg7 = [t for _, t in ORD_15 if C.TASKS[t]["task_type"] == "regression"]
    scores_g = {m: [C.value(m, t, C.R2) * 100 for t in reg7] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_g, C.MODELS_FULL, scores_g,
                         f"Affective regression ({len(reg7)} tasks, R² %)", "R² (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_g),
                         compact=True, ylim=(-40.0, 100.0, 20.0))

    # Row 4 (h): 3 x 5 = 13 Mental Core tasks (ACC % + real 95% CI + paired P bracket) + Core Mean ACC + F1
    n_test = C.test_sizes()
    panels = [(t, f"{BAR_LABELS[t]} ($n$ = {n_test[t]:,})", [C.value(m, t, C.ACC) for m in C.MODELS_FULL])
              for t in C.CORE] + [
        (None, "Mental Core Mean (ACC, 13 tasks)", [C.group_mean(m, C.CORE, C.ACC) for m in C.MODELS_FULL]),
        (None, "Mental Core Mean (F1, 13 tasks)",  [C.group_mean(m, C.CORE, C.F1) for m in C.MODELS_FULL]),
    ]
    for idx, (task_id, xlabel, vals) in enumerate(panels):
        r, c = divmod(idx, 5)
        x0, x1 = COL_X[c]
        y0, y1 = ROW_Y[r]
        ax = cv.ax(x0, y0, x1, y1)
        yerr = C.boot_yerr(C.MODELS_FULL, task_id, "accuracy", scale=100.0) if task_id else None
        lo, hi, _ = C.bars(ax, C.MODELS_FULL, vals, fmt="{:.2f}", ec="auto", lw=0.35, size=3.65,
                           palette=C.FULL_COLOR, yerr=yerr)
        if task_id:
            base_idx = [i for i, m in enumerate(C.MODELS_FULL) if not m.startswith("FaVoR") and np.isfinite(vals[i])]
            if base_idx:
                best_i = max(base_idx, key=lambda i: vals[i])
                _, _, _, pv = C.boot_metric(C.MODELS_FULL[best_i], task_id, "accuracy", scale=100.0)
                if np.isfinite(pv) and pv < 0.05:
                    top_b = vals[best_i] + (yerr[1][best_i] if yerr is not None and np.isfinite(yerr[1][best_i]) else 0)
                    top_f = vals[-1] + (yerr[1][-1] if yerr is not None and np.isfinite(yerr[1][-1]) else 0)
                    by = min(hi - (hi - lo) * 0.09, max(top_b, top_f) + (hi - lo) * 0.05)
                    C.sig_bracket(ax, best_i, len(C.MODELS_FULL) - 1, by, (hi - lo) * 0.025, pv, fontsize=4.3)
        ax.tick_params(axis="y", labelsize=5.2)
        ax.set_xlabel(xlabel, fontsize=5.6, labelpad=2.5)

    # Bottom 2 x 8 filled legend under g
    C.centered_legend(cv, 1088, 2566, C.MODELS_FULL, [8, 8], hollow=False, size=5.2, dy=34,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS)
    cv.save("fig2_full")


if __name__ == "__main__":
    main()
