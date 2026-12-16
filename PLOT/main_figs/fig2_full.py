"""Fig. 2 (Full) - a dual-branch evaluation workflow, b/c radars, d/e/f scatters, g 3x5 clinical bars."""
import numpy as np
import common as C
import schematics as S

# Panel b: ALL 13 clinical Mental Core tasks in canonical clinical-tier order (AUC-ROC %)
# Comprehensive diagnosis (4) -> Broad & high-risk screening (3) -> Dual-verified DSM x SCL syndromes (6)
MENTAL_13 = [
    ("Clin.\nOverall", "RESULT-total"),
    ("Clin.\nDepr.", "RESULT-Depression"),
    ("Clin.\nAnx.", "RESULT-Anxiety"),
    ("MINI", "MINI"),
    ("SCL-90\nGlobal", "SCL-Overall"),
    ("DSM-5\nSuicidal", "DSM-SuicidalIdeation"),
    ("DSM-5\nSleep", "DSM-SleepProblems"),
    ("Dual\nDepr.", "DSMxSCL-Depression"),
    ("Dual\nAnx.", "DSMxSCL-Anxiety"),
    ("Dual\nSomatic", "DSMxSCL-SomaticSymptoms"),
    ("Dual\nOCD", "DSMxSCL-ObsessiveCompulsive"),
    ("Dual\nAnger", "DSMxSCL-AngerHostility"),
    ("Dual\nInterp.", "DSMxSCL-PersonalityInterpersonal"),
]

# Panel c: ALL 15 Public AV tasks grouped by task type (contiguous Classification -> Open-Set -> Regression sectors!)
ORD_15 = [
    ("RAVDESS\nemo", "RAVDESS-emotion"),
    ("CREMA-D\nemo", "CREMA-D-emotion"),
    ("MER23\nemo", "MER2023-emotion"),
    ("MER24\nemo", "MER242526-emotion"),
    ("EmoTalk", "EmotionTalk-emotion"),
    ("IEMOCAP\nemo", "IEMOCAP-emotion"),
    ("RAVDESS\nint", "RAVDESS-intensity"),
    ("MER24\nopen", "MER242526-26openset"),
    ("CREMA-D\nint*", "CREMA-D-intensity"),
    ("MER23\nint*", "MER2023-pos-intensity"),
    ("MER24\nint*", "MER242526-pos-intensity"),
    ("IEMOCAP\nval*", "IEMOCAP-valence"),
    ("IEMOCAP\nact*", "IEMOCAP-activation"),
    ("IEMOCAP\ndom*", "IEMOCAP-dominance"),
    ("AVEC14\nPHQ*", "AVEC2014-PHQ"),
]

BAR_LABELS = {
    "DSM-SuicidalIdeation": "DSM-5 Suicidal",
    "DSM-SleepProblems": "DSM-5 Sleep",
    "SCL-Overall": "SCL-90 Global",
    "DSMxSCL-Depression": "DSM×SCL Depr.",
    "DSMxSCL-Anxiety": "DSM×SCL Anx.",
    "DSMxSCL-SomaticSymptoms": "DSM×SCL Somatic",
    "DSMxSCL-ObsessiveCompulsive": "DSM×SCL OCD",
    "DSMxSCL-AngerHostility": "DSM×SCL Anger",
    "DSMxSCL-PersonalityInterpersonal": "DSM×SCL Interp.",
    "MINI": "MINI Suicidality",
    "RESULT-total": "Clinician Overall",
    "RESULT-Depression": "Clinician Depr.",
    "RESULT-Anxiety": "Clinician Anx.",
}

COL_X = [(48, 416), (486, 854), (924, 1292), (1362, 1730), (1798, 2164)]
ROW_Y = [(1718, 1926), (1984, 2192), (2250, 2458)]


def _ord_metric(model: str, task: str) -> float:
    kind = C.TASKS[task]["task_type"]
    if kind == "regression":
        return C.value(model, task, C.MAE)
    if kind == "multi_label_classification":
        return C.value(model, task, C.F1)
    return C.value(model, task, C.ACC)


def main():
    cv = C.Canvas(2166, 2595, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 376), ("c", 1092, 376),
                     ("d", 2, 1142), ("e", 726, 1142), ("f", 1450, 1142), ("g", 2, 1672)]:
        cv.label(ch, x, y)

    # Row 1 (a): Full-width dual-branch downstream evaluation workflow (public linear + clinical 8-clip MIL)
    S.draw_fig2_panel_a_wide(cv)

    # Row 2 (b, c): 50/50 split — 13 Mental Core radar & 15 Public benchmark radar (Fig. 1 E boxed style + 3-row legend!)
    cv.text(542, 392, "Mental-health core tasks (13 tasks, AUC %)", fontsize=6.4, weight="bold")
    ax_b = cv.ax(48, 408, 1036, 1028)
    series_b = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    # Tier-coded outer pill borders: Comprehensive Clin. (purple), Broad/High-risk (coral), Dual Syndromes (coral-rose)
    lbl_cols_b = [C.UNI["rose_deep"]] * 4 + [C.UNI["coral_deep"]] * 9
    C.radar(ax_b, [lbl for lbl, _ in MENTAL_13], series_b, n_rings=5, r0=0.0,
            label_pad=1.26, tick_fmt="{:.1f}", tick_size=3.7, label_size=4.25,
            lw=0.80, shade=True, palette=C.FULL_COLOR,
            box_labels=True, label_colors=lbl_cols_b, favor_fills=True)

    cv.text(1624, 392, "Public affective & mental health benchmarks (15 tasks; *MAE inverted)", fontsize=6.1, weight="bold")
    ax_c = cv.ax(1110, 404, 2138, 1028)
    series_c = {m: [_ord_metric(m, t) for _, t in ORD_15] for m in C.MODELS_FULL}
    inv_c = [C.TASKS[t]["task_type"] == "regression" for _, t in ORD_15]
    fmts_c = [("{:.2f}" if t != "AVEC2014-PHQ" else "{:.1f}") if is_reg else "{:.1f}"
              for (_, t), is_reg in zip(ORD_15, inv_c)]
    # Domain-coded outer pill borders: Emotion Cls & Open-set (gold), Intensity/Dim Reg (blue), AVEC PHQ (coral)
    lbl_cols_c = [C.UNI["coral_deep"] if t == "AVEC2014-PHQ"
                  else (C.UNI["aqua_deep"] if is_reg else C.UNI["peach_deep"])
                  for (_, t), is_reg in zip(ORD_15, inv_c)]
    C.radar(ax_c, [lbl for lbl, _ in ORD_15], series_c, n_rings=5, r0=0.0,
            label_pad=1.28, tick_fmt=fmts_c, tick_size=3.55, label_size=4.05,
            lw=0.80, shade=True, palette=C.FULL_COLOR, invert=inv_c,
            box_labels=True, label_colors=lbl_cols_c, favor_fills=True)

    # Shared 3-row modality-grouped legend under b & c (EXACT Fig. 1 E style!)
    C.modality_3row_legend(cv, 1088, 1054, size=4.85, dy=25, palette=C.FULL_COLOR, alias=C.FULL_ALIAS)

    # Row 3 (d, e, f): 3-column per-task scatter distributions (13 + 8 + 7 = 28 core tasks)
    from scipy.stats import wilcoxon
    base_models = [m for m in C.MODELS_FULL if not m.startswith("FaVoR")]

    def _wilcoxon_vs_best(score_map):
        best_b = max(base_models, key=lambda m: float(np.nanmean(score_map[m])))
        try:
            return float(wilcoxon(score_map["FaVoR (VA)"], score_map[best_b]).pvalue)
        except Exception:
            return float("nan")

    ax_d = cv.ax(84, 1180, 698, 1530)
    scores_d = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_d, C.MODELS_FULL, scores_d,
                         "Clinical mental health (13 tasks, AUC %)", "AUC (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_d),
                         compact=True, ylim=(60.0, 104.0, 10.0))

    ax_e = cv.ax(816, 1180, 1428, 1530)
    emo_cls8 = [t for _, t in ORD_15 if C.TASKS[t]["task_type"] in ("classification", "multi_label_classification")]
    scores_e = {m: [C.value(m, t, C.F1) for t in emo_cls8] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_e, C.MODELS_FULL, scores_e,
                         f"Affective classification ({len(emo_cls8)} tasks, Macro-F1 %)", "Macro-F1 (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_e),
                         compact=True, ylim=(0.0, 110.0, 20.0))

    ax_f = cv.ax(1544, 1180, 2148, 1530)
    reg7 = [t for _, t in ORD_15 if C.TASKS[t]["task_type"] == "regression"]
    scores_f = {m: [C.value(m, t, C.R2) * 100 for t in reg7] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_f, C.MODELS_FULL, scores_f,
                         f"Affective regression ({len(reg7)} tasks, R² %)", "R² (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_f),
                         compact=True, ylim=(-40.0, 100.0, 20.0))

    # Row 4 (g): 3 x 5 = 13 Mental Core tasks (ACC % + real 95% CI + paired P bracket) + Core Mean ACC + F1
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
                           palette=C.FULL_COLOR, yerr=yerr, hatch_by_modality=True, favor_reflines=True)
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

    # Bottom 2 x 8 filled legend + compact single-line modality hatch key under g
    C.centered_legend(cv, 1088, 2512, C.MODELS_FULL, [8, 8], hollow=False, size=5.1, dy=30,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS, hatch_by_modality=True)
    C.modality_hatch_key(cv, 1088, 2572, size=4.8)
    cv.save("fig2_full")


if __name__ == "__main__":
    main()
