"""Fig. 2 (Full) - a/b schematics, c/d full 13-Mental & 15-Emotion radars, e/f scatters, g 3x5 bars."""
import common as C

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
ROW_Y = [(2308, 2568), (2645, 2905), (2982, 3242)]


def _ord_metric(model: str, task: str) -> float:
    kind = C.TASKS[task]["task_type"]
    if kind == "regression":
        return C.value(model, task, C.MAE)
    if kind == "multi_label_classification":
        return C.value(model, task, C.F1)
    return C.value(model, task, C.ACC)


def main():
    cv = C.Canvas(2166, 3380, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 862, 4), ("c", 2, 592), ("d", 1092, 592),
                     ("e", 2, 1558), ("f", 1092, 1558), ("g", 2, 2255)]:
        cv.label(ch, x, y)

    # Row 1 (a, b): MIL fine-tuning schematic & qualitative clinical saliency placeholders
    cv.placeholder(46, 32, 815, 560, "Clinical Instance-8 MIL fine-tuning\n(schematic placeholder)", r=14)
    cv.placeholder(903, 28, 2135, 540, "Clinical interview qualitative saliency\n(visualization placeholder)", r=14)

    # Row 2 (c, d): 50/50 split — 13 Mental Core radar (AUC %) & 15 Emotion/Ordinary radar
    cv.text(542, 616, "Mental-health core tasks (13 tasks, AUC %)", fontsize=6.4, weight="bold")
    ax_c = cv.ax(45, 635, 1040, 1445)
    series_c = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    C.radar(ax_c, [lbl for lbl, _ in MENTAL_13], series_c, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt="{:.1f}", tick_size=3.8, label_size=4.9,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR)

    cv.text(1624, 616, "Affective & ordinary benchmarks (15 tasks; *MAE inverted)", fontsize=6.4, weight="bold")
    ax_d = cv.ax(1126, 635, 2121, 1445)
    series_d = {m: [_ord_metric(m, t) for _, t in ORD_15] for m in C.MODELS_FULL}
    inv_d = [C.TASKS[t]["task_type"] == "regression" for _, t in ORD_15]
    fmts_d = [("{:.2f}" if t != "AVEC2014-PHQ" else "{:.1f}") if is_reg else "{:.1f}"
              for (_, t), is_reg in zip(ORD_15, inv_d)]
    C.radar(ax_d, [lbl for lbl, _ in ORD_15], series_d, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt=fmts_d, tick_size=3.7, label_size=4.7,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR, invert=inv_d)

    # Shared full-width 2 x 8 hollow legend under c & d
    C.centered_legend(cv, 1088, 1480, C.MODELS_FULL, [8, 8], hollow=True, size=5.2, dy=36,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS)

    # Row 3 (e, f): 50/50 split — Mental-health & Emotion per-subject scatter placeholders
    cv.placeholder(54, 1602, 1046, 2212, "Mental-health per-subject distribution\n(scatter data pending)", r=12)
    cv.placeholder(1144, 1602, 2136, 2212, "Emotion & affective per-subject distribution\n(scatter data pending)", r=12)

    # Row 4 (g): 3 x 5 = 13 Mental Core tasks (ACC %) + Core Mean ACC + Core Mean Macro-F1
    n_test = C.test_sizes()
    panels = [(f"{BAR_LABELS[t]} ($n$ = {n_test[t]:,})", [C.value(m, t, C.ACC) for m in C.MODELS_FULL])
              for t in C.CORE] + [
        ("Mental Core Mean (ACC, 13 tasks)", [C.group_mean(m, C.CORE, C.ACC) for m in C.MODELS_FULL]),
        ("Mental Core Mean (F1, 13 tasks)",  [C.group_mean(m, C.CORE, C.F1) for m in C.MODELS_FULL]),
    ]
    for idx, (xlabel, vals) in enumerate(panels):
        r, c = divmod(idx, 5)
        x0, x1 = COL_X[c]
        y0, y1 = ROW_Y[r]
        ax = cv.ax(x0, y0, x1, y1)
        C.bars(ax, C.MODELS_FULL, vals, fmt="{:.2f}", ec="auto", lw=0.35, size=3.65,
               palette=C.FULL_COLOR)
        ax.tick_params(axis="y", labelsize=5.2)
        ax.set_xlabel(xlabel, fontsize=5.6, labelpad=2.5)

    # Bottom 2 x 8 filled legend under g
    C.centered_legend(cv, 1088, 3310, C.MODELS_FULL, [8, 8], hollow=False, size=5.2, dy=36,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS)
    cv.save("fig2_full")


if __name__ == "__main__":
    main()
