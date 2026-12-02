"""Fig. 2 - Clinical mental-health screening & emotion radar (reference: MARS Fig. 2)."""
import common as C

RADAR_TASKS = [
    ("CREMA-D", "CREMA-D-emotion"),
    ("EmotionTalk", "EmotionTalk-emotion"),
    ("IEMOCAP", "IEMOCAP-emotion"),
    ("MER2023", "MER2023-emotion"),
    ("MER242526", "MER242526-emotion"),
    ("RAVDESS-emo", "RAVDESS-emotion"),
    ("RAVDESS-int", "RAVDESS-intensity"),
]

# 15 clinical mental-health tasks (3 x 5 grid in panel e); missing baseline entries stay blank.
BAR_TASKS = C.CORE + ["DSM-Depression", "DSM-Anxiety"]
BAR_LABELS = {
    "DSM-SuicidalIdeation": "DSM Suicidal",
    "DSM-SleepProblems": "DSM Sleep",
    "SCL-Overall": "SCL Overall",
    "DSMxSCL-Depression": "DSM×SCL Depr.",
    "DSMxSCL-Anxiety": "DSM×SCL Anx.",
    "DSMxSCL-SomaticSymptoms": "DSM×SCL Somatic",
    "DSMxSCL-ObsessiveCompulsive": "DSM×SCL OCD",
    "DSMxSCL-AngerHostility": "DSM×SCL Anger",
    "DSMxSCL-PersonalityInterpersonal": "DSM×SCL Pers.",
    "MINI": "MINI",
    "RESULT-total": "RESULT Total",
    "RESULT-Depression": "RESULT Depr.",
    "RESULT-Anxiety": "RESULT Anx.",
    "DSM-Depression": "DSM Depr.",
    "DSM-Anxiety": "DSM Anx.",
}

COL_X = [(46, 411), (484, 849), (921, 1286), (1363, 1728), (1801, 2165)]
ROW_Y = [(1512, 1773), (1850, 2112), (2185, 2447)]


def main():
    cv = C.Canvas(2166, 2526, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 862, 4), ("c", 2, 610), ("d", 1222, 610), ("e", 2, 1460)]:
        cv.label(ch, x, y)

    # a, b, c: schematics, qualitative cases & per-subject scatter data pending
    cv.placeholder(46, 32, 815, 560, "Downstream fine-tuning pipeline\n(schematic placeholder)", r=14)
    cv.placeholder(903, 28, 2135, 540, "Qualitative case examples\n(visualization placeholder)", r=14)
    cv.placeholder(114, 656, 599, 1340, "Per-subject distribution 1\n(scatter data pending)", r=10)
    cv.placeholder(693, 656, 1178, 1340, "Per-subject distribution 2\n(scatter data pending)", r=10)

    # d: 7-axis radar chart (emotion benchmarks, ACC %) — matches MARS Fig. 2d beige fill & 5+7 legend
    ax_r = cv.ax(1255, 632, 2135, 1380)
    series = {m: [C.value(m, t, C.ACC) for _, t in RADAR_TASKS] for m in C.MODELS_EXT}
    C.radar(ax_r, [lbl for lbl, _ in RADAR_TASKS], series, n_rings=6, r0=0.0,
            label_pad=1.21, tick_fmt="{:.1f}", tick_size=4.6, label_size=6.1,
            fill_alpha=0.0, lw=0.85, shade=True)
    C.centered_legend(cv, 1695, 1418, C.MODELS_EXT, [6, 6], hollow=True, size=4.85, dy=38,
                      columnspacing=0.95, handletextpad=0.35)

    # e: 3 x 5 bar charts (clinical mental-health screening, ACC %)
    n_test = C.test_sizes()
    for idx, task in enumerate(BAR_TASKS):
        r, c = divmod(idx, 5)
        x0, x1 = COL_X[c]
        y0, y1 = ROW_Y[r]
        ax = cv.ax(x0, y0, x1, y1)
        vals = [C.value(m, task, C.ACC) for m in C.MODELS_EXT]
        C.bars(ax, C.MODELS_EXT, vals, fmt="{:.2f}", ec="auto", lw=0.45, size=4.6)
        ax.tick_params(axis="y", labelsize=5.4)
        ax.set_xlabel(f"{BAR_LABELS[task]} ($n$ = {n_test[task]:,})",
                      fontsize=6.0, labelpad=2.5)

    C.legend(cv.fig, C.MODELS_EXT, hollow=False, ncol=12, size=5.2, loc="center",
             bbox_to_anchor=(0.504, 1 - 2504 / 2526), handlelength=1.05, handleheight=1.05,
             columnspacing=0.82, handletextpad=0.35)
    cv.save("fig2")


if __name__ == "__main__":
    main()
