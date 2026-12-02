"""Fig. 4 - stacked overall performance per model (reference: MARS Fig. 4)."""
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Rectangle

import common as C

EMOTION_CLS = [t for t, m in C.TASKS.items()
               if m["dataset"].startswith("2_") and "v" in m["modalities"].split("|")
               and m["task_type"] == "classification"]
SEGMENTS = [("MH-ACC", C.CORE, C.ACC, 1), ("MH-F1", C.CORE, C.F1, 1),
            ("MH-AUC", C.CORE, C.AUC, 100), ("Emo-ACC", EMOTION_CLS, C.ACC, 1),
            ("Emo-F1", EMOTION_CLS, C.F1, 1), ("Emo-AUC", EMOTION_CLS, C.AUC, 100)]


def main():
    cv = C.Canvas(1058, 972, width_mm=88)
    ax = cv.ax(118, 12, 1052, 745)
    # Each of the 6 metrics contributes 1/6 to the 0-100 macro-averaged overall score
    stack = np.array([[C.group_mean(m, tasks, i) * k / len(SEGMENTS) for _, tasks, i, k in SEGMENTS]
                      for m in C.MODELS])
    lo, hi, step = 0.0, 80.0, 20.0
    for i, row in enumerate(stack):
        if not np.isfinite(row).all():
            continue                                           # unfinished baseline -> empty slot
        base = lo
        for j, v in enumerate(row):
            ax.bar(i, v, 0.78, bottom=base, color=C.STACK_COLORS[j], ec="#222222", lw=0.65, zorder=2)
            base += v
    ax.set(xlim=(-0.6, len(C.MODELS) - 0.4), ylim=(lo, hi))
    ax.set_ylabel("Overall performance (%)", fontsize=8.0, labelpad=4)
    ax.set_yticks(np.arange(lo, hi + 1e-9, step))
    ax.tick_params(axis="y", labelsize=7.3, length=4.5, width=0.65)
    ax.tick_params(axis="x", length=4.5, width=0.65)
    ax.set_xticks(range(len(C.MODELS)), [C.short(m) for m in C.MODELS], rotation=45,
                  ha="right", rotation_mode="anchor", fontsize=7.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="#222222", lw=0.65) for c in C.STACK_COLORS]
    cv.fig.legend(handles, [s[0] for s in SEGMENTS], ncol=6, loc="center",
                  bbox_to_anchor=(0.502, 1 - 952 / 972), handlelength=1.0, handleheight=1.0,
                  handletextpad=0.35, columnspacing=0.82, fontsize=6.3,
                  handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)})
    cv.save("fig4")


if __name__ == "__main__":
    main()
