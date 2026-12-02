"""Fig. 4 (Full) - 16-model stacked 0-100% overall performance (Audio, Video, AV/DA & FaVoR V/A/VA)."""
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
    # Wider aspect (1340 x 972, width_mm=112) so all 16 models & 45-deg labels breathe cleanly
    cv = C.Canvas(1340, 972, width_mm=112)
    ax = cv.ax(118, 14, 1332, 742)
    stack = np.array([[C.group_mean(m, tasks, i) * k / len(SEGMENTS) for _, tasks, i, k in SEGMENTS]
                      for m in C.MODELS_FULL])
    lo, hi, step = 0.0, 80.0, 20.0
    for i, row in enumerate(stack):
        if not np.isfinite(row).all():
            continue                                           # unfinished baseline -> empty slot
        base = lo
        for j, v in enumerate(row):
            ax.bar(i, v, 0.78, bottom=base, color=C.STACK_COLORS[j], ec="#222222", lw=0.65, zorder=2)
            base += v
    # Subtle vertical dashed dividers separating Audio | Video | AV | FaVoR families
    for sep in (4.5, 8.5, 12.5):
        ax.axvline(sep, color="#BBBBBB", ls=(0, (3, 3)), lw=0.65, zorder=1)

    ax.set(xlim=(-0.6, len(C.MODELS_FULL) - 0.4), ylim=(lo, hi))
    ax.set_ylabel("Overall performance (%)", fontsize=8.0, labelpad=4)
    ax.set_yticks(np.arange(lo, hi + 1e-9, step))
    ax.tick_params(axis="y", labelsize=7.3, length=4.5, width=0.65)
    ax.tick_params(axis="x", length=4.5, width=0.65)
    ax.set_xticks(range(len(C.MODELS_FULL)), [C.short(m, C.FULL_ALIAS) for m in C.MODELS_FULL],
                  rotation=45, ha="right", rotation_mode="anchor", fontsize=6.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="#222222", lw=0.65) for c in C.STACK_COLORS]
    cv.fig.legend(handles, [s[0] for s in SEGMENTS], ncol=6, loc="center",
                  bbox_to_anchor=(0.52, 1 - 952 / 972), handlelength=1.1, handleheight=1.1,
                  handletextpad=0.45, columnspacing=1.5, fontsize=6.8,
                  handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)})
    cv.save("fig4_full")


if __name__ == "__main__":
    main()
