"""Fig. 3 - Multimodal emotion classification benchmarks (reference: MARS Fig. 3)."""
import numpy as np
from matplotlib.patches import Rectangle

import common as C

PANEL_B = [("CREMA-D", "CREMA-D-emotion"), ("EmotionTalk", "EmotionTalk-emotion"),
           ("MER2023", "MER2023-emotion"), ("RAVDESS", "RAVDESS-emotion")]
PANEL_C = [("IEMOCAP", "IEMOCAP-emotion"), ("MER242526", "MER242526-emotion")]


def grouped_bars(cv, rect, hdr_y, tasks, ylim, ylabel=True):
    """Grouped bar panel with the reference's gray ↑gain header strip and dashed separators."""
    x0, y0, x1, y1 = rect
    ax = cv.ax(x0, y0, x1, y1)
    n_m, n_t = len(C.MODELS), len(tasks)
    lo, hi, step = ylim
    gap = 1.6                                           # blank slot width between task groups
    stride = n_m + gap
    n_test = C.test_sizes()

    centers = []
    for g, (label, task) in enumerate(tasks):
        xs = g * stride + np.arange(n_m)
        vals = [C.value(m, task, C.ACC) for m in C.MODELS]
        C.bar_values(ax, xs, C.MODELS, vals, lo, hi, fmt="{:.2f}", width=1.0,
                     size=4.9, ec="auto", lw=0.45)
        centers.append(xs.mean())
        if g > 0:
            ax.axvline(g * stride - 0.5 - gap / 2, color="#888888", ls=(0, (3, 3)), lw=0.6, zorder=1)
        # gray header strip cell showing FaVoR gain over the direct backbone baseline (V-JEPA 2)
        cell_w = (x1 - x0) / n_t
        cx0, cx1 = x0 + g * cell_w, x0 + (g + 1) * cell_w
        cv.px.add_patch(Rectangle((cx0, hdr_y), cell_w, y0 - hdr_y, fc=C.GRAY["light"],
                                  ec="#222222", lw=0.65, zorder=2))
        gain = vals[-1] - C.value("V-JEPA 2", task, C.ACC)
        arrow = "↑" if gain >= 0 else "↓"
        cv.text((cx0 + cx1) / 2, (hdr_y + y0) / 2, f"{arrow}{abs(gain):.2f}",
                fontsize=6.6, color="#1A1A1A", zorder=3)

    ax.set(xlim=(-0.5 - gap / 2, n_t * stride - 0.5 - gap / 2), xticks=centers)
    ax.set_xticklabels([f"{lbl}\n($n$ = {n_test[t]:,})" for lbl, t in tasks], fontsize=6.2)
    ax.tick_params(axis="x", length=0, pad=4.0)
    ax.tick_params(axis="y", labelsize=5.9)
    C.style_yaxis(ax, lo, hi, step, spines=())
    if ylabel:
        ax.set_ylabel("ACC (%)", fontsize=6.6, labelpad=3.5)


def main():
    cv = C.Canvas(2064, 2703, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 535), ("c", 1306, 535), ("d", 2, 1326), ("e", 2, 2002)]:
        cv.label(ch, x, y)

    # a: multimodal fusion schematic placeholder
    cv.placeholder(180, 18, 1880, 515, "Audio-visual fusion architecture\n(schematic placeholder)", r=14)

    # b & c: step-5 dense Y-axes matching MARS Fig. 3b & 3c rhythm
    grouped_bars(cv, (118, 606, 1210, 1140), 560, PANEL_B, (45, 95, 5), ylabel=True)
    grouped_bars(cv, (1407, 608, 2044, 1141), 562, PANEL_C, (25, 70, 5), ylabel=True)

    C.legend(cv.fig, C.MODELS, hollow=False, ncol=11, size=5.75, loc="center",
             bbox_to_anchor=(0.51, 1 - 1262 / 2703), handlelength=1.1, handleheight=1.1,
             columnspacing=1.25, handletextpad=0.4)

    # d: 2 x 6 t-SNE embedding placeholders (11 models + class legend)
    col_w, gap_x = 312, 22
    row_h, gap_y = 248, 56
    for i, m in enumerate(C.MODELS):
        r, c = divmod(i, 6)
        x0 = 56 + c * (col_w + gap_x)
        y0 = 1388 + r * (row_h + gap_y)
        cv.text(x0 + col_w / 2, y0 - 18, C.short(m), fontsize=5.8)
        cv.placeholder(x0, y0, x0 + col_w, y0 + row_h, "t-SNE\n(pending)", r=4)
    lx0, ly0 = 56 + 5 * (col_w + gap_x), 1388 + row_h + gap_y
    cv.placeholder(lx0, ly0, lx0 + col_w, ly0 + row_h, "Class legend\n(pending)", r=4)

    # e: 3 ROC curve placeholders
    roc_boxes = [(101, 2032, 650, 2566, "CREMA-D (ROC pending)"),
                 (807, 2031, 1357, 2566, "MER2023 (ROC pending)"),
                 (1494, 2033, 2043, 2566, "RAVDESS (ROC pending)")]
    for x0, y0, x1, y1, title in roc_boxes:
        cv.placeholder(x0, y0, x1, y1, f"{title}\n(per-sample predictions pending)", r=8)
        cv.text((x0 + x1) / 2, y1 + 42, title.split(" (")[0], fontsize=5.8)

    cv.save("fig3")


if __name__ == "__main__":
    main()
