"""Fig. 3 (Full) - 5 Emotion + 3 Clinical Outcomes (16 models, unified Y-axis), 3x6 t-SNE & Clinical ROC."""
import numpy as np
from matplotlib.patches import Rectangle

import common as C

PANEL_B = [("CREMA-D", "CREMA-D-emotion"), ("EmotionTalk", "EmotionTalk-emotion"),
           ("MER2023", "MER2023-emotion"), ("RAVDESS", "RAVDESS-emotion"),
           ("IEMOCAP", "IEMOCAP-emotion")]
PANEL_C = [("RESULT Total", "RESULT-total"), ("RESULT Depr.", "RESULT-Depression"),
           ("RESULT Anx.", "RESULT-Anxiety")]


def grouped_bars(cv, rect, hdr_y, tasks, ylim, ylabel=True):
    """Grouped bar panel with MARS gray ↑gain header strip (vs V-JEPA 2) & dashed separators."""
    x0, y0, x1, y1 = rect
    ax = cv.ax(x0, y0, x1, y1)
    n_m, n_t = len(C.MODELS_FULL), len(tasks)
    lo, hi, step = ylim
    gap = 2.0
    stride = n_m + gap
    n_test = C.test_sizes()

    centers = []
    for g, (label, task) in enumerate(tasks):
        xs = g * stride + np.arange(n_m)
        vals = [C.value(m, task, C.ACC) for m in C.MODELS_FULL]
        C.bar_values(ax, xs, C.MODELS_FULL, vals, lo, hi, fmt="{:.2f}", width=1.0,
                     size=3.2, ec="auto", lw=0.35, palette=C.FULL_COLOR)
        centers.append(xs.mean())
        if g > 0:
            ax.axvline(g * stride - 0.5 - gap / 2, color="#888888", ls=(0, (3, 3)), lw=0.6, zorder=1)
        cell_w = (x1 - x0) / n_t
        cx0, cx1 = x0 + g * cell_w, x0 + (g + 1) * cell_w
        cv.px.add_patch(Rectangle((cx0, hdr_y), cell_w, y0 - hdr_y, fc=C.GRAY["light"],
                                  ec="#222222", lw=0.65, zorder=2))
        gain = vals[-1] - C.value("V-JEPA 2", task, C.ACC)
        arrow = "↑" if gain >= 0 else "↓"
        cv.text((cx0 + cx1) / 2, (hdr_y + y0) / 2, f"{arrow}{abs(gain):.2f}",
                fontsize=6.2, color="#1A1A1A", zorder=3)

    ax.set(xlim=(-0.5 - gap / 2, n_t * stride - 0.5 - gap / 2), xticks=centers)
    ax.set_xticklabels([f"{lbl}\n($n$ = {n_test[t]:,})" for lbl, t in tasks], fontsize=5.8)
    ax.tick_params(axis="x", length=0, pad=3.5)
    ax.tick_params(axis="y", labelsize=5.7)
    C.style_yaxis(ax, lo, hi, step, spines=())
    if ylabel:
        ax.set_ylabel("ACC (%)", fontsize=6.4, labelpad=3.5)


def main():
    # Slightly taller canvas (2064 x 2920) to fit 2x8 legend + 3x6 t-SNE grid + 3 clinical ROC curves
    cv = C.Canvas(2064, 2920, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 520), ("c", 1272, 520), ("d", 2, 1335), ("e", 2, 2230)]:
        cv.label(ch, x, y)

    # a: multimodal fusion schematic placeholder
    cv.placeholder(180, 18, 1880, 495, "Audio-visual fusion & clinical screening head\n(schematic placeholder)", r=14)

    # b (5 emotion) & c (3 clinical outcomes): UNIFIED 40-95% step-5 Y-axis across both panels!
    grouped_bars(cv, (98, 592, 1245, 1120), 546, PANEL_B, (40, 95, 5), ylabel=True)
    grouped_bars(cv, (1358, 592, 2050, 1120), 546, PANEL_C, (40, 95, 5), ylabel=True)

    # 2 x 8 shared legend spanning full width
    C.centered_legend(cv, 1045, 1236, C.MODELS_FULL, [8, 8], hollow=False, size=5.25, dy=40,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.25, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS)

    # d: 3 x 6 t-SNE grid (16 models + 2-column clinical severity legend placeholder)
    col_w, gap_x = 312, 22
    row_h, gap_y = 224, 54
    for i, m in enumerate(C.MODELS_FULL):
        r, c = divmod(i, 6)
        x0 = 56 + c * (col_w + gap_x)
        y0 = 1396 + r * (row_h + gap_y)
        cv.text(x0 + col_w / 2, y0 - 16, C.short(m, C.FULL_ALIAS), fontsize=5.6)
        cv.placeholder(x0, y0, x0 + col_w, y0 + row_h, "Clinical t-SNE\n(pending)", r=4)
    lx0, ly0 = 56 + 4 * (col_w + gap_x), 1396 + 2 * (row_h + gap_y)
    cv.placeholder(lx0, ly0, lx0 + 2 * col_w + gap_x, ly0 + row_h,
                   "Clinical severity class legend\n(MINI / RESULT stages — pending)", r=4)

    # e: 3 clinical binary screening ROC placeholders
    roc_boxes = [(101, 2266, 650, 2796, "RESULT Depression"),
                 (807, 2266, 1357, 2796, "RESULT Anxiety"),
                 (1494, 2266, 2043, 2796, "DSM Suicidal Ideation")]
    for x0, y0, x1, y1, title in roc_boxes:
        cv.placeholder(x0, y0, x1, y1, f"{title}\n(ROC & AUC 95% CI pending)", r=8)
        cv.text((x0 + x1) / 2, y1 + 42, f"{title} (Clinical)", fontsize=6.0)

    cv.save("fig3_full")


if __name__ == "__main__":
    main()
