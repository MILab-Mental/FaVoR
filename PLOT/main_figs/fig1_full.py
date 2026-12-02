"""Fig. 1 (Full) - 30 datasets, 46 primary benchmark tasks Sankey & 10-axis x 16-model overview radar."""
from collections import Counter

from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

import common as C
import fig1 as F1

SANKEY_COL = {"Mental Core": "#EC968F", "AV Emotion": "#7EB0C7", "Audio-only": "#F9D17A"}
SANKEY_NODE = {"Mental Core": "#F5C4C0", "AV Emotion": "#BBD4E0", "Audio-only": "#FCE4AE"}


def draw_panel_f_full(cv):
    """4-column Sankey covering the 46 primary benchmark tasks (Mental Core placed first)."""
    records = F1.benchmark_sankey_records()
    col_x = [(32, 55), (334, 349), (621, 640), (912, 938)]
    y_top, y_bot = 1975, 2635
    total = len(records)

    grp_order = ["Mental Core", "AV Emotion", "Audio-only"]
    nodes = []
    for c in range(4):
        counts = Counter(r[c] for r in records)
        dom_grp = {k: Counter(r[3] for r in records if r[c] == k).most_common(1)[0][0] for k in counts}
        ordered = sorted(counts.keys(), key=lambda k: (grp_order.index(dom_grp[k]), -counts[k], k))
        gap = 3.0 if len(ordered) > 12 else (7.0 if len(ordered) > 5 else 12.0)
        avail = (y_bot - y_top) - gap * (len(ordered) - 1)
        y = y_top
        pos = {}
        for k in ordered:
            h = avail * counts[k] / total
            pos[k] = [y, y + h, counts[k], dom_grp[k], y, y]
            y += h + gap
        nodes.append(pos)

    for c in range(3):
        x_l, x_r = col_x[c][1], col_x[c + 1][0]
        xm = (x_l + x_r) / 2
        flows = Counter((r[c], r[c + 1], r[3]) for r in records)
        for (src, dst, grp), cnt in sorted(flows.items(),
                                           key=lambda kv: (nodes[c][kv[0][0]][0], nodes[c + 1][kv[0][1]][0])):
            sn, dn = nodes[c][src], nodes[c + 1][dst]
            hs = (sn[1] - sn[0]) * cnt / sn[2]
            hd = (dn[1] - dn[0]) * cnt / dn[2]
            sy0, sy1 = sn[4], sn[4] + hs
            dy0, dy1 = dn[5], dn[5] + hd
            sn[4] += hs
            dn[5] += hd
            verts = [(x_l, sy0), (xm, sy0), (xm, dy0), (x_r, dy0),
                     (x_r, dy1), (xm, dy1), (xm, sy1), (x_l, sy1), (x_l, sy0)]
            codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                     MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
            cv.px.add_patch(PathPatch(MplPath(verts, codes), fc=SANKEY_COL[grp],
                                      ec="none", alpha=0.76, zorder=1))

    for c, (x0, x1) in enumerate(col_x):
        for name, (ny0, ny1, cnt, grp, _, _) in nodes[c].items():
            fc = SANKEY_NODE[grp] if c in (0, 3) else "#E6E6E6"
            cv.px.add_patch(Rectangle((x0, ny0), x1 - x0, ny1 - ny0, fc=fc, ec="#333333", lw=0.5, zorder=3))
            ym = (ny0 + ny1) / 2
            if c == 0:
                cv.text(x1 - 3, ym, str(cnt), ha="right", fontsize=3.8, zorder=4)
                cv.text(x1 + 5, ym, name, ha="left", fontsize=4.1, zorder=4)
            elif c == 1:
                cv.text((x0 + x1) / 2, ym, str(cnt), fontsize=4.2, zorder=4)
                cv.text(x1 + 5, ym, name, ha="left", fontsize=4.4, zorder=4)
            elif c == 2:
                cv.text(x0 - 5, ym, name, ha="right", fontsize=4.5, zorder=4)
                cv.text((x0 + x1) / 2, ym, str(cnt), fontsize=4.2, zorder=4)
            else:
                cv.text(x0 - 5, ym, name, ha="right", fontsize=4.6, zorder=4)
                cv.text((x0 + x1) / 2, ym, str(cnt), fontsize=4.5, zorder=4)

    for (x0, x1), title in zip(col_x, ["Dataset", "Task", "Domain", "Group"]):
        cv.text((x0 + x1) / 2, 2666, title, fontsize=6.0)


def draw_panel_g_full(cv):
    """10-axis mental-health-first benchmark radar across 16 models (6 mental core + 4 emotion)."""
    categories = [
        ("DSM\nSuicidal", ["DSM-SuicidalIdeation"], C.ACC, 1),
        ("DSM\nSleep", ["DSM-SleepProblems"], C.ACC, 1),
        ("SCL-90\nOverall", ["SCL-Overall"], C.ACC, 1),
        ("DSM×SCL\nDepr.", ["DSMxSCL-Depression"], C.ACC, 1),
        ("DSM×SCL\nAnx.", ["DSMxSCL-Anxiety"], C.ACC, 1),
        ("Clinical\nOutcomes", ["MINI", "RESULT-total", "RESULT-Depression", "RESULT-Anxiety"], C.ACC, 1),
        ("Emotion\nCls.", ["CREMA-D-emotion", "EmotionTalk-emotion", "IEMOCAP-emotion",
                           "MER2023-emotion", "MER242526-emotion", "RAVDESS-emotion"], C.ACC, 1),
        ("Open-set\nRec.", ["MER242526-26openset"], C.F1, 1),
        ("Intensity\nReg.", ["CREMA-D-intensity", "MER2023-pos-intensity",
                             "MER242526-pos-intensity"], C.R2, 100),
        ("Valence &\nArousal", ["IEMOCAP-valence", "IEMOCAP-activation",
                                "IEMOCAP-dominance"], C.R2, 100),
    ]
    series = {m: [C.group_mean(m, tasks, idx) * scale for _, tasks, idx, scale in categories]
              for m in C.MODELS_FULL}
    ax = cv.ax(1015, 1930, 1865, 2510)
    C.radar(ax, [lbl for lbl, *_ in categories], series, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt="{:.1f}", tick_size=3.8, label_size=5.2,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR)
    C.centered_legend(cv, 1445, 2566, C.MODELS_FULL, [4, 4, 4, 4], hollow=True, size=4.85, dy=31,
                      columnspacing=0.95, handletextpad=0.35, palette=C.FULL_COLOR, alias=C.FULL_ALIAS)


def main():
    cv = C.Canvas(1899, 2689, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 1005), ("c", 720, 1005), ("d", 720, 1465),
                     ("e", 1132, 1005), ("f", 2, 1930), ("g", 1000, 1930)]:
        cv.label(ch, x, y)

    F1.draw_panel_a(cv)
    F1.draw_panel_b(cv)
    F1.draw_panel_c(cv)
    cv.placeholder(740, 1505, 1170, 1895, "Self-supervised pretraining\n(schematic placeholder)", r=14)
    F1.draw_panel_e(cv)
    draw_panel_f_full(cv)
    draw_panel_g_full(cv)
    cv.save("fig1_full")


if __name__ == "__main__":
    main()
