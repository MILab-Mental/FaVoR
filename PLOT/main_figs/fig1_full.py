"""Fig. 1 (Full) - Compact single-page aspect (H/W=1.21): 30 datasets, 46-task Sankey & 10-axis x 16-model radar."""
from collections import Counter, defaultdict

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

import common as C
import fig1 as F1
import schematics as S

SANKEY_COL = {"Mental Core": "#EC968F", "AV Public": "#7EB0C7", "Audio-only": "#F9D17A"}
SANKEY_NODE = {"Mental Core": "#F5C4C0", "AV Public": "#BBD4E0", "Audio-only": "#FCE4AE"}


def draw_panel_a_compact(cv):
    """Compact top banner cards (y: 16..675) so full figure fits 1 A4 page at 100% textwidth."""
    cv.gradient_rounded(18, 18, 774, 675, "#F5DAD9", "#E6E4F5", ec="#D5C8D8",
                        r=32, lw=0.6, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1258, 18, 1879, 675, "#F6CFCD", "#F4E4E3", ec="#DFC2C0",
                        r=32, lw=0.6, ls=(0, (4, 3)), z=-4)
    rng = np.random.default_rng(7)
    for col_i, x in enumerate(range(792, 1080, 42)):
        for y in range(90 + col_i * 16, 610 - col_i * 16, 40):
            if rng.random() < 0.62 - col_i * 0.05:
                s = float(rng.integers(22, 32))
                a = max(0.25, 0.82 - col_i * 0.08)
                cv.px.add_patch(Rectangle((x + rng.integers(-5, 5), y + rng.integers(-5, 5)),
                                          s, s, fc="#F0C7C2", ec="none", alpha=a, zorder=-3))
    cv.px.add_patch(Circle((1185, 346), 130, fc="white", ec="#F0D8D6", lw=5.5, zorder=-2))
    cv.px.add_patch(Circle((1185, 346), 114, fc="#F5E4E3", ec="none", zorder=-1))
    cv.text(1185, 346, "FaVoR", fontsize=9.5, weight="bold", color="#2B2B2B", zorder=1)
    note = dict(color="#7A6D75", style="italic", fontsize=6.8, linespacing=1.4)
    cv.text(396, 346, "Multimodal face & speech corpus\n(illustration placeholder)", **note)
    cv.text(1570, 346, "Affective & clinical downstream tasks\n(illustration placeholder)", **note)


def draw_panel_b_compact(cv):
    """Circular polar bar chart shifted up to y: 710..1580."""
    datasets = sorted(C.all_datasets(), key=lambda r: -r[2])
    n = len(datasets)
    ax = cv.ax(-18, 710, 725, 1580, projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.axis("off")

    counts = np.array([r[2] for r in datasets], float)
    logc = np.log10(counts)
    heights = 0.25 + 0.30 * (logc - logc.min()) / (logc.max() - logc.min())
    r_inner = 0.56
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.radians(5)
    width = 2 * np.pi / n * 0.88

    for i, (dom, name, cnt) in enumerate(datasets):
        th, h = theta[i], heights[i]
        ax.bar(th, h, width=width, bottom=r_inner, color=F1.POLAR_CMAP(i / max(n - 1, 1)),
               ec="white", lw=0.7, zorder=2)
        deg = (-np.degrees(th)) % 360
        flip = 90 < deg < 270
        rot = deg - 180 if flip else deg
        ha_out, ha_in = ("right", "left") if flip else ("left", "right")
        lbl_cnt = f"{cnt/1e6:.2f}M" if cnt >= 1e6 else (f"{cnt/1e3:.1f}k" if cnt >= 1e4 else f"{cnt:,}")
        ax.text(th, r_inner + h - 0.03, lbl_cnt, rotation=rot, rotation_mode="anchor",
                ha=ha_in, va="center", fontsize=5.1, color="#1A1A1A", zorder=4)
        ax.text(th, r_inner + h + 0.04, name, rotation=rot, rotation_mode="anchor",
                ha=ha_out, va="center", fontsize=5.3, color="#1A1A1A", zorder=4)
        ax.text(th, r_inner - 0.035, dom.replace("Mental health", "Mental"),
                rotation=rot, rotation_mode="anchor", ha=ha_in, va="center",
                fontsize=4.3, color=F1.DOM_COLOR[dom], zorder=4)

    ang = np.linspace(0, 2 * np.pi, 180)
    ax.plot(ang, np.full_like(ang, r_inner), color="#444444", lw=0.55, zorder=3)
    ax.set_ylim(0, 1.54)


def draw_panel_c_compact(cv):
    """Actual FaVoR participant-level zero-leakage split & evaluation protocol (x: 735..1118, y: 710..1122)."""
    glow = [(960, 685), (1145, 1580), (650, 1580)]
    cv.px.add_patch(PathPatch(MplPath(glow + [glow[0]]), fc="#F9EDED", ec="none", alpha=0.65, zorder=-6))
    # Keep x1 <= 1118 so label 'e' at x=1132 has clean breathing room!
    ax = cv.box(735, 710, 1118, 1122)
    W = 383
    ax.add_patch(PathPatch(MplPath([(4, 4), (W - 4, 4), (W - 4, 408), (4, 408), (4, 4)]),
                           fc="white", ec="#DFD3D7", lw=0.75, alpha=0.92, zorder=0))
    ax.text(W / 2, 22, "Zero-Leakage Data Protocol", ha="center", va="center",
            fontsize=5.3, weight="bold", color="#1F2937", zorder=3)

    # Top row: 3 source pools with subject-disjoint splits (generous spacing, concise text)
    # 1) General (9)
    ax.add_patch(Rectangle((12, 42), 96, 54, fc="#D9EFE2", ec="#3A8057", lw=0.9, zorder=3))
    ax.text(60, 60, "General (9)", ha="center", va="center", fontsize=4.2, weight="bold", color="#235739", zorder=4)
    ax.text(60, 81, "Unlabeled", ha="center", va="center", fontsize=3.7, color="#3A8057", zorder=4)

    # 2) Public (20): Train | Test
    ax.add_patch(Rectangle((118, 42), 68, 54, fc="#D7ECFA", ec="#2B6B94", lw=0.9, zorder=3))
    ax.text(152, 60, "Public", ha="center", va="center", fontsize=4.15, weight="bold", color="#1E4E6E", zorder=4)
    ax.text(152, 81, "Train", ha="center", va="center", fontsize=3.7, color="#2B6B94", zorder=4)
    ax.add_patch(Rectangle((186, 42), 54, 54, fc="#9CCCEB", ec="#2B6B94", lw=0.9, zorder=3))
    ax.text(213, 60, "Public", ha="center", va="center", fontsize=4.15, weight="bold", color="#1E4E6E", zorder=4)
    ax.text(213, 81, "Test", ha="center", va="center", fontsize=3.7, color="#1E4E6E", zorder=4)

    # 3) Clinical (N=1,208): Train | Test
    ax.add_patch(Rectangle((250, 42), 66, 54, fc="#FCE0DD", ec="#C9564E", lw=0.9, zorder=3))
    ax.text(283, 60, "Clinical", ha="center", va="center", fontsize=4.15, weight="bold", color="#8F2E28", zorder=4)
    ax.text(283, 81, "Train", ha="center", va="center", fontsize=3.7, color="#B04139", zorder=4)
    ax.add_patch(Rectangle((316, 42), 55, 54, fc="#F2A8A1", ec="#C9564E", lw=0.9, zorder=3))
    ax.text(343.5, 60, "Clinical", ha="center", va="center", fontsize=4.15, weight="bold", color="#8F2E28", zorder=4)
    ax.text(343.5, 81, "Test", ha="center", va="center", fontsize=3.7, color="#8F2E28", zorder=4)

    # Non-crossing flow ribbons into Pretrain / Fine-tune / Test
    ribbons = [
        ([(12, 96), (108, 96), (112, 174), (12, 174)], "#B8E3C9", 0.65),
        ([(118, 96), (150, 96), (112, 174), (66, 174)], "#BDE0F5", 0.55),
        ([(250, 96), (278, 96), (112, 174), (88, 174)], "#F8CCC7", 0.48),
        ([(150, 96), (186, 96), (192, 174), (132, 174)], "#A8D4F0", 0.72),
        ([(278, 96), (316, 96), (248, 174), (192, 174)], "#F5B8B2", 0.72),
        ([(186, 96), (240, 96), (322, 174), (272, 174)], "#8BBEE2", 0.78),
        ([(316, 96), (371, 96), (371, 174), (322, 174)], "#EC968F", 0.78),
    ]
    for pts, col, alpha in ribbons:
        ax.add_patch(PathPatch(MplPath(pts + [pts[0]]), fc=col, ec="none", alpha=alpha, zorder=1))

    # Zero-leakage pill badge centered neatly inside card above Test flows
    ax.add_patch(Rectangle((162, 124), 208, 25, fc="#FFF9E6", ec="#D9A836", lw=0.75, zorder=4))
    ax.text(266.0, 136.5, "Zero-Val-Exposure (Test excluded)", ha="center", va="center",
            fontsize=3.55, weight="bold", color="#7D5808", zorder=5)

    # Middle row: 3 crisp stage boxes with generous horizontal padding
    F1._hgrad_box(ax, 12, 174, 102, 62, ["#D9EFE2", "#E6F4EC"], r=8)
    ax.text(63, 196, "Pretrain", ha="center", va="center", fontsize=4.8, weight="bold", color="#1F2937", zorder=4)
    ax.text(63, 218, "PG-AVJEPA", ha="center", va="center", fontsize=3.75, color="#3A6048", zorder=4)

    F1._hgrad_box(ax, 132, 174, 118, 62, ["#D7ECFA", "#F5ECEE", "#FCE0DD"], r=8)
    ax.text(191, 196, "Fine-tune", ha="center", va="center", fontsize=4.8, weight="bold", color="#1F2937", zorder=4)
    ax.text(191, 218, "Linear / MIL-8", ha="center", va="center", fontsize=3.75, color="#4A5568", zorder=4)

    F1._hgrad_box(ax, 270, 174, 101, 62, ["#A8D4F0", "#F2A8A1"], r=8)
    ax.text(320.5, 196, "Evaluation", ha="center", va="center", fontsize=4.7, weight="bold", color="#1F2937", zorder=4)
    ax.text(320.5, 218, "28 core tasks", ha="center", va="center", fontsize=3.75, color="#4A2B2B", zorder=4)

    for xa, xb in [(115, 131), (251, 269)]:
        ax.annotate("", xy=(xb, 205), xytext=(xa, 205),
                    arrowprops=dict(arrowstyle="->", color="#1C2F4E", lw=1.15, mutation_scale=7), zorder=5)

    # Bottom row: 3 Evaluation cohorts (exact FaVoR design, zero overflow)
    eval_boxes = [
        (12, 125, "#FCE0DD", "#C9564E", "Internal Clinical", "13 tasks\nN=1,208\nPatient-split"),
        (134, 249, "#D7ECFA", "#2B6B94", "Public (15 tasks)", "7 corpora\nSpeaker-split\nEmotion & MH"),
        (258, 371, "#F3F0FA", "#7C64B8", "External (TBD)", "3 centers\nProspective\nLocked model"),
    ]
    for bx0, bx1, fc, ec, title, desc in eval_boxes:
        ls = (0, (3, 2)) if "External" in title else "-"
        ax.add_patch(Rectangle((bx0, 294), bx1 - bx0, 100, fc=fc, ec=ec, lw=0.85, ls=ls, zorder=3))
        ax.text((bx0 + bx1) / 2, 314, title, ha="center", va="center", fontsize=4.15, weight="bold", color="#1F2937", zorder=4)
        ax.text((bx0 + bx1) / 2, 358, desc, ha="center", va="center", fontsize=3.75, color="#444444", linespacing=1.35, zorder=4)
        ax.annotate("", xy=((bx0 + bx1) / 2, 292), xytext=(320.5, 238),
                    arrowprops=dict(arrowstyle="->", color=ec, lw=0.9, ls=ls, mutation_scale=6.5), zorder=2)


def draw_panel_e_compact(cv):
    """Multi-scale pretraining corpus donuts (y: 740..1580; no unrun Parameters scaling circles)."""
    bg_pts = [(1150, 745), (1895, 745), (1780, 1580), (1250, 1580)]
    cv.px.add_patch(PathPatch(MplPath(bg_pts + [bg_pts[0]]), fc="#FCEFE8", ec="none", alpha=0.72, zorder=-5))
    cv.text(1520, 735, "Multi-Domain Pretraining Corpora", fontsize=6.6, weight="bold")
    down = [(dom, name, n) for dom, name, n in C.all_datasets() if dom != "General"]
    vid = C.pretrain_sources("Video")
    aud = C.pretrain_sources("Audio")
    for (cx, cy, rad, ang0, sub_lbl), rows in [
        ((1360, 965, 98, 85.0, "Downstream Corpora"), down),
        ((1695, 965, 98, 75.0, "Video / AV Pretraining"), vid),
        ((1525, 1345, 118, 110.0, "Speech / Audio Pretraining"), aud),
    ]:
        dom_c = defaultdict(int)
        src_c = []
        for dom, name, cnt in sorted(rows, key=lambda r: -r[2]):
            dom_c[dom] += cnt
            src_c.append((name, cnt))
        F1.draw_nested_donut(cv, cx, cy, rad, src_c, dict(dom_c), sum(dom_c.values()), start_ang=ang0)
        cv.text(cx, cy + rad + 52, sub_lbl, fontsize=5.1, weight="bold", color="#3A3A3A", zorder=5)


def draw_panel_f_full(cv):
    """4-column Sankey covering 46 tasks with strict front-to-back group color continuity (y: 1650..2265)."""
    records = F1.benchmark_sankey_records()
    col_x = [(32, 55), (334, 349), (621, 640), (912, 938)]
    y_top, y_bot = 1650, 2265
    total = len(records)

    grp_order = ["Mental Core", "AV Public", "Audio-only"]
    dom_order = ["Clinical", "Emotion", "Public mental"]
    nodes = []
    for c in range(4):
        counts = Counter(r[c] for r in records)
        dom_grp = {k: Counter(r[3] for r in records if r[c] == k).most_common(1)[0][0] for k in counts}
        if c == 2:
            ordered = [k for k in dom_order if k in counts]
        else:
            ordered = sorted(counts.keys(), key=lambda k: (grp_order.index(dom_grp[k]), -counts[k], k))
        gap = 2.8 if len(ordered) > 12 else (6.5 if len(ordered) > 5 else 11.0)
        avail = (y_bot - y_top) - gap * (len(ordered) - 1)
        y = y_top
        pos = {}
        for k in ordered:
            h = avail * counts[k] / total
            # Track per-group sub-bands inside every node so ribbons never change vertical color order
            grp_cnts = Counter(r[3] for r in records if r[c] == k)
            out_off, in_off = {}, {}
            gy = y
            for g in grp_order:
                if grp_cnts[g]:
                    out_off[g] = gy
                    in_off[g] = gy
                    gy += h * grp_cnts[g] / counts[k]
            pos[k] = [y, y + h, counts[k], dom_grp[k], out_off, in_off, grp_cnts]
            y += h + gap
        nodes.append(pos)

    for c in range(3):
        x_l, x_r = col_x[c][1], col_x[c + 1][0]
        xm = (x_l + x_r) / 2
        flows = Counter((r[c], r[c + 1], r[3]) for r in records)
        for (src, dst, grp), cnt in sorted(
            flows.items(),
            key=lambda kv: (grp_order.index(kv[0][2]), nodes[c][kv[0][0]][0], nodes[c + 1][kv[0][1]][0]),
        ):
            sn, dn = nodes[c][src], nodes[c + 1][dst]
            hs = (sn[1] - sn[0]) * cnt / sn[2]
            hd = (dn[1] - dn[0]) * cnt / dn[2]
            sy0, sy1 = sn[4][grp], sn[4][grp] + hs
            dy0, dy1 = dn[5][grp], dn[5][grp] + hd
            sn[4][grp] += hs
            dn[5][grp] += hd
            verts = [(x_l, sy0), (xm, sy0), (xm, dy0), (x_r, dy0),
                     (x_r, dy1), (xm, dy1), (xm, sy1), (x_l, sy1), (x_l, sy0)]
            codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                     MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
            cv.px.add_patch(PathPatch(MplPath(verts, codes), fc=SANKEY_COL[grp],
                                      ec="none", alpha=0.76, zorder=1))

    # Draw every node with color-proportional stacked sub-bands so node color == incoming & outgoing ribbon color!
    for c, (x0, x1) in enumerate(col_x):
        for name, (ny0, ny1, cnt, grp, _, _, grp_cnts) in nodes[c].items():
            gy = ny0
            for g in grp_order:
                if grp_cnts[g]:
                    gh = (ny1 - ny0) * grp_cnts[g] / cnt
                    cv.px.add_patch(Rectangle((x0, gy), x1 - x0, gh, fc=SANKEY_NODE[g], ec="none", zorder=2.8))
                    gy += gh
            cv.px.add_patch(Rectangle((x0, ny0), x1 - x0, ny1 - ny0, fc="none", ec="#333333", lw=0.5, zorder=3.2))
            ym = (ny0 + ny1) / 2
            if c == 0:
                fs_c0 = 3.55 if (ny1 - ny0) < 16 else 4.0
                cv.text(x1 - 3, ym, str(cnt), ha="right", fontsize=3.55 if (ny1 - ny0) < 16 else 3.8, zorder=4)
                cv.text(x1 + 5, ym, name, ha="left", fontsize=fs_c0, zorder=4)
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
        cv.text((x0 + x1) / 2, 2292, title, fontsize=6.0)


def draw_panel_g_full(cv):
    """10-axis mental-health-first benchmark radar across 16 models (y: 1612..2168)."""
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
    ax = cv.ax(1015, 1612, 1865, 2158)
    C.radar(ax, [lbl for lbl, *_ in categories], series, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt="{:.1f}", tick_size=3.8, label_size=5.2,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR)
    C.centered_legend(cv, 1445, 2208, C.MODELS_FULL, [4, 4, 4, 4], hollow=True, size=4.85, dy=28,
                      columnspacing=0.95, handletextpad=0.35, palette=C.FULL_COLOR, alias=C.FULL_ALIAS)


def main():
    cv = C.Canvas(1899, 2320, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 695), ("c", 720, 695), ("d", 720, 1140),
                     ("e", 1132, 695), ("f", 2, 1610), ("g", 1000, 1610)]:
        cv.label(ch, x, y)

    S.draw_fig1_panel_a(cv)
    draw_panel_b_compact(cv)
    draw_panel_c_compact(cv)
    S.draw_fig1_panel_d(cv)
    draw_panel_e_compact(cv)
    draw_panel_f_full(cv)
    draw_panel_g_full(cv)
    cv.save("fig1_full")


if __name__ == "__main__":
    main()
