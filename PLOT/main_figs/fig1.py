"""Fig. 1 - FaVoR dataset overview, scalable pretraining & benchmark summary (reference: MARS Fig. 1)."""
from collections import Counter, defaultdict

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle, Wedge
from matplotlib.path import Path as MplPath

import common as C

# Exact pastel palettes sampled from MARS Fig. 1
POLAR_CMAP = LinearSegmentedColormap.from_list(
    "mars_polar", ["#9CD7D8", "#B6DCA6", "#C3DD79", "#F9F8BE", "#FAE5C6", "#F2B6AE", "#E799A1", "#DFCEE4"])
DOM_COLOR = {"General": "#5C9EC4", "Emotion": "#72C27B", "Mental health": "#E77A77"}
RING_PALETTE = ["#B8BCE0", "#F6C971", "#F2A766", "#DF6B72", "#34B368",
                "#A6D86E", "#7B4F9E", "#6CC5B0", "#959BA5"]
SANKEY_COL = {"AV Public": "#7EB0C7", "Mental Core": "#EC968F", "Audio-only": "#F9D17A"}
SANKEY_NODE = {"AV Public": "#BBD4E0", "Mental Core": "#F5C4C0", "Audio-only": "#FCE4AE"}
SHORT_SRC = {"Private Clinical": "Clinical", "ESD-Chinese": "ESD-ZH", "EmotionTalk": "EmoTalk",
             "MER242526": "MER24+", "MAGICDATA": "MagicData", "Androids-Corpus": "Androids"}


def draw_panel_a(cv):
    """Top gradient cards, mosaic bridge & center FaVoR medallion (illustrations pending)."""
    cv.gradient_rounded(18, 22, 774, 985, "#F5DAD9", "#E6E4F5", ec="#D5C8D8",
                        r=36, lw=0.6, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1258, 20, 1879, 975, "#F6CFCD", "#F4E4E3", ec="#DFC2C0",
                        r=36, lw=0.6, ls=(0, (4, 3)), z=-4)
    # Dense fading mosaic pixel bridge (as in MARS Fig. 1a)
    rng = np.random.default_rng(7)
    for col_i, x in enumerate(range(792, 1080, 42)):
        for y in range(130 + col_i * 22, 870 - col_i * 22, 46):
            if rng.random() < 0.62 - col_i * 0.05:
                s = float(rng.integers(24, 36))
                a = max(0.25, 0.82 - col_i * 0.08)
                cv.px.add_patch(Rectangle((x + rng.integers(-6, 6), y + rng.integers(-6, 6)),
                                          s, s, fc="#F0C7C2", ec="none", alpha=a, zorder=-3))
    cv.px.add_patch(Circle((1185, 495), 148, fc="white", ec="#F0D8D6", lw=6, zorder=-2))
    cv.px.add_patch(Circle((1185, 495), 130, fc="#F5E4E3", ec="none", zorder=-1))
    cv.text(1185, 495, "FaVoR", fontsize=9.5, weight="bold", color="#2B2B2B", zorder=1)
    note = dict(color="#7A6D75", style="italic", fontsize=6.8, linespacing=1.4)
    cv.text(396, 500, "Multimodal face & speech corpus\n(illustration placeholder)", **note)
    cv.text(1570, 500, "Affective & clinical downstream tasks\n(illustration placeholder)", **note)


def draw_panel_b(cv):
    """Circular polar bar chart of all 30 datasets (largest at 3 o'clock, descending clockwise)."""
    datasets = sorted(C.all_datasets(), key=lambda r: -r[2])
    n = len(datasets)
    ax = cv.ax(-18, 1020, 725, 1915, projection="polar")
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
        ax.bar(th, h, width=width, bottom=r_inner, color=POLAR_CMAP(i / max(n - 1, 1)),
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
                fontsize=4.3, color=DOM_COLOR[dom], zorder=4)

    ang = np.linspace(0, 2 * np.pi, 180)
    ax.plot(ang, np.full_like(ang, r_inner), color="#444444", lw=0.55, zorder=3)
    ax.set_ylim(0, 1.54)


def _hgrad_box(ax, x, y, w, h, colors, r=10, ec="#1C2F4E", lw=1.25):
    """Horizontal gradient clipped inside a rounded box (MARS Fig. 1c middle row)."""
    patch = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}",
                           fc="none", ec=ec, lw=lw, zorder=3)
    ax.add_patch(patch)
    grad = np.linspace(0, 1, 128)[None, :]
    cmap = LinearSegmentedColormap.from_list("hgrad", colors)
    im = ax.imshow(grad, extent=(x, x + w, y + h, y), aspect="auto", cmap=cmap, zorder=2)
    im.set_clip_path(patch)


def draw_panel_c(cv):
    """Evaluation protocol diagram matching MARS Fig. 1c (3-ribbon flow + horizontal gradient boxes)."""
    glow = [(980, 990), (1180, 1900), (650, 1900)]
    cv.px.add_patch(PathPatch(MplPath(glow + [glow[0]]), fc="#F9EDED", ec="none", alpha=0.65, zorder=-6))

    ax = cv.box(735, 1020, 1175, 1380)
    # Individual flow ribbons matching MARS Fig. 1c exactly
    ribbons = [
        ([(85, 92), (173, 92), (138, 152), (10, 152)], "#FFE494", 0.72),   # Held-Out Train -> Pretrain
        ([(173, 92), (261, 92), (308, 152), (160, 152)], "#FFE494", 0.62), # Held-Out Val -> Fine-tune
        ([(261, 92), (349, 92), (425, 152), (336, 152)], "#FFE494", 0.72), # Held-Out Test -> Test
        ([(48, 266), (222, 266), (308, 210), (160, 210)], "#9CCCEB", 0.75),# Indep Train+Val -> Fine-tune
        ([(222, 266), (309, 266), (425, 210), (336, 210)], "#9CCCEB", 0.65),# Indep Test -> Test
        ([(342, 266), (422, 266), (425, 210), (336, 210)], "#F2A8A1", 0.75),# Clinical Test -> Test
    ]
    for pts, col, alpha in ribbons:
        ax.add_patch(PathPatch(MplPath(pts + [pts[0]]), fc=col, ec="none", alpha=alpha, zorder=1))

    # Row 1: Held-Out
    ax.text(217, 22, "Held-Out", ha="center", va="center", fontsize=6.6)
    for i, lbl in enumerate(["Train", "Val", "Test"]):
        x = 85 + i * 88
        ax.add_patch(Rectangle((x, 40), 88, 52, fc="#FFE89E", ec="#1A1A1A", lw=1.1, zorder=3))
        ax.text(x + 44, 66, lbl, ha="center", va="center", fontsize=6.4, zorder=4)

    # Row 2: Pretrain -> Fine-tune -> Test (with exact horizontal gradients & navy outline)
    _hgrad_box(ax, 10, 152, 128, 58, ["#FFE89E", "#FFE89E"], r=10)
    _hgrad_box(ax, 160, 152, 148, 58, ["#FFE89E", "#FAF8F2", "#A4D3EE"], r=10)
    _hgrad_box(ax, 336, 152, 89, 58, ["#FFE89E", "#F5C6C1", "#A4D3EE"], r=10)
    for cx_t, lbl in [(74, "Pretrain"), (234, "Fine-tune"), (380.5, "Test")]:
        ax.text(cx_t, 181, lbl, ha="center", va="center", fontsize=6.4, zorder=4)
    for xa, xb in [(139, 159), (309, 335)]:
        ax.annotate("", xy=(xb, 181), xytext=(xa, 181),
                    arrowprops=dict(arrowstyle="->", color="#1C2F4E", lw=1.3, mutation_scale=8), zorder=5)

    # Row 3: Independent & Clinical
    for i, lbl in enumerate(["Train", "Val", "Test"]):
        x = 48 + i * 87
        ax.add_patch(Rectangle((x, 266), 87, 52, fc="#A4D3EE", ec="#1A1A1A", lw=1.1, zorder=3))
        ax.text(x + 43.5, 292, lbl, ha="center", va="center", fontsize=6.4, zorder=4)
    ax.add_patch(Rectangle((342, 266), 80, 52, fc="#F7C4BE", ec="#1A1A1A", lw=1.1, zorder=3))
    ax.text(382, 292, "Test", ha="center", va="center", fontsize=6.4, zorder=4)
    ax.text(178, 338, "Independent", ha="center", va="center", fontsize=6.4)
    ax.text(382, 338, "Clinical", ha="center", va="center", fontsize=6.4)


def draw_nested_donut(cv, cx, cy, r_out, source_counts, domain_counts, title_total, start_ang=90.0):
    """Two-ring donut: outer = top 6 datasets + Other (rich slices), inner = domains."""
    r_mid, r_in = r_out * 0.81, r_out * 0.65
    total = sum(c for _, c in source_counts)

    # Outer ring: top 6 individual sources + Other (visually matches MARS's 6-10 outer segments)
    outer = source_counts[:6]
    rest = sum(c for _, c in source_counts[6:])
    if rest > 0:
        outer = outer + [("Other", rest)]

    ang = start_ang
    placed = []
    for i, (src, cnt) in enumerate(outer):
        da = 360.0 * cnt / total
        cv.px.add_patch(Wedge((cx, cy), r_out, ang - da, ang, width=r_out - r_mid,
                              fc=RING_PALETTE[i % len(RING_PALETTE)], ec="white", lw=0.65, zorder=3))
        if cnt / total >= 0.032:                        # label slices >= 3.2% cleanly
            mid = np.radians(ang - da / 2)
            r_lbl = r_out + (24 if da > 25 else 30)
            lx = cx + r_lbl * np.cos(mid)
            ly = cy - r_lbl * np.sin(mid)
            for px, py in placed:
                if abs(lx - px) < 68 and abs(ly - py) < 32:
                    # push radially outward & slightly tangentially so label never hits the ring
                    lx += 24 if lx >= cx else -24
                    ly += -26 if ly < cy else 26
            placed.append((lx, ly))
            if da <= 25:                                # subtle leader line for narrow slices
                cv.px.plot([cx + (r_out + 2) * np.cos(mid), lx * 0.995 + cx * 0.005],
                           [cy - (r_out + 2) * np.sin(mid), ly], color="#777777", lw=0.4, zorder=4)
            ha = "left" if np.cos(mid) > 0.18 else ("right" if np.cos(mid) < -0.18 else "center")
            lbl_n = f"{cnt/1e6:.2f}M" if cnt >= 1e6 else (f"{cnt/1e3:.0f}k" if cnt >= 1e4 else f"{cnt:,}")
            cv.text(lx, ly, f"{SHORT_SRC.get(src, src)}\n{lbl_n}",
                    fontsize=3.8, ha=ha, va="center", linespacing=1.05, zorder=5)
        ang -= da

    # Inner ring: domains (General / Emotion / Mental health)
    ang = start_ang
    dom_items = list(domain_counts.items())
    for dom, cnt in dom_items:
        da = 360.0 * cnt / total
        cv.px.add_patch(Wedge((cx, cy), r_mid - 2, ang - da, ang, width=r_mid - r_in - 2,
                              fc=DOM_COLOR[dom], ec="white", lw=0.5, zorder=3))
        ang -= da

    cv.px.add_patch(Circle((cx, cy), r_in - 1, fc="#FDF4EE", ec="none", zorder=2))
    cv.text(cx, cy - r_in * 0.54, "Domain", fontsize=3.8, weight="bold", zorder=5)
    for i, (dom, _) in enumerate(dom_items):
        yy = cy - r_in * 0.28 + i * (r_in * 0.21)
        cv.px.add_patch(Rectangle((cx - r_in * 0.54, yy - 3.6), 11, 7.2,
                                  fc=DOM_COLOR[dom], ec="none", zorder=5))
        cv.text(cx - r_in * 0.28, yy, dom.replace("Mental health", "Mental"),
                fontsize=3.5, ha="left", va="center", zorder=5)
    cv.text(cx, cy + r_in * 0.56, f"Total clips:\n{title_total:,}",
            fontsize=3.7, ha="center", va="center", linespacing=1.08, zorder=5)


def draw_panel_e(cv):
    """Scalable pretraining: 3 nested donuts + 3 ascending backbone circles."""
    bg_pts = [(1150, 1055), (1895, 1055), (1780, 1895), (1250, 1895)]
    cv.px.add_patch(PathPatch(MplPath(bg_pts + [bg_pts[0]]), fc="#FCEFE8", ec="none", alpha=0.72, zorder=-5))
    cv.text(1520, 1045, "Scalable pretraining", fontsize=6.8)

    down = [(dom, name, n) for dom, name, n in C.all_datasets() if dom != "General"]
    vid = C.pretrain_sources("Video")
    aud = C.pretrain_sources("Audio")

    for (cx, cy, rad, ang0), rows in [((1355, 1255, 96, 85.0), down),
                                      ((1695, 1265, 96, 75.0), vid),
                                      ((1475, 1615, 114, 110.0), aud)]:
        dom_c = defaultdict(int)
        src_c = []
        for dom, name, cnt in sorted(rows, key=lambda r: -r[2]):
            dom_c[dom] += cnt
            src_c.append((name, cnt))
        draw_nested_donut(cv, cx, cy, rad, src_c, dict(dom_c), sum(dom_c.values()), start_ang=ang0)

    arrow = FancyArrowPatch((1250, 1882), (1862, 1630), connectionstyle="arc3,rad=0.22",
                            arrowstyle="Simple,tail_width=5,head_width=14,head_length=12",
                            fc="#F0B5A0", ec="none", alpha=0.85, zorder=2)
    cv.px.add_patch(arrow)
    cv.text(1348, 1882, "Parameters", fontsize=5.8, color="#333333", zorder=5)
    for (cx, cy, r), lbl, col in [((1495, 1865, 46), "ViT-L", "#E4A0A0"),
                                  ((1615, 1848, 58), "ViT-H", "#D87676"),
                                  ((1760, 1796, 76), "ViT-g", "#CC4C4C")]:
        cv.px.add_patch(Circle((cx, cy), r, fc=col, ec="white", lw=0.8, zorder=4))
        cv.text(cx, cy, lbl, fontsize=5.8, color="white", weight="bold", zorder=5)


def benchmark_sankey_records():
    """46 primary benchmark tasks (15 AV ordinary + 13 mental core + 18 audio-only) -> 4 columns."""
    out = []
    for tid, meta in C.TASKS.items():
        if meta["scope"] == "mental" and meta["mental_core"] != "1":
            continue
        ds_raw = meta["dataset"].split("_", 1)[1].rsplit("_", 1)[0]
        ds = C.PRETTY.get(ds_raw, ds_raw)
        if ds == "Private Clinical":
            prefix = tid.split("-")[0]
            ds = {"DSM": "Clinical-DSM", "SCL": "Clinical-SCL", "DSMxSCL": "Clinical-DSM×SCL",
                  "RESULT": "Clinical-RESULT"}.get(prefix, "Clinical-MINI")
            task_cat = {"DSM": "DSM screening", "SCL": "SCL-90 overall", "DSMxSCL": "DSM×SCL joint",
                        "RESULT": "Clinical outcome"}.get(prefix, "MINI diagnosis")
            domain, group = "Clinical", "Mental Core"
        elif meta["dataset"].startswith("2_"):
            domain = "Emotion"
            if meta["task_type"] == "multi_label_classification":
                task_cat = "Open-set / multi-label"
            elif meta["task_type"] == "regression":
                task_cat = "Valence / arousal" if "IEMOCAP" in tid else "Intensity regression"
            elif "intensity" in tid:
                task_cat = "Intensity cls."
            else:
                task_cat = "Emotion classification"
            group = "Audio-only" if meta["modalities"] == "a" else "AV Public"
        else:
            domain = "Public mental"
            task_cat = "Mental reg." if meta["task_type"] == "regression" else "Mental cls."
            group = "Audio-only" if meta["modalities"] == "a" else "AV Public"
        out.append((ds, task_cat, domain, group))
    return out


def draw_panel_f(cv):
    """4-column Sankey diagram across the 46 primary benchmark tasks."""
    records = benchmark_sankey_records()
    col_x = [(32, 55), (334, 349), (623, 638), (912, 938)]
    y_top, y_bot = 1975, 2635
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
            elif c == 2:                                        # MARS puts Col 3 labels on the LEFT
                cv.text(x0 - 5, ym, name, ha="right", fontsize=4.5, zorder=4)
                cv.text((x0 + x1) / 2, ym, str(cnt), fontsize=4.2, zorder=4)
            else:
                cv.text(x0 - 5, ym, name, ha="right", fontsize=4.6, zorder=4)
                cv.text((x0 + x1) / 2, ym, str(cnt), fontsize=4.5, zorder=4)

    for (x0, x1), title in zip(col_x, ["Dataset", "Task", "Domain", "Group"]):
        cv.text((x0 + x1) / 2, 2666, title, fontsize=6.0)


def draw_panel_g(cv):
    """8-axis benchmark radar across affective & clinical task categories."""
    categories = [
        ("Emotion\nclassification", ["CREMA-D-emotion", "EmotionTalk-emotion", "IEMOCAP-emotion",
                                     "MER2023-emotion", "MER242526-emotion", "RAVDESS-emotion"], C.ACC, 1),
        ("Open-set\nrecognition", ["MER242526-26openset"], C.F1, 1),
        ("Intensity\nregression", ["CREMA-D-intensity", "MER2023-pos-intensity",
                                   "MER242526-pos-intensity"], C.R2, 100),
        ("Valence &\narousal", ["IEMOCAP-valence", "IEMOCAP-activation",
                                "IEMOCAP-dominance"], C.R2, 100),
        ("DSM\nscreening", ["DSM-SuicidalIdeation", "DSM-SleepProblems"], C.ACC, 1),
        ("SCL-90\noverall", ["SCL-Overall"], C.ACC, 1),
        ("DSM×SCL\njoint", [t for t in C.CORE if t.startswith("DSMxSCL-")], C.ACC, 1),
        ("Clinical\noutcomes", ["MINI", "RESULT-total", "RESULT-Depression",
                                "RESULT-Anxiety"], C.ACC, 1),
    ]
    series = {m: [C.group_mean(m, tasks, idx) * scale for _, tasks, idx, scale in categories]
              for m in C.MODELS_EXT}
    ax = cv.ax(1025, 1938, 1855, 2536)
    C.radar(ax, [lbl for lbl, *_ in categories], series, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt="{:.1f}", tick_size=4.1, label_size=5.6,
            fill_alpha=0.0, lw=0.85, shade=True)
    C.centered_legend(cv, 1445, 2594, C.MODELS_EXT, [4, 4, 4], hollow=True, size=5.6, dy=36,
                      columnspacing=1.3, handletextpad=0.4)


def main():
    cv = C.Canvas(1899, 2689, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 1005), ("c", 720, 1005), ("d", 720, 1465),
                     ("e", 1132, 1005), ("f", 2, 1930), ("g", 1000, 1930)]:
        cv.label(ch, x, y)

    draw_panel_a(cv)
    draw_panel_b(cv)
    draw_panel_c(cv)
    cv.placeholder(740, 1505, 1170, 1895, "Self-supervised pretraining\n(schematic placeholder)", r=14)
    draw_panel_e(cv)
    draw_panel_f(cv)
    draw_panel_g(cv)
    cv.save("fig1")


if __name__ == "__main__":
    main()
