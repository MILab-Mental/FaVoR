"""Fig. 1 (Full) - Compact single-page aspect (H/W=1.21): 30 datasets, 46-task Sankey & 10-axis x 16-model radar."""
from collections import Counter, defaultdict

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

import common as C
import fig1 as F1
import schematics as S

SANKEY_COL = C.SANKEY_COL
SANKEY_NODE = C.SANKEY_NODE


def draw_panel_a_compact(cv):
    """Compact top banner cards (y: 16..675) so full figure fits 1 A4 page at 100% textwidth."""
    cv.gradient_rounded(18, 18, 774, 675, C.UNI["aqua_tint"], C.UNI["sage_tint"], ec="#D8D8D8",
                        r=32, lw=0.6, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1258, 18, 1879, 675, C.UNI["peach_tint"], C.UNI["rose_tint"], ec="#D8D8D8",
                        r=32, lw=0.6, ls=(0, (4, 3)), z=-4)
    rng = np.random.default_rng(7)
    for col_i, x in enumerate(range(792, 1080, 42)):
        for y in range(90 + col_i * 16, 610 - col_i * 16, 40):
            if rng.random() < 0.62 - col_i * 0.05:
                s = float(rng.integers(22, 32))
                a = max(0.25, 0.82 - col_i * 0.08)
                cv.px.add_patch(Rectangle((x + rng.integers(-5, 5), y + rng.integers(-5, 5)),
                                          s, s, fc=C.UNI["rose"], ec="none", alpha=a, zorder=-3))
    cv.px.add_patch(Circle((1185, 346), 130, fc="white", ec=C.UNI["rose"], lw=5.5, zorder=-2))
    cv.px.add_patch(Circle((1185, 346), 114, fc=C.UNI["rose_tint"], ec="none", zorder=-1))
    cv.text(1185, 346, "FaVoR", fontsize=9.5, weight="bold", color="#2B2B2B", zorder=1)
    note = dict(color="#555555", style="italic", fontsize=6.8, linespacing=1.4)
    cv.text(396, 346, "Multimodal face & speech corpus\n(illustration placeholder)", **note)
    cv.text(1570, 346, "Affective & clinical downstream tasks\n(illustration placeholder)", **note)


def draw_panel_b_compact(cv):
    """Circular polar bar chart grouped into 3 domain arcs (General 9 | Emotion 14 | Mental 7), descending within each domain."""
    raw = C.all_datasets()
    groups = []
    for dom in C.DOMAIN_ORDER_3:
        sub = sorted([r for r in raw if r[0] == dom], key=lambda r: -r[2])
        groups.append((dom, sub))

    ax = cv.ax(-18, 710, 725, 1580, projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.axis("off")

    all_counts = np.array([r[2] for _, sub in groups for r in sub], float)
    log_min, log_max = np.log10(all_counts.min()), np.log10(all_counts.max())
    r_inner = 0.56

    # Allocate 360 deg with 6 deg clean gaps between the 3 domains
    gap_deg = 6.0
    n_tot = sum(len(sub) for _, sub in groups)
    slot_deg = (360.0 - gap_deg * len(groups)) / n_tot
    width = np.radians(slot_deg * 0.86)

    # Pure domain-specific soft pastel ramps (ZERO muddy cross-hue interpolation!)
    dom_ramps = {
        "General":       (C.tint(C.P0, 0.35), C.mix_hex(C.P0, C.C0, 0.55)),  # Pastel Sky-Blue
        "Emotion":       (C.tint(C.P1, 0.35), C.mix_hex(C.P1, C.C1, 0.50)),  # Pastel Butter-Gold
        "Mental health": (C.tint(C.P2, 0.35), C.mix_hex(C.P2, C.C2, 0.50)),  # Pastel Blush-Coral
    }
    dom_arc_col = {"General": C.C0, "Emotion": C.C1, "Mental health": C.C2}
    dom_short = {"General": "General (9)", "Emotion": "Emotion (14)", "Mental health": "Mental (7)"}

    mod_map = C.dataset_modality()
    cur_deg = 3.0
    for dom, sub in groups:
        c_lo, c_hi = dom_ramps[dom]
        m = len(sub)
        start_rad = np.radians(cur_deg - slot_deg * 0.45)
        for j, (_, name, cnt) in enumerate(sub):
            th = np.radians(cur_deg)
            h = 0.25 + 0.30 * (np.log10(cnt) - log_min) / (log_max - log_min)
            frac = j / max(m - 1, 1)
            is_audio_only = (mod_map.get(name, "AV") == "A")
            bar_col = C.mix_hex(c_lo, c_hi, frac)
            ax.bar(th, h, width=width, bottom=r_inner, color=bar_col,
                   ec="white" if not is_audio_only else C.darken(bar_col, 0.78),
                   lw=0.7 if not is_audio_only else 0.45,
                   hatch="///" if is_audio_only else None, zorder=2)

            deg = (-np.degrees(th)) % 360
            flip = 90 < deg < 270
            rot = deg - 180 if flip else deg
            ha_out, ha_in = ("right", "left") if flip else ("left", "right")
            lbl_cnt = f"{cnt/1e6:.2f}M" if cnt >= 1e6 else (f"{cnt/1e3:.1f}k" if cnt >= 1e4 else f"{cnt:,}")
            ax.text(th, r_inner + h - 0.03, lbl_cnt, rotation=rot, rotation_mode="anchor",
                    ha=ha_in, va="center", fontsize=5.0, color="#1A1A1A", zorder=4)
            ax.text(th, r_inner + h + 0.04, name, rotation=rot, rotation_mode="anchor",
                    ha=ha_out, va="center", fontsize=5.2, color="#1A1A1A", zorder=4)
            cur_deg += slot_deg

        end_rad = np.radians(cur_deg - slot_deg + slot_deg * 0.45)
        arc_ang = np.linspace(start_rad, end_rad, 60)
        # Clean inner domain ribbon & centered bold domain label
        ax.plot(arc_ang, np.full_like(arc_ang, r_inner - 0.035),
                color=dom_arc_col[dom], lw=3.6, solid_capstyle="butt", zorder=3)
        mid_rad = 0.5 * (start_rad + end_rad)
        ax.text(mid_rad, r_inner - 0.24, dom_short[dom], ha="center", va="center",
                fontsize=4.6, weight="bold", color=C.darken(dom_arc_col[dom], 0.68), zorder=5)
        cur_deg += gap_deg

    ang = np.linspace(0, 2 * np.pi, 180)
    ax.plot(ang, np.full_like(ang, r_inner), color="#444444", lw=0.55, zorder=3)
    ax.set_ylim(0, 1.54)

    # Compact modality hatch key tucked cleanly below Fig. 1b
    ky = 1570
    cv.px.add_patch(Rectangle((126, ky - 8), 22, 16, fc=C.UNI["aqua"], ec="#555555", lw=0.5, zorder=4))
    cv.text(154, ky, "Audio-Visual (14)", ha="left", fontsize=4.6, color="#222222", zorder=4)
    cv.px.add_patch(Rectangle((386, ky - 8), 22, 16, fc=C.UNI["peach"], ec="#555555", lw=0.5, hatch="///", zorder=4))
    cv.text(414, ky, "Audio-only (16)", ha="left", fontsize=4.6, color="#222222", zorder=4)


def draw_panel_c_compact(cv):
    """Borderless, airy 2-row participant-level data split & evaluation protocol (x: 735..1118, y: 710..992)."""
    glow = [(960, 685), (1145, 1580), (650, 1580)]
    cv.px.add_patch(PathPatch(MplPath(glow + [glow[0]]), fc=C.UNI["zone_rose"], ec="none", alpha=0.52, zorder=-6))
    ax = cv.box(735, 710, 1118, 992)
    W, H = 383, 282
    U = C.UNI
    ax.text(W / 2, 16, "Data Partitioning & Evaluation", ha="center", va="center",
            fontsize=5.5, weight="bold", color=U["ink"], zorder=3)

    # Row 1 (y: 42..106): concise non-overflowing split boxes (4 clean soft pastels)
    r1_y, r1_h = 42, 64
    row1_specs = [
        (4, 58, U["aqua_tint"], U["aqua_deep"], "-", "General\n(9)", 4.15),
        (68, 52, U["peach_tint"], U["peach_deep"], "-", "Public\nTrain", 4.15),
        (120, 48, U["peach"], U["peach_deep"], "-", "Public\nTest", 4.15),
        (174, 54, U["coral_tint"], U["coral_deep"], "-", "Clinical\nTrain", 4.15),
        (228, 74, U["coral"], U["coral_deep"], "-", "Clinical\nInternal", 4.15),
        (302, 76, U["rose_tint"], U["rose_deep"], (0, (3, 2)), "Clinical\nExternal", 4.15),
    ]
    for bx, bw, fc, ec, ls, txt, fs in row1_specs:
        ax.add_patch(Rectangle((bx, r1_y), bw, r1_h, fc=fc, ec=ec, lw=0.8, ls=ls, zorder=3))
        ax.text(bx + bw / 2, r1_y + r1_h / 2, txt, ha="center", va="center",
                fontsize=fs, weight="bold", color=U["ink"], linespacing=1.18, zorder=4)

    # Soft translucent flow ribbons from Row 1 splits into Row 2 stages
    r2_y, r2_h = 204, 50
    ribbons = [
        ([(4, r1_y + r1_h), (62, r1_y + r1_h), (70, r2_y), (4, r2_y)], U["aqua"], 0.62),
        ([(68, r1_y + r1_h), (94, r1_y + r1_h), (90, r2_y), (56, r2_y)], U["peach"], 0.55),
        ([(174, r1_y + r1_h), (198, r1_y + r1_h), (108, r2_y), (84, r2_y)], U["coral"], 0.50),
        ([(94, r1_y + r1_h), (120, r1_y + r1_h), (190, r2_y), (132, r2_y)], U["peach"], 0.60),
        ([(198, r1_y + r1_h), (228, r1_y + r1_h), (246, r2_y), (190, r2_y)], U["coral"], 0.60),
        ([(120, r1_y + r1_h), (168, r1_y + r1_h), (304, r2_y), (270, r2_y)], U["peach"], 0.65),
        ([(228, r1_y + r1_h), (302, r1_y + r1_h), (342, r2_y), (304, r2_y)], U["coral"], 0.65),
        ([(302, r1_y + r1_h), (378, r1_y + r1_h), (378, r2_y), (342, r2_y)], U["rose"], 0.68),
    ]
    for pts, col, alpha in ribbons:
        ax.add_patch(PathPatch(MplPath(pts + [pts[0]]), fc=col, ec="none", alpha=alpha, zorder=1))

    # Row 2: 3 clean stage pills (no cluttered subtitles underneath)
    F1._hgrad_box(ax, 4, r2_y, 104, r2_h, [U["aqua_tint"], U["peach_tint"]], r=8, ec=U["aqua_deep"], lw=0.9)
    ax.text(56, r2_y + r2_h / 2, "Pretrain", ha="center", va="center", fontsize=5.1, weight="bold", color=U["ink"], zorder=4)

    F1._hgrad_box(ax, 132, r2_y, 114, r2_h, [U["peach_tint"], U["coral_tint"]], r=8, ec="#555555", lw=0.9)
    ax.text(189, r2_y + r2_h / 2, "Fine-tune", ha="center", va="center", fontsize=5.1, weight="bold", color=U["ink"], zorder=4)

    F1._hgrad_box(ax, 270, r2_y, 108, r2_h, [U["peach"], U["coral"], U["rose"]], r=8, ec=U["rose_deep"], lw=0.9)
    ax.text(324, r2_y + r2_h / 2, "Evaluation", ha="center", va="center", fontsize=5.1, weight="bold", color=U["ink"], zorder=4)

    for xa, xb in [(110, 130), (248, 268)]:
        S._arrow(ax, xa, r2_y + r2_h / 2, xb, r2_y + r2_h / 2, color="#333333", lw=1.05, scale=6.6, z=5)


def draw_panel_e_compact(cv):
    """Multi-scale pretraining corpus donuts (y: 740..1580; no unrun Parameters scaling circles)."""
    bg_pts = [(1150, 745), (1895, 745), (1780, 1580), (1250, 1580)]
    cv.px.add_patch(PathPatch(MplPath(bg_pts + [bg_pts[0]]), fc=C.UNI["zone_rose"], ec="none", alpha=0.80, zorder=-5))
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
    """4-column Sankey covering the 28 core tasks with strict front-to-back group color continuity (y: 1650..2265)."""
    records = F1.benchmark_sankey_records()
    col_x = [(32, 55), (334, 349), (621, 640), (912, 938)]
    y_top, y_bot = 1650, 2265
    total = len(records)

    grp_order = ["Clinical Core", "Affective Cls.", "Regression"]
    dom_order = ["Clinical", "Emotion", "Public mental"]
    nodes = []
    for c in range(4):
        counts = Counter(r[c] for r in records)
        dom_grp = {k: Counter(r[3] for r in records if r[c] == k).most_common(1)[0][0] for k in counts}
        if c == 2:
            ordered = [k for k in dom_order if k in counts]
        else:
            ordered = sorted(counts.keys(), key=lambda k: (grp_order.index(dom_grp[k]), -counts[k], k))
        gap = 5.5 if len(ordered) > 8 else (8.0 if len(ordered) > 5 else 12.0)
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
    """10-axis mental-health-first benchmark radar across 16 models (canonical task order; y: 1612..2168)."""
    categories = [
        ("Clinical\nOutcomes", ["RESULT-total", "RESULT-Depression", "RESULT-Anxiety", "MINI"], C.ACC, 1),
        ("SCL-90\nOverall", ["SCL-Overall"], C.ACC, 1),
        ("DSM\nSuicidal", ["DSM-SuicidalIdeation"], C.ACC, 1),
        ("DSM\nSleep", ["DSM-SleepProblems"], C.ACC, 1),
        ("DSM×SCL\nDepr.", ["DSMxSCL-Depression"], C.ACC, 1),
        ("DSM×SCL\nAnx.", ["DSMxSCL-Anxiety"], C.ACC, 1),
        ("Emotion\nCls.", ["RAVDESS-emotion", "CREMA-D-emotion", "MER2023-emotion",
                           "MER242526-emotion", "EmotionTalk-emotion", "IEMOCAP-emotion"], C.ACC, 1),
        ("Open-set\nRec.", ["MER242526-26openset"], C.F1, 1),
        ("Intensity\nReg.", ["CREMA-D-intensity", "MER2023-pos-intensity",
                             "MER242526-pos-intensity"], C.R2, 100),
        ("Valence &\nArousal", ["IEMOCAP-valence", "IEMOCAP-activation",
                                "IEMOCAP-dominance"], C.R2, 100),
    ]
    series = {m: [C.group_mean(m, tasks, idx) * scale for _, tasks, idx, scale in categories]
              for m in C.MODELS_FULL}
    # 3-row modality-grouped legend (Audio+FaVoR-A | Video+FaVoR-V | AV+FaVoR-VA) frees space for a larger radar
    models_3row = [
        "Whisper", "AudioMAE", "WavLM", "Emotion2Vec", "WavJEPA (Domain Adaption)", "FaVoR (A)",
        "VideoMAE", "MAE-DFER", "DINOv3", "V-JEPA 2", "FaVoR (V)",
        "CAV-MAE Scale++", "AVSiam", "AV-HuBERT", "CAV-MAE Scale++ (Domain Adaption)", "FaVoR (VA)",
    ]
    ax = cv.ax(990, 1602, 1882, 2190)
    C.radar(ax, [lbl for lbl, *_ in categories], series, n_rings=6, r0=0.0,
            label_pad=1.20, tick_fmt="{:.1f}", tick_size=3.9, label_size=5.3,
            fill_alpha=0.0, lw=0.85, shade=True, palette=C.FULL_COLOR)
    C.centered_legend(cv, 1440, 2224, models_3row, [6, 5, 5], hollow=True, size=4.65, dy=26,
                      columnspacing=0.82, handletextpad=0.32, palette=C.FULL_COLOR, alias=C.FULL_ALIAS)


def main():
    cv = C.Canvas(1899, 2320, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 695), ("c", 720, 695), ("d", 720, 1004),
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
