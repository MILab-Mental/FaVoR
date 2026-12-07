"""MARS / Nature Medicine-aligned academic schematics for FaVoR main figures (Figs. 1, 2, 3, 5).

Replaces cartoon icons/gauges/heavy card borders with:
  - Real 68-point clinical cohort median anatomical facial wireframe (mean_face68_patch7.json)
  - MARS Fig. 2a/3a/5 signature tapered trapezoid neural-network encoder blocks
  - Calibrated clinical risk-probability bars & 2D Valence–Arousal affective circumplex
  - Unified common.py STACK_COLORS / REF_COLORS muted scientific palette on clean white ground
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

import common as C

LOCAL_MAT = C.ROOT / "OUTPUT/figs/本地素材/素材"
FACE68_JSON = C.ROOT / "OUTPUT/interpretability/mean_face68_patch7.json"

# Unified academic palette harmonizing common.py STACK_COLORS / REF_COLORS with MARS soft tints
PAL = dict(
    # Soft MARS-style module fills (no harsh saturated strokes!)
    peach_bg="#F6D5C8", peach_ec="#D99882", peach_dk="#B84B3E",    # MARS signature encoder peach/coral
    coral_bg="#FCE4E2", coral_ec="#DF5951", coral_dk="#B83830",    # FaVoR-VA crimson tint
    blue_bg="#DCECF4", blue_ec="#528FAD", blue_dk="#2C6582",       # Video / Global / Steel blue (STACK_COLORS[0])
    sky_bg="#EBF5FA", sky_ec="#72BCD5", sky_dk="#3A7E99",          # Light steel blue (STACK_COLORS[1])
    amber_bg="#FFF1D6", amber_ec="#EF8A47", amber_dk="#B85D1E",    # Audio / Warm orange (STACK_COLORS[5])
    cream_bg="#FDF8EB", cream_ec="#D9B25F", cream_dk="#8F6919",    # Anchor / Sampling (STACK_COLORS[3-4])
    teal_bg="#E2F4F2", teal_ec="#46B8A8", teal_dk="#237A6E",       # Physical Priors (REF_COLORS[5])
    lav_bg="#EFE8FA", lav_ec="#9B82C9", lav_dk="#644A94",          # Local Views / MIL (REF_COLORS[7])
    zone_blue="#F2F7FB", zone_cream="#FBF8F0", zone_teal="#F2FAF9", zone_rose="#FDF5F4",
    mask_gray="#9AA3AE",
    ink="#1A1A1A", sub="#555555", arrow="#4A4A4A", border="#D2D6DC",
)

_FACE68_POLYLINES = [
    (list(range(0, 17)), False),
    (list(range(17, 22)), False),
    (list(range(22, 27)), False),
    (list(range(27, 31)), False),
    (list(range(31, 36)), False),
    (list(range(36, 42)), True),
    (list(range(42, 48)), True),
    (list(range(48, 60)), True),
    (list(range(60, 68)), True),
]


@lru_cache(maxsize=1)
def _load_face68_unit() -> np.ndarray:
    """Return normalized [68, 2] facial coordinates in [0.12, 0.88] x [0.14, 0.88]."""
    if FACE68_JSON.exists():
        pts = np.asarray(json.loads(FACE68_JSON.read_text(encoding="utf-8"))["coords_68x2"], dtype=float)
        # Convert from 7x7 patch grid (-0.5..6.5) to [0, 1] box
        return (pts + 0.5) / 7.0
    # Fallback synthetic landmarks if file absent
    t = np.linspace(0, np.pi, 17)
    jaw = np.column_stack([0.5 - 0.34 * np.cos(t), 0.45 + 0.38 * np.sin(t)])
    return np.tile(jaw[:1], (68, 1))


def _rbox(ax, x, y, w, h, fc, ec="none", r=8, lw=0.75, ls="-", z=2):
    p = FancyBboxPatch((x + r, y + r), max(1, w - 2 * r), max(1, h - 2 * r),
                       boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.05, ls="-", rad=0.0, scale=7.8, z=6):
    arr = FancyArrowPatch((x0, y0), (x1, y1),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=0.52,head_width=0.30",
                          color=color or PAL["arrow"], lw=lw, ls=ls,
                          mutation_scale=scale, zorder=z)
    ax.add_patch(arr)
    return arr


def _trapezoid_net(ax, x, y, w, h, fc, node_c1="#DF5951", node_c2="#EF8A47",
                   label="", sub=None, fs=6.0, taper=0.14, direction="right", z=3, ec="none"):
    """MARS Fig. 2a/3a/5 signature flat tapered trapezoid neural encoder with internal node graph."""
    if direction == "right":
        verts = [(x, y), (x + w, y + h * taper), (x + w, y + h * (1 - taper)), (x, y + h)]
        n_layers = [5, 4, 3]
        xs = [x + w * 0.16, x + w * 0.50, x + w * 0.84]
    elif direction == "left":
        verts = [(x, y + h * taper), (x + w, y), (x + w, y + h), (x, y + h * (1 - taper))]
        n_layers = [3, 4, 5]
        xs = [x + w * 0.16, x + w * 0.50, x + w * 0.84]
    else:  # vertical hourglass / bottleneck
        verts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        n_layers = [4, 3, 4]
        xs = [x + w * 0.22, x + w * 0.50, x + w * 0.78]

    ax.add_patch(Polygon(verts, closed=True, fc=fc, ec=ec, lw=0.65 if ec != "none" else 0.0, zorder=z))

    # Draw subtle MARS-style neural-net nodes & connections
    pts = []
    for li, (lx, n) in enumerate(zip(xs, n_layers)):
        frac = (lx - x) / max(w, 1e-6)
        pad = h * (0.14 + (taper * frac if direction == "right" else taper * (1 - frac)))
        ys = np.linspace(y + pad, y + h - pad, n)
        pts.append([(lx, ly) for ly in ys])
    for l0, l1 in zip(pts[:-1], pts[1:]):
        for p0 in l0:
            for p1 in l1:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#777777", lw=0.38, alpha=0.34, zorder=z + 0.4)
    rad = min(w, h) * 0.042
    col_seq = [node_c1, "#9BA8B4", node_c2]
    for li, layer in enumerate(pts):
        for px, py in layer:
            ax.add_patch(Circle((px, py), rad, fc=col_seq[li], ec="white", lw=0.35, alpha=0.82, zorder=z + 0.8))

    if label:
        if sub:
            ax.text(x + w / 2, y + h + 13, label, ha="center", va="top",
                    fontsize=fs, weight="bold", color=PAL["ink"], zorder=z + 2)
            ax.text(x + w / 2, y + h + 29, sub, ha="center", va="top",
                    fontsize=fs * 0.76, color=PAL["sub"], zorder=z + 2)
        else:
            ax.text(x + w / 2, y + h + 13, label, ha="center", va="top",
                    fontsize=fs, weight="bold", color=PAL["ink"], zorder=z + 2)


def _token_bar(ax, x, y, w, h, n_seg, fc, ec="#333333", masked=(), lw=0.45, z=4):
    """Crisp segmented latent token bar (with optional gray masked spans)."""
    sh = h / n_seg
    for i in range(n_seg):
        c = PAL["mask_gray"] if i in masked else fc
        ax.add_patch(Rectangle((x, y + i * sh), w, sh, fc=c, ec=ec, lw=lw, zorder=z))


def _wave(ax, x, y, w, h, color="#528FAD", mask=None, vad=False, lw=0.80, z=4):
    xs = np.linspace(x, x + w, 96)
    t = np.linspace(0, 7 * np.pi, 96)
    env = np.sin(np.linspace(0, np.pi, 96)) ** 0.7 * (0.45 + 0.55 * np.abs(np.sin(2.3 * t)))
    ys = y + h / 2 + (h * 0.40) * env * np.sin(3.2 * t)
    ax.plot([x, x + w], [y + h / 2, y + h / 2], color="#D0D5DD", lw=0.4, zorder=z - 1)
    if vad:
        for v0, v1 in [(0.12, 0.37), (0.56, 0.86)]:
            ax.add_patch(Rectangle((x + w * v0, y + h * 0.06), w * (v1 - v0), h * 0.88,
                                   fc="#FFE6B7", ec="none", alpha=0.72, zorder=z - 0.5))
    ax.plot(xs, ys, color=color, lw=lw, zorder=z)
    if mask:
        for m0, m1 in mask:
            ax.add_patch(Rectangle((x + w * m0, y + h * 0.04), w * (m1 - m0), h * 0.92,
                                   fc=PAL["mask_gray"], ec="none", alpha=0.58, zorder=z + 1))


def _frame_stack(ax, x, y, w, h, n=3, fc="#FFFFFF", ec="#444444",
                 mask_quad=False, landmarks=False, gauss=False, z=3):
    """Academic stacked video frames containing real 68-point clinical cohort facial wireframe."""
    step = min(w, h) * 0.09
    fw, fh = w - (n - 1) * step, h - (n - 1) * step
    for i in range(n - 1, -1, -1):
        fx, fy = x + i * step, y + i * step
        ax.add_patch(Rectangle((fx, fy), fw, fh, fc=fc if i == 0 else "#F5F7FA",
                               ec=ec, lw=0.60, zorder=z + (n - i) * 0.2))

    # Draw real 68-pt anatomical wireframe inside front frame (x..x+fw, y..y+fh)
    u68 = _load_face68_unit()
    px = x + u68[:, 0] * fw
    py = y + u68[:, 1] * fh

    if gauss:
        # Soft warm attention ellipses aligned to real Q1 brow, Q2 mid-face, Q3 mouth
        brow_c = (float(px[17:27].mean()), float(py[17:27].mean()))
        mid_c = (float(px[36:48].mean()), float(py[36:48].mean()) + fh * 0.04)
        mouth_c = (float(px[48:68].mean()), float(py[48:68].mean()))
        for (gx, gy), gw, gh, col in [
            (brow_c, fw * 0.58, fh * 0.22, "#EF8A47"),
            (mid_c, fw * 0.54, fh * 0.24, "#FFD06F"),
            (mouth_c, fw * 0.34, fh * 0.20, "#DF5951"),
        ]:
            ax.add_patch(Ellipse((gx, gy), gw, gh, fc=col, ec="none", alpha=0.45, zorder=z + 1.2))

    lw_f = max(0.32, min(0.62, fw / 135.0))
    for idxs, closed in _FACE68_POLYLINES:
        sel = idxs + ([idxs[0]] if closed else [])
        ax.plot(px[sel], py[sel], color="#2B2B2B", lw=lw_f, alpha=0.82, zorder=z + 1.8)

    if landmarks:
        ax.scatter(px, py, s=max(1.2, fw / 34.0), c=PAL["teal_dk"], alpha=0.92, zorder=z + 2.4, linewidths=0)
        # Subtle IOD & mouth-aperture geometry lines
        ax.plot([px[36], px[45]], [py[36], py[45]], color=PAL["coral_ec"], lw=0.55, ls="--", zorder=z + 2.2)
        ax.plot([px[48], px[54]], [py[48], py[54]], color=PAL["blue_ec"], lw=0.55, ls="--", zorder=z + 2.2)

    if mask_quad:
        ax.add_patch(Rectangle((x + fw * 0.46, y + fh * 0.14), fw * 0.42, fh * 0.38,
                               fc=PAL["mask_gray"], ec="none", alpha=0.72, zorder=z + 2.5))


def _circumplex_plot(ax, cx, cy, w, h, z=3, compact=False):
    """Academic 2D Valence-Arousal affective circumplex replacing cartoon smiley grids."""
    x0, y0 = cx - w / 2, cy - h / 2
    ax.plot([x0, x0 + w], [cy, cy], color="#888888", lw=0.55, zorder=z)
    ax.plot([cx, cx], [y0, y0 + h], color="#888888", lw=0.55, zorder=z)
    ax.add_patch(Circle((cx, cy), min(w, h) * 0.42, fc="none", ec="#CCCCCC", lw=0.5, ls="--", zorder=z))
    rng = np.random.default_rng(5)
    clusters = [
        (0.28, -0.24, "#DF5951", "Happy"),
        (-0.26, -0.26, "#EF8A47", "Angry"),
        (-0.30, 0.24, "#528FAD", "Sad"),
        (0.26, 0.24, "#46D5C1", "Calm"),
        (0.0, 0.0, "#C4ABE9", "Neutral"),
    ]
    for dx, dy, col, lbl in clusters:
        px = cx + dx * w + rng.normal(0, w * 0.04, 6)
        py = cy + dy * h + rng.normal(0, h * 0.04, 6)
        ax.scatter(px, py, s=4.5 if compact else 7.5, c=col, alpha=0.82, edgecolors=C.darken(col, 0.72),
                   linewidths=0.25, zorder=z + 1)
        if not compact and lbl != "Neutral":
            ax.text(cx + dx * w * 1.32, cy + dy * h * 1.34, lbl, ha="center", va="center",
                    fontsize=3.9, color="#333333", zorder=z + 2)
    if not compact:
        ax.text(x0 + w + 2, cy, "V+", ha="left", va="center", fontsize=3.8, color="#555555", zorder=z + 2)
        ax.text(cx, y0 - 2, "A+", ha="center", va="bottom", fontsize=3.8, color="#555555", zorder=z + 2)


def _risk_bars(ax, x, y, w, h, z=3, compact=False):
    """Academic calibrated multi-domain clinical risk probability bars (replacing toy speedometer)."""
    items = [
        ("Overall", 0.88, "#DF5951"),
        ("Depr.", 0.76, "#EF8A47"),
        ("Anx.", 0.64, "#C4ABE9"),
        ("Suic.", 0.81, "#528FAD"),
    ] if not compact else [
        ("O", 0.86, "#DF5951"),
        ("D", 0.74, "#EF8A47"),
        ("A", 0.62, "#C4ABE9"),
        ("S", 0.80, "#528FAD"),
    ]
    n = len(items)
    lbl_w = w * (0.28 if not compact else 0.18)
    bx = x + lbl_w
    bw = w - lbl_w - 4
    row_h = h / n
    bh = row_h * 0.56
    # Dashed 90%-specificity operating threshold line
    thr_x = bx + bw * 0.55
    ax.plot([thr_x, thr_x], [y + 2, y + h - 2], color="#666666", lw=0.6, ls=(0, (2.5, 2)), zorder=z + 2)
    for i, (lbl, val, col) in enumerate(items):
        ry = y + i * row_h + (row_h - bh) / 2
        ax.text(bx - 5, ry + bh / 2, lbl, ha="right", va="center",
                fontsize=4.2 if not compact else 3.6, color="#222222", zorder=z + 1)
        ax.add_patch(Rectangle((bx, ry), bw, bh, fc="#F2F4F7", ec="none", zorder=z))
        ax.add_patch(Rectangle((bx, ry), bw * val, bh, fc=col, ec="#222222", lw=0.4, zorder=z + 1))


def _mse_sigreg_block(ax, x, y, w, h, title="MSE + SIGReg", z=3):
    pill_h = h * 0.21
    _rbox(ax, x, y, w, pill_h, PAL["blue_bg"], PAL["blue_ec"], r=5, lw=0.65, z=z + 1)
    ax.text(x + w / 2, y + pill_h / 2, title, ha="center", va="center",
            fontsize=4.2 if len(title) > 16 else 4.6, weight="bold", color=PAL["blue_dk"], zorder=z + 2)
    box_y = y + pill_h + h * 0.09
    box_h = h - pill_h - h * 0.09
    _rbox(ax, x, box_y, w, box_h, "#FFFFFF", "#D4DBE4", r=6, lw=0.6, z=z)
    _arrow(ax, x + w / 2, box_y, x + w / 2, y + pill_h + 1, lw=0.9, scale=6.8, z=z + 2)
    _token_bar(ax, x + w * 0.14, box_y + box_h * 0.14, w * 0.16, box_h * 0.72, 6, PAL["blue_bg"], PAL["blue_dk"], lw=0.45, z=z + 1)
    for k in range(4):
        _token_bar(ax, x + w * (0.46 + k * 0.095), box_y + box_h * (0.10 + k * 0.07),
                   w * 0.12, box_h * 0.56, 5, PAL["lav_bg"], PAL["lav_dk"], lw=0.4, z=z + 1 + k * 0.1)


def _mini_padlock(ax, cx, cy, s=12, col="#8F6919", z=5):
    ax.add_patch(Arc((cx, cy - s * 0.35), s * 0.9, s * 0.9, theta1=180, theta2=360, color=col, lw=1.1, zorder=z))
    ax.add_patch(Rectangle((cx - s * 0.65, cy - s * 0.35), s * 1.3, s * 1.0, fc=PAL["cream_bg"], ec=col, lw=0.85, zorder=z + 1))
    ax.add_patch(Circle((cx, cy + s * 0.12), s * 0.15, fc=col, ec="none", zorder=z + 2))


def _embed_png(ax, png_path: Path, x0: float, y0: float, x1: float, y1: float, z: int = 2):
    if not png_path.exists():
        return False
    im = np.asarray(Image.open(png_path).convert("RGBA"))
    ih, iw = im.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    scale = min(bw / iw, bh / ih)
    nw, nh = iw * scale, ih * scale
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.imshow(im, extent=(cx - nw / 2, cx + nw / 2, cy + nh / 2, cy - nh / 2),
              aspect="auto", interpolation="bilinear", zorder=z)
    return True


# ----------------------------------------------------------------------------- Fig. 1a & 1d
def draw_fig1_panel_a(cv):
    """Fig. 1a: Clinical Acquisition + 29 Public Corpora -> FaVoR -> Academic 2x2 Downstream Panel."""
    cv.gradient_rounded(18, 18, 885, 675, "#F7E6E6", "#EDF0F8", ec="#D8D0DC",
                        r=26, lw=0.6, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1210, 18, 1879, 675, "#F8E2E2", "#F7F2F2", ec="#DEC6C5",
                        r=26, lw=0.6, ls=(0, (4, 3)), z=-4)

    # LEFT TOP: Private Clinical Data Acquisition
    cv.text(452, 42, "Private Clinical Data Acquisition (N = 1,208)", fontsize=6.0, weight="bold", color=PAL["ink"], zorder=2)
    steps = [
        (36, 286, LOCAL_MAT / "采集v3.png", "AV Reading Task"),
        (326, 576, LOCAL_MAT / "自评量表v5.png", "Self-Report Scales"),
        (616, 866, LOCAL_MAT / "面诊v3.png", "DSM-5 Diagnosis"),
    ]
    for i, (sx0, sx1, img_p, lbl) in enumerate(steps):
        cv.rounded(sx0, 62, sx1, 278, fc="white", ec="#E0DCE4", r=12, lw=0.6, z=0)
        _embed_png(cv.px, img_p, sx0 + 12, 68, sx1 - 12, 244, z=1)
        cv.text((sx0 + sx1) / 2, 261, lbl, fontsize=4.9, weight="bold", color=PAL["ink"], zorder=2)
        if i < 2:
            _arrow(cv.px, sx1 + 5, 170, sx1 + 35, 170, color=PAL["coral_ec"], lw=1.25, scale=8.0, z=4)

    # LEFT BOTTOM: All 29 Open Multimodal Datasets (with real 68-pt mesh, circumplex, calibrated bars)
    cv.text(452, 304, "Open Multimodal Datasets (29 Public Corpora)", fontsize=5.9, weight="bold", color=PAL["ink"], zorder=2)
    pillars = [
        (36, 286, PAL["sky_bg"], PAL["blue_ec"], PAL["blue_dk"],
         "General AV & Speech (9)",
         "VoxTube · VoxCeleb\nCN-CVS1 · CN-CVS2\nCN-CVS3 · CN-Celeb-AV\nHDTF · AISHELL-1\nMAGICDATA", "av"),
        (326, 576, PAL["amber_bg"], PAL["amber_ec"], PAL["amber_dk"],
         "Open Emotion (14)",
         "MER2023 · MER24/25/26\nIEMOCAP · CREMA-D\nEmotionTalk · RAVDESS\nM3ED · ESD-Chinese\nCNSCED · ASVP-ESD\nEMOVIE · CSEMOTIONS\nEMNS · CASIA", "emo"),
        (616, 866, PAL["coral_bg"], PAL["coral_ec"], PAL["coral_dk"],
         "Open Mental Health (6)",
         "AVEC2014 · PDCH\nCMDC · Androids\nMODMA · EATD-Corpus", "mh"),
    ]
    for px0, px1, fc, ec, dk, title, ds_list, kind in pillars:
        cv.rounded(px0, 326, px1, 656, fc="white", ec="#D4DCE4", r=12, lw=0.65, z=0)
        cv.rounded(px0 + 10, 336, px1 - 10, 374, fc=fc, ec="none", r=7, z=1)
        cv.text((px0 + px1) / 2, 355, title, fontsize=4.85, weight="bold", color=dk, zorder=2)
        cx_p = (px0 + px1) / 2
        if kind == "av":
            _frame_stack(cv.px, px0 + 28, 386, 76, 68, n=2, fc="#FFFFFF", ec="#444444", z=2)
            _wave(cv.px, px0 + 118, 396, 102, 48, color=PAL["blue_ec"], lw=0.9, z=2)
            cv.text(cx_p, 558, ds_list, fontsize=4.45, color=PAL["ink"], linespacing=1.42, zorder=2)
        elif kind == "emo":
            _circumplex_plot(cv.px, cx_p, 420, 128, 70, z=2, compact=True)
            cv.text(cx_p, 556, ds_list, fontsize=4.2, color=PAL["ink"], linespacing=1.34, zorder=2)
        else:
            _wave(cv.px, px0 + 24, 396, 98, 48, color=PAL["coral_ec"], vad=True, lw=0.85, z=2)
            _risk_bars(cv.px, px0 + 132, 392, 98, 56, z=2, compact=True)
            cv.text(cx_p, 556, ds_list, fontsize=4.55, color=PAL["ink"], linespacing=1.55, zorder=2)

    # CENTER: Mosaic stream + MARS-style FaVoR hub
    rng = np.random.default_rng(7)
    for col_i, x in enumerate(range(898, 1012, 34)):
        for y in range(130 + col_i * 22, 560 - col_i * 22, 42):
            if rng.random() < 0.65 - col_i * 0.05:
                s = float(rng.integers(18, 26))
                cv.px.add_patch(Rectangle((x + rng.integers(-3, 3), y + rng.integers(-3, 3)),
                                          s, s, fc="#F0C7C2", ec="none", alpha=max(0.28, 0.80 - col_i * 0.08), zorder=-3))
    cv.px.add_patch(Circle((1098, 346), 92, fc="white", ec="#E8C7C4", lw=4.0, zorder=1))
    _trapezoid_net(cv.px, 1034, 286, 128, 120, fc=PAL["coral_bg"], node_c1="#DF5951", node_c2="#EF8A47",
                   label="", taper=0.0, direction="vertical", z=2, ec="none")
    cv.text(1098, 346, "FaVoR", fontsize=9.2, weight="bold", color=PAL["ink"], zorder=4)
    _arrow(cv.px, 1192, 346, 1216, 346, color=PAL["coral_dk"], lw=1.4, scale=9.0, z=5)

    # RIGHT: Clean academic 2x2 Downstream Tasks
    cv.text(1544, 46, "Downstream Tasks", fontsize=6.2, weight="bold", color=PAL["ink"], zorder=2)
    # 1. Categorical Emotion (2D Circumplex)
    cv.rounded(1232, 76, 1532, 356, fc="white", ec="#DEC6C5", r=14, lw=0.7, z=0)
    cv.text(1382, 106, "Affective Categories", fontsize=5.5, weight="bold", color=PAL["coral_dk"], zorder=2)
    _circumplex_plot(cv.px, 1382, 232, 198, 170, z=2, compact=False)

    # 2. Affective Intensity (Dimensional V-A-D bars with fine black edge)
    cv.rounded(1556, 76, 1856, 356, fc="white", ec="#DEC6C5", r=14, lw=0.7, z=0)
    cv.text(1706, 106, "Affective Intensity", fontsize=5.5, weight="bold", color=PAL["amber_dk"], zorder=2)
    for k, (lbl, frac, col) in enumerate([("Valence", 0.78, "#DF5951"), ("Arousal", 0.56, "#EF8A47"), ("Dominance", 0.68, "#528FAD")]):
        by = 166 + k * 56
        cv.text(1656, by, lbl, ha="right", fontsize=4.8, color=PAL["ink"], zorder=2)
        cv.px.add_patch(Rectangle((1668, by - 11), 162, 22, fc="#F2F4F7", ec="none", zorder=1))
        cv.px.add_patch(Rectangle((1668, by - 11), 162 * frac, 22, fc=col, ec="#222222", lw=0.45, zorder=2))

    # 3. Psychiatric Syndromes (clean muted tags)
    cv.rounded(1232, 380, 1532, 652, fc="white", ec="#DEC6C5", r=14, lw=0.7, z=0)
    cv.text(1382, 410, "Psychiatric Syndromes", fontsize=5.5, weight="bold", color=PAL["lav_dk"], zorder=2)
    tags = [("Depression", PAL["coral_bg"]), ("Anxiety", PAL["amber_bg"]),
            ("Suicidal Ideation", PAL["lav_bg"]), ("Sleep & Somatic", PAL["sky_bg"])]
    for k, (t_lbl, t_fc) in enumerate(tags):
        ty = 450 + k * 46
        cv.rounded(1270, ty, 1494, ty + 34, fc=t_fc, ec="#D0D4DC", r=7, lw=0.5, z=1)
        cv.text(1382, ty + 17, t_lbl, fontsize=4.75, weight="bold", color=PAL["ink"], zorder=2)

    # 4. Calibrated Clinical Risk Screening (replacing toy speedometer!)
    cv.rounded(1556, 380, 1856, 652, fc="white", ec="#DEC6C5", r=14, lw=0.7, z=0)
    cv.text(1706, 410, "Clinical Risk Screening", fontsize=5.5, weight="bold", color=PAL["blue_dk"], zorder=2)
    _risk_bars(cv.px, 1574, 444, 260, 160, z=2, compact=False)
    cv.text(1706, 624, "Calibrated probability (90% spec. cutoff)", fontsize=4.15, color=PAL["sub"], style="italic", zorder=3)


def draw_fig1_panel_d(cv):
    """Fig. 1d: Clean MARS-aligned Cross-Modal PG-AVJEPA schematic (pure white ground, real 68-pt frames)."""
    ax = cv.box(740, 1175, 1170, 1580)
    W, H = 430, 405
    ax.text(W / 2, 18, "Cross-Modal PG-AVJEPA", ha="center", va="center",
            fontsize=5.8, weight="bold", color=PAL["ink"], zorder=3)

    # Global & Local views (subtle dashed frames, real 68-pt facial mesh)
    _rbox(ax, 12, 38, 214, 84, "#FFFFFF", PAL["blue_ec"], r=6, lw=0.7, z=2)
    _wave(ax, 22, 46, 194, 24, color=PAL["blue_ec"], lw=0.75, z=3)
    for k in range(4):
        _frame_stack(ax, 24 + k * 49, 80, 42, 34, n=1, fc="#FFFFFF", ec="#555555", z=3)
        ax.plot([45 + k * 49, 45 + k * 49], [70, 79], color="#666666", lw=0.5, zorder=4)
    ax.text(119, 132, "Global (6 s)", ha="center", va="center", fontsize=4.4, color=PAL["blue_dk"], weight="bold", zorder=4)

    _rbox(ax, 240, 38, 178, 84, "#FFFFFF", PAL["lav_ec"], r=6, lw=0.7, z=2)
    for k in range(3):
        _wave(ax, 248 + k * 56, 46, 48, 22, color=PAL["blue_ec"], mask=[(0.35, 0.7)], lw=0.65, z=3)
        _frame_stack(ax, 252 + k * 56, 80, 40, 34, n=1, fc="#FFFFFF", ec="#555555", mask_quad=True, z=3)
    ax.text(329, 132, "Local (2×2 s)", ha="center", va="center", fontsize=4.4, color=PAL["lav_dk"], weight="bold", zorder=4)

    _arrow(ax, 119, 144, 88, 174, lw=0.95)
    _arrow(ax, 329, 144, 108, 174, lw=0.95)

    # MARS-style tapered trapezoid encoders
    _trapezoid_net(ax, 18, 180, 128, 76, fc=PAL["blue_bg"], node_c1="#528FAD", node_c2="#72BCD5",
                   label="FaVoR-V", fs=5.2, taper=0.14, direction="right", z=3)
    _trapezoid_net(ax, 18, 294, 128, 76, fc=PAL["amber_bg"], node_c1="#EF8A47", node_c2="#FFD06F",
                   label="FaVoR-A", fs=5.2, taper=0.14, direction="right", z=3)

    _arrow(ax, 150, 218, 174, 218, lw=0.9, scale=6.8)
    _arrow(ax, 150, 332, 174, 332, lw=0.9, scale=6.8)
    _token_bar(ax, 178, 184, 16, 84, 5, PAL["blue_bg"], PAL["blue_dk"], masked=(1, 3), lw=0.45, z=4)
    _token_bar(ax, 178, 286, 16, 84, 5, PAL["amber_bg"], PAL["amber_dk"], masked=(2,), lw=0.45, z=4)

    _arrow(ax, 198, 276, 222, 276, lw=0.95, scale=7.2)
    _rbox(ax, 226, 186, 38, 180, PAL["peach_bg"], "none", r=6, lw=0.0, z=3)
    ax.text(245, 276, "V–A Adapter", ha="center", va="center", rotation=90,
            fontsize=5.2, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 268, 276, 292, 276, lw=0.95, scale=7.2)
    _mse_sigreg_block(ax, 296, 186, 124, 180, z=3)


# ----------------------------------------------------------------------------- Fig. 2a
def draw_fig2_panel_a(cv):
    """Fig. 2a: Pure-white MARS Fig. 2a-style Multi-Clip Instance-8 MIL workflow."""
    ax = cv.box(46, 22, 815, 396)
    W, H = 769, 374
    ax.text(W / 2, 20, "Multi-Clip Instance-8 MIL Screening Workflow", ha="center", va="center",
            fontsize=6.2, weight="bold", color=PAL["ink"], zorder=3)

    # Reading Session Input (3 real 68-pt frames + waveform)
    for k in range(3):
        _frame_stack(ax, 16 + k * 42, 92, 38, 44, n=1, fc="#FFFFFF", ec="#444444", z=3)
    _wave(ax, 16, 152, 124, 48, color=PAL["blue_ec"], vad=True, lw=0.85, z=3)
    ax.text(78, 226, "Reading session", ha="center", va="center", fontsize=5.1, weight="bold", color=PAL["ink"], zorder=4)
    ax.text(78, 246, "Video + speech", ha="center", va="center", fontsize=4.3, color=PAL["sub"], zorder=4)

    _arrow(ax, 146, 154, 178, 154, lw=1.05)
    # x8 Clips stack
    for k in range(3, -1, -1):
        off = k * 7
        _rbox(ax, 184 + off, 102 - off * 0.5, 84, 120, "#FFFFFF", "#777777", r=4, lw=0.6, z=2 + (3 - k) * 0.2)
    _frame_stack(ax, 200, 112, 52, 50, n=1, fc="#FFFFFF", ec="#444444", z=4)
    _wave(ax, 196, 170, 60, 26, color=PAL["blue_ec"], lw=0.72, z=4)
    ax.text(226, 244, "×8 Clips", ha="center", va="center", fontsize=5.0, weight="bold", color=PAL["blue_dk"], zorder=5)

    _arrow(ax, 294, 154, 330, 154, lw=1.05)
    # MARS signature tapered trapezoid FaVoR-VA encoder
    _trapezoid_net(ax, 334, 96, 126, 110, fc=PAL["peach_bg"], node_c1="#DF5951", node_c2="#EF8A47",
                   label="FaVoR-VA", sub="Backbone", fs=5.4, taper=0.14, direction="right", z=3)

    _arrow(ax, 464, 152, 494, 152, lw=1.05)
    # Attention MIL bar weights (clean fine-outlined bars, no heavy box)
    wts = [0.32, 0.82, 0.48, 0.94, 0.36, 0.70, 0.54, 0.62]
    ax.plot([500, 624], [202, 202], color="#222222", lw=0.6, zorder=3)
    for i, wt in enumerate(wts):
        bh = 72 * wt
        ax.add_patch(Rectangle((504 + i * 15, 202 - bh), 11, bh, fc="#C4ABE9", ec="#222222", lw=0.4, zorder=4))
    ax.text(562, 224, "MIL ($\\alpha_1 \\dots \\alpha_8$)", ha="center", va="center",
            fontsize=5.0, weight="bold", color=PAL["ink"], zorder=4)
    ax.text(562, 244, "Session pooling", ha="center", va="center", fontsize=4.2, color=PAL["sub"], zorder=4)

    _arrow(ax, 630, 152, 656, 152, color=PAL["coral_dk"], lw=1.05)
    # Clinical Risk Screening calibrated bars (replacing toy speedometer)
    _risk_bars(ax, 662, 108, 96, 94, z=3, compact=True)
    ax.text(714, 224, "Clinical risk", ha="center", va="center", fontsize=5.0, weight="bold", color=PAL["coral_dk"], zorder=5)
    ax.text(714, 244, "13 endpoints", ha="center", va="center", fontsize=4.2, color=PAL["sub"], zorder=5)


# ----------------------------------------------------------------------------- Fig. 3a
def draw_fig3_panel_a(cv):
    """Fig. 3a: Pure-white MARS Fig. 3a-style Audio-Visual Fusion & Dual Task Heads."""
    ax = cv.box(160, 10, 1900, 348)
    W, H = 1740, 338

    # Inputs: clean 68-pt video stack & VAD audio waveform (zero outer card)
    _frame_stack(ax, 54, 34, 114, 88, n=3, fc="#FFFFFF", ec="#444444", gauss=True, z=3)
    ax.text(111, 138, "Video (8 FPS)", ha="center", va="center", fontsize=5.1, weight="bold", color=PAL["ink"], zorder=4)

    _wave(ax, 38, 194, 146, 72, color=PAL["blue_ec"], vad=True, lw=0.95, z=3)
    ax.text(111, 286, "Audio (16 kHz)", ha="center", va="center", fontsize=5.1, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 196, 78, 272, 78, lw=1.1)
    _arrow(ax, 196, 230, 272, 230, lw=1.1)

    # MARS tapered trapezoid encoders (FaVoR-V & FaVoR-A)
    _trapezoid_net(ax, 278, 28, 206, 100, fc=PAL["blue_bg"], node_c1="#528FAD", node_c2="#72BCD5",
                   label="FaVoR-V (ViT-L)", fs=5.8, taper=0.14, direction="right", z=3)
    _trapezoid_net(ax, 278, 180, 206, 100, fc=PAL["amber_bg"], node_c1="#EF8A47", node_c2="#FFD06F",
                   label="FaVoR-A (Audio-L)", fs=5.8, taper=0.14, direction="right", z=3)

    _arrow(ax, 492, 78, 558, 78, lw=1.1)
    _arrow(ax, 492, 230, 558, 230, lw=1.1)
    _token_bar(ax, 566, 34, 28, 92, 6, PAL["blue_bg"], PAL["blue_dk"], lw=0.5, z=4)
    _token_bar(ax, 566, 184, 28, 92, 6, PAL["amber_bg"], PAL["amber_dk"], lw=0.5, z=4)

    _arrow(ax, 602, 154, 672, 154, lw=1.15)
    # Tapered coral Bi-Cross V-A Adapter
    _trapezoid_net(ax, 678, 46, 160, 216, fc=PAL["peach_bg"], node_c1="#DF5951", node_c2="#C4ABE9",
                   label="", taper=0.12, direction="right", z=3)
    ax.text(758, 154, "Bi-Cross\nV–A Adapter", ha="center", va="center",
            fontsize=6.0, weight="bold", color=PAL["ink"], linespacing=1.18, zorder=5)

    _arrow(ax, 846, 154, 912, 154, lw=1.15)
    _token_bar(ax, 920, 58, 32, 192, 8, PAL["coral_bg"], PAL["coral_dk"], lw=0.55, z=4)

    _arrow(ax, 960, 124, 1068, 86, color=PAL["blue_dk"], lw=1.15)
    _arrow(ax, 960, 184, 1068, 224, color=PAL["coral_dk"], lw=1.15)

    _rbox(ax, 1076, 46, 182, 80, PAL["sky_bg"], PAL["blue_ec"], r=6, lw=0.75, z=3)
    ax.text(1167, 86, "Linear Head", ha="center", va="center", fontsize=5.6, weight="bold", color=PAL["ink"], zorder=4)

    _rbox(ax, 1076, 184, 182, 80, PAL["lav_bg"], PAL["lav_ec"], r=6, lw=0.75, z=3)
    ax.text(1167, 224, "MIL Head (×8)", ha="center", va="center", fontsize=5.6, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 1264, 86, 1344, 86, color=PAL["blue_dk"], lw=1.15)
    _arrow(ax, 1264, 224, 1344, 224, color=PAL["coral_dk"], lw=1.15)

    # Academic outputs: Circumplex & Calibrated Risk Bars (pure white, fine subtle border)
    _circumplex_plot(ax, 1418, 86, 108, 92, z=3, compact=True)
    ax.text(1576, 86, "Affective benchmarks\n(15 public tasks)", ha="center", va="center",
            fontsize=5.3, weight="bold", color=PAL["blue_dk"], linespacing=1.22, zorder=4)

    _risk_bars(ax, 1356, 174, 122, 100, z=3, compact=True)
    ax.text(1576, 224, "Clinical screening\n(13 mental tasks)", ha="center", va="center",
            fontsize=5.3, weight="bold", color=PAL["coral_dk"], linespacing=1.22, zorder=4)


# ----------------------------------------------------------------------------- Fig. 5 (MARS Fig. 5-grade PG-AVJEPA)
def draw_fig5_architecture(cv):
    """Fig. 5 (Full): MARS Fig. 5-aligned PG-AVJEPA architecture diagram (1633 x 960).
    Soft borderless zone tints, tapered trapezoid encoders, real 68-pt facial anatomy,
    Gaussian SIGReg contours & physical prior diagrams."""
    ax = cv.box(0, 0, 1633, 960)

    # ==================== TOP STRIP: ④ Unimodal Preservation & Balanced Training ====================
    _rbox(ax, 12, 12, 1609, 178, PAL["zone_cream"], "#E6DEC8", r=10, lw=0.6, z=0)
    ax.text(28, 32, "④  Unimodal Preservation & Zero-Leakage Balanced Training",
            ha="left", va="center", fontsize=5.6, weight="bold", color=PAL["cream_dk"], zorder=3)

    # Balanced Sampling mini bar chart
    ax.plot([36, 174], [148, 148], color="#222222", lw=0.55, zorder=3)
    for i, (h_b, col) in enumerate([(0.82, C.STACK_COLORS[0]), (0.70, C.STACK_COLORS[1]),
                                    (0.60, C.STACK_COLORS[5]), (0.54, "#DF5951")]):
        ax.add_patch(Rectangle((44 + i * 32, 148 - 64 * h_b), 22, 64 * h_b, fc=col, ec="#222222", lw=0.4, zorder=3))
    ax.plot([36, 174], [96, 96], color=PAL["cream_dk"], ls=(0, (3, 2)), lw=0.75, zorder=4)
    ax.text(262, 106, "Domain-Balanced\nSampling", ha="center", va="center", fontsize=5.0, weight="bold", color=PAL["ink"], linespacing=1.18, zorder=4)
    ax.text(262, 148, "Zero validation exposure", ha="center", va="center", fontsize=4.25, color=PAL["cream_dk"], zorder=4)

    # Two-stage progressive unfreezing
    _arrow(ax, 336, 118, 382, 118, color=PAL["cream_dk"], lw=1.15)
    _rbox(ax, 388, 72, 176, 90, PAL["sky_bg"], PAL["blue_ec"], r=6, lw=0.65, z=3)
    ax.text(476, 102, "Stage 1 (0–3k)", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["blue_dk"], zorder=4)
    ax.text(476, 134, "Freeze V & A · Adapter", ha="center", va="center", fontsize=4.4, color=PAL["sub"], zorder=4)
    _arrow(ax, 570, 118, 616, 118, color=PAL["cream_dk"], lw=1.15)
    _rbox(ax, 622, 72, 194, 90, PAL["coral_bg"], PAL["coral_ec"], r=6, lw=0.65, z=3)
    ax.text(719, 102, "Stage 2 (3k–30k)", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["coral_dk"], zorder=4)
    ax.text(719, 134, "Differential unfreeze LR", ha="center", va="center", fontsize=4.4, color=PAL["sub"], zorder=4)

    # Frozen unimodal anchors (V0, A0) -> L_anchor
    _arrow(ax, 822, 118, 868, 118, color=PAL["cream_dk"], lw=1.15)
    _trapezoid_net(ax, 876, 70, 132, 82, fc=PAL["blue_bg"], node_c1="#528FAD", node_c2="#72BCD5",
                   label="", taper=0.14, direction="right", z=3)
    ax.text(942, 166, "Frozen $V_0$", ha="center", va="center", fontsize=4.8, weight="bold", color=PAL["blue_dk"], zorder=5)
    _mini_padlock(ax, 998, 80, s=10, col=PAL["cream_dk"], z=6)

    _trapezoid_net(ax, 1034, 70, 132, 82, fc=PAL["amber_bg"], node_c1="#EF8A47", node_c2="#FFD06F",
                   label="", taper=0.14, direction="right", z=3)
    ax.text(1100, 166, "Frozen $A_0$", ha="center", va="center", fontsize=4.8, weight="bold", color=PAL["amber_dk"], zorder=5)
    _mini_padlock(ax, 1156, 80, s=10, col=PAL["cream_dk"], z=6)

    _arrow(ax, 1176, 114, 1252, 114, color=PAL["cream_dk"], lw=1.15, ls="--")
    _rbox(ax, 1258, 72, 336, 88, "#FFFFFF", PAL["cream_ec"], r=7, lw=0.75, z=3)
    ax.text(1426, 104, "Unimodal Anchor Fidelity ($\\mathcal{L}_{\\mathrm{anchor}}$)", ha="center", va="center",
            fontsize=5.3, weight="bold", color=PAL["cream_dk"], zorder=4)
    ax.text(1426, 136, "Preserves visual & acoustic effective rank", ha="center", va="center",
            fontsize=4.4, color=PAL["sub"], zorder=4)

    # ==================== MAIN PANEL: Core PG-AVJEPA (soft MARS-style zone tints) ====================
    # Subtle zone backdrops (pure MARS Fig. 5 aesthetic!)
    _rbox(ax, 12, 212, 1040, 412, "#FAFBFD", "#E2E6EC", r=10, lw=0.55, z=0)   # Online encoding stream
    _rbox(ax, 12, 646, 1040, 300, PAL["zone_blue"], "#D5E2EE", r=10, lw=0.55, z=0)  # EMA target stream
    _rbox(ax, 1074, 212, 547, 344, PAL["zone_rose"], "#EBD8D6", r=10, lw=0.55, z=0) # ② Anti-collapse SSL
    _rbox(ax, 1074, 578, 547, 368, PAL["zone_teal"], "#CFE6E3", r=10, lw=0.55, z=0) # ③ Physical prior guidance

    # --- COLUMN 1: Inputs (Staggered Mask & Modality Dropout) ---
    ax.text(26, 236, "②  Staggered Mask & Drop", ha="left", va="center",
            fontsize=5.3, weight="bold", color=PAL["lav_dk"], zorder=3)
    _frame_stack(ax, 34, 272, 104, 106, n=3, fc="#FFFFFF", ec="#444444", mask_quad=True, z=3)
    _wave(ax, 148, 286, 134, 78, color=PAL["blue_ec"], mask=[(0.12, 0.36), (0.68, 0.86)], lw=0.9, z=3)
    ax.text(158, 404, "Global view (6 s) · misaligned span mask", ha="center", va="center",
            fontsize=4.65, weight="bold", color=PAL["ink"], zorder=4)
    _rbox(ax, 28, 428, 260, 36, PAL["lav_bg"], PAL["lav_ec"], r=6, lw=0.65, ls="--", z=3)
    ax.text(158, 446, "Modality drop ($p_V=0.20, p_A=0.20$)", ha="center", va="center",
            fontsize=4.4, weight="bold", color=PAL["lav_dk"], zorder=4)
    _rbox(ax, 28, 476, 260, 36, "#FFFFFF", PAL["lav_ec"], r=6, lw=0.65, z=3)
    ax.text(158, 494, "+ Multi-scale local views (2 × 2 s)", ha="center", va="center",
            fontsize=4.5, weight="bold", color=PAL["lav_dk"], zorder=4)

    # Bottom EMA Target Branch (clean unmasked inputs -> EMA teacher trapezoid)
    ax.text(28, 672, "Stop-Gradient EMA Teacher Branch", ha="left", va="center",
            fontsize=5.4, weight="bold", color=PAL["blue_dk"], zorder=3)
    _frame_stack(ax, 38, 704, 98, 100, n=3, fc="#FFFFFF", ec="#444444", z=3)
    _wave(ax, 148, 718, 130, 74, color=PAL["blue_ec"], lw=0.95, z=3)
    ax.text(158, 828, "Unmasked global view (6 s)", ha="center", va="center",
            fontsize=4.65, color=PAL["sub"], zorder=4)

    _arrow(ax, 286, 756, 344, 756, color=PAL["blue_dk"], lw=1.15)
    _trapezoid_net(ax, 352, 698, 220, 116, fc="#D3E2F2", node_c1="#528FAD", node_c2="#C4ABE9",
                   label="EMA Teacher (FaVoR-V / A + Adapter)", sub="τ: 0.996 → 0.9995 (stop-gradient)",
                   fs=5.1, taper=0.14, direction="right", z=3)

    # --- COLUMN 2: ① Multi-Layer Fusion & Structured Token Compression ---
    ax.text(344, 236, "①  Multi-Layer Fusion & Anatomically Structured Compression", ha="left", va="center",
            fontsize=5.3, weight="bold", color=PAL["blue_dk"], zorder=3)

    _arrow(ax, 288, 344, 336, 344, lw=1.15)
    _arrow(ax, 288, 494, 336, 514, lw=1.15)

    # Video encoder trapezoid -> 4-Query Spatial Cross-Attn (real 68-pt + warm attention)
    _trapezoid_net(ax, 342, 276, 174, 114, fc=PAL["blue_bg"], node_c1="#528FAD", node_c2="#72BCD5",
                   label="FaVoR-V", sub="Σ wₗ Layer l", fs=5.8, taper=0.14, direction="right", z=3)
    _arrow(ax, 522, 334, 560, 334, lw=1.1)
    _rbox(ax, 566, 268, 172, 144, "#FFFFFF", "#CFD8E3", r=7, lw=0.65, z=2)
    _frame_stack(ax, 584, 278, 72, 74, n=1, fc="#FFFFFF", ec="#444444", gauss=True, z=3)
    _rbox(ax, 666, 294, 58, 42, PAL["sky_bg"], PAL["blue_ec"], r=5, lw=0.65, z=3)
    ax.text(695, 315, "⊥ Q₄", ha="center", va="center", fontsize=5.1, weight="bold", color=PAL["blue_dk"], zorder=4)
    ax.text(652, 376, "2D Gaussian Queries", ha="center", va="center", fontsize=4.65, weight="bold", color=PAL["ink"], zorder=4)
    ax.text(652, 398, "Orthogonal spatial attn.", ha="center", va="center", fontsize=4.2, color=PAL["sub"], zorder=4)

    # Audio encoder trapezoid -> VAD-Guided Window Compression
    _trapezoid_net(ax, 342, 444, 174, 114, fc=PAL["amber_bg"], node_c1="#EF8A47", node_c2="#FFD06F",
                   label="FaVoR-A", sub="Σ wₗ Layer l", fs=5.8, taper=0.14, direction="right", z=3)
    _arrow(ax, 522, 502, 560, 502, lw=1.1)
    _rbox(ax, 566, 438, 172, 144, "#FFFFFF", "#E6D4C2", r=7, lw=0.65, z=2)
    _wave(ax, 582, 456, 140, 56, color=PAL["blue_ec"], vad=True, lw=0.9, z=3)
    ax.text(652, 538, "VAD Window Queries", ha="center", va="center", fontsize=4.65, weight="bold", color=PAL["ink"], zorder=4)
    ax.text(652, 560, "Voice-activity guided", ha="center", va="center", fontsize=4.2, color=PAL["sub"], zorder=4)

    # Momentum EMA vertical dashed link
    _arrow(ax, 428, 606, 428, 692, color=PAL["blue_dk"], lw=1.1, ls="--")
    ax.text(440, 650, "EMA", ha="left", va="center", fontsize=4.8, weight="bold", color=PAL["blue_dk"], zorder=5)

    # --- COLUMN 3: Token bars -> Tapered Bi-Cross V-A Adapter -> Fused Latent ---
    _arrow(ax, 742, 338, 774, 338, lw=1.1)
    _arrow(ax, 742, 506, 774, 506, lw=1.1)
    _token_bar(ax, 780, 276, 26, 124, 6, PAL["blue_bg"], PAL["blue_dk"], masked=(1, 4), lw=0.5, z=4)
    _token_bar(ax, 780, 444, 26, 124, 6, PAL["amber_bg"], PAL["amber_dk"], masked=(2,), lw=0.5, z=4)

    _arrow(ax, 812, 422, 848, 422, lw=1.2)
    _trapezoid_net(ax, 854, 276, 90, 292, fc=PAL["peach_bg"], node_c1="#DF5951", node_c2="#C4ABE9",
                   label="", taper=0.09, direction="right", z=3)
    ax.text(899, 422, "Bi-Cross V–A Adapter", ha="center", va="center", rotation=90,
            fontsize=6.2, weight="bold", color=PAL["ink"], zorder=5)

    _arrow(ax, 950, 422, 984, 422, lw=1.2)
    _token_bar(ax, 990, 304, 30, 236, 8, PAL["coral_bg"], PAL["coral_dk"], lw=0.55, z=4)

    # EMA target latent vector at bottom
    _arrow(ax, 580, 756, 984, 756, color=PAL["blue_dk"], lw=1.15, ls="--")
    _token_bar(ax, 990, 692, 30, 152, 6, PAL["blue_bg"], PAL["blue_dk"], lw=0.55, z=4)
    ax.text(1005, 674, "$z_{\\mathrm{EMA}}$", ha="center", va="center", fontsize=5.4, weight="bold", color=PAL["blue_dk"], zorder=5)

    # --- COLUMN 4 TOP: ② Multi-Scale & Anti-Collapse SSL ---
    _arrow(ax, 1026, 376, 1086, 376, color=PAL["coral_dk"], lw=1.25)
    _arrow(ax, 1026, 738, 1088, 464, color=PAL["blue_dk"], lw=1.1, ls="--", rad=-0.08)

    ax.text(1094, 236, "②  Multi-Scale Latent Prediction & Dual-Level SIGReg",
            ha="left", va="center", fontsize=5.3, weight="bold", color=PAL["coral_dk"], zorder=4)

    _mse_sigreg_block(ax, 1094, 266, 238, 266, title="Global–Local + Token Invariance", z=3)

    # Dual-Level SIGReg: MARS-style Gaussian isotropic density contours + scatter
    _rbox(ax, 1352, 266, 250, 266, "#FFFFFF", "#E0D4D4", r=7, lw=0.65, z=3)
    ax.text(1477, 290, "Dual-Level SIGReg", ha="center", va="center",
            fontsize=5.1, weight="bold", color=PAL["coral_dk"], zorder=4)
    cx_s, cy_s = 1477, 396
    for rad_c, alpha_c, ls_c in [(68, 0.25, ":"), (46, 0.45, "--"), (24, 0.65, "--")]:
        ax.add_patch(Circle((cx_s, cy_s), rad_c, fc="none", ec=PAL["blue_ec"], lw=0.7, ls=ls_c, alpha=alpha_c + 0.25, zorder=4))
    ax.plot([cx_s - 76, cx_s + 76], [cy_s, cy_s], color="#CCCCCC", lw=0.45, zorder=3)
    ax.plot([cx_s, cx_s], [cy_s - 76, cy_s + 76], color="#CCCCCC", lw=0.45, zorder=3)
    rng = np.random.default_rng(12)
    sx = rng.normal(0, 24, 34).clip(-62, 62)
    sy = rng.normal(0, 24, 34).clip(-62, 62)
    ax.scatter(cx_s + sx, cy_s + sy, s=9.0, c=PAL["blue_ec"], edgecolors=PAL["blue_dk"], linewidths=0.35, alpha=0.82, zorder=5)
    ax.text(1477, 496, "Isotropic $\\mathcal{N}(0, I)$ · Token + Clip", ha="center", va="center",
            fontsize=4.55, color=PAL["sub"], zorder=4)

    # --- COLUMN 4 BOTTOM: ③ Physical Prior Guidance ---
    _arrow(ax, 1026, 488, 1086, 684, color=PAL["teal_dk"], lw=1.25, rad=-0.06)
    ax.text(1094, 604, "③  Physical-Prior Supervision (FACS & Speech Prosody)",
            ha="left", va="center", fontsize=5.3, weight="bold", color=PAL["teal_dk"], zorder=4)

    # Facial Geometry sub-panel (real 68-pt clinical landmarks + geometry chords)
    _rbox(ax, 1094, 634, 246, 290, "#FFFFFF", "#C6DFDC", r=7, lw=0.65, z=3)
    _frame_stack(ax, 1142, 654, 150, 158, n=1, fc="#FFFFFF", ec="#444444", landmarks=True, z=4)
    ax.text(1217, 844, "Facial Geometry (16-dim)", ha="center", va="center",
            fontsize=5.1, weight="bold", color=PAL["teal_dk"], zorder=4)
    ax.text(1217, 876, "68-pt landmarks · IOD · MAR · motion", ha="center", va="center",
            fontsize=4.35, color=PAL["sub"], zorder=4)

    # Vocal Prosody sub-panel (clean STFT energy bars + pitch contour + VAD window)
    _rbox(ax, 1358, 634, 244, 290, "#FFFFFF", "#C6DFDC", r=7, lw=0.65, z=3)
    ax.add_patch(Rectangle((1392, 672), 68, 126, fc="#FFE6B7", ec="none", alpha=0.55, zorder=3))
    ax.add_patch(Rectangle((1494, 672), 74, 126, fc="#FFE6B7", ec="none", alpha=0.55, zorder=3))
    ax.plot([1380, 1582], [798, 798], color="#222222", lw=0.55, zorder=4)
    for k, eh in enumerate([0.32, 0.70, 0.88, 0.44, 0.22, 0.78, 0.60, 0.42]):
        ax.add_patch(Rectangle((1388 + k * 23, 798 - 64 * eh), 15, 64 * eh,
                               fc=C.STACK_COLORS[5], ec="#222222", lw=0.38, alpha=0.88, zorder=4))
    px_c = np.linspace(1386, 1574, 60)
    py_c = 718 - 28 * np.sin(np.linspace(0.2, 2.7 * np.pi, 60))
    ax.plot(px_c, py_c, color=PAL["teal_dk"], lw=1.45, zorder=5)
    ax.text(1480, 844, "Vocal Prosody (6-dim)", ha="center", va="center",
            fontsize=5.1, weight="bold", color=PAL["teal_dk"], zorder=4)
    ax.text(1480, 876, "log-RMS · ΔE · centroid · flux · VAD", ha="center", va="center",
            fontsize=4.35, color=PAL["sub"], zorder=4)
