"""Ultra-clean, low-text, icon/shape-driven FaVoR schematics aligned with OUTPUT/figs/本地素材
and highlighting all 4 core innovations of FaVoR-VA (v2_p2_30k).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

import common as C

ELEM_DIR = C.OUT_DIR / "元素"
LOCAL_MAT = C.ROOT / "OUTPUT/figs/本地素材/素材"

# Exact FaVoR palette from user's Fig1.pptx / Fig2.pptx
PAL = dict(
    green_bg="#D9EFE2", green_ec="#6EB288", green_dk="#3A8057",    # FaVoR-V / Global
    orange_bg="#FDE2C4", orange_ec="#E89B4C", orange_dk="#C4711E", # FaVoR-A
    pink_bg="#FAD9E8", pink_ec="#E076A8", pink_dk="#C0437D",       # FaVoR / V-A Adapter
    purple_bg="#E8DDF6", purple_ec="#9B7EC8", purple_dk="#6C4FA0", # Local Views / MIL
    blue_bg="#E2E6F5", blue_ec="#8690C2", blue_dk="#4C5896",       # EMA / SIGReg / Wave
    teal_bg="#DDF2F2", teal_ec="#5BA8A8", teal_dk="#2B7A7A",       # Physical Priors
    amber_bg="#FFF3D6", amber_ec="#DFB256", amber_dk="#9E7018",    # Anchor / Sampling
    gray_bg="#F8F9FB", gray_ec="#D2D6DC", mask_gray="#9BA3AF",
    ink="#1F2937", sub="#525B68", arrow="#2B3440",
)


def _rbox(ax, x, y, w, h, fc, ec, r=10, lw=1.0, ls="-", z=2):
    p = FancyBboxPatch((x + r, y + r), max(1, w - 2 * r), max(1, h - 2 * r),
                       boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.15, ls="-", rad=0.0, scale=8.5, z=6):
    arr = FancyArrowPatch((x0, y0), (x1, y1),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=0.52,head_width=0.30",
                          color=color or PAL["arrow"], lw=lw, ls=ls,
                          mutation_scale=scale, zorder=z)
    ax.add_patch(arr)
    return arr


def _net_box(ax, x, y, w, h, fc, ec, label, fs=6.4, r=12, z=3, sub=None):
    """User's signature encoder box: pastel rounded rect + subtle 3-layer neural-net watermark + bold title."""
    _rbox(ax, x, y, w, h, fc, ec, r=r, lw=1.05, z=z)
    layers = [3, 4, 3]
    xs = [x + w * f for f in (0.20, 0.50, 0.80)]
    pts = []
    for lx, n in zip(xs, layers):
        ys = np.linspace(y + h * 0.22, y + h * 0.78, n)
        pts.append([(lx, ly) for ly in ys])
    for l0, l1 in zip(pts[:-1], pts[1:]):
        for p0 in l0:
            for p1 in l1:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ec, lw=0.45, alpha=0.45, zorder=z + 0.5)
    rad = min(w, h) * 0.052
    for layer in pts:
        for px, py in layer:
            ax.add_patch(Circle((px, py), rad, fc="white", ec=ec, lw=0.55, alpha=0.72, zorder=z + 1))
    if sub:
        ax.text(x + w / 2, y + h * 0.41, label, ha="center", va="center",
                fontsize=fs, weight="bold", color=PAL["ink"], zorder=z + 2)
        ax.text(x + w / 2, y + h * 0.72, sub, ha="center", va="center",
                fontsize=fs * 0.66, color=PAL["sub"], zorder=z + 2)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fs, weight="bold", color=PAL["ink"], zorder=z + 2)


def _token_bar(ax, x, y, w, h, n_seg, fc, ec="#444444", masked=(), lw=0.55, z=4):
    """Vertical segmented token vector bar (with optional gray masked slots like Fig2 Page 6)."""
    sh = h / n_seg
    for i in range(n_seg):
        c = PAL["mask_gray"] if i in masked else fc
        ax.add_patch(Rectangle((x, y + i * sh), w, sh, fc=c, ec=ec, lw=lw, zorder=z))


def _wave(ax, x, y, w, h, color="#3B74B4", mask=None, vad=False, lw=0.85, z=4):
    xs = np.linspace(x, x + w, 90)
    t = np.linspace(0, 7 * np.pi, 90)
    env = np.sin(np.linspace(0, np.pi, 90)) ** 0.7 * (0.45 + 0.55 * np.abs(np.sin(2.3 * t)))
    ys = y + h / 2 + (h * 0.42) * env * np.sin(3.2 * t)
    if vad:
        # Highlight high-energy speech windows (VAD)
        for v0, v1 in [(0.12, 0.36), (0.58, 0.86)]:
            ax.add_patch(Rectangle((x + w * v0, y), w * (v1 - v0), h,
                                   fc="#FFE0B2", ec="none", alpha=0.65, zorder=z - 0.5))
    ax.plot(xs, ys, color=color, lw=lw, zorder=z)
    if mask:
        for m0, m1 in mask:
            ax.add_patch(Rectangle((x + w * m0, y), w * (m1 - m0), h,
                                   fc=PAL["mask_gray"], ec="none", alpha=0.62, zorder=z + 1))


def _frame_stack(ax, x, y, w, h, n=3, fc="#F8EDE8", ec="#555555", mask_quad=False, landmarks=False, gauss=False, z=3):
    """Stacked video frames icon with optional mask, facial landmarks, or 2D Gaussian focus blobs."""
    step = min(w, h) * 0.10
    fw, fh = w - (n - 1) * step, h - (n - 1) * step
    for i in range(n - 1, -1, -1):
        fx, fy = x + i * step, y + i * step
        ax.add_patch(Rectangle((fx, fy), fw, fh, fc=fc if i == 0 else "#FFFFFF",
                               ec=ec, lw=0.72, zorder=z + (n - i) * 0.2))
    cx, cy = x + fw / 2, y + fh * 0.47
    r = min(fw, fh) * 0.27
    ax.add_patch(Circle((cx, cy), r, fc="#F4C7B2", ec="#8B6B5C", lw=0.55, zorder=z + 1.5))
    ax.add_patch(Arc((cx, y + fh * 0.92), r * 2.3, r * 1.3, angle=0, theta1=180, theta2=360,
                     color="#6C8AA8", lw=1.1, zorder=z + 1.5))
    for dx in (-r * 0.34, r * 0.34):
        ax.add_patch(Circle((cx + dx, cy - r * 0.12), r * 0.095, fc="#333333", ec="none", zorder=z + 2))
    if mask_quad:
        ax.add_patch(Rectangle((x + fw * 0.48, y + fh * 0.12), fw * 0.42, fh * 0.38,
                               fc=PAL["mask_gray"], ec="none", alpha=0.78, zorder=z + 2.5))
    if landmarks:
        # Facial geometry dots (eyes, nose, mouth contour)
        pts = [(cx - r * 0.45, cy - r * 0.20), (cx + r * 0.45, cy - r * 0.20),
               (cx, cy + r * 0.05), (cx - r * 0.32, cy + r * 0.42),
               (cx, cy + r * 0.48), (cx + r * 0.32, cy + r * 0.42),
               (cx - r * 0.72, cy + r * 0.10), (cx + r * 0.72, cy + r * 0.10)]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=4.5, c=PAL["teal_dk"], zorder=z + 3)
    if gauss:
        # 2D Gaussian spatial bias ellipses on eyes & mouth
        for gx, gy, gw, gh, col in [(cx - r * 0.38, cy - r * 0.15, r * 0.75, r * 0.45, "#52A87A"),
                                    (cx + r * 0.38, cy - r * 0.15, r * 0.75, r * 0.45, "#4A8EC4"),
                                    (cx, cy + r * 0.42, r * 0.95, r * 0.45, "#E06A9A")]:
            ax.add_patch(Ellipse((gx, gy), gw, gh, fc=col, ec="none", alpha=0.40, zorder=z + 2.6))


def _mse_sigreg_block(ax, x, y, w, h, title="MSE + SIGReg", z=3):
    pill_h = h * 0.23
    _rbox(ax, x + w * 0.02, y, w * 0.96, pill_h, PAL["blue_bg"], PAL["blue_ec"], r=6, lw=0.8, z=z + 1)
    ax.text(x + w / 2, y + pill_h / 2, title, ha="center", va="center",
            fontsize=4.2 if len(title) > 16 else 4.6, weight="bold", color=PAL["ink"], zorder=z + 2)
    box_y = y + pill_h + h * 0.10
    box_h = h - pill_h - h * 0.10
    _rbox(ax, x, box_y, w, box_h, "#FFFFFF", PAL["gray_ec"], r=7, lw=0.75, z=z)
    _arrow(ax, x + w / 2, box_y, x + w / 2, y + pill_h + 1, lw=0.95, scale=7.0, z=z + 2)
    _token_bar(ax, x + w * 0.13, box_y + box_h * 0.14, w * 0.16, box_h * 0.72, 6, PAL["green_bg"], PAL["green_dk"], lw=0.5, z=z + 1)
    for k in range(4):
        _token_bar(ax, x + w * (0.46 + k * 0.095), box_y + box_h * (0.10 + k * 0.07),
                   w * 0.12, box_h * 0.56, 5, PAL["purple_bg"], PAL["purple_dk"], lw=0.45, z=z + 1 + k * 0.1)


def _mini_emotion_faces(ax, cx, cy, r=14, cols=3, rows=2, z=4):
    """Minimalist emotion face grid (referencing Fig1 Page 3 d: 6 icons, 1 pink-highlighted)."""
    moods = ["sad", "o", "flat", "smile", "angry", "flat"]
    idx = 0
    for rr in range(rows):
        for cc in range(cols):
            fx = cx + (cc - (cols - 1) / 2) * (r * 2.35)
            fy = cy + (rr - (rows - 1) / 2) * (r * 2.35)
            active = (idx == 4)
            ec = PAL["pink_dk"] if active else "#9CA3AF"
            fc = "#FCE8F1" if active else "#FFFFFF"
            ax.add_patch(Circle((fx, fy), r * 0.92, fc=fc, ec=ec, lw=0.95 if active else 0.7, zorder=z))
            for ex in (-r * 0.30, r * 0.30):
                ax.add_patch(Circle((fx + ex, fy - r * 0.18), r * 0.11, fc=ec, ec="none", zorder=z + 1))
            m = moods[idx % len(moods)]
            if m == "smile":
                ax.add_patch(Arc((fx, fy + r * 0.05), r * 0.85, r * 0.65, theta1=0, theta2=180, color=ec, lw=0.85, zorder=z + 1))
            elif m == "flat":
                ax.plot([fx - r * 0.30, fx + r * 0.30], [fy + r * 0.28, fy + r * 0.28], color=ec, lw=0.85, zorder=z + 1)
            elif m in ("sad", "angry"):
                ax.add_patch(Arc((fx, fy + r * 0.45), r * 0.85, r * 0.65, theta1=180, theta2=360, color=ec, lw=0.85, zorder=z + 1))
            else:
                ax.add_patch(Circle((fx, fy + r * 0.28), r * 0.17, fc="none", ec=ec, lw=0.85, zorder=z + 1))
            idx += 1


def _mini_gauge(ax, cx, cy, rad=26, z=4):
    for th1, th2, col in [(180, 240, "#7EC4A0"), (240, 300, "#F4C96B"), (300, 360, "#E36F68")]:
        ax.add_patch(Arc((cx, cy), rad * 2, rad * 2, theta1=th1, theta2=th2, color=col, lw=4.8, zorder=z))
    ang = np.radians(318)
    ax.plot([cx, cx + rad * 0.78 * np.cos(ang)], [cy, cy + rad * 0.78 * np.sin(ang)],
            color=PAL["ink"], lw=1.35, zorder=z + 1)
    ax.add_patch(Circle((cx, cy), rad * 0.13, fc=PAL["ink"], ec="none", zorder=z + 2))


def _mini_padlock(ax, cx, cy, s=14, col="#9E7018", z=5):
    """Tiny vector padlock icon for Frozen Anchor (V0/A0)."""
    ax.add_patch(Arc((cx, cy - s * 0.35), s * 0.9, s * 0.9, theta1=180, theta2=360, color=col, lw=1.2, zorder=z))
    ax.add_patch(Rectangle((cx - s * 0.65, cy - s * 0.35), s * 1.3, s * 1.0, fc="#FFF3D6", ec=col, lw=1.0, zorder=z + 1))
    ax.add_patch(Circle((cx, cy + s * 0.12), s * 0.16, fc=col, ec="none", zorder=z + 2))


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
    """Fig. 1a: Left = Fig1 Page 3 Data Acquisition + 3 Public Corpus Pillars; Center = FaVoR; Right = Fig1 Page 3 d 2x2 Downstream."""
    cv.gradient_rounded(18, 18, 885, 675, "#F7E4E5", "#ECEBF8", ec="#D5C8D8",
                        r=28, lw=0.65, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1210, 18, 1879, 675, "#F8DFDF", "#F7F0F0", ec="#DFC2C0",
                        r=28, lw=0.65, ls=(0, (4, 3)), z=-4)

    # --- LEFT TOP: Private Clinical Data Acquisition (compact vertically, no excess whitespace) ---
    cv.text(452, 42, "Private Clinical Data Acquisition (N = 1,208)", fontsize=6.0, weight="bold", color=PAL["ink"], zorder=2)
    steps = [
        (36, 286, LOCAL_MAT / "采集v3.png", "AV Reading Task"),
        (326, 576, LOCAL_MAT / "自评量表v5.png", "Self-Report Scales"),
        (616, 866, LOCAL_MAT / "面诊v3.png", "DSM-5 Diagnosis"),
    ]
    for i, (sx0, sx1, img_p, lbl) in enumerate(steps):
        cv.rounded(sx0, 62, sx1, 278, fc="white", ec="#E4DCE8", r=14, lw=0.65, z=0)
        _embed_png(cv.px, img_p, sx0 + 12, 68, sx1 - 12, 244, z=1)
        cv.text((sx0 + sx1) / 2, 261, lbl, fontsize=4.9, weight="bold", color=PAL["ink"], zorder=2)
        if i < 2:
            _arrow(cv.px, sx1 + 5, 170, sx1 + 35, 170, color=PAL["pink_dk"], lw=1.35, scale=8.5, z=4)

    # --- LEFT BOTTOM: Expanded Open Multimodal Datasets (all 29 public corpora listed completely!) ---
    cv.text(452, 304, "Open Multimodal Datasets (29 Public Corpora)", fontsize=5.9, weight="bold", color=PAL["ink"], zorder=2)
    pillars = [
        (
            36, 286, PAL["green_bg"], PAL["green_ec"], PAL["green_dk"],
            "General AV & Speech (9)",
            "VoxTube · VoxCeleb\nCN-CVS1 · CN-CVS2\nCN-CVS3 · CN-Celeb-AV\nHDTF · AISHELL-1\nMAGICDATA",
            "av",
        ),
        (
            326, 576, PAL["blue_bg"], PAL["blue_ec"], PAL["blue_dk"],
            "Open Emotion (14)",
            "MER2023 · MER24/25/26\nIEMOCAP · CREMA-D\nEmotionTalk · RAVDESS\nM3ED · ESD-Chinese\nCNSCED · ASVP-ESD\nEMOVIE · CSEMOTIONS\nEMNS · CASIA",
            "emo",
        ),
        (
            616, 866, PAL["pink_bg"], PAL["pink_ec"], PAL["pink_dk"],
            "Open Mental Health (6)",
            "AVEC2014 · PDCH\nCMDC · Androids\nMODMA · EATD-Corpus",
            "mh",
        ),
    ]
    for px0, px1, fc, ec, dk, title, ds_list, kind in pillars:
        cv.rounded(px0, 326, px1, 656, fc="white", ec=ec, r=14, lw=0.85, z=0)
        cv.rounded(px0 + 10, 336, px1 - 10, 376, fc=fc, ec="none", r=9, z=1)
        cv.text((px0 + px1) / 2, 356, title, fontsize=4.85, weight="bold", color=dk, zorder=2)
        cx_p = (px0 + px1) / 2
        if kind == "av":
            _frame_stack(cv.px, px0 + 30, 390, 78, 66, n=2, fc="#F8EDE8", ec="#555555", z=2)
            _wave(cv.px, px0 + 122, 398, 98, 48, color="#3B74B4", lw=0.95, z=2)
            cv.text(cx_p, 558, ds_list, fontsize=4.45, color=PAL["ink"], linespacing=1.42, zorder=2)
        elif kind == "emo":
            _mini_emotion_faces(cv.px, cx_p, 418, r=11, cols=3, rows=2, z=2)
            cv.text(cx_p, 556, ds_list, fontsize=4.2, color=PAL["ink"], linespacing=1.34, zorder=2)
        else:
            _wave(cv.px, px0 + 28, 398, 102, 48, color=PAL["pink_dk"], vad=True, lw=0.9, z=2)
            _mini_gauge(cv.px, px0 + 186, 442, rad=25, z=2)
            cv.text(cx_p, 556, ds_list, fontsize=4.55, color=PAL["ink"], linespacing=1.55, zorder=2)

    # --- CENTER: Mosaic token stream + FaVoR pink neural-net hub ---
    rng = np.random.default_rng(7)
    for col_i, x in enumerate(range(898, 1012, 34)):
        for y in range(130 + col_i * 22, 560 - col_i * 22, 42):
            if rng.random() < 0.65 - col_i * 0.05:
                s = float(rng.integers(18, 26))
                cv.px.add_patch(Rectangle((x + rng.integers(-3, 3), y + rng.integers(-3, 3)),
                                          s, s, fc="#F0C7D6", ec="none", alpha=max(0.28, 0.80 - col_i * 0.08), zorder=-3))
    _net_box(cv.px, 1006, 250, 184, 192, PAL["pink_bg"], PAL["pink_ec"], "FaVoR", fs=9.8, r=24, z=2)
    _arrow(cv.px, 1192, 346, 1216, 346, color=PAL["pink_dk"], lw=1.5, scale=9.5, z=5)

    # --- RIGHT: 2x2 Downstream Cards (directly referencing Fig1.pptx Page 3 d) ---
    cv.text(1544, 46, "Downstream Tasks", fontsize=6.2, weight="bold", color=PAL["ink"], zorder=2)
    # 1. Emotion (top-left)
    cv.rounded(1232, 76, 1532, 356, fc="white", ec="#DFC2C0", r=18, lw=0.85, z=0)
    cv.text(1382, 108, "Emotion", fontsize=5.6, weight="bold", color=PAL["pink_dk"], zorder=2)
    _mini_emotion_faces(cv.px, 1382, 232, r=22, cols=3, rows=2, z=2)

    # 2. Affective Intensity (top-right)
    cv.rounded(1556, 76, 1856, 356, fc="white", ec="#DFC2C0", r=18, lw=0.85, z=0)
    cv.text(1706, 108, "Affective Intensity", fontsize=5.6, weight="bold", color=PAL["orange_dk"], zorder=2)
    for k, (lbl, frac, col) in enumerate([("Valence", 0.78, "#F29BB8"), ("Arousal", 0.56, "#F4B478"), ("Dominance", 0.68, "#8FB4DF")]):
        by = 166 + k * 56
        cv.text(1656, by, lbl, ha="right", fontsize=4.8, color=PAL["ink"], zorder=2)
        cv.px.add_patch(Rectangle((1668, by - 12), 162, 24, fc="#F2F4F7", ec="none", zorder=1))
        cv.px.add_patch(Rectangle((1668, by - 12), 162 * frac, 24, fc=col, ec="none", zorder=2))

    # 3. Mental State (bottom-left)
    cv.rounded(1232, 380, 1532, 652, fc="white", ec="#DFC2C0", r=18, lw=0.85, z=0)
    cv.text(1382, 412, "Mental State", fontsize=5.6, weight="bold", color=PAL["purple_dk"], zorder=2)
    tags = [("Depression", "#FAD9E8"), ("Anxiety", "#E8DDF6"), ("Suicidal", "#FDE2C4"), ("Sleep / SCL", "#D9EFE2")]
    for k, (t_lbl, t_fc) in enumerate(tags):
        ty = 454 + k * 46
        cv.rounded(1272, ty, 1492, ty + 34, fc=t_fc, ec="none", r=9, z=1)
        cv.text(1382, ty + 17, t_lbl, fontsize=4.8, weight="bold", color=PAL["ink"], zorder=2)

    # 4. Mental Health Risk (bottom-right)
    cv.rounded(1556, 380, 1856, 652, fc="white", ec="#DFC2C0", r=18, lw=0.85, z=0)
    cv.text(1706, 412, "Mental Health Risk", fontsize=5.6, weight="bold", color=PAL["green_dk"], zorder=2)
    _mini_gauge(cv.px, 1706, 566, rad=68, z=2)
    cv.text(1624, 578, "Low", fontsize=4.4, color=PAL["green_dk"], weight="bold", zorder=3)
    cv.text(1706, 480, "Med", fontsize=4.4, color=PAL["orange_dk"], weight="bold", zorder=3)
    cv.text(1788, 578, "High", fontsize=4.4, color=PAL["pink_dk"], weight="bold", zorder=3)
    cv.rounded(1612, 594, 1800, 630, fc="#263238", ec="none", r=8, z=2)
    cv.text(1706, 612, "CLINICAL RISK", fontsize=4.6, weight="bold", color="white", zorder=3)


def draw_fig1_panel_d(cv):
    """Fig. 1d: Concise visual Cross-Modal LeJEPA schematic."""
    ax = cv.box(740, 1175, 1170, 1580)
    W, H = 430, 405
    _rbox(ax, 6, 6, W - 12, H - 12, PAL["gray_bg"], PAL["gray_ec"], r=10, lw=0.75, z=0)
    ax.text(W / 2, 24, "Cross-Modal LeJEPA", ha="center", va="center",
            fontsize=5.8, weight="bold", color=PAL["ink"], zorder=3)

    _rbox(ax, 18, 44, 212, 82, "#FFFFFF", PAL["green_ec"], r=8, lw=0.95, z=2)
    _wave(ax, 28, 52, 192, 24, color="#3B74B4", lw=0.8, z=3)
    for k in range(4):
        _frame_stack(ax, 30 + k * 48, 86, 42, 32, n=1, fc="#F8EDE8", ec="#666666", z=3)
        ax.plot([51 + k * 48, 51 + k * 48], [76, 85], color=PAL["ink"], lw=0.6, zorder=4)
    ax.text(124, 136, "Global (6 s)", ha="center", va="center", fontsize=4.4, color=PAL["green_dk"], weight="bold", zorder=4)

    _rbox(ax, 244, 44, 168, 82, "#FFFFFF", PAL["purple_ec"], r=8, lw=0.95, z=2)
    for k in range(3):
        _wave(ax, 252 + k * 52, 52, 46, 22, color="#3B74B4", mask=[(0.35, 0.7)], lw=0.7, z=3)
        _frame_stack(ax, 256 + k * 52, 86, 38, 30, n=1, fc="#F8EDE8", ec="#666666", mask_quad=True, z=3)
    ax.text(328, 136, "Local (2×2 s)", ha="center", va="center", fontsize=4.4, color=PAL["purple_dk"], weight="bold", zorder=4)

    _arrow(ax, 124, 146, 88, 174, lw=1.0)
    _arrow(ax, 328, 146, 108, 174, lw=1.0)

    _net_box(ax, 20, 178, 136, 84, PAL["green_bg"], PAL["green_ec"], "FaVoR-V", fs=5.8, r=10, z=3)
    _net_box(ax, 20, 286, 136, 84, PAL["orange_bg"], PAL["orange_ec"], "FaVoR-A", fs=5.8, r=10, z=3)

    _arrow(ax, 158, 220, 180, 220, lw=0.95, scale=7.0)
    _arrow(ax, 158, 328, 180, 328, lw=0.95, scale=7.0)
    _token_bar(ax, 184, 184, 16, 84, 5, PAL["green_bg"], PAL["green_dk"], masked=(1, 3), lw=0.5, z=4)
    _token_bar(ax, 184, 276, 16, 84, 5, PAL["orange_bg"], PAL["orange_dk"], masked=(2,), lw=0.5, z=4)

    _arrow(ax, 204, 272, 226, 272, lw=1.0, scale=7.5)
    _rbox(ax, 228, 186, 38, 172, PAL["pink_bg"], PAL["pink_ec"], r=8, lw=1.0, z=3)
    ax.text(247, 272, "V-A Adapter", ha="center", va="center", rotation=90,
            fontsize=5.2, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 268, 272, 290, 272, lw=1.0, scale=7.5)
    _mse_sigreg_block(ax, 294, 184, 120, 176, z=3)


# ----------------------------------------------------------------------------- Fig. 2a
def draw_fig2_panel_a(cv):
    """Fig. 2a: Ultra-visual Multi-Clip Instance-8 MIL schematic (minimal text)."""
    ax = cv.box(46, 22, 815, 396)
    W, H = 769, 374
    _rbox(ax, 6, 6, W - 12, H - 12, PAL["gray_bg"], PAL["gray_ec"], r=10, lw=0.75, z=0)
    ax.text(W / 2, 28, "Multi-Clip Instance-8 MIL", ha="center", va="center",
            fontsize=6.3, weight="bold", color=PAL["ink"], zorder=3)

    _rbox(ax, 20, 92, 138, 186, "#FFFFFF", PAL["orange_ec"], r=10, lw=0.9, z=2)
    for k in range(3):
        _frame_stack(ax, 30 + k * 40, 114, 36, 42, n=1, fc="#F8EDE8", ec="#666666", z=3)
    _wave(ax, 28, 178, 122, 48, color="#3B74B4", vad=True, lw=0.85, z=3)
    ax.text(89, 254, "Interview", ha="center", va="center", fontsize=5.1, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 160, 185, 192, 185, lw=1.15)
    for k in range(3, -1, -1):
        off = k * 8
        _rbox(ax, 198 + off, 118 - off * 0.6, 86, 134, "#FFFFFF", PAL["blue_ec"], r=7, lw=0.8, z=2 + (3 - k) * 0.2)
    _frame_stack(ax, 214, 132, 54, 46, n=1, fc="#F8EDE8", ec="#666666", z=4)
    _wave(ax, 210, 188, 62, 28, color="#3B74B4", lw=0.75, z=4)
    ax.text(241, 234, "×8 Clips", ha="center", va="center", fontsize=5.0, weight="bold", color=PAL["blue_dk"], zorder=5)

    _arrow(ax, 314, 185, 348, 185, lw=1.15)
    _net_box(ax, 352, 116, 132, 138, PAL["pink_bg"], PAL["pink_ec"], "FaVoR-VA", fs=6.1, r=12, z=3)

    _arrow(ax, 486, 185, 518, 185, lw=1.15)
    _rbox(ax, 522, 102, 118, 166, PAL["purple_bg"], PAL["purple_ec"], r=10, lw=0.9, z=2)
    wts = [0.30, 0.84, 0.45, 0.96, 0.38, 0.68]
    for i, wt in enumerate(wts):
        bh = 62 * wt
        ax.add_patch(Rectangle((534 + i * 16, 206 - bh), 11, bh, fc=PAL["purple_dk"], ec="none", alpha=0.85, zorder=4))
    ax.text(581, 224, "$\\alpha_1 \\dots \\alpha_8$", ha="center", va="center", fontsize=5.0, color=PAL["purple_dk"], zorder=4)
    ax.text(581, 250, "Attention MIL", ha="center", va="center", fontsize=4.8, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 642, 185, 668, 185, color=PAL["pink_dk"], lw=1.15)
    _rbox(ax, 672, 116, 78, 138, "#FFFFFF", PAL["pink_ec"], r=10, lw=0.95, z=2)
    _mini_gauge(ax, 711, 198, rad=24, z=4)
    ax.text(711, 232, "Risk", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["pink_dk"], zorder=5)


# ----------------------------------------------------------------------------- Fig. 3a
def draw_fig3_panel_a(cv):
    """Fig. 3a: Ultra-clean visual Audio-Visual Fusion & Dual Heads (icon-driven, minimal text)."""
    ax = cv.box(180, 14, 1880, 344)
    W, H = 1700, 330
    _rbox(ax, 6, 6, W - 12, H - 12, PAL["gray_bg"], PAL["gray_ec"], r=10, lw=0.75, z=0)

    _rbox(ax, 40, 36, 178, 116, "#FFFFFF", PAL["green_ec"], r=10, lw=0.95, z=2)
    _frame_stack(ax, 74, 48, 110, 74, n=3, fc="#F8EDE8", ec="#555555", gauss=True, z=3)
    ax.text(129, 138, "Video (8 FPS)", ha="center", va="center", fontsize=4.8, weight="bold", color=PAL["green_dk"], zorder=4)

    _rbox(ax, 40, 178, 178, 116, "#FFFFFF", PAL["orange_ec"], r=10, lw=0.95, z=2)
    _wave(ax, 58, 196, 142, 68, color="#3B74B4", vad=True, lw=1.0, z=3)
    ax.text(129, 278, "Audio (16 kHz)", ha="center", va="center", fontsize=4.8, weight="bold", color=PAL["orange_dk"], zorder=4)

    _arrow(ax, 222, 94, 294, 94, lw=1.2)
    _arrow(ax, 222, 236, 294, 236, lw=1.2)
    _net_box(ax, 300, 38, 224, 112, PAL["green_bg"], PAL["green_ec"], "FaVoR-V", fs=6.8, r=12, z=3)
    _net_box(ax, 300, 180, 224, 112, PAL["orange_bg"], PAL["orange_ec"], "FaVoR-A", fs=6.8, r=12, z=3)

    _arrow(ax, 528, 94, 594, 94, lw=1.2)
    _arrow(ax, 528, 236, 594, 236, lw=1.2)
    _token_bar(ax, 602, 42, 30, 108, 6, PAL["green_bg"], PAL["green_dk"], lw=0.6, z=4)
    _token_bar(ax, 602, 180, 30, 108, 6, PAL["orange_bg"], PAL["orange_dk"], lw=0.6, z=4)

    _arrow(ax, 638, 165, 706, 165, lw=1.25)
    _rbox(ax, 712, 46, 148, 238, PAL["pink_bg"], PAL["pink_ec"], r=14, lw=1.1, z=3)
    ax.text(786, 165, "V-A\nAdapter", ha="center", va="center", fontsize=6.6, weight="bold", color=PAL["ink"], linespacing=1.2, zorder=4)

    _arrow(ax, 866, 165, 932, 165, lw=1.25)
    _token_bar(ax, 940, 62, 34, 206, 8, PAL["pink_bg"], PAL["pink_dk"], lw=0.65, z=4)

    _arrow(ax, 980, 132, 1084, 94, color=PAL["green_dk"], lw=1.25)
    _arrow(ax, 980, 198, 1084, 236, color=PAL["pink_dk"], lw=1.25)

    _rbox(ax, 1090, 42, 190, 104, PAL["green_bg"], PAL["green_ec"], r=10, lw=0.95, z=3)
    ax.text(1185, 94, "Linear Head", ha="center", va="center", fontsize=5.8, weight="bold", color=PAL["ink"], zorder=4)

    _rbox(ax, 1090, 184, 190, 104, PAL["purple_bg"], PAL["purple_ec"], r=10, lw=0.95, z=3)
    ax.text(1185, 236, "MIL Head (×8)", ha="center", va="center", fontsize=5.8, weight="bold", color=PAL["ink"], zorder=4)

    _arrow(ax, 1284, 94, 1364, 94, color=PAL["green_dk"], lw=1.25)
    _arrow(ax, 1284, 236, 1364, 236, color=PAL["pink_dk"], lw=1.25)

    _rbox(ax, 1370, 36, 286, 116, "#FFFFFF", PAL["green_ec"], r=10, lw=0.95, z=2)
    _mini_emotion_faces(ax, 1435, 94, r=13, cols=3, rows=2, z=4)
    ax.text(1570, 94, "Affective\n(15 Tasks)", ha="center", va="center", fontsize=5.5, weight="bold",
            color=PAL["green_dk"], linespacing=1.2, zorder=4)

    _rbox(ax, 1370, 178, 286, 116, "#FFFFFF", PAL["pink_ec"], r=10, lw=0.95, z=2)
    _mini_gauge(ax, 1438, 250, rad=32, z=4)
    ax.text(1570, 236, "Clinical Risk\n(13 Tasks)", ha="center", va="center", fontsize=5.5, weight="bold",
            color=PAL["pink_dk"], linespacing=1.2, zorder=4)


# ----------------------------------------------------------------------------- Fig. 5 (v2_p2_30k 4 Core Innovations)
def draw_fig5_architecture(cv):
    """Fig. 5 (Full): Clean icon-driven FaVoR-VA (v2_p2_30k) architecture combining Fig2 Page 5 bottom + Page 6
    and showcasing all 4 core innovations visually (completely independent of MARS; 1633 x 960).
    """
    ax = cv.box(0, 0, 1633, 960)

    # ==================== TOP STRIP: Innovation #4 (Balanced Sampling + 2-Stage Unfreeze + Anchor) ====================
    _rbox(ax, 10, 10, 1613, 182, "#FCFEFC", PAL["gray_ec"], r=14, lw=0.85, z=0)
    _rbox(ax, 24, 22, 560, 32, PAL["amber_bg"], PAL["amber_ec"], r=9, lw=0.75, z=2)
    ax.text(40, 38, "④ Unimodal Preservation & Balanced Long-Horizon Training",
            ha="left", va="center", fontsize=5.2, weight="bold", color=PAL["amber_dk"], zorder=3)

    # Left: Domain-Balanced Sampling bars (zero val leakage)
    _rbox(ax, 28, 66, 290, 112, "#FFFFFF", PAL["amber_ec"], r=10, lw=0.85, z=2)
    for i, (h_b, col) in enumerate([(0.82, PAL["green_ec"]), (0.68, PAL["blue_ec"]),
                                    (0.58, PAL["orange_ec"]), (0.52, PAL["pink_ec"])]):
        ax.add_patch(Rectangle((48 + i * 32, 146 - 58 * h_b), 22, 58 * h_b, fc=col, ec="none", alpha=0.88, zorder=3))
    ax.plot([42, 174], [96, 96], color=PAL["amber_dk"], ls="--", lw=0.85, zorder=4)  # repeat cap line
    ax.text(244, 104, "Balanced\nSampling", ha="center", va="center", fontsize=5.0, weight="bold", color=PAL["ink"], linespacing=1.18, zorder=4)
    ax.text(244, 148, "Zero-Val Leak", ha="center", va="center", fontsize=4.3, color=PAL["amber_dk"], zorder=4)

    # Center: 2-Stage Progressive Unfreeze & Layer-wise LR
    _arrow(ax, 324, 122, 368, 122, color=PAL["amber_dk"], lw=1.2)
    _rbox(ax, 374, 66, 444, 112, "#FFFFFF", PAL["amber_ec"], r=10, lw=0.85, z=2)
    _rbox(ax, 392, 82, 168, 80, PAL["blue_bg"], PAL["blue_ec"], r=8, lw=0.8, z=3)
    ax.text(476, 108, "Phase 1", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["blue_dk"], zorder=4)
    ax.text(476, 138, "Freeze V/A · Adapter", ha="center", va="center", fontsize=4.4, color=PAL["sub"], zorder=4)
    _arrow(ax, 566, 122, 608, 122, color=PAL["amber_dk"], lw=1.2)
    _rbox(ax, 614, 82, 186, 80, PAL["pink_bg"], PAL["pink_ec"], r=8, lw=0.8, z=3)
    ax.text(707, 108, "Phase 2 (30k)", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["pink_dk"], zorder=4)
    ax.text(707, 138, "Unfreeze + Layer LR", ha="center", va="center", fontsize=4.4, color=PAL["sub"], zorder=4)

    # Right: Frozen Unimodal Anchor (V0 / A0) -> L_anchor
    _arrow(ax, 824, 122, 870, 122, color=PAL["amber_dk"], lw=1.2)
    _rbox(ax, 876, 66, 728, 112, "#FFFFFF", PAL["amber_ec"], r=10, lw=0.85, z=2)
    _net_box(ax, 896, 80, 152, 84, PAL["green_bg"], PAL["green_ec"], "V₀", fs=6.4, r=10, z=3)
    _mini_padlock(ax, 1032, 92, s=11, col=PAL["amber_dk"], z=6)
    _net_box(ax, 1068, 80, 152, 84, PAL["orange_bg"], PAL["orange_ec"], "A₀", fs=6.4, r=10, z=3)
    _mini_padlock(ax, 1204, 92, s=11, col=PAL["amber_dk"], z=6)
    _arrow(ax, 1228, 122, 1296, 122, color=PAL["amber_dk"], lw=1.25, ls="--")
    _rbox(ax, 1302, 84, 282, 76, PAL["amber_bg"], PAL["amber_ec"], r=10, lw=0.9, z=3)
    ax.text(1443, 110, "Anchor Fidelity ($\\mathcal{L}_{\\mathrm{anchor}}$)", ha="center", va="center",
            fontsize=5.3, weight="bold", color=PAL["amber_dk"], zorder=4)
    ax.text(1443, 140, "Prevents V/A forgetting", ha="center", va="center",
            fontsize=4.4, color=PAL["sub"], zorder=4)

    # ==================== MAIN PANEL: Core FaVoR-VA (v2_p2_30k) ====================
    _rbox(ax, 10, 210, 1613, 740, "#FDFBFC", PAL["gray_ec"], r=14, lw=0.9, z=0)

    # --- COLUMN 1: Cross-Modal Masking & Modality Dropout (Innovation #2) ---
    _rbox(ax, 24, 226, 266, 32, PAL["purple_bg"], PAL["purple_ec"], r=9, lw=0.75, z=2)
    ax.text(40, 242, "② Staggered Mask & Drop", ha="left", va="center",
            fontsize=5.2, weight="bold", color=PAL["purple_dk"], zorder=3)

    # Online Global View (Green border, staggered masked face + wave)
    _rbox(ax, 24, 274, 266, 250, "#FFFFFF", PAL["green_ec"], r=12, lw=1.15, z=2)
    _frame_stack(ax, 44, 294, 94, 94, n=3, fc="#F8EDE8", ec="#555555", mask_quad=True, z=3)
    _wave(ax, 148, 304, 128, 76, color="#3B74B4", mask=[(0.12, 0.36), (0.68, 0.86)], lw=0.9, z=3)
    ax.text(157, 412, "Global (6 s) · Misaligned Mask", ha="center", va="center",
            fontsize=4.6, weight="bold", color=PAL["green_dk"], zorder=4)
    # Modality Dropout pill
    _rbox(ax, 54, 434, 206, 36, PAL["purple_bg"], PAL["purple_ec"], r=8, lw=0.8, ls="--", z=3)
    ax.text(157, 452, "Modality Dropout (V / A)", ha="center", va="center",
            fontsize=4.6, weight="bold", color=PAL["purple_dk"], zorder=4)
    # Mini Local Views strip inside
    _rbox(ax, 40, 480, 234, 34, "#FAF7FD", PAL["purple_ec"], r=7, lw=0.75, z=3)
    ax.text(157, 497, "+ Local Views (2×2 s)", ha="center", va="center",
            fontsize=4.6, weight="bold", color=PAL["purple_dk"], zorder=4)

    # Bottom EMA Target Input (Unmasked clean Global View -> EMA Target Branch, from Fig2 Page 5 bottom!)
    _rbox(ax, 24, 650, 266, 278, "#F5F7FC", PAL["blue_ec"], r=12, lw=1.1, ls="--", z=2)
    ax.text(157, 676, "Clean Global View", ha="center", va="center",
            fontsize=5.0, weight="bold", color=PAL["blue_dk"], zorder=4)
    _frame_stack(ax, 46, 702, 92, 92, n=3, fc="#F8EDE8", ec="#555555", z=3)
    _wave(ax, 148, 712, 126, 72, color="#3B74B4", lw=0.95, z=3)
    _rbox(ax, 50, 820, 214, 84, PAL["blue_bg"], PAL["blue_ec"], r=10, lw=0.95, z=3)
    ax.text(157, 850, "EMA Target Branch", ha="center", va="center",
            fontsize=5.4, weight="bold", color=PAL["blue_dk"], zorder=4)
    ax.text(157, 880, "stop-gradient", ha="center", va="center",
            fontsize=4.6, style="italic", color=PAL["sub"], zorder=4)

    # --- COLUMN 2: Multi-Layer Fusion & Structured Token Compression (Innovation #1) ---
    _rbox(ax, 326, 226, 515, 32, PAL["green_bg"], PAL["green_ec"], r=9, lw=0.75, z=2)
    ax.text(342, 242, "① Multi-Layer Fusion & Structured Token Compression",
            ha="left", va="center", fontsize=5.1, weight="bold", color=PAL["green_dk"], zorder=3)

    _arrow(ax, 294, 350, 336, 350, lw=1.3)
    _arrow(ax, 294, 494, 336, 514, lw=1.3)

    # Visual branch: FaVoR-V (multi-layer taps) -> 2D Gaussian Spatial Query Cross-Attn -> Green tokens
    _net_box(ax, 342, 286, 174, 128, PAL["green_bg"], PAL["green_ec"], "FaVoR-V", fs=6.8, r=12, z=3, sub="Σ wₗ Layer l")
    _arrow(ax, 520, 350, 558, 350, lw=1.2)
    _rbox(ax, 562, 280, 170, 142, "#FFFFFF", PAL["green_ec"], r=10, lw=0.95, z=2)
    _frame_stack(ax, 586, 292, 68, 68, n=1, fc="#F8EDE8", ec="#555555", gauss=True, z=3)
    _rbox(ax, 662, 304, 58, 42, PAL["green_bg"], PAL["green_ec"], r=6, lw=0.75, z=3)
    ax.text(691, 325, "⊥ Q", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["green_dk"], zorder=4)
    ax.text(647, 382, "2D Gauss. Query", ha="center", va="center", fontsize=4.6, weight="bold", color=PAL["green_dk"], zorder=4)
    ax.text(647, 404, "Ortho. Cross-Attn", ha="center", va="center", fontsize=4.2, color=PAL["sub"], zorder=4)

    # Audio branch: FaVoR-A (multi-layer taps) -> VAD-Guided Window Query -> Orange tokens
    _net_box(ax, 342, 452, 174, 128, PAL["orange_bg"], PAL["orange_ec"], "FaVoR-A", fs=6.8, r=12, z=3, sub="Σ wₗ Layer l")
    _arrow(ax, 520, 516, 558, 516, lw=1.2)
    _rbox(ax, 562, 446, 170, 142, "#FFFFFF", PAL["orange_ec"], r=10, lw=0.95, z=2)
    _wave(ax, 578, 464, 138, 54, color="#3B74B4", vad=True, lw=0.95, z=3)
    ax.text(647, 544, "VAD Window Query", ha="center", va="center", fontsize=4.6, weight="bold", color=PAL["orange_dk"], zorder=4)
    ax.text(647, 566, "Energy-Guided", ha="center", va="center", fontsize=4.2, color=PAL["sub"], zorder=4)

    # EMA momentum dashed arrow from online encoders down to EMA Target Branch
    _arrow(ax, 428, 584, 210, 818, color=PAL["blue_dk"], lw=1.15, ls="--", rad=0.14)
    ax.text(352, 706, "EMA", ha="center", va="center", fontsize=5.0, weight="bold", color=PAL["blue_dk"], zorder=5)

    # --- COLUMN 3: Compressed Token Bars -> Vertical Pink V-A Adapter (Fig2 Page 6 signature!) ---
    _arrow(ax, 736, 350, 774, 350, lw=1.2)
    _arrow(ax, 736, 516, 774, 516, lw=1.2)
    _token_bar(ax, 780, 290, 26, 124, 6, PAL["green_bg"], PAL["green_dk"], masked=(1, 4), lw=0.55, z=4)
    _token_bar(ax, 780, 452, 26, 124, 6, PAL["orange_bg"], PAL["orange_dk"], masked=(2,), lw=0.55, z=4)

    _arrow(ax, 812, 434, 852, 434, lw=1.35)
    _rbox(ax, 858, 282, 84, 304, PAL["pink_bg"], PAL["pink_ec"], r=14, lw=1.2, z=3)
    ax.text(900, 434, "V-A Adapter", ha="center", va="center", rotation=90,
            fontsize=6.8, weight="bold", color=PAL["ink"], zorder=4)

    # Fused tokens output from V-A Adapter
    _arrow(ax, 948, 434, 988, 434, lw=1.35)
    _token_bar(ax, 994, 314, 30, 240, 8, PAL["pink_bg"], PAL["pink_dk"], lw=0.65, z=4)

    # Target EMA tokens bar at bottom (clean, unmasked)
    _arrow(ax, 294, 862, 988, 862, color=PAL["blue_dk"], lw=1.15, ls="--")
    _token_bar(ax, 994, 756, 30, 168, 6, PAL["blue_bg"], PAL["blue_dk"], lw=0.65, z=4)
    ax.text(1009, 738, "$z_{\\mathrm{EMA}}$", ha="center", va="center", fontsize=5.2, weight="bold", color=PAL["blue_dk"], zorder=5)

    # --- COLUMN 4: Multi-Objective Supervision (Innovations #2 & #3) ---
    # Top card: ② Anti-Collapse SSL (Token Invariance + Global-Local MSE + Dual-Level SIGReg)
    _arrow(ax, 1030, 380, 1110, 380, color=PAL["blue_dk"], lw=1.35)
    _arrow(ax, 1028, 796, 1112, 470, color=PAL["blue_dk"], lw=1.15, ls="--", rad=-0.10)

    _rbox(ax, 1118, 268, 482, 266, "#FFFFFF", PAL["blue_ec"], r=14, lw=1.1, z=2)
    _rbox(ax, 1134, 280, 450, 32, PAL["blue_bg"], PAL["blue_ec"], r=8, lw=0.75, z=3)
    ax.text(1359, 296, "② Multi-Scale & Anti-Collapse SSL", ha="center", va="center",
            fontsize=5.3, weight="bold", color=PAL["blue_dk"], zorder=4)

    # Visual Global+Local Token Invariance + Dual-Level SIGReg (2 crisp sub-blocks)
    _mse_sigreg_block(ax, 1138, 326, 206, 192, title="Global–Local + Token Inv.", z=3)

    _rbox(ax, 1364, 326, 218, 192, "#F6FAF9", PAL["blue_ec"], r=10, lw=0.85, z=3)
    ax.text(1473, 350, "Dual-Level SIGReg", ha="center", va="center",
            fontsize=5.0, weight="bold", color=PAL["blue_dk"], zorder=4)
    # Mini isotropic sphere scatter graphic
    cx_s, cy_s, rad_s = 1473, 424, 42
    ax.add_patch(Circle((cx_s, cy_s), rad_s, fc=PAL["blue_bg"], ec=PAL["blue_dk"], lw=0.9, ls="--", zorder=4))
    rng = np.random.default_rng(12)
    ang = rng.uniform(0, 2 * np.pi, 22)
    rr = rng.uniform(4, rad_s - 6, 22)
    ax.scatter(cx_s + rr * np.cos(ang), cy_s + rr * np.sin(ang), s=8.5, c=PAL["blue_dk"], alpha=0.82, zorder=5)
    ax.text(1473, 492, "Token + Clip Full-Rank", ha="center", va="center",
            fontsize=4.5, color=PAL["sub"], zorder=4)

    # Bottom card: ③ Physical Priors (Facial Geometry + Vocal Prosody)
    _arrow(ax, 1030, 502, 1110, 686, color=PAL["teal_dk"], lw=1.35, rad=-0.08)

    _rbox(ax, 1118, 566, 482, 356, "#FFFFFF", PAL["teal_ec"], r=14, lw=1.1, z=2)
    _rbox(ax, 1134, 580, 450, 32, PAL["teal_bg"], PAL["teal_ec"], r=8, lw=0.75, z=3)
    ax.text(1359, 596, "③ Physical Prior Guidance", ha="center", va="center",
            fontsize=5.3, weight="bold", color=PAL["teal_dk"], zorder=4)

    # Left sub-card: Facial Geometry (face + landmark dots)
    _rbox(ax, 1138, 630, 212, 268, "#F7FCFC", PAL["teal_ec"], r=10, lw=0.85, z=3)
    _frame_stack(ax, 1184, 654, 120, 126, n=1, fc="#F8EDE8", ec="#555555", landmarks=True, z=4)
    ax.text(1244, 816, "Facial Geometry", ha="center", va="center",
            fontsize=5.2, weight="bold", color=PAL["teal_dk"], zorder=4)
    ax.text(1244, 850, "Landmarks · Micro-Action", ha="center", va="center",
            fontsize=4.4, color=PAL["sub"], zorder=4)

    # Right sub-card: Vocal Prosody (F0 pitch curve + energy bars)
    _rbox(ax, 1370, 630, 212, 268, "#F7FCFC", PAL["teal_ec"], r=10, lw=0.85, z=3)
    # Mini F0 pitch contour + energy bars
    px_c = np.linspace(1392, 1560, 50)
    py_c = 712 - 28 * np.sin(np.linspace(0.3, 2.8 * np.pi, 50))
    ax.plot(px_c, py_c, color=PAL["teal_dk"], lw=1.4, zorder=4)
    for k, eh in enumerate([0.35, 0.72, 0.90, 0.48, 0.80, 0.55, 0.40]):
        ax.add_patch(Rectangle((1398 + k * 22, 780 - 38 * eh), 14, 38 * eh, fc=PAL["orange_ec"], alpha=0.75, zorder=3))
    ax.text(1476, 816, "Vocal Prosody", ha="center", va="center",
            fontsize=5.2, weight="bold", color=PAL["teal_dk"], zorder=4)
    ax.text(1476, 850, "Energy · Spectral · VAD", ha="center", va="center",
            fontsize=4.4, color=PAL["sub"], zorder=4)
