"""MARS / Nature Medicine-aligned schematics embedding REAL open-source RAVDESS video frames,
real log-Mel spectrograms & live FaVoR-VA spatial attention maps across Figs. 1, 2, 3, and 5.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image

import common as C

LOCAL_MAT = C.ROOT / "OUTPUT/figs/本地素材/素材"
DEMO_NPZ = C.ROOT / "OUTPUT/interpretability/open_demo_assets.npz"
FACE68_JSON = C.ROOT / "OUTPUT/interpretability/mean_face68_patch7.json"

# Unified Fig. 1b pastel spectrum imported directly from common.py (zero mismatched hues)
U = C.UNI
PAL = dict(
    peach="#F4D3CE",        # Soft coral-rose trapezoid (V-A Adapter / FaVoR hub)
    blue_t="#CBEAEA",       # Soft aqua-teal trapezoid (FaVoR-V)
    amber_t="#FBE8C8",      # Soft peach-butter trapezoid (FaVoR-A)
    lav_t="#ECE2F2",        # Soft lavender trapezoid (Predictor / MIL)
    sage_t="#DDF0D8",       # Soft mint-sage box (FACS prior)
    zone_blue=U["zone_aqua"],
    zone_cream=U["zone_cream"],
    zone_rose=U["zone_rose"],
    coral=U["coral_deep"],  # Signature deep rose-coral accent (#C85C58)
    steel=U["aqua_deep"],   # Deep aqua-teal accent (#4A939A)
    sky=U["aqua_mid"],      # Mid aqua-teal (#72B9BD)
    orange=U["peach_deep"], # Warm peach-ochre accent (#BF834E)
    sage=U["sage_deep"],    # Deep sage-mint accent (#588E56)
    orchid=U["lavender_deep"],  # Deep lavender accent (#8A6B9E)
    ink=U["ink"],
    sub=U["sub"],
    arrow="#555555",
)

SPEC_CMAP = C.SPEC_CMAP

_FACE68_POLYLINES = [
    (list(range(0, 17)), False), (list(range(17, 22)), False), (list(range(22, 27)), False),
    (list(range(27, 31)), False), (list(range(31, 36)), False), (list(range(36, 42)), True),
    (list(range(42, 48)), True), (list(range(48, 60)), True), (list(range(60, 68)), True),
]


@lru_cache(maxsize=1)
def _load_demo():
    d = np.load(DEMO_NPZ, allow_pickle=False)
    return {k: d[k] for k in d.files}


@lru_cache(maxsize=1)
def _load_face68_unit() -> np.ndarray:
    pts = np.asarray(json.loads(FACE68_JSON.read_text(encoding="utf-8"))["coords_68x2"], dtype=float)
    return (pts + 0.5) / 7.0


def _rbox(ax, x, y, w, h, fc, ec="none", r=8, lw=0.6, ls="-", z=2):
    p = FancyBboxPatch((x + r, y + r), max(1, w - 2 * r), max(1, h - 2 * r),
                       boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color=None, lw=1.05, ls="-", rad=0.0, scale=7.8, style="-|>", z=6):
    arr = FancyArrowPatch((x0, y0), (x1, y1),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle=f"{style},head_length=0.52,head_width=0.30",
                          color=color or PAL["arrow"], lw=lw, ls=ls,
                          mutation_scale=scale, zorder=z)
    ax.add_patch(arr)
    return arr


def _trapezoid_net(ax, x, y, w, h, fc, node_c1=None, node_c2=None,
                   label="", sub=None, fs=5.8, taper=0.15, direction="right", z=3):
    """Exact MARS Fig. 2a/3a/5 borderless flat tapered trapezoid with internal 3-layer node graph.
    Supports direction in ('right', 'left', 'down', 'vertical')."""
    node_c1 = node_c1 or PAL["coral"]
    node_c2 = node_c2 or PAL["orange"]
    if direction == "down":
        verts = [(x, y), (x + w, y), (x + w * (1 - taper), y + h), (x + w * taper, y + h)]
        n_layers = [5, 4, 3]
        ax.add_patch(Polygon(verts, closed=True, fc=fc, ec="none", zorder=z))
        ys = [y + h * 0.20, y + h * 0.50, y + h * 0.80]
        pts = []
        for ly, n in zip(ys, n_layers):
            frac = (ly - y) / max(h, 1e-6)
            pad = w * (0.14 + taper * frac)
            pts.append([(lx, ly) for lx in np.linspace(x + pad, x + w - pad, n)])
    else:
        if direction == "right":
            verts = [(x, y), (x + w, y + h * taper), (x + w, y + h * (1 - taper)), (x, y + h)]
            n_layers = [5, 4, 3]
        elif direction == "left":
            verts = [(x, y + h * taper), (x + w, y), (x + w, y + h), (x, y + h * (1 - taper))]
            n_layers = [3, 4, 5]
        else:
            verts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            n_layers = [4, 3, 4]
        ax.add_patch(Polygon(verts, closed=True, fc=fc, ec="none", zorder=z))
        xs = [x + w * 0.16, x + w * 0.50, x + w * 0.84]
        pts = []
        for lx, n in zip(xs, n_layers):
            frac = (lx - x) / max(w, 1e-6)
            pad = h * (0.14 + (taper * frac if direction == "right" else taper * (1 - frac)))
            pts.append([(lx, ly) for ly in np.linspace(y + pad, y + h - pad, n)])

    for l0, l1 in zip(pts[:-1], pts[1:]):
        for p0 in l0:
            for p1 in l1:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#777777", lw=0.36, alpha=0.34, zorder=z + 0.4)
    rad = min(w, h) * 0.044
    col_seq = [node_c1, "#9BA8B4", node_c2]
    for li, layer in enumerate(pts):
        for px, py in layer:
            ax.add_patch(Circle((px, py), rad, fc=col_seq[li], ec="white", lw=0.3, alpha=0.86, zorder=z + 0.8))

    if label:
        ax.text(x + w / 2, y + h + 14, label, ha="center", va="top",
                fontsize=fs, fontweight="normal", color=PAL["ink"], zorder=z + 2)
        if sub:
            ax.text(x + w / 2, y + h + 30, sub, ha="center", va="top",
                    fontsize=fs * 0.78, color=PAL["sub"], zorder=z + 2)


def _real_face_stack(ax, x, y, w, h, clip_idx=0, n=3, masked=False, attention=False,
                     landmarks=False, z=3):
    """Draw real studio RAVDESS face frame(s) stacked with MARS Fig. 5 perspective offset."""
    demo = _load_demo()
    frames = demo["stack3_frames"][clip_idx] if n > 1 else [demo["peak_frames"][clip_idx]]
    step = min(w, h) * 0.09 if n > 1 else 0.0
    fw, fh = w - (n - 1) * step, h - (n - 1) * step

    for i in range(n - 1, -1, -1):
        fx, fy = x + i * step, y + i * step
        img = frames[min(i, len(frames) - 1)].copy()
        if masked and i == 0:
            # Real dark rectangular patch cutouts matching MARS Fig. 5 Masked image!
            H_i, W_i = img.shape[:2]
            for (r0, r1, c0, c1) in [(0.12, 0.34, 0.50, 0.78), (0.48, 0.70, 0.14, 0.40), (0.64, 0.86, 0.56, 0.82)]:
                img[int(H_i * r0):int(H_i * r1), int(W_i * c0):int(W_i * c1)] = 32
        ax.imshow(img, extent=(fx, fx + fw, fy + fh, fy), aspect="auto", interpolation="bilinear", zorder=z + (n - i) * 0.3)
        ax.add_patch(Rectangle((fx, fy), fw, fh, fc="none", ec="#444444", lw=0.55, zorder=z + (n - i) * 0.3 + 0.1))

    if attention:
        sp = demo["attn_4x7x7"][clip_idx]
        q1 = sp[0] / max(float(sp[0].max()), 1e-5)
        q2 = sp[1] / max(float(sp[1].max()), 1e-5)
        q3 = sp[2] / max(float(sp[2].max()), 1e-5)
        # Soft Fig. 1b blend: Q1 sage (#8BC082), Q2 aqua (#72B9BD), Q3 coral-rose (#D67583)
        ov = np.zeros((7, 7, 4), dtype=np.float32)
        ov[..., 0] = np.clip(q3 * 0.84 + q1 * 0.54 + q2 * 0.45, 0, 1)
        ov[..., 1] = np.clip(q1 * 0.76 + q2 * 0.73 + q3 * 0.45, 0, 1)
        ov[..., 2] = np.clip(q2 * 0.75 + q1 * 0.51 + q3 * 0.51, 0, 1)
        ov[..., 3] = np.clip(np.maximum.reduce([q1, q2, q3]) * 0.62, 0, 0.64)
        ax.imshow(ov, extent=(x, x + fw, y + fh, y), aspect="auto", interpolation="bicubic", zorder=z + n * 0.3 + 0.5)

    if landmarks:
        u68 = _load_face68_unit()
        px = x + u68[:, 0] * fw
        py = y + u68[:, 1] * fh
        ax.scatter(px, py, s=max(1.2, fw / 36.0), c=U["sage"], edgecolors=U["sage_deep"],
                   linewidths=0.25, alpha=0.95, zorder=z + n * 0.3 + 0.8)
        ax.plot([px[36], px[45]], [py[36], py[45]], color=PAL["coral"], lw=0.65, ls="--", zorder=z + n * 0.3 + 0.7)


def _real_spec(ax, x, y, w, h, clip_idx=0, masked=False, vad=False, z=3):
    """Draw real RAVDESS log-Mel spectrogram (+ optional time-span mask or VAD contour)."""
    demo = _load_demo()
    spec = demo["specs_48x160"][clip_idx].copy()
    if masked:
        T = spec.shape[1]
        for t0, t1 in [(0.14, 0.36), (0.64, 0.84)]:
            spec[:, int(T * t0):int(T * t1)] = 0.08
    ax.imshow(spec, extent=(x, x + w, y + h, y), origin="lower", aspect="auto",
              cmap=SPEC_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", zorder=z)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#444444", lw=0.55, zorder=z + 0.8))
    if masked:
        for t0, t1 in [(0.14, 0.36), (0.64, 0.84)]:
            ax.add_patch(Rectangle((x + w * t0, y), w * (t1 - t0), h, fc="#2B2B2B", ec="none", alpha=0.55, zorder=z + 0.5))
    if vad:
        vd = demo["vad_160"][clip_idx]
        xs = np.linspace(x, x + w, len(vd))
        ys = y + h - vd * h * 0.78 - h * 0.08
        ax.plot(xs, ys, color="#1A1A1A", lw=0.9, zorder=z + 0.7)


def _real_wave(ax, x, y, w, h, clip_idx=0, color=None, vad=False, lw=0.65, z=4):
    demo = _load_demo()
    wv = demo["waves_1000"][clip_idx]
    xs = np.linspace(x, x + w, len(wv))
    ys = y + h / 2 - wv * (h * 0.44)
    ax.plot([x, x + w], [y + h / 2, y + h / 2], color="#D4D8DE", lw=0.35, zorder=z - 1)
    if vad:
        vd = demo["vad_160"][clip_idx]
        vx = np.linspace(x, x + w, len(vd))
        ax.fill_between(vx, y + h * 0.06, y + h * 0.94, where=(vd > 0.35),
                        color=U["butter"], alpha=0.72, lw=0, zorder=z - 0.5)
    ax.plot(xs, ys, color=color or PAL["steel"], lw=lw, zorder=z)


def _token_bar(ax, x, y, w, h, n_seg, fc, ec="#333333", masked=(), lw=0.45, horizontal=False, z=4):
    if horizontal:
        sw = w / n_seg
        for i in range(n_seg):
            c = "#9FA7B2" if i in masked else fc
            ax.add_patch(Rectangle((x + i * sw, y), sw, h, fc=c, ec=ec, lw=lw, zorder=z))
    else:
        sh = h / n_seg
        for i in range(n_seg):
            c = "#9FA7B2" if i in masked else fc
            ax.add_patch(Rectangle((x, y + i * sh), w, sh, fc=c, ec=ec, lw=lw, zorder=z))


def _circumplex_plot(ax, cx, cy, w, h, z=3, compact=False):
    x0, y0 = cx - w / 2, cy - h / 2
    ax.plot([x0, x0 + w], [cy, cy], color="#888888", lw=0.5, zorder=z)
    ax.plot([cx, cx], [y0, y0 + h], color="#888888", lw=0.5, zorder=z)
    ax.add_patch(Circle((cx, cy), min(w, h) * 0.42, fc="none", ec="#CCCCCC", lw=0.45, ls="--", zorder=z))
    rng = np.random.default_rng(5)
    for dx, dy, col, lbl in [
        (0.28, -0.24, U["rose_mid"], "Happy"), (-0.26, -0.26, U["peach_mid"], "Angry"),
        (-0.30, 0.24, U["aqua_mid"], "Sad"), (0.26, 0.24, U["sage_mid"], "Calm"), (0.0, 0.0, U["lavender_mid"], ""),
    ]:
        px = cx + dx * w + rng.normal(0, w * 0.04, 6)
        py = cy + dy * h + rng.normal(0, h * 0.04, 6)
        ax.scatter(px, py, s=4.5 if compact else 7.2, c=col, alpha=0.85, edgecolors=C.darken(col, 0.72), linewidths=0.22, zorder=z + 1)
        if not compact and lbl:
            ax.text(cx + dx * w * 1.32, cy + dy * h * 1.34, lbl, ha="center", va="center", fontsize=3.9, color="#333333", zorder=z + 2)


def _risk_bars(ax, x, y, w, h, z=3, compact=False):
    items = [("Overall", 0.88, U["coral_deep"]), ("Depr.", 0.76, U["rose_mid"]), ("Anx.", 0.64, U["peach_mid"]), ("Suic.", 0.81, U["lavender_mid"])] if not compact else \
            [("O", 0.86, U["coral_deep"]), ("D", 0.74, U["rose_mid"]), ("A", 0.62, U["peach_mid"]), ("S", 0.80, U["lavender_mid"])]
    n = len(items)
    lbl_w = w * (0.28 if not compact else 0.18)
    bx, bw = x + lbl_w, w - lbl_w - 4
    row_h = h / n
    bh = row_h * 0.54
    thr_x = bx + bw * 0.55
    ax.plot([thr_x, thr_x], [y + 2, y + h - 2], color="#666666", lw=0.55, ls=(0, (2.5, 2)), zorder=z + 2)
    for i, (lbl, val, col) in enumerate(items):
        ry = y + i * row_h + (row_h - bh) / 2
        ax.text(bx - 5, ry + bh / 2, lbl, ha="right", va="center", fontsize=4.2 if not compact else 3.6, color="#222222", zorder=z + 1)
        ax.add_patch(Rectangle((bx, ry), bw, bh, fc="#F2F4F7", ec="none", zorder=z))
        ax.add_patch(Rectangle((bx, ry), bw * val, bh, fc=col, ec="#333333", lw=0.4, zorder=z + 1))


def _embed_png(ax, png_path: Path, x0: float, y0: float, x1: float, y1: float, z: int = 2):
    if not png_path.exists():
        return False
    im = np.asarray(Image.open(png_path).convert("RGBA"))
    ih, iw = im.shape[:2]
    scale = min((x1 - x0) / iw, (y1 - y0) / ih)
    nw, nh = iw * scale, ih * scale
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.imshow(im, extent=(cx - nw / 2, cx + nw / 2, cy + nh / 2, cy - nh / 2), aspect="auto", interpolation="bilinear", zorder=z)
    return True


# ----------------------------------------------------------------------------- Fig. 1a & 1d
def draw_fig1_panel_a(cv):
    """Fig. 1a: Clinical Acquisition + 29 Open Corpora (real RAVDESS faces & specs) -> FaVoR -> Downstream Tasks."""
    cv.gradient_rounded(18, 18, 885, 675, U["zone_aqua"], U["lavender_tint"], ec="#D4D9DC", r=26, lw=0.55, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1210, 18, 1879, 675, U["rose_tint"], U["peach_tint"], ec="#DFD0CF", r=26, lw=0.55, ls=(0, (4, 3)), z=-4)

    cv.text(452, 42, "Private Clinical Data Acquisition (N = 1,208)", fontsize=5.9, weight="bold", color=PAL["ink"], zorder=2)
    steps = [
        (36, 286, LOCAL_MAT / "采集v3.png", "AV Reading Task"),
        (326, 576, LOCAL_MAT / "自评量表v5.png", "Self-Report Scales"),
        (616, 866, LOCAL_MAT / "面诊v3.png", "DSM-5 Diagnosis"),
    ]
    for i, (sx0, sx1, img_p, lbl) in enumerate(steps):
        cv.rounded(sx0, 62, sx1, 278, fc="white", ec="#DFE2E4", r=12, lw=0.55, z=0)
        _embed_png(cv.px, img_p, sx0 + 12, 68, sx1 - 12, 244, z=1)
        cv.text((sx0 + sx1) / 2, 261, lbl, fontsize=4.9, color=PAL["ink"], zorder=2)
        if i < 2:
            _arrow(cv.px, sx1 + 5, 170, sx1 + 35, 170, color=PAL["coral"], lw=1.2, scale=7.8, z=4)

    cv.text(452, 304, "Open Multimodal Datasets (29 Public Corpora)", fontsize=5.8, weight="bold", color=PAL["ink"], zorder=2)
    pillars = [
        (36, 286, U["aqua_tint"], U["aqua_deep"], "General AV & Speech (9)",
         "VoxTube · VoxCeleb\nCN-CVS1 · CN-CVS2\nCN-CVS3 · CN-Celeb-AV\nHDTF · AISHELL-1\nMAGICDATA", "av"),
        (326, 576, U["sage_tint"], U["sage_deep"], "Open Emotion (14)",
         "MER2023 · MER24/25/26\nIEMOCAP · CREMA-D\nEmotionTalk · RAVDESS\nM3ED · ESD-Chinese\nCNSCED · ASVP-ESD\nEMOVIE · CSEMOTIONS\nEMNS · CASIA", "emo"),
        (616, 866, U["rose_tint"], U["rose_deep"], "Open Mental Health (6)",
         "AVEC2014 · PDCH\nCMDC · Androids\nMODMA · EATD-Corpus", "mh"),
    ]
    for px0, px1, fc, dk, title, ds_list, kind in pillars:
        cv.rounded(px0, 326, px1, 656, fc="white", ec="#DDE1E4", r=12, lw=0.6, z=0)
        cv.rounded(px0 + 10, 336, px1 - 10, 374, fc=fc, ec="none", r=7, z=1)
        cv.text((px0 + px1) / 2, 355, title, fontsize=4.8, weight="bold", color=dk, zorder=2)
        cx_p = (px0 + px1) / 2
        if kind == "av":
            _real_face_stack(cv.px, px0 + 24, 386, 74, 72, clip_idx=4, n=2, z=2)
            _real_spec(cv.px, px0 + 112, 392, 114, 58, clip_idx=4, vad=True, z=2)
            cv.text(cx_p, 558, ds_list, fontsize=4.45, color=PAL["ink"], linespacing=1.42, zorder=2)
        elif kind == "emo":
            for k in range(3):
                _real_face_stack(cv.px, px0 + 22 + k * 70, 388, 62, 62, clip_idx=k, n=1, z=2)
            cv.text(cx_p, 556, ds_list, fontsize=4.2, color=PAL["ink"], linespacing=1.34, zorder=2)
        else:
            _real_wave(cv.px, px0 + 22, 394, 102, 52, clip_idx=1, color=PAL["coral"], vad=True, lw=0.75, z=2)
            _risk_bars(cv.px, px0 + 132, 392, 98, 56, z=2, compact=True)
            cv.text(cx_p, 556, ds_list, fontsize=4.55, color=PAL["ink"], linespacing=1.55, zorder=2)

    # Center mosaic (using Fig. 1b pastel stops!) + MARS-style FaVoR circular hub
    rng = np.random.default_rng(7)
    mosaic_cols = [U["aqua"], U["sage"], U["peach"], U["coral"], U["rose"], U["lavender"]]
    for col_i, x in enumerate(range(898, 1012, 34)):
        for y in range(130 + col_i * 22, 560 - col_i * 22, 42):
            if rng.random() < 0.65 - col_i * 0.05:
                s = float(rng.integers(18, 26))
                mc = mosaic_cols[(col_i + int(y // 42)) % len(mosaic_cols)]
                cv.px.add_patch(Rectangle((x + rng.integers(-3, 3), y + rng.integers(-3, 3)),
                                          s, s, fc=mc, ec="none", alpha=max(0.32, 0.80 - col_i * 0.08), zorder=-3))
    cv.px.add_patch(Circle((1098, 346), 92, fc="white", ec=U["rose"], lw=3.6, zorder=1))
    _trapezoid_net(cv.px, 1034, 286, 128, 120, fc=U["rose_tint"], node_c1=PAL["coral"], node_c2=PAL["sky"],
                   label="", taper=0.0, direction="vertical", z=2)
    cv.text(1098, 346, "FaVoR", fontsize=9.0, weight="bold", color=PAL["ink"], zorder=4)
    _arrow(cv.px, 1192, 346, 1216, 346, color=PAL["coral"], lw=1.35, scale=8.5, z=5)

    # Right 2x2 Downstream Tasks
    cv.text(1544, 46, "Downstream Tasks", fontsize=6.0, weight="bold", color=PAL["ink"], zorder=2)
    cv.rounded(1232, 76, 1532, 356, fc="white", ec="#E0D5D5", r=14, lw=0.65, z=0)
    cv.text(1382, 106, "Affective Categories", fontsize=5.4, color=PAL["ink"], zorder=2)
    _circumplex_plot(cv.px, 1382, 232, 198, 170, z=2, compact=False)

    cv.rounded(1556, 76, 1856, 356, fc="white", ec="#E0D5D5", r=14, lw=0.65, z=0)
    cv.text(1706, 106, "Affective Intensity", fontsize=5.4, color=PAL["ink"], zorder=2)
    for k, (lbl, frac, col) in enumerate([("Valence", 0.78, U["rose_mid"]), ("Arousal", 0.56, U["peach_mid"]), ("Dominance", 0.68, U["aqua_mid"])]):
        by = 166 + k * 56
        cv.text(1656, by, lbl, ha="right", fontsize=4.8, color=PAL["ink"], zorder=2)
        cv.px.add_patch(Rectangle((1668, by - 11), 162, 22, fc="#F2F4F7", ec="none", zorder=1))
        cv.px.add_patch(Rectangle((1668, by - 11), 162 * frac, 22, fc=col, ec="#333333", lw=0.4, zorder=2))

    cv.rounded(1232, 380, 1532, 652, fc="white", ec="#E0D5D5", r=14, lw=0.65, z=0)
    cv.text(1382, 410, "Psychiatric Syndromes", fontsize=5.4, color=PAL["ink"], zorder=2)
    for k, (t_lbl, t_fc) in enumerate([("Depression", U["rose_tint"]), ("Anxiety", U["peach_tint"]),
                                       ("Suicidal Ideation", U["lavender_tint"]), ("Sleep & Somatic", U["sage_tint"])]):
        ty = 450 + k * 46
        cv.rounded(1270, ty, 1494, ty + 34, fc=t_fc, ec="#D4D8DC", r=6, lw=0.45, z=1)
        cv.text(1382, ty + 17, t_lbl, fontsize=4.75, color=PAL["ink"], zorder=2)

    cv.rounded(1556, 380, 1856, 652, fc="white", ec="#E0D5D5", r=14, lw=0.65, z=0)
    cv.text(1706, 410, "Clinical Risk Screening", fontsize=5.4, color=PAL["ink"], zorder=2)
    _risk_bars(cv.px, 1574, 444, 260, 160, z=2, compact=False)
    cv.text(1706, 624, "Calibrated probability (90% spec. cutoff)", fontsize=4.15, color=PAL["sub"], style="italic", zorder=3)


def draw_fig1_panel_d(cv):
    """Fig. 1d: Moved UP into y: 1020..1582 with rotated top-to-bottom vertical flow for clean harmony."""
    ax = cv.box(735, 1020, 1122, 1582)
    W, H = 387, 562
    ax.text(W / 2, 16, "Cross-Modal PG-AVJEPA", ha="center", va="center", fontsize=5.7, weight="bold", color=PAL["ink"], zorder=3)

    # Top: Real Global (6 s) & Local (2x2 s) views side by side
    _real_spec(ax, 10, 38, 174, 28, clip_idx=0, vad=True, z=3)
    for k in range(3):
        _real_face_stack(ax, 12 + k * 58, 72, 52, 52, clip_idx=k, n=1, z=3)
    ax.text(97, 136, "Global (6 s)", ha="center", va="center", fontsize=4.6, color=PAL["ink"], zorder=4)

    _real_spec(ax, 203, 38, 174, 28, clip_idx=1, masked=True, z=3)
    for k in range(3):
        _real_face_stack(ax, 205 + k * 58, 72, 52, 52, clip_idx=k + 1, n=1, masked=True, z=3)
    ax.text(290, 136, "Local (2×2 s) · masked", ha="center", va="center", fontsize=4.6, color=PAL["ink"], zorder=4)

    # Downward arrows from inputs -> side-by-side downward encoders (ROTATED 90 deg!)
    _arrow(ax, 97, 148, 97, 178, color=PAL["steel"], lw=0.95, scale=7.0)
    _arrow(ax, 290, 148, 290, 178, color=PAL["orange"], lw=0.95, scale=7.0)
    _arrow(ax, 132, 148, 255, 178, color="#888888", lw=0.65, ls=(0, (2.5, 2)), scale=5.8)
    _arrow(ax, 255, 148, 132, 178, color="#888888", lw=0.65, ls=(0, (2.5, 2)), scale=5.8)

    # Side-by-side downward trapezoids: FaVoR-V (left) & FaVoR-A (right)
    _trapezoid_net(ax, 22, 184, 150, 84, fc=PAL["blue_t"], node_c1=PAL["steel"], node_c2=PAL["sky"],
                   label="", taper=0.14, direction="down", z=3)
    ax.text(97, 276, "FaVoR-V (ViT-L)", ha="center", va="top", fontsize=4.8, color=PAL["ink"], zorder=5)

    _trapezoid_net(ax, 215, 184, 150, 84, fc=PAL["amber_t"], node_c1=PAL["orange"], node_c2=U["peach_mid"],
                   label="", taper=0.14, direction="down", z=3)
    ax.text(290, 276, "FaVoR-A (Audio-L)", ha="center", va="top", fontsize=4.8, color=PAL["ink"], zorder=5)

    # Downward arrows -> horizontal token strips (ROTATED 90 deg!)
    _arrow(ax, 97, 296, 97, 318, color=PAL["steel"], lw=0.9, scale=6.6)
    _arrow(ax, 290, 296, 290, 318, color=PAL["orange"], lw=0.9, scale=6.6)
    _token_bar(ax, 30, 322, 134, 18, 6, PAL["blue_t"], "#333333", masked=(1, 4), lw=0.42, horizontal=True, z=4)
    _token_bar(ax, 223, 322, 134, 18, 6, PAL["amber_t"], "#333333", masked=(2,), lw=0.42, horizontal=True, z=4)

    # Converging downward arrows -> horizontal Bi-Cross V-A Adapter trapezoid
    _arrow(ax, 97, 344, 158, 372, color=PAL["coral"], lw=0.95, scale=7.0)
    _arrow(ax, 290, 344, 229, 372, color=PAL["coral"], lw=0.95, scale=7.0)

    _trapezoid_net(ax, 54, 376, 279, 72, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orchid"],
                   label="", taper=0.12, direction="down", z=3)
    ax.text(W / 2, 412, "Bi-Cross V–A Adapter", ha="center", va="center",
            fontsize=5.2, weight="bold", color=PAL["ink"],
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.72), zorder=5)

    # Downward arrow -> horizontal fused latent tokens -> MSE + SIGReg
    _arrow(ax, W / 2, 452, W / 2, 474, color=PAL["coral"], lw=0.95, scale=7.0)
    _token_bar(ax, 68, 478, 251, 18, 8, PAL["lav_t"], "#333333", lw=0.42, horizontal=True, z=4)
    _arrow(ax, W / 2, 498, W / 2, 518, color=PAL["steel"], lw=0.9, scale=6.8)

    _rbox(ax, 56, 520, 275, 34, U["aqua_tint"], U["aqua_deep"], r=6, lw=0.75, z=3)
    ax.text(W / 2, 537, "Latent MSE + Dual-level SIGReg", ha="center", va="center",
            fontsize=4.75, weight="bold", color=PAL["ink"], zorder=4)


# ----------------------------------------------------------------------------- Fig. 2a
def draw_fig2_panel_a(cv):
    """Fig. 2a: Exact MARS Fig. 2a minimalism with real RAVDESS frames + spectrogram & peach trapezoid."""
    ax = cv.box(46, 22, 815, 396)
    W, H = 769, 374
    ax.text(W / 2, 18, "Multi-Clip Instance-8 MIL Screening Workflow", ha="center", va="center",
            fontsize=6.1, color=PAL["ink"], zorder=3)

    # Real multi-frame video + real log-Mel spectrogram
    _real_face_stack(ax, 22, 74, 108, 102, clip_idx=4, n=3, z=3)
    _real_spec(ax, 18, 184, 116, 40, clip_idx=4, vad=True, z=3)
    ax.text(76, 242, "Reading session", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=4)

    _arrow(ax, 142, 154, 178, 154, lw=1.05)
    # x8 Clips real mini stack
    for k in range(2, -1, -1):
        off = k * 8
        _rbox(ax, 184 + off, 94 - off * 0.5, 84, 122, "#FFFFFF", "#888888", r=3, lw=0.55, z=2 + (2 - k) * 0.2)
    _real_face_stack(ax, 196, 102, 60, 60, clip_idx=0, n=1, z=4)
    _real_wave(ax, 194, 168, 64, 36, clip_idx=0, color=PAL["steel"], vad=True, lw=0.65, z=4)
    ax.text(226, 242, "×8 Clips", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=5)

    _arrow(ax, 294, 154, 330, 154, lw=1.05)
    _trapezoid_net(ax, 334, 96, 126, 110, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orange"],
                   label="FaVoR-VA", sub="Backbone", fs=5.4, taper=0.14, direction="right", z=3)

    _arrow(ax, 466, 152, 496, 152, lw=1.05)
    wts = [0.32, 0.82, 0.48, 0.94, 0.36, 0.70, 0.54, 0.62]
    ax.plot([502, 626], [202, 202], color="#222222", lw=0.6, zorder=3)
    for i, wt in enumerate(wts):
        bh = 74 * wt
        ax.add_patch(Rectangle((506 + i * 15, 202 - bh), 11, bh, fc=U["lavender"], ec="#333333", lw=0.4, zorder=4))
    ax.text(564, 226, "MIL ($\\alpha_1 \\dots \\alpha_8$)", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=4)

    _arrow(ax, 632, 152, 658, 152, color=PAL["coral"], lw=1.05)
    _risk_bars(ax, 662, 106, 98, 96, z=3, compact=True)
    ax.text(712, 226, "Clinical risk", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=5)
    ax.text(712, 244, "13 endpoints", ha="center", va="center", fontsize=4.3, color=PAL["sub"], zorder=5)


# ----------------------------------------------------------------------------- Fig. 3a
def draw_fig3_panel_a(cv):
    """Fig. 3a: Pure MARS Fig. 3a style with real RAVDESS video stack + real spectrogram."""
    ax = cv.box(160, 10, 1900, 348)

    _real_face_stack(ax, 54, 30, 114, 96, clip_idx=0, n=3, attention=True, z=3)
    ax.text(111, 140, "Video (8 FPS)", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=4)

    _real_spec(ax, 38, 192, 146, 74, clip_idx=0, vad=True, z=3)
    ax.text(111, 284, "Audio (16 kHz)", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=4)

    _arrow(ax, 196, 78, 272, 78, lw=1.1)
    _arrow(ax, 196, 228, 272, 228, lw=1.1)

    _trapezoid_net(ax, 278, 28, 206, 100, fc=PAL["blue_t"], node_c1=PAL["steel"], node_c2=PAL["sky"],
                   label="FaVoR-V (ViT-L)", fs=5.6, taper=0.14, direction="right", z=3)
    _trapezoid_net(ax, 278, 180, 206, 100, fc=PAL["amber_t"], node_c1=PAL["orange"], node_c2=U["peach_mid"],
                   label="FaVoR-A (Audio-L)", fs=5.6, taper=0.14, direction="right", z=3)

    _arrow(ax, 492, 78, 558, 78, lw=1.1)
    _arrow(ax, 492, 228, 558, 228, lw=1.1)
    _token_bar(ax, 566, 34, 28, 92, 6, PAL["blue_t"], "#333333", lw=0.45, z=4)
    _token_bar(ax, 566, 184, 28, 92, 6, PAL["amber_t"], "#333333", lw=0.45, z=4)

    _arrow(ax, 602, 154, 672, 154, lw=1.15)
    _trapezoid_net(ax, 678, 46, 160, 216, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orchid"],
                   label="", taper=0.12, direction="right", z=3)
    ax.text(758, 154, "Bi-Cross\nV–A Adapter", ha="center", va="center", fontsize=5.9, color=PAL["ink"], linespacing=1.18, zorder=5)

    _arrow(ax, 846, 154, 912, 154, lw=1.15)
    _token_bar(ax, 920, 58, 32, 192, 8, U["rose_tint"], "#333333", lw=0.45, z=4)

    _arrow(ax, 960, 124, 1068, 86, color=PAL["steel"], lw=1.15)
    _arrow(ax, 960, 184, 1068, 224, color=PAL["coral"], lw=1.15)

    _rbox(ax, 1076, 48, 182, 76, PAL["blue_t"], "none", r=6, lw=0.0, z=3)
    ax.text(1167, 86, "Linear Head", ha="center", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)

    _rbox(ax, 1076, 186, 182, 76, PAL["lav_t"], "none", r=6, lw=0.0, z=3)
    ax.text(1167, 224, "MIL Head (×8)", ha="center", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)

    _arrow(ax, 1264, 86, 1344, 86, color=PAL["steel"], lw=1.15)
    _arrow(ax, 1264, 224, 1344, 224, color=PAL["coral"], lw=1.15)

    _circumplex_plot(ax, 1418, 86, 108, 92, z=3, compact=True)
    ax.text(1576, 86, "Affective benchmarks\n(15 public tasks)", ha="center", va="center",
            fontsize=5.3, color=PAL["ink"], linespacing=1.22, zorder=4)

    _risk_bars(ax, 1356, 174, 122, 100, z=3, compact=True)
    ax.text(1576, 224, "Clinical screening\n(13 mental tasks)", ha="center", va="center",
            fontsize=5.3, color=PAL["ink"], linespacing=1.22, zorder=4)


# ----------------------------------------------------------------------------- Fig. 5 (Exact MARS Fig. 5 Sibling!)
def draw_fig5_architecture(cv):
    """Fig. 5 (Full): 1-to-1 aesthetic sibling of MARS/fig-05.webp for PG-AVJEPA (1633 x 960).
    Borderless soft pastel zones, real RAVDESS faces & spectrograms (clean + masked + landmarks),
    flat peach/blue trapezoids, Gaussian SIGReg bell curves, circular cross-modal alignment diagram,
    and bottom EMA/Anchor strip with MARS double-headed weight-sharing arrows & arrow legend."""
    ax = cv.box(0, 0, 1633, 960)

    # Subtle MARS Fig. 5 canvas background zones (top main canvas + bottom rose EMA strip + bottom-right legend)
    ax.add_patch(Rectangle((0, 0), 1633, 624, fc=PAL["zone_cream"], ec="#E4E4E0", lw=0.5, zorder=0))
    ax.add_patch(Rectangle((8, 640), 1236, 312, fc=PAL["zone_rose"], ec="#E2D8D8", lw=0.6, zorder=0))
    ax.add_patch(Rectangle((1262, 640), 362, 312, fc="#FFFFFF", ec="#DDDDDD", lw=0.6, zorder=0))

    # ==================== TOP ROW (3 MARS-style borderless floating supervision zones) ====================
    # TOP-LEFT pale blue zone: Physical-prior supervision (mirrors MARS Fig. 5 "Metadata prediction")
    _rbox(ax, 14, 14, 514, 244, PAL["zone_blue"], "none", r=24, lw=0.0, z=1)
    ax.text(271, 240, "Physical-prior supervision", ha="center", va="center", fontsize=6.0, color=PAL["ink"], zorder=3)

    # Real RAVDESS face with 68-pt landmarks overlaid -> Facial geometry (16-dim)
    _real_face_stack(ax, 34, 42, 130, 130, clip_idx=0, n=1, landmarks=True, z=3)
    ax.text(99, 194, "Facial geometry\n(16-dim FACS)", ha="center", va="center", fontsize=4.8, color=PAL["ink"], linespacing=1.18, zorder=3)
    # Real RAVDESS spectrogram with VAD & energy -> Vocal prosody (6-dim)
    _real_spec(ax, 188, 56, 166, 98, clip_idx=0, vad=True, z=3)
    ax.text(271, 194, "Vocal prosody\n(6-dim STFT & VAD)", ha="center", va="center", fontsize=4.8, color=PAL["ink"], linespacing=1.18, zorder=3)
    # Compact FC heads (exact MARS Fig. 5 vertical grey FC pills!)
    _rbox(ax, 386, 46, 26, 56, "#DCE0E5", "none", r=5, z=3)
    ax.text(399, 74, "FC", ha="center", va="center", rotation=90, fontsize=4.6, color=PAL["ink"], zorder=4)
    _rbox(ax, 386, 122, 26, 56, "#DCE0E5", "none", r=5, z=3)
    ax.text(399, 150, "FC", ha="center", va="center", rotation=90, fontsize=4.6, color=PAL["ink"], zorder=4)
    _rbox(ax, 426, 56, 74, 36, U["sage"], "#333333", r=3, lw=0.5, z=3)
    ax.text(463, 74, "$f_{\\mathrm{geom}}$", ha="center", va="center", fontsize=5.2, color=PAL["ink"], zorder=4)
    _rbox(ax, 426, 132, 74, 36, U["aqua"], "#333333", r=3, lw=0.5, z=3)
    ax.text(463, 150, "$f_{\\mathrm{pros}}$", ha="center", va="center", fontsize=5.2, color=PAL["ink"], zorder=4)
    # Route facial geometry arrow cleanly above the spectrogram (zero crossing!)
    _arrow(ax, 386, 62, 166, 48, color=PAL["sage"], lw=1.05, rad=0.14, scale=6.8)
    _arrow(ax, 386, 142, 356, 124, color=PAL["steel"], lw=1.05, scale=6.8)

    # TOP-CENTER: Dual-level SIGReg Gaussian sampling (using exact Fig. 1b spectrum!)
    ax.text(742, 30, "Dual-level SIGReg ($\\mathcal{N}(0, I)$)", ha="center", va="center", fontsize=5.8, color=PAL["ink"], zorder=3)
    gx = np.linspace(586, 898, 220)
    bell_specs = [(632, U["aqua_deep"]), (668, U["sage_deep"]), (706, U["lime_deep"]), (744, U["peach_deep"]),
                  (782, U["coral_deep"]), (820, U["rose_deep"]), (856, U["lavender_deep"])]
    ax.plot([580, 904], [148, 148], color="#888888", lw=0.55, zorder=2)
    for mu, col in bell_specs:
        gy = 148 - 76 * np.exp(-0.5 * ((gx - mu) / 14.0) ** 2)
        ax.plot(gx, gy, color=col, lw=1.15, zorder=3)
        ax.fill_between(gx, 148, gy, color=col, alpha=0.14, lw=0, zorder=2)
    # Checkerboard isotropic latent strip directly under Gaussian curves (MARS Fig. 5 signature!)
    ax.add_patch(Rectangle((614, 158), 256, 26, fc=U["aqua_tint"], ec=U["aqua_deep"], lw=0.65, zorder=3))
    for k in range(16):
        c_cell = U["aqua_mid"] if (k % 2 == 0) else U["aqua"]
        ax.add_patch(Rectangle((614 + k * 16, 158), 16, 13, fc=c_cell, ec="white", lw=0.3, zorder=4))
        c_cell2 = U["aqua"] if (k % 2 == 0) else U["aqua_mid"]
        ax.add_patch(Rectangle((614 + k * 16, 171), 16, 13, fc=c_cell2, ec="white", lw=0.3, zorder=4))
    ax.text(742, 204, "Token + clip full-rank regularization", ha="center", va="center", fontsize=4.8, color=PAL["sub"], zorder=3)

    # TOP-RIGHT pale aqua zone: Cross-modal & Global-Local Prediction (mirrors MARS Fig. 5 contrastive circle!)
    _rbox(ax, 956, 14, 662, 244, PAL["zone_blue"], "none", r=24, lw=0.0, z=1)
    ax.text(1287, 36, "Cross-modal & global–local latent prediction", ha="center", va="center", fontsize=6.0, color=PAL["ink"], zorder=3)

    # Left mini view (Global 6 s) -> aqua node; Right mini view (Local 2x2 s) -> sage node; Bottom -> coral-rose target
    _real_face_stack(ax, 982, 84, 78, 78, clip_idx=2, n=2, z=3)
    ax.text(1021, 176, "Global (6 s)", ha="center", va="center", fontsize=4.6, color=PAL["ink"], zorder=4)
    _arrow(ax, 1064, 122, 1146, 122, color="#222222", lw=1.2)
    ax.add_patch(Circle((1176, 122), 26, fc=U["aqua_mid"], ec="#222222", lw=0.75, zorder=4))
    ax.text(1176, 122, "$z_g$", ha="center", va="center", fontsize=5.6, color="white", weight="bold", zorder=5)

    _real_face_stack(ax, 1510, 84, 78, 78, clip_idx=3, n=2, masked=True, z=3)
    ax.text(1549, 176, "Local (2×2 s)", ha="center", va="center", fontsize=4.6, color=PAL["ink"], zorder=4)
    _arrow(ax, 1506, 122, 1424, 122, color="#222222", lw=1.2)
    ax.add_patch(Circle((1394, 122), 26, fc=U["sage"], ec="#222222", lw=0.75, zorder=4))
    ax.text(1394, 122, "$z_l$", ha="center", va="center", fontsize=5.6, color=PAL["ink"], weight="bold", zorder=5)

    ax.add_patch(Circle((1285, 206), 24, fc=U["coral_deep"], ec="#222222", lw=0.75, zorder=4))
    ax.text(1285, 206, "$z_{\\mathrm{EMA}}$", ha="center", va="center", fontsize=4.9, color="white", weight="bold", zorder=5)

    # Curved bidirectional prediction arrows
    _arrow(ax, 1196, 102, 1374, 102, color=PAL["orange"], lw=1.35, rad=-0.30, style="<->")
    ax.text(1285, 62, "Global ↔ Local", ha="center", va="center", fontsize=4.8, color=PAL["orange"], zorder=5)
    _arrow(ax, 1184, 148, 1262, 202, color=PAL["steel"], lw=1.35, rad=0.22)
    ax.text(1188, 198, "Predict V/A", ha="center", va="center", fontsize=4.6, color=PAL["steel"], zorder=5)
    _arrow(ax, 1386, 148, 1308, 202, color=PAL["coral"], lw=1.35, rad=-0.22)
    ax.text(1386, 198, "Token inv.", ha="center", va="center", fontsize=4.6, color=PAL["coral"], zorder=5)

    # ==================== MIDDLE MAIN FLOW (Online Masked PG-AVJEPA Stream) ====================
    _real_face_stack(ax, 34, 304, 124, 124, clip_idx=1, n=3, masked=True, z=3)
    _real_spec(ax, 30, 444, 132, 74, clip_idx=1, masked=True, z=3)
    ax.text(96, 542, "Masked video & speech", ha="center", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)
    ax.text(96, 562, "Staggered mask + dropout", ha="center", va="center", fontsize=4.6, color=PAL["sub"], zorder=4)

    _arrow(ax, 168, 366, 224, 366, color=PAL["coral"], lw=1.35)
    _arrow(ax, 168, 480, 224, 480, color=PAL["coral"], lw=1.35)

    _trapezoid_net(ax, 232, 294, 196, 110, fc=PAL["blue_t"], node_c1=PAL["steel"], node_c2=PAL["sky"],
                   label="", taper=0.15, direction="right", z=3)
    ax.text(330, 282, "FaVoR-V encoder (ViT-L)", ha="center", va="bottom", fontsize=5.1, color=PAL["ink"], zorder=5)
    _trapezoid_net(ax, 232, 434, 196, 110, fc=PAL["amber_t"], node_c1=PAL["orange"], node_c2=U["peach_mid"],
                   label="FaVoR-A encoder", sub="Audio-L · multi-layer", fs=5.2, taper=0.15, direction="right", z=3)

    _arrow(ax, 436, 349, 492, 349, color=PAL["coral"], lw=1.25)
    _arrow(ax, 436, 489, 492, 489, color=PAL["coral"], lw=1.25)

    # Structured Compression soft peach container
    _rbox(ax, 500, 300, 326, 256, U["peach_tint"], "none", r=20, z=1)
    _real_face_stack(ax, 524, 318, 86, 86, clip_idx=0, n=1, attention=True, z=3)
    _rbox(ax, 624, 336, 182, 48, U["sage"], "#333333", r=3, lw=0.5, z=3)
    ax.text(715, 360, "2D Gauss. queries (⊥Q₄)", ha="center", va="center", fontsize=4.8, color=PAL["ink"], zorder=4)
    _real_wave(ax, 522, 444, 90, 56, clip_idx=0, color=PAL["steel"], vad=True, lw=0.7, z=3)
    _rbox(ax, 624, 448, 182, 48, U["aqua"], "#333333", r=3, lw=0.5, z=3)
    ax.text(715, 472, "VAD window queries", ha="center", va="center", fontsize=4.8, color=PAL["ink"], zorder=4)
    ax.text(663, 576, "Structured token compression", ha="center", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)

    _arrow(ax, 576, 300, 488, 182, color=PAL["sage"], lw=1.15, rad=-0.12)
    _arrow(ax, 742, 300, 742, 218, color=PAL["coral"], lw=1.15)

    _arrow(ax, 834, 428, 886, 428, color=PAL["coral"], lw=1.35)
    _trapezoid_net(ax, 894, 316, 212, 224, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["steel"],
                   label="Bi-Cross V–A Adapter", sub="Cross-modal bottleneck", fs=5.6, taper=0.14, direction="right", z=3)

    _arrow(ax, 1114, 428, 1168, 428, color=PAL["coral"], lw=1.35)
    _token_bar(ax, 1176, 336, 34, 184, 8, U["rose_tint"], "#333333", lw=0.45, z=4)
    ax.text(1193, 542, "Fused latents", ha="center", va="center", fontsize=5.2, color=PAL["ink"], zorder=4)

    _arrow(ax, 1218, 428, 1272, 428, color=PAL["coral"], lw=1.35)
    _trapezoid_net(ax, 1280, 348, 160, 160, fc=PAL["lav_t"], node_c1=PAL["orchid"], node_c2=PAL["coral"],
                   label="Cross-modal\npredictor", fs=5.3, taper=0.14, direction="left", z=3)

    _arrow(ax, 1448, 428, 1496, 428, color=PAL["coral"], lw=1.35)
    _real_face_stack(ax, 1502, 338, 108, 108, clip_idx=0, n=1, attention=True, z=3)
    _real_spec(ax, 1502, 456, 108, 52, clip_idx=0, z=3)
    ax.text(1556, 542, "Predicted targets", ha="center", va="center", fontsize=5.4, color=PAL["ink"], zorder=4)
    _arrow(ax, 1193, 332, 1264, 232, color=PAL["steel"], lw=1.15, rad=-0.10)

    # ==================== BOTTOM STRIP: Stop-Gradient EMA Teacher & Frozen Anchor (V0, A0) ====================
    _real_face_stack(ax, 34, 678, 116, 116, clip_idx=1, n=3, masked=False, z=3)
    _real_spec(ax, 30, 806, 124, 68, clip_idx=1, masked=False, z=3)
    ax.text(92, 902, "Clean global view", ha="center", va="center", fontsize=5.5, color=PAL["ink"], zorder=4)

    _arrow(ax, 162, 774, 224, 774, color=PAL["orchid"], lw=1.35)
    _trapezoid_net(ax, 232, 696, 196, 154, fc=PAL["peach"], node_c1=PAL["steel"], node_c2=PAL["orange"],
                   label="EMA teacher encoders", sub="Stop-gradient (τ → 0.9995)", fs=5.4, taper=0.14, direction="right", z=3)

    _arrow(ax, 330, 594, 330, 688, color=PAL["orange"], lw=1.45, style="<->", scale=8.5)
    _arrow(ax, 663, 594, 663, 688, color=PAL["orange"], lw=1.45, style="<->", scale=8.5)
    _arrow(ax, 1000, 594, 1000, 688, color=PAL["orange"], lw=1.45, style="<->", scale=8.5)

    _arrow(ax, 436, 774, 494, 774, color=PAL["orchid"], lw=1.35)
    _rbox(ax, 502, 706, 322, 134, U["peach_tint"], "none", r=18, z=1)
    _rbox(ax, 526, 734, 124, 78, PAL["blue_t"], PAL["steel"], r=8, lw=0.65, z=3)
    ax.text(588, 764, "Frozen $V_0$", ha="center", va="center", fontsize=5.2, color=PAL["ink"], zorder=4)
    ax.text(588, 792, "Stage 2 anchor", ha="center", va="center", fontsize=4.3, color=PAL["sub"], zorder=4)
    _rbox(ax, 676, 734, 124, 78, PAL["amber_t"], PAL["orange"], r=8, lw=0.65, z=3)
    ax.text(738, 764, "Frozen $A_0$", ha="center", va="center", fontsize=5.2, color=PAL["ink"], zorder=4)
    ax.text(738, 792, "Stage 2 anchor", ha="center", va="center", fontsize=4.3, color=PAL["sub"], zorder=4)
    ax.text(663, 868, "Unimodal anchor fidelity ($\\mathcal{L}_{\\mathrm{anchor}}$)", ha="center", va="center",
            fontsize=5.4, color=PAL["ink"], zorder=4)

    _arrow(ax, 832, 774, 886, 774, color=PAL["orchid"], lw=1.35)
    _trapezoid_net(ax, 894, 700, 206, 146, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orchid"],
                   label="EMA V–A Adapter", sub="Target latents $z_{\\mathrm{EMA}}$", fs=5.4, taper=0.14, direction="right", z=3)

    _arrow(ax, 1108, 774, 1168, 774, color=PAL["orchid"], lw=1.35)
    _token_bar(ax, 1176, 702, 34, 144, 6, PAL["blue_t"], "#333333", lw=0.45, z=4)
    ax.text(1193, 868, "$z_{\\mathrm{EMA}}$", ha="center", va="center", fontsize=5.4, color=PAL["ink"], zorder=4)

    # ==================== BOTTOM-RIGHT LEGEND BOX (Exact MARS Fig. 5 signature!) ====================
    leg_specs = [
        (706, PAL["coral"], "->", "Online masked forward"),
        (794, PAL["orange"], "<->", "EMA & anchor alignment"),
        (882, PAL["orchid"], "->", "Stop-gradient target path"),
    ]
    for ly, lcol, lstyle, ltxt in leg_specs:
        if lstyle == "<->":
            _arrow(ax, 1326, ly - 32, 1326, ly + 32, color=lcol, lw=1.45, style="<->", scale=7.2)
        else:
            _arrow(ax, 1290, ly, 1364, ly, color=lcol, lw=1.55, style="-|>", scale=8.2)
        ax.text(1386, ly, ltxt, ha="left", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)
