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

LOCAL_MAT = C.ROOT / "OUTPUT/figs/参考/本地素材/素材"
DEMO_NPZ = C.ROOT / "OUTPUT/interpretability/open_demo_assets.npz"
FACE68_JSON = C.ROOT / "OUTPUT/interpretability/mean_face68_patch7.json"

# Unified 4-primary master palette imported directly from common.py (zero external hues)
U = C.UNI
PAL = dict(
    peach=C.tint(C.C3, 0.48),    # Soft Coral-Rose trapezoid (V-A Adapter / FaVoR hub)
    blue_t=C.P1,                 # Soft Pastel Butter-Gold trapezoid (FaVoR-V -> Video)
    amber_t=C.P0,                # Soft Pastel Sky-Blue trapezoid (FaVoR-A -> Audio)
    lav_t=C.tint(C.grad4(0.16), 0.48),  # Soft Teal-Sage trapezoid (Predictor / MIL)
    sage_t=C.tint(C.C1, 0.42),   # Soft Sage box (FACS prior)
    zone_blue=U["zone_aqua"],
    zone_cream=U["zone_cream"],
    zone_rose=U["zone_rose"],
    coral=U["coral_deep"],       # Signature deep Coral-Rose accent
    steel=U["aqua_deep"],        # Deep Teal accent
    sky=U["aqua_mid"],           # Primary Teal
    orange=U["peach_deep"],      # Deep Apricot accent
    sage=U["sage_deep"],         # Deep Sage accent
    orchid=U["lavender_deep"],   # Deep Teal-Sage intermediate accent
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
                          arrowstyle=f"{style},head_length=0.45,head_width=0.28",
                          color=color or PAL["arrow"], lw=lw, ls=ls,
                          shrinkA=0, shrinkB=0,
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
    col_seq = [node_c1, "#A0A0A0", node_c2]
    for li, layer in enumerate(pts):
        for px, py in layer:
            ax.add_patch(Circle((px, py), rad, fc=col_seq[li], ec="white", lw=0.3, alpha=0.86, zorder=z + 0.8))

    if label:
        ax.text(x + w / 2, y + h + 14, label, ha="center", va="top",
                fontsize=fs, fontweight="normal", color=PAL["ink"], zorder=z + 2)
        if sub:
            ax.text(x + w / 2, y + h + 36, sub, ha="center", va="top",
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
        # Unified 4-primary soft blend: Q1 C1-Sage, Q2 C0-Teal, Q3 C3-Rose
        c_q1 = np.array(C.to_rgb(C.C1), dtype=np.float32)
        c_q2 = np.array(C.to_rgb(C.C0), dtype=np.float32)
        c_q3 = np.array(C.to_rgb(C.C3), dtype=np.float32)
        w_sum = np.maximum(q1 + q2 + q3, 1e-5)
        ov = np.zeros((7, 7, 4), dtype=np.float32)
        for ch in range(3):
            ov[..., ch] = np.clip((q1 * c_q1[ch] + q2 * c_q2[ch] + q3 * c_q3[ch]) / w_sum, 0, 1)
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
    ax.plot([x, x + w], [y + h / 2, y + h / 2], color="#D8D8D8", lw=0.35, zorder=z - 1)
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
            c = "#A6A6A6" if i in masked else fc
            ax.add_patch(Rectangle((x + i * sw, y), sw, h, fc=c, ec=ec, lw=lw, zorder=z))
    else:
        sh = h / n_seg
        for i in range(n_seg):
            c = "#A6A6A6" if i in masked else fc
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
        ax.add_patch(Rectangle((bx, ry), bw, bh, fc="#F2F2F2", ec="none", zorder=z))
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
    cv.gradient_rounded(18, 18, 885, 675, U["zone_aqua"], U["sage_tint"], ec="#D8D8D8", r=26, lw=0.55, ls=(0, (4, 3)), z=-4)
    cv.gradient_rounded(1210, 18, 1879, 675, U["peach_tint"], U["rose_tint"], ec="#D8D8D8", r=26, lw=0.55, ls=(0, (4, 3)), z=-4)

    cv.text(452, 42, "Private Clinical Data Acquisition (N = 1,208)", fontsize=5.9, weight="bold", color=PAL["ink"], zorder=2)
    steps = [
        (36, 286, LOCAL_MAT / "采集v3.png", "AV Reading Task"),
        (326, 576, LOCAL_MAT / "自评量表v5.png", "Self-Report Scales"),
        (616, 866, LOCAL_MAT / "面诊v3.png", "DSM-5 Diagnosis"),
    ]
    for i, (sx0, sx1, img_p, lbl) in enumerate(steps):
        cv.rounded(sx0, 62, sx1, 278, fc="white", ec="#DDDDDD", r=12, lw=0.55, z=0)
        _embed_png(cv.px, img_p, sx0 + 12, 68, sx1 - 12, 244, z=1)
        cv.text((sx0 + sx1) / 2, 261, lbl, fontsize=4.9, color=PAL["ink"], zorder=2)
        if i < 2:
            _arrow(cv.px, sx1 + 6, 170, sx1 + 34, 170, color=PAL["coral"], lw=1.15, scale=7.2, z=4)

    cv.text(452, 292, "Open Multimodal Datasets (29 Public Corpora)", fontsize=5.7, weight="bold", color=PAL["ink"], zorder=2)
    # Compact modality text-color key right below the section title
    av_txt_col = C.UNI["coral_deep"]   # Deep Coral-Pink -> Audio-Visual (paired video + audio)
    aud_txt_col = C.UNI["aqua_deep"]   # Deep Sky-Blue -> Audio-only
    cv.text(320, 313, "● Audio-Visual (13)", fontsize=4.35, weight="bold", color=av_txt_col, zorder=2)
    cv.text(584, 313, "● Audio-only (16)", fontsize=4.35, weight="bold", color=aud_txt_col, zorder=2)

    mod_map = C.dataset_modality()
    mod_map.setdefault("Androids", "A")
    mod_map.setdefault("EATD", "A")

    def _draw_colored_ds_rows(cx_center, y_start, rows_list, dy, fs):
        for r_idx, items in enumerate(rows_list):
            yy = y_start + r_idx * dy
            if len(items) == 1:
                nm = items[0]
                col = av_txt_col if mod_map.get(nm, "A") == "AV" else aud_txt_col
                cv.text(cx_center, yy, nm, fontsize=fs, weight="normal", color=col, zorder=2)
            else:
                # Place left & right items symmetrically around a neutral midpoint dot
                n_left, n_right = items[0], items[1]
                c_l = av_txt_col if mod_map.get(n_left, "A") == "AV" else aud_txt_col
                c_r = av_txt_col if mod_map.get(n_right, "A") == "AV" else aud_txt_col
                cv.text(cx_center, yy, "·", fontsize=fs, color="#888888", zorder=2)
                cv.text(cx_center - 8, yy, n_left, ha="right", fontsize=fs, color=c_l, zorder=2)
                cv.text(cx_center + 8, yy, n_right, ha="left", fontsize=fs, color=c_r, zorder=2)

    pillars = [
        (36, 286, U["aqua_tint"], U["aqua_deep"], "General AV & Speech (9)",
         [["VoxTube", "VoxCeleb"], ["CNCVS3", "MAGICDATA"], ["CNCVS2", "AISHELL-1"],
          ["CNCVS1", "CNC-AV"], ["HDTF"]], "av"),
        (326, 576, U["peach_tint"], U["peach_deep"], "Open Emotion (14)",
         [["MER242526", "MER2023"], ["ESD-Chinese", "M3ED"], ["EmotionTalk", "CNSCED"],
          ["ASVP-ESD", "IEMOCAP"], ["EMOVIE", "CREMA-D"], ["CSEMOTIONS", "RAVDESS"],
          ["EMNS", "CASIA"]], "emo"),
        (616, 866, U["coral_tint"], U["coral_deep"], "Open Mental Health (6)",
         [["PDCH", "CMDC"], ["Androids", "AVEC2014"], ["MODMA", "EATD"]], "mh"),
    ]
    for px0, px1, fc, dk, title, ds_rows, kind in pillars:
        cv.rounded(px0, 330, px1, 658, fc="white", ec="#DDDDDD", r=12, lw=0.6, z=0)
        cv.rounded(px0 + 10, 340, px1 - 10, 376, fc=fc, ec="none", r=7, z=1)
        cv.text((px0 + px1) / 2, 358, title, fontsize=4.8, weight="bold", color=dk, zorder=2)
        cx_p = (px0 + px1) / 2
        if kind == "av":
            _real_face_stack(cv.px, px0 + 24, 386, 72, 70, clip_idx=4, n=2, z=2)
            _real_spec(cv.px, px0 + 110, 392, 114, 56, clip_idx=4, vad=True, z=2)
            _draw_colored_ds_rows(cx_p, 488, ds_rows, dy=33, fs=4.4)
        elif kind == "emo":
            for k in range(3):
                _real_face_stack(cv.px, px0 + 22 + k * 70, 388, 60, 60, clip_idx=k, n=1, z=2)
            _draw_colored_ds_rows(cx_p, 474, ds_rows, dy=27, fs=4.15)
        else:
            _real_wave(cv.px, px0 + 22, 394, 102, 52, clip_idx=1, color=PAL["coral"], vad=True, lw=0.75, z=2)
            _risk_bars(cv.px, px0 + 132, 392, 98, 56, z=2, compact=True)
            _draw_colored_ds_rows(cx_p, 502, ds_rows, dy=40, fs=4.55)

    # Center mosaic (sampled strictly from PRIMARY_4 gradient) + sleek concentric tri-modality FaVoR emblem
    rng = np.random.default_rng(7)
    mosaic_cols = C.sample_grad4(6, pastel=0.22)
    for col_i, x in enumerate(range(898, 998, 32)):
        for y in range(145 + col_i * 26, 545 - col_i * 26, 42):
            if rng.random() < 0.65 - col_i * 0.06:
                s = float(rng.integers(16, 24))
                mc = mosaic_cols[(col_i + int(y // 42)) % len(mosaic_cols)]
                cv.px.add_patch(Rectangle((x + rng.integers(-3, 3), y + rng.integers(-3, 3)),
                                          s, s, fc=mc, ec="none", alpha=max(0.32, 0.78 - col_i * 0.08), zorder=-3))
    cx_m, cy_m = 1094, 346
    # Soft outer halo + crisp white emblem + 3 modality arc segments (Teal V, Apricot A, Coral-Rose VA)
    cv.px.add_patch(Circle((cx_m, cy_m), 94, fc=U["rose_tint"], ec="none", alpha=0.55, zorder=0))
    cv.px.add_patch(Circle((cx_m, cy_m), 80, fc="white", ec="#D8D2D4", lw=1.0, zorder=1))
    for th0, th1, acol in [(38, 142, C.C0), (158, 262, C.C2), (278, 382, C.C3)]:
        cv.px.add_patch(Arc((cx_m, cy_m), 144, 144, angle=0, theta1=th0, theta2=th1,
                            color=acol, lw=3.2, capstyle="round", zorder=2))
    cv.px.add_patch(Circle((cx_m, cy_m), 63, fc=U["zone_rose"], ec="none", alpha=0.65, zorder=2))
    cv.text(cx_m, cy_m - 8, "FaVoR", fontsize=9.2, weight="bold", color=PAL["ink"], zorder=4)
    cv.text(cx_m, cy_m + 24, "V · A · VA", fontsize=4.8, weight="bold", color=PAL["coral"], zorder=4)
    _arrow(cv.px, cx_m + 84, cy_m, 1208, cy_m, color=PAL["coral"], lw=1.25, scale=7.6, z=5)

    # Right 2x2 Downstream Tasks
    cv.text(1544, 46, "Downstream Tasks", fontsize=6.0, weight="bold", color=PAL["ink"], zorder=2)
    cv.rounded(1232, 76, 1532, 356, fc="white", ec="#DDDDDD", r=14, lw=0.65, z=0)
    cv.text(1382, 106, "Affective Categories", fontsize=5.4, color=PAL["ink"], zorder=2)
    _circumplex_plot(cv.px, 1382, 232, 198, 170, z=2, compact=False)

    cv.rounded(1556, 76, 1856, 356, fc="white", ec="#DDDDDD", r=14, lw=0.65, z=0)
    cv.text(1706, 106, "Affective Intensity", fontsize=5.4, color=PAL["ink"], zorder=2)
    for k, (lbl, frac, col) in enumerate([("Valence", 0.78, U["rose_mid"]), ("Arousal", 0.56, U["peach_mid"]), ("Dominance", 0.68, U["aqua_mid"])]):
        by = 166 + k * 56
        cv.text(1656, by, lbl, ha="right", fontsize=4.8, color=PAL["ink"], zorder=2)
        cv.px.add_patch(Rectangle((1668, by - 11), 162, 22, fc="#F2F2F2", ec="none", zorder=1))
        cv.px.add_patch(Rectangle((1668, by - 11), 162 * frac, 22, fc=col, ec="#333333", lw=0.4, zorder=2))

    cv.rounded(1232, 380, 1532, 652, fc="white", ec="#DDDDDD", r=14, lw=0.65, z=0)
    cv.text(1382, 410, "Psychiatric Syndromes", fontsize=5.4, color=PAL["ink"], zorder=2)
    for k, (t_lbl, t_fc) in enumerate([("Depression", U["rose_tint"]), ("Anxiety", U["peach_tint"]),
                                       ("Suicidal Ideation", U["aqua_tint"]), ("Sleep & Somatic", U["sage_tint"])]):
        ty = 450 + k * 46
        cv.rounded(1270, ty, 1494, ty + 34, fc=t_fc, ec="#D8D8D8", r=6, lw=0.45, z=1)
        cv.text(1382, ty + 17, t_lbl, fontsize=4.75, color=PAL["ink"], zorder=2)

    cv.rounded(1556, 380, 1856, 652, fc="white", ec="#DDDDDD", r=14, lw=0.65, z=0)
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
    ax.text(290, 136, "Local (2×2 s, masked)", ha="center", va="center", fontsize=4.45, color=PAL["ink"], zorder=4)

    # Downward arrows from inputs -> side-by-side downward encoders (ROTATED 90 deg!)
    _arrow(ax, 97, 149, 97, 179, color=PAL["steel"], lw=0.95, scale=6.6)
    _arrow(ax, 290, 149, 290, 179, color=PAL["orange"], lw=0.95, scale=6.6)
    _arrow(ax, 132, 149, 255, 179, color="#888888", lw=0.65, ls=(0, (2.5, 2)), scale=5.5)
    _arrow(ax, 255, 149, 132, 179, color="#888888", lw=0.65, ls=(0, (2.5, 2)), scale=5.5)

    # Side-by-side downward trapezoids: FaVoR-V (left) & FaVoR-A (right)
    _trapezoid_net(ax, 22, 184, 150, 78, fc=PAL["blue_t"], node_c1=PAL["steel"], node_c2=PAL["sky"],
                   label="", taper=0.14, direction="down", z=3)
    ax.text(97, 269, "FaVoR-V (ViT-L)", ha="center", va="top", fontsize=4.7, color=PAL["ink"], zorder=5)

    _trapezoid_net(ax, 215, 184, 150, 78, fc=PAL["amber_t"], node_c1=PAL["orange"], node_c2=U["peach_mid"],
                   label="", taper=0.14, direction="down", z=3)
    ax.text(290, 269, "FaVoR-A (Large)", ha="center", va="top", fontsize=4.7, color=PAL["ink"], zorder=5)

    # Downward arrows -> horizontal token strips (generous shaft length, zero shrink)
    _arrow(ax, 97, 292, 97, 320, color=PAL["steel"], lw=0.9, scale=6.4)
    _arrow(ax, 290, 292, 290, 320, color=PAL["orange"], lw=0.9, scale=6.4)
    _token_bar(ax, 30, 324, 134, 17, 6, PAL["blue_t"], "#333333", masked=(1, 4), lw=0.42, horizontal=True, z=4)
    _token_bar(ax, 223, 324, 134, 17, 6, PAL["amber_t"], "#333333", masked=(2,), lw=0.42, horizontal=True, z=4)

    # Converging downward arrows -> horizontal Bi-Cross V-A Adapter trapezoid
    _arrow(ax, 97, 344, 158, 372, color=PAL["coral"], lw=0.95, scale=6.6)
    _arrow(ax, 290, 344, 229, 372, color=PAL["coral"], lw=0.95, scale=6.6)

    _trapezoid_net(ax, 42, 376, 303, 66, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orchid"],
                   label="", taper=0.11, direction="down", z=3)
    ax.text(W / 2, 409, "Bidirectional V–A Fusion", ha="center", va="center",
            fontsize=4.85, weight="bold", color=PAL["ink"],
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.76), zorder=5)

    # Downward arrow -> horizontal fused latent tokens -> MSE + SIGReg
    _arrow(ax, W / 2, 446, W / 2, 474, color=PAL["coral"], lw=0.95, scale=6.6)
    _token_bar(ax, 68, 478, 251, 17, 8, PAL["lav_t"], "#333333", lw=0.42, horizontal=True, z=4)
    _arrow(ax, W / 2, 498, W / 2, 522, color=PAL["steel"], lw=0.9, scale=6.4)

    _rbox(ax, 26, 525, 335, 32, U["aqua_tint"], U["aqua_deep"], r=6, lw=0.75, z=3)
    ax.text(W / 2, 541, "Latent MSE + Dual-level SIGReg", ha="center", va="center",
            fontsize=4.6, weight="bold", color=PAL["ink"], zorder=4)


# ----------------------------------------------------------------------------- Fig. 2a
def draw_fig2_panel_a(cv):
    """Fig. 2a: Exact MARS Fig. 2a minimalism with real RAVDESS frames + spectrogram & aligned bottom labels."""
    ax = cv.box(46, 22, 815, 396)
    W, H = 769, 374
    ax.text(W / 2, 18, "Eight-Clip MIL Clinical Screening Workflow", ha="center", va="center",
            fontsize=6.1, weight="bold", color=PAL["ink"], zorder=3)

    lbl_y = 250  # Unified horizontal baseline for all 5 stage labels

    # Real multi-frame video + real log-Mel spectrogram
    _real_face_stack(ax, 22, 74, 108, 102, clip_idx=4, n=3, z=3)
    _real_spec(ax, 18, 184, 116, 40, clip_idx=4, vad=True, z=3)
    ax.text(76, lbl_y, "Reading session", ha="center", va="center", fontsize=5.15, color=PAL["ink"], zorder=4)

    _arrow(ax, 142, 152, 176, 152, lw=1.05, scale=7.2)
    # x8 Clips real mini stack
    for k in range(2, -1, -1):
        off = k * 8
        _rbox(ax, 184 + off, 94 - off * 0.5, 84, 122, "#FFFFFF", "#888888", r=3, lw=0.55, z=2 + (2 - k) * 0.2)
    _real_face_stack(ax, 196, 102, 60, 60, clip_idx=0, n=1, z=4)
    _real_wave(ax, 194, 168, 64, 36, clip_idx=0, color=PAL["steel"], vad=True, lw=0.65, z=4)
    ax.text(226, lbl_y, "×8 Clips", ha="center", va="center", fontsize=5.15, color=PAL["ink"], zorder=5)

    _arrow(ax, 294, 152, 328, 152, lw=1.05, scale=7.2)
    _trapezoid_net(ax, 334, 96, 126, 110, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orange"],
                   label="", sub=None, fs=5.2, taper=0.14, direction="right", z=3)
    ax.text(397, lbl_y, "FaVoR-VA", ha="center", va="center", fontsize=5.15, color=PAL["ink"], zorder=5)

    _arrow(ax, 466, 152, 496, 152, lw=1.05, scale=7.2)
    wts = [0.32, 0.82, 0.48, 0.94, 0.36, 0.70, 0.54, 0.62]
    ax.plot([502, 626], [202, 202], color="#222222", lw=0.6, zorder=3)
    for i, wt in enumerate(wts):
        bh = 74 * wt
        ax.add_patch(Rectangle((506 + i * 15, 202 - bh), 11, bh, fc=U["lavender"], ec="#333333", lw=0.4, zorder=4))
    ax.text(564, lbl_y, "MIL ($\\alpha_1 \\dots \\alpha_8$)", ha="center", va="center", fontsize=5.15, color=PAL["ink"], zorder=4)

    _arrow(ax, 632, 152, 658, 152, color=PAL["coral"], lw=1.05, scale=7.2)
    _risk_bars(ax, 662, 106, 98, 96, z=3, compact=True)
    ax.text(712, lbl_y, "Clinical risk", ha="center", va="center", fontsize=5.15, color=PAL["ink"], zorder=5)


# ----------------------------------------------------------------------------- Fig. 2a (wide dual-branch)
def draw_fig2_panel_a_wide(cv):
    """Fig. 2a: Full-width dual-branch downstream evaluation workflow (15 public + 13 clinical MIL tasks)."""
    ax = cv.box(213, 18, 1953, 356)
    ax.text(870, 6, "Downstream Evaluation Workflow: 15 Public Affective Benchmarks & 13 Clinical MIL Tasks",
            ha="center", va="center", fontsize=6.1, weight="bold", color=PAL["ink"], zorder=4)

    _real_face_stack(ax, 54, 42, 114, 96, clip_idx=0, n=3, attention=True, z=3)
    ax.text(111, 152, "Video (8 FPS)", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=4)

    _real_spec(ax, 38, 204, 146, 74, clip_idx=0, vad=True, z=3)
    ax.text(111, 296, "Audio (16 kHz)", ha="center", va="center", fontsize=5.1, color=PAL["ink"], zorder=4)

    _arrow(ax, 196, 90, 272, 90, lw=1.1)
    _arrow(ax, 196, 240, 272, 240, lw=1.1)

    _trapezoid_net(ax, 278, 40, 206, 100, fc=PAL["blue_t"], node_c1=PAL["steel"], node_c2=PAL["sky"],
                   label="FaVoR-V (ViT-L)", fs=5.6, taper=0.14, direction="right", z=3)
    _trapezoid_net(ax, 278, 192, 206, 100, fc=PAL["amber_t"], node_c1=PAL["orange"], node_c2=U["peach_mid"],
                   label="FaVoR-A (Large)", fs=5.6, taper=0.14, direction="right", z=3)

    _arrow(ax, 492, 90, 558, 90, lw=1.1)
    _arrow(ax, 492, 240, 558, 240, lw=1.1)
    _token_bar(ax, 566, 46, 28, 92, 6, PAL["blue_t"], "#333333", lw=0.45, z=4)
    _token_bar(ax, 566, 196, 28, 92, 6, PAL["amber_t"], "#333333", lw=0.45, z=4)

    _arrow(ax, 602, 166, 672, 166, lw=1.15)
    _trapezoid_net(ax, 678, 58, 160, 216, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orchid"],
                   label="", taper=0.12, direction="right", z=3)
    ax.text(758, 166, "Bidirectional\nV–A Fusion", ha="center", va="center", fontsize=5.8, color=PAL["ink"], linespacing=1.18, zorder=5)

    _arrow(ax, 846, 166, 912, 166, lw=1.15)
    _token_bar(ax, 920, 70, 32, 192, 8, U["rose_tint"], "#333333", lw=0.45, z=4)

    _arrow(ax, 960, 136, 1068, 98, color=PAL["steel"], lw=1.15)
    _arrow(ax, 960, 196, 1068, 236, color=PAL["coral"], lw=1.15)

    _rbox(ax, 1076, 60, 182, 76, PAL["blue_t"], "none", r=6, lw=0.0, z=3)
    ax.text(1167, 98, "Linear Head", ha="center", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)

    _rbox(ax, 1076, 198, 182, 76, PAL["lav_t"], "none", r=6, lw=0.0, z=3)
    ax.text(1167, 236, "MIL Head (×8)", ha="center", va="center", fontsize=5.6, color=PAL["ink"], zorder=4)

    _arrow(ax, 1264, 98, 1344, 98, color=PAL["steel"], lw=1.15)
    _arrow(ax, 1264, 236, 1344, 236, color=PAL["coral"], lw=1.15)

    _circumplex_plot(ax, 1418, 98, 108, 92, z=3, compact=True)
    ax.text(1576, 98, "Affective benchmarks\n(15 public tasks)", ha="center", va="center",
            fontsize=5.3, color=PAL["ink"], linespacing=1.22, zorder=4)

    _risk_bars(ax, 1356, 186, 122, 100, z=3, compact=True)
    ax.text(1576, 236, "Clinical screening\n(13 mental tasks)", ha="center", va="center",
            fontsize=5.3, color=PAL["ink"], linespacing=1.22, zorder=4)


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
                   label="FaVoR-A (Large)", fs=5.6, taper=0.14, direction="right", z=3)

    _arrow(ax, 492, 78, 558, 78, lw=1.1)
    _arrow(ax, 492, 228, 558, 228, lw=1.1)
    _token_bar(ax, 566, 34, 28, 92, 6, PAL["blue_t"], "#333333", lw=0.45, z=4)
    _token_bar(ax, 566, 184, 28, 92, 6, PAL["amber_t"], "#333333", lw=0.45, z=4)

    _arrow(ax, 602, 154, 672, 154, lw=1.15)
    _trapezoid_net(ax, 678, 46, 160, 216, fc=PAL["peach"], node_c1=PAL["coral"], node_c2=PAL["orchid"],
                   label="", taper=0.12, direction="right", z=3)
    ax.text(758, 154, "Bidirectional\nV–A Fusion", ha="center", va="center", fontsize=5.8, color=PAL["ink"], linespacing=1.18, zorder=5)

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
