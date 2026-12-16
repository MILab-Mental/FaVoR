#!/usr/bin/env python3
"""Pixel-faithful Science RADAR (science.aec6129-f1.jpg) adaptation for FaVoR:
  1. Processes Science-style flat-vector illustrations (flood-fill alpha + sprite splitting)
     and generates crisp high-DPI charts & micro-visuals into OUTPUT/figs/主图/元素/
     (ONLY files actually used by the slides remain in OUTPUT/figs/主图/元素/).
  2. Builds OUTPUT/figs/主图/fig1_full_ed2.pptx (+ fig1_full_ed2.pdf):
     Every banner chevron, card, timeline, thin arrow, rotated vertical text block,
     token stack, trapezoid projection beam, 4x4 matrix, slanted VS dual-card, and
     isometric 3D staircase pedestal is a native editable PowerPoint shape.
  3. Rebuilds OUTPUT/figs/主图/fig1_full.pptx (editable current layout a-g).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge
import numpy as np
from PIL import Image
from scipy import ndimage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
MAIN_FIGS = ROOT / "PLOT/main_figs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MAIN_FIGS))

import common as C  # noqa: E402
import fig4_full as F4  # noqa: E402

OUT_DIR = ROOT / "OUTPUT/figs/主图"
ELEM_DIR = OUT_DIR / "元素"
LOCAL_MAT = ROOT / "OUTPUT/figs/参考/本地素材/素材"
INTERP_DIR = ROOT / "OUTPUT/interpretability"
GEN_DIR = ROOT / "ai_cache/ed2_gen"
PREV_DIR = ROOT / "ai_cache/fig1_ed2_preview"

# Unified 4-color soft pastel + base + deep palette (aligned with user RGBs & RADAR Science tone)
HEX = dict(
    # Base 4 colors
    purple="#9A96C9",     # RGB(154, 150, 201) — Our Method (FaVoR)
    coral="#F79893",      # RGB(247, 152, 147) — Other AV / Clinical
    gold="#F1AE3B",       # RGB(241, 174,  59) — Other Video / Emotion
    blue="#8BC3D9",       # RGB(139, 195, 217) — Other Audio / General
    # Soft Pastel 4 colors
    p_purple="#CCCAE2",   # RGB(204, 202, 226)
    p_coral="#FBCBC7",    # RGB(251, 203, 199)
    p_gold="#F6D69D",     # RGB(246, 214, 157)
    p_blue="#C5E1EC",     # RGB(197, 225, 236)
    # RADAR-exact ultra-soft zone backgrounds & chevron headers
    z_blush="#FAF3F0",
    z_blush_hdr="#F3E1DA",
    z_ivory="#F7F6FA",
    z_ivory_hdr="#EAE8F3",
    z_lilac="#F3EEF9",
    z_lilac_hdr="#E5DCF2",
    z_blue="#EFF7FA",
    z_gold="#FDF7EB",
    z_vs_coral="#F6DDD8",
    z_vs_lilac="#E9E4F4",
    # Subtle 3D pedestal faces (RADAR Panel F lilac 3D blocks)
    ped_top="#E6E1F4",
    ped_front="#D2CBE8",
    ped_side="#BEB5DC",
    ped_foot_bg="#F8ECE9",
    ped_foot_win="#EAE5F6",
    # Crisp editorial accents (matching RADAR's refined low-saturation outlines)
    d_purple="#7469A8",
    d_coral="#C96963",
    d_gold="#C08420",
    d_blue="#4D8CA8",
    d_teal="#4B9A86",
    # Neutrals
    ink="#1C2029",
    sub="#4C5566",
    border="#D9D5E6",
    border_light="#E2DFEC",
    border_dark="#5A5F6E",
    white="#FFFFFF",
)


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# =============================================================================
# 1. Flood-Fill Alpha Extraction & Sprite Splitting for Generated Illustrations
# =============================================================================

def _remove_white_bg_floodfill(im: Image.Image, thresh: int = 240, pad: int = 4) -> Image.Image:
    """Flood-fill exterior near-white background to transparent while preserving interior whites
    (such as white lab coats, clipboard paper, and hospital windows), with smooth edge anti-aliasing.
    """
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    H, W, _ = arr.shape
    r, g, b = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
    near_white = (r >= thresh) & (g >= thresh) & (b >= thresh)

    # Seed exterior flood fill from all border pixels that are near-white
    seed = np.zeros((H, W), dtype=bool)
    seed[0, :] = near_white[0, :]
    seed[-1, :] = near_white[-1, :]
    seed[:, 0] = near_white[:, 0]
    seed[:, -1] = near_white[:, -1]
    ext_bg = ndimage.binary_propagation(seed, mask=near_white)

    alpha = np.full((H, W), 255, dtype=np.uint8)
    alpha[ext_bg] = 0

    # Soft 2px fringe anti-aliasing along boundary pixels touching ext_bg
    ring = ndimage.binary_dilation(ext_bg, iterations=2) & (~ext_bg)
    # Luminance-based smooth alpha on the tiny 2px boundary fringe
    lum = (0.299 * r + 0.587 * g + 0.114 * b)
    fringe_alpha = np.clip((252.0 - lum) / max(252.0 - 205.0, 1.0) * 255.0, 0, 255).astype(np.uint8)
    bright_fringe = ring & (lum > 215)
    alpha[bright_fringe] = np.minimum(alpha[bright_fringe], fringe_alpha[bright_fringe])

    arr[:, :, 3] = alpha
    out = Image.fromarray(arr, mode="RGBA")
    # Tight crop to non-transparent pixels
    ys, xs = np.where(alpha > 15)
    if len(ys) > 0:
        y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
        out = out.crop((x0, y0, x1, y1))
    return out


def _split_horizontal_sprites(src: Path, out_paths: list[Path], thresh: int = 238, min_w: int = 40) -> None:
    """Split a horizontal sprite sheet on pure white background into N cleanly cropped RGBA PNGs."""
    im = Image.open(src).convert("RGB")
    arr = np.array(im)
    non_white_col = np.any((arr[:, :, 0] < thresh) | (arr[:, :, 1] < thresh) | (arr[:, :, 2] < thresh), axis=0)
    # Find contiguous x-segments
    segs = []
    in_seg = False
    x0 = 0
    for x, flag in enumerate(non_white_col):
        if flag and not in_seg:
            x0 = x
            in_seg = True
        elif not flag and in_seg:
            if x - x0 >= min_w:
                segs.append((x0, x))
            in_seg = False
    if in_seg and len(non_white_col) - x0 >= min_w:
        segs.append((x0, len(non_white_col)))

    if len(segs) != len(out_paths):
        # Fallback: merge close gaps (<18px) and take top-N widest
        merged = []
        for s0, s1 in segs:
            if merged and s0 - merged[-1][1] < 18:
                merged[-1] = (merged[-1][0], s1)
            else:
                merged.append((s0, s1))
        segs = sorted(sorted(merged, key=lambda s: -(s[1] - s[0]))[:len(out_paths)], key=lambda s: s[0])

    H = im.size[1]
    for (s0, s1), dst in zip(segs, out_paths):
        crop = im.crop((max(0, s0 - 10), 0, min(im.size[0], s1 + 10), H))
        clean = _remove_white_bg_floodfill(crop, thresh=thresh, pad=4)
        clean.save(dst)


def extract_generated_illustrations() -> None:
    """Process all 9 generated Science-style illustrations into crisp transparent PNGs in ELEM_DIR."""
    singles = [
        ("illu_recording_booth.jpg", "illu_recording_booth.png", 238),
        ("illu_volunteer_crowd.jpg", "illu_volunteer_crowd.png", 238),
        ("illu_clipboard_clinician.jpg", "illu_clipboard_clinician.png", 238),
        ("illu_head_vocal_anatomy.jpg", "illu_head_vocal_anatomy.png", 240),
        ("illu_favor_emblem.jpg", "illu_favor_emblem.png", 242),
        ("illu_clinician_trio.jpg", "illu_clinician_trio.png", 238),
        ("illu_gold_crown.jpg", "illu_gold_crown.png", 240),
    ]
    for src_name, dst_name, th in singles:
        im = Image.open(GEN_DIR / src_name)
        clean = _remove_white_bg_floodfill(im, thresh=th, pad=4)
        if dst_name == "illu_head_vocal_anatomy.png":
            # Gentle seamless fade on bottom/left edges where shoulders meet canvas border
            arr_h = np.array(clean, dtype=np.float32)
            H_h, W_h = arr_h.shape[:2]
            fy_fade = np.ones(H_h, dtype=np.float32)
            n_bot = max(1, int(H_h * 0.10))
            fy_fade[-n_bot:] = np.linspace(1.0, 0.0, n_bot)
            fx_fade = np.ones(W_h, dtype=np.float32)
            n_left = max(1, int(W_h * 0.05))
            fx_fade[:n_left] = np.linspace(0.0, 1.0, n_left)
            arr_h[:, :, 3] = arr_h[:, :, 3] * fy_fade[:, None] * fx_fade[None, :]
            clean = Image.fromarray(np.clip(arr_h, 0, 255).astype(np.uint8), mode="RGBA")
        clean.save(ELEM_DIR / dst_name)

    _split_horizontal_sprites(
        GEN_DIR / "illu_four_characters.jpg",
        [ELEM_DIR / "char_patient.png", ELEM_DIR / "char_junior.png",
         ELEM_DIR / "char_attending.png", ELEM_DIR / "char_senior.png"],
        thresh=238,
    )
    _split_horizontal_sprites(
        GEN_DIR / "illu_hospitals_suite.jpg",
        [ELEM_DIR / "icon_hospital.png", ELEM_DIR / "icon_clinic.png", ELEM_DIR / "icon_globe_clinic.png"],
        thresh=238,
    )


# =============================================================================
# 2. High-DPI Scientific Charts & Crisp Micro-Visuals
# =============================================================================

def _save_fig_tight(fig, path: Path, dpi: int = 380) -> None:
    fig.savefig(path, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def export_polar_30corpora(dst: Path) -> None:
    """Enlarged sharp 30-corpus polar ring scaled cleanly for RADAR Panel C card."""
    rows = C.all_datasets()
    dom_order = ["General", "Emotion", "Mental health"]
    groups = [(d, sorted([r for r in rows if r[0] == d], key=lambda x: -x[2])) for d in dom_order]

    fig = plt.figure(figsize=(4.4, 4.65), facecolor="none")
    ax = fig.add_axes([0.01, 0.08, 0.98, 0.91], projection="polar", facecolor="none")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.axis("off")

    all_counts = np.array([r[2] for _, sub in groups for r in sub], float)
    log_min, log_max = np.log10(all_counts.min()), np.log10(all_counts.max())
    r_inner = 0.54
    gap_deg = 6.0
    n_tot = sum(len(sub) for _, sub in groups)
    slot_deg = (360.0 - gap_deg * len(groups)) / n_tot
    width = np.radians(slot_deg * 0.87)

    dom_ramps = {
        "General":       (C.tint(C.P0, 0.25), C.mix_hex(C.P0, C.C0, 0.58)),
        "Emotion":       (C.tint(C.P1, 0.25), C.mix_hex(C.P1, C.C1, 0.52)),
        "Mental health": (C.tint(C.P2, 0.25), C.mix_hex(C.P2, C.C2, 0.52)),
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
            h = 0.26 + 0.30 * (np.log10(cnt) - log_min) / (log_max - log_min)
            frac = j / max(m - 1, 1)
            is_audio_only = (mod_map.get(name, "AV") == "A")
            bar_col = C.mix_hex(c_lo, c_hi, frac)
            ax.bar(th, h, width=width, bottom=r_inner, color=bar_col,
                   ec="white" if not is_audio_only else C.darken(bar_col, 0.78),
                   lw=0.8 if not is_audio_only else 0.5,
                   hatch="///" if is_audio_only else None, zorder=2)

            deg = (-np.degrees(th)) % 360
            flip = 90 < deg < 270
            rot = deg - 180 if flip else deg
            ha_out, ha_in = ("right", "left") if flip else ("left", "right")
            lbl_cnt = f"{cnt/1e6:.2f}M" if cnt >= 1e6 else (f"{cnt/1e3:.1f}k" if cnt >= 1e4 else f"{cnt:,}")
            ax.text(th, r_inner + h - 0.032, lbl_cnt, rotation=rot, rotation_mode="anchor",
                    ha=ha_in, va="center", fontsize=6.7, color="#1A1A1A", zorder=4)
            ax.text(th, r_inner + h + 0.038, name, rotation=rot, rotation_mode="anchor",
                    ha=ha_out, va="center", fontsize=7.0, color="#1A1A1A", zorder=4)
            cur_deg += slot_deg

        end_rad = np.radians(cur_deg - slot_deg + slot_deg * 0.45)
        arc_ang = np.linspace(start_rad, end_rad, 60)
        ax.plot(arc_ang, np.full_like(arc_ang, r_inner - 0.035),
                color=dom_arc_col[dom], lw=4.5, solid_capstyle="butt", zorder=3)
        mid_rad = 0.5 * (start_rad + end_rad)
        ax.text(mid_rad, r_inner - 0.24, dom_short[dom], ha="center", va="center",
                fontsize=6.8, weight="bold", color=C.darken(dom_arc_col[dom], 0.66), zorder=5)
        cur_deg += gap_deg

    ang = np.linspace(0, 2 * np.pi, 180)
    ax.plot(ang, np.full_like(ang, r_inner), color="#444444", lw=0.7, zorder=3)
    ax.set_ylim(0, 1.56)

    lax = fig.add_axes([0.05, 0.005, 0.90, 0.065], facecolor="none")
    lax.set_xlim(0, 10); lax.set_ylim(0, 1); lax.axis("off")
    lax.add_patch(Rectangle((0.6, 0.22), 0.62, 0.54, fc=C.P0, ec="#444444", lw=0.75))
    lax.text(1.42, 0.50, "Audio-Visual (14)", va="center", ha="left", fontsize=7.6, color="#1A1A1A")
    lax.add_patch(Rectangle((5.3, 0.22), 0.62, 0.54, fc=C.P1, ec="#444444", lw=0.75, hatch="///"))
    lax.text(6.12, 0.50, "Audio-only (16)", va="center", ha="left", fontsize=7.6, color="#1A1A1A")
    _save_fig_tight(fig, dst, dpi=380)


def export_radar_10axis_science(dst: Path) -> None:
    """RADAR-Science styled luminous 10-axis radar chart with:
    - Soft circular pale-lavender backdrop disc & crisp radial rings
    - Luminous translucent fills for FaVoR-VA (lavender), FaVoR-V (gold), FaVoR-A (blue)
      plus subtle clean lines for the 13 baselines (all 16 models accurately plotted!)
    - RADAR-style colored thin-bordered white rounded label boxes + outer vertex best scores
    - Crisp 3-row modality-grouped legend (Audio+FaVoR-A, Video+FaVoR-V, AV+FaVoR-VA)
    """
    categories = [
        ("Clinical\nOutcomes", ["RESULT-total", "RESULT-Depression", "RESULT-Anxiety", "MINI"], C.ACC, 1, HEX["d_purple"]),
        ("SCL-90\nOverall", ["SCL-Overall"], C.ACC, 1, HEX["d_coral"]),
        ("DSM\nSuicidal", ["DSM-SuicidalIdeation"], C.ACC, 1, HEX["d_coral"]),
        ("DSM\nSleep", ["DSM-SleepProblems"], C.ACC, 1, HEX["d_coral"]),
        ("DSM×SCL\nDepr.", ["DSMxSCL-Depression"], C.ACC, 1, HEX["d_coral"]),
        ("DSM×SCL\nAnx.", ["DSMxSCL-Anxiety"], C.ACC, 1, HEX["d_coral"]),
        ("Emotion\nCls.", ["RAVDESS-emotion", "CREMA-D-emotion", "MER2023-emotion",
                           "MER242526-emotion", "EmotionTalk-emotion", "IEMOCAP-emotion"], C.ACC, 1, HEX["d_gold"]),
        ("Open-set\nRec.", ["MER242526-26openset"], C.F1, 1, HEX["d_gold"]),
        ("Intensity\nReg.", ["CREMA-D-intensity", "MER2023-pos-intensity",
                             "MER242526-pos-intensity"], C.R2, 100, HEX["d_blue"]),
        ("Valence &\nArousal", ["IEMOCAP-valence", "IEMOCAP-activation",
                                "IEMOCAP-dominance"], C.R2, 100, HEX["d_blue"]),
    ]
    series = {m: [C.group_mean(m, tasks, idx) * scale for _, tasks, idx, scale, _ in categories]
              for m in C.MODELS_FULL}
    rows_3 = [
        ["Whisper", "AudioMAE", "WavLM", "Emotion2Vec", "WavJEPA (Domain Adaption)", "FaVoR (A)"],
        ["VideoMAE", "MAE-DFER", "DINOv3", "V-JEPA 2", "FaVoR (V)"],
        ["CAV-MAE Scale++", "AVSiam", "AV-HuBERT", "CAV-MAE Scale++ (Domain Adaption)", "FaVoR (VA)"],
    ]

    k = len(categories)
    ang = np.pi / 2 - np.arange(k) * 2 * np.pi / k
    cx, cy = np.cos(ang), np.sin(ang)
    data = np.array(list(series.values()), float)
    rng = []
    for j in range(k):
        col = data[:, j][np.isfinite(data[:, j])]
        lo, hi = col.min(), col.max()
        span = max(hi - lo, 1e-6)
        r_lo = max(0.0, lo - span * 0.42) if lo >= 0 else lo - span * 0.42
        rng.append((r_lo, hi + span * 0.12))

    fig = plt.figure(figsize=(5.5, 5.2), facecolor="none")
    ax = fig.add_axes([0.02, 0.155, 0.96, 0.835], facecolor="none")
    ax.set_aspect("equal")
    ax.axis("off")

    # RADAR-style whisper-light circular backdrop disc + fine concentric rings
    th_c = np.linspace(0, 2 * np.pi, 240)
    ax.fill(np.cos(th_c) * 1.0, np.sin(th_c) * 1.0, color="#F9F8FD", zorder=0, lw=0)
    rings = np.linspace(0.2, 1.0, 5)
    for i, r in enumerate(rings):
        is_out = (i == len(rings) - 1)
        ax.plot(np.cos(th_c) * r, np.sin(th_c) * r,
                color="#B8B2D0" if is_out else "#DDD9EA", lw=0.78 if is_out else 0.42, zorder=1)
    for j in range(k):
        ax.plot([0, cx[j]], [0, cy[j]], color="#D5D1E4", lw=0.42, zorder=1)

    # Whisper-light FaVoR-VA fill STRICTLY UNDER baselines (zorder=1.4) so it NEVER obscures baseline curves!
    va_vals_0 = series["FaVoR (VA)"]
    r_va0 = np.array([(v - lo) / (hi - lo) if np.isfinite(v) else np.nan for v, (lo, hi) in zip(va_vals_0, rng)])
    ax.fill(np.r_[r_va0 * cx, r_va0[0] * cx[0]], np.r_[r_va0 * cy, r_va0[0] * cy[0]],
            color=C.FULL_COLOR["FaVoR (VA)"], alpha=0.075, lw=0, zorder=1.4)

    # Plot 13 baselines cleanly as crisp fine colored threads (clearly legible, never muddy!)
    for m in C.MODELS_FULL:
        if m.startswith("FaVoR"):
            continue
        vals = series[m]
        r = np.array([(v - lo) / (hi - lo) if np.isfinite(v) else np.nan for v, (lo, hi) in zip(vals, rng)])
        xs, ys = np.r_[r * cx, r[0] * cx[0]], np.r_[r * cy, r[0] * cy[0]]
        ax.plot(xs, ys, color=C.radar_line_color(m), lw=0.58, alpha=0.80, solid_joinstyle="round", zorder=2.4)

    # Plot 3 FaVoR models with sleek refined strokes (NO stacked heavy shadows!)
    fav_styles = [
        ("FaVoR (V)",  C.radar_line_color("FaVoR (V)"),  0.95, 3.2),
        ("FaVoR (A)",  C.radar_line_color("FaVoR (A)"),  1.05, 3.5),
        ("FaVoR (VA)", C.radar_line_color("FaVoR (VA)"), 1.35, 4.2),
    ]
    for m, ec_line, lw_m, zo in fav_styles:
        vals = series[m]
        r = np.array([(v - lo) / (hi - lo) if np.isfinite(v) else np.nan for v, (lo, hi) in zip(vals, rng)])
        xs, ys = np.r_[r * cx, r[0] * cx[0]], np.r_[r * cy, r[0] * cy[0]]
        ax.plot(xs, ys, color=ec_line, lw=lw_m, solid_joinstyle="round", zorder=zo)
        if m == "FaVoR (VA)":
            ax.scatter(r * cx, r * cy, s=9.5, fc=HEX["white"], ec=ec_line, lw=0.85, zorder=zo + 0.5)

    # Print FaVoR-VA score right beside outer vertex + RADAR-style colored boxed axis labels!
    va_vals = series["FaVoR (VA)"]
    for j, (lbl, _, _, _, bcol) in enumerate(categories):
        ax.text(cx[j] * 1.07, cy[j] * 1.07, f"{va_vals[j]:.1f}", ha="center", va="center",
                fontsize=6.4, fontweight="bold", color=HEX["d_purple"], zorder=7)
        # Wider horizontal clearance so left/right boxes never touch vertex score numbers
        pad_r = 1.43 if abs(cx[j]) > 0.70 else 1.29
        ax.text(
            cx[j] * pad_r, cy[j] * pad_r, lbl,
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#222530",
            linespacing=1.05, zorder=8,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", fc="#FFFFFF", ec=bcol, lw=0.95),
        )

    ax.set(xlim=(-1.72, 1.72), ylim=(-1.50, 1.50))

    # Crisp 3-row modality-grouped legend at bottom (Audio + FaVoR-A / Video + FaVoR-V / AV + FaVoR-VA)
    lax = fig.add_axes([0.00, 0.002, 1.00, 0.145], facecolor="none")
    lax.set_xlim(0, 100); lax.set_ylim(0, 3.25); lax.axis("off")
    row_ys = [2.52, 1.48, 0.44]
    row_tags = [("Audio", HEX["d_blue"]), ("Video", HEX["d_gold"]), ("AV", HEX["d_purple"])]
    for ry, mlist, (tag, tcol) in zip(row_ys, rows_3, row_tags):
        lax.text(0.4, ry, tag + ":", va="center", ha="left", fontsize=7.0, fontweight="bold", color=tcol)
        xs = np.linspace(11.0, 86.2, len(mlist))
        for x, m in zip(xs, mlist):
            is_fav = m.startswith("FaVoR")
            col = C.FULL_COLOR[m]
            ec_c = C.darken(col, 0.78) if is_fav else C.radar_line_color(m)
            lax.add_patch(Rectangle((x, ry - 0.26), 2.5, 0.52,
                                    fc=col if is_fav else "white",
                                    ec=ec_c, lw=1.25 if is_fav else 1.05))
            lbl = C.short(m, C.FULL_ALIAS)
            lax.text(x + 3.1, ry, lbl, va="center", ha="left", fontsize=6.7,
                     fontweight="bold" if is_fav else "normal",
                     color=C.UNI["rose_deep"] if is_fav else "#1C2029")
    # Save TRUE VECTOR PDF + SVG (with glyph paths for cross-platform PPTX) + high-DPI PNG fallback!
    pdf_dst = dst.with_suffix(".pdf")
    svg_dst = dst.with_suffix(".svg")
    fig.savefig(pdf_dst, transparent=True, bbox_inches="tight", pad_inches=0.02)
    with plt.rc_context({"svg.fonttype": "path"}):
        fig.savefig(svg_dst, transparent=True, bbox_inches="tight", pad_inches=0.02)
    _save_fig_tight(fig, dst, dpi=380)


def export_media_and_microvisuals() -> None:
    """Export crisp real data overlays & RADAR-matched micro-visuals into ELEM_DIR."""
    demo = np.load(INTERP_DIR / "open_demo_assets.npz", allow_pickle=False)
    lm_data = json.loads((INTERP_DIR / "mean_face68_patch7.json").read_text(encoding="utf-8"))
    frames = demo["peak_frames"]

    # 1. Stacked 3-layer overlapping facial clip cards (3 real consecutive frames from stack3_frames!)
    stack3 = demo["stack3_frames"][0]
    fig, ax = plt.subplots(figsize=(2.1, 1.9), facecolor="none")
    ax.set_xlim(0, 10); ax.set_ylim(0, 9.2); ax.axis("off")
    for idx, (ox, oy) in enumerate([(0.95, 0.95), (0.50, 0.50), (0.05, 0.05)]):
        ax.add_patch(FancyBboxPatch((ox, oy), 7.9, 7.2, boxstyle="round,pad=0.02,rounding_size=0.22",
                                    fc="#1A1D24", ec="#454B59", lw=1.1, zorder=idx * 2 + 1))
        fr = stack3[2 - idx]
        ax.imshow(fr, extent=(ox + 0.25, ox + 7.65, oy + 0.25, oy + 6.95), zorder=idx * 2 + 2)
    _save_fig_tight(fig, ELEM_DIR / "real_stacked_av_clips.png", dpi=360)

    # 2. Clean 4-frame strip (for fig1_full.pptx)
    fig, axes = plt.subplots(1, 4, figsize=(4.2, 1.1), facecolor="none")
    plt.subplots_adjust(wspace=0.07, left=0.01, right=0.99, top=0.98, bottom=0.02)
    for i, ax in enumerate(axes):
        ax.imshow(frames[i])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#444444"); sp.set_linewidth(0.8)
    _save_fig_tight(fig, ELEM_DIR / "real_face_strip.png", dpi=340)

    # 3. Real 4-query attention face overlay (dark-framed square matching RADAR Panel D attention map!)
    img = frames[0]
    sp = demo["attn_4x7x7"][0]
    q1 = sp[0] / max(float(sp[0].max()), 1e-5)
    q2 = sp[1] / max(float(sp[1].max()), 1e-5)
    q3 = sp[2] / max(float(sp[2].max()), 1e-5)
    c_q1 = np.array(C.to_rgb(C.C1), dtype=np.float32)
    c_q2 = np.array(C.to_rgb(C.C0), dtype=np.float32)
    c_q3 = np.array(C.to_rgb(C.C3), dtype=np.float32)
    w_sum = np.maximum(q1 + q2 + q3, 1e-5)
    rgb_map = (q1[..., None] * c_q1 + q2[..., None] * c_q2 + q3[..., None] * c_q3) / w_sum[..., None]
    alpha_map = np.clip(0.70 * np.maximum.reduce([q1, q2, q3]), 0, 0.74)
    rgba = np.concatenate([rgb_map, alpha_map[..., None]], axis=-1)

    fig, ax = plt.subplots(figsize=(1.8, 1.8), facecolor="none")
    ax.imshow(img)
    ax.imshow(rgba, extent=(-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5), interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([])
    for spn in ax.spines.values():
        spn.set_edgecolor("#2A2D36"); spn.set_linewidth(1.8)
    _save_fig_tight(fig, ELEM_DIR / "real_face_attn4q.png", dpi=360)

    # 4. Tiny clean vs masked face thumbs for Panel A Col 3 (EMA Teacher vs Online Masked)
    fig, ax = plt.subplots(figsize=(1.1, 1.1), facecolor="none")
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for spn in ax.spines.values():
        spn.set_edgecolor(HEX["d_purple"]); spn.set_linewidth(1.3)
    _save_fig_tight(fig, ELEM_DIR / "thumb_face_clean.png", dpi=300)

    masked = img.copy().astype(np.float32)
    H_f, W_f = masked.shape[:2]
    gh, gw = H_f // 4, W_f // 4
    for r_i, c_i in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]:
        masked[r_i * gh:(r_i + 1) * gh, c_i * gw:(c_i + 1) * gw] = np.array([204, 202, 226]) * 0.92
    fig, ax = plt.subplots(figsize=(1.1, 1.1), facecolor="none")
    ax.imshow(masked.astype(np.uint8))
    ax.set_xticks([]); ax.set_yticks([])
    for spn in ax.spines.values():
        spn.set_edgecolor(HEX["d_coral"]); spn.set_linewidth(1.3)
    _save_fig_tight(fig, ELEM_DIR / "thumb_face_masked.png", dpi=300)

    # 5. Real speech waveform + genuine VAD highlights + real mel spectrogram (from open_demo_assets.npz!)
    spec = demo["specs_48x160"][0]
    wave = demo["waves_1000"][0]
    vad = demo["vad_160"][0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 1.32), gridspec_kw={"height_ratios": [1.0, 1.25]}, facecolor="none")
    plt.subplots_adjust(hspace=0.14, left=0.02, right=0.98, top=0.96, bottom=0.04)
    t_w = np.linspace(0, 1, len(wave))
    w = wave / (np.max(np.abs(wave)) + 1e-6)
    ax1.fill_between(t_w, -np.abs(w), np.abs(w), color=HEX["p_blue"], alpha=0.90)
    ax1.plot(t_w, w, color=HEX["d_blue"], lw=0.75)
    t_v = np.linspace(0, 1, len(vad))
    vad_norm = vad / (np.max(vad) + 1e-6)
    ax1.fill_between(t_v, -1.05, 1.05, where=(vad_norm > 0.35), color=HEX["p_coral"], alpha=0.28)
    ax1.plot(t_v, vad_norm * 0.92, color=HEX["d_coral"], lw=0.85, alpha=0.85)
    ax1.set_xlim(0, 1); ax1.set_ylim(-1.1, 1.1); ax1.axis("off")

    ax2.imshow(spec, origin="lower", aspect="auto", cmap=C.SPEC_CMAP)
    x_p = np.linspace(0, spec.shape[1] - 1, len(vad))
    y_p = spec.shape[0] * (0.20 + 0.55 * vad_norm)
    ax2.plot(x_p, y_p, color=HEX["d_coral"], lw=1.4, alpha=0.92)
    ax2.set_xticks([]); ax2.set_yticks([])
    for spn in ax2.spines.values():
        spn.set_edgecolor(HEX["border"]); spn.set_linewidth(0.75)
    _save_fig_tight(fig, ELEM_DIR / "real_audio_wave_spec.png", dpi=360)

    # 6. Panel A Col 2 Spatial Prior Burst — built directly on the open-eyed Science-style head
    #    illustration with detached sound waves cleanly removed via connected-component masking!
    head_rgba = np.array(Image.open(ELEM_DIR / "illu_head_vocal_anatomy.png").convert("RGBA"))
    fg_mask = head_rgba[:, :, 3] > 20
    labeled, n_comp = ndimage.label(ndimage.binary_dilation(fg_mask, iterations=2))
    if n_comp > 0:
        sizes = ndimage.sum(fg_mask, labeled, range(1, n_comp + 1))
        main_lbl = int(np.argmax(sizes)) + 1
        keep = labeled == main_lbl
        head_only = head_rgba.copy()
        head_only[~keep, 3] = 0
        # Crop tightly to head-only component (upper head+neck focus, trim extra lower torso)
        ys_h, xs_h = np.where(head_only[:, :, 3] > 20)
        y0_h, y1_h = int(ys_h.min()), int(ys_h.max()) + 1
        x0_h, x1_h = int(xs_h.min()), int(xs_h.max()) + 1
        # Keep top 78% of vertical height (clean head + neck bust) with gentle bottom alpha fade
        y1_cut = y0_h + int((y1_h - y0_h) * 0.78)
        bust = head_only[y0_h:y1_cut, x0_h:x1_h].astype(np.float32)
        nb = max(1, int(bust.shape[0] * 0.14))
        bust[-nb:, :, 3] *= np.linspace(1.0, 0.0, nb)[:, None]
        bust_im = Image.fromarray(np.clip(bust, 0, 255).astype(np.uint8), mode="RGBA")
    else:
        bust_im = Image.open(ELEM_DIR / "illu_head_vocal_anatomy.png").convert("RGBA")

    fig, ax = plt.subplots(figsize=(3.15, 2.05), facecolor="none")
    ax.set_xlim(0.0, 10.6); ax.set_ylim(6.7, 0.0); ax.set_aspect("equal"); ax.axis("off")
    # Place crisp open-eyed head+landmark mesh on left half
    bw, bh = bust_im.size
    h_draw = 6.35
    w_draw = h_draw * (bw / bh)
    ax.imshow(bust_im, extent=(0.25, 0.25 + w_draw, 6.50, 6.50 - h_draw), zorder=2)
    # Subtle soft translucent 2D Gaussian query halos aligned to brow, open eyes & mouth
    cx_face = 0.25 + w_draw * 0.62
    ax.add_patch(Ellipse((cx_face, 2.28), 2.05, 0.62, fc=HEX["p_gold"], alpha=0.32, ec=HEX["gold"], lw=0.7, zorder=3))
    ax.add_patch(Ellipse((cx_face, 2.86), 2.15, 0.64, fc=HEX["p_blue"], alpha=0.30, ec=HEX["blue"], lw=0.7, zorder=3))
    ax.add_patch(Ellipse((cx_face + 0.10, 4.38), 1.60, 0.76, fc=HEX["p_coral"], alpha=0.32, ec=HEX["coral"], lw=0.7, zorder=3))
    # 4 crisp pointer lines to regional callout badges on the right
    callouts = [
        ((cx_face + 0.85, 2.22), (7.6, 0.95), "Q1 Brow", HEX["p_gold"], HEX["d_gold"]),
        ((cx_face + 0.95, 2.86), (7.6, 2.45), "Q2 Eyes", HEX["p_blue"], HEX["d_blue"]),
        ((cx_face + 0.75, 4.38), (7.6, 3.95), "Q3 Mouth", HEX["p_coral"], HEX["d_coral"]),
        ((cx_face + 0.60, 5.25), (7.6, 5.45), "Q4 Global", HEX["p_purple"], HEX["d_purple"]),
    ]
    for (x0, y0), (x1, y1), txt, fc, ec in callouts:
        ax.plot([x0, x1 - 1.15], [y0, y1], color=ec, lw=0.95, ls="--", alpha=0.85, zorder=4)
        ax.scatter([x0], [y0], s=14, color=ec, zorder=5)
        ax.add_patch(FancyBboxPatch((x1 - 1.10, y1 - 0.50), 3.45, 1.00,
                                    boxstyle="round,pad=0.04,rounding_size=0.25",
                                    fc=fc, ec=ec, lw=0.9, zorder=5))
        ax.text(x1 + 0.63, y1, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#222530", zorder=6)
    _save_fig_tight(fig, ELEM_DIR / "elem_spatial_prior.png", dpi=360)

    # 7. Exact RADAR Panel D Semicircle 3-Color Risk Gauge with face expressions & needle!
    fig, ax = plt.subplots(figsize=(2.2, 1.35), facecolor="none")
    ax.set_xlim(-1.18, 1.18); ax.set_ylim(-0.22, 1.15); ax.set_aspect("equal"); ax.axis("off")
    zones = [(180, 120, "#9ED4C2"), (120, 60, HEX["p_gold"]), (60, 0, HEX["coral"])]
    for t2, t1, col in zones:
        ax.add_patch(Wedge((0, 0), 1.02, t1, t2, width=0.46, fc=col, ec="#FFFFFF", lw=2.2))
    # Subtle tiny face icons inside left (calm) and right (alert) arcs matching RADAR!
    for cx_f, cy_f, smile in [(-0.68, 0.40, True), (0.68, 0.40, False)]:
        ax.add_patch(Circle((cx_f, cy_f), 0.13, fc="#FFFFFF", ec="none", alpha=0.85, zorder=3))
        ax.scatter([cx_f - 0.045, cx_f + 0.045], [cy_f + 0.03, cy_f + 0.03], s=5, color="#4A5568", zorder=4)
        ang_s = np.linspace(0.2 * np.pi, 0.8 * np.pi, 20)
        if smile:
            ax.plot(cx_f + 0.06 * np.cos(ang_s), cy_f - 0.02 - 0.04 * np.sin(ang_s), color="#4A5568", lw=0.9, zorder=4)
        else:
            ax.plot(cx_f + 0.06 * np.cos(ang_s), cy_f - 0.06 + 0.04 * np.sin(ang_s), color="#4A5568", lw=0.9, zorder=4)
    # Crisp dark pointer needle pointing toward high-confidence segment
    ang_n = np.radians(48)
    ax.plot([0, 0.72 * np.cos(ang_n)], [0, 0.72 * np.sin(ang_n)], color="#2E323D", lw=2.6, solid_capstyle="round", zorder=5)
    ax.add_patch(Circle((0, 0), 0.13, fc="#2E323D", ec="#FFFFFF", lw=1.2, zorder=6))
    _save_fig_tight(fig, ELEM_DIR / "elem_risk_gauge.png", dpi=360)

    # 8. Panel F Sleek Dark-Bezel Monitor 1 (Clinician & Self-Report view: facial clip + mini coral clipboard)
    fig, ax = plt.subplots(figsize=(3.0, 2.05), facecolor="none")
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.9); ax.axis("off")
    # Monitor stand
    ax.add_patch(Polygon([[4.9, 1.35], [6.1, 1.35], [6.35, 0.42], [4.65, 0.42]], fc="#6B7080", ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((3.95, 0.20), 3.1, 0.24, boxstyle="round,pad=0.02,rounding_size=0.10", fc="#4B505E", ec="none", zorder=2))
    # Sleek dark bezel monitor screen
    ax.add_patch(FancyBboxPatch((1.7, 1.32), 7.6, 5.25, boxstyle="round,pad=0.05,rounding_size=0.32", fc="#242730", ec="#3C414E", lw=1.2, zorder=3))
    ax.add_patch(Rectangle((2.05, 1.65), 6.9, 4.55, fc="#13151B", ec="none", zorder=4))
    # Display real facial clip frames + audio wave inside monitor
    ax.imshow(frames[0], extent=(2.35, 5.55, 2.75, 5.95), zorder=5)
    ax.imshow(frames[2], extent=(5.75, 8.75, 2.75, 5.95), zorder=5)
    tw = np.linspace(2.35, 8.75, 140)
    yw = 2.18 + 0.30 * np.sin(18 * tw) * np.exp(-((tw - 5.5) / 2.2) ** 2)
    ax.plot(tw, yw, color=HEX["blue"], lw=1.3, zorder=6)
    # Overlapping mini coral clinical report clipboard on bottom-left (exact RADAR Panel F motif!)
    ax.add_patch(FancyBboxPatch((0.25, 0.45), 2.55, 3.65, boxstyle="round,pad=0.04,rounding_size=0.22",
                                fc="#FFFFFF", ec=HEX["d_coral"], lw=1.6, zorder=7))
    ax.add_patch(FancyBboxPatch((0.95, 3.85), 1.15, 0.42, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=HEX["coral"], ec=HEX["d_coral"], lw=1.0, zorder=8))
    for yi, wbar, col in [(3.35, 1.8, HEX["p_coral"]), (2.85, 1.4, "#D8DCE4"),
                          (2.35, 1.9, HEX["p_coral"]), (1.85, 1.5, "#D8DCE4"), (1.35, 1.7, "#D8DCE4")]:
        ax.add_patch(Rectangle((0.60, yi), wbar, 0.22, fc=col, ec="none", zorder=8))
    _save_fig_tight(fig, ELEM_DIR / "elem_monitor_clinician.png", dpi=360)

    # 9. Panel F Sleek Dark-Bezel Monitor 2 (Standalone FaVoR-VA Output: gauge + 4Q attention face + mini purple report)
    fig, ax = plt.subplots(figsize=(3.0, 2.05), facecolor="none")
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.9); ax.axis("off")
    ax.add_patch(Polygon([[4.9, 1.35], [6.1, 1.35], [6.35, 0.42], [4.65, 0.42]], fc="#6B7080", ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((3.95, 0.20), 3.1, 0.24, boxstyle="round,pad=0.02,rounding_size=0.10", fc="#4B505E", ec="none", zorder=2))
    ax.add_patch(FancyBboxPatch((1.7, 1.32), 7.6, 5.25, boxstyle="round,pad=0.05,rounding_size=0.32", fc="#20222C", ec="#45435A", lw=1.2, zorder=3))
    ax.add_patch(Rectangle((2.05, 1.65), 6.9, 4.55, fc="#13141C", ec="none", zorder=4))
    # Header bar inside screen: "FaVoR-VA Output"
    ax.text(5.5, 5.75, "FaVoR-VA Output", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#E6E2F5", zorder=6)
    # Left half inside screen: mini semicircle risk gauge
    for t2, t1, col in [(180, 120, "#8FD1BC"), (120, 60, HEX["gold"]), (60, 0, HEX["coral"])]:
        ax.add_patch(Wedge((3.75, 2.55), 1.35, t1, t2, width=0.58, fc=col, ec="#13141C", lw=1.4, zorder=5))
    ax.plot([3.75, 3.75 + 0.95 * np.cos(np.radians(46))], [2.55, 2.55 + 0.95 * np.sin(np.radians(46))],
            color="#FFFFFF", lw=2.0, zorder=6)
    ax.add_patch(Circle((3.75, 2.55), 0.16, fc="#FFFFFF", ec="none", zorder=7))
    # Right half inside screen: real 4Q facial attention heatmap
    ax.imshow(img, extent=(5.60, 8.65, 2.05, 5.10), zorder=5)
    ax.imshow(rgba, extent=(5.60, 8.65, 2.05, 5.10), interpolation="bilinear", zorder=6)
    # Overlapping mini purple AI triage clipboard on bottom-left (exact RADAR Panel F motif!)
    ax.add_patch(FancyBboxPatch((0.25, 0.45), 2.55, 3.65, boxstyle="round,pad=0.04,rounding_size=0.22",
                                fc="#FFFFFF", ec=HEX["d_purple"], lw=1.6, zorder=7))
    ax.add_patch(FancyBboxPatch((0.95, 3.85), 1.15, 0.42, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=HEX["purple"], ec=HEX["d_purple"], lw=1.0, zorder=8))
    for yi, wbar, col in [(3.35, 1.8, HEX["p_purple"]), (2.85, 1.5, "#D8DCE4"),
                          (2.35, 1.9, HEX["p_purple"]), (1.85, 1.4, "#D8DCE4"), (1.35, 1.7, "#D8DCE4")]:
        ax.add_patch(Rectangle((0.60, yi), wbar, 0.22, fc=col, ec="none", zorder=8))
    _save_fig_tight(fig, ELEM_DIR / "elem_monitor_favor.png", dpi=360)

    # 10. Dynamic slanted RADAR-style VS emblem (coral left 'V' + purple right 'S' with diagonal slash!)
    fig, ax = plt.subplots(figsize=(1.6, 1.2), facecolor="none")
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.5); ax.axis("off")
    # Diagonal flash streak
    ax.add_patch(Polygon([[6.0, 7.1], [6.6, 7.1], [4.0, 0.4], [3.4, 0.4]], fc="#FFFFFF", ec="none", alpha=0.95, zorder=3))
    # Bold italic V (coral) and S (purple) with crisp white halo
    import matplotlib.patheffects as pe
    t_v = ax.text(3.35, 3.75, "V", ha="center", va="center", fontsize=34, fontweight="bold",
                  style="italic", color=HEX["d_coral"], zorder=4)
    t_v.set_path_effects([pe.withStroke(linewidth=4.0, foreground="#FFFFFF")])
    t_s = ax.text(6.65, 3.55, "S", ha="center", va="center", fontsize=34, fontweight="bold",
                  style="italic", color=HEX["d_purple"], zorder=4)
    t_s.set_path_effects([pe.withStroke(linewidth=4.0, foreground="#FFFFFF")])
    _save_fig_tight(fig, ELEM_DIR / "elem_vs_badge.png", dpi=360)

    # 11. Exact 1:1 high-DPI crops from fig1_full.pdf for fig1_full.pptx (preserving pixel-exact alignment!)
    tmp_png = ROOT / "ai_cache/fig1_full_crop_src.png"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "320", "-singlefile", str(OUT_DIR / "fig1_full.pdf"), str(tmp_png.with_suffix(""))],
        check=True,
    )
    im_full = Image.open(tmp_png).convert("RGBA")
    W_f2, H_f2 = im_full.size

    def _crop_rel(x0, y0, x1, y1, dst_name, transparent_white=True):
        sub = im_full.crop((int(W_f2 * x0 / 1899), int(H_f2 * y0 / 2320),
                            int(W_f2 * x1 / 1899), int(H_f2 * y1 / 2320)))
        if transparent_white:
            arr = np.array(sub)
            bg = (arr[:, :, 0] > 249) & (arr[:, :, 1] > 249) & (arr[:, :, 2] > 249)
            arr[bg, 3] = 0
            sub = Image.fromarray(arr, mode="RGBA")
        sub.save(ELEM_DIR / dst_name)

    _crop_rel(1135, 705, 1895, 1590, "ed2_donuts_corpora.png", transparent_white=True)
    _crop_rel(10, 1625, 985, 2315, "ed2_sankey_28tasks.png", transparent_white=True)
    _crop_rel(990, 1580, 1892, 2318, "fig1_cur_radar.png", transparent_white=True)
    # Panel a crisp embedded micro-visuals (matching fig1_full.pdf 1:1)
    _crop_rel(54, 382, 266, 462, "cur_thumb_gen.png", transparent_white=False)
    _crop_rel(344, 384, 560, 454, "cur_thumb_emo.png", transparent_white=False)
    _crop_rel(634, 388, 852, 454, "cur_thumb_mh.png", transparent_white=False)
    _crop_rel(1265, 134, 1500, 336, "cur_circumplex.png", transparent_white=True)
    # Panel d real input strips (Global 6s & Local 2x2s masked)
    _crop_rel(742, 1054, 924, 1148, "cur_d_global.png", transparent_white=False)
    _crop_rel(935, 1054, 1117, 1148, "cur_d_local.png", transparent_white=False)

    # 3 existing clinical illustrations for fig1_full.pptx — preserve their native RGBA alpha (NO black bg!)
    for src_fn, dst_fn in [("采集v3.png", "clinic_reading.png"),
                           ("自评量表v5.png", "clinic_scales.png"),
                           ("面诊v3.png", "clinic_diagnosis.png")]:
        im_c = Image.open(LOCAL_MAT / src_fn).convert("RGBA")
        arr_c = np.array(im_c)
        ys_c, xs_c = np.where(arr_c[:, :, 3] > 15)
        if len(ys_c) > 0:
            im_c = im_c.crop((max(0, int(xs_c.min()) - 4), max(0, int(ys_c.min()) - 4),
                              min(arr_c.shape[1], int(xs_c.max()) + 5), min(arr_c.shape[0], int(ys_c.max()) + 5)))
        im_c.save(ELEM_DIR / dst_fn)


def generate_all_elements() -> None:
    ELEM_DIR.mkdir(parents=True, exist_ok=True)
    # Clean stale files while preserving standalone user illustrations (*_pastel.png, char_*_2/3.png)
    keep_extra = {
        "char_senior_2.png", "char_senior_3.png",
        "char_junior_2.png", "char_junior_3.png",
        "char_attending_2.png", "char_attending_3.png",
    }
    for f in list(ELEM_DIR.iterdir()):
        if f.is_file() and not f.name.endswith("_pastel.png") and f.name not in keep_extra:
            f.unlink()
    extract_generated_illustrations()
    export_polar_30corpora(ELEM_DIR / "ed2_polar_30corpora.png")
    export_radar_10axis_science(ELEM_DIR / "ed2_radar_10axis.png")
    export_media_and_microvisuals()
    print(f"[ELEMENTS] exported {len(list(ELEM_DIR.glob('*.png')))} crisp elements into {ELEM_DIR}")


# =============================================================================
# 3. Native Editable PPTX Helpers (Zero Shadows, Thin Sleek Arrows, Freeforms)
# =============================================================================

def _strip_shadow(shape) -> None:
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for old in spPr.findall(qn("a:effectLst")):
        spPr.remove(old)
    spPr.append(OxmlElement("a:effectLst"))
    # Also zero out theme <p:style><a:effectRef idx="2"> so LibreOffice renders 100% flat crisp vector!
    style_el = shape._element.find(qn("p:style"))
    if style_el is not None:
        eff_ref = style_el.find(qn("a:effectRef"))
        if eff_ref is not None:
            eff_ref.set("idx", "0")


def _set_alpha(shape, alpha_pct: int) -> None:
    """Set fill opacity (0..100) via native OOXML <a:alpha> on solidFill."""
    spPr = shape._element.spPr
    sf = spPr.find(qn("a:solidFill"))
    if sf is not None:
        srgb = sf.find(qn("a:srgbClr"))
        if srgb is not None:
            for old in srgb.findall(qn("a:alpha")):
                srgb.remove(old)
            al = OxmlElement("a:alpha")
            al.set("val", str(int(alpha_pct * 1000)))
            srgb.append(al)


def _set_gradient(shape, c1_hex: str, c2_hex: str, angle_deg: float = 0.0, a1: int = 100, a2: int = 100) -> None:
    spPr = shape._element.spPr
    for tag in ("a:solidFill", "a:gradFill", "a:noFill"):
        el = spPr.find(qn(tag))
        if el is not None:
            spPr.remove(el)
    gf = OxmlElement("a:gradFill")
    gsLst = OxmlElement("a:gsLst")
    for pos, ch, ap in [("0", c1_hex, a1), ("100000", c2_hex, a2)]:
        gs = OxmlElement("a:gs")
        gs.set("pos", pos)
        sc = OxmlElement("a:srgbClr")
        sc.set("val", ch.lstrip("#").upper())
        if ap < 100:
            al = OxmlElement("a:alpha")
            al.set("val", str(int(ap * 1000)))
            sc.append(al)
        gs.append(sc)
        gsLst.append(gs)
    gf.append(gsLst)
    lin = OxmlElement("a:lin")
    lin.set("ang", str(int((angle_deg % 360) * 60000)))
    lin.set("scaled", "1")
    gf.append(lin)
    spPr.insert(1, gf)


def _set_text(shape, text: str, fs: float = 8.0, bold: bool = False, italic: bool = False,
              color: str = HEX["ink"], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
              margin: float = 0.02, vert270: bool = False, line_sp: float = 1.05):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin * 0.6)
    tf.margin_bottom = Inches(margin * 0.6)
    if vert270:
        bodyPr = tf._txBody.find(qn("a:bodyPr"))
        if bodyPr is not None:
            bodyPr.set("vert", "vert270")
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_sp
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = line
        r.font.name = "Arial"
        r.font.size = Pt(fs)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = rgb(color)
    return shape


def add_box(sl, x, y, w, h, *, fc=HEX["white"], ec=None, lw=0.75, dash=None,
            shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, grad=None, grad_ang=0.0,
            alpha=100, text=None, fs=8.0, bold=False, italic=False, color=HEX["ink"],
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.02, vert270=False, line_sp=1.05):
    sh = sl.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    _strip_shadow(sh)
    if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE and len(sh.adjustments) > 0:
        sh.adjustments[0] = radius
    if grad is not None:
        if len(grad) == 4:
            _set_gradient(sh, grad[0], grad[1], angle_deg=grad_ang, a1=grad[2], a2=grad[3])
        else:
            _set_gradient(sh, grad[0], grad[1], angle_deg=grad_ang)
    elif fc is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fc)
        if alpha < 100:
            _set_alpha(sh, alpha)
    if ec is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(ec)
        sh.line.width = Pt(lw)
        if dash is not None:
            sh.line.dash_style = dash
    if text is not None:
        _set_text(sh, text, fs=fs, bold=bold, italic=italic, color=color,
                  align=align, anchor=anchor, margin=margin, vert270=vert270, line_sp=line_sp)
    return sh


def add_poly(sl, pts: list[tuple[float, float]], *, fc=HEX["white"], ec=None, lw=0.75,
             dash=None, grad=None, grad_ang=0.0, alpha=100, text=None, fs=8.0, bold=False,
             color=HEX["ink"], align=PP_ALIGN.CENTER):
    """Add a native editable freeform polygon from inch coordinates."""
    fb = sl.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=True)
    sh = fb.convert_to_shape()
    _strip_shadow(sh)
    if grad is not None:
        if len(grad) == 4:
            _set_gradient(sh, grad[0], grad[1], angle_deg=grad_ang, a1=grad[2], a2=grad[3])
        else:
            _set_gradient(sh, grad[0], grad[1], angle_deg=grad_ang)
    elif fc is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fc)
        if alpha < 100:
            _set_alpha(sh, alpha)
    if ec is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(ec)
        sh.line.width = Pt(lw)
        if dash is not None:
            sh.line.dash_style = dash
    if text is not None:
        _set_text(sh, text, fs=fs, bold=bold, color=color, align=align)
    return sh


def add_text(sl, x, y, w, h, text: str, *, fs=8.0, bold=False, italic=False,
             color=HEX["ink"], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
             margin=0.01, vert270=False, line_sp=1.05):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _strip_shadow(tb)
    _set_text(tb, text, fs=fs, bold=bold, italic=italic, color=color,
              align=align, anchor=anchor, margin=margin, vert270=vert270, line_sp=line_sp)
    return tb


def add_line_arrow(sl, x1, y1, x2, y2, *, color=HEX["sub"], lw=1.6, head_end=False,
                   tail_end=True, dash=None, end_size="med"):
    """Sleek editorial Science-style thin-shaft arrow (editable PPTX connector!)."""
    conn = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    _strip_shadow(conn)
    conn.line.color.rgb = rgb(color)
    conn.line.width = Pt(lw)
    if dash is not None:
        conn.line.dash_style = dash
    ln = conn._element.spPr.find(qn("a:ln"))
    if ln is not None:
        if head_end:
            he = OxmlElement("a:headEnd")
            he.set("type", "triangle"); he.set("w", end_size); he.set("len", end_size)
            ln.append(he)
        if tail_end:
            te = OxmlElement("a:tailEnd")
            te.set("type", "triangle"); te.set("w", end_size); te.set("len", end_size)
            ln.append(te)
    return conn


def add_pic_fit(sl, path: Path, x, y, max_w, max_h, align="center"):
    with Image.open(path) as im:
        iw, ih = im.size
    s = min(max_w / iw, max_h / ih)
    pw, ph = iw * s, ih * s
    px = x + (max_w - pw) / 2 if align == "center" else (x if align == "left" else x + max_w - pw)
    py = y + (max_h - ph) / 2
    pic = sl.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    _strip_shadow(pic)
    return pic


def add_panel_letter(sl, letter: str, x, y):
    add_text(sl, x, y, 0.34, 0.30, letter, fs=16.5, bold=True, color="#111111", align=PP_ALIGN.LEFT)


def add_token_column(sl, x, y, w, h, *, ec: str, slot_fc: str, n_top=3, n_bot=2):
    """Exact RADAR Panel A vertical feature-vector token stack (native editable shapes)."""
    # Slight stacked-depth shadow card behind (exact RADAR 3D stack!)
    add_box(sl, x + 0.035, y - 0.035, w, h, fc=HEX["white"], ec=ec, lw=0.6, radius=0.14)
    add_box(sl, x, y, w, h, fc=HEX["white"], ec=ec, lw=0.85, radius=0.14)
    pad_x = 0.035
    sw = w - 2 * pad_x
    sh = 0.115
    gap = 0.045
    # Top slots
    for i in range(n_top):
        sy = y + 0.07 + i * (sh + gap)
        add_box(sl, x + pad_x, sy, sw, sh, fc=slot_fc, ec=ec, lw=0.5, radius=0.18)
    # Ellipsis dots in middle
    mid_y = y + 0.07 + n_top * (sh + gap) + 0.01
    add_text(sl, x, mid_y - 0.03, w, 0.22, "⋮", fs=10.5, bold=True, color=ec, margin=0.0)
    # Bottom slots
    for i in range(n_bot):
        sy = y + h - 0.07 - (n_bot - i) * sh - (n_bot - 1 - i) * gap
        add_box(sl, x + pad_x, sy, sw, sh, fc=slot_fc, ec=ec, lw=0.5, radius=0.18)


def add_av_badge(sl, x, y, d=0.28, label="AV", fc="#ECE8F7", ec="#867BB8"):
    """Clean RADAR-style soft circular lilac metric badge (replacing CT circle badge)."""
    add_box(sl, x, y, d, d, fc=fc, ec=ec, lw=0.95, shape_type=MSO_SHAPE.OVAL,
            text=label, fs=6.4, bold=True, color=ec, margin=0.0)


def add_3d_pedestal(sl, x, y_top, w, h_front, dx_iso=0.14, dy_iso=0.10, label="FaVoR"):
    """Exact RADAR Panel F isometric 3D lilac pedestal block built from 3 native editable polygons."""
    # Left side parallelogram (darker lilac)
    add_poly(sl, [(x - dx_iso, y_top - dy_iso), (x, y_top),
                  (x, y_top + h_front), (x - dx_iso, y_top + h_front - dy_iso)],
             fc=HEX["ped_side"], ec="#A89EC9", lw=0.55)
    # Top parallelogram (lightest lilac)
    add_poly(sl, [(x - dx_iso, y_top - dy_iso), (x + w - dx_iso, y_top - dy_iso),
                  (x + w, y_top), (x, y_top)],
             fc=HEX["ped_top"], ec="#B5ACDA", lw=0.55)
    # Front face rectangle (medium lilac)
    add_box(sl, x, y_top, w, h_front, fc=HEX["ped_front"], ec="#AFA5D4", lw=0.6,
            shape_type=MSO_SHAPE.RECTANGLE, text=label, fs=6.6, bold=True, color=HEX["d_purple"], margin=0.01)


# =============================================================================
# 4. Build fig1_full_ed2.pptx — Pixel-Faithful RADAR Science Architecture
# =============================================================================

def build_fig1_ed2() -> Path:
    prs = Presentation()
    W, H = 10.0, 13.30  # Exact 1:1.33 aspect ratio of science.aec6129-f1.jpg
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    bg = sl.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb("#FFFFFF")

    # =========================================================================
    # PANEL A (y: 0.28 .. 3.96) — 3 Borderless Soft Columns + True Chevron Headers
    # =========================================================================
    add_panel_letter(sl, "A", 0.08, 0.02)
    ay_hdr = 0.28
    ah_hdr = 0.34
    ay_body = ay_hdr + ah_hdr
    ah_body = 3.34
    notch = 0.14

    # 3 Column coordinates (matching RADAR proportions: 29% / 44% / 27%)
    c1_x0, c1_x1 = 0.12, 2.94
    c2_x0, c2_x1 = 3.00, 7.22
    c3_x0, c3_x1 = 7.28, 9.88

    # Borderless soft background bodies (EXACT RADAR!)
    add_box(sl, c1_x0, ay_body, c1_x1 - c1_x0, ah_body, fc=HEX["z_blush"], ec=None, shape_type=MSO_SHAPE.RECTANGLE)
    add_box(sl, c2_x0, ay_body, c2_x1 - c2_x0, ah_body, fc=HEX["z_ivory"], ec=None, shape_type=MSO_SHAPE.RECTANGLE)
    add_box(sl, c3_x0, ay_body, c3_x1 - c3_x0, ah_body, fc=HEX["z_lilac"], ec=None, shape_type=MSO_SHAPE.RECTANGLE)

    # True chevron header polygons (EXACT RADAR '>' ribbon!)
    add_poly(sl, [(c1_x0, ay_hdr), (c1_x1 - notch, ay_hdr), (c1_x1, ay_hdr + ah_hdr / 2),
                  (c1_x1 - notch, ay_body), (c1_x0, ay_body)],
             fc=HEX["z_blush_hdr"], ec=None, text="Data Collection", fs=10.5, bold=True, color=HEX["ink"])
    add_poly(sl, [(c2_x0 - notch + 0.05, ay_hdr), (c2_x1 - notch, ay_hdr), (c2_x1, ay_hdr + ah_hdr / 2),
                  (c2_x1 - notch, ay_body), (c2_x0 - notch + 0.05, ay_body), (c2_x0 + 0.05, ay_hdr + ah_hdr / 2)],
             fc=HEX["z_ivory_hdr"], ec=None, text="FaVoR-VA Architecture", fs=10.5, bold=True, color=HEX["ink"])
    add_poly(sl, [(c3_x0 - notch + 0.05, ay_hdr), (c3_x1, ay_hdr), (c3_x1, ay_body),
                  (c3_x0 - notch + 0.05, ay_body), (c3_x0 + 0.05, ay_hdr + ah_hdr / 2)],
             fc=HEX["z_lilac_hdr"], ec=None, text="PG-AVJEPA Pretraining", fs=10.5, bold=True, color=HEX["ink"])

    # --- COL 1: Data Collection (exact RADAR 2-row borderless layout!) ---
    # Top 2 crisp square-corner thin-bordered stat boxes
    add_box(sl, 0.22, 0.72, 1.00, 0.44, fc=HEX["white"], ec=HEX["border_dark"], lw=0.65,
            shape_type=MSO_SHAPE.RECTANGLE, text="1,208\nvolunteers", fs=7.8, bold=True, color=HEX["ink"])
    add_box(sl, 1.28, 0.72, 1.56, 0.44, fc=HEX["white"], ec=HEX["border_dark"], lw=0.65,
            shape_type=MSO_SHAPE.RECTANGLE, text="2.74M paired AV clips\n4.99M audio (29 corpora)", fs=7.3, bold=True, color=HEX["ink"])

    # Row 1: Isometric clinical recording desk -> thin arrow -> 3-layer stacked facial clips -> coral arrow into Col 2!
    add_pic_fit(sl, ELEM_DIR / "illu_recording_booth.png", 0.20, 1.26, 1.24, 1.04)
    add_text(sl, 0.20, 2.26, 1.24, 0.18, "1. AV Reading", fs=6.8, bold=True, color=HEX["sub"])
    add_line_arrow(sl, 1.44, 1.76, 1.72, 1.76, color=HEX["sub"], lw=1.4, end_size="sm")
    add_pic_fit(sl, ELEM_DIR / "real_stacked_av_clips.png", 1.74, 1.28, 1.04, 0.94)
    # Downward arrow from stacked clips to clipboard (exact RADAR!)
    add_line_arrow(sl, 2.24, 2.24, 2.24, 2.48, color=HEX["sub"], lw=1.3, end_size="sm")
    # Coral arrow flowing rightward into Col 2 Video Encoder!
    add_line_arrow(sl, 2.78, 1.78, 3.10, 1.78, color=HEX["d_coral"], lw=1.9, end_size="med")

    # Row 2: Diverse volunteer crowd -> thin arrow -> Clinical assessment clipboard + psychiatrist -> blue arrow into Col 2!
    add_pic_fit(sl, ELEM_DIR / "illu_volunteer_crowd.png", 0.20, 2.50, 1.18, 1.18)
    add_text(sl, 0.18, 3.70, 1.22, 0.18, "Clinical + Open Cohorts", fs=6.5, bold=True, color=HEX["sub"])
    add_line_arrow(sl, 1.38, 3.16, 1.62, 3.16, color=HEX["sub"], lw=1.4, end_size="sm")
    add_pic_fit(sl, ELEM_DIR / "illu_clipboard_clinician.png", 1.62, 2.50, 1.20, 1.22)
    add_text(sl, 1.56, 3.70, 1.30, 0.18, "2. Scales · 3. DSM-5", fs=6.5, bold=True, color=HEX["sub"])
    # Blue arrow flowing rightward into Col 2 Audio Branch!
    add_line_arrow(sl, 2.80, 3.16, 3.10, 3.16, color=HEX["d_blue"], lw=1.9, end_size="med")

    # --- COL 2: FaVoR-VA Architecture (exact RADAR vertical rotated white pills + prior burst + token columns!) ---
    # Top centered stat box
    add_box(sl, 4.02, 0.72, 2.18, 0.44, fc=HEX["white"], ec=HEX["border_dark"], lw=0.65,
            shape_type=MSO_SHAPE.RECTANGLE, text="Prior-Guided Multimodal Fusion\n5 Video + 5 Audio Layers → 8 Latents", fs=7.2, bold=True, color=HEX["ink"])

    # Upper branch (Video — warm coral thin border, vertical rotated text pills, EXACT RADAR rhythm!)
    vy = 1.26
    vh = 1.14
    add_box(sl, 3.12, vy, 0.36, vh, fc=HEX["white"], ec=HEX["d_coral"], lw=0.95, radius=0.14,
            text="FaVoR-V\n(ViT-L)", fs=7.2, bold=True, color=HEX["ink"], vert270=True, margin=0.01)
    add_box(sl, 3.55, vy, 0.36, vh, fc=HEX["white"], ec=HEX["d_coral"], lw=0.95, radius=0.14,
            text="5-Layer\nProj.", fs=7.0, bold=True, color=HEX["ink"], vert270=True, margin=0.01)
    add_line_arrow(sl, 3.92, vy + vh / 2, 4.10, vy + vh / 2, color=HEX["d_coral"], lw=1.4, end_size="sm")
    # Spatial prior organ-style burst graphic directly on background (NO box!)
    add_pic_fit(sl, ELEM_DIR / "elem_spatial_prior.png", 4.10, vy - 0.04, 1.36, vh + 0.08)
    add_line_arrow(sl, 5.47, vy + vh / 2, 5.65, vy + vh / 2, color=HEX["d_coral"], lw=1.4, end_size="sm")
    add_box(sl, 5.67, vy, 0.42, vh, fc=HEX["white"], ec=HEX["d_coral"], lw=0.95, radius=0.14,
            text="4 Spatial\nQueries", fs=7.0, bold=True, color=HEX["ink"], vert270=True, margin=0.01)
    add_line_arrow(sl, 6.10, vy + vh / 2, 6.24, vy + vh / 2, color=HEX["d_coral"], lw=1.4, end_size="sm")
    add_token_column(sl, 6.26, vy + 0.04, 0.24, vh - 0.06, ec=HEX["d_coral"], slot_fc=HEX["p_coral"])

    # Lower branch (Audio — cool blue thin border, cascading cards -> vertical rotated pills -> token column!)
    auy = 2.58
    auh = 1.16
    # Cascading 3 mini audio cue cards (exact RADAR Pancreas / Kidney / Liver cascading cards!)
    for idx, (lbl_c, dx, dy) in enumerate([("Prosody (6-D)", 0.20, 0.00), ("Mel-Spec", 0.10, 0.14), ("Audio Wave\n& VAD Bias", 0.00, 0.28)]):
        add_box(sl, 3.12 + dx, auy + dy, 0.96, 0.78 if idx == 2 else 0.50,
                fc=HEX["white"], ec=HEX["d_blue"], lw=0.8, radius=0.10,
                text=lbl_c, fs=6.6 if idx == 2 else 6.2, bold=(idx == 2), color=HEX["ink"],
                anchor=MSO_ANCHOR.TOP if idx < 2 else MSO_ANCHOR.MIDDLE, margin=0.03)
    add_line_arrow(sl, 4.26, auy + 0.62, 4.46, auy + 0.62, color=HEX["d_blue"], lw=1.4, end_size="sm")
    add_box(sl, 4.48, auy + 0.04, 0.36, auh - 0.06, fc=HEX["white"], ec=HEX["d_blue"], lw=0.95, radius=0.14,
            text="FaVoR-A\n(Large)", fs=7.2, bold=True, color=HEX["ink"], vert270=True, margin=0.01)
    add_line_arrow(sl, 4.86, auy + 0.62, 5.04, auy + 0.62, color=HEX["d_blue"], lw=1.4, end_size="sm")
    add_box(sl, 5.06, auy + 0.04, 0.42, auh - 0.06, fc=HEX["white"], ec=HEX["d_blue"], lw=0.95, radius=0.14,
            text="2 Temporal\nQueries", fs=7.0, bold=True, color=HEX["ink"], vert270=True, margin=0.01)
    add_line_arrow(sl, 5.50, auy + 0.62, 5.66, auy + 0.62, color=HEX["d_blue"], lw=1.4, end_size="sm")
    # Tiny waveform + VAD badge between queries & token stack
    add_pic_fit(sl, ELEM_DIR / "real_audio_wave_spec.png", 5.66, auy + 0.32, 0.56, 0.56)
    add_token_column(sl, 6.26, auy + 0.04, 0.24, auh - 0.06, ec=HEX["d_blue"], slot_fc=HEX["p_blue"])

    # Right merge column inside Col 2: Bi-Cross Fusion (4 Blocks · 8 Latents · D=768)
    add_line_arrow(sl, 6.53, vy + vh / 2, 6.68, vy + vh / 2, color=HEX["d_coral"], lw=1.3, end_size="sm")
    add_line_arrow(sl, 6.53, auy + 0.62, 6.68, auy + 0.62, color=HEX["d_blue"], lw=1.3, end_size="sm")
    add_box(sl, 6.70, 1.38, 0.44, 2.26, grad=(HEX["p_purple"], HEX["white"]), grad_ang=90,
            ec=HEX["d_purple"], lw=1.05, radius=0.14,
            text="Bi-Cross Fusion\n4 Blk · 8 Latents", fs=7.1, bold=True, color=HEX["d_purple"], vert270=True, margin=0.01)
    # Purple arrow into Col 3 (cleanly aligned at y=1.88 between EMA & Online thumbnails, zero text clash!)
    add_line_arrow(sl, 7.15, 1.88, 7.36, 1.88, color=HEX["d_purple"], lw=1.9, end_size="med")

    # --- COL 3: PG-AVJEPA Pretraining (EXACT RADAR top 3 callouts + radial medallion + purple trapezoid beam + 4x4 matrix!) ---
    # Top 3 tiny double-ended arrow callouts (EXACT RADAR!)
    top_calls = [
        (7.34, 0.72, "cross-modal\nalign", HEX["d_teal"]),
        (8.18, 0.72, "global-local\npred.", HEX["d_gold"]),
        (9.02, 0.72, "SIGReg\nisotropy", HEX["d_coral"]),
    ]
    for tx, ty, tlbl, tcol in top_calls:
        add_line_arrow(sl, tx + 0.06, ty + 0.18, tx + 0.74, ty + 0.18, color=tcol, lw=1.3, head_end=True, tail_end=True, end_size="sm")
        add_text(sl, tx, ty + 0.21, 0.80, 0.28, tlbl, fs=5.8, bold=True, color=tcol, margin=0.0, line_sp=0.95)

    # Upper centerpiece: Center glowing lavender radial medallion + 4 flanking micro-thumbnails!
    cx_m, cy_m, d_m = 8.15, 1.46, 0.86
    # Subtle outer dashed orbit ring (matching RADAR's curved dashed arrows around the circle!)
    add_box(sl, cx_m - 0.05, cy_m - 0.05, d_m + 0.10, d_m + 0.10, fc=None, ec=HEX["gold"], lw=1.0,
            dash=MSO_LINE_DASH_STYLE.DASH, shape_type=MSO_SHAPE.OVAL)
    add_box(sl, cx_m, cy_m, d_m, d_m, grad=(HEX["p_purple"], HEX["purple"]), grad_ang=135,
            ec=HEX["white"], lw=1.4, shape_type=MSO_SHAPE.OVAL,
            text="PG-AVJEPA\nLatent\nModeling", fs=6.8, bold=True, color="#252040", margin=0.02)

    # 4 flanking micro-cards (top-left EMA clean, bot-left Online masked, top-right MSE loss, bot-right Physical priors)
    add_pic_fit(sl, ELEM_DIR / "thumb_face_clean.png", 7.42, 1.24, 0.44, 0.44)
    add_text(sl, 7.34, 1.67, 0.62, 0.24, "EMA Teacher\n(clean)", fs=5.3, bold=True, color=HEX["ink"], margin=0.0)
    add_line_arrow(sl, 7.88, 1.54, 8.12, 1.72, color=HEX["d_purple"], lw=1.0, end_size="sm")

    add_pic_fit(sl, ELEM_DIR / "thumb_face_masked.png", 7.42, 1.98, 0.44, 0.44)
    add_text(sl, 7.34, 2.41, 0.62, 0.24, "Online View\n(40-55% mask)", fs=5.2, bold=True, color=HEX["d_coral"], margin=0.0)
    add_line_arrow(sl, 7.88, 2.18, 8.12, 2.02, color=HEX["d_coral"], lw=1.0, end_size="sm")

    add_box(sl, 9.16, 1.24, 0.64, 0.56, fc=HEX["white"], ec=HEX["border"], lw=0.7, radius=0.12,
            text="MSE Loss\nL_cm+L_gl\n+ L_inv", fs=5.5, bold=True, color=HEX["d_purple"], margin=0.01)
    add_line_arrow(sl, 9.14, 1.56, 8.98, 1.74, color=HEX["d_purple"], lw=1.0, end_size="sm")

    add_box(sl, 9.16, 1.98, 0.64, 0.58, fc=HEX["white"], ec=HEX["border"], lw=0.7, radius=0.12,
            text="Phys. Priors\n16-D Geom.\n6-D Pros.", fs=5.4, bold=True, color=HEX["d_gold"], margin=0.01)
    add_line_arrow(sl, 9.14, 2.18, 8.98, 2.02, color=HEX["d_gold"], lw=1.0, end_size="sm")

    # Downward arrow from medallion to lower dual-level matrix
    add_line_arrow(sl, 8.58, 2.38, 8.58, 2.66, color=HEX["d_purple"], lw=1.2, end_size="sm")

    # Lower centerpiece: Cascading Z_glob/Z_tok cards + PURPLE TRAPEZOID BEAM + 4x4 MATRIX (EXACT RADAR!)
    add_box(sl, 7.50, 2.66, 0.54, 0.46, fc=HEX["z_blush"], ec=HEX["d_coral"], lw=0.7, radius=0.10,
            text="Z_glob\n(Clip)", fs=6.0, bold=True, color=HEX["d_coral"], margin=0.01)
    add_box(sl, 7.42, 3.18, 0.54, 0.46, fc=HEX["z_blue"], ec=HEX["d_blue"], lw=0.7, radius=0.10,
            text="Z_tok\n(Token)", fs=6.0, bold=True, color=HEX["d_blue"], margin=0.01)
    add_text(sl, 7.64, 3.04, 0.24, 0.18, "⇅", fs=8.0, bold=True, color=HEX["d_purple"], margin=0.0)

    # Iconic translucent purple trapezoid beam projecting into the 4x4 matrix!
    add_poly(sl, [(8.00, 2.86), (8.82, 2.74), (8.82, 3.58), (7.96, 3.52)],
             grad=(HEX["purple"], HEX["p_purple"], 50, 15), grad_ang=0.0, ec=None)

    # 4x4 Dual-Level SIGReg & Cross-Modal Matrix (16 native editable squares!)
    mx0, my0, msz, mgap = 8.88, 2.76, 0.175, 0.032
    axis_cols = [HEX["coral"], HEX["gold"], HEX["blue"], HEX["purple"]]
    for k_i in range(4):
        # Tiny colored modality/prior dots on top & left axes (mirroring RADAR's little icons!)
        add_box(sl, mx0 + k_i * (msz + mgap) + 0.04, my0 - 0.13, 0.09, 0.09,
                fc=axis_cols[k_i], ec=None, shape_type=MSO_SHAPE.OVAL)
        add_box(sl, mx0 - 0.13, my0 + k_i * (msz + mgap) + 0.04, 0.09, 0.09,
                fc=axis_cols[k_i], ec=None, shape_type=MSO_SHAPE.OVAL)
        for k_j in range(4):
            sq_fc = HEX["purple"] if k_i == k_j else ("#DDD8EE" if abs(k_i - k_j) == 1 else "#ECEAF6")
            add_box(sl, mx0 + k_j * (msz + mgap), my0 + k_i * (msz + mgap), msz, msz,
                    fc=sq_fc, ec=HEX["d_purple"] if k_i == k_j else HEX["border"], lw=0.65, radius=0.14)
    add_text(sl, 8.20, 3.62, 1.66, 0.30, "Dual-level SIGReg &\ncross-modal objective", fs=6.2, bold=False, color=HEX["sub"], margin=0.0)

    # =========================================================================
    # PANEL B + PANEL C (y: 4.28 .. 6.62) — Pure White Thin-Bordered Cards!
    # =========================================================================
    add_panel_letter(sl, "B", 0.08, 4.02)
    add_panel_letter(sl, "C", 7.42, 4.02)
    by, bh = 4.30, 2.34

    # --- Panel B Left Card: Internal Training and Testing Cohorts ---
    add_box(sl, 0.12, by, 4.30, bh, fc=HEX["white"], ec=HEX["border_light"], lw=0.8, shape_type=MSO_SHAPE.RECTANGLE)
    add_box(sl, 0.12, by, 4.30, 0.33, fc=HEX["z_lilac_hdr"], ec=None, shape_type=MSO_SHAPE.RECTANGLE,
            text="Internal Training and Testing Cohorts", fs=9.8, bold=True, color=HEX["ink"])

    # Hospital icon + label on left (no border!)
    add_pic_fit(sl, ELEM_DIR / "icon_hospital.png", 0.24, by + 0.68, 0.96, 0.86)
    add_text(sl, 0.16, by + 1.56, 1.12, 0.42, "West China\nHospital Network", fs=8.0, bold=True, color=HEX["ink"])

    # EXACT RADAR horizontal purple timeline with vertical divider tick & right arrowhead!
    tl_y = by + 0.78
    add_line_arrow(sl, 1.32, tl_y, 4.30, tl_y, color=HEX["d_purple"], lw=1.8, end_size="sm")
    # Start tick & middle split tick
    add_line_arrow(sl, 1.38, tl_y - 0.08, 1.38, tl_y + 0.08, color=HEX["d_purple"], lw=1.2, tail_end=False)
    add_line_arrow(sl, 3.16, tl_y - 0.12, 3.16, tl_y + 0.12, color=HEX["d_purple"], lw=1.2, tail_end=False)
    add_text(sl, 1.36, by + 0.44, 1.76, 0.28, "Aug 2023–Oct 2025", fs=7.8, bold=False, color=HEX["d_purple"])
    add_text(sl, 3.16, by + 0.44, 1.14, 0.28, "Patient-Disjoint", fs=7.8, bold=False, color=HEX["d_purple"])
    add_text(sl, 1.36, tl_y + 0.05, 1.76, 0.38, "training cohort\n(Clinical + Open)", fs=7.8, bold=True, color=HEX["d_purple"])
    add_text(sl, 3.16, tl_y + 0.05, 1.14, 0.38, "testing cohort\n(Held-out)", fs=7.8, bold=True, color=HEX["d_purple"])

    # Soft circular lilac badges + clean 2-line stats (EXACT RADAR!)
    add_av_badge(sl, 1.44, by + 1.34, d=0.30, label="AV")
    add_text(sl, 1.80, by + 1.30, 1.24, 0.38, "1,208\nparticipants", fs=8.0, bold=True, color=HEX["ink"], align=PP_ALIGN.LEFT)
    add_av_badge(sl, 1.44, by + 1.80, d=0.30, label="Clip")
    add_text(sl, 1.80, by + 1.76, 1.40, 0.40, "2,193 sessions\n57,417 AV clips", fs=7.6, bold=True, color=HEX["ink"], align=PP_ALIGN.LEFT)
    add_av_badge(sl, 3.06, by + 1.54, d=0.30, label="AV")
    add_text(sl, 3.42, by + 1.50, 0.94, 0.40, "379–412\ntest sessions", fs=7.8, bold=True, color=HEX["ink"], align=PP_ALIGN.LEFT)

    # --- Panel B Right Card: External & Public Testing Cohorts (PURE WHITE, 3 CLEAN ICON ROWS — ZERO COLORED BANNERS!) ---
    add_box(sl, 4.52, by, 2.86, bh, fc=HEX["white"], ec=HEX["border_light"], lw=0.8, shape_type=MSO_SHAPE.RECTANGLE)
    add_box(sl, 4.52, by, 2.86, 0.33, fc=HEX["z_lilac_hdr"], ec=None, shape_type=MSO_SHAPE.RECTANGLE,
            text="External & Public Testing Cohorts", fs=9.6, bold=True, color=HEX["ink"])

    ext_rows = [
        (["icon_clinic.png", "icon_clinic.png", "icon_clinic.png"],
         "3 prospective external\noutpatient centers", "600 planned\nparticipants"),
        (["icon_hospital.png", "icon_globe_clinic.png"],
         "6 public affective\nAV corpora", "14 emotion &\nregression tasks"),
        (["icon_globe_clinic.png"],
         "1 cross-lingual\nclinical benchmark", "AVEC2014-PHQ\n(German depr.)"),
    ]
    for r_i, (ic_list, left_lbl, right_lbl) in enumerate(ext_rows):
        ry = by + 0.42 + r_i * 0.63
        # Crisp row of mini pastel lavender icons centered above left label
        n_ic = len(ic_list)
        ic_w = 0.28
        tot_w = n_ic * ic_w + (n_ic - 1) * 0.08
        start_x = 4.60 + (1.42 - tot_w) / 2
        for j_i, ic_fn in enumerate(ic_list):
            add_pic_fit(sl, ELEM_DIR / ic_fn, start_x + j_i * (ic_w + 0.08), ry, ic_w, 0.24)
        add_text(sl, 4.58, ry + 0.25, 1.46, 0.34, left_lbl, fs=7.0, bold=True, color=HEX["ink"], margin=0.0)
        # Right badge + clean 2-line text
        add_av_badge(sl, 6.08, ry + 0.14, d=0.28, label="AV")
        add_text(sl, 6.40, ry + 0.10, 0.94, 0.40, right_lbl, fs=7.3, bold=True, color=HEX["ink"], align=PP_ALIGN.LEFT, margin=0.0)

    # --- Panel C: Flush-Aligned White Card with Enlarged 30-Corpus Polar Ring ---
    add_box(sl, 7.46, by, 2.42, bh, fc=HEX["white"], ec=HEX["border_light"], lw=0.8, shape_type=MSO_SHAPE.RECTANGLE)
    add_text(sl, 7.50, by + 0.04, 2.34, 0.32, "30 Multi-Domain Corpora\n(2.74M AV · 4.99M Audio)", fs=7.8, bold=True, color=HEX["ink"], margin=0.0)
    add_pic_fit(sl, ELEM_DIR / "ed2_polar_30corpora.png", 7.48, by + 0.34, 2.38, 1.98)

    # =========================================================================
    # PANEL D + PANEL E (y: 6.94 .. 10.22) — Exact RADAR 4-Col Flow + Luminous Radar!
    # =========================================================================
    add_panel_letter(sl, "D", 0.08, 6.72)
    add_panel_letter(sl, "E", 5.72, 6.72)
    dy = 6.96

    # --- Panel D Col 1: Pale-lavender vertical rounded pill ("28 Core Tasks" + pastel head/vocal anatomy!) ---
    add_box(sl, 0.14, dy + 0.04, 1.18, 3.06, fc="#F0ECF8", ec="#DAD3EC", lw=0.8, radius=0.14)
    add_text(sl, 0.18, dy + 0.14, 1.10, 0.34, "28 Core\nTasks", fs=9.2, bold=True, color=HEX["d_purple"])
    add_pic_fit(sl, ELEM_DIR / "illu_head_vocal_anatomy.png", 0.20, dy + 0.56, 1.06, 2.02)
    add_text(sl, 0.18, dy + 2.66, 1.10, 0.34, "13 Clinical &\n15 Affective", fs=7.3, bold=True, color=HEX["d_purple"])

    # --- Panel D Col 2: Dashed vertical connector with overlapping purple '?' circle badge (EXACT RADAR!) ---
    add_box(sl, 1.42, dy + 0.94, 0.38, 1.38, fc=HEX["white"], ec="#9C96B8", lw=0.85,
            dash=MSO_LINE_DASH_STYLE.DASH, radius=0.12,
            text="2 Fixed Passages", fs=7.4, bold=True, color="#494366", vert270=True, margin=0.01)
    add_box(sl, 1.45, dy + 0.66, 0.32, 0.32, fc=HEX["purple"], ec=HEX["white"], lw=1.2,
            shape_type=MSO_SHAPE.OVAL, text="?", fs=10.5, bold=True, color=HEX["white"], margin=0.0)
    add_line_arrow(sl, 1.81, dy + 1.56, 1.97, dy + 1.56, color=HEX["d_purple"], lw=1.6, end_size="sm")

    # --- Panel D Col 3: Facial-Vocal Pair Inputs (EXACT RADAR 3 rows with 90° vertical labels + dashed prompt boxes!) ---
    add_box(sl, 1.98, dy, 1.86, 3.12, fc=HEX["white"], ec=HEX["border"], lw=0.85, radius=0.06)
    add_text(sl, 2.02, dy + 0.08, 1.78, 0.26, "Facial-Vocal Pair Inputs", fs=8.8, bold=True, color=HEX["d_purple"])

    # Row 1: Vertical label "Video Clips" | Stacked 3-layer facial clip cards
    add_text(sl, 2.02, dy + 0.42, 0.34, 0.92, "Video\nClips", fs=7.2, bold=True, color="#2D3240", vert270=True, margin=0.0)
    add_pic_fit(sl, ELEM_DIR / "real_stacked_av_clips.png", 2.40, dy + 0.40, 1.34, 0.94)

    # Row 2: Vertical teal/blue label "Audio Wave" | Dashed blue box with real waveform+spec
    add_text(sl, 2.02, dy + 1.40, 0.34, 0.78, "Audio\nWave", fs=7.2, bold=True, color=HEX["d_blue"], vert270=True, margin=0.0)
    add_box(sl, 2.40, dy + 1.42, 1.34, 0.74, fc=HEX["white"], ec=HEX["d_blue"], lw=0.95,
            dash=MSO_LINE_DASH_STYLE.ROUND_DOT, radius=0.04)
    add_pic_fit(sl, ELEM_DIR / "real_audio_wave_spec.png", 2.44, dy + 1.46, 1.26, 0.66)

    # Row 3: Vertical coral label "Session MIL" | Dashed coral box with crisp italic clinical protocol text
    add_text(sl, 2.02, dy + 2.24, 0.34, 0.78, "Session\nMIL", fs=7.2, bold=True, color=HEX["d_coral"], vert270=True, margin=0.0)
    add_box(sl, 2.40, dy + 2.26, 1.34, 0.74, fc=HEX["white"], ec=HEX["d_coral"], lw=0.95,
            dash=MSO_LINE_DASH_STYLE.ROUND_DOT, radius=0.04,
            text="8 paired sentence clips,\n68-pt landmark tracking,\nblinded clinical QC.",
            fs=6.8, italic=True, color="#7D3B38", align=PP_ALIGN.LEFT, margin=0.05)

    # Sleek purple arrow right into Output Zone
    add_line_arrow(sl, 3.86, dy + 1.56, 4.04, dy + 1.56, color=HEX["d_purple"], lw=1.7, end_size="sm")

    # --- Panel D Col 4: Glowing FaVoR-VA Emblem + 2 Clean Output Cards (EXACT RADAR!) ---
    add_text(sl, 4.10, dy - 0.02, 1.52, 0.24, "FaVoR-VA", fs=10.2, bold=True, color=HEX["d_purple"])
    add_pic_fit(sl, ELEM_DIR / "illu_favor_emblem.png", 4.16, dy + 0.20, 1.38, 1.30)
    add_line_arrow(sl, 4.85, dy + 1.50, 4.85, dy + 1.66, color=HEX["d_purple"], lw=1.5, end_size="sm")

    # Output card 1: risk & affect prediction (semicircle gauge!)
    add_box(sl, 4.06, dy + 1.68, 0.76, 1.44, fc=HEX["white"], ec=HEX["border_light"], lw=0.8, radius=0.06)
    add_text(sl, 4.08, dy + 1.72, 0.72, 0.34, "risk &\naffect", fs=7.5, bold=True, color=HEX["d_purple"], margin=0.0)
    add_pic_fit(sl, ELEM_DIR / "elem_risk_gauge.png", 4.11, dy + 2.10, 0.66, 0.48)
    add_text(sl, 4.07, dy + 2.66, 0.74, 0.40, "13 clinical &\n15 affective", fs=6.4, bold=True, color=HEX["sub"], margin=0.0)

    # Output card 2: attention map (square dark-framed 4Q face heatmap!)
    add_box(sl, 4.88, dy + 1.68, 0.76, 1.44, fc=HEX["white"], ec=HEX["border_light"], lw=0.8, radius=0.06)
    add_text(sl, 4.90, dy + 1.72, 0.72, 0.34, "attention\nmap", fs=7.5, bold=True, color=HEX["d_purple"], margin=0.0)
    add_pic_fit(sl, ELEM_DIR / "real_face_attn4q.png", 4.94, dy + 2.10, 0.64, 0.64)
    add_text(sl, 4.89, dy + 2.78, 0.74, 0.28, "4Q facial+vocal", fs=5.8, bold=True, color=HEX["sub"], margin=0.0)

    # --- Panel E: RADAR-Style Luminous 10-Axis Radar Chart (3-row modality legend!) ---
    add_text(sl, 6.02, 6.74, 3.84, 0.24, "28-Task Cross-Domain Benchmark (16 Models)", fs=9.5, bold=True, color=HEX["ink"])
    add_pic_fit(sl, ELEM_DIR / "ed2_radar_10axis.png", 5.68, 6.96, 4.24, 3.24)

    # =========================================================================
    # PANEL F (y: 10.34 .. 13.20) — PURE WHITE CANVAS!
    # Diagonal Staircase of 4 Characters -> Slanted VS Dual-Card -> 3D Pedestals!
    # =========================================================================
    add_panel_letter(sl, "F", 0.08, 10.26)
    fy = 10.52

    # --- Stage 1 (Left, x: 0.14 .. 2.74): Diagonal Ascending Staircase directly on white bg! ---
    # Place Gold Standard badge cleanly beside Panel letter F (zero overlap!)
    add_box(sl, 0.42, 10.28, 2.28, 0.25, fc="#F0ECF8", ec=None, radius=0.30,
            text="Gold Standard: 3 Senior Psychiatrists", fs=6.9, bold=True, color=HEX["d_purple"], margin=0.01)

    stair_chars = [
        ("char_patient.png",   0.14, fy + 1.38, "Group 3", "Self-Report (SCL-90/DSM)", 0.90),
        ("char_junior.png",    0.58, fy + 1.04, "Group 2", "Junior Clinicians", 0.94),
        ("char_attending.png", 1.02, fy + 0.68, "Group 1", "Attending Clinicians", 0.98),
        ("char_senior.png",    1.46, fy + 0.30, "Reference", "Senior Panel (n = 3)", 1.04),
    ]
    for fn, cx_c, cy_c, grp_t, desc_t, ch in stair_chars:
        add_pic_fit(sl, ELEM_DIR / fn, cx_c, cy_c, 0.44, ch)
        lx = cx_c + 0.42 if grp_t != "Group 3" else 0.14
        ly = cy_c + ch - 0.14 if grp_t != "Group 3" else cy_c + ch + 0.02
        add_text(sl, lx, ly, 1.36, 0.30, f"{grp_t}\n{desc_t}", fs=6.3, bold=True,
                 color=HEX["d_purple"] if grp_t == "Reference" else HEX["ink"],
                 align=PP_ALIGN.LEFT, margin=0.0, line_sp=1.0)

    # Thin sleek purple arrow -> Center VS Card
    add_line_arrow(sl, 2.52, fy + 1.15, 2.94, fy + 1.15, color=HEX["d_purple"], lw=2.0, end_size="med")

    # --- Stage 2 (Center, x: 3.00 .. 5.88): RADAR's Iconic DIAGONAL-SPLIT VS Dual-Card! ---
    # Left blush-coral trapezoid card (slanted right edge '\')
    add_poly(sl, [(3.04, fy + 0.02), (4.68, fy + 0.02), (4.22, fy + 2.58), (3.04, fy + 2.58)],
             fc=HEX["z_vs_coral"], ec=None)
    # Right lavender trapezoid card (matching slanted left edge '\')
    add_poly(sl, [(4.82, fy + 0.32), (5.84, fy + 0.32), (5.84, fy + 2.58), (4.36, fy + 2.58)],
             fc=HEX["z_vs_lilac"], ec=None)

    # Left card content: Monitor at top, bold coral title middle, 3-clinician portrait trio bottom!
    add_pic_fit(sl, ELEM_DIR / "elem_monitor_clinician.png", 3.12, fy + 0.08, 1.38, 0.94)
    add_text(sl, 3.08, fy + 1.06, 1.24, 0.46, "Clinicians &\nSelf-Report", fs=8.8, bold=True, color=HEX["d_coral"], align=PP_ALIGN.LEFT)
    add_pic_fit(sl, ELEM_DIR / "illu_clinician_trio.png", 3.16, fy + 1.58, 1.02, 0.94)

    # Right card content: Glowing FaVoR-VA emblem at top, bold purple title middle, FaVoR monitor bottom!
    add_pic_fit(sl, ELEM_DIR / "illu_favor_emblem.png", 4.76, fy + 0.36, 0.96, 0.90)
    add_text(sl, 4.66, fy + 1.24, 1.14, 0.44, "Standalone\nFaVoR-VA", fs=8.8, bold=True, color=HEX["d_purple"], align=PP_ALIGN.CENTER)
    add_pic_fit(sl, ELEM_DIR / "elem_monitor_favor.png", 4.46, fy + 1.66, 1.36, 0.90)

    # Dynamic slanted VS emblem straddling the diagonal cut!
    add_pic_fit(sl, ELEM_DIR / "elem_vs_badge.png", 4.18, fy + 1.02, 0.72, 0.56)

    # Thin sleek purple arrow -> Right 3D Staircase Pedestals
    add_line_arrow(sl, 5.92, fy + 1.15, 6.28, fy + 1.15, color=HEX["d_purple"], lw=2.0, end_size="med")

    # --- Stage 3 (Right, x: 6.36 .. 9.88): RADAR's Iconic ISOMETRIC 3D STAIRCASE PEDESTALS + CROWN! ---
    ped_specs = [
        # (x_front, ped_h, col_h, char_fn, ped_lbl, foot_lbl, is_win)
        (6.48, 0.34, 1.32, "char_patient.png",   "Baseline",  "Self-Report\n(SCL-90/DSM)", False),
        (7.22, 0.52, 1.56, "char_junior.png",    "Junior",    "Junior\nClinicians",        False),
        (7.96, 0.72, 1.80, "char_attending.png", "Attending", "Attending\nClinicians",     False),
        (8.70, 0.96, 2.12, "illu_favor_emblem.png", "FaVoR-VA", "Standalone\nFaVoR-VA",    True),
    ]
    base_y = fy + 2.20
    pw = 0.62

    for px, ph, ch_col, fn, ped_lbl, foot_lbl, is_win in ped_specs:
        # Ascending pastel translucent vertical backdrop column behind each step (EXACT RADAR!)
        col_top = base_y - ch_col
        add_box(sl, px - 0.13, col_top, pw + 0.19, ch_col,
                grad=(HEX["z_gold"] if is_win else "#FBEFE9", HEX["white"]), grad_ang=90,
                ec=HEX["gold"] if is_win else None, lw=1.15 if is_win else 0,
                dash=MSO_LINE_DASH_STYLE.DASH if is_win else None,
                shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)

        # Isometric 3D lilac pedestal block rising left-to-right!
        y_ped_top = base_y - ph
        add_3d_pedestal(sl, px, y_ped_top, pw, ph, dx_iso=0.11, dy_iso=0.08, label=ped_lbl)

        # Full-body character or glowing FaVoR-VA emblem standing cleanly centered on top 3D face!
        if is_win:
            add_pic_fit(sl, ELEM_DIR / fn, px - 0.09, y_ped_top - 0.80, pw + 0.08, 0.74)
            add_pic_fit(sl, ELEM_DIR / "illu_gold_crown.png", px + 0.08, col_top + 0.05, 0.34, 0.24)
        else:
            add_pic_fit(sl, ELEM_DIR / fn, px - 0.07, y_ped_top - 0.96, pw - 0.02, 0.94)

        # Clean blush/lavender footer label tile under each pedestal (EXACT RADAR!)
        add_box(sl, px - 0.09, base_y + 0.05, pw + 0.13, 0.36,
                fc=HEX["ped_foot_win"] if is_win else HEX["ped_foot_bg"],
                ec=HEX["d_purple"] if is_win else "#E8CFC9", lw=0.75 if is_win else 0.55,
                radius=0.08, text=foot_lbl, fs=6.1, bold=True,
                color=HEX["d_purple"] if is_win else HEX["d_coral"], margin=0.01)

    # Far-right tall upward lavender arrow + 90° vertical "AUROC / Sensitivity" label (EXACT RADAR!)
    add_line_arrow(sl, 9.52, base_y, 9.52, fy + 0.12, color=HEX["purple"], lw=3.2, end_size="med")
    add_text(sl, 9.60, fy + 0.25, 0.28, 1.85, "AUROC / Sensitivity", fs=8.4, bold=True,
             color=HEX["d_purple"], vert270=True, margin=0.0)

    out_pptx = OUT_DIR / "fig1_full_ed2.pptx"
    prs.save(str(out_pptx))
    print(f"[PPTX] saved {out_pptx}")
    return out_pptx


# =============================================================================
# 5. Build fig1_full.pptx (1:1 Pixel-Aligned Editable Reconstruction of fig1_full.pdf)
# =============================================================================

def _add_colored_ds_box(sl, x, y, w, h, ds_rows, mod_map, av_col, aud_col, fs=5.8):
    """Add multi-line centered dataset list with per-dataset modality color (editable PPTX text!)."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _strip_shadow(tb)
    tf = tb.text_frame
    tf.clear()
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.01)
    for r_i, items in enumerate(ds_rows):
        p = tf.paragraphs[0] if r_i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.28
        p.space_before = p.space_after = Pt(0)
        for idx_it, nm in enumerate(items):
            if idx_it > 0:
                r_dot = p.add_run()
                r_dot.text = " · "
                r_dot.font.name = "Arial"; r_dot.font.size = Pt(fs); r_dot.font.color.rgb = rgb("#888888")
            r = p.add_run()
            r.text = nm
            r.font.name = "Arial"
            r.font.size = Pt(fs)
            col = av_col if mod_map.get(nm, "A") == "AV" else aud_col
            r.font.color.rgb = rgb(col)


def _add_trapezoid_with_dots(sl, x, y, w, h, fc, c1, c2, taper=0.14):
    """Exact fig1_full.pdf downward tapered trapezoid + subtle 3-layer node dots (editable PPTX!)."""
    add_poly(sl, [(x, y), (x + w, y), (x + w * (1 - taper), y + h), (x + w * taper, y + h)],
             fc=fc, ec=None)
    for li, (fy, n, col) in enumerate([(0.22, 5, c1), (0.50, 4, "#9A9A9A"), (0.78, 3, c2)]):
        pad = w * (0.15 + taper * fy)
        d = min(w, h) * 0.085
        for lx in np.linspace(x + pad, x + w - pad, n):
            add_box(sl, lx - d / 2, y + h * fy - d / 2, d, d, fc=col, ec=HEX["white"], lw=0.35,
                    shape_type=MSO_SHAPE.OVAL)


def build_fig1_current_pptx() -> Path:
    """1:1 coordinate-aligned editable PowerPoint mirror of OUTPUT/figs/主图/fig1_full.pdf."""
    prs = Presentation()
    S = 10.0 / 1899.0  # Exact pixel -> inch scale from fig1_full.py (1899 x 2320)
    W, H = 1899 * S, 2320 * S
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    bg = sl.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb("#FFFFFF")

    U = C.UNI
    px = lambda v: v * S  # noqa: E731

    # Panel letters at EXACT fig1_full.py pixel positions!
    for ch, lx, ly in [("a", 2, 4), ("b", 2, 695), ("c", 720, 695), ("d", 720, 1004),
                       ("e", 1132, 695), ("f", 2, 1610), ("g", 1000, 1610)]:
        add_text(sl, px(lx), px(ly), 0.28, 0.26, ch, fs=12.5, bold=True, color="#111111", align=PP_ALIGN.LEFT)

    # =========================================================================
    # PANEL a (EXACT schematics.py:draw_fig1_panel_a coordinates!)
    # =========================================================================
    # Left & right dashed gradient outer cards
    add_box(sl, px(18), px(18), px(867), px(657), grad=(U["zone_aqua"], U["sage_tint"]), grad_ang=0,
            ec="#D8D8D8", lw=0.75, dash=MSO_LINE_DASH_STYLE.DASH, radius=0.04)
    add_box(sl, px(1210), px(18), px(669), px(657), grad=(U["peach_tint"], U["rose_tint"]), grad_ang=0,
            ec="#D8D8D8", lw=0.75, dash=MSO_LINE_DASH_STYLE.DASH, radius=0.04)

    # Clinical Data Acquisition (top-left)
    add_text(sl, px(36), px(26), px(830), px(30), "Private Clinical Data Acquisition (N = 1,208)",
             fs=8.4, bold=True, color=HEX["ink"])
    for i, (sx0, sx1, fn, lbl) in enumerate([
        (36, 286, "clinic_reading.png", "AV Reading Task"),
        (326, 576, "clinic_scales.png", "Self-Report Scales"),
        (616, 866, "clinic_diagnosis.png", "DSM-5 Diagnosis"),
    ]):
        add_box(sl, px(sx0), px(62), px(sx1 - sx0), px(216), fc=HEX["white"], ec="#DDDDDD", lw=0.65, radius=0.06)
        add_pic_fit(sl, ELEM_DIR / fn, px(sx0 + 10), px(68), px(sx1 - sx0 - 20), px(174))
        add_text(sl, px(sx0), px(246), px(sx1 - sx0), px(28), lbl, fs=6.8, color=HEX["ink"])
        if i < 2:
            add_line_arrow(sl, px(sx1 + 6), px(170), px(sx1 + 34), px(170), color=U["coral_deep"], lw=1.4, end_size="sm")

    # Open Multimodal Datasets (bottom-left)
    add_text(sl, px(36), px(280), px(830), px(24), "Open Multimodal Datasets (29 Public Corpora)",
             fs=8.0, bold=True, color=HEX["ink"])
    add_text(sl, px(210), px(302), px(220), px(22), "● Audio-Visual (13)", fs=6.2, bold=True, color=U["coral_deep"])
    add_text(sl, px(474), px(302), px(220), px(22), "● Audio-only (16)", fs=6.2, bold=True, color=U["aqua_deep"])

    mod_map = C.dataset_modality()
    mod_map.setdefault("Androids", "A")
    mod_map.setdefault("EATD", "A")
    pillars = [
        (36, 286, U["aqua_tint"], U["aqua_deep"], "General AV & Speech (9)", "cur_thumb_gen.png",
         [["VoxTube", "VoxCeleb"], ["CNCVS3", "MAGICDATA"], ["CNCVS2", "AISHELL-1"],
          ["CNCVS1", "CNC-AV"], ["HDTF"]], 472, 174, 6.0),
        (326, 576, U["peach_tint"], U["peach_deep"], "Open Emotion (14)", "cur_thumb_emo.png",
         [["MER242526", "MER2023"], ["ESD-Chinese", "M3ED"], ["EmotionTalk", "CNSCED"],
          ["ASVP-ESD", "IEMOCAP"], ["EMOVIE", "CREMA-D"], ["CSEMOTIONS", "RAVDESS"],
          ["EMNS", "CASIA"]], 460, 192, 5.5),
        (616, 866, U["coral_tint"], U["coral_deep"], "Open Mental Health (6)", "cur_thumb_mh.png",
         [["PDCH", "CMDC"], ["Androids", "AVEC2014"], ["MODMA", "EATD"]], 482, 156, 6.2),
    ]
    for px0, px1, fc, dk, title, th_fn, ds_rows, ty0, th_h, fsz in pillars:
        add_box(sl, px(px0), px(330), px(px1 - px0), px(328), fc=HEX["white"], ec="#DDDDDD", lw=0.65, radius=0.05)
        add_box(sl, px(px0 + 10), px(340), px(px1 - px0 - 20), px(36), fc=fc, ec=None, radius=0.14,
                text=title, fs=6.6, bold=True, color=dk, margin=0.01)
        add_pic_fit(sl, ELEM_DIR / th_fn, px(px0 + 14), px(382), px(px1 - px0 - 28), px(74))
        _add_colored_ds_box(sl, px(px0 + 6), px(ty0), px(px1 - px0 - 12), px(th_h),
                            ds_rows, mod_map, U["coral_deep"], U["aqua_deep"], fs=fsz)

    # Center floating token mosaic + tri-modality FaVoR ring (EXACT schematics.py!)
    rng = np.random.default_rng(7)
    mosaic_cols = C.sample_grad4(6, pastel=0.22)
    for col_i, x_m in enumerate(range(898, 998, 32)):
        for y_m in range(145 + col_i * 26, 545 - col_i * 26, 42):
            if rng.random() < 0.65 - col_i * 0.06:
                sq = float(rng.integers(16, 24))
                mc = mosaic_cols[(col_i + int(y_m // 42)) % len(mosaic_cols)]
                add_box(sl, px(x_m + rng.integers(-3, 3)), px(y_m + rng.integers(-3, 3)), px(sq), px(sq),
                        fc=mc, ec=None, alpha=int(max(32, 78 - col_i * 8)), shape_type=MSO_SHAPE.RECTANGLE)

    cx_m, cy_m = 1094, 346
    add_box(sl, px(cx_m - 92), px(cy_m - 92), px(184), px(184), fc=U["rose_tint"], ec=None, alpha=58, shape_type=MSO_SHAPE.OVAL)
    add_box(sl, px(cx_m - 78), px(cy_m - 78), px(156), px(156), fc=HEX["white"], ec=HEX["purple"], lw=2.6, shape_type=MSO_SHAPE.OVAL)
    add_box(sl, px(cx_m - 62), px(cy_m - 62), px(124), px(124), fc=U["zone_rose"], ec=None, alpha=70, shape_type=MSO_SHAPE.OVAL)
    add_text(sl, px(cx_m - 62), px(cy_m - 30), px(124), px(34), "FaVoR", fs=12.0, bold=True, color=HEX["ink"])
    add_text(sl, px(cx_m - 62), px(cy_m + 6), px(124), px(26), "V · A · VA", fs=6.8, bold=True, color=U["coral_deep"])
    add_line_arrow(sl, px(cx_m + 84), px(cy_m), px(1208), px(cy_m), color=U["coral_deep"], lw=1.6, end_size="sm")

    # Right 2x2 Downstream Tasks (EXACT schematics.py!)
    add_text(sl, px(1232), px(28), px(624), px(32), "Downstream Tasks", fs=8.6, bold=True, color=HEX["ink"])

    # Card 1: Affective Categories (with circumplex plot)
    add_box(sl, px(1232), px(76), px(300), px(280), fc=HEX["white"], ec="#DDDDDD", lw=0.7, radius=0.05)
    add_text(sl, px(1240), px(88), px(284), px(32), "Affective Categories", fs=7.5, color=HEX["ink"])
    add_pic_fit(sl, ELEM_DIR / "cur_circumplex.png", px(1254), px(128), px(256), px(214))

    # Card 2: Affective Intensity (native editable horizontal bars!)
    add_box(sl, px(1556), px(76), px(300), px(280), fc=HEX["white"], ec="#DDDDDD", lw=0.7, radius=0.05)
    add_text(sl, px(1564), px(88), px(284), px(32), "Affective Intensity", fs=7.5, color=HEX["ink"])
    for k, (lbl, frac, col) in enumerate([("Valence", 0.78, U["rose_mid"]), ("Arousal", 0.56, U["peach_mid"]), ("Dominance", 0.68, U["aqua_mid"])]):
        by_b = 166 + k * 56
        add_text(sl, px(1564), px(by_b - 13), px(94), px(26), lbl, fs=6.6, color=HEX["ink"], align=PP_ALIGN.RIGHT)
        add_box(sl, px(1668), px(by_b - 11), px(162), px(22), fc="#F2F2F2", ec=None, shape_type=MSO_SHAPE.RECTANGLE)
        add_box(sl, px(1668), px(by_b - 11), px(162 * frac), px(22), fc=col, ec="#333333", lw=0.5, shape_type=MSO_SHAPE.RECTANGLE)

    # Card 3: Psychiatric Syndromes (native editable pastel pills!)
    add_box(sl, px(1232), px(380), px(300), px(272), fc=HEX["white"], ec="#DDDDDD", lw=0.7, radius=0.05)
    add_text(sl, px(1240), px(392), px(284), px(32), "Psychiatric Syndromes", fs=7.5, color=HEX["ink"])
    for k, (t_lbl, t_fc) in enumerate([("Depression", U["rose_tint"]), ("Anxiety", U["peach_tint"]),
                                       ("Suicidal Ideation", U["aqua_tint"]), ("Sleep & Somatic", U["sage_tint"])]):
        ty_p = 450 + k * 46
        add_box(sl, px(1270), px(ty_p), px(224), px(34), fc=t_fc, ec="#D8D8D8", lw=0.5, radius=0.14,
                text=t_lbl, fs=6.6, color=HEX["ink"])

    # Card 4: Clinical Risk Screening (native editable bars + dashed 90% cutoff!)
    add_box(sl, px(1556), px(380), px(300), px(272), fc=HEX["white"], ec="#DDDDDD", lw=0.7, radius=0.05)
    add_text(sl, px(1564), px(392), px(284), px(32), "Clinical Risk Screening", fs=7.5, color=HEX["ink"])
    rx0, ry0, rw, rh = 1574, 444, 260, 160
    lbl_w = rw * 0.28
    bx_r, bw_r = rx0 + lbl_w, rw - lbl_w - 4
    row_h = rh / 4.0
    bh_r = row_h * 0.54
    for i_r, (r_lbl, r_val, r_col) in enumerate([
        ("Overall", 0.88, U["coral_deep"]), ("Depr.", 0.76, U["rose_mid"]),
        ("Anx.", 0.64, U["peach_mid"]), ("Suic.", 0.81, U["lavender_mid"]),
    ]):
        ry_r = ry0 + i_r * row_h + (row_h - bh_r) / 2
        add_text(sl, px(rx0), px(ry_r - 2), px(lbl_w - 5), px(bh_r + 4), r_lbl, fs=6.0, color=HEX["ink"], align=PP_ALIGN.RIGHT)
        add_box(sl, px(bx_r), px(ry_r), px(bw_r), px(bh_r), fc="#F2F2F2", ec=None, shape_type=MSO_SHAPE.RECTANGLE)
        add_box(sl, px(bx_r), px(ry_r), px(bw_r * r_val), px(bh_r), fc=r_col, ec="#333333", lw=0.5, shape_type=MSO_SHAPE.RECTANGLE)
    thr_x = bx_r + bw_r * 0.55
    add_line_arrow(sl, px(thr_x), px(ry0 + 2), px(thr_x), px(ry0 + rh - 2), color="#555555", lw=0.8,
                   tail_end=False, dash=MSO_LINE_DASH_STYLE.DASH)
    add_text(sl, px(1562), px(610), px(288), px(28), "Calibrated probability (90% spec. cutoff)",
             fs=5.7, italic=True, color=HEX["sub"])

    # =========================================================================
    # PANEL b (Polar 30 Corpora — exact coordinates!)
    # =========================================================================
    add_pic_fit(sl, ELEM_DIR / "ed2_polar_30corpora.png", px(-8), px(708), px(722), px(878))

    # =========================================================================
    # PANEL c (Data Partitioning & Evaluation — EXACT fig1_full.py + translucent flow ribbons!)
    # =========================================================================
    # Subtle soft lavender glow triangle behind Panel c & d
    add_poly(sl, [(px(960), px(685)), (px(1145), px(1580)), (px(650), px(1580))],
             fc=U["zone_rose"], ec=None, alpha=50)
    cx0, cy0 = 735, 710
    add_text(sl, px(cx0), px(cy0), px(383), px(30), "Data Partitioning & Evaluation", fs=7.8, bold=True, color=HEX["ink"])

    r1_y, r1_h = cy0 + 42, 64
    r2_y, r2_h = cy0 + 204, 50
    # 8 native editable translucent flow ribbons (drawn BEFORE boxes so they sit neatly behind!)
    for pts, col, alp in [
        ([(4, r1_y + r1_h), (62, r1_y + r1_h), (70, r2_y), (4, r2_y)], U["aqua"], 60),
        ([(68, r1_y + r1_h), (94, r1_y + r1_h), (90, r2_y), (56, r2_y)], U["peach"], 55),
        ([(174, r1_y + r1_h), (198, r1_y + r1_h), (108, r2_y), (84, r2_y)], U["coral"], 50),
        ([(94, r1_y + r1_h), (120, r1_y + r1_h), (190, r2_y), (132, r2_y)], U["peach"], 60),
        ([(198, r1_y + r1_h), (228, r1_y + r1_h), (246, r2_y), (190, r2_y)], U["coral"], 60),
        ([(120, r1_y + r1_h), (168, r1_y + r1_h), (304, r2_y), (270, r2_y)], U["peach"], 65),
        ([(228, r1_y + r1_h), (302, r1_y + r1_h), (342, r2_y), (304, r2_y)], U["coral"], 65),
        ([(302, r1_y + r1_h), (378, r1_y + r1_h), (378, r2_y), (342, r2_y)], U["rose"], 68),
    ]:
        add_poly(sl, [(px(cx0 + x_), px(y_)) for x_, y_ in pts], fc=col, ec=None, alpha=alp)

    for bx, bw, fc, ec, dsh, txt in [
        (4, 58, U["aqua_tint"], U["aqua_deep"], None, "General\n(9)"),
        (68, 52, U["peach_tint"], U["peach_deep"], None, "Public\nTrain"),
        (120, 48, U["peach"], U["peach_deep"], None, "Public\nTest"),
        (174, 54, U["coral_tint"], U["coral_deep"], None, "Clinical\nTrain"),
        (228, 74, U["coral"], U["coral_deep"], None, "Clinical\nInternal"),
        (302, 76, U["rose_tint"], U["rose_deep"], MSO_LINE_DASH_STYLE.DASH, "Clinical\nExternal"),
    ]:
        add_box(sl, px(cx0 + bx), px(r1_y), px(bw), px(r1_h), fc=fc, ec=ec, lw=0.85, dash=dsh,
                shape_type=MSO_SHAPE.RECTANGLE, text=txt, fs=5.2, bold=True, margin=0.005)

    for bx, bw, g1, g2, ec, lbl in [
        (4, 104, U["aqua_tint"], U["peach_tint"], U["aqua_deep"], "Pretrain"),
        (132, 114, U["peach_tint"], U["coral_tint"], "#555555", "Fine-tune"),
        (270, 108, U["peach"], U["rose"], U["rose_deep"], "Evaluation"),
    ]:
        add_box(sl, px(cx0 + bx), px(r2_y), px(bw), px(r2_h), grad=(g1, g2), grad_ang=0,
                ec=ec, lw=0.95, radius=0.14, text=lbl, fs=7.0, bold=True)
    add_line_arrow(sl, px(cx0 + 110), px(r2_y + r2_h / 2), px(cx0 + 130), px(r2_y + r2_h / 2), color="#333333", lw=1.2, end_size="sm")
    add_line_arrow(sl, px(cx0 + 248), px(r2_y + r2_h / 2), px(cx0 + 268), px(r2_y + r2_h / 2), color="#333333", lw=1.2, end_size="sm")

    # =========================================================================
    # PANEL d (Cross-Modal PG-AVJEPA — EXACT schematics.py:draw_fig1_panel_d!)
    # =========================================================================
    dx0, dy0 = 735, 1020
    add_text(sl, px(dx0), px(dy0), px(387), px(30), "Cross-Modal PG-AVJEPA", fs=8.0, bold=True, color=HEX["ink"])
    add_pic_fit(sl, ELEM_DIR / "cur_d_global.png", px(dx0 + 8), px(dy0 + 34), px(180), px(92))
    add_pic_fit(sl, ELEM_DIR / "cur_d_local.png", px(dx0 + 200), px(dy0 + 34), px(180), px(92))
    add_text(sl, px(dx0 + 8), px(dy0 + 126), px(180), px(22), "Global (6 s)", fs=6.4, color=HEX["ink"])
    add_text(sl, px(dx0 + 196), px(dy0 + 126), px(188), px(22), "Local (2×2 s, masked)", fs=6.2, color=HEX["ink"])

    # Solid & dashed cross arrows
    add_line_arrow(sl, px(dx0 + 97), px(dy0 + 149), px(dx0 + 97), px(dy0 + 179), color=U["aqua_deep"], lw=1.1, end_size="sm")
    add_line_arrow(sl, px(dx0 + 290), px(dy0 + 149), px(dx0 + 290), px(dy0 + 179), color=U["peach_deep"], lw=1.1, end_size="sm")
    add_line_arrow(sl, px(dx0 + 132), px(dy0 + 149), px(dx0 + 255), px(dy0 + 179), color="#888888", lw=0.8, dash=MSO_LINE_DASH_STYLE.DASH, end_size="sm")
    add_line_arrow(sl, px(dx0 + 255), px(dy0 + 149), px(dx0 + 132), px(dy0 + 179), color="#888888", lw=0.8, dash=MSO_LINE_DASH_STYLE.DASH, end_size="sm")

    # Tapered trapezoid encoders with internal node dots (100% editable!)
    _add_trapezoid_with_dots(sl, px(dx0 + 22), px(dy0 + 184), px(150), px(78), C.P1, U["aqua_deep"], U["aqua_mid"], taper=0.14)
    add_text(sl, px(dx0 + 22), px(dy0 + 266), px(150), px(24), "FaVoR-V (ViT-L)", fs=6.5, color=HEX["ink"])
    _add_trapezoid_with_dots(sl, px(dx0 + 215), px(dy0 + 184), px(150), px(78), C.P0, U["peach_deep"], U["peach_mid"], taper=0.14)
    add_text(sl, px(dx0 + 215), px(dy0 + 266), px(150), px(24), "FaVoR-A (Large)", fs=6.5, color=HEX["ink"])

    # Downward arrows -> horizontal segmented token strips
    add_line_arrow(sl, px(dx0 + 97), px(dy0 + 292), px(dx0 + 97), px(dy0 + 320), color=U["aqua_deep"], lw=1.1, end_size="sm")
    add_line_arrow(sl, px(dx0 + 290), px(dy0 + 292), px(dx0 + 290), px(dy0 + 320), color=U["peach_deep"], lw=1.1, end_size="sm")
    for seg_i in range(6):
        add_box(sl, px(dx0 + 30 + seg_i * (134 / 6)), px(dy0 + 324), px(134 / 6), px(17),
                fc="#A6A6A6" if seg_i in (1, 4) else C.P1, ec="#333333", lw=0.5, shape_type=MSO_SHAPE.RECTANGLE)
        add_box(sl, px(dx0 + 223 + seg_i * (134 / 6)), px(dy0 + 324), px(134 / 6), px(17),
                fc="#A6A6A6" if seg_i == 2 else C.P0, ec="#333333", lw=0.5, shape_type=MSO_SHAPE.RECTANGLE)

    # Converging arrows -> Bidirectional V-A Fusion trapezoid
    add_line_arrow(sl, px(dx0 + 97), px(dy0 + 344), px(dx0 + 158), px(dy0 + 372), color=U["coral_deep"], lw=1.1, end_size="sm")
    add_line_arrow(sl, px(dx0 + 290), px(dy0 + 344), px(dx0 + 229), px(dy0 + 372), color=U["coral_deep"], lw=1.1, end_size="sm")
    _add_trapezoid_with_dots(sl, px(dx0 + 42), px(dy0 + 376), px(303), px(66), C.tint(C.C3, 0.48), U["coral_deep"], U["lavender_deep"], taper=0.11)
    add_box(sl, px(dx0 + 74), px(dy0 + 394), px(239), px(30), fc=HEX["white"], ec=None, alpha=82, radius=0.16,
            text="Bidirectional V–A Fusion", fs=6.5, bold=True, color=HEX["ink"], margin=0.01)

    # Fused 8-segment latent token bar -> Latent MSE + Dual-level SIGReg
    add_line_arrow(sl, px(dx0 + 193.5), px(dy0 + 446), px(dx0 + 193.5), px(dy0 + 474), color=U["coral_deep"], lw=1.1, end_size="sm")
    for seg_i in range(8):
        add_box(sl, px(dx0 + 68 + seg_i * (251 / 8)), px(dy0 + 478), px(251 / 8), px(17),
                fc=C.tint(C.grad4(0.16), 0.48), ec="#333333", lw=0.5, shape_type=MSO_SHAPE.RECTANGLE)
    add_line_arrow(sl, px(dx0 + 193.5), px(dy0 + 498), px(dx0 + 193.5), px(dy0 + 522), color=U["aqua_deep"], lw=1.1, end_size="sm")
    add_box(sl, px(dx0 + 26), px(dy0 + 525), px(335), px(32), fc=U["aqua_tint"], ec=U["aqua_deep"], lw=0.85, radius=0.14,
            text="Latent MSE + Dual-level SIGReg", fs=6.6, bold=True, color=HEX["ink"])

    # =========================================================================
    # PANEL e, f, g — Exact 1:1 pixel coordinates from fig1_full.pdf!
    # =========================================================================
    add_pic_fit(sl, ELEM_DIR / "ed2_donuts_corpora.png", px(1135), px(705), px(760), px(885))
    add_pic_fit(sl, ELEM_DIR / "ed2_sankey_28tasks.png", px(10), px(1625), px(975), px(690))
    add_pic_fit(sl, ELEM_DIR / "fig1_cur_radar.png", px(990), px(1580), px(902), px(738))

    out_pptx = OUT_DIR / "fig1_full.pptx"
    prs.save(str(out_pptx))
    print(f"[PPTX] saved {out_pptx}")
    return out_pptx


def main() -> None:
    generate_all_elements()
    ed2_pptx = build_fig1_ed2()
    cur_pptx = build_fig1_current_pptx()

    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(ed2_pptx)],
        check=True,
    )
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "200", "-singlefile", str(OUT_DIR / "fig1_full_ed2.pdf"), str(PREV_DIR / "fig1_full_ed2")],
        check=True,
    )
    # Also export zoomed crops of each vertical band for pixel-level QA!
    im = Image.open(PREV_DIR / "fig1_full_ed2.png")
    W_i, H_i = im.size
    im.crop((0, 0, W_i, int(H_i * 0.31))).save(PREV_DIR / "crop_A.png")
    im.crop((0, int(H_i * 0.30), W_i, int(H_i * 0.51))).save(PREV_DIR / "crop_BC.png")
    im.crop((0, int(H_i * 0.50), W_i, int(H_i * 0.78))).save(PREV_DIR / "crop_DE.png")
    im.crop((0, int(H_i * 0.76), W_i, H_i)).save(PREV_DIR / "crop_F.png")

    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(PREV_DIR), str(cur_pptx)],
        check=True,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "160", "-singlefile", str(PREV_DIR / "fig1_full.pdf"), str(PREV_DIR / "fig1_full_pptx")],
        check=True,
    )
    print(f"[DONE] previews + zoomed panel crops written to {PREV_DIR}")


if __name__ == "__main__":
    main()
