"""Generate Supplementary Figures matching the main paper (fig1-fig5) visual style.

Outputs (all placed in OUTPUT/figs/副图/, plus editable SVG in OUTPUT/figs/副图/svg/):
  1. pretrain_metrics.pdf: 6-panel (a-f) PG-AVJEPA 30,000-step pretraining diagnostics
     from OUTPUT/favors/p2/v2_30k/logs/{history.csv, down_metric.csv}.
  2. qualitative_behavioral_attribution.pdf: 4-panel (a-d) reserved de-identified
     clinical case-study attribution layout (facial attention + prosody + MIL weights).
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

LOG_DIR = ROOT / "OUTPUT/favors/p2/v2_30k/logs"
SUPP_DIR = ROOT / "OUTPUT/figs/副图"
SVG_DIR = SUPP_DIR / "svg"
SUPP_DIR.mkdir(parents=True, exist_ok=True)
SVG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent clinical-journal palette aligned with common.py
PAL = {
    "va": "#DF5951",       # crimson (FaVoR-VA / primary)
    "v": "#4595AD",        # teal-blue (Video)
    "a": "#F58B50",        # warm orange (Audio)
    "green": "#32CC6C",    # emerald (global-local / prosody)
    "purple": "#8B7FD6",   # soft indigo (fusion / geometry)
    "gold": "#D9A404",     # muted ochre (secondary metric)
    "slate": "#5C6B73",    # neutral slate
    "unfreeze": "#777777",
}


def ema(y: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def style_axes(ax, xlabel="Pretraining step (k)", ylabel="", title="", xlim=(0, 30)):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.grid(axis="y", color="#E2E2E2", linewidth=0.45, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(*xlim)
    ax.set_xticks([0, 3, 10, 15, 20, 25, 30])
    ax.set_xticklabels(["0", "3", "10", "15", "20", "25", "30"])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=5.8, labelpad=2.0)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=5.8, labelpad=2.5)
    if title:
        ax.set_title(title, fontsize=6.4, fontweight="bold", pad=4.0, loc="left", color="#1A1A1A")
    ax.tick_params(axis="both", labelsize=5.2, length=2.2, width=0.55, pad=1.5)


def add_unfreeze_marker(ax, y_frac: float = 0.96, show_text: bool = True):
    ax.axvline(3.0, color=PAL["unfreeze"], linestyle="--", linewidth=0.65, alpha=0.85, zorder=2)
    if show_text:
        ax.text(
            3.45, y_frac, "Unfreeze V & A",
            transform=ax.get_xaxis_transform(),
            fontsize=4.6, color="#555555", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.78),
            zorder=5,
        )


def build_pretrain_metrics():
    hist = pd.read_csv(LOG_DIR / "history.csv")
    hist = hist[(hist["step"] >= 50) & (hist["step"] <= 30000)].copy()
    x_k = hist["step"].to_numpy() / 1000.0

    dm = pd.read_csv(LOG_DIR / "down_metric.csv")
    dm = dm[dm["step"] <= 30000].copy()

    # 2x3 layout in pixel coordinates (180 mm wide, ~118 mm tall -> compact, razor-sharp)
    W, H = 1800, 1180
    cv = C.Canvas(W, H, width_mm=180)

    # Panel grid coordinates (extra breathing room after twin-axis Panel d)
    cols = [(95, 525), (715, 1145), (1295, 1725)]
    rows = [(88, 520), (658, 1090)]
    labels = ["a", "b", "c", "d", "e", "f"]

    # ---------------- Panel a: Optimization & SSL Losses ----------------
    ax = cv.ax(cols[0][0], rows[0][0], cols[0][1], rows[0][1])
    cv.label("a", cols[0][0] - 68, rows[0][0] - 42)
    curves_a = [
        ("loss", "Total objective", PAL["va"], 1.35),
        ("loss_cm_a", "Cross-modal audio", PAL["a"], 1.05),
        ("loss_cm_v", "Cross-modal video", PAL["v"], 1.05),
        ("loss_gl", "Global–local", PAL["green"], 1.05),
    ]
    for col, lbl, clr, lw in curves_a:
        raw = hist[col].to_numpy()
        sm = ema(raw, 0.08)
        ax.plot(x_k, raw, color=clr, alpha=0.15, lw=0.45, zorder=2)
        ax.plot(x_k, sm, color=clr, lw=lw, label=lbl, zorder=4)
    style_axes(ax, xlabel="", ylabel="Training loss", title="Pretraining objective convergence")
    ax.set_ylim(0.0, 1.32)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=True)
    ax.legend(loc="upper right", fontsize=4.8, handlelength=1.4, labelspacing=0.28, borderaxespad=0.3)

    # ---------------- Panel b: Cross-Modal & Physical-Prior R² ----------------
    ax = cv.ax(cols[1][0], rows[0][0], cols[1][1], rows[0][1])
    cv.label("b", cols[1][0] - 68, rows[0][0] - 42)
    curves_b = [
        ("r2_pros", "Acoustic prosody prior", PAL["green"], 1.15),
        ("r2_cm_v", "Cross-modal visual target", PAL["v"], 1.15),
        ("r2_geom", "Facial geometry prior", PAL["purple"], 1.25),
        ("r2_cm_a", "Cross-modal audio target", PAL["a"], 1.15),
    ]
    for col, lbl, clr, lw in curves_b:
        raw = np.clip(hist[col].to_numpy(), -0.1, 1.0)
        sm = ema(raw, 0.08)
        ax.plot(x_k, raw, color=clr, alpha=0.14, lw=0.45, zorder=2)
        ax.plot(x_k, sm, color=clr, lw=lw, label=lbl, zorder=4)
    style_axes(ax, xlabel="", ylabel="Explained variance ($R^2$)", title="Latent prediction & physical prior skill")
    ax.set_ylim(0.0, 1.02)
    add_unfreeze_marker(ax, y_frac=0.58, show_text=True)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=4.7,
              handlelength=1.4, labelspacing=0.25, borderaxespad=0.3,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.82)

    # ---------------- Panel c: Anti-Collapse Representation Geometry ----------------
    ax = cv.ax(cols[2][0], rows[0][0], cols[2][1], rows[0][1])
    cv.label("c", cols[2][0] - 68, rows[0][0] - 42)
    rtok = hist["rankme_tok"].to_numpy()
    rpool = hist["rankme_pooled"].to_numpy()
    estd = hist["embedding_std"].to_numpy()

    l1, = ax.plot(x_k, ema(rtok, 0.08), color=PAL["v"], lw=1.25, label="Token effective rank", zorder=4)
    ax.plot(x_k, rtok, color=PAL["v"], alpha=0.14, lw=0.45, zorder=2)
    l2, = ax.plot(x_k, ema(rpool, 0.08), color=PAL["purple"], lw=1.15, label="Clip effective rank", zorder=4)
    ax.plot(x_k, rpool, color=PAL["purple"], alpha=0.14, lw=0.45, zorder=2)

    style_axes(ax, xlabel="", ylabel="Effective rank", title="Full-rank geometry & dispersion")
    ax.set_ylim(0, 172)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=False)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.spines["right"].set_color(PAL["va"])
    l3, = ax2.plot(x_k, ema(estd, 0.08), color=PAL["va"], lw=1.15, linestyle="-", label="Embedding std (right)", zorder=5)
    ax2.axhline(1.0, color=PAL["va"], lw=0.55, linestyle=":", alpha=0.6, zorder=1)
    ax2.set_ylim(0.15, 1.15)
    ax2.set_ylabel("Embedding std", fontsize=5.6, color=PAL["va"], labelpad=2.5)
    ax2.tick_params(axis="y", labelsize=5.0, colors=PAL["va"], length=2.0, width=0.55)

    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right",
              bbox_to_anchor=(0.99, 0.42), fontsize=4.65, handlelength=1.35,
              labelspacing=0.25, frameon=True, facecolor="white", edgecolor="none", framealpha=0.82)

    # ---------------- Panel d: Two-Stage Unfreezing & Anchor Fidelity ----------------
    ax = cv.ax(cols[0][0], rows[1][0], cols[0][1], rows[1][1])
    cv.label("d", cols[0][0] - 68, rows[1][0] - 42)
    fg = hist["fusion_grad_norm"].to_numpy()
    vg = hist["video_grad_norm"].to_numpy()
    ag = hist["audio_grad_norm"].to_numpy()
    anc = hist["loss_anc"].to_numpy()

    l1, = ax.plot(x_k, ema(fg, 0.08), color=PAL["purple"], lw=1.15, label="Fusion grad norm", zorder=4)
    l2, = ax.plot(x_k, ema(vg, 0.08), color=PAL["v"], lw=1.15, label="Video grad norm", zorder=4)
    l3, = ax.plot(x_k, ema(ag, 0.08), color=PAL["a"], lw=1.15, label="Audio grad norm", zorder=4)
    ax.plot(x_k, fg, color=PAL["purple"], alpha=0.10, lw=0.4, zorder=2)
    ax.plot(x_k, vg, color=PAL["v"], alpha=0.10, lw=0.4, zorder=2)
    ax.plot(x_k, ag, color=PAL["a"], alpha=0.10, lw=0.4, zorder=2)

    style_axes(ax, xlabel="Pretraining step (k)", ylabel="Gradient norm", title="Two-stage unfreezing & anchor fidelity")
    ax.set_ylim(0.0, 0.48)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.spines["right"].set_color(PAL["va"])
    l4, = ax2.plot(x_k, ema(anc, 0.08), color=PAL["va"], lw=1.15, linestyle="--", label="Anchor drift loss (right)", zorder=5)
    ax2.set_ylim(0.0, 0.032)
    ax2.set_ylabel("Anchor loss", fontsize=5.6, color=PAL["va"], labelpad=2.5)
    ax2.tick_params(axis="y", labelsize=5.0, colors=PAL["va"], length=2.0, width=0.55)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right",
              fontsize=4.65, handlelength=1.35, labelspacing=0.24,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.84)

    # ---------------- Panel e: Online Frozen k-NN Probe ----------------
    ax = cv.ax(cols[1][0], rows[1][0], cols[1][1], rows[1][1])
    cv.label("e", cols[1][0] - 68, rows[1][0] - 42)
    piv_knn = dm.pivot(index="step", columns="stream", values="knn_cls_f1") * 100.0
    xs_d = piv_knn.index.to_numpy() / 1000.0
    for st, lbl, clr, mk in [
        ("va", "Audio–Visual (VA)", PAL["va"], "o"),
        ("v", "Video stream (V)", PAL["v"], "s"),
        ("a", "Audio stream (A)", PAL["a"], "^"),
    ]:
        ax.plot(xs_d, piv_knn[st].to_numpy(), color=clr, lw=1.3, marker=mk,
                markersize=3.0, markeredgewidth=0.4, markeredgecolor="white", label=lbl, zorder=4)
    style_axes(ax, xlabel="Pretraining step (k)", ylabel="Frozen k-NN macro-F1 (%)",
               title="Online frozen k-NN probe (28 tasks)")
    ax.set_ylim(51.5, 60.8)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=False)
    # Annotate final 30k values cleanly
    for st, clr, dy in [("va", PAL["va"], 0.45), ("v", PAL["v"], 0.45), ("a", PAL["a"], -0.78)]:
        val = piv_knn[st].iloc[-1]
        ax.text(29.8, val + dy, f"{val:.1f}%", fontsize=4.6, fontweight="bold",
                color=clr, ha="right", va="center")
    ax.legend(loc="lower right", fontsize=4.8, handlelength=1.4, labelspacing=0.26,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.84)

    # ---------------- Panel f: Online Frozen Linear Probe ----------------
    ax = cv.ax(cols[2][0], rows[1][0], cols[2][1], rows[1][1])
    cv.label("f", cols[2][0] - 68, rows[1][0] - 42)
    piv_lin = dm.pivot(index="step", columns="stream", values="linear_cls_f1") * 100.0
    for st, lbl, clr, mk in [
        ("va", "Audio–Visual (VA)", PAL["va"], "o"),
        ("v", "Video stream (V)", PAL["v"], "s"),
        ("a", "Audio stream (A)", PAL["a"], "^"),
    ]:
        ax.plot(xs_d, piv_lin[st].to_numpy(), color=clr, lw=1.3, marker=mk,
                markersize=3.0, markeredgewidth=0.4, markeredgecolor="white", label=lbl, zorder=4)
    style_axes(ax, xlabel="Pretraining step (k)", ylabel="Frozen linear macro-F1 (%)",
               title="Online frozen linear probe (28 tasks)")
    ax.set_ylim(49.5, 65.2)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=False)
    for st, clr, dy in [("va", PAL["va"], 0.65), ("v", PAL["v"], 0.65), ("a", PAL["a"], 0.65)]:
        val = piv_lin[st].iloc[-1]
        ax.text(29.8, val + dy, f"{val:.1f}%", fontsize=4.6, fontweight="bold",
                color=clr, ha="right", va="center")
    ax.legend(loc="lower right", fontsize=4.8, handlelength=1.4, labelspacing=0.24,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)

    pdf_out = SUPP_DIR / "pretrain_metrics.pdf"
    png_out = SUPP_DIR / "pretrain_metrics.png"
    svg_out = SVG_DIR / "pretrain_metrics.svg"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(png_out, dpi=240, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(svg_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out} & {png_out}")


def build_qualitative_placeholder():
    """Clean 2x2 de-identified clinical case-study attribution layout (reserved)."""
    W, H = 1800, 1180
    cv = C.Canvas(W, H, width_mm=180)

    # Top subtle banner
    cv.rounded(30, 22, 1770, 82, fc="#F3F6FA", ec="#C7D6E5", r=14, lw=0.7)
    cv.text(
        900, 52,
        "Individual Reading-Session Behavioral Attribution Profiles  (Reserved De-Identified Case Visuals — Single Forward Pass of FaVoR-VA)",
        fontsize=6.4, fontweight="bold", color="#2B3D4F",
    )

    cards = [
        (
            "a", (30, 108, 885, 622), "#FDF1F0", "#DF5951",
            "Major Depression Case  (Clinician RESULT-Depression +)",
            "Upper-face & brow attention\n(de-identified 68-pt landmarks)",
            "Prosody & pause contour across clauses\n(reduced energy variance, slowed articulation)",
            "Session-level MIL clip salience (α₁…α₈)\nhighlighting late-passage expressive blunting",
        ),
        (
            "b", (915, 108, 1770, 622), "#FFF6EC", "#F58B50",
            "Severe Anxiety Case  (Clinician RESULT-Anxiety +)",
            "Periorbital & jaw-tension focus\n(elevated brow-furrow kinematics)",
            "Acoustic spectral flux & voice-activity trace\n(irregular energy bursts & vocal tension)",
            "Session-level MIL clip salience (α₁…α₈)\nhighlighting hesitant clause transitions",
        ),
        (
            "c", (30, 650, 885, 1158), "#F6F2FB", "#8B7FD6",
            "High Suicidal-Risk Case  (MINI Score ≥ 10)",
            "Facial micro-expression map\n(Passage 2 narrative reading)",
            "Inter-clause pause duration & pitch flatness\n(attenuated affective vocal modulation)",
            "Audio–visual coupling & MIL clip salience\n(decoupled facial-vocal reactivity windows)",
        ),
        (
            "d", (915, 650, 1770, 1158), "#EFF9F4", "#32CC6C",
            "Healthy Control Case  (All Clinical Scales Negative)",
            "Balanced 4-query attention\n(fluid brow, eye & mouth motion)",
            "Smooth prosodic contour & natural phrasing\n(stable vocal energy across Passages 1 & 2)",
            "Uniform MIL clip salience (α₁…α₈)\nwith high cross-modal synchrony",
        ),
    ]

    for letter, (x0, y0, x1, y1), bg, accent, title, face_txt, audio_txt, mil_txt in cards:
        # Outer card
        cv.rounded(x0, y0, x1, y1, fc="white", ec="#D5DCE2", r=18, lw=0.75, z=-6)
        # Header bar
        cv.rounded(x0 + 12, y0 + 12, x1 - 12, y0 + 62, fc=bg, ec="none", r=12, z=-4)
        cv.px.text(x0 + 26, y0 + 37, letter, fontsize=9.0, fontweight="bold", color=accent, va="center", ha="left")
        cv.px.text(x0 + 62, y0 + 37, title, fontsize=6.2, fontweight="bold", color="#1A1A1A", va="center", ha="left")

        # Left sub-box: Facial spatial attention overlay
        cv.rounded(x0 + 18, y0 + 78, x0 + 322, y1 - 18, fc="#FAFAFA", ec="#C6CED6", r=12, lw=0.65, ls=(0, (3, 2)), z=-3)
        cv.text(x0 + 170, y0 + 104, "1. Regional Facial Attention", fontsize=5.6, fontweight="bold", color=accent)
        # Subtle face silhouette icon
        cx, cy = x0 + 170, y0 + 245
        circ = plt.Circle((cx, cy), 68, fc="white", ec="#D0D7DE", lw=1.0, ls="--", zorder=-1)
        cv.px.add_patch(circ)
        cv.px.plot([cx - 28, cx - 12], [cy - 18, cy - 18], color="#B8C2CC", lw=1.4)
        cv.px.plot([cx + 12, cx + 28], [cy - 18, cy - 18], color="#B8C2CC", lw=1.4)
        cv.px.plot([cx - 22, cx + 22], [cy + 26, cy + 26], color="#B8C2CC", lw=1.4)
        cv.text(x0 + 170, y1 - 74, face_txt, fontsize=4.65, color="#6C757D", style="italic", linespacing=1.35)

        # Right-top sub-box: Vocal prosody & pause waveform
        cv.rounded(x0 + 340, y0 + 78, x1 - 18, y0 + 286, fc="#FAFAFA", ec="#C6CED6", r=12, lw=0.65, ls=(0, (3, 2)), z=-3)
        cv.text((x0 + 340 + x1 - 18) / 2, y0 + 102, "2. Vocal Prosody, VAD & Pause Contour", fontsize=5.6, fontweight="bold", color=accent)
        # Faint placeholder waveform line
        wx = np.linspace(x0 + 368, x1 - 46, 120)
        wy = y0 + 186 + 22 * np.sin((wx - x0) * 0.06) * np.cos((wx - x0) * 0.017)
        cv.px.plot(wx, wy, color="#D0D7DE", lw=0.9, zorder=-1)
        cv.text((x0 + 340 + x1 - 18) / 2, y0 + 246, audio_txt, fontsize=4.9, color="#6C757D", style="italic", linespacing=1.35)

        # Right-bottom sub-box: Temporal MIL clip weights
        cv.rounded(x0 + 340, y0 + 302, x1 - 18, y1 - 18, fc="#FAFAFA", ec="#C6CED6", r=12, lw=0.65, ls=(0, (3, 2)), z=-3)
        cv.text((x0 + 340 + x1 - 18) / 2, y0 + 326, "3. Temporal MIL Clip Salience (8 Clips)", fontsize=5.6, fontweight="bold", color=accent)
        # Faint 8-bar schematic
        bx0 = x0 + 390
        bw = 36
        gap = 18
        heights = [26, 34, 22, 42, 54, 48, 36, 30]
        for idx, bh in enumerate(heights):
            bx = bx0 + idx * (bw + gap)
            cv.rounded(bx, y0 + 412 - bh, bx + bw, y0 + 412, fc="#E8EDF2", ec="#CED6DE", r=3, lw=0.5, z=-1)
            cv.text(bx + bw / 2, y0 + 426, f"c{idx+1}", fontsize=4.4, color="#9AA5B1")
        cv.text((x0 + 340 + x1 - 18) / 2, y1 - 48, mil_txt, fontsize=4.9, color="#6C757D", style="italic", linespacing=1.35)

    pdf_out = SUPP_DIR / "qualitative_behavioral_attribution.pdf"
    png_out = SUPP_DIR / "qualitative_behavioral_attribution.png"
    svg_out = SVG_DIR / "qualitative_behavioral_attribution.svg"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(png_out, dpi=240, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(svg_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out} & {png_out}")


if __name__ == "__main__":
    build_pretrain_metrics()
    build_qualitative_placeholder()
