"""Generate Supplementary Figures matching the main paper (fig1-fig5) visual style.

Outputs (all placed in OUTPUT/figs/副图/, plus editable SVG in OUTPUT/figs/副图/svg/):
  1. pretrain_metrics.pdf: 6-panel (a-f) PG-AVJEPA 30,000-step pretraining diagnostics
     from OUTPUT/favors/p2/v2_30k/logs/{history.csv, down_metric.csv}.
  2. qualitative_behavioral_attribution.pdf: 4-panel (a-d) reserved de-identified
     clinical case-study attribution layout (facial attention + prosody + MIL weights).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

LOG_DIR = ROOT / "OUTPUT/favors/p2/v2_30k/logs"
INTERP_DIR = ROOT / "OUTPUT/interpretability"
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


def _draw_canonical_face(ax, lw=0.60, color="#FFFFFF", alpha=0.88):
    """Minimalist privacy-safe canonical face wireframe in 7x7 patch coordinates."""
    oval = Ellipse((3.0, 3.15), width=4.3, height=5.3, fill=False, ec=color, lw=lw, alpha=alpha, zorder=5)
    ax.add_patch(oval)
    ax.plot([1.55, 2.55], [1.95, 1.85], color=color, lw=lw, alpha=alpha, zorder=5)
    ax.plot([3.45, 4.45], [1.85, 1.95], color=color, lw=lw, alpha=alpha, zorder=5)
    ax.plot([1.65, 2.45], [2.45, 2.45], color=color, lw=lw * 1.1, alpha=alpha, zorder=5)
    ax.plot([3.55, 4.35], [2.45, 2.45], color=color, lw=lw * 1.1, alpha=alpha, zorder=5)
    ax.plot([3.0, 3.0], [2.45, 3.55], color=color, lw=lw * 0.85, alpha=alpha * 0.85, zorder=5)
    mx = np.linspace(2.15, 3.85, 20)
    my = 4.45 + 0.14 * np.cos((mx - 3.0) * 1.7)
    ax.plot(mx, my, color=color, lw=lw * 1.15, alpha=alpha, zorder=5)


def build_qualitative_cases():
    """2x2 real de-identified held-out clinical case-study attribution profiles (Supp Fig. A.1)."""
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    cases = summary["case_studies"]

    W, H = 1800, 1220
    cv = C.Canvas(W, H, width_mm=180)

    cv.rounded(26, 18, 1774, 72, fc="#F3F6FA", ec="#C7D6E5", r=12, lw=0.7)
    cv.text(
        900, 45,
        "De-Identified Held-Out Reading-Session Behavioral Attribution Profiles  (Single Forward Pass of FaVoR-VA)",
        fontsize=6.2, fontweight="bold", color="#1E293B",
    )

    specs = [
        ("a", "a_depression", (26, 94, 888, 636), "#FDF1F0", "#D94F48", "Major Depression"),
        ("b", "b_anxiety", (912, 94, 1774, 636), "#FFF6EC", "#E8873E", "Clinical Anxiety"),
        ("c", "c_suicidal", (26, 660, 888, 1202), "#F6F2FB", "#7E6BC4", "High Suicidal Risk"),
        ("d", "d_control", (912, 660, 1774, 1202), "#EFF9F4", "#3A9D68", "Healthy Control"),
    ]
    xs = np.arange(1, 9)

    for letter, key, (x0, y0, x1, y1), bg, accent, tag in specs:
        c = cases[key]
        cv.rounded(x0, y0, x1, y1, fc="white", ec="#D5DCE2", r=16, lw=0.75, z=-6)
        cv.rounded(x0 + 12, y0 + 10, x1 - 12, y0 + 58, fc=bg, ec="none", r=10, z=-4)
        cv.px.text(x0 + 24, y0 + 34, letter, fontsize=8.8, fontweight="bold", color=accent, va="center", ha="left")
        scl_s = f"{c['scl_total']:.0f}" if c["scl_total"] is not None else "—"
        dsm_s = f"{c['dsm_total']:.0f}" if c["dsm_total"] is not None else "—"
        mini_s = f"{c['mini_score']:.0f}" if c["mini_score"] is not None else "—"
        hdr_title = f"{tag}  ·  {c['anon_id']} (P{c['passage']}, {c['n_total_clips']} clips)"
        hdr_meta = f"FaVoR-VA P = {c['favor_va_prob']:.2f}  |  SCL-90={scl_s} · DSM-23={dsm_s} · MINI={mini_s}"
        cv.px.text(x0 + 54, y0 + 24, hdr_title, fontsize=5.6, fontweight="bold", color="#1E293B", va="center", ha="left")
        cv.px.text(x0 + 54, y0 + 44, hdr_meta, fontsize=4.65, color="#475569", va="center", ha="left")

        # Left sub-panel: 2x2 real 7x7 spatial attention maps (Q1-Q4)
        cv.text(x0 + 162, y0 + 76, "1. Spatial Query Attention (Q1–Q4)", fontsize=4.9, fontweight="bold", color=accent)
        sp4 = np.asarray(c["spatial_attn_4x7x7"])
        q_lbls = ["Q1 Brow", "Q2 Mid", "Q3 Mouth", "Q4 Posture"]
        q_boxes = [
            (x0 + 24, y0 + 102, x0 + 152, y0 + 286),
            (x0 + 168, y0 + 102, x0 + 296, y0 + 286),
            (x0 + 24, y0 + 324, x0 + 152, y0 + 508),
            (x0 + 168, y0 + 324, x0 + 296, y0 + 508),
        ]
        for qi, (qx0, qy0, qx1, qy1) in enumerate(q_boxes):
            qax = cv.ax(qx0, qy0, qx1, qy1)
            m7 = sp4[qi]
            qax.imshow(m7, cmap="magma", vmin=0.0, vmax=max(float(m7.max()), 1e-4), interpolation="bilinear", origin="upper")
            _draw_canonical_face(qax, lw=0.55, color="#FFFFFF", alpha=0.86)
            qax.set_xticks([])
            qax.set_yticks([])
            for sp in qax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.55)
            qax.set_title(q_lbls[qi], fontsize=4.35, fontweight="bold", color="#334155", pad=2.0)

        # Right-top sub-panel: Real 8-clip vocal dynamic range (dB) + active speech ratio (%)
        ax_p = cv.ax(x0 + 368, y0 + 98, x1 - 54, y0 + 276)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["left"].set_linewidth(0.55)
        ax_p.spines["bottom"].set_linewidth(0.55)
        ax_p.grid(axis="y", color="#E5E9F0", lw=0.4, ls="--", zorder=0)
        vdb = np.asarray(c["clip_vocal_dyn_db"])
        vad = np.asarray(c["clip_active_speech"]) * 100.0
        l1, = ax_p.plot(xs, vdb, color=accent, lw=1.35, marker="o", ms=2.8, mec="white", mew=0.4, label="Vocal dyn. (dB)", zorder=4)
        ax_p.set_ylabel("Dyn. range (dB)", fontsize=4.6, color=accent, labelpad=2.0)
        ax_p.set_ylim(max(0, float(vdb.min()) - 4.0), float(vdb.max()) + 4.5)
        ax_p.set_xticks(xs)
        ax_p.set_xticklabels([f"c{i}" for i in xs], fontsize=4.4)
        ax_p.tick_params(axis="y", labelsize=4.4, colors=accent, length=2.0, width=0.5)
        ax_p.tick_params(axis="x", length=2.0, width=0.5)
        ax_p.set_title("2. Vocal Dynamic Range & Active Speech Ratio", fontsize=4.85, fontweight="bold", color="#1E293B", pad=3.0)

        ax_p2 = ax_p.twinx()
        ax_p2.spines["top"].set_visible(False)
        ax_p2.spines["right"].set_linewidth(0.55)
        ax_p2.spines["right"].set_color("#3F8EAB")
        l2, = ax_p2.plot(xs, vad, color="#3F8EAB", lw=1.1, ls="--", marker="s", ms=2.4, mec="white", mew=0.35, label="Active speech (%)", zorder=3)
        ax_p2.set_ylabel("Active (%)", fontsize=4.5, color="#3F8EAB", labelpad=2.0)
        ax_p2.set_ylim(20, 95)
        ax_p2.tick_params(axis="y", labelsize=4.3, colors="#3F8EAB", length=2.0, width=0.5)
        ax_p.legend([l1, l2], ["Vocal dyn. (dB)", "Active speech (%)"], loc="upper right",
                    fontsize=4.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.82,
                    handlelength=1.1, labelspacing=0.18, ncol=2)

        # Right-bottom sub-panel: Real 8-clip MIL salience weights & clip-level risk prob
        ax_m = cv.ax(x0 + 368, y0 + 332, x1 - 54, y1 - 36)
        ax_m.spines["top"].set_visible(False)
        ax_m.spines["right"].set_visible(False)
        ax_m.spines["left"].set_linewidth(0.55)
        ax_m.spines["bottom"].set_linewidth(0.55)
        ax_m.grid(axis="y", color="#E5E9F0", lw=0.4, ls="--", zorder=0)
        sal = np.asarray(c["clip_salience"])
        cpr = np.asarray(c["clip_risk_prob"])
        bars = ax_m.bar(xs, sal, width=0.58, color=accent, alpha=0.80, ec="#222222", lw=0.45, zorder=3)
        for xi, sv, pv in zip(xs, sal, cpr):
            ax_m.text(xi, sv + 0.008, f"{pv:.2f}", ha="center", va="bottom", fontsize=4.0, color="#334155", fontweight="bold")
        ax_m.axhline(0.125, color="#94A3B8", lw=0.6, ls=":", zorder=2)
        ax_m.set_ylim(0.0, max(0.28, float(sal.max()) + 0.055))
        ax_m.set_xticks(xs)
        ax_m.set_xticklabels([f"Clip {i}" for i in xs], fontsize=4.4)
        ax_m.set_ylabel("MIL weight αᵢ", fontsize=4.6, labelpad=2.0)
        ax_m.set_title("3. Temporal Clip Salience α₁…α₈  (labels = clip risk P)", fontsize=4.85, fontweight="bold", color="#1E293B", pad=3.0)
        ax_m.tick_params(axis="both", labelsize=4.4, length=2.0, width=0.5)

    pdf_out = SUPP_DIR / "qualitative_behavioral_attribution.pdf"
    png_out = SUPP_DIR / "qualitative_behavioral_attribution.png"
    svg_out = SVG_DIR / "qualitative_behavioral_attribution.svg"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(png_out, dpi=240, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(svg_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out} & {png_out}")


def build_behavioral_corr_shap():
    """3-panel quantitative behavioral verification figure (Supp Fig. A.3):
    a: Participant-level Spearman correlation heatmap (behavioral markers + FaVoR-VA probs vs continuous scales);
    b: Top 12 Exact Feature-Level Shapley importance across 4 psychiatric endpoints;
    c: Zero-shot 16-dim FACS prior fidelity & split-half attribution stability."""
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    corr_df = pd.read_csv(INTERP_DIR / "severity_correlations.csv")

    W, H = 1860, 1280
    cv = C.Canvas(W, H, width_mm=180)

    # ---------------- Panel a (Left): Spearman Correlation Heatmap ----------------
    cv.label("a", 8, 8)
    ax_h = cv.ax(280, 74, 830, 1210)
    scales = [
        ("SCL_Total", "SCL-90\nTotal"),
        ("SCL_Depression", "SCL\nDep."),
        ("SCL_Anxiety", "SCL\nAnx."),
        ("SCL_Somatization", "SCL\nSom."),
        ("DSM_Total", "DSM-23\nTotal"),
        ("MINI_Score", "MINI\n(0–33)"),
    ]
    rows_spec = [
        ("prob_SCL-Overall", "FaVoR-VA P(SCL-Overall)"),
        ("prob_RESULT-Depression", "FaVoR-VA P(Clin. Dep.)"),
        ("prob_DSM-SuicidalIdeation", "FaVoR-VA P(Suicidal)"),
        ("prob_DSMxSCL-Depression", "FaVoR-VA P(Dual Dep.)"),
        ("prob_DSMxSCL-Anxiety", "FaVoR-VA P(Dual Anx.)"),
        ("prob_MINI", "FaVoR-VA P(MINI Risk)"),
        ("log_rms_mean", "Vocal loudness (log-RMS)"),
        ("flux_mean", "Spectral flux"),
        ("corner_lift", "Lip-corner lift"),
        ("yaw_std", "Head yaw excursion"),
        ("delta_e_std", "Energy attack (ΔE)"),
        ("zcr_mean", "Zero-crossing rate"),
        ("jaw_drop", "Jaw drop"),
        ("clip_dur_s", "Sentence reading dur."),
        ("mean_pause_s", "Mean pause duration"),
        ("av_mar_corr", "Lip–voice synchrony (r)"),
    ]
    piv_r = corr_df.pivot(index="feature", columns="scale", values="rho")
    piv_q = corr_df.pivot(index="feature", columns="scale", values="q_fdr")
    mat_r = np.array([[float(piv_r.loc[fk, sc]) for sc, _ in scales] for fk, _ in rows_spec])
    mat_q = np.array([[float(piv_q.loc[fk, sc]) for sc, _ in scales] for fk, _ in rows_spec])

    im = ax_h.imshow(mat_r, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    ax_h.axhline(5.5, color="#1E293B", lw=1.2)
    for i in range(mat_r.shape[0]):
        for j in range(mat_r.shape[1]):
            rv, qv = mat_r[i, j], mat_q[i, j]
            st = "***" if qv < 1e-3 else ("**" if qv < 1e-2 else ("*" if qv < 5e-2 else ""))
            txt_c = "white" if abs(rv) > 0.44 else "#1E293B"
            ax_h.text(j, i, f"{rv:+.2f}{st}", ha="center", va="center", fontsize=4.2,
                      fontweight="bold" if st else "normal", color=txt_c)
    ax_h.set_xticks(range(len(scales)))
    ax_h.set_xticklabels([s[1] for s in scales], fontsize=4.8, fontweight="bold", color="#1E293B")
    ax_h.set_yticks(range(len(rows_spec)))
    ax_h.set_yticklabels([r[1] for r in rows_spec], fontsize=4.75, color="#1E293B")
    for idx, tick in enumerate(ax_h.get_yticklabels()):
        if idx < 6:
            tick.set_fontweight("bold")
            tick.set_color("#B83830")
    ax_h.tick_params(length=0)
    for sp in ax_h.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.6)
    ax_h.set_title("Participant-Level Spearman ρ vs. Continuous Clinical Severity",
                   fontsize=5.6, fontweight="bold", color="#1E293B", pad=6.0)
    cax = cv.ax(840, 360, 860, 920)
    cb = cv.fig.colorbar(im, cax=cax)
    cb.set_label("Spearman ρ", fontsize=4.8, labelpad=2.0)
    cb.ax.tick_params(labelsize=4.5, length=2.0)

    # ---------------- Panel b (Right-Top): Feature-Level Exact SHAP Importance ----------------
    cv.label("b", 936, 8)
    ax_s = cv.ax(1154, 74, 1842, 634)
    for sp in ("top", "right"):
        ax_s.spines[sp].set_visible(False)
    ax_s.spines["left"].set_linewidth(0.55)
    ax_s.spines["bottom"].set_linewidth(0.55)
    ax_s.grid(axis="x", color="#E6E9ED", lw=0.45, ls="--", zorder=0)
    ax_s.set_axisbelow(True)

    # Average |SHAP| across the 4 tasks to pick top 12 universal behavioral drivers
    tasks_sh = [
        ("Overall Disorder", "#475569"),
        ("Depression", "#D94F48"),
        ("Anxiety", "#E8873E"),
        ("Suicidal Ideation", "#7E6BC4"),
    ]
    all_keys = [x["key"] for x in summary["shap_analysis"]["Overall Disorder"]["feature_shap"]]
    lbl_map = {x["key"]: x["label"] for x in summary["shap_analysis"]["Overall Disorder"]["feature_shap"]}
    sh_mat = {}
    for tname, _ in tasks_sh:
        sh_mat[tname] = {x["key"]: x["mean_abs_shap"] for x in summary["shap_analysis"][tname]["feature_shap"]}
    mean_rank = sorted(all_keys, key=lambda k: np.mean([sh_mat[t][k] for t, _ in tasks_sh]), reverse=True)[:12]
    y_f = np.arange(len(mean_rank))[::-1]
    bh = 0.19
    offs = [1.5 * bh, 0.5 * bh, -0.5 * bh, -1.5 * bh]
    for ti, (tname, clr) in enumerate(tasks_sh):
        vals = [sh_mat[tname][k] for k in mean_rank]
        ax_s.barh(y_f + offs[ti], vals, height=bh * 0.92, color=clr, alpha=0.88, ec="none", label=tname, zorder=3)
    ax_s.set_yticks(y_f)
    ax_s.set_yticklabels([lbl_map[k] for k in mean_rank], fontsize=4.7, color="#1E293B")
    ax_s.set_xlabel("Mean |SHAP| contribution to log-odds (5-fold participant-grouped CV)", fontsize=5.0, labelpad=2.5)
    ax_s.set_title("Top 12 Explicit Behavioral Drivers (Exact Feature-Level SHAP)", fontsize=5.6, fontweight="bold", color="#1E293B", pad=5.0)
    ax_s.tick_params(axis="x", labelsize=4.7, length=2.2)
    ax_s.tick_params(axis="y", length=0)
    ax_s.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=4.55, handlelength=1.1)

    # ---------------- Panel c (Right-Bottom): Left = 16-Dim FACS Fidelity; Right = Split-Half Stability ----------------
    cv.label("c", 936, 696)
    ax_f = cv.ax(1124, 744, 1476, 1210)
    for sp in ("top", "right"):
        ax_f.spines[sp].set_visible(False)
    ax_f.spines["left"].set_linewidth(0.55)
    ax_f.spines["bottom"].set_linewidth(0.55)
    ax_f.grid(axis="x", color="#E6E9ED", lw=0.45, ls="--", zorder=0)
    ax_f.set_axisbelow(True)

    r_dict = summary["cohort_qc"]["face_geom_pred_r_per_dim"]
    pretty_geom = {
        "yaw_proxy": "Head yaw", "roll_proxy": "Head roll", "mar": "Mouth aperture",
        "motion_jaw": "Jaw motion", "motion_brow_eye": "Brow/eye motion",
        "motion_mouth": "Mouth motion", "motion_nose": "Nose motion",
        "mouth_asym": "Mouth asym.", "jaw_drop": "Jaw drop", "brow_raise_l": "Brow raise (L)",
        "brow_raise_r": "Brow raise (R)", "corner_lift": "Lip-corner lift",
        "ear_r": "Eye EAR (R)", "ear_l": "Eye EAR (L)", "mouth_w": "Mouth width", "brow_furrow": "Brow furrow",
    }
    items_g = sorted(r_dict.items(), key=lambda kv: kv[1], reverse=True)
    yg = np.arange(len(items_g))[::-1]
    vals_g = [v for _, v in items_g]
    clrs_g = ["#3F8EAB" if "motion" not in k else "#7E6BC4" for k, _ in items_g]
    ax_f.barh(yg, vals_g, height=0.68, color=clrs_g, alpha=0.88, ec="none", zorder=3)
    ax_f.axvline(summary["cohort_qc"]["face_geom_pred_r_mean"], color="#D94F48", lw=0.9, ls="--", zorder=4)
    ax_f.text(summary["cohort_qc"]["face_geom_pred_r_mean"] + 0.02, 1.0,
              f"Mean r = {summary['cohort_qc']['face_geom_pred_r_mean']:.2f}",
              fontsize=4.5, fontweight="bold", color="#D94F48", va="center")
    ax_f.set_yticks(yg)
    ax_f.set_yticklabels([pretty_geom.get(k, k) for k, _ in items_g], fontsize=4.35, color="#1E293B")
    ax_f.set_xlim(0.0, 0.96)
    ax_f.set_xlabel("Zero-shot Pearson r vs. 68-pt landmarks", fontsize=4.8, labelpad=2.5)
    ax_f.set_title("16-Dim FACS Prior Fidelity (17,530 clips)", fontsize=5.2, fontweight="bold", color="#1E293B", pad=4.0)
    ax_f.tick_params(axis="x", labelsize=4.6, length=2.2)
    ax_f.tick_params(axis="y", length=0)

    # Panel c Right: Split-Half Attribution Stability (100 random 50/50 participant splits)
    ax_st = cv.ax(1572, 744, 1842, 1210)
    for sp in ("top", "right"):
        ax_st.spines[sp].set_visible(False)
    ax_st.spines["left"].set_linewidth(0.55)
    ax_st.spines["bottom"].set_linewidth(0.55)
    ax_st.grid(axis="x", color="#E6E9ED", lw=0.45, ls="--", zorder=0)
    ax_st.set_axisbelow(True)

    stab = summary["split_half_stability"]
    st_doms = [
        ("Overall Disorder", "Overall\nDisorder", "#475569"),
        ("Anxiety", "Dual\nAnxiety", "#E8873E"),
        ("Depression", "Dual\nDepression", "#D94F48"),
        ("Sleep Problems", "Sleep\nProblems", "#3F8EAB"),
        ("Somatic Symptoms", "Somatic\nSymptoms", "#3A9D68"),
        ("Suicidal Ideation", "Suicidal\nIdeation", "#7E6BC4"),
    ]
    yst = np.arange(len(st_doms))[::-1]
    for si, (dk, dlbl, clr) in enumerate(st_doms):
        mr, sr = stab[dk]["mean_r"], stab[dk]["sd_r"]
        ax_st.barh(yst[si], mr, height=0.56, xerr=sr, color=clr, alpha=0.86, ec="#222222", lw=0.45,
                   error_kw=dict(ecolor="#1E293B", lw=0.85, capsize=2.0), zorder=3)
        ax_st.text(mr + sr + 0.02, yst[si], f"{mr:.2f}", fontsize=4.55, fontweight="bold", color="#1E293B", va="center")
    ax_st.set_yticks(yst)
    ax_st.set_yticklabels([x[1] for x in st_doms], fontsize=4.6, color="#1E293B")
    ax_st.set_xlim(0.0, 1.16)
    ax_st.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_st.set_xlabel("Split-half effect-size r (± SD, 100×)", fontsize=4.8, labelpad=2.5)
    ax_st.set_title("Attribution Stability (50/50 Splits)", fontsize=5.2, fontweight="bold", color="#1E293B", pad=4.0)
    ax_st.tick_params(axis="x", labelsize=4.6, length=2.2)
    ax_st.tick_params(axis="y", length=0)

    pdf_out = SUPP_DIR / "supp_behavioral_corr_shap.pdf"
    png_out = SUPP_DIR / "supp_behavioral_corr_shap.png"
    svg_out = SVG_DIR / "supp_behavioral_corr_shap.svg"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(png_out, dpi=240, bbox_inches="tight", pad_inches=0.04)
    cv.fig.savefig(svg_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out} & {png_out}")


if __name__ == "__main__":
    build_pretrain_metrics()
    build_qualitative_cases()
    build_behavioral_corr_shap()
