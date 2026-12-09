"""Generate Supplementary Figures strictly aligned with MARS / main paper (fig1-fig5) style.

Outputs (PDF ONLY inside OUTPUT/figs/副图/):
  1. pretrain_metrics.pdf: 6-panel (a-f) PG-AVJEPA 30,000-step pretraining diagnostics.
  2. qualitative_behavioral_attribution.pdf: 4-case (a-d) de-identified held-out clinical
     attribution profiles using real 68-pt cohort facial anatomy, prosody traces & MIL weights.
  3. supp_behavioral_corr_shap.pdf: 3-panel (a-c) continuous severity Spearman correlation
     matrix, exact feature-level SHAP, zero-shot 16-dim FACS fidelity & split-half stability.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from fig4_full import ATTN_CMAP, GRP_COLORS, draw_face68_wireframe  # noqa: E402

LOG_DIR = ROOT / "OUTPUT/favors/p2/v2_30k/logs"
INTERP_DIR = ROOT / "OUTPUT/interpretability"
SUPP_DIR = ROOT / "OUTPUT/figs/副图"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

# Strictly imported from common.py unified Fig. 1b spectrum
U = C.UNI
PAL = {
    "va": U["coral_deep"],       # Signature deep rose-coral
    "v": U["aqua_deep"],         # Deep aqua-teal
    "a": U["peach_deep"],        # Warm peach-ochre
    "green": U["sage_deep"],     # Mint-sage
    "purple": U["lavender_deep"],# Soft lavender
    "sky": U["aqua_mid"],        # Mid aqua
    "gold": U["butter_deep"],    # Warm butter-gold
    "unfreeze": "#666666",
}

CORR_CMAP = C.CORR_CMAP


def ema(y: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def _mars_axes(ax, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.6)
        ax.spines[sp].set_color("#222222")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D8D8D8", lw=0.45, ls=(0, (3, 3)), zorder=0)
    ax.set_axisbelow(True)


def _swatch_legend(fig_or_ax, items, ncol=4, fontsize=5.0, **kw):
    handles = [Rectangle((0, 0), 1, 1, fc=clr, ec="#333333", lw=0.45) for _, clr in items]
    labels = [lbl for lbl, _ in items]
    return fig_or_ax.legend(
        handles, labels, ncol=ncol, fontsize=fontsize, frameon=False,
        handlelength=0.95, handleheight=0.95, handletextpad=0.38, columnspacing=1.1,
        handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)}, **kw,
    )


def style_pretrain_axes(ax, xlabel="Pretraining step (k)", ylabel="", title="", xlim=(0, 30)):
    _mars_axes(ax, grid_axis="y")
    ax.set_xlim(*xlim)
    ax.set_xticks([0, 3, 10, 15, 20, 25, 30])
    ax.set_xticklabels(["0", "3", "10", "15", "20", "25", "30"])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=5.8, labelpad=2.0)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=5.8, labelpad=2.5)
    if title:
        ax.set_title(title, fontsize=6.0, fontweight="normal", pad=4.0, loc="left", color="#1A1A1A")
    ax.tick_params(axis="both", labelsize=5.2, length=2.2, width=0.55, pad=1.5)


def add_unfreeze_marker(ax, y_frac: float = 0.96, show_text: bool = True):
    ax.axvline(3.0, color=PAL["unfreeze"], linestyle=(0, (3, 2)), linewidth=0.65, alpha=0.85, zorder=2)
    if show_text:
        ax.text(
            3.45, y_frac, "Unfreeze V & A",
            transform=ax.get_xaxis_transform(),
            fontsize=4.6, color="#444444", ha="left", va="top", zorder=5,
        )


def build_pretrain_metrics():
    hist = pd.read_csv(LOG_DIR / "history.csv")
    hist = hist[(hist["step"] >= 50) & (hist["step"] <= 30000)].copy()
    x_k = hist["step"].to_numpy() / 1000.0

    dm = pd.read_csv(LOG_DIR / "down_metric.csv")
    dm = dm[dm["step"] <= 30000].copy()

    W, H = 1800, 1180
    cv = C.Canvas(W, H, width_mm=180)
    cols = [(95, 525), (715, 1145), (1295, 1725)]
    rows = [(88, 520), (658, 1090)]

    # Panel a
    ax = cv.ax(cols[0][0], rows[0][0], cols[0][1], rows[0][1])
    cv.label("a", cols[0][0] - 68, rows[0][0] - 42)
    for col, lbl, clr, lw in [
        ("loss", "Total objective", PAL["va"], 1.35),
        ("loss_cm_a", "Cross-modal audio", PAL["a"], 1.05),
        ("loss_cm_v", "Cross-modal video", PAL["v"], 1.05),
        ("loss_gl", "Global–local", PAL["green"], 1.05),
    ]:
        raw = hist[col].to_numpy()
        ax.plot(x_k, raw, color=clr, alpha=0.14, lw=0.45, zorder=2)
        ax.plot(x_k, ema(raw, 0.08), color=clr, lw=lw, label=lbl, zorder=4)
    style_pretrain_axes(ax, xlabel="", ylabel="Training loss", title="Pretraining objective convergence")
    ax.set_ylim(0.0, 1.32)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=True)
    ax.legend(loc="upper right", fontsize=4.8, handlelength=1.4, labelspacing=0.28, frameon=False)

    # Panel b
    ax = cv.ax(cols[1][0], rows[0][0], cols[1][1], rows[0][1])
    cv.label("b", cols[1][0] - 68, rows[0][0] - 42)
    for col, lbl, clr, lw in [
        ("r2_pros", "Acoustic prosody prior", PAL["green"], 1.15),
        ("r2_cm_v", "Cross-modal visual target", PAL["v"], 1.15),
        ("r2_geom", "Facial geometry prior", PAL["purple"], 1.25),
        ("r2_cm_a", "Cross-modal audio target", PAL["a"], 1.15),
    ]:
        raw = np.clip(hist[col].to_numpy(), -0.1, 1.0)
        ax.plot(x_k, raw, color=clr, alpha=0.14, lw=0.45, zorder=2)
        ax.plot(x_k, ema(raw, 0.08), color=clr, lw=lw, label=lbl, zorder=4)
    style_pretrain_axes(ax, xlabel="", ylabel="Explained variance ($R^2$)", title="Latent prediction & physical-prior R²")
    ax.set_ylim(0.0, 1.02)
    add_unfreeze_marker(ax, y_frac=0.58, show_text=True)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=4.7, handlelength=1.4,
              labelspacing=0.25, frameon=False)

    # Panel c
    ax = cv.ax(cols[2][0], rows[0][0], cols[2][1], rows[0][1])
    cv.label("c", cols[2][0] - 68, rows[0][0] - 42)
    rtok, rpool, estd = hist["rankme_tok"].to_numpy(), hist["rankme_pooled"].to_numpy(), hist["embedding_std"].to_numpy()
    l1, = ax.plot(x_k, ema(rtok, 0.08), color=PAL["v"], lw=1.25, label="Token effective rank", zorder=4)
    ax.plot(x_k, rtok, color=PAL["v"], alpha=0.14, lw=0.45, zorder=2)
    l2, = ax.plot(x_k, ema(rpool, 0.08), color=PAL["purple"], lw=1.15, label="Clip effective rank", zorder=4)
    ax.plot(x_k, rpool, color=PAL["purple"], alpha=0.14, lw=0.45, zorder=2)
    style_pretrain_axes(ax, xlabel="", ylabel="Effective rank", title="Full-rank geometry & dispersion")
    ax.set_ylim(0, 172)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=False)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.spines["right"].set_color(PAL["va"])
    l3, = ax2.plot(x_k, ema(estd, 0.08), color=PAL["va"], lw=1.15, label="Embedding SD (right)", zorder=5)
    ax2.axhline(1.0, color=PAL["va"], lw=0.55, linestyle=":", alpha=0.6, zorder=1)
    ax2.set_ylim(0.15, 1.15)
    ax2.set_ylabel("Embedding SD", fontsize=5.6, color=PAL["va"], labelpad=2.5)
    ax2.tick_params(axis="y", labelsize=5.0, colors=PAL["va"], length=2.0, width=0.55)
    ax.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="center right",
              bbox_to_anchor=(0.99, 0.42), fontsize=4.65, handlelength=1.35, labelspacing=0.25, frameon=False)

    # Panel d
    ax = cv.ax(cols[0][0], rows[1][0], cols[0][1], rows[1][1])
    cv.label("d", cols[0][0] - 68, rows[1][0] - 42)
    fg, vg, ag, anc = hist["fusion_grad_norm"].to_numpy(), hist["video_grad_norm"].to_numpy(), hist["audio_grad_norm"].to_numpy(), hist["loss_anc"].to_numpy()
    l1, = ax.plot(x_k, ema(fg, 0.08), color=PAL["purple"], lw=1.15, label="Fusion gradient norm", zorder=4)
    l2, = ax.plot(x_k, ema(vg, 0.08), color=PAL["v"], lw=1.15, label="Video gradient norm", zorder=4)
    l3, = ax.plot(x_k, ema(ag, 0.08), color=PAL["a"], lw=1.15, label="Audio gradient norm", zorder=4)
    for arr, clr in ((fg, PAL["purple"]), (vg, PAL["v"]), (ag, PAL["a"])):
        ax.plot(x_k, arr, color=clr, alpha=0.10, lw=0.4, zorder=2)
    style_pretrain_axes(ax, xlabel="Pretraining step (k)", ylabel="Gradient norm", title="Two-stage unfreezing & drift regularization")
    ax.set_ylim(0.0, 0.48)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=True)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.spines["right"].set_color(PAL["va"])
    l4, = ax2.plot(x_k, ema(anc, 0.08), color=PAL["va"], lw=1.15, linestyle="--", label="Drift loss (right)", zorder=5)
    ax2.set_ylim(0.0, 0.032)
    ax2.set_ylabel("Drift loss", fontsize=5.6, color=PAL["va"], labelpad=2.5)
    ax2.tick_params(axis="y", labelsize=5.0, colors=PAL["va"], length=2.0, width=0.55)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.legend([l1, l2, l3, l4], [l.get_label() for l in (l1, l2, l3, l4)], loc="upper right",
              fontsize=4.65, handlelength=1.35, labelspacing=0.24, frameon=False)

    # Panel e
    ax = cv.ax(cols[1][0], rows[1][0], cols[1][1], rows[1][1])
    cv.label("e", cols[1][0] - 68, rows[1][0] - 42)
    piv_knn = dm.pivot(index="step", columns="stream", values="knn_cls_f1") * 100.0
    xs_d = piv_knn.index.to_numpy() / 1000.0
    for st, lbl, clr, mk in [("va", "Audio–Visual (VA)", PAL["va"], "o"), ("v", "Video stream (V)", PAL["v"], "s"), ("a", "Audio stream (A)", PAL["a"], "^")]:
        ax.plot(xs_d, piv_knn[st].to_numpy(), color=clr, lw=1.3, marker=mk, markersize=3.0,
                markeredgewidth=0.4, markeredgecolor=C.darken(clr, 0.72), label=lbl, zorder=4)
    style_pretrain_axes(ax, xlabel="Pretraining step (k)", ylabel="Frozen k-NN macro-F1 (%)", title="Online frozen k-NN probe (28 tasks)")
    ax.set_ylim(51.5, 60.8)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=False)
    for st, clr, dy in [("va", PAL["va"], 0.45), ("v", PAL["v"], 0.45), ("a", PAL["a"], -0.78)]:
        val = piv_knn[st].iloc[-1]
        ax.text(29.8, val + dy, f"{val:.1f}%", fontsize=4.6, fontweight="bold", color=clr, ha="right", va="center")
    ax.legend(loc="lower right", fontsize=4.8, handlelength=1.4, labelspacing=0.26, frameon=False)

    # Panel f
    ax = cv.ax(cols[2][0], rows[1][0], cols[2][1], rows[1][1])
    cv.label("f", cols[2][0] - 68, rows[1][0] - 42)
    piv_lin = dm.pivot(index="step", columns="stream", values="linear_cls_f1") * 100.0
    for st, lbl, clr, mk in [("va", "Audio–Visual (VA)", PAL["va"], "o"), ("v", "Video stream (V)", PAL["v"], "s"), ("a", "Audio stream (A)", PAL["a"], "^")]:
        ax.plot(xs_d, piv_lin[st].to_numpy(), color=clr, lw=1.3, marker=mk, markersize=3.0,
                markeredgewidth=0.4, markeredgecolor=C.darken(clr, 0.72), label=lbl, zorder=4)
    style_pretrain_axes(ax, xlabel="Pretraining step (k)", ylabel="Frozen linear macro-F1 (%)", title="Online frozen linear probe (28 tasks)")
    ax.set_ylim(49.5, 65.2)
    add_unfreeze_marker(ax, y_frac=0.96, show_text=False)
    for st, clr, dy in [("va", PAL["va"], 0.65), ("v", PAL["v"], 0.65), ("a", PAL["a"], 0.65)]:
        val = piv_lin[st].iloc[-1]
        ax.text(29.8, val + dy, f"{val:.1f}%", fontsize=4.6, fontweight="bold", color=clr, ha="right", va="center")
    ax.legend(loc="lower right", fontsize=4.8, handlelength=1.4, labelspacing=0.24, frameon=False)

    pdf_out = SUPP_DIR / "pretrain_metrics.pdf"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out}")


def build_qualitative_cases():
    """Pure-white MARS-style 4-row x 3-col de-identified held-out clinical attribution figure (Supp Fig. A.1).
    No dashboard cards or banners — clean horizontal rows with dashed spatial frames & thin L-axes."""
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    face68 = np.asarray(json.loads((INTERP_DIR / "mean_face68_patch7.json").read_text(encoding="utf-8"))["coords_68x2"])
    cases = summary["case_studies"]

    W, H = 1860, 1460
    cv = C.Canvas(W, H, width_mm=180)

    specs = [
        ("a", "a_depression", GRP_COLORS["Depression"], "Major depression"),
        ("b", "b_anxiety", GRP_COLORS["Anxiety"], "Clinical anxiety"),
        ("c", "c_suicidal", GRP_COLORS["Suicidal Ideation"], "High suicidal risk"),
        ("d", "d_control", GRP_COLORS["Healthy Control"], "Healthy control"),
    ]
    xs = np.arange(1, 9)
    row_h = 340
    y_starts = [36, 392, 748, 1104]

    # Subtle column headers above Row 1
    cv.text(350, 14, "Anatomical spatial query attention (Q1–Q4, 68-pt landmarks)", fontsize=5.6, color="#1A1A1A")
    cv.text(946, 14, "Reading vocal dynamic range & active speech ratio", fontsize=5.6, color="#1A1A1A")
    cv.text(1602, 14, "Temporal clip salience α₁…α₈ (labels = clip risk P)", fontsize=5.6, color="#1A1A1A")

    last_im = None
    for ri, (letter, key, accent, tag) in enumerate(specs):
        c = cases[key]
        y0 = y_starts[ri]
        cv.label(letter, 4, y0 - 2)
        scl_s = f"{c['scl_total']:.0f}" if c["scl_total"] is not None else "—"
        dsm_s = f"{c['dsm_total']:.0f}" if c["dsm_total"] is not None else "—"
        mini_s = f"{c['mini_score']:.0f}" if c["mini_score"] is not None else "—"
        row_hdr = (f"{tag}  ({c['anon_id'].replace('-', ' ')}, Passage {c['passage']}, {c['n_total_clips']} clips)  |  "
                   f"FaVoR-VA P = {c['favor_va_prob']:.2f}  ·  SCL-90 = {scl_s}  ·  DSM-23 = {dsm_s}  ·  MINI = {mini_s}")
        cv.px.text(38, y0 + 12, row_hdr, fontsize=5.35, fontweight="bold", color="#1A1A1A", va="center", ha="left")
        if ri > 0:
            cv.px.plot([28, 1846], [y0 - 14, y0 - 14], color="#DCDCDC", lw=0.6, ls=(0, (3, 3)))

        # Col 1: 1x4 horizontal strip of real 7x7 anatomical spatial attention maps
        sp4 = np.asarray(c["spatial_attn_4x7x7"])
        q_lbls = ["Q1 Brow", "Q2 Mid", "Q3 Mouth", "Q4 Posture"]
        for qi in range(4):
            qx0 = 38 + qi * 160
            qax = cv.ax(qx0, y0 + 52, qx0 + 144, y0 + 266)
            m7 = sp4[qi]
            last_im = qax.imshow(m7 / max(float(m7.max()), 1e-4), cmap=ATTN_CMAP, vmin=0.0, vmax=1.0,
                                 interpolation="bicubic", origin="upper", extent=(-0.5, 6.5, 6.5, -0.5))
            draw_face68_wireframe(qax, face68, lw=0.48, color="#262626", alpha=0.80)
            qax.set_xlim(-0.5, 6.5)
            qax.set_ylim(6.5, -0.5)
            qax.set_xticks([])
            qax.set_yticks([])
            for sp in qax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linestyle("--")
                sp.set_linewidth(0.55)
            if ri == 0:
                qax.set_title(q_lbls[qi], fontsize=4.8, color="#1A1A1A", pad=3.0)

        # Col 2: Clean dual-axis vocal dynamic range (dB) + active speech (%)
        ax_p = cv.ax(754, y0 + 48, 1138, y0 + 272)
        _mars_axes(ax_p, grid_axis="y")
        vdb = np.asarray(c["clip_vocal_dyn_db"])
        vad = np.asarray(c["clip_active_speech"]) * 100.0
        l1, = ax_p.plot(xs, vdb, color=accent, lw=1.35, marker="o", ms=3.0,
                        mec=C.darken(accent, 0.72), mew=0.4, label="Vocal dyn. (dB)", zorder=4)
        ax_p.set_ylabel("Dyn. range (dB)", fontsize=4.9, color="#1A1A1A", labelpad=2.0)
        ax_p.set_ylim(max(0, float(vdb.min()) - 4.0), float(vdb.max()) + 4.5)
        ax_p.set_xticks(xs)
        ax_p.set_xticklabels([f"{i}" for i in xs] if ri == 3 else [], fontsize=4.8)
        if ri == 3:
            ax_p.set_xlabel("Chronological reading clip", fontsize=5.0, labelpad=2.0)
        ax_p.tick_params(axis="y", labelsize=4.7, length=2.0, width=0.55)
        ax_p.tick_params(axis="x", length=2.0 if ri == 3 else 0, width=0.55)

        ax_p2 = ax_p.twinx()
        ax_p2.spines["top"].set_visible(False)
        ax_p2.spines["right"].set_linewidth(0.55)
        ax_p2.spines["right"].set_color(U["aqua_deep"])
        l2, = ax_p2.plot(xs, vad, color=U["aqua_deep"], lw=1.05, ls=(0, (3, 2)), marker="s", ms=2.4,
                         mec=C.darken(U["aqua_deep"], 0.72), mew=0.35, label="Active speech (%)", zorder=3)
        ax_p2.set_ylabel("Active (%)", fontsize=4.8, color=U["aqua_deep"], labelpad=2.0)
        ax_p2.set_ylim(20, 95)
        ax_p2.tick_params(axis="y", labelsize=4.6, colors=U["aqua_deep"], length=2.0, width=0.55)
        if ri == 0:
            ax_p.legend([l1, l2], ["Vocal dyn. (dB)", "Active speech (%)"], loc="upper right",
                        fontsize=4.5, frameon=False, handlelength=1.2, ncol=2)

        # Col 3: Clean MARS-style 8-clip MIL salience bars with crisp black edges
        ax_m = cv.ax(1364, y0 + 48, 1848, y0 + 272)
        _mars_axes(ax_m, grid_axis="y")
        sal = np.asarray(c["clip_salience"])
        cpr = np.asarray(c["clip_risk_prob"])
        ax_m.bar(xs, sal, width=0.58, color=accent, ec="#222222", lw=0.45, zorder=3)
        for xi, sv, pv in zip(xs, sal, cpr):
            ax_m.text(xi, sv + 0.008, f"{pv:.2f}", ha="center", va="bottom",
                      fontsize=4.4, color="#1A1A1A", fontweight="bold")
        ax_m.axhline(0.125, color="#888888", lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax_m.set_ylim(0.0, max(0.28, float(sal.max()) + 0.055))
        ax_m.set_xticks(xs)
        ax_m.set_xticklabels([f"Clip {i}" for i in xs] if ri == 3 else [], fontsize=4.8)
        if ri == 3:
            ax_m.set_xlabel("Chronological reading progression", fontsize=5.0, labelpad=2.0)
        ax_m.set_ylabel("MIL weight αᵢ", fontsize=4.9, labelpad=2.0)
        ax_m.tick_params(axis="y", labelsize=4.7, length=2.0, width=0.55)
        ax_m.tick_params(axis="x", length=2.0 if ri == 3 else 0, width=0.55)

    # Compact colorbar below Col 1 Row 4
    cax = cv.ax(154, 1404, 542, 1422)
    cb = cv.fig.colorbar(last_im, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#444444")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["0.0", "0.5", "1.0"])
    cb.ax.tick_params(labelsize=4.5, length=1.8, width=0.45, pad=1.2)
    cb.set_label("Normalized spatial attention weight", fontsize=4.8, labelpad=1.5)

    pdf_out = SUPP_DIR / "qualitative_behavioral_attribution.pdf"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out}")


def build_behavioral_corr_shap():
    """3-panel quantitative behavioral verification figure in unified MARS / common.py style (Supp Fig. A.2)."""
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    corr_df = pd.read_csv(INTERP_DIR / "severity_correlations.csv")

    W, H = 1860, 1280
    cv = C.Canvas(W, H, width_mm=180)

    # Panel a: Spearman Correlation Heatmap with soft STACK_COLORS[0] <-> white <-> FaVoR crimson palette
    cv.label("a", 4, 6)
    ax_h = cv.ax(274, 72, 824, 1206)
    scales = [
        ("SCL_Total", "SCL-90\nTotal"),
        ("SCL_Depression", "SCL\nDepr."),
        ("SCL_Anxiety", "SCL\nAnx."),
        ("SCL_Somatization", "SCL\nSom."),
        ("DSM_Total", "DSM-23\nTotal"),
        ("MINI_Score", "MINI\n(0–33)"),
    ]
    rows_spec = [
        ("prob_SCL-Overall", "FaVoR-VA P(SCL-90 Global)"),
        ("prob_RESULT-Depression", "FaVoR-VA P(Clin. Depr.)"),
        ("prob_DSM-SuicidalIdeation", "FaVoR-VA P(Suicidal)"),
        ("prob_DSMxSCL-Depression", "FaVoR-VA P(Dual Depr.)"),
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

    im = ax_h.imshow(mat_r, cmap=CORR_CMAP, vmin=-0.75, vmax=0.75, aspect="auto")
    # Crisp white cell gridlines for clean academic readability
    ax_h.set_xticks(np.arange(-0.5, len(scales), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(rows_spec), 1), minor=True)
    ax_h.grid(which="minor", color="white", linestyle="-", linewidth=0.7)
    ax_h.tick_params(which="minor", length=0)
    ax_h.axhline(5.5, color="#222222", lw=1.1, zorder=4)
    for i in range(mat_r.shape[0]):
        for j in range(mat_r.shape[1]):
            rv, qv = mat_r[i, j], mat_q[i, j]
            st = "***" if qv < 1e-3 else ("**" if qv < 1e-2 else ("*" if qv < 5e-2 else ""))
            txt_c = "white" if abs(rv) > 0.50 else "#1A1A1A"
            ax_h.text(j, i, f"{rv:+.2f}{st}", ha="center", va="center", fontsize=4.3,
                      fontweight="bold" if st else "normal", color=txt_c)
    ax_h.set_xticks(range(len(scales)))
    ax_h.set_xticklabels([s[1] for s in scales], fontsize=4.9, fontweight="bold", color="#1A1A1A")
    ax_h.set_yticks(range(len(rows_spec)))
    ax_h.set_yticklabels([r[1] for r in rows_spec], fontsize=4.85, color="#1A1A1A")
    for idx, tick in enumerate(ax_h.get_yticklabels()):
        if idx < 6:
            tick.set_fontweight("bold")
            tick.set_color(U["coral_deep"])
    ax_h.tick_params(length=0)
    for sp in ax_h.spines.values():
        sp.set_edgecolor("#333333")
        sp.set_linewidth(0.6)
    ax_h.set_title("Participant-level Spearman ρ vs. continuous clinical severity",
                   fontsize=5.8, fontweight="normal", color="#1A1A1A", pad=6.0)
    cax = cv.ax(838, 360, 858, 920)
    cb = cv.fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#333333")
    cb.set_label("Spearman ρ", fontsize=4.9, labelpad=2.5)
    cb.ax.tick_params(labelsize=4.6, length=2.0)

    # Panel b: Exact Feature-Level SHAP (MARS fine-outlined bars + rounded swatch legend)
    cv.label("b", 936, 6)
    ax_s = cv.ax(1152, 72, 1844, 626)
    _mars_axes(ax_s, grid_axis="x")
    tasks_sh = [
        ("Overall Disorder", GRP_COLORS["Overall Disorder"]),
        ("Depression", GRP_COLORS["Depression"]),
        ("Anxiety", GRP_COLORS["Anxiety"]),
        ("Suicidal Ideation", GRP_COLORS["Suicidal Ideation"]),
    ]
    all_keys = [x["key"] for x in summary["shap_analysis"]["Overall Disorder"]["feature_shap"]]
    _clean_shap_lbl = {
        "Energy attack (delta-E)": "Energy attack (ΔE)",
        "Full-face RGB motion": "Full-face facial motion",
    }
    lbl_map = {x["key"]: _clean_shap_lbl.get(x["label"], x["label"])
               for x in summary["shap_analysis"]["Overall Disorder"]["feature_shap"]}
    sh_mat = {t: {x["key"]: x["mean_abs_shap"] for x in summary["shap_analysis"][t]["feature_shap"]} for t, _ in tasks_sh}
    mean_rank = sorted(all_keys, key=lambda k: np.mean([sh_mat[t][k] for t, _ in tasks_sh]), reverse=True)[:12]
    y_f = np.arange(len(mean_rank))[::-1]
    bh = 0.19
    offs = [1.5 * bh, 0.5 * bh, -0.5 * bh, -1.5 * bh]
    for ti, (tname, clr) in enumerate(tasks_sh):
        vals = [sh_mat[tname][k] for k in mean_rank]
        ax_s.barh(y_f + offs[ti], vals, height=bh * 0.90, color=clr, ec="#333333", lw=0.32, zorder=3)
    ax_s.set_yticks(y_f)
    ax_s.set_yticklabels([lbl_map[k] for k in mean_rank], fontsize=4.8, color="#1A1A1A")
    ax_s.set_xlabel("Mean |SHAP| contribution to log-odds (5-fold participant-grouped CV)", fontsize=5.1, labelpad=2.5)
    ax_s.set_title("Top 12 explicit behavioral drivers (exact feature-level SHAP)", fontsize=5.8, fontweight="normal", color="#1A1A1A", pad=5.0)
    ax_s.tick_params(axis="x", labelsize=4.8, length=2.2)
    ax_s.tick_params(axis="y", length=0)
    _swatch_legend(ax_s, tasks_sh, ncol=1, fontsize=4.75, loc="lower right")

    # Panel c: Left = 16-Dim FACS Prior Fidelity; Right = Split-Half Stability
    cv.label("c", 936, 692)
    ax_f = cv.ax(1124, 742, 1474, 1206)
    _mars_axes(ax_f, grid_axis="x")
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
    clrs_g = [U["aqua"] if "motion" not in k else U["lavender"] for k, _ in items_g]
    ax_f.barh(yg, vals_g, height=0.66, color=clrs_g, ec="#333333", lw=0.38, zorder=3)
    ax_f.axvline(summary["cohort_qc"]["face_geom_pred_r_mean"], color=U["coral_deep"], lw=0.9, ls=(0, (3, 2)), zorder=4)
    ax_f.text(summary["cohort_qc"]["face_geom_pred_r_mean"] + 0.025, 1.0,
              f"Mean r = {summary['cohort_qc']['face_geom_pred_r_mean']:.2f}",
              fontsize=4.65, fontweight="bold", color=U["coral_deep"], va="center")
    ax_f.set_yticks(yg)
    ax_f.set_yticklabels([pretty_geom.get(k, k) for k, _ in items_g], fontsize=4.45, color="#1A1A1A")
    ax_f.set_xlim(0.0, 0.96)
    ax_f.set_xlabel("Zero-shot Pearson r vs. 68-pt landmarks", fontsize=4.9, labelpad=2.5)
    ax_f.set_title("16-dim facial-geometry fidelity (17,530 clips)", fontsize=5.4, fontweight="normal", color="#1A1A1A", pad=4.0)
    ax_f.tick_params(axis="x", labelsize=4.7, length=2.2)
    ax_f.tick_params(axis="y", length=0)

    ax_st = cv.ax(1576, 742, 1844, 1206)
    _mars_axes(ax_st, grid_axis="x")
    stab = summary["split_half_stability"]
    st_doms = [
        ("Overall Disorder", "Overall\ndisorder", GRP_COLORS["Overall Disorder"]),
        ("Anxiety", "Dual\nanxiety", GRP_COLORS["Anxiety"]),
        ("Depression", "Dual\ndepression", GRP_COLORS["Depression"]),
        ("Sleep Problems", "Sleep\nproblems", GRP_COLORS["Sleep Problems"]),
        ("Somatic Symptoms", "Somatic\nsymptoms", U["aqua"]),
        ("Suicidal Ideation", "Suicidal\nideation", GRP_COLORS["Suicidal Ideation"]),
    ]
    yst = np.arange(len(st_doms))[::-1]
    for si, (dk, dlbl, clr) in enumerate(st_doms):
        mr, sr = stab[dk]["mean_r"], stab[dk]["sd_r"]
        ax_st.barh(yst[si], mr, height=0.54, color=clr, ec="#222222", lw=0.45, zorder=3)
        ax_st.errorbar(mr, yst[si], xerr=sr, fmt="none", ecolor=C.GRAY["err"], elinewidth=0.65,
                       capsize=1.8, capthick=0.6, zorder=4)
        ax_st.text(mr + sr + 0.025, yst[si], f"{mr:.2f}", fontsize=4.65, fontweight="bold", color="#1A1A1A", va="center")
    ax_st.set_yticks(yst)
    ax_st.set_yticklabels([x[1] for x in st_doms], fontsize=4.75, color="#1A1A1A")
    ax_st.set_xlim(0.0, 1.18)
    ax_st.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_st.set_xlabel("Split-half effect-size r (± s.d., 100×)", fontsize=4.9, labelpad=2.5)
    ax_st.set_title("Attribution stability (50/50 splits)", fontsize=5.4, fontweight="normal", color="#1A1A1A", pad=4.0)
    ax_st.tick_params(axis="x", labelsize=4.7, length=2.2)
    ax_st.tick_params(axis="y", length=0)

    pdf_out = SUPP_DIR / "supp_behavioral_corr_shap.pdf"
    cv.fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(cv.fig)
    print(f"Saved: {pdf_out}")


if __name__ == "__main__":
    build_pretrain_metrics()
    build_qualitative_cases()
    build_behavioral_corr_shap()
