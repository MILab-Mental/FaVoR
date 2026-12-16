"""Fig. 4 (Full) - Cohesive Cohort-Level Behavioral Interpretability:
  a: 4-query anatomical spatial attention disentanglement across expressions (real RAVDESS faces)
  b: Participant-level behavioral effect sizes (|Cohen's d| + 95% CI)
  c: Exact 2^4 modality Shapley AUROC decomposition
  d: Paired Passage 1 -> 2 vocal constriction + grey ICC header strip & P brackets
  e: Chronological 8-clip reading trajectory (warmup vs. fatigue)
"""
from __future__ import annotations

import json
from pathlib import Path

from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import common as C

ROOT = Path(__file__).resolve().parents[2]
INTERP_DIR = ROOT / "OUTPUT/interpretability"

# Strictly imported from common.py unified Fig. 1b spectrum (kept exported for supp_figs.py)
GRP_COLORS = C.GRP_COLORS
SHAP_COLORS = C.SHAP_COLORS
ATTN_CMAP = C.ATTN_CMAP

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


def draw_face68_wireframe(ax, coords_68: np.ndarray, lw=0.50, color="#2B2B2B", alpha=0.82):
    """Draw real cohort-median 68-point anatomical facial wireframe in 7x7 patch space."""
    for idxs, closed in _FACE68_POLYLINES:
        pts = coords_68[idxs + ([idxs[0]] if closed else [])]
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, zorder=5, solid_capstyle="round")
    ax.scatter(coords_68[:, 0], coords_68[:, 1], s=0.9, color=color, alpha=alpha * 0.72, zorder=6, linewidths=0)


def _swatch_legend(fig_or_ax, items, ncol=4, fontsize=5.6, **kw):
    handles = [Rectangle((0, 0), 1, 1, fc=clr, ec="#333333", lw=0.45) for _, clr in items]
    labels = [lbl for lbl, _ in items]
    return fig_or_ax.legend(
        handles, labels, ncol=ncol, fontsize=fontsize, frameon=False,
        handlelength=1.0, handleheight=1.0, handletextpad=0.45, columnspacing=1.5,
        handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)}, **kw,
    )


def _draw_panel_a_spatial_queries(cv, summary: dict):
    """Panel a: 2x4 real RAVDESS expressive faces + live FaVoR-VA 4-query spatial attention."""
    demo = np.load(INTERP_DIR / "open_demo_assets.npz", allow_pickle=False)
    qc = summary["cohort_qc"]
    reg = summary["spatial_attention"]["Overall Disorder"]["regional_mass"]

    cv.text(1004, 24, "Anatomical disentanglement of FaVoR-VA spatial queries across expressions",
            fontsize=6.2, weight="bold", color="#1A1A1A", zorder=3)

    cell = 228
    gap = 18
    x_start = 102
    y_top, y_bot = 52, 52 + cell + gap

    for i in range(4):
        name = str(demo["names"][i])
        img = demo["peak_frames"][i]
        sp = demo["attn_4x7x7"][i]
        x0 = x_start + i * (cell + gap)

        ax_top = cv.ax(x0, y_top, x0 + cell, y_top + cell)
        ax_top.imshow(img)
        ax_top.axis("off")
        if i == 0:
            ax_top.text(0.05, 0.06, "Raw face", transform=ax_top.transAxes, fontsize=5.0,
                        color="white", fontweight="bold", ha="left", va="bottom",
                        bbox=dict(boxstyle="square,pad=0.16", fc="#222222", ec="none", alpha=0.68))

        ax_bot = cv.ax(x0, y_bot, x0 + cell, y_bot + cell)
        ax_bot.imshow(img)
        q1 = sp[0] / max(float(sp[0].max()), 1e-5)
        q2 = sp[1] / max(float(sp[1].max()), 1e-5)
        q3 = sp[2] / max(float(sp[2].max()), 1e-5)
        c_q1 = np.array(C.to_rgb(C.C1), dtype=np.float32)
        c_q2 = np.array(C.to_rgb(C.C0), dtype=np.float32)
        c_q3 = np.array(C.to_rgb(C.C3), dtype=np.float32)
        w_sum = np.maximum(q1 + q2 + q3, 1e-5)
        ov = np.zeros((7, 7, 4), dtype=np.float32)
        for ch in range(3):
            ov[..., ch] = np.clip((q1 * c_q1[ch] + q2 * c_q2[ch] + q3 * c_q3[ch]) / w_sum, 0, 1)
        ov[..., 3] = np.clip(np.maximum.reduce([q1, q2, q3]) * 0.64, 0, 0.66)
        ax_bot.imshow(ov, interpolation="bicubic", extent=(0, 224, 224, 0))
        ax_bot.axis("off")
        if i == 0:
            ax_bot.text(0.05, 0.06, "4-query attn.", transform=ax_bot.transAxes, fontsize=5.0,
                        color="white", fontweight="bold", ha="left", va="bottom",
                        bbox=dict(boxstyle="square,pad=0.16", fc="#222222", ec="none", alpha=0.68))
        cv.text(x0 + cell / 2, y_bot + cell + 24, name, fontsize=5.6, weight="normal", color="#1A1A1A")

    # Clean right-side specialization summary card (soft lavender card matching Fig. 1 ed2!)
    lx0, ly0, lx1, ly1 = x_start + 4 * cell + 3 * gap + 34, y_top, 1906, y_bot + cell
    cv.rounded(lx0, ly0, lx1, ly1, fc="#F3EEF9", ec="#D5CEE6", r=14, lw=0.75, z=1)
    cv.rounded(lx0, ly0, lx1, ly0 + 78, fc="#E7E1F3", ec="none", r=14, lw=0.0, z=2)
    cv.px.add_patch(Rectangle((lx0, ly0 + 44), lx1 - lx0, 34, fc="#E7E1F3", ec="none", zorder=2))
    leg_items = [
        (C.P1, C.UNI["peach_deep"], f"Q1  Upper face / brow mass ({reg['Q1']['upper']*100:.0f}%)"),
        (C.P0, C.UNI["aqua_deep"],  f"Q2  Mid-face / periorbital mass ({reg['Q2']['center']*100:.0f}%)"),
        (C.P3, C.UNI["rose_deep"],  f"Q3  Lower face / mouth mass ({reg['Q3']['lower']*100:.0f}%)"),
        (C.P2, C.UNI["coral_deep"], f"Q4  Global / peripheral head posture ({reg['Q4']['border']*100:.0f}%)"),
    ]
    cv.px.text(lx0 + 30, ly0 + 39, "Cohort-level spatial query specialization (n = 17,530 clips)",
               fontsize=5.55, fontweight="bold", color="#1C2029", ha="left", va="center", zorder=3)
    for k, (fc_q, ec_q, txt) in enumerate(leg_items):
        ry = ly0 + 116 + k * 56
        cv.rounded(lx0 + 30, ry - 14, lx0 + 58, ry + 14, fc=fc_q, ec=ec_q, r=5, lw=0.7, z=3)
        cv.px.text(lx0 + 74, ry, txt, fontsize=5.2, color="#1C2029", ha="left", va="center", zorder=3)
    cv.px.plot([lx0 + 30, lx1 - 30], [ly0 + 328, ly0 + 328], color="#CFC9E0", lw=0.75, zorder=3)
    cv.px.text(lx0 + 30, ly0 + 366, f"Mean squared off-diagonal query overlap: {qc['spatial_query_mean_offdiag_sq']:.3f}",
               fontsize=5.1, color="#2D3240", ha="left", va="center", zorder=3)
    cv.px.text(lx0 + 30, ly0 + 406, f"Zero-shot 68-point facial geometry correlation: r = {qc['face_geom_pred_r_mean']:.3f}",
               fontsize=5.1, color="#2D3240", ha="left", va="center", zorder=3)
    cv.px.text(lx0 + 30, ly0 + 444, "Representative open-source expressive frames: RAVDESS",
               fontsize=4.8, style="italic", color="#5B6375", ha="left", va="center", zorder=3)


def main():
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    ge = pd.read_csv(INTERP_DIR / "group_effects.csv")

    H = 1910
    cv = C.Canvas(1920, H, width_mm=180)
    cv.label("a", 4, 4)

    # Panel a: 4-query anatomical spatial attention disentanglement
    _draw_panel_a_spatial_queries(cv, summary)

    # Panel b: Participant-level facial & vocal effect sizes (|Cohen's d|, n=953)
    cv.label("b", 4, 594)
    ax_b = cv.ax(102, 642, 1170, 1102)
    feats_b = [
        ("log_rms_mean", "Vocal loudness\n(↓)"),
        ("corner_lift", "Lip-corner lift\n(↓)"),
        ("delta_e_std", "Energy attack ΔE\n(↑)"),
        ("yaw_std", "Head yaw\n(↓)"),
        ("jaw_drop", "Jaw drop\n(↑)"),
        ("clip_dur_s", "Reading dur.\n(↑)"),
    ]
    doms_b = ["Depression", "Anxiety", "Suicidal Ideation", "Sleep Problems"]
    n_f, n_d = len(feats_b), len(doms_b)
    gap_g = 1.2
    stride = n_d + gap_g
    centers_b = []

    for fi, (fk, _) in enumerate(feats_b):
        xs_g = fi * stride + np.arange(n_d)
        if fi > 0:
            ax_b.axvline(fi * stride - 0.5 - gap_g / 2, color="#BBBBBB", ls=(0, (3, 3)), lw=0.55, zorder=1)
        for di, dom in enumerate(doms_b):
            r = ge[(ge["domain"] == dom) & (ge["feature"] == fk)].iloc[0]
            d_abs = abs(float(r["cohen_d"]))
            ci_lo, ci_hi = float(r["ci_lo"]), float(r["ci_hi"])
            err_lo = max(0.0, d_abs - min(abs(ci_lo), abs(ci_hi))) if ci_lo * ci_hi > 0 else d_abs
            err_hi = max(0.0, max(abs(ci_lo), abs(ci_hi)) - d_abs)
            c = GRP_COLORS[dom]
            ax_b.bar(xs_g[di], d_abs, width=0.88, color=c, ec=C.darken(c, 0.72), lw=0.45, zorder=3)
            ax_b.errorbar(xs_g[di], d_abs, yerr=[[err_lo], [err_hi]], fmt="none",
                          ecolor=C.GRAY["err"], elinewidth=0.60, capsize=1.6, capthick=0.55, zorder=4)
            ax_b.text(xs_g[di], 0.025, f"{d_abs:.2f}", rotation=90, ha="center", va="bottom",
                      fontsize=4.35, weight="bold", color="#1A1A1A", zorder=5)
        centers_b.append(xs_g.mean())

    ax_b.set(xlim=(-0.5 - gap_g / 2, n_f * stride - 0.5 - gap_g / 2), xticks=centers_b)
    ax_b.set_xticklabels([lbl for _, lbl in feats_b], fontsize=5.3, color="#1A1A1A")
    ax_b.tick_params(axis="x", length=0, pad=3.5)
    ax_b.tick_params(axis="y", labelsize=5.5)
    C.style_yaxis(ax_b, 0.0, 0.75, 0.15, spines=())
    ax_b.set_ylabel("|Cohen's d|  (vs. negatives)", fontsize=6.0, labelpad=3.5)
    ax_b.set_title("Participant-level facial & vocal effect sizes (n = 953, all lead FDR q < 0.01)",
                   fontsize=5.9, fontweight="normal", color="#1A1A1A", pad=6)

    _swatch_legend(
        cv.fig, [(d, GRP_COLORS[d]) for d in doms_b],
        ncol=4, fontsize=5.4, loc="center", bbox_to_anchor=(0.33, 1 - 1204 / H),
    )

    # Panel c: Exact 2^4 modality Shapley AUROC decomposition
    cv.label("c", 1222, 594)
    ax_c = cv.ax(1322, 642, 1906, 1102)
    shap_tasks = ["Overall Disorder", "Depression", "Anxiety", "Suicidal Ideation"]
    shap_lbls = ["Overall\ndisorder", "Depression", "Anxiety", "Suicidal\nideation"]
    ch_order = [("Vocal", "Vocal prosody"), ("Facial", "Facial kinematics"),
                ("AV", "AV synchrony"), ("Temporal", "Temporal")]
    xs_c = np.arange(len(shap_tasks))
    bottoms = np.full(len(shap_tasks), 50.0)
    for ch_k, _ in ch_order:
        vals = np.array([summary["shap_analysis"][t]["modality_shap_auc_gain"][ch_k] * 100.0 for t in shap_tasks])
        ax_c.bar(xs_c, vals, width=0.58, bottom=bottoms, color=SHAP_COLORS[ch_k],
                 ec=C.darken(SHAP_COLORS[ch_k], 0.72), lw=0.50, zorder=3)
        bottoms += vals
    for ti, t in enumerate(shap_tasks):
        auc_pct = summary["shap_analysis"][t]["oof_auc_behavioral"] * 100.0
        ax_c.text(xs_c[ti], bottoms[ti] + 1.1, f"{auc_pct:.1f}%", ha="center", va="bottom",
                  fontsize=5.2, weight="bold", color="#1A1A1A", zorder=5)
    ax_c.set(xlim=(-0.55, len(shap_tasks) - 0.45), xticks=xs_c)
    ax_c.set_xticklabels(shap_lbls, fontsize=5.3, color="#1A1A1A")
    ax_c.tick_params(axis="x", length=0, pad=3.5)
    ax_c.tick_params(axis="y", labelsize=5.5)
    C.style_yaxis(ax_c, 50.0, 96.0, 10.0, spines=())
    ax_c.set_ylabel("5-fold CV behavioral AUROC (%)", fontsize=6.0, labelpad=3.5)
    ax_c.set_title("Exact 2⁴ channel Shapley AUROC decomposition",
                   fontsize=5.9, fontweight="normal", color="#1A1A1A", pad=6)

    _swatch_legend(
        cv.fig, [(lbl, SHAP_COLORS[k]) for k, lbl in ch_order],
        ncol=2, fontsize=5.2, loc="center", bbox_to_anchor=(0.84, 1 - 1204 / H),
    )

    # Panel d: Paired Passage 1 -> 2 vocal constriction + grey ICC header strip
    cv.label("d", 4, 1260)
    hdr_y, y0_d, y1_d = 1312, 1356, 1798
    x0_d, x1_d = 102, 976
    ax_d = cv.ax(x0_d, y0_d, x1_d, y1_d)

    rel = summary["passage_shift"]["reliability"]
    pg_specs = [
        ("Healthy Control", "Control\n(n = 369)", f"Vocal ICC {rel['vocal_dyn_db']['icc']:.2f}"),
        ("Anxiety", "Anxiety\n(n = 277)", f"Face ICC {rel['rgb_mot_full']['icc']:.2f}"),
        ("Overall Disorder", "Overall\n(n = 499)", f"Model ICC {rel['prob_RESULT-total']['icc']:.2f}"),
        ("Depression", "Depression\n(n = 286)", f"Depr. ICC {rel['prob_DSMxSCL-Depression']['icc']:.2f}"),
        ("Suicidal Ideation", "Suicidal\n(n = 267)", f"Suic. ICC {rel['prob_DSM-SuicidalIdeation']['icc']:.2f}"),
    ]
    n_p = len(pg_specs)
    xs_d = np.arange(n_p)
    ax_d.axhline(0.0, color="#222222", lw=0.6, zorder=2)

    cell_w = (x1_d - x0_d) / n_p
    for gi, (gname, _, hdr_txt) in enumerate(pg_specs):
        m = summary["passage_shift"]["by_group"][gname]["metrics"]["vocal_dyn_db"]
        dm, err = m["delta_mean"], 1.96 * m["delta_sem"]
        c = GRP_COLORS[gname]
        ax_d.bar(gi, dm, width=0.58, color=c, ec=C.darken(c, 0.72), lw=0.45, zorder=3)
        ax_d.errorbar(gi, dm, yerr=err, fmt="none", ecolor=C.GRAY["err"], elinewidth=0.65,
                      capsize=2.0, capthick=0.6, zorder=4)
        if dm >= 0:
            ax_d.text(gi, dm + err + 0.035, f"+{dm:.2f}", ha="center", va="bottom",
                      fontsize=5.0, weight="bold", color="#1A1A1A")
        else:
            ax_d.text(gi, dm - err - 0.045, f"{dm:.2f}", ha="center", va="top",
                      fontsize=5.0, weight="bold", color="#1A1A1A")
        if gi > 0:
            ax_d.axvline(gi - 0.5, color="#BBBBBB", ls=(0, (3, 3)), lw=0.5, zorder=1)
        cx0 = x0_d + gi * cell_w
        cv.px.add_patch(Rectangle((cx0, hdr_y), cell_w, y0_d - hdr_y, fc="#EAE6F5",
                                  ec="#C4BED8", lw=0.6, zorder=2))
        cv.text(cx0 + cell_w / 2, (hdr_y + y0_d) / 2, hdr_txt, fontsize=5.3, color="#1A1A1A", zorder=3)

    C.sig_bracket(ax_d, 0, 2, 0.34, 0.04, 4.6e-12, fontsize=4.8)
    C.sig_bracket(ax_d, 0, 4, 0.50, 0.04, 3.6e-8, fontsize=4.8)
    ax_d.set(xlim=(-0.5, n_p - 0.5), xticks=xs_d)
    ax_d.set_xticklabels([x[1] for x in pg_specs], fontsize=5.3, color="#1A1A1A")
    ax_d.tick_params(axis="x", length=0, pad=3.5)
    ax_d.tick_params(axis="y", labelsize=5.5)
    C.style_yaxis(ax_d, -1.10, 0.70, 0.30, spines=())
    ax_d.set_ylabel("Paired Δ vocal dynamic range, P2 − P1 (dB)", fontsize=5.9, labelpad=3.5)
    cv.text((x0_d + x1_d) / 2, 1286, "Autobiographical vocal constriction (P1 → P2, n = 985) & cross-passage ICC",
            fontsize=5.8, color="#1A1A1A")

    # Panel e: Chronological 8-clip vocal warmup vs. reading fatigue
    cv.label("e", 1020, 1260)
    ax_e = cv.ax(1118, 1312, 1906, 1798)
    xs_t = np.arange(1, 9)
    traj_grps = ["Healthy Control", "Depression", "Anxiety", "Suicidal Ideation"]
    traj_vdb = summary["temporal_trajectory"]["trajectories"]["vocal_dyn_db"]
    auc_tot = summary["temporal_trajectory"]["oof_frozen_probe_auc"]["RESULT_total"]

    traj_line_col = {
        "Healthy Control": C.UNI["aqua_deep"],
        "Depression": C.UNI["rose_deep"],
        "Anxiety": C.UNI["peach_deep"],
        "Suicidal Ideation": C.UNI["coral_deep"],
    }
    ax_e.axhline(0.0, color="#999999", lw=0.6, ls=(0, (3, 3)), zorder=1)
    for gname in traj_grps:
        m8 = np.asarray(traj_vdb[gname]["mean_8"])
        s8 = np.asarray(traj_vdb[gname]["sem_8"])
        rel8 = m8 - m8[0]
        c = GRP_COLORS[gname]
        c_line = traj_line_col[gname]
        is_main = gname in ("Healthy Control", "Depression")
        ax_e.plot(xs_t, rel8, color=c_line, lw=1.60 if is_main else 1.20, marker="o", ms=3.4 if is_main else 2.8,
                  mfc=c, mec=c_line, mew=0.65, label=gname, zorder=5 if is_main else 3)
        ax_e.fill_between(xs_t, rel8 - s8, rel8 + s8, color=c, alpha=0.22, lw=0, zorder=2)

    hc_dle = traj_vdb["Healthy Control"]["late_minus_early"]
    dp_dle = traj_vdb["Depression"]["late_minus_early"]
    ax_e.text(0.03, 0.95, f"Control late–early warmup: +{hc_dle:.2f} dB (P = 5.5×10⁻⁷)",
              transform=ax_e.transAxes, fontsize=4.9, color="#1A1A1A", ha="left", va="top")
    ax_e.text(0.03, 0.87, f"Depression late–early: {dp_dle:+.2f} dB (P = 0.41, reading fatigue)",
              transform=ax_e.transAxes, fontsize=4.9, color="#1A1A1A", ha="left", va="top")
    ax_e.text(0.97, 0.95, f"Frozen 5-fold CV AUROC = {auc_tot:.3f}",
              transform=ax_e.transAxes, fontsize=4.8, color="#1A1A1A", ha="right", va="top")

    ax_e.set(xlim=(0.75, 8.25), ylim=(-0.50, 1.58))
    ax_e.set_xticks(xs_t)
    ax_e.set_xticklabels([f"Clip {i}" for i in xs_t], fontsize=5.3)
    ax_e.set_yticks([-0.4, 0.0, 0.4, 0.8, 1.2])
    ax_e.tick_params(labelsize=5.4)
    ax_e.set_xlabel("Chronological reading progression (start → end of session)", fontsize=5.8, labelpad=3.5)
    ax_e.set_ylabel("Δ Vocal dynamic range vs. clip 1 (dB)", fontsize=5.9, labelpad=3.5)
    ax_e.set_title("Within-session vocal warmup vs. reading-induced fatigue",
                   fontsize=5.9, fontweight="normal", color="#1A1A1A", pad=6)
    ax_e.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02), ncol=2, frameon=True,
                facecolor="white", framealpha=0.88, edgecolor="none", fontsize=4.9, handlelength=1.4)

    cv.save("fig4_full")


if __name__ == "__main__":
    main()
