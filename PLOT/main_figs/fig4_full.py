"""Fig. 4 (Full) - Pure MARS / Nature Medicine unified aesthetic:
  a: 35-model cross-domain overall performance (stacked bar, STACK_COLORS)
  b: Participant-level behavioral effect sizes (MARS grouped vertical bars + 95% CI)
  c: Exact 2^4 modality Shapley AUROC decomposition (MARS vertical stacked bars, matching Panel a)
  d: Paired Passage 1 -> 2 vocal constriction + MARS grey ICC header strip & P brackets
  e: Chronological 8-clip reading trajectory (MARS clean 4-sided framed multi-curve plot)
"""
from __future__ import annotations

import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import common as C

ROOT = Path(__file__).resolve().parents[2]
INTERP_DIR = ROOT / "OUTPUT/interpretability"

EMOTION_CLS = [t for t, m in C.TASKS.items()
               if m["dataset"].startswith("2_") and "v" in m["modalities"].split("|")
               and m["task_type"] == "classification"]
SEGMENTS = [("MH-ACC", C.CORE, C.ACC, 1), ("MH-F1", C.CORE, C.F1, 1),
            ("MH-AUC", C.CORE, C.AUC, 100), ("Emo-ACC", EMOTION_CLS, C.ACC, 1),
            ("Emo-F1", EMOTION_CLS, C.F1, 1), ("Emo-AUC", EMOTION_CLS, C.AUC, 100)]

MODELS_35 = [
    # Audio (14)
    "AudioMAE", "AudioMAE Large (Domain Adaption from Scratch)",
    "wav2vec 2.0", "WavLM", "HuBERT", "WavJEPA", "WavJEPA (Domain Adaption)",
    "Whisper", "data2vec", "BEATs", "EAT", "EAT (Domain Adaption)",
    "Emotion2Vec", "FaVoR (A)",
    # Video (12)
    "CLIP", "DINOv2", "DINOv3", "VideoMAE", "VideoMAE (Domain Adaption)",
    "Hiera", "MAE-DFER", "V-JEPA 2", "V-JEPA 2.1",
    "MaskFeat", "MaskFeat (Domain Adaption)", "FaVoR (V)",
    # Audio-Visual (9)
    "CAV-MAE Scale++", "CAV-MAE Scale++ (Domain Adaption)",
    "AVSiam", "AVSiam Large (Domain Adaption from Scratch)",
    "LanguageBind", "AV-HuBERT",
    "LeAVJEPA (Domain Adaption from Scratch)",
    "Social-MAE (Domain Adaption from Scratch)",
    "FaVoR (VA)",
]

SHORT_35 = {
    "AudioMAE Large (Domain Adaption from Scratch)": "AudioMAE-L (DA-S)",
    "WavJEPA (Domain Adaption)": "WavJEPA (DA)",
    "EAT (Domain Adaption)": "EAT (DA)",
    "VideoMAE (Domain Adaption)": "VideoMAE (DA)",
    "MaskFeat (Domain Adaption)": "MaskFeat (DA)",
    "CAV-MAE Scale++": "CAV-MAE S++",
    "CAV-MAE Scale++ (Domain Adaption)": "CAV-MAE (DA)",
    "AVSiam Large (Domain Adaption from Scratch)": "AVSiam-L (DA-S)",
    "LeAVJEPA (Domain Adaption from Scratch)": "LeAVJEPA (DA-S)",
    "Social-MAE (Domain Adaption from Scratch)": "Social-MAE (DA-S)",
}

# Strictly locked to common.py STACK_COLORS & REF_COLORS (imported by supp_figs too)
GRP_COLORS = {
    "Healthy Control": C.STACK_COLORS[0],   # #528FAD
    "Overall Disorder": "#DF5951",          # FaVoR crimson
    "Depression": "#DF5951",                # FaVoR crimson
    "Anxiety": C.STACK_COLORS[5],           # #EF8A47
    "Suicidal Ideation": "#C4ABE9",         # REF_COLORS[7]
    "Sleep Problems": C.STACK_COLORS[1],    # #72BCD5
}

SHAP_COLORS = {
    "Vocal": C.STACK_COLORS[5],             # #EF8A47
    "Facial": C.STACK_COLORS[1],            # #72BCD5
    "AV": C.STACK_COLORS[0],                # #528FAD
    "Temporal": C.STACK_COLORS[4],          # #FFD06F
}

ATTN_CMAP = LinearSegmentedColormap.from_list(
    "favor_attn", ["#FFFFFF", "#FFF5DC", "#FFE6B7", "#FFD06F", "#EF8A47", "#DF5951"]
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


def main():
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    ge = pd.read_csv(INTERP_DIR / "group_effects.csv")

    # Pure white calm canvas (1920 x 2160, width=180mm) — 5 spacious MARS-native panels
    cv = C.Canvas(1920, 2160, width_mm=180)
    cv.label("a", 4, 4)

    # =========================================================================
    # Panel a: 35-Model Cross-Domain Stacked Bar (MARS Fig. 4 signature)
    # =========================================================================
    ax = cv.ax(102, 62, 1906, 594)
    stack = np.array([[C.group_mean(m, tasks, i) * k / len(SEGMENTS) for _, tasks, i, k in SEGMENTS]
                      for m in MODELS_35])
    lo, hi, step = 0.0, 82.0, 20.0
    for i, row in enumerate(stack):
        if not np.isfinite(row).all():
            continue
        base = lo
        is_favor = MODELS_35[i].startswith("FaVoR")
        for j, v in enumerate(row):
            ax.bar(i, v, 0.76, bottom=base, color=C.STACK_COLORS[j],
                   ec="#1A1A1A" if is_favor else "#333333",
                   lw=0.75 if is_favor else 0.45, zorder=2)
            base += v
        ax.text(i, base + 0.9, f"{base:.1f}", ha="center", va="bottom",
                fontsize=4.2 if not is_favor else 4.7,
                weight="bold" if is_favor else "normal",
                color="#B83830" if is_favor else "#444444", zorder=4)

    for sep in (13.5, 25.5):
        ax.axvline(sep, color="#999999", ls=(0, (3, 3)), lw=0.75, zorder=1)

    groups = [
        (0, 13, "Audio models (n = 14)", "#FFF4DF", "#E5C98B"),
        (14, 25, "Video models (n = 12)", "#E7F2F8", "#A5C7DA"),
        (26, 34, "Audio-visual models (n = 9)", "#FCECEB", "#E6ADA8"),
    ]
    n_tot = len(MODELS_35)
    ax_x0, ax_x1 = 102, 1906
    for i0, i1, label, fc, ec in groups:
        px0 = ax_x0 + (i0 - 0.1 + 0.6) / (n_tot + 0.2) * (ax_x1 - ax_x0)
        px1 = ax_x0 + (i1 + 0.1 + 0.6) / (n_tot + 0.2) * (ax_x1 - ax_x0)
        cv.rounded(px0, 16, px1, 50, fc=fc, ec=ec, r=10, lw=0.65, z=-2)
        cv.text((px0 + px1) / 2, 33, label, fontsize=5.8, weight="bold", color="#2B2B2B", zorder=1)

    ax.set(xlim=(-0.6, n_tot - 0.4), ylim=(lo, hi))
    ax.set_ylabel("Overall performance (%)", fontsize=6.6, labelpad=4)
    ax.set_yticks(np.arange(0, 81, step))
    ax.tick_params(axis="y", labelsize=5.8, length=3.5, width=0.6)
    ax.tick_params(axis="x", length=3.2, width=0.6)
    labels = [C.short(m, SHORT_35) for m in MODELS_35]
    ax.set_xticks(range(n_tot), labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=5.2)
    for tick, m in zip(ax.get_xticklabels(), MODELS_35):
        if m.startswith("FaVoR"):
            tick.set_fontweight("bold")
            tick.set_color("#B83830")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    _swatch_legend(
        cv.fig, list(zip([s[0] for s in SEGMENTS], C.STACK_COLORS)),
        ncol=6, fontsize=5.8, loc="center", bbox_to_anchor=(0.52, 1 - 788 / 2160),
    )

    # =========================================================================
    # Panel b: MARS Grouped Vertical Bar Chart of Behavioral Effect Sizes (|Cohen's d|, n=953)
    # =========================================================================
    cv.label("b", 4, 836)
    ax_b = cv.ax(102, 884, 1170, 1344)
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
            # Symmetric CI width around |d|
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
        ncol=4, fontsize=5.4, loc="center", bbox_to_anchor=(0.33, 1 - 1446 / 2160),
    )

    # =========================================================================
    # Panel c: MARS Vertical Stacked Bar of Exact 2^4 Modality Shapley AUROC (matching Panel a!)
    # =========================================================================
    cv.label("c", 1222, 836)
    ax_c = cv.ax(1322, 884, 1906, 1344)
    shap_tasks = ["Overall Disorder", "Depression", "Anxiety", "Suicidal Ideation"]
    shap_lbls = ["Overall\ndisorder", "Depression", "Anxiety", "Suicidal\nideation"]
    ch_order = [("Vocal", "Vocal prosody"), ("Facial", "Facial kinematics"),
                ("AV", "AV coupling"), ("Temporal", "Temporal")]
    xs_c = np.arange(len(shap_tasks))
    bottoms = np.full(len(shap_tasks), 50.0)
    for ch_k, _ in ch_order:
        vals = np.array([summary["shap_analysis"][t]["modality_shap_auc_gain"][ch_k] * 100.0 for t in shap_tasks])
        ax_c.bar(xs_c, vals, width=0.58, bottom=bottoms, color=SHAP_COLORS[ch_k],
                 ec="#333333", lw=0.45, zorder=3)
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
    ax_c.set_ylabel("5-fold OOF behavioral AUROC (%)", fontsize=6.0, labelpad=3.5)
    ax_c.set_title("Exact 2⁴ channel Shapley AUROC decomposition",
                   fontsize=5.9, fontweight="normal", color="#1A1A1A", pad=6)

    _swatch_legend(
        cv.fig, [(lbl, SHAP_COLORS[k]) for k, lbl in ch_order],
        ncol=2, fontsize=5.2, loc="center", bbox_to_anchor=(0.84, 1 - 1446 / 2160),
    )

    # =========================================================================
    # Panel d: MARS Vertical Bar Chart (P1 -> P2 Vocal Constriction) + MARS Grey ICC Header Strip
    # =========================================================================
    cv.label("d", 4, 1502)
    hdr_y, y0_d, y1_d = 1554, 1598, 2040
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
        # MARS Fig. 3b-c signature grey top header strip showing cross-passage ICC
        cx0 = x0_d + gi * cell_w
        cv.px.add_patch(Rectangle((cx0, hdr_y), cell_w, y0_d - hdr_y, fc=C.GRAY["light"],
                                  ec="#222222", lw=0.6, zorder=2))
        cv.text(cx0 + cell_w / 2, (hdr_y + y0_d) / 2, hdr_txt, fontsize=5.3, color="#1A1A1A", zorder=3)

    C.sig_bracket(ax_d, 0, 2, 0.34, 0.04, 4.6e-12, fontsize=4.8)
    C.sig_bracket(ax_d, 0, 4, 0.50, 0.04, 3.6e-8, fontsize=4.8)
    ax_d.set(xlim=(-0.5, n_p - 0.5), xticks=xs_d)
    ax_d.set_xticklabels([x[1] for x in pg_specs], fontsize=5.3, color="#1A1A1A")
    ax_d.tick_params(axis="x", length=0, pad=3.5)
    ax_d.tick_params(axis="y", labelsize=5.5)
    C.style_yaxis(ax_d, -1.10, 0.70, 0.30, spines=())
    ax_d.set_ylabel("Paired Δ vocal dynamic range, P2 − P1 (dB)", fontsize=5.9, labelpad=3.5)
    cv.text((x0_d + x1_d) / 2, 1528, "Autobiographical vocal constriction (P1 → P2, n = 985) & cross-passage ICC",
            fontsize=5.8, color="#1A1A1A")

    # =========================================================================
    # Panel e: MARS Clean 4-Sided Framed Trajectory Plot (Chronological 8-Clip Warmup vs Fatigue)
    # =========================================================================
    cv.label("e", 1020, 1502)
    ax_e = cv.ax(1118, 1554, 1906, 2040)
    xs_t = np.arange(1, 9)
    traj_grps = ["Healthy Control", "Depression", "Anxiety", "Suicidal Ideation"]
    traj_vdb = summary["temporal_trajectory"]["trajectories"]["vocal_dyn_db"]
    auc_tot = summary["temporal_trajectory"]["oof_frozen_probe_auc"]["RESULT_total"]

    ax_e.axhline(0.0, color="#999999", lw=0.6, ls=(0, (3, 3)), zorder=1)
    for gname in traj_grps:
        m8 = np.asarray(traj_vdb[gname]["mean_8"])
        s8 = np.asarray(traj_vdb[gname]["sem_8"])
        rel8 = m8 - m8[0]
        c = GRP_COLORS[gname]
        is_main = gname in ("Healthy Control", "Depression")
        ax_e.plot(xs_t, rel8, color=c, lw=1.60 if is_main else 1.15, marker="o", ms=3.4 if is_main else 2.8,
                  mec=C.darken(c, 0.72), mew=0.4, label=gname, zorder=5 if is_main else 3)
        ax_e.fill_between(xs_t, rel8 - s8, rel8 + s8, color=c, alpha=0.13, lw=0, zorder=2)

    hc_dle = traj_vdb["Healthy Control"]["late_minus_early"]
    dp_dle = traj_vdb["Depression"]["late_minus_early"]
    ax_e.text(0.03, 0.95, f"Control late–early warmup: +{hc_dle:.2f} dB (P = 5.5×10⁻⁷)",
              transform=ax_e.transAxes, fontsize=4.9, color="#2C6582", ha="left", va="top")
    ax_e.text(0.03, 0.87, f"Depression late–early: {dp_dle:+.2f} dB (P = 0.41, reading fatigue)",
              transform=ax_e.transAxes, fontsize=4.9, color="#B83830", ha="left", va="top")
    ax_e.text(0.97, 0.95, f"Frozen OOF AUROC = {auc_tot:.3f}",
              transform=ax_e.transAxes, fontsize=4.8, color="#333333", ha="right", va="top")

    ax_e.set(xlim=(0.75, 8.25), ylim=(-0.50, 1.48))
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
