"""Fig. 4 (Full) - a: All 35 models cross-domain overall performance;
b-e: Cohort behavioral interpretability in unified MARS / Nature Medicine style."""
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

# Strictly sampled from common.py STACK_COLORS & REF_COLORS for 100% paper-wide harmony
GRP_COLORS = {
    "Healthy Control": "#528FAD",     # STACK_COLORS[0] steel blue (matches Fig. 3d negative)
    "Overall Disorder": "#DF5951",    # FaVoR crimson (matches Fig. 3d positive)
    "Depression": "#DF5951",          # FaVoR crimson
    "Anxiety": "#EF8A47",             # STACK_COLORS[5] warm orange
    "Suicidal Ideation": "#C4ABE9",   # REF_COLORS[7] soft lavender
    "Sleep Problems": "#72BCD5",      # STACK_COLORS[1] sky blue
}

CH_COLORS = {
    "Vocal": C.STACK_COLORS[5],       # #EF8A47
    "Facial": C.STACK_COLORS[0],      # #528FAD
    "AV": "#DF5951",                  # FaVoR crimson
    "Temporal": "#C4ABE9",            # REF_COLORS[7]
}

# Light scientific attention colormap built directly from STACK_COLORS warm ramp + FaVoR crimson
ATTN_CMAP = LinearSegmentedColormap.from_list(
    "favor_attn", ["#FFFFFF", "#FFF5DC", "#FFE6B7", "#FFD06F", "#EF8A47", "#DF5951"]
)

# Standard 68-point facial landmark anatomical polylines
_FACE68_POLYLINES = [
    (list(range(0, 17)), False),      # jaw contour
    (list(range(17, 22)), False),     # left eyebrow
    (list(range(22, 27)), False),     # right eyebrow
    (list(range(27, 31)), False),     # nose bridge
    (list(range(31, 36)), False),     # nose base
    (list(range(36, 42)), True),      # left eye
    (list(range(42, 48)), True),      # right eye
    (list(range(48, 60)), True),      # outer lip
    (list(range(60, 68)), True),      # inner lip
]


def draw_face68_wireframe(ax, coords_68: np.ndarray, lw=0.52, color="#2B2B2B", alpha=0.82):
    """Draw real cohort-median 68-point anatomical facial wireframe in 7x7 patch space."""
    for idxs, closed in _FACE68_POLYLINES:
        pts = coords_68[idxs + ([idxs[0]] if closed else [])]
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, zorder=5, solid_capstyle="round")
    ax.scatter(coords_68[:, 0], coords_68[:, 1], s=1.0, color=color, alpha=alpha * 0.75, zorder=6, linewidths=0)


def _mars_axes(ax, grid_axis=None, dashed_sep=False):
    """Clean MARS / Nature Medicine L-shaped axes on pure white ground."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
        ax.spines[s].set_color("#222222")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D8D8D8", lw=0.45, ls=(0, (3, 3)), zorder=0)
    ax.set_axisbelow(True)


def _fdr_star(q: float) -> str:
    if not np.isfinite(q):
        return ""
    if q < 1e-3:
        return "***"
    if q < 1e-2:
        return "**"
    if q < 5e-2:
        return "*"
    return ""


def _swatch_legend(fig_or_ax, items, ncol=4, fontsize=5.2, **kw):
    """Unified rounded-swatch legend identical to Fig. 4a & Fig. 2/3."""
    handles = [Rectangle((0, 0), 1, 1, fc=clr, ec="#333333", lw=0.45) for _, clr in items]
    labels = [lbl for lbl, _ in items]
    return fig_or_ax.legend(
        handles, labels, ncol=ncol, fontsize=fontsize, frameon=False,
        handlelength=0.95, handleheight=0.95, handletextpad=0.4, columnspacing=1.2,
        handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)}, **kw,
    )


def main():
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    ge = pd.read_csv(INTERP_DIR / "group_effects.csv")
    face68 = np.asarray(json.loads((INTERP_DIR / "mean_face68_patch7.json").read_text(encoding="utf-8"))["coords_68x2"])

    # Pure white A4-proportion canvas (1920 x 2200, width=180mm) — zero dashboard cards!
    cv = C.Canvas(1920, 2200, width_mm=180)
    cv.label("a", 4, 4)

    # =========================================================================
    # Panel a: 35-Model Cross-Domain Stacked Bar (unchanged flagship visual)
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
    ax.set_ylabel("Overall performance (%)", fontsize=7.0, labelpad=4)
    ax.set_yticks(np.arange(0, 81, step))
    ax.tick_params(axis="y", labelsize=6.2, length=3.8, width=0.6)
    ax.tick_params(axis="x", length=3.5, width=0.6)
    labels = [C.short(m, SHORT_35) for m in MODELS_35]
    ax.set_xticks(range(n_tot), labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=5.3)
    for tick, m in zip(ax.get_xticklabels(), MODELS_35):
        if m.startswith("FaVoR"):
            tick.set_fontweight("bold")
            tick.set_color("#B83830")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    _swatch_legend(
        cv.fig, list(zip([s[0] for s in SEGMENTS], C.STACK_COLORS)),
        ncol=6, fontsize=5.8, loc="center", bbox_to_anchor=(0.52, 1 - 788 / 2200),
    )

    # =========================================================================
    # Panel b: Regional Facial Attention (real 68-pt mesh) & Kinematic Effect Sizes
    # =========================================================================
    cv.label("b", 4, 836)
    qc = summary["cohort_qc"]
    sp_maps = np.asarray(summary["spatial_attention"]["Overall Disorder"]["maps_4x7x7"])
    reg_mass = summary["spatial_attention"]["Overall Disorder"]["regional_mass"]
    q_titles = [
        f"Q1 Brow ({reg_mass['Q1']['upper']*100:.0f}%)",
        f"Q2 Mid-face ({reg_mass['Q2']['center']*100:.0f}%)",
        f"Q3 Mouth ({reg_mass['Q3']['lower']*100:.0f}%)",
        f"Q4 Posture ({reg_mass['Q4']['border']*100:.0f}%)",
    ]
    cv.text(208, 862, f"Spatial queries (ovlp = {qc['spatial_query_mean_offdiag_sq']:.3f}, r = {qc['face_geom_pred_r_mean']:.2f})",
            fontsize=5.0, weight="bold", color="#1A1A1A")

    q_coords = [
        (36, 898, 194, 1138),
        (222, 898, 380, 1138),
        (36, 1184, 194, 1424),
        (222, 1184, 380, 1424),
    ]
    last_im = None
    for qi, (qx0, qy0, qx1, qy1) in enumerate(q_coords):
        qax = cv.ax(qx0, qy0, qx1, qy1)
        m7 = sp_maps[qi]
        vmax = max(float(m7.max()), 1e-4)
        last_im = qax.imshow(m7 / vmax, cmap=ATTN_CMAP, vmin=0.0, vmax=1.0,
                             interpolation="bicubic", origin="upper", extent=(-0.5, 6.5, 6.5, -0.5))
        draw_face68_wireframe(qax, face68, lw=0.52, color="#262626", alpha=0.80)
        qax.set_xlim(-0.5, 6.5)
        qax.set_ylim(6.5, -0.5)
        qax.set_xticks([])
        qax.set_yticks([])
        # Fine dashed frame matching Fig. 3d t-SNE panels
        for sp in qax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linestyle("--")
            sp.set_linewidth(0.55)
        qax.set_title(q_titles[qi], fontsize=4.8, fontweight="normal", color="#1A1A1A", pad=3.0)

    # Compact horizontal colorbar directly beneath Q3-Q4
    cax_b = cv.ax(72, 1456, 344, 1474)
    cb = cv.fig.colorbar(last_im, cax=cax_b, orientation="horizontal")
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#444444")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["0.0", "0.5", "1.0"])
    cb.ax.tick_params(labelsize=4.4, length=1.8, width=0.45, pad=1.2)
    cb.set_label("Normalized query attention weight", fontsize=4.6, labelpad=1.5)

    # Panel b Right: MARS-style Forest Dot-CI Plot for Facial Kinematics
    ax_bf = cv.ax(556, 898, 926, 1396)
    _mars_axes(ax_bf, grid_axis=None)
    facial_feats = [
        ("corner_lift", "Lip-corner lift"),
        ("yaw_std", "Head yaw excursion"),
        ("jaw_drop", "Jaw drop"),
        ("mot_jaw", "Jaw kinematics"),
        ("mot_mouth", "Mouth kinematics"),
        ("rgb_mot_full", "Full-face motion"),
    ]
    doms_4 = ["Depression", "Anxiety", "Suicidal Ideation", "Sleep Problems"]
    offsets = [-0.24, -0.08, 0.08, 0.24]
    y_pos = np.arange(len(facial_feats))[::-1]
    for k in range(len(facial_feats) - 1):
        ax_bf.axhline(k + 0.5, color="#DCDCDC", ls=(0, (3, 3)), lw=0.45, zorder=0)
    ax_bf.axvline(0.0, color="#666666", lw=0.65, ls=(0, (3, 2)), zorder=1)
    for di, dom in enumerate(doms_4):
        sub = ge[ge["domain"] == dom].set_index("feature")
        c = GRP_COLORS[dom]
        ec = C.darken(c, 0.72)
        for fi, (fk, _) in enumerate(facial_feats):
            r = sub.loc[fk]
            d_val, lo_v, hi_v, qv = float(r["cohen_d"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["q_fdr"])
            yy = y_pos[fi] + offsets[di]
            ax_bf.plot([lo_v, hi_v], [yy, yy], color=C.GRAY["err"], lw=0.75, zorder=2)
            ax_bf.plot([lo_v, lo_v], [yy - 0.045, yy + 0.045], color=C.GRAY["err"], lw=0.55, zorder=2)
            ax_bf.plot([hi_v, hi_v], [yy - 0.045, yy + 0.045], color=C.GRAY["err"], lw=0.55, zorder=2)
            ax_bf.scatter(d_val, yy, s=18, color=c, edgecolors=ec, linewidths=0.45, zorder=4)
            st = _fdr_star(qv)
            if st and di == 0:
                tx = lo_v - 0.025 if d_val < 0 else hi_v + 0.025
                ha = "right" if d_val < 0 else "left"
                ax_bf.text(tx, yy, st, fontsize=4.5, color="#1A1A1A", va="center", ha=ha, fontweight="bold")
    ax_bf.set_yticks(y_pos)
    ax_bf.set_yticklabels([lbl for _, lbl in facial_feats], fontsize=5.1, color="#1A1A1A")
    ax_bf.set_xlim(-0.76, 0.56)
    ax_bf.set_xticks([-0.6, -0.3, 0.0, 0.3])
    ax_bf.set_xlabel("Participant-level Cohen's d (95% CI)", fontsize=5.3, labelpad=2.5)
    ax_bf.set_title("Facial kinematics vs. negatives (n = 953)", fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=5)
    ax_bf.tick_params(axis="x", labelsize=4.9, length=2.2, width=0.55)
    ax_bf.tick_params(axis="y", length=0)

    # =========================================================================
    # Panel c: Vocal Prosody Effect Sizes & Exact 2^4 Modality Shapley Stacked Bars
    # =========================================================================
    cv.label("c", 968, 836)
    ax_cv = cv.ax(1126, 898, 1466, 1396)
    _mars_axes(ax_cv, grid_axis=None)
    vocal_feats = [
        ("log_rms_mean", "Vocal loudness"),
        ("delta_e_std", "Energy attack ΔE"),
        ("clip_dur_s", "Sentence duration"),
        ("flux_mean", "Spectral flux"),
        ("mean_pause_s", "Mean pause dur."),
        ("zcr_mean", "Zero-crossing rate"),
    ]
    y_pos_v = np.arange(len(vocal_feats))[::-1]
    for k in range(len(vocal_feats) - 1):
        ax_cv.axhline(k + 0.5, color="#DCDCDC", ls=(0, (3, 3)), lw=0.45, zorder=0)
    ax_cv.axvline(0.0, color="#666666", lw=0.65, ls=(0, (3, 2)), zorder=1)
    for di, dom in enumerate(doms_4):
        sub = ge[ge["domain"] == dom].set_index("feature")
        c = GRP_COLORS[dom]
        ec = C.darken(c, 0.72)
        for fi, (fk, _) in enumerate(vocal_feats):
            r = sub.loc[fk]
            d_val, lo_v, hi_v, qv = float(r["cohen_d"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["q_fdr"])
            yy = y_pos_v[fi] + offsets[di]
            ax_cv.plot([lo_v, hi_v], [yy, yy], color=C.GRAY["err"], lw=0.75, zorder=2)
            ax_cv.plot([lo_v, lo_v], [yy - 0.045, yy + 0.045], color=C.GRAY["err"], lw=0.55, zorder=2)
            ax_cv.plot([hi_v, hi_v], [yy - 0.045, yy + 0.045], color=C.GRAY["err"], lw=0.55, zorder=2)
            ax_cv.scatter(d_val, yy, s=18, color=c, edgecolors=ec, linewidths=0.45, zorder=4)
            st = _fdr_star(qv)
            if st and di == 0:
                tx = lo_v - 0.025 if d_val < 0 else hi_v + 0.025
                ha = "right" if d_val < 0 else "left"
                ax_cv.text(tx, yy, st, fontsize=4.5, color="#1A1A1A", va="center", ha=ha, fontweight="bold")
    ax_cv.set_yticks(y_pos_v)
    ax_cv.set_yticklabels([lbl for _, lbl in vocal_feats], fontsize=5.1, color="#1A1A1A")
    ax_cv.set_xlim(-0.78, 0.72)
    ax_cv.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax_cv.set_xlabel("Participant-level Cohen's d (95% CI)", fontsize=5.3, labelpad=2.5)
    ax_cv.set_title("Vocal prosody & pauses (n = 953)", fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=5)
    ax_cv.tick_params(axis="x", labelsize=4.9, length=2.2, width=0.55)
    ax_cv.tick_params(axis="y", length=0)

    # Shared 4-domain rounded-swatch legend neatly centered beneath Panels b-right & c-left
    _swatch_legend(
        cv.fig, [(d, GRP_COLORS[d]) for d in doms_4],
        ncol=4, fontsize=5.1, loc="center", bbox_to_anchor=(0.53, 1 - 1500 / 2200),
    )

    # Panel c Right: MARS-style Stacked Horizontal Bar of Exact 2^4 Modality Shapley AUROC Gain
    ax_cs = cv.ax(1576, 898, 1900, 1396)
    _mars_axes(ax_cs, grid_axis="x")
    shap_tasks = ["Overall Disorder", "Depression", "Anxiety", "Suicidal Ideation"]
    shap_short = ["Overall\ndisorder", "Depression", "Anxiety", "Suicidal\nideation"]
    channels = [("Vocal", "Vocal prosody"), ("Facial", "Facial kinem."), ("AV", "AV coupling"), ("Temporal", "Temporal")]
    y_sh = np.arange(len(shap_tasks))[::-1]
    lefts = np.zeros(len(shap_tasks))
    for ch_key, _ in channels:
        vals = np.array([summary["shap_analysis"][t]["modality_shap_auc_gain"][ch_key] for t in shap_tasks])
        ax_cs.barh(y_sh, vals, height=0.54, left=lefts, color=CH_COLORS[ch_key], ec="#333333", lw=0.45, zorder=3)
        lefts += vals
    for ti, t in enumerate(shap_tasks):
        auc_b = summary["shap_analysis"][t]["oof_auc_behavioral"]
        ax_cs.text(lefts[ti] + 0.012, y_sh[ti], f"{auc_b:.3f}", fontsize=4.9, fontweight="bold",
                   color="#1A1A1A", va="center", ha="left")
    ax_cs.set_yticks(y_sh)
    ax_cs.set_yticklabels(shap_short, fontsize=5.0, color="#1A1A1A")
    ax_cs.set_xlim(0.0, 0.50)
    ax_cs.set_xticks([0.0, 0.15, 0.30, 0.45])
    ax_cs.set_xlabel("Shapley ΔAUROC above 0.50", fontsize=5.3, labelpad=2.5)
    ax_cs.set_title("Exact 2⁴ modality Shapley (AUROC)", fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=5)
    ax_cs.tick_params(axis="x", labelsize=4.9, length=2.2, width=0.55)
    ax_cs.tick_params(axis="y", length=0)
    _swatch_legend(
        cv.fig, [(lbl, CH_COLORS[k]) for k, lbl in channels],
        ncol=2, fontsize=4.75, loc="center", bbox_to_anchor=(0.90, 1 - 1506 / 2200),
    )

    # =========================================================================
    # Panel d: Left = MARS Vertical Bar + Sig Brackets (P2 - P1 Constriction);
    #          Right = Horizontal MARS Bar (Cross-Passage Test-Retest ICC)
    # =========================================================================
    cv.label("d", 4, 1546)
    ax_dp = cv.ax(102, 1606, 508, 2110)
    _mars_axes(ax_dp, grid_axis="y")
    pg_order = ["Healthy Control", "Anxiety", "Overall Disorder", "Depression", "Suicidal Ideation"]
    pg_short = ["Control\n(n=369)", "Anxiety\n(n=277)", "Overall\n(n=499)", "Depr.\n(n=286)", "Suicidal\n(n=267)"]
    pg_clrs = [GRP_COLORS[g] for g in pg_order]
    xp_g = np.arange(len(pg_order))
    ax_dp.axhline(0.0, color="#222222", lw=0.65, zorder=2)
    dms, errs = [], []
    for gi, gname in enumerate(pg_order):
        m = summary["passage_shift"]["by_group"][gname]["metrics"]["vocal_dyn_db"]
        dm, err = m["delta_mean"], 1.96 * m["delta_sem"]
        dms.append(dm)
        errs.append(err)
        ax_dp.bar(gi, dm, width=0.62, color=pg_clrs[gi], ec="#222222", lw=0.45, zorder=3)
        ax_dp.errorbar(gi, dm, yerr=err, fmt="none", ecolor=C.GRAY["err"], elinewidth=0.65,
                       capsize=1.8, capthick=0.6, zorder=4)
        if dm >= 0:
            ax_dp.text(gi, dm + err + 0.035, f"+{dm:.2f}", ha="center", va="bottom",
                       fontsize=4.7, fontweight="bold", color="#1A1A1A")
        else:
            ax_dp.text(gi, dm - err - 0.045, f"{dm:.2f}", ha="center", va="top",
                       fontsize=4.7, fontweight="bold", color="#1A1A1A")
    # Classic MARS significance brackets comparing Control vs Depression & Suicidal Ideation
    C.sig_bracket(ax_dp, 0, 2, 0.34, 0.04, 4.6e-12, fontsize=4.6)
    C.sig_bracket(ax_dp, 0, 4, 0.50, 0.04, 3.6e-8, fontsize=4.6)
    ax_dp.set_xticks(xp_g)
    ax_dp.set_xticklabels(pg_short, fontsize=4.9, color="#1A1A1A")
    ax_dp.set_ylim(-1.12, 0.68)
    ax_dp.set_yticks([-1.0, -0.5, 0.0, 0.5])
    ax_dp.set_ylabel("Paired Δ vocal dyn., P2 − P1 (dB)", fontsize=5.3, labelpad=2.5)
    ax_dp.set_title("Passage 1 → 2 vocal constriction (n = 985)", fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=5)
    ax_dp.tick_params(axis="y", labelsize=4.9, length=2.2, width=0.55)
    ax_dp.tick_params(axis="x", length=0, pad=3.0)

    # Panel d Right: Clean MARS Horizontal Bar Chart of Cross-Passage ICC(2,1)
    ax_dr = cv.ax(644, 1606, 932, 2110)
    _mars_axes(ax_dr, grid_axis="x")
    rel = summary["passage_shift"]["reliability"]
    rel_items = [
        ("prob_RESULT-total", "FaVoR-VA overall", "#DF5951"),
        ("prob_DSM-SuicidalIdeation", "FaVoR-VA suicidal", "#C4ABE9"),
        ("prob_DSMxSCL-Depression", "FaVoR-VA depr.", "#EF8A47"),
        ("vocal_dyn_db", "Vocal dyn. range", C.STACK_COLORS[0]),
        ("rgb_mot_full", "Facial motion", C.STACK_COLORS[1]),
        ("av_token_cos", "V–A token align.", C.STACK_COLORS[2]),
    ]
    yr = np.arange(len(rel_items))[::-1]
    for ri, (rk, rlbl, clr) in enumerate(rel_items):
        iccv = rel[rk]["icc"]
        ax_dr.barh(yr[ri], iccv, height=0.56, color=clr, ec="#222222", lw=0.45, zorder=3)
        extra = f" ({rel[rk]['binary_agreement']*100:.1f}%)" if "binary_agreement" in rel[rk] else ""
        ax_dr.text(iccv + 0.025, yr[ri], f"{iccv:.2f}{extra}", fontsize=4.55, fontweight="bold",
                   color="#1A1A1A", va="center", ha="left")
    ax_dr.set_yticks(yr)
    ax_dr.set_yticklabels([x[1] for x in rel_items], fontsize=4.95, color="#1A1A1A")
    ax_dr.set_xlim(0.0, 1.58)
    ax_dr.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_dr.set_xlabel("Cross-passage ICC(2,1)  (P1 ↔ P2)", fontsize=5.3, labelpad=2.5)
    ax_dr.set_title("Test–retest reliability (agree %)", fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=5)
    ax_dr.tick_params(axis="x", labelsize=4.9, length=2.2, width=0.55)
    ax_dr.tick_params(axis="y", length=0)

    # =========================================================================
    # Panel e: Clean Dual-Row MARS Trajectory Plots (Frozen Risk & Vocal Fatigue)
    # =========================================================================
    cv.label("e", 968, 1546)
    xs = np.arange(1, 9)
    traj_grps = ["Healthy Control", "Depression", "Anxiety", "Suicidal Ideation"]
    traj_risk = summary["temporal_trajectory"]["trajectories"]["clip_risk_total"]
    auc_tot = summary["temporal_trajectory"]["oof_frozen_probe_auc"]["RESULT_total"]

    ax_et = cv.ax(1078, 1606, 1900, 1836)
    _mars_axes(ax_et, grid_axis="y")
    for gname in traj_grps:
        m8 = np.asarray(traj_risk[gname]["mean_8"])
        s8 = np.asarray(traj_risk[gname]["sem_8"])
        c = GRP_COLORS[gname]
        ax_et.plot(xs, m8, color=c, lw=1.35, marker="o", ms=3.0,
                   mec=C.darken(c, 0.72), mew=0.4, label=gname, zorder=4)
        ax_et.fill_between(xs, m8 - s8, m8 + s8, color=c, alpha=0.14, lw=0, zorder=2)
    ax_et.set_xlim(0.75, 8.25)
    ax_et.set_ylim(0.10, 0.96)
    ax_et.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_et.set_xticks(xs)
    ax_et.set_xticklabels([])
    ax_et.set_ylabel("Clip risk P(disorder)", fontsize=5.2, labelpad=2.5)
    ax_et.set_title(f"Frozen FaVoR-VA clip risk trajectory (5-fold OOF AUROC = {auc_tot:.3f})",
                    fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=4.5)
    ax_et.tick_params(axis="y", labelsize=4.9, length=2.2, width=0.55)
    ax_et.tick_params(axis="x", length=0)
    ax_et.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), ncol=2, frameon=False,
                 fontsize=4.8, handlelength=1.25, columnspacing=1.0)

    # Bottom: Relative Vocal Dynamic Warmup vs Reading Fatigue
    traj_vdb = summary["temporal_trajectory"]["trajectories"]["vocal_dyn_db"]
    ax_eb = cv.ax(1078, 1894, 1900, 2116)
    _mars_axes(ax_eb, grid_axis="y")
    ax_eb.axhline(0.0, color="#666666", lw=0.65, ls=(0, (3, 2)), zorder=1)
    for gname in traj_grps:
        m8 = np.asarray(traj_vdb[gname]["mean_8"])
        s8 = np.asarray(traj_vdb[gname]["sem_8"])
        rel8 = m8 - m8[0]
        c = GRP_COLORS[gname]
        ax_eb.plot(xs, rel8, color=c, lw=1.35, marker="s", ms=2.8,
                   mec=C.darken(c, 0.72), mew=0.4, zorder=4)
        ax_eb.fill_between(xs, rel8 - s8, rel8 + s8, color=c, alpha=0.14, lw=0, zorder=2)
    hc_dle = traj_vdb["Healthy Control"]["late_minus_early"]
    dp_dle = traj_vdb["Depression"]["late_minus_early"]
    ax_eb.text(1.05, 1.24, f"Control late–early warmup: +{hc_dle:.2f} dB (P = 5.5×10⁻⁷)",
               fontsize=4.8, color="#2C6582", ha="left", va="top")
    ax_eb.text(7.95, -0.44, f"Depression late–early: {dp_dle:+.2f} dB (P = 0.41, flat/fatigue)",
               fontsize=4.8, color="#B83830", ha="right", va="bottom")
    ax_eb.set_xlim(0.75, 8.25)
    ax_eb.set_ylim(-0.54, 1.34)
    ax_eb.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_eb.set_xticks(xs)
    ax_eb.set_xticklabels([f"Clip {i}" for i in xs], fontsize=4.95, color="#1A1A1A")
    ax_eb.set_ylabel("Δ Vocal dyn. vs. clip 1 (dB)", fontsize=5.1, labelpad=2.5)
    ax_eb.set_xlabel("Chronological reading progression (start → end of session)", fontsize=5.3, labelpad=2.5)
    ax_eb.set_title("Within-session vocal warmup vs. reading-induced fatigue",
                    fontsize=5.4, fontweight="bold", color="#1A1A1A", pad=4.5)
    ax_eb.tick_params(axis="both", labelsize=4.9, length=2.2, width=0.55)

    cv.save("fig4_full")


if __name__ == "__main__":
    main()
