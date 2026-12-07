"""Fig. 4 (Full) - a: All 35 models cross-domain overall performance;
b-e: Real-data clinical behavioral interpretability from FaVoR-VA (v2_p2_30k, N=2,193 sessions)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Circle, Ellipse, Rectangle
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
    "FaVoR (V)": "FaVoR-V",
    "FaVoR (A)": "FaVoR-A",
    "FaVoR (VA)": "FaVoR-VA",
}

# Cohesive clinical palette matching common.py
GRP_COLORS = {
    "Healthy Control": "#3A9D68",
    "Overall Disorder": "#475569",
    "Depression": "#D94F48",
    "Anxiety": "#E8873E",
    "Suicidal Ideation": "#7E6BC4",
    "Sleep Problems": "#3F8EAB",
}

CH_COLORS = {
    "Vocal": "#E8873E",
    "Facial": "#3F8EAB",
    "AV": "#D94F48",
    "Temporal": "#7E6BC4",
}


def _draw_canonical_face(ax, lw=0.65, color="#FFFFFF", alpha=0.88):
    """Minimalist privacy-safe canonical face wireframe in 7x7 patch coordinates (-0.5..6.5)."""
    # Face oval
    oval = Ellipse((3.0, 3.15), width=4.3, height=5.3, fill=False, ec=color, lw=lw, alpha=alpha, zorder=5)
    ax.add_patch(oval)
    # Eyebrows
    ax.plot([1.55, 2.55], [1.95, 1.85], color=color, lw=lw, alpha=alpha, zorder=5)
    ax.plot([3.45, 4.45], [1.85, 1.95], color=color, lw=lw, alpha=alpha, zorder=5)
    # Eyes
    ax.plot([1.65, 2.45], [2.45, 2.45], color=color, lw=lw * 1.1, alpha=alpha, zorder=5)
    ax.plot([3.55, 4.35], [2.45, 2.45], color=color, lw=lw * 1.1, alpha=alpha, zorder=5)
    # Nose bridge
    ax.plot([3.0, 3.0], [2.45, 3.55], color=color, lw=lw * 0.85, alpha=alpha * 0.85, zorder=5)
    # Mouth
    mx = np.linspace(2.15, 3.85, 20)
    my = 4.45 + 0.14 * np.cos((mx - 3.0) * 1.7)
    ax.plot(mx, my, color=color, lw=lw * 1.15, alpha=alpha, zorder=5)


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


def _clean_ax(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["left"].set_color("#2B2B2B")
    ax.spines["bottom"].set_color("#2B2B2B")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E6E9ED", lw=0.45, ls="--", zorder=0)
    ax.set_axisbelow(True)


def main():
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    ge = pd.read_csv(INTERP_DIR / "group_effects.csv")

    # Compact single-page A4 aspect (1920 x 2200, width=180mm)
    cv = C.Canvas(1920, 2200, width_mm=180)
    cv.label("a", 4, 4)

    # ---------------- Panel a: 35-Model Cross-Domain Stacked Bar ----------------
    ax = cv.ax(102, 62, 1906, 598)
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

    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="#222222", lw=0.55) for c in C.STACK_COLORS]
    cv.fig.legend(handles, [s[0] for s in SEGMENTS], ncol=6, loc="center",
                  bbox_to_anchor=(0.52, 1 - 790 / 2200), handlelength=1.1, handleheight=1.1,
                  handletextpad=0.45, columnspacing=1.8, fontsize=5.9,
                  handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)})

    # Subtle separator cards for Panels b-e
    cards = [
        ("b", 4, 838, 28, 882, 946, 1512,
         "Regional Facial Spatial Queries & Kinematic Effect Sizes"),
        ("c", 968, 838, 992, 882, 1906, 1512,
         "Reading Vocal Prosody & Exact Modality Shapley Gain"),
        ("d", 4, 1534, 28, 1578, 946, 2180,
         "Cross-Passage Reactivity (P1 Neutral → P2 Autobiographical, n = 985)"),
        ("e", 968, 1534, 992, 1578, 1906, 2180,
         "Chronological 8-Clip Reading Trajectories & Vocal Fatigue"),
    ]
    for ch, lx, ly, x0, y0, x1, y1, title in cards:
        cv.label(ch, lx, ly)
        cv.rounded(x0, y0, x1, y1, fc="#FAFBFD", ec="#DCE3EC", r=14, lw=0.65, z=-6)
        cv.text((x0 + x1) / 2, y0 - 19, title, fontsize=6.1, weight="bold", color="#1E293B")

    # =========================================================================
    # Panel b: Left = 2x2 Spatial Attention Heatmaps (Q1-Q4); Right = Facial Cohen's d
    # =========================================================================
    qc = summary["cohort_qc"]
    sp_maps = np.asarray(summary["spatial_attention"]["Overall Disorder"]["maps_4x7x7"])
    reg_mass = summary["spatial_attention"]["Overall Disorder"]["regional_mass"]
    q_titles = [
        f"Q1 Brow ({reg_mass['Q1']['upper']*100:.0f}%)",
        f"Q2 Mid ({reg_mass['Q2']['center']*100:.0f}%)",
        f"Q3 Mouth ({reg_mass['Q3']['lower']*100:.0f}%)",
        f"Q4 Posture ({reg_mass['Q4']['border']*100:.0f}%)",
    ]
    cv.text(224, 906, f"4 Spatial Queries (overlap = {qc['spatial_query_mean_offdiag_sq']:.3f}, r = {qc['face_geom_pred_r_mean']:.2f})",
            fontsize=4.65, weight="bold", color="#334155")
    q_coords = [
        (48, 938, 194, 1168),
        (228, 938, 374, 1168),
        (48, 1222, 194, 1452),
        (228, 1222, 374, 1452),
    ]
    for qi, (qx0, qy0, qx1, qy1) in enumerate(q_coords):
        qax = cv.ax(qx0, qy0, qx1, qy1)
        m7 = sp_maps[qi]
        vmax = max(float(m7.max()), 1e-4)
        qax.imshow(m7, cmap="magma", vmin=0.0, vmax=vmax, interpolation="bilinear", origin="upper")
        _draw_canonical_face(qax, lw=0.65, color="#FFFFFF", alpha=0.85)
        qax.set_xticks([])
        qax.set_yticks([])
        for sp in qax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.6)
        qax.set_title(q_titles[qi], fontsize=4.5, fontweight="bold", color="#1E293B", pad=2.8)

    # Panel b Right: Facial Kinematic Group Effect Sizes (Depression, Anxiety, Suicidal, Sleep)
    ax_bf = cv.ax(568, 934, 930, 1404)
    _clean_ax(ax_bf, grid_axis="x")
    facial_feats = [
        ("corner_lift", "Lip-corner lift"),
        ("yaw_std", "Head yaw excursion"),
        ("jaw_drop", "Jaw drop"),
        ("mot_jaw", "Jaw kinematics"),
        ("mot_mouth", "Mouth kinematics"),
        ("rgb_mot_full", "Full-face motion"),
    ]
    doms_b = ["Depression", "Anxiety", "Suicidal Ideation", "Sleep Problems"]
    offsets = [-0.24, -0.08, 0.08, 0.24]
    y_pos = np.arange(len(facial_feats))[::-1]
    ax_bf.axvline(0.0, color="#64748B", lw=0.75, ls="--", zorder=1)
    for di, dom in enumerate(doms_b):
        sub = ge[ge["domain"] == dom].set_index("feature")
        for fi, (fk, _) in enumerate(facial_feats):
            r = sub.loc[fk]
            d_val, lo_v, hi_v, qv = float(r["cohen_d"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["q_fdr"])
            yy = y_pos[fi] + offsets[di]
            ax_bf.plot([lo_v, hi_v], [yy, yy], color=GRP_COLORS[dom], lw=1.05, alpha=0.82, zorder=3)
            ax_bf.scatter(d_val, yy, s=16, color=GRP_COLORS[dom], edgecolors="white", linewidths=0.35,
                          zorder=4, label=dom if fi == 0 else None)
            st = _fdr_star(qv)
            if st and di == 0:
                tx = lo_v - 0.035 if d_val < 0 else hi_v + 0.035
                ha = "right" if d_val < 0 else "left"
                ax_bf.text(tx, yy, st, fontsize=4.4, color=GRP_COLORS[dom], va="center", ha=ha, fontweight="bold")
    ax_bf.set_yticks(y_pos)
    ax_bf.set_yticklabels([lbl for _, lbl in facial_feats], fontsize=4.8, color="#1E293B")
    ax_bf.set_xlim(-0.74, 0.56)
    ax_bf.set_xlabel("Participant-level Cohen's d (95% CI)", fontsize=5.0, labelpad=2.5)
    ax_bf.set_title("Facial Kinematics vs. Negatives", fontsize=5.1, fontweight="bold", color="#1E293B", pad=4)
    ax_bf.tick_params(axis="x", labelsize=4.7, length=2.4, width=0.55)
    ax_bf.tick_params(axis="y", length=0)
    ax_bf.legend(loc="upper center", bbox_to_anchor=(0.45, -0.155), ncol=2, frameon=False,
                 fontsize=4.4, handletextpad=0.25, columnspacing=0.9, labelspacing=0.25)

    # =========================================================================
    # Panel c: Left = Vocal & Pause Effect Sizes; Right = Exact 2^4 Modality Shapley AUROC Gain
    # =========================================================================
    ax_cv = cv.ax(1136, 934, 1466, 1404)
    _clean_ax(ax_cv, grid_axis="x")
    vocal_feats = [
        ("log_rms_mean", "Vocal loudness"),
        ("delta_e_std", "Energy attack ΔE"),
        ("clip_dur_s", "Sentence duration"),
        ("flux_mean", "Spectral flux"),
        ("mean_pause_s", "Mean pause dur."),
        ("zcr_mean", "Zero-crossing rate"),
    ]
    y_pos_v = np.arange(len(vocal_feats))[::-1]
    ax_cv.axvline(0.0, color="#64748B", lw=0.75, ls="--", zorder=1)
    for di, dom in enumerate(doms_b):
        sub = ge[ge["domain"] == dom].set_index("feature")
        for fi, (fk, _) in enumerate(vocal_feats):
            r = sub.loc[fk]
            d_val, lo_v, hi_v, qv = float(r["cohen_d"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["q_fdr"])
            yy = y_pos_v[fi] + offsets[di]
            ax_cv.plot([lo_v, hi_v], [yy, yy], color=GRP_COLORS[dom], lw=1.05, alpha=0.82, zorder=3)
            ax_cv.scatter(d_val, yy, s=16, color=GRP_COLORS[dom], edgecolors="white", linewidths=0.35, zorder=4)
            st = _fdr_star(qv)
            if st and di == 0:
                tx = lo_v - 0.035 if d_val < 0 else hi_v + 0.035
                ha = "right" if d_val < 0 else "left"
                ax_cv.text(tx, yy, st, fontsize=4.4, color=GRP_COLORS[dom], va="center", ha=ha, fontweight="bold")
    ax_cv.set_yticks(y_pos_v)
    ax_cv.set_yticklabels([lbl for _, lbl in vocal_feats], fontsize=4.8, color="#1E293B")
    ax_cv.set_xlim(-0.78, 0.72)
    ax_cv.set_xlabel("Participant-level Cohen's d (95% CI)", fontsize=5.0, labelpad=2.5)
    ax_cv.set_title("Vocal Prosody & Pause Shifts", fontsize=5.1, fontweight="bold", color="#1E293B", pad=4)
    ax_cv.tick_params(axis="x", labelsize=4.7, length=2.4, width=0.55)
    ax_cv.tick_params(axis="y", length=0)

    # Panel c Right: Exact 2^4 Coalition Modality Shapley AUROC Decomposition
    ax_cs = cv.ax(1572, 934, 1888, 1404)
    _clean_ax(ax_cs, grid_axis="x")
    shap_tasks = ["Overall Disorder", "Depression", "Anxiety", "Suicidal Ideation"]
    shap_short = ["Overall\nDisorder", "Depression", "Anxiety", "Suicidal\nIdeation"]
    channels = [("Vocal", "Vocal prosody"), ("Facial", "Facial kinem."), ("AV", "AV coupling"), ("Temporal", "Temporal")]
    y_sh = np.arange(len(shap_tasks))[::-1]
    lefts = np.zeros(len(shap_tasks))
    for ch_key, ch_lbl in channels:
        vals = np.array([summary["shap_analysis"][t]["modality_shap_auc_gain"][ch_key] for t in shap_tasks])
        ax_cs.barh(y_sh, vals, height=0.56, left=lefts, color=CH_COLORS[ch_key], ec="white", lw=0.6,
                   label=ch_lbl, zorder=3)
        lefts += vals
    for ti, t in enumerate(shap_tasks):
        auc_b = summary["shap_analysis"][t]["oof_auc_behavioral"]
        ax_cs.text(lefts[ti] + 0.012, y_sh[ti], f"AUC {auc_b:.3f}", fontsize=4.55, fontweight="bold",
                   color="#1E293B", va="center", ha="left")
    ax_cs.set_yticks(y_sh)
    ax_cs.set_yticklabels(shap_short, fontsize=4.75, color="#1E293B")
    ax_cs.set_xlim(0.0, 0.58)
    ax_cs.set_xticks([0.0, 0.15, 0.30, 0.45])
    ax_cs.set_xlabel("Shapley ΔAUROC above 0.50", fontsize=5.0, labelpad=2.5)
    ax_cs.set_title("Exact 2⁴ Channel Shapley", fontsize=5.1, fontweight="bold", color="#1E293B", pad=4)
    ax_cs.tick_params(axis="x", labelsize=4.7, length=2.4, width=0.55)
    ax_cs.tick_params(axis="y", length=0)
    ax_cs.legend(loc="upper center", bbox_to_anchor=(0.45, -0.155), ncol=2, frameon=False,
                 fontsize=4.4, handlelength=0.95, handletextpad=0.3, columnspacing=0.75, labelspacing=0.25)

    # =========================================================================
    # Panel d: Left = Paired P2 - P1 Vocal Constriction; Right = Cross-Passage ICC Reliability
    # =========================================================================
    ax_dp = cv.ax(154, 1632, 496, 2116)
    _clean_ax(ax_dp, grid_axis="x")
    pg_order = ["Healthy Control", "Anxiety", "Overall Disorder", "Depression", "Suicidal Ideation"]
    pg_labels = ["Healthy Control\n(n = 369)", "Anxiety\n(n = 277)", "Overall Disorder\n(n = 499)",
                 "Depression\n(n = 286)", "Suicidal Ideation\n(n = 267)"]
    yp_g = np.arange(len(pg_order))[::-1]
    ax_dp.axvline(0.0, color="#475569", lw=0.75, ls="--", zorder=1)
    for gi, gname in enumerate(pg_order):
        m = summary["passage_shift"]["by_group"][gname]["metrics"]["vocal_dyn_db"]
        dm, ds, wp = m["delta_mean"], m["delta_sem"], m["wilcoxon_p"]
        ax_dp.barh(yp_g[gi], dm, height=0.56, xerr=1.96 * ds, color=GRP_COLORS[gname], alpha=0.88,
                   ec="#222222", lw=0.5, error_kw=dict(ecolor="#1E293B", lw=0.85, capsize=2.0), zorder=3)
        st = "NS" if wp >= 0.05 else ("***" if wp < 1e-3 else ("**" if wp < 1e-2 else "*"))
        if dm >= 0:
            ax_dp.text(dm + 1.96 * ds + 0.04, yp_g[gi], f"+{dm:.2f} dB ({st})", fontsize=4.4,
                       fontweight="bold", color=GRP_COLORS[gname], va="center", ha="left")
        else:
            ax_dp.text(dm - 1.96 * ds - 0.04, yp_g[gi], f"{dm:.2f} dB {st}", fontsize=4.4,
                       fontweight="bold", color=GRP_COLORS[gname], va="center", ha="right")
    ax_dp.set_yticks(yp_g)
    ax_dp.set_yticklabels(pg_labels, fontsize=4.6, color="#1E293B")
    ax_dp.set_xlim(-1.74, 0.80)
    ax_dp.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5])
    ax_dp.set_xlabel("Paired Δ Vocal dynamic range, P2 − P1 (dB)", fontsize=4.9, labelpad=2.5)
    ax_dp.set_title("Autobiographical Vocal Constriction", fontsize=5.1, fontweight="bold", color="#1E293B", pad=4)
    ax_dp.tick_params(axis="x", labelsize=4.7, length=2.4, width=0.55)
    ax_dp.tick_params(axis="y", length=0)

    # Panel d Right: Cross-Passage Test-Retest Reliability (ICC & Binary Agreement)
    ax_dr = cv.ax(636, 1632, 926, 2116)
    _clean_ax(ax_dr, grid_axis="x")
    rel = summary["passage_shift"]["reliability"]
    rel_items = [
        ("prob_RESULT-total", "FaVoR-VA Overall", "#D94F48"),
        ("prob_DSM-SuicidalIdeation", "FaVoR-VA Suicidal", "#7E6BC4"),
        ("prob_DSMxSCL-Depression", "FaVoR-VA Depress.", "#E8873E"),
        ("vocal_dyn_db", "Vocal dyn. range", "#3F8EAB"),
        ("rgb_mot_full", "Facial motion", "#3A9D68"),
        ("av_token_cos", "V–A token align.", "#64748B"),
    ]
    yr = np.arange(len(rel_items))[::-1]
    for ri, (rk, rlbl, clr) in enumerate(rel_items):
        iccv = rel[rk]["icc"]
        ax_dr.hlines(yr[ri], 0.0, iccv, color=clr, lw=2.0, alpha=0.82, zorder=3)
        ax_dr.scatter(iccv, yr[ri], s=30, color=clr, ec="white", lw=0.6, zorder=4)
        extra = f" ({rel[rk]['binary_agreement']*100:.1f}%)" if "binary_agreement" in rel[rk] else ""
        ax_dr.text(iccv + 0.065, yr[ri], f"{iccv:.2f}{extra}", fontsize=4.35, fontweight="bold",
                   color="#1E293B", va="center", ha="left")
    ax_dr.set_yticks(yr)
    ax_dr.set_yticklabels([x[1] for x in rel_items], fontsize=4.6, color="#1E293B")
    ax_dr.set_xlim(0.0, 1.56)
    ax_dr.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_dr.set_xlabel("Cross-passage ICC(2,1)  (P1 ↔ P2)", fontsize=4.9, labelpad=2.5)
    ax_dr.set_title("Test–Retest Reliability (Agree %)", fontsize=5.1, fontweight="bold", color="#1E293B", pad=4)
    ax_dr.tick_params(axis="x", labelsize=4.7, length=2.4, width=0.55)
    ax_dr.tick_params(axis="y", length=0)

    # =========================================================================
    # Panel e: Top = Clip-Level Risk Trajectory (1..8); Bottom = Relative Vocal Warmup / Fatigue
    # =========================================================================
    xs = np.arange(1, 9)
    traj_grps = ["Healthy Control", "Depression", "Anxiety", "Suicidal Ideation"]
    traj_risk = summary["temporal_trajectory"]["trajectories"]["clip_risk_total"]
    auc_tot = summary["temporal_trajectory"]["oof_frozen_probe_auc"]["RESULT_total"]

    ax_et = cv.ax(1078, 1628, 1882, 1858)
    _clean_ax(ax_et, grid_axis="y")
    for gname in traj_grps:
        m8 = np.asarray(traj_risk[gname]["mean_8"])
        s8 = np.asarray(traj_risk[gname]["sem_8"])
        ax_et.plot(xs, m8, color=GRP_COLORS[gname], lw=1.45, marker="o", ms=3.0,
                   mec="white", mew=0.4, label=gname, zorder=4)
        ax_et.fill_between(xs, m8 - s8, m8 + s8, color=GRP_COLORS[gname], alpha=0.14, lw=0, zorder=2)
    ax_et.set_xlim(0.75, 8.25)
    ax_et.set_ylim(0.10, 0.96)
    ax_et.set_xticks(xs)
    ax_et.set_xticklabels([])
    ax_et.set_ylabel("Clip risk P(disorder)", fontsize=4.9, labelpad=2.5)
    ax_et.set_title(f"Frozen FaVoR-VA Clip Risk Trajectory (5-Fold OOF AUROC = {auc_tot:.3f})",
                    fontsize=5.1, fontweight="bold", color="#1E293B", pad=3.5)
    ax_et.tick_params(axis="y", labelsize=4.7, length=2.4, width=0.55)
    ax_et.tick_params(axis="x", length=0)
    ax_et.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), ncol=2, frameon=True,
                 facecolor="white", edgecolor="#E2E8F0", framealpha=0.92,
                 fontsize=4.4, handlelength=1.2, columnspacing=0.8)

    # Bottom: Relative Vocal Dynamic Warmup vs Reading Fatigue (t - t1 in dB)
    traj_vdb = summary["temporal_trajectory"]["trajectories"]["vocal_dyn_db"]
    ax_eb = cv.ax(1078, 1906, 1882, 2120)
    _clean_ax(ax_eb, grid_axis="y")
    ax_eb.axhline(0.0, color="#64748B", lw=0.7, ls="--", zorder=1)
    for gname in traj_grps:
        m8 = np.asarray(traj_vdb[gname]["mean_8"])
        s8 = np.asarray(traj_vdb[gname]["sem_8"])
        rel8 = m8 - m8[0]
        ax_eb.plot(xs, rel8, color=GRP_COLORS[gname], lw=1.45, marker="s", ms=2.8,
                   mec="white", mew=0.4, zorder=4)
        ax_eb.fill_between(xs, rel8 - s8, rel8 + s8, color=GRP_COLORS[gname], alpha=0.13, lw=0, zorder=2)
    # Annotate warmup vs fatigue delta in clean whitespace
    hc_dle = traj_vdb["Healthy Control"]["late_minus_early"]
    dp_dle = traj_vdb["Depression"]["late_minus_early"]
    ax_eb.text(1.05, 1.26, f"Control late−early warmup: +{hc_dle:.2f} dB (P = 5.5×10⁻⁷)",
               fontsize=4.45, fontweight="bold", color=GRP_COLORS["Healthy Control"], ha="left", va="top",
               bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    ax_eb.text(7.95, -0.48, f"Depression late−early: {dp_dle:+.2f} dB (NS, flat/fatigue)",
               fontsize=4.45, fontweight="bold", color=GRP_COLORS["Depression"], ha="right", va="bottom",
               bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    ax_eb.set_xlim(0.75, 8.25)
    ax_eb.set_ylim(-0.56, 1.34)
    ax_eb.set_xticks(xs)
    ax_eb.set_xticklabels([f"Clip {i}" for i in xs], fontsize=4.8, color="#1E293B")
    ax_eb.set_ylabel("Δ Vocal dyn. vs Clip 1 (dB)", fontsize=4.85, labelpad=2.5)
    ax_eb.set_xlabel("Chronological reading progression (start → end of session)", fontsize=5.0, labelpad=2.5)
    ax_eb.set_title("Within-Session Vocal Warmup vs. Reading-Induced Fatigue",
                    fontsize=5.1, fontweight="bold", color="#1E293B", pad=3.5)
    ax_eb.tick_params(axis="both", labelsize=4.7, length=2.4, width=0.55)

    cv.save("fig4_full")


if __name__ == "__main__":
    main()
