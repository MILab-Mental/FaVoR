"""Fig. 2 (Full) - a/b clinical MIL & real de-identified saliency cases, c/d radars, e/f/g scatters, h 3x5 bars."""
import json
from pathlib import Path
import numpy as np
import common as C
from fig4_full import ATTN_CMAP, GRP_COLORS, draw_face68_wireframe
import schematics as S

INTERP_DIR = Path(__file__).resolve().parents[2] / "OUTPUT/interpretability"

# Panel c: ALL 13 clinical Mental Core tasks in canonical clinical-tier order (AUC-ROC %)
# Comprehensive diagnosis (4) -> Broad & high-risk screening (3) -> Dual-verified DSM x SCL syndromes (6)
MENTAL_13 = [
    ("Clin. Overall", "RESULT-total"),
    ("Clin. Depr.", "RESULT-Depression"),
    ("Clin. Anx.", "RESULT-Anxiety"),
    ("MINI", "MINI"),
    ("SCL-90 Global", "SCL-Overall"),
    ("DSM-5 Suicidal", "DSM-SuicidalIdeation"),
    ("DSM-5 Sleep", "DSM-SleepProblems"),
    ("Dual Depr.", "DSMxSCL-Depression"),
    ("Dual Anx.", "DSMxSCL-Anxiety"),
    ("Dual Somatic", "DSMxSCL-SomaticSymptoms"),
    ("Dual OCD", "DSMxSCL-ObsessiveCompulsive"),
    ("Dual Anger", "DSMxSCL-AngerHostility"),
    ("Dual Interp.", "DSMxSCL-PersonalityInterpersonal"),
]

# Panel d: ALL 15 Public AV tasks grouped by task type (contiguous Classification -> Open-Set -> Regression sectors!)
ORD_15 = [
    ("RAVDESS emo", "RAVDESS-emotion"),
    ("CREMA-D emo", "CREMA-D-emotion"),
    ("MER23 emo", "MER2023-emotion"),
    ("MER24 emo", "MER242526-emotion"),
    ("EmoTalk", "EmotionTalk-emotion"),
    ("IEMOCAP emo", "IEMOCAP-emotion"),
    ("RAVDESS int", "RAVDESS-intensity"),
    ("MER24\nopen", "MER242526-26openset"),
    ("CREMA-D\nint*", "CREMA-D-intensity"),
    ("MER23 int*", "MER2023-pos-intensity"),
    ("MER24 int*", "MER242526-pos-intensity"),
    ("IEMOCAP val*", "IEMOCAP-valence"),
    ("IEMOCAP act*", "IEMOCAP-activation"),
    ("IEMOCAP dom*", "IEMOCAP-dominance"),
    ("AVEC14 PHQ*", "AVEC2014-PHQ"),
]

BAR_LABELS = {
    "DSM-SuicidalIdeation": "DSM-5 Suicidal",
    "DSM-SleepProblems": "DSM-5 Sleep",
    "SCL-Overall": "SCL-90 Global",
    "DSMxSCL-Depression": "DSM×SCL Depr.",
    "DSMxSCL-Anxiety": "DSM×SCL Anx.",
    "DSMxSCL-SomaticSymptoms": "DSM×SCL Somatic",
    "DSMxSCL-ObsessiveCompulsive": "DSM×SCL OCD",
    "DSMxSCL-AngerHostility": "DSM×SCL Anger",
    "DSMxSCL-PersonalityInterpersonal": "DSM×SCL Interp.",
    "MINI": "MINI Suicidality",
    "RESULT-total": "Clinician Overall",
    "RESULT-Depression": "Clinician Depr.",
    "RESULT-Anxiety": "Clinician Anx.",
}

COL_X = [(48, 416), (486, 854), (924, 1292), (1362, 1730), (1798, 2164)]
ROW_Y = [(1758, 1966), (2024, 2232), (2290, 2498)]


def _ord_metric(model: str, task: str) -> float:
    kind = C.TASKS[task]["task_type"]
    if kind == "regression":
        return C.value(model, task, C.MAE)
    if kind == "multi_label_classification":
        return C.value(model, task, C.F1)
    return C.value(model, task, C.ACC)


def _draw_panel_b_saliency(cv):
    """2x4 real RAVDESS expressive faces + live FaVoR-VA 4-query spatial attention showing consistent
    anatomical disentanglement across expressions, with crisp title & non-overlapping labels."""
    demo = np.load(INTERP_DIR / "open_demo_assets.npz", allow_pickle=False)
    summary = json.loads((INTERP_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    qc = summary["cohort_qc"]
    reg = summary["spatial_attention"]["Overall Disorder"]["regional_mass"]

    # Title aligned vertically with Panel a's title (y=40)
    cv.text(1524, 34, "Anatomical Disentanglement of FaVoR-VA Spatial Queries Across Expressions",
            fontsize=6.0, weight="bold", color="#1A1A1A", zorder=3)

    # 2 rows x 4 columns of crisp square photos (x: 906..1826, y: 54..368) + dark legend card (x: 1840..2146)
    cell = 152
    gap = 8
    x_start = 906
    y_top, y_bot = 54, 54 + cell + gap

    # Sleek right-side anatomical specialization legend
    lx0, ly0, lx1, ly1 = x_start + 4 * cell + 3 * gap + 14, y_top, 2146, y_bot + cell
    cv.px.add_patch(
        C.Rectangle((lx0, ly0), lx1 - lx0, ly1 - ly0, fc="#4D545A", ec="none", zorder=1)
    )
    leg_items = [
        (C.C1, f"Q1 Brow / upper ({reg['Q1']['upper']*100:.0f}%)"),
        (C.C0, f"Q2 Eyes / mid-face ({reg['Q2']['center']*100:.0f}%)"),
        (C.C3, f"Q3 Mouth / lower ({reg['Q3']['lower']*100:.0f}%)"),
        (C.C2, f"Q4 Head posture ({reg['Q4']['border']*100:.0f}%)"),
    ]
    cv.px.text(lx0 + 18, ly0 + 26, "Query specialization", fontsize=5.0, fontweight="bold",
               color="white", ha="left", va="center", zorder=3)
    for k, (col, txt) in enumerate(leg_items):
        ry = ly0 + 62 + k * 42
        cv.px.add_patch(C.Rectangle((lx0 + 18, ry - 10), 20, 20, fc=col, ec="none", zorder=3))
        cv.px.text(lx0 + 48, ry, txt, fontsize=4.45, color="#F2F2F2", ha="left", va="center", zorder=3)
    cv.px.plot([lx0 + 18, lx1 - 18], [ly0 + 226, ly0 + 226], color="#8A9298", lw=0.5, zorder=3)
    cv.px.text(lx0 + 18, ly0 + 248, f"Mean query overlap: {qc['spatial_query_mean_offdiag_sq']:.3f}",
               fontsize=4.3, color="#E8ECEF", ha="left", va="center", zorder=3)
    cv.px.text(lx0 + 18, ly0 + 272, f"Zero-shot geometry r: {qc['face_geom_pred_r_mean']:.2f}",
               fontsize=4.3, color="#E8ECEF", ha="left", va="center", zorder=3)
    cv.px.text(lx0 + 18, ly0 + 296, "Open examples: RAVDESS",
               fontsize=4.15, style="italic", color="#CBD2D8", ha="left", va="center", zorder=3)

    # 4 real RAVDESS clips (Happy, Sad, Angry, Fearful)
    for i in range(4):
        name = str(demo["names"][i])
        img = demo["peak_frames"][i]
        sp = demo["attn_4x7x7"][i]
        x0 = x_start + i * (cell + gap)

        # Row 1: Raw expressive face
        ax_top = cv.ax(x0, y_top, x0 + cell, y_top + cell)
        ax_top.imshow(img)
        ax_top.axis("off")
        if i == 0:
            ax_top.text(0.05, 0.06, "Raw face", transform=ax_top.transAxes, fontsize=4.55,
                        color="white", fontweight="bold", ha="left", va="bottom",
                        bbox=dict(boxstyle="square,pad=0.14", fc="#222222", ec="none", alpha=0.68))

        # Row 2: Live FaVoR-VA 4-query spatial attention blended onto real face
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
            ax_bot.text(0.05, 0.06, "4-query attn.", transform=ax_bot.transAxes, fontsize=4.55,
                        color="white", fontweight="bold", ha="left", va="bottom",
                        bbox=dict(boxstyle="square,pad=0.14", fc="#222222", ec="none", alpha=0.68))
        # Clean non-overlapping expression label centered cleanly below each column
        cv.text(x0 + cell / 2, y_bot + cell + 18, name, fontsize=5.3, weight="normal", color="#1A1A1A")


def main():
    cv = C.Canvas(2166, 2635, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 862, 4), ("c", 2, 418), ("d", 1092, 418),
                     ("e", 2, 1180), ("f", 726, 1180), ("g", 1450, 1180), ("h", 2, 1712)]:
        cv.label(ch, x, y)

    # Row 1 (a, b): MARS-style MIL workflow & real 4-case de-identified clinical saliency
    S.draw_fig2_panel_a(cv)
    _draw_panel_b_saliency(cv)

    # Row 2 (c, d): 50/50 split — 13 Mental Core radar (AUC %) & 15 Emotion/Ordinary radar
    cv.text(542, 434, "Mental-health core tasks (13 tasks, AUC %)", fontsize=6.4, weight="bold")
    ax_c = cv.ax(70, 452, 1015, 1075)
    series_c = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    C.radar(ax_c, [lbl for lbl, _ in MENTAL_13], series_c, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt="{:.1f}", tick_size=3.8, label_size=4.9,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR)

    cv.text(1624, 434, "Public affective & mental health benchmarks (15 tasks; *MAE inverted)", fontsize=6.1, weight="bold")
    ax_d = cv.ax(1151, 452, 2096, 1075)
    series_d = {m: [_ord_metric(m, t) for _, t in ORD_15] for m in C.MODELS_FULL}
    inv_d = [C.TASKS[t]["task_type"] == "regression" for _, t in ORD_15]
    fmts_d = [("{:.2f}" if t != "AVEC2014-PHQ" else "{:.1f}") if is_reg else "{:.1f}"
              for (_, t), is_reg in zip(ORD_15, inv_d)]
    C.radar(ax_d, [lbl for lbl, _ in ORD_15], series_d, n_rings=6, r0=0.0,
            label_pad=1.22, tick_fmt=fmts_d, tick_size=3.7, label_size=4.7,
            fill_alpha=0.0, lw=0.80, shade=True, palette=C.FULL_COLOR, invert=inv_d)

    # Shared full-width 2 x 8 hollow legend under c & d
    C.centered_legend(cv, 1088, 1110, C.MODELS_FULL, [8, 8], hollow=True, size=5.2, dy=33,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS)

    # Row 3 (e, f, g): 3-column MARS Fig. 2c-style per-task scatter distributions (13 + 8 + 7 = 28 core tasks!)
    from scipy.stats import wilcoxon
    base_models = [m for m in C.MODELS_FULL if not m.startswith("FaVoR")]

    def _wilcoxon_vs_best(score_map):
        best_b = max(base_models, key=lambda m: float(np.nanmean(score_map[m])))
        try:
            return float(wilcoxon(score_map["FaVoR (VA)"], score_map[best_b]).pvalue)
        except Exception:
            return float("nan")

    # e: Clinical mental health (13 tasks, AUC %)
    ax_e = cv.ax(84, 1218, 698, 1568)
    scores_e = {m: [C.value(m, t, C.AUC) * 100 for _, t in MENTAL_13] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_e, C.MODELS_FULL, scores_e,
                         "Clinical mental health (13 tasks, AUC %)", "AUC (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_e),
                         compact=True, ylim=(60.0, 104.0, 10.0))

    # f: Affective classification (8 tasks: 7 single-label + MER242526-26openset multi-label, Macro-F1 %)
    ax_f = cv.ax(816, 1218, 1428, 1568)
    emo_cls8 = [t for _, t in ORD_15 if C.TASKS[t]["task_type"] in ("classification", "multi_label_classification")]
    scores_f = {m: [C.value(m, t, C.F1) for t in emo_cls8] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_f, C.MODELS_FULL, scores_f,
                         f"Affective classification ({len(emo_cls8)} tasks, Macro-F1 %)", "Macro-F1 (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_f),
                         compact=True, ylim=(0.0, 110.0, 20.0))

    # g: Affective & mental regression (7 tasks: 6 affective intensity/V-A-D + AVEC2014-PHQ, R² %)
    ax_g = cv.ax(1544, 1218, 2148, 1568)
    reg7 = [t for _, t in ORD_15 if C.TASKS[t]["task_type"] == "regression"]
    scores_g = {m: [C.value(m, t, C.R2) * 100 for t in reg7] for m in C.MODELS_FULL}
    C.draw_scatter_panel(ax_g, C.MODELS_FULL, scores_g,
                         f"Affective regression ({len(reg7)} tasks, R² %)", "R² (%)",
                         palette=C.FULL_COLOR, alias=C.FULL_ALIAS, p_val=_wilcoxon_vs_best(scores_g),
                         compact=True, ylim=(-40.0, 100.0, 20.0))

    # Row 4 (h): 3 x 5 = 13 Mental Core tasks (ACC % + real 95% CI + paired P bracket) + Core Mean ACC + F1
    n_test = C.test_sizes()
    panels = [(t, f"{BAR_LABELS[t]} ($n$ = {n_test[t]:,})", [C.value(m, t, C.ACC) for m in C.MODELS_FULL])
              for t in C.CORE] + [
        (None, "Mental Core Mean (ACC, 13 tasks)", [C.group_mean(m, C.CORE, C.ACC) for m in C.MODELS_FULL]),
        (None, "Mental Core Mean (F1, 13 tasks)",  [C.group_mean(m, C.CORE, C.F1) for m in C.MODELS_FULL]),
    ]
    for idx, (task_id, xlabel, vals) in enumerate(panels):
        r, c = divmod(idx, 5)
        x0, x1 = COL_X[c]
        y0, y1 = ROW_Y[r]
        ax = cv.ax(x0, y0, x1, y1)
        yerr = C.boot_yerr(C.MODELS_FULL, task_id, "accuracy", scale=100.0) if task_id else None
        lo, hi, _ = C.bars(ax, C.MODELS_FULL, vals, fmt="{:.2f}", ec="auto", lw=0.35, size=3.65,
                           palette=C.FULL_COLOR, yerr=yerr, hatch_by_modality=True)
        if task_id:
            base_idx = [i for i, m in enumerate(C.MODELS_FULL) if not m.startswith("FaVoR") and np.isfinite(vals[i])]
            if base_idx:
                best_i = max(base_idx, key=lambda i: vals[i])
                _, _, _, pv = C.boot_metric(C.MODELS_FULL[best_i], task_id, "accuracy", scale=100.0)
                if np.isfinite(pv) and pv < 0.05:
                    top_b = vals[best_i] + (yerr[1][best_i] if yerr is not None and np.isfinite(yerr[1][best_i]) else 0)
                    top_f = vals[-1] + (yerr[1][-1] if yerr is not None and np.isfinite(yerr[1][-1]) else 0)
                    by = min(hi - (hi - lo) * 0.09, max(top_b, top_f) + (hi - lo) * 0.05)
                    C.sig_bracket(ax, best_i, len(C.MODELS_FULL) - 1, by, (hi - lo) * 0.025, pv, fontsize=4.3)
        ax.tick_params(axis="y", labelsize=5.2)
        ax.set_xlabel(xlabel, fontsize=5.6, labelpad=2.5)

    # Bottom 2 x 8 filled legend + compact single-line modality hatch key under h
    C.centered_legend(cv, 1088, 2552, C.MODELS_FULL, [8, 8], hollow=False, size=5.1, dy=30,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.2, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS, hatch_by_modality=True)
    C.modality_hatch_key(cv, 1088, 2612, size=4.8)
    cv.save("fig2_full")


if __name__ == "__main__":
    main()
