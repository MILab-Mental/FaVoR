"""Fig. 4 (Full) - a: All 35 models cross-domain overall performance; b-e: Reserved behavioral interpretability panels."""
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Rectangle

import common as C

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


def main():
    # Compact single-page A4 aspect (1920 x 2180, H/W = 1.135) combining Panel a (35-model bar) + Panels b-e (interpretability)
    cv = C.Canvas(1920, 2180, width_mm=180)
    cv.label("a", 4, 4)

    # ---------------- Panel a: 35-Model Cross-Domain Stacked Bar ----------------
    ax = cv.ax(102, 62, 1906, 610)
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
    ax.set_xticks(range(n_tot), labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=5.4)
    for tick, m in zip(ax.get_xticklabels(), MODELS_35):
        if m.startswith("FaVoR"):
            tick.set_fontweight("bold")
            tick.set_color("#B83830")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="#222222", lw=0.55) for c in C.STACK_COLORS]
    cv.fig.legend(handles, [s[0] for s in SEGMENTS], ncol=6, loc="center",
                  bbox_to_anchor=(0.52, 1 - 806 / 2180), handlelength=1.1, handleheight=1.1,
                  handletextpad=0.45, columnspacing=1.8, fontsize=6.0,
                  handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)})

    # ---------------- Panels b-e: Reserved Behavioral Interpretability Visuals ----------------
    panels = [
        ("b", 4, 868, 42, 916, 938, 1508,
         "Regional Facial Kinematics & Spatial Query Attention",
         "Upper-face (brow/periorbital) vs. lower-face (mouth) attention maps\n"
         "and 16-dim facial geometry profiles across Depression, Anxiety & Control\n"
         "(visualization placeholder — to be populated from clinical cohort)"),
        ("c", 972, 868, 1004, 916, 1906, 1508,
         "Vocal Prosodic & Pause Dynamics During Standardized Reading",
         "Speech energy modulation, spectral dynamics, articulation cadence,\n"
         "and pause-ratio distributions across psychiatric symptom domains\n"
         "(visualization placeholder — to be populated from clinical cohort)"),
        ("d", 4, 1538, 42, 1586, 938, 2158,
         "Audio-Visual Coupling & Cross-Modal Synchrony",
         "Joint facial-kinematic and vocal-energy phase coupling during\n"
         "Passage 1 (neutral expository) vs. Passage 2 (autobiographical narrative)\n"
         "(visualization placeholder — to be populated from clinical cohort)"),
        ("e", 972, 1538, 1004, 1586, 1906, 2158,
         "Temporal Trajectory & Session-Level MIL Salience",
         "Time-resolved clip attention weights across reading progression,\n"
         "highlighting behavioral shifts and prosodic fatigue in high-risk cases\n"
         "(visualization placeholder — to be populated from clinical cohort)"),
    ]
    for ch, lx, ly, x0, y0, x1, y1, title, body in panels:
        cv.label(ch, lx, ly)
        cv.text((x0 + x1) / 2, y0 - 18, title, fontsize=6.2, weight="bold", color="#222222")
        cv.placeholder(x0, y0, x1, y1, body, r=14)

    cv.save("fig4_full")


if __name__ == "__main__":
    main()
