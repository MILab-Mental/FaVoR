"""Fig. 3 (Full) - a 35-model cross-domain composite, b/c 5 Emotion + 3 Clinical bars, d 3x6 t-SNE, e Clinical ROC."""
import json
from pathlib import Path

import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Circle, Rectangle

import common as C

PANEL_B = [("RAVDESS", "RAVDESS-emotion"), ("CREMA-D", "CREMA-D-emotion"),
           ("MER2023", "MER2023-emotion"), ("EmotionTalk", "EmotionTalk-emotion"),
           ("IEMOCAP", "IEMOCAP-emotion")]
PANEL_C = [("Clinician Overall", "RESULT-total"), ("Clinician Depr.", "RESULT-Depression"),
           ("Clinician Anx.", "RESULT-Anxiety")]

EMOTION_CLS = [t for t, m in C.TASKS.items()
               if m["dataset"].startswith("2_") and "v" in m["modalities"].split("|")
               and m["task_type"] == "classification"]
SEGMENTS = [("MH-ACC", C.CORE, C.ACC, 1), ("MH-F1", C.CORE, C.F1, 1),
            ("MH-AUC", C.CORE, C.AUC, 100), ("Emo-ACC", EMOTION_CLS, C.ACC, 1),
            ("Emo-F1", EMOTION_CLS, C.F1, 1), ("Emo-AUC", EMOTION_CLS, C.AUC, 100)]
MODELS_35 = list(C.MODELS_35_FULL)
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
    "FaVoR (A)": "FaVoR-A",
    "FaVoR (V)": "FaVoR-V",
    "FaVoR (VA)": "FaVoR-VA",
}

TSNE_TASK = "RESULT-total"
TSNE_CLASS_STYLE = C.TSNE_CLASS_STYLE

TSNE_MODELS_18 = [
    "Whisper", "AudioMAE", "WavLM", "HuBERT", "Emotion2Vec", "WavJEPA (Domain Adaption)",
    "VideoMAE", "MAE-DFER", "DINOv3", "V-JEPA 2.1", "V-JEPA 2", "MaskFeat (Domain Adaption)",
    "CAV-MAE Scale++", "AV-HuBERT", "CAV-MAE Scale++ (Domain Adaption)",
    "FaVoR (V)", "FaVoR (A)", "FaVoR (VA)",
]

_MODEL_TO_FEAT_PATH = {
    "AudioMAE": "OUTPUT/baselines/finetune/audiomae-base/direct/{task}/features.npy",
    "WavLM": "OUTPUT/baselines/finetune/wavlm-large/direct/{task}/features.npy",
    "HuBERT": "OUTPUT/baselines/finetune/hubert-large-ll60k/direct/{task}/features.npy",
    "Whisper": "OUTPUT/baselines/finetune/whisper-large-v3/direct/{task}/features.npy",
    "Emotion2Vec": "OUTPUT/baselines/finetune/emotion2vec-plus-large/direct/{task}/features.npy",
    "WavJEPA (Domain Adaption)": "OUTPUT/baselines/finetune/wavjepa-base/continued-pretrained/{task}/features.npy",
    "DINOv3": "OUTPUT/baselines/finetune/dinov3-vit-large-patch16/direct/{task}/features.npy",
    "VideoMAE": "OUTPUT/baselines/finetune/videomae-vit-large-patch16/direct/{task}/features.npy",
    "MAE-DFER": "OUTPUT/baselines/finetune/mae-dfer-lgi-former/direct/{task}/features.npy",
    "V-JEPA 2": "OUTPUT/baselines/finetune/vjepa2-vit-large/direct/{task}/features.npy",
    "V-JEPA 2.1": "OUTPUT/baselines/finetune/vjepa2-1-vit-large-patch16-384/direct/{task}/features.npy",
    "MaskFeat (Domain Adaption)": "OUTPUT/baselines/finetune/maskfeat-mvit-large/continued-pretrained/{task}/features.npy",
    "AV-HuBERT": "OUTPUT/baselines/finetune/av-hubert-large/direct/{task}/features.npy",
    "AVSiam": "OUTPUT/baselines/finetune/avsiam-base-plus/direct/{task}/features.npy",
    "CAV-MAE Scale++": "OUTPUT/baselines/finetune/cav-mae-scale-plus-plus/direct/{task}/features.npy",
    "CAV-MAE Scale++ (Domain Adaption)": "OUTPUT/baselines/finetune/cav-mae-scale-plus-plus/continued-pretrained/{task}/features.npy",
    "FaVoR (V)": "OUTPUT/favors/finetune/video/v2_bal_bs256_lr5e6_step-10000/{task}/features.npy",
    "FaVoR (A)": "OUTPUT/favors/finetune/audio/formal_3ep_lr5e6/{task}/features.npy",
    "FaVoR (VA)": "OUTPUT/favors/finetune/va/v2_30k/{task}/features.npy",
}


def _swatch_legend(fig_or_ax, items, ncol=6, fontsize=5.6, **kw):
    handles = [Rectangle((0, 0), 1, 1, fc=clr, ec="#333333", lw=0.45) for _, clr in items]
    labels = [lbl for lbl, _ in items]
    return fig_or_ax.legend(
        handles, labels, ncol=ncol, fontsize=fontsize, frameon=False,
        handlelength=1.0, handleheight=1.0, handletextpad=0.45, columnspacing=1.5,
        handler_map={Rectangle: HandlerPatch(patch_func=C._rounded_swatch)}, **kw,
    )


def draw_panel_a_composite35(cv, canvas_h: int):
    """Panel a: 35-model cross-domain 6-dim composite stacked bar chart across full width."""
    ax_x0, ax_y0, ax_x1, ax_y1 = 98, 56, 2050, 456
    ax = cv.ax(ax_x0, ax_y0, ax_x1, ax_y1)
    stack = np.array([[C.group_mean(m, tasks, i) * k / len(SEGMENTS) for _, tasks, i, k in SEGMENTS]
                      for m in MODELS_35])
    lo, hi, step = 0.0, 84.0, 20.0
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
        ax.text(i, base + 1.0, f"{base:.1f}", ha="center", va="bottom",
                fontsize=4.2 if not is_favor else 4.7,
                weight="bold" if is_favor else "normal",
                color=C.UNI["rose_deep"] if is_favor else "#444444", zorder=4)

    for sep in (13.5, 25.5):
        ax.axvline(sep, color="#777777", ls=(0, (3, 3)), lw=0.80, zorder=1)
    for sub_sep in (9.5, 11.5, 12.5, 22.5, 24.5, 29.5, 30.5, 33.5):
        ax.axvline(sub_sep, color="#D4D4D4", ls=":", lw=0.55, zorder=1)

    groups = [
        (0, 13, "Audio (n = 14) · Direct → DA → DA-S → FaVoR", C.UNI["aqua_deep"]),
        (14, 25, "Video (n = 12) · Direct → DA → FaVoR", C.UNI["peach_deep"]),
        (26, 34, "AV (n = 9) · Direct → DA → DA-S → FaVoR", C.UNI["coral_deep"]),
    ]
    n_tot = len(MODELS_35)
    for i0, i1, label, col in groups:
        px0 = ax_x0 + (i0 - 0.1 + 0.6) / (n_tot + 0.2) * (ax_x1 - ax_x0)
        px1 = ax_x0 + (i1 + 0.1 + 0.6) / (n_tot + 0.2) * (ax_x1 - ax_x0)
        cv.text((px0 + px1) / 2, 28, label, fontsize=5.35, weight="bold", color=col, zorder=1)

    ax.set(xlim=(-0.6, n_tot - 0.4), ylim=(lo, hi))
    ax.set_ylabel("Overall score (%)", fontsize=6.2, labelpad=3.5)
    ax.set_yticks(np.arange(0, 81, step))
    ax.tick_params(axis="y", labelsize=5.5, length=3.2, width=0.6)
    ax.tick_params(axis="x", length=3.0, width=0.6)
    labels = [C.short(m, SHORT_35) for m in MODELS_35]
    ax.set_xticks(range(n_tot), labels, rotation=42, ha="right", rotation_mode="anchor", fontsize=5.0)
    for tick, m in zip(ax.get_xticklabels(), MODELS_35):
        if m.startswith("FaVoR"):
            tick.set_fontweight("bold")
            tick.set_color(C.UNI["rose_deep"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    _swatch_legend(
        cv.fig, list(zip([s[0] for s in SEGMENTS], C.STACK_COLORS)),
        ncol=6, fontsize=5.4, loc="center", bbox_to_anchor=(0.52, 1 - 624 / canvas_h),
    )


def _load_or_compute_tsne(models, task: str) -> dict[str, dict]:
    """Compute & cache 2D t-SNE + silhouette score for every model whose features.npy exists."""
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    cache_path = C.CACHE / f"tsne_{task}.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    dirty = False

    for m in models:
        tmpl = _MODEL_TO_FEAT_PATH.get(m)
        if not tmpl:
            continue
        fpath = C.ROOT / tmpl.format(task=task)
        if not fpath.is_file():
            continue
        mtime = fpath.stat().st_mtime_ns
        if m in cache and cache[m].get("mtime") == mtime:
            continue
        payload = np.load(fpath, allow_pickle=True).item()
        X = np.asarray(payload["features"], dtype=np.float32)
        y = np.asarray(payload["labels"], dtype=int).reshape(-1)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X_norm = X / np.clip(norms, 1e-8, None)
        emb = TSNE(n_components=2, perplexity=min(30, max(5, len(X) // 10)),
                   init="pca", learning_rate="auto", random_state=42).fit_transform(X_norm)
        sil = float(silhouette_score(emb, y)) if len(np.unique(y)) > 1 else float("nan")
        cache[m] = dict(
            mtime=mtime,
            x=np.round(emb[:, 0], 3).tolist(),
            y=np.round(emb[:, 1], 3).tolist(),
            labels=y.tolist(),
            sil=round(sil, 3),
            n=int(len(y)),
        )
        dirty = True

    if dirty:
        C.CACHE.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    return cache


def draw_panel_d_tsne(cv, y_top: int):
    """Strict 3-row modality-aligned 3 x 6 clinical t-SNE grid (Row 1 Audio, Row 2 Video, Row 3 AV + FaVoR)."""
    tsne_data = _load_or_compute_tsne(TSNE_MODELS_18, TSNE_TASK)
    col_w, gap_x = 308, 22
    row_h, gap_y = 170, 36
    x_left = 74
    n_ref = next((v["n"] for v in tsne_data.values()), 393)

    row_tags = [
        (0, "Audio", C.UNI["aqua_deep"]),
        (1, "Video", C.UNI["peach_deep"]),
        (2, "AV & FaVoR", C.UNI["rose_deep"]),
    ]
    for r_idx, r_lbl, r_col in row_tags:
        ry_mid = y_top + r_idx * (row_h + gap_y) + row_h / 2
        cv.text(32, ry_mid, r_lbl, rotation=90, fontsize=5.3, weight="bold", color=r_col)

    for i, m in enumerate(TSNE_MODELS_18):
        r, c = divmod(i, 6)
        x0 = x_left + c * (col_w + gap_x)
        y0 = y_top + r * (row_h + gap_y)
        is_fav = m.startswith("FaVoR")
        cv.text(x0 + col_w / 2, y0 - 12, C.short(m, C.FULL_ALIAS), fontsize=5.4,
                weight="bold" if is_fav else "normal",
                color=C.UNI["rose_deep"] if m == C.FAVOR else C.UNI["ink"])
        entry = tsne_data.get(m)
        if entry is None:
            cv.placeholder(x0, y0, x0 + col_w, y0 + row_h, "Clinical t-SNE\n(checkpoint pending)", r=4)
            continue
        ax = cv.ax(x0, y0, x0 + col_w, y0 + row_h)
        xs = np.asarray(entry["x"], dtype=float)
        ys = np.asarray(entry["y"], dtype=float)
        lbls = np.asarray(entry["labels"], dtype=int)
        for cls_id in (0, 1):
            mask = lbls == cls_id
            _, col = TSNE_CLASS_STYLE[cls_id]
            ax.scatter(xs[mask], ys[mask], s=4.6, c=col, alpha=0.80, edgecolors="none", rasterized=True, zorder=2 + cls_id)
        pad_x = max(1e-3, (xs.max() - xs.min()) * 0.08)
        pad_y = max(1e-3, (ys.max() - ys.min()) * 0.10)
        ax.set(xlim=(xs.min() - pad_x, xs.max() + pad_x), ylim=(ys.min() - pad_y, ys.max() + pad_y))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(C.UNI["rose_deep"] if m == C.FAVOR else "#CCCCCC")
            sp.set_linestyle("-" if m == C.FAVOR else "--")
            sp.set_linewidth(0.80 if m == C.FAVOR else 0.55)
        ax.set_facecolor("white")
        ax.text(0.97, 0.94, f"Sil={entry['sil']:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=4.25, color="#222222",
                bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.82))

    fy = y_top + 2 * (row_h + gap_y) + row_h + 30
    cv.text(650, fy, f"Clinical embedding t-SNE — Clinician Overall Disorder (n = {n_ref})",
            ha="center", fontsize=5.6, weight="bold", color=C.UNI["ink"])
    for idx, (cls_id, (lbl, col)) in enumerate(TSNE_CLASS_STYLE.items()):
        sx = 1135 + idx * 275
        cv.px.add_patch(Circle((sx, fy), 8.0, fc=col, ec=C.darken(col, 0.72), lw=0.6, zorder=3))
        cv.text(sx + 16, fy, lbl, ha="left", fontsize=5.3, color=C.UNI["ink"])


def grouped_bars(cv, rect, hdr_y, tasks, ylim, ylabel=True):
    """Grouped bar panel with gray ↑gain header strip (vs V-JEPA 2, full precision) & dashed separators."""
    x0, y0, x1, y1 = rect
    ax = cv.ax(x0, y0, x1, y1)
    n_m, n_t = len(C.MODELS_FULL), len(tasks)
    lo, hi, step = ylim
    gap = 2.0
    stride = n_m + gap
    n_test = C.test_sizes()

    centers = []
    for g, (label, task) in enumerate(tasks):
        xs = g * stride + np.arange(n_m)
        vals = [C.value(m, task, C.ACC) for m in C.MODELS_FULL]
        yerr = C.boot_yerr(C.MODELS_FULL, task, "accuracy", scale=100.0)
        C.bar_values(ax, xs, C.MODELS_FULL, vals, lo, hi, fmt="{:.2f}", width=1.0,
                     size=3.2, ec="auto", lw=0.35, palette=C.FULL_COLOR, yerr=yerr,
                     hatch_by_modality=True)
        C.draw_favor_reflines(ax, C.MODELS_FULL, vals, float(xs[0]) - 0.5, float(xs[-1]) + 0.5,
                              palette=C.FULL_COLOR, lw=0.58, zorder=3.15)
        base_idx = [i for i, m in enumerate(C.MODELS_FULL) if not m.startswith("FaVoR") and np.isfinite(vals[i])]
        if base_idx:
            best_i = max(base_idx, key=lambda i: vals[i])
            _, _, _, pv = C.boot_metric(C.MODELS_FULL[best_i], task, "accuracy", scale=100.0)
            if np.isfinite(pv) and pv < 0.05:
                top_b = vals[best_i] + (yerr[1][best_i] if np.isfinite(yerr[1][best_i]) else 0)
                top_f = vals[-1] + (yerr[1][-1] if np.isfinite(yerr[1][-1]) else 0)
                by = min(hi - (hi - lo) * 0.08, max(top_b, top_f) + (hi - lo) * 0.04)
                C.sig_bracket(ax, xs[best_i], xs[-1], by, (hi - lo) * 0.022, pv, fontsize=4.3)
        centers.append(xs.mean())
        if g > 0:
            ax.axvline(g * stride - 0.5 - gap / 2, color="#888888", ls=(0, (3, 3)), lw=0.6, zorder=1)
        cell_w = (x1 - x0) / n_t
        cx0, cx1 = x0 + g * cell_w, x0 + (g + 1) * cell_w
        cv.px.add_patch(Rectangle((cx0, hdr_y), cell_w, y0 - hdr_y, fc=C.GRAY["light"],
                                  ec="#222222", lw=0.65, zorder=2))
        va_pt = C.boot_metric("FaVoR (VA)", task, "accuracy", scale=100.0)[0]
        vj_pt = C.boot_metric("V-JEPA 2", task, "accuracy", scale=100.0)[0]
        gain = (va_pt - vj_pt) if (np.isfinite(va_pt) and np.isfinite(vj_pt)) else (vals[-1] - C.value("V-JEPA 2", task, C.ACC))
        arrow = "↑" if gain >= 0 else "↓"
        cv.text((cx0 + cx1) / 2, (hdr_y + y0) / 2, f"{arrow}{abs(gain):.2f}",
                fontsize=6.0, color="#1A1A1A", zorder=3)

    ax.set(xlim=(-0.5 - gap / 2, n_t * stride - 0.5 - gap / 2), xticks=centers)
    ax.set_xticklabels([f"{lbl}\n($n$ = {n_test[t]:,})" for lbl, t in tasks], fontsize=5.7)
    ax.tick_params(axis="x", length=0, pad=3.5)
    ax.tick_params(axis="y", labelsize=5.5)
    C.style_yaxis(ax, lo, hi, step, spines=())
    if ylabel:
        ax.set_ylabel("ACC (%)", fontsize=6.2, labelpad=3.5)


def main():
    H = 2636
    cv = C.Canvas(2064, H, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 666), ("c", 1272, 666), ("d", 2, 1296), ("e", 2, 1982)]:
        cv.label(ch, x, y)

    # a: 35-model cross-domain 6-dim overall composite stacked bar chart
    draw_panel_a_composite35(cv, H)

    # b (5 emotion) & c (3 clinical outcomes): unified 40-100% step-10 Y-axis
    grouped_bars(cv, (98, 728, 1245, 1122), 688, PANEL_B, (40, 100, 10), ylabel=True)
    grouped_bars(cv, (1358, 728, 2050, 1122), 688, PANEL_C, (40, 100, 10), ylabel=True)

    # 2 x 8 shared legend + compact modality hatch key
    C.centered_legend(cv, 1045, 1212, C.MODELS_FULL, [8, 8], hollow=False, size=5.0, dy=29,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.25, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS, hatch_by_modality=True)
    C.modality_hatch_key(cv, 1045, 1270, size=4.7)

    # d: 3 x 6 modality-aligned clinical t-SNE grid
    draw_panel_d_tsne(cv, y_top=1332)

    # e: 3 primary clinical screening & high-risk ROC curves
    roc_boxes = [
        (108, 2014, 650, 2512, "RESULT-total", "Clinician Overall Disorder"),
        (814, 2014, 1357, 2512, "SCL-Overall", "SCL-90 Global Distress"),
        (1501, 2014, 2043, 2512, "DSM-SuicidalIdeation", "DSM-5 Suicidal Ideation"),
    ]
    for x0, y0, x1, y1, task_id, title in roc_boxes:
        ax_r = cv.ax(x0, y0, x1, y1)
        C.draw_roc_panel(ax_r, task_id, C.MODELS_FULL, palette=C.FULL_COLOR, alias=C.FULL_ALIAS)
        cv.text((x0 + x1) / 2, y1 + 86, title, fontsize=6.0)

    cv.save("fig3_full")


if __name__ == "__main__":
    main()
