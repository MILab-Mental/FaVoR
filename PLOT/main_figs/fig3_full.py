"""Fig. 3 (Full) - 5 Emotion + 3 Clinical Outcomes (16 models, unified Y-axis), 3x6 t-SNE & Clinical ROC."""
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Rectangle

import common as C
import schematics as S

PANEL_B = [("RAVDESS", "RAVDESS-emotion"), ("CREMA-D", "CREMA-D-emotion"),
           ("MER2023", "MER2023-emotion"), ("EmotionTalk", "EmotionTalk-emotion"),
           ("IEMOCAP", "IEMOCAP-emotion")]
PANEL_C = [("Clinician Overall", "RESULT-total"), ("Clinician Depr.", "RESULT-Depression"),
           ("Clinician Anx.", "RESULT-Anxiety")]

TSNE_TASK = "RESULT-total"
TSNE_CLASS_STYLE = C.TSNE_CLASS_STYLE

# Strict 3-row modality-aligned 3 x 6 = 18-model t-SNE lineup (Option 2 order-preserving subsequence):
# Row 1: 6 Audio  (5 Direct ascending + 1 DA)
# Row 2: 6 Video  (5 Direct ascending + 1 DA)
# Row 3: 3 AV (2 Direct ascending + 1 DA) + 3 FaVoR (V, A, VA)
TSNE_MODELS_18 = [
    "Whisper", "AudioMAE", "WavLM", "HuBERT", "Emotion2Vec", "WavJEPA (Domain Adaption)",
    "VideoMAE", "MAE-DFER", "DINOv3", "V-JEPA 2.1", "V-JEPA 2", "MaskFeat (Domain Adaption)",
    "CAV-MAE Scale++", "AV-HuBERT", "CAV-MAE Scale++ (Domain Adaption)",
    "FaVoR (V)", "FaVoR (A)", "FaVoR (VA)",
]

_MODEL_TO_FEAT_PATH = {
    "AudioMAE": "OUTPUT/baselines/finetune/audiomae-base/direct/mental/{task}/features.npy",
    "WavLM": "OUTPUT/baselines/finetune/wavlm-large/direct/mental/{task}/features.npy",
    "HuBERT": "OUTPUT/baselines/finetune/hubert-large-ll60k/direct/mental/{task}/features.npy",
    "Whisper": "OUTPUT/baselines/finetune/whisper-large-v3/direct/mental/{task}/features.npy",
    "Emotion2Vec": "OUTPUT/baselines/finetune/emotion2vec-plus-large/direct/mental/{task}/features.npy",
    "WavJEPA (Domain Adaption)": "OUTPUT/baselines/finetune/wavjepa-base/continued-pretrained/mental/{task}/features.npy",
    "DINOv3": "OUTPUT/baselines/finetune/dinov3-vit-large-patch16/direct/mental/{task}/features.npy",
    "VideoMAE": "OUTPUT/baselines/finetune/videomae-vit-large-patch16/direct/mental/{task}/features.npy",
    "MAE-DFER": "OUTPUT/baselines/finetune/mae-dfer-lgi-former/direct/mental/{task}/features.npy",
    "V-JEPA 2": "OUTPUT/baselines/finetune/vjepa2-vit-large/direct/mental/{task}/features.npy",
    "V-JEPA 2.1": "OUTPUT/baselines/finetune/vjepa2-1-vit-large-patch16-384/direct/mental/{task}/features.npy",
    "MaskFeat (Domain Adaption)": "OUTPUT/baselines/finetune/maskfeat-mvit-large/continued-pretrained/mental/{task}/features.npy",
    "AV-HuBERT": "OUTPUT/baselines/finetune/av-hubert-large/direct/mental/{task}/features.npy",
    "AVSiam": "OUTPUT/baselines/finetune/avsiam-base-plus/direct/mental/{task}/features.npy",
    "CAV-MAE Scale++": "OUTPUT/baselines/finetune/cav-mae-scale-plus-plus/direct/mental/{task}/features.npy",
    "CAV-MAE Scale++ (Domain Adaption)": "OUTPUT/baselines/finetune/cav-mae-scale-plus-plus/continued-pretrained/mental/{task}/features.npy",
    "FaVoR (V)": "OUTPUT/favors/finetune_v/mental/{task}/instance-sentences8/features.npy",
    "FaVoR (A)": "OUTPUT/favors/finetune_a/mental/{task}/jepa-2to6s-instance8-attention/features.npy",
    "FaVoR (VA)": "OUTPUT/favors/p2_eval/v2_30k/{task}/features.npy",
}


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
        # L2-normalize features before t-SNE for consistent angular geometry across backbones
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


def draw_panel_d_tsne(cv):
    """Strict 3-row modality-aligned 3 x 6 clinical t-SNE grid (Row 1 Audio, Row 2 Video, Row 3 AV + FaVoR)."""
    tsne_data = _load_or_compute_tsne(TSNE_MODELS_18, TSNE_TASK)
    col_w, gap_x = 308, 22
    row_h, gap_y = 186, 40
    x_left = 74
    n_ref = next((v["n"] for v in tsne_data.values()), 393)

    # Subtle vertical row modality labels on far left (Audio / Video / AV & FaVoR)
    row_tags = [
        (0, "Audio", C.UNI["aqua_deep"]),
        (1, "Video", C.UNI["peach_deep"]),
        (2, "AV & FaVoR", C.UNI["rose_deep"]),
    ]
    for r_idx, r_lbl, r_col in row_tags:
        ry_mid = 1068 + r_idx * (row_h + gap_y) + row_h / 2
        cv.text(32, ry_mid, r_lbl, rotation=90, fontsize=5.4, weight="bold", color=r_col)

    for i, m in enumerate(TSNE_MODELS_18):
        r, c = divmod(i, 6)
        x0 = x_left + c * (col_w + gap_x)
        y0 = 1068 + r * (row_h + gap_y)
        is_fav = m.startswith("FaVoR")
        cv.text(x0 + col_w / 2, y0 - 13, C.short(m, C.FULL_ALIAS), fontsize=5.5,
                weight="bold" if is_fav else "normal",
                color=C.UNI["coral_deep"] if m == C.FAVOR else C.UNI["ink"])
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
            ax.scatter(xs[mask], ys[mask], s=4.8, c=col, alpha=0.80, edgecolors="none", rasterized=True, zorder=2 + cls_id)
        pad_x = max(1e-3, (xs.max() - xs.min()) * 0.08)
        pad_y = max(1e-3, (ys.max() - ys.min()) * 0.10)
        ax.set(xlim=(xs.min() - pad_x, xs.max() + pad_x), ylim=(ys.min() - pad_y, ys.max() + pad_y))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(C.UNI["coral_deep"] if m == C.FAVOR else "#CCCCCC")
            sp.set_linestyle("-" if m == C.FAVOR else "--")
            sp.set_linewidth(0.80 if m == C.FAVOR else 0.55)
        ax.set_facecolor("white")
        ax.text(0.97, 0.94, f"Sil={entry['sil']:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=4.3, color="#222222",
                bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.82))

    # Compact single-line footer directly below Row 3: title + 2 class dots only
    fy = 1068 + 2 * (row_h + gap_y) + row_h + 34
    cv.text(650, fy, f"Clinical embedding t-SNE — Clinician Overall Disorder (n = {n_ref})",
            ha="center", fontsize=5.7, weight="bold", color=C.UNI["ink"])
    for idx, (cls_id, (lbl, col)) in enumerate(TSNE_CLASS_STYLE.items()):
        sx = 1135 + idx * 275
        cv.px.add_patch(Circle((sx, fy), 8.2, fc=col, ec=C.darken(col, 0.72), lw=0.6, zorder=3))
        cv.text(sx + 16, fy, lbl, ha="left", fontsize=5.4, color=C.UNI["ink"])


def grouped_bars(cv, rect, hdr_y, tasks, ylim, ylabel=True):
    """Grouped bar panel with MARS gray ↑gain header strip (vs V-JEPA 2) & dashed separators."""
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
        gain = vals[-1] - C.value("V-JEPA 2", task, C.ACC)
        arrow = "↑" if gain >= 0 else "↓"
        cv.text((cx0 + cx1) / 2, (hdr_y + y0) / 2, f"{arrow}{abs(gain):.2f}",
                fontsize=6.2, color="#1A1A1A", zorder=3)

    ax.set(xlim=(-0.5 - gap / 2, n_t * stride - 0.5 - gap / 2), xticks=centers)
    ax.set_xticklabels([f"{lbl}\n($n$ = {n_test[t]:,})" for lbl, t in tasks], fontsize=5.8)
    ax.tick_params(axis="x", length=0, pad=3.5)
    ax.tick_params(axis="y", labelsize=5.7)
    C.style_yaxis(ax, lo, hi, step, spines=())
    if ylabel:
        ax.set_ylabel("ACC (%)", fontsize=6.4, labelpad=3.5)


def main():
    # Compact single-page aspect (2064 x 2495, H/W = 1.21) so full width fits 1 A4 page with caption
    cv = C.Canvas(2064, 2495, width_mm=180)
    for ch, x, y in [("a", 2, 4), ("b", 2, 365), ("c", 1272, 365), ("d", 2, 1025), ("e", 2, 1808)]:
        cv.label(ch, x, y)

    # a: clean Audio-Visual Fusion & Task Heads schematic
    S.draw_fig3_panel_a(cv)

    # b (5 emotion) & c (3 clinical outcomes): UNIFIED 40-100% step-10 Y-axis across both panels!
    grouped_bars(cv, (98, 432, 1245, 868), 390, PANEL_B, (40, 100, 10), ylabel=True)
    grouped_bars(cv, (1358, 432, 2050, 868), 390, PANEL_C, (40, 100, 10), ylabel=True)

    # 2 x 8 shared legend + compact single-line modality hatch key spanning full width
    C.centered_legend(cv, 1045, 944, C.MODELS_FULL, [8, 8], hollow=False, size=5.1, dy=30,
                      handlelength=1.05, handleheight=1.05, columnspacing=1.25, handletextpad=0.38,
                      palette=C.FULL_COLOR, alias=C.FULL_ALIAS, hatch_by_modality=True)
    C.modality_hatch_key(cv, 1045, 1004, size=4.8)

    # d: 3 x 6 REAL clinical t-SNE grid (13 baselines plotted + 3 FaVoR slots auto-filled once best.pt arrives)
    draw_panel_d_tsne(cv)

    # e: 3 REAL clinical binary screening ROC curves with AUC [95% CI] legends (MARS Fig. 3e style)
    roc_boxes = [(108, 1842, 650, 2368, "RESULT-Depression", "Clinician Depression"),
                 (814, 1842, 1357, 2368, "RESULT-Anxiety", "Clinician Anxiety"),
                 (1501, 1842, 2043, 2368, "DSM-SuicidalIdeation", "DSM-5 Suicidal Ideation")]
    for x0, y0, x1, y1, task_id, title in roc_boxes:
        ax_r = cv.ax(x0, y0, x1, y1)
        C.draw_roc_panel(ax_r, task_id, C.MODELS_FULL, palette=C.FULL_COLOR, alias=C.FULL_ALIAS)
        cv.text((x0 + x1) / 2, y1 + 88, title, fontsize=6.0)

    cv.save("fig3_full")


if __name__ == "__main__":
    main()
