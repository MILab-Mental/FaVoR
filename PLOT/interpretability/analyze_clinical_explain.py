"""Comprehensive clinical behavioral interpretability analysis for FaVoR-VA (v2_p2_30k).

Reads OUTPUT/interpretability/clinical_explain_v2_30k.npz, joins participant-level
continuous clinical scales from OUTPUT/figs/参考/本地素材/采集表/0922采集数据.xlsx and held-out
FaVoR (VA) risk probabilities from OUTPUT/favors/finetune/va/v2_30k/*/logs/eval_best_predict.csv,
and computes:
  1. Model spatial-query orthogonality & 16-dim FACS fidelity vs 68-pt landmarks.
  2. Group-level effect sizes (Cohen's d with 1000-bootstrap 95% CI, Cliff's delta,
     Mann-Whitney U, Benjamini-Hochberg FDR q) & split-half attribution stability.
  3. Participant-level Spearman correlations between behavioral markers / predicted
     probabilities and continuous clinical scales (SCL-90, DSM-23, MINI 0-33).
  4. Paired Passage 1 (neutral) vs Passage 2 (autobiographical) AV synchrony &
     affective reactivity shifts + cross-passage test-retest reliability (Spearman, ICC).
  5. Chronological 8-clip temporal reading trajectories, early-vs-late fatigue slopes,
     and 5-fold participant-grouped clip-level frozen-embedding risk/salience curves.
  6. Exact feature-level & 4-channel modality-level Shapley attribution (2^4 coalitions).
  7. Four de-identified held-out test-set case studies for Supplementary Fig. A.1.

Outputs:
  OUTPUT/interpretability/analysis_summary.json
  OUTPUT/interpretability/group_effects.csv
  OUTPUT/interpretability/severity_correlations.csv
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NPZ_PATH = ROOT / "OUTPUT/interpretability/clinical_explain_v2_30k.npz"
XLSX_PATH = ROOT / "OUTPUT/figs/参考/本地素材/采集表/0922采集数据.xlsx"
EVAL_DIR = ROOT / "OUTPUT/favors/finetune/va/v2_30k"
OUT_DIR = ROOT / "OUTPUT/interpretability"

SCL_FACTORS = {
    "SCL_Somatization": [1, 4, 12, 27, 40, 42, 48, 49, 52, 53, 56, 58],
    "SCL_Obsessive": [3, 9, 10, 28, 38, 45, 46, 51, 55, 65],
    "SCL_Interpersonal": [6, 21, 34, 36, 37, 41, 61, 69, 73],
    "SCL_Depression": [5, 14, 15, 20, 22, 26, 29, 30, 31, 32, 54, 71, 79],
    "SCL_Anxiety": [2, 17, 23, 33, 39, 57, 72, 78, 80, 86],
    "SCL_Hostility": [11, 24, 63, 67, 74, 81],
}

FEATURE_META = [
    # (key, label, channel)
    ("brow_raise", "Brow elevation", "Facial"),
    ("brow_furrow", "Brow furrow dist.", "Facial"),
    ("ear_mean", "Eye openness (EAR)", "Facial"),
    ("ear_std", "Blink / EAR var.", "Facial"),
    ("mar_mean", "Mouth aperture (MAR)", "Facial"),
    ("mar_std", "Mouth aperture var.", "Facial"),
    ("corner_lift", "Lip-corner lift", "Facial"),
    ("mouth_asym", "Mouth asymmetry", "Facial"),
    ("jaw_drop", "Jaw drop", "Facial"),
    ("yaw_std", "Head yaw excursion", "Facial"),
    ("roll_std", "Head roll var.", "Facial"),
    ("mot_brow_eye", "Upper-face motion", "Facial"),
    ("mot_mouth", "Mouth kinematics", "Facial"),
    ("mot_jaw", "Jaw kinematics", "Facial"),
    ("rgb_mot_full", "Full-face facial motion", "Facial"),
    ("log_rms_mean", "Vocal loudness (log-RMS)", "Vocal"),
    ("log_rms_std", "Loudness modulation", "Vocal"),
    ("vocal_dyn_db", "Vocal dynamic range (dB)", "Vocal"),
    ("delta_e_std", "Energy attack (ΔE)", "Vocal"),
    ("zcr_mean", "Zero-crossing rate", "Vocal"),
    ("centroid_mean", "Spectral brightness", "Vocal"),
    ("flux_mean", "Spectral flux", "Vocal"),
    ("active_speech", "Active speech ratio", "Vocal"),
    ("mean_pause_s", "Mean pause duration (s)", "Vocal"),
    ("pause_rate", "Pause frequency (Hz)", "Vocal"),
    ("clip_dur_s", "Sentence reading dur. (s)", "Vocal"),
    ("av_mar_corr", "Lip-voice synchrony (r)", "AV"),
    ("av_energy_corr", "Face-voice energy corr.", "AV"),
    ("av_token_cos", "Fused V-A token align.", "AV"),
    ("slope_facial_mot", "Late-early facial slope", "Temporal"),
    ("slope_vocal_dyn", "Late-early vocal slope", "Temporal"),
    ("slope_av_sync", "Late-early AV sync slope", "Temporal"),
]


def _col_ref_to_idx(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def load_continuous_scales(xlsx_path: Path) -> dict[str, dict]:
    """Parse 0922采集数据.xlsx without openpyxl and index continuous scores by video stem."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        sst = [
            "".join(t.text or "" for t in si.findall(".//s:t", ns))
            for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("s:si", ns)
        ]
        sh = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_xml = sh.findall(".//s:sheetData/s:row", ns)

    def parse_row(r_el, n_cols=None):
        out = {}
        for c in r_el.findall("s:c", ns):
            ci = _col_ref_to_idx(c.attrib["r"])
            t = c.attrib.get("t", "")
            v = c.find("s:v", ns)
            if v is None:
                val = ""
            elif t == "s":
                val = sst[int(v.text)]
            else:
                val = v.text
            out[ci] = val
        if n_cols is None:
            n_cols = max(out.keys(), default=-1) + 1
        return [out.get(i, "") for i in range(n_cols)]

    headers = parse_row(rows_xml[0])
    n_cols = len(headers)
    col_idx = {h.strip(): i for i, h in enumerate(headers)}

    def get_num(row, name):
        idx = col_idx.get(name)
        if idx is None or idx >= len(row):
            return np.nan
        s = str(row[idx]).strip()
        if s in ("", "-1", "-1.0", "None"):
            return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan

    # Detect whether SCL items are 0-4 or 1-5
    sample_scl = []
    for r_el in rows_xml[1:50]:
        vals = parse_row(r_el, n_cols)
        for i in range(1, 10):
            v = get_num(vals, f"SCL-{i}")
            if np.isfinite(v):
                sample_scl.append(v)
    scl_offset = 1.0 if (sample_scl and min(sample_scl) == 0.0) else 0.0

    by_stem: dict[str, dict] = {}
    by_numid: dict[str, dict] = {}
    for r_el in rows_xml[1:]:
        vals = parse_row(r_el, n_cols)
        case_id = str(vals[col_idx["Case_id"]]).strip()
        v1 = str(vals[col_idx["video1"]]).strip()
        v2 = str(vals[col_idx["video2"]]).strip()
        age = get_num(vals, "info-age")
        gender = str(vals[col_idx["info-gender"]]).strip()
        source = str(vals[col_idx["info-source"]]).strip()

        dsm_vals = [get_num(vals, f"DSM-{i}") for i in range(1, 24)]
        dsm_valid = [x for x in dsm_vals if np.isfinite(x)]
        dsm_total = float(sum(dsm_valid)) if len(dsm_valid) >= 15 else np.nan
        dsm_dep = float(np.nanmean([dsm_vals[0], dsm_vals[1]])) if any(np.isfinite([dsm_vals[0], dsm_vals[1]])) else np.nan
        dsm_anx = float(np.nanmean([dsm_vals[5], dsm_vals[6], dsm_vals[7]])) if any(np.isfinite([dsm_vals[5], dsm_vals[6], dsm_vals[7]])) else np.nan
        dsm_sui = float(dsm_vals[10]) if np.isfinite(dsm_vals[10]) else np.nan
        dsm_slp = float(dsm_vals[13]) if np.isfinite(dsm_vals[13]) else np.nan

        scl_raw = [get_num(vals, f"SCL-{i}") for i in range(1, 91)]
        scl_valid = [x + scl_offset for x in scl_raw if np.isfinite(x)]
        scl_total = float(sum(scl_valid)) if len(scl_valid) >= 60 else np.nan
        scl_fac = {}
        for fname, items in SCL_FACTORS.items():
            iv = [scl_raw[i - 1] + scl_offset for i in items if np.isfinite(scl_raw[i - 1])]
            scl_fac[fname] = float(np.mean(iv)) if len(iv) >= max(3, len(items) // 2) else np.nan

        sds_vals = [get_num(vals, f"SDS-{i}") for i in range(1, 7)]
        if any(np.isfinite(sds_vals)):
            weights = [1, 2, 6, 10, 10, 4]
            mini_score = float(sum((v if np.isfinite(v) else 0.0) * w for v, w in zip(sds_vals, weights)))
        else:
            mini_score = np.nan

        rec = dict(
            case_id=case_id,
            age=age,
            is_female=1.0 if gender == "女" else (0.0 if gender == "男" else np.nan),
            source_xlsx=source,
            SCL_Total=scl_total,
            **scl_fac,
            DSM_Total=dsm_total,
            DSM_Depression=dsm_dep,
            DSM_Anxiety=dsm_anx,
            DSM_Suicidal=dsm_sui,
            DSM_Sleep=dsm_slp,
            MINI_Score=mini_score,
        )
        cid_clean = re.sub(r"\.0$", "", case_id)
        if cid_clean:
            by_numid[cid_clean] = rec
            by_numid[cid_clean.lstrip("0") or "0"] = rec
        for vname in (v1, v2):
            if vname and vname.lower() != "nan":
                stem = Path(vname).stem
                compact = re.sub(r"[-_\s]", "", stem)
                for k in (stem, compact, re.sub(r"^0+(?=\d)", "", compact), re.sub(r"[12]$", "", compact)):
                    by_stem[k] = rec
    return by_stem, by_numid


def _match_scale(session_id: str, by_stem: dict[str, dict], by_numid: dict[str, dict]) -> dict | None:
    stem = Path(session_id).stem
    compact = re.sub(r"[-_\s]", "", stem)
    for cand in (
        stem,
        compact,
        re.sub(r"^0+(?=\d)", "", compact),
        re.sub(r"[12]$", "", compact),
        re.sub(r"^0+(?=\d)", "", re.sub(r"[12]$", "", compact)),
    ):
        if cand in by_stem:
            return by_stem[cand]
    m = re.match(r"^(\d+)", compact)
    if m:
        num = m.group(1)
        if num in by_numid:
            return by_numid[num]
        stripped = num.lstrip("0") or "0"
        if stripped in by_numid:
            return by_numid[stripped]
    return None


def load_eval_probs(task: str) -> dict[str, float]:
    """Load held-out FaVoR (VA) risk probability per (source/stem) from active route."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from PLOT.main_table.specs import MODEL_BY_KEY, TASK_BY_NAME, resolve_prediction

    p = EVAL_DIR / task / "logs" / "eval_best_predict.csv"
    t_spec = TASK_BY_NAME.get(task)
    if t_spec is not None:
        res = resolve_prediction(MODEL_BY_KEY["favor_va"], t_spec)
        if res is not None and res.csv_path.exists():
            p = res.csv_path
    if not p.exists():
        return {}
    out = {}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            pp = Path(r["path"])
            key = f"{pp.parts[-3]}/{pp.stem}" if len(pp.parts) >= 3 else pp.stem
            if "prob_2" in r and r["prob_2"] != "":
                # 3-class MINI: expected severity prob_1 + 2*prob_2 (normalized to [0,1])
                out[key] = 0.5 * float(r["prob_1"]) + float(r["prob_2"])
            elif "prob_1" in r and r["prob_1"] != "":
                out[key] = float(r["prob_1"])
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    q = np.full(n, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(0.0, 1.0)
    out = np.empty(m)
    out[order] = ranked
    q[ok] = out
    return q


def cohen_d_and_ci(x_pos: np.ndarray, x_neg: np.ndarray, rng: np.random.Generator, n_boot: int = 1000):
    x1 = x_pos[np.isfinite(x_pos)]
    x0 = x_neg[np.isfinite(x_neg)]
    n1, n0 = len(x1), len(x0)
    if n1 < 5 or n0 < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    v1, v0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    sp = math.sqrt(max(((n1 - 1) * v1 + (n0 - 1) * v0) / max(n1 + n0 - 2, 1), 1e-12))
    d = float((x1.mean() - x0.mean()) / sp)
    u_stat, p_val = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    cliffs = float(2.0 * u_stat / (n1 * n0) - 1.0)
    idx1 = rng.integers(0, n1, size=(n_boot, n1))
    idx0 = rng.integers(0, n0, size=(n_boot, n0))
    b1 = x1[idx1]
    b0 = x0[idx0]
    bs = np.sqrt(np.maximum(((n1 - 1) * b1.var(axis=1, ddof=1) + (n0 - 1) * b0.var(axis=1, ddof=1)) / max(n1 + n0 - 2, 1), 1e-12))
    bd = (b1.mean(axis=1) - b0.mean(axis=1)) / bs
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return d, float(lo), float(hi), cliffs, float(p_val)


def icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random, single-measure absolute agreement ICC(2,1) between Passage 1 & Passage 2."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return float("nan")
    mat = np.column_stack([x[ok], y[ok]])
    n, k = mat.shape
    grand = mat.mean()
    row_m = mat.mean(axis=1, keepdims=True)
    col_m = mat.mean(axis=0, keepdims=True)
    ss_r = k * np.sum((row_m - grand) ** 2)
    ss_c = n * np.sum((col_m - grand) ** 2)
    ss_e = np.sum((mat - row_m - col_m + grand) ** 2)
    ms_r = ss_r / max(n - 1, 1)
    ms_c = ss_c / max(k - 1, 1)
    ms_e = ss_e / max((n - 1) * (k - 1), 1)
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / denom) if denom > 1e-12 else float("nan")


def masked_session_mean(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over axis=1 (8 clips) respecting boolean mask [N, 8]."""
    m = mask.astype(np.float64)
    while m.ndim < arr.ndim:
        m = m[..., None]
    cnt = m.sum(axis=1)
    num = np.where(m > 0, arr.astype(np.float64), 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / np.where(cnt > 0, cnt, np.nan)
    return out


def masked_slope(arr_n8: np.ndarray, mask_n8: np.ndarray) -> np.ndarray:
    """Late (clips 5..7) minus early (clips 0..2) reading trajectory delta per session."""
    early = masked_session_mean(arr_n8[:, :3], mask_n8[:, :3])
    late = masked_session_mean(arr_n8[:, 5:], mask_n8[:, 5:])
    return late - early


def compute_oof_clip_risk(pooled_n8d: np.ndarray, valid_n8: np.ndarray, labels: np.ndarray, groups: np.ndarray):
    """5-fold participant-grouped L2 logistic probe on frozen 768-d embeddings -> OOF clip risk [N, 8] & MIL salience."""
    n = len(labels)
    sess_emb = masked_session_mean(pooled_n8d.astype(np.float32), valid_n8)
    ok = (labels >= 0) & np.isfinite(sess_emb).all(axis=1)
    # Collapse multi-class (e.g. MINI 0/1/2) to binary high/any risk if >2 classes
    y_bin = (labels > 0).astype(int)
    clip_prob = np.full((n, 8), np.nan, dtype=np.float64)
    clip_logit = np.full((n, 8), np.nan, dtype=np.float64)
    sess_prob = np.full(n, np.nan, dtype=np.float64)

    idx_ok = np.flatnonzero(ok)
    sgkf = StratifiedGroupKFold(n_splits=5)
    for tr, te in sgkf.split(sess_emb[idx_ok], y_bin[idx_ok], groups[idx_ok]):
        tr_i, te_i = idx_ok[tr], idx_ok[te]
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(sess_emb[tr_i])
        clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced")
        clf.fit(x_tr, y_bin[tr_i])
        sess_prob[te_i] = clf.predict_proba(scaler.transform(sess_emb[te_i]))[:, 1]
        # Apply session-trained linear probe to each individual clip in held-out fold
        c_x = pooled_n8d[te_i].astype(np.float32).reshape(-1, pooled_n8d.shape[-1])
        c_scaled = scaler.transform(c_x)
        c_log = clf.decision_function(c_scaled).reshape(-1, 8)
        c_pr = 1.0 / (1.0 + np.exp(-np.clip(c_log, -20, 20)))
        clip_logit[te_i] = np.where(valid_n8[te_i], c_log, np.nan)
        clip_prob[te_i] = np.where(valid_n8[te_i], c_pr, np.nan)

    # Normalized clip salience weights alpha_1..alpha_8 (softmax of |logit - session_mean| + risk excess)
    salience = np.full((n, 8), np.nan, dtype=np.float64)
    for i in idx_ok:
        v = valid_n8[i] & np.isfinite(clip_logit[i])
        if v.sum() < 2:
            continue
        score = clip_logit[i, v]
        # Temperature-scaled softmax emphasizing clips with peak psychiatric evidence
        z = (score - np.nanmax(score)) * 0.75
        w = np.exp(z)
        w = w / w.sum()
        salience[i, v] = w

    oof_auc = float(roc_auc_score(y_bin[idx_ok], sess_prob[idx_ok]))
    return clip_prob, salience, sess_prob, oof_auc


def exact_linear_shap_and_modality_coalitions(df_feat: pd.DataFrame, feat_keys: list[str], y: np.ndarray, groups: np.ndarray):
    """5-fold participant-grouped exact linear SHAP + exact 2^4 modality-channel Shapley AUROC decomposition."""
    ok = (y >= 0) & df_feat[feat_keys].notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(ok)
    X_all = df_feat.loc[idx, feat_keys].to_numpy(dtype=np.float64)
    y_bin = (y[idx] > 0).astype(int)
    g_all = groups[idx]

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_shap = np.zeros_like(X_all)
    oof_prob = np.zeros(len(idx))
    for tr, te in sgkf.split(X_all, y_bin, g_all):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X_all[tr])
        x_te = scaler.transform(X_all[te])
        clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")
        clf.fit(x_tr, y_bin[tr])
        oof_prob[te] = clf.predict_proba(x_te)[:, 1]
        # Exact closed-form Shapley value for standardized linear log-odds: phi_j = w_j * (z_j - E[z_j])
        w = clf.coef_[0]
        oof_shap[te] = x_te * w[None, :]

    auc_full = float(roc_auc_score(y_bin, oof_prob))
    mean_abs_shap = np.abs(oof_shap).mean(axis=0)
    mean_pos_shap = oof_shap[y_bin == 1].mean(axis=0)
    mean_neg_shap = oof_shap[y_bin == 0].mean(axis=0)

    # Exact 2^4 = 16 coalition Shapley values for the 4 behavioral channels (value = 5-fold OOF AUROC - 0.5)
    channel_map = {k: ch for k, _, ch in FEATURE_META}
    channels = ["Facial", "Vocal", "AV", "Temporal"]
    ch_cols = {ch: [i for i, k in enumerate(feat_keys) if channel_map[k] == ch] for ch in channels}

    coal_val = {}
    for mask in range(16):
        cols = []
        for bit, ch in enumerate(channels):
            if mask & (1 << bit):
                cols.extend(ch_cols[ch])
        if not cols:
            coal_val[mask] = 0.0
            continue
        p_oof = np.zeros(len(idx))
        for tr, te in sgkf.split(X_all[:, cols], y_bin, g_all):
            sc = StandardScaler()
            clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")
            clf.fit(sc.fit_transform(X_all[tr][:, cols]), y_bin[tr])
            p_oof[te] = clf.predict_proba(sc.transform(X_all[te][:, cols]))[:, 1]
        coal_val[mask] = float(roc_auc_score(y_bin, p_oof) - 0.5)

    n_ch = len(channels)
    mod_shap = {}
    for bit, ch in enumerate(channels):
        phi = 0.0
        for mask in range(16):
            if mask & (1 << bit):
                continue
            s_size = bin(mask).count("1")
            weight = math.factorial(s_size) * math.factorial(n_ch - s_size - 1) / math.factorial(n_ch)
            phi += weight * (coal_val[mask | (1 << bit)] - coal_val[mask])
        mod_shap[ch] = float(phi)

    return dict(
        n_samples=int(len(idx)),
        oof_auc_behavioral=auc_full,
        feature_shap=[
            dict(
                key=k,
                label=dict((fk, fl) for fk, fl, _ in FEATURE_META)[k],
                channel=channel_map[k],
                mean_abs_shap=float(mean_abs_shap[i]),
                mean_pos_shap=float(mean_pos_shap[i]),
                mean_neg_shap=float(mean_neg_shap[i]),
                direction=float(mean_pos_shap[i] - mean_neg_shap[i]),
            )
            for i, k in enumerate(feat_keys)
        ],
        modality_shap_auc_gain=mod_shap,
        channel_alone_auc={
            ch: float(coal_val[1 << bit] + 0.5) for bit, ch in enumerate(channels)
        },
    )


def main():
    rng = np.random.default_rng(42)
    d = np.load(NPZ_PATH, allow_pickle=False)
    n_sess = len(d["session_ids"])
    task_names = [str(x) for x in d["task_names"]]
    task_idx = {t: i for i, t in enumerate(task_names)}
    clip_valid = d["clip_valid"].astype(bool)
    lmk_valid = d["lmk_valid"].astype(bool)
    both_lmk = clip_valid & lmk_valid

    # --- 1. Model-internal fidelity & spatial orthogonality ---
    sp_all = d["v_spatial_attn"][clip_valid].astype(np.float64)  # [M, 4, 49]
    sp_norm = sp_all / np.maximum(np.linalg.norm(sp_all, axis=-1, keepdims=True), 1e-8)
    gram = np.einsum("mks,mjs->mkj", sp_norm, sp_norm)
    off_mask = ~np.eye(4, dtype=bool)
    ortho_cos = float(gram[:, off_mask].mean())
    ortho_sq = float((gram[:, off_mask] ** 2).mean())

    geom_r = d["face_geom_pred_r"][both_lmk]
    geom_names = [str(x) for x in d["geom16_names"]]
    geom_pred_r_per_dim = {geom_names[i]: float(np.nanmean(geom_r[:, i])) for i in range(16)}

    # --- 2. Build session-level interpretable behavioral feature table ---
    lmk_m = masked_session_mean(d["lmk_geom_mean"], both_lmk)      # [N, 16]
    lmk_s = masked_session_mean(d["lmk_geom_std"], both_lmk)       # [N, 16]
    rgb_m = masked_session_mean(d["face_pixel_motion"], clip_valid) # [N, 4]
    pr_m = masked_session_mean(d["prosody_raw_mean"], clip_valid)  # [N, 6]
    pr_s = masked_session_mean(d["prosody_raw_std"], clip_valid)   # [N, 6]
    pa_m = masked_session_mean(d["pause_stats"], clip_valid)       # [N, 4]
    dur_m = masked_session_mean(d["clip_durations"], clip_valid)   # [N]
    av_mar = masked_session_mean(d["av_mar_corr"], both_lmk)
    av_eng = masked_session_mean(d["av_energy_corr"], clip_valid)
    av_cos = masked_session_mean(d["av_token_cos"], clip_valid)

    # Temporal slopes (late 6-8 minus early 1-3)
    slope_facial = masked_slope(d["face_pixel_motion"][..., 3], clip_valid)
    slope_vocal = masked_slope(d["pause_stats"][..., 3], clip_valid)  # vocal_dyn_range_db
    slope_av = masked_slope(d["av_mar_corr"], both_lmk)

    feat_dict = dict(
        session_id=[str(x) for x in d["session_ids"]],
        source=[str(x) for x in d["sources"]],
        subject_key=[str(x) for x in d["subject_keys"]],
        passage=d["passages"].astype(int),
        n_valid_clips=clip_valid.sum(axis=1).astype(int),
        n_lmk_clips=both_lmk.sum(axis=1).astype(int),
        brow_raise=0.5 * (lmk_m[:, 0] + lmk_m[:, 1]),
        brow_furrow=lmk_m[:, 2],
        ear_mean=0.5 * (lmk_m[:, 3] + lmk_m[:, 4]),
        ear_std=0.5 * (lmk_s[:, 3] + lmk_s[:, 4]),
        mar_mean=lmk_m[:, 5],
        mar_std=lmk_s[:, 5],
        corner_lift=lmk_m[:, 7],
        mouth_asym=np.abs(lmk_m[:, 8]),
        jaw_drop=lmk_m[:, 9],
        yaw_std=lmk_s[:, 10],
        roll_std=lmk_s[:, 11],
        mot_brow_eye=lmk_m[:, 12],
        mot_mouth=lmk_m[:, 14],
        mot_jaw=lmk_m[:, 15],
        rgb_mot_full=rgb_m[:, 3],
        log_rms_mean=pr_m[:, 0],
        log_rms_std=pr_s[:, 0],
        vocal_dyn_db=pa_m[:, 3],
        delta_e_std=pr_s[:, 1],
        zcr_mean=pr_m[:, 2],
        centroid_mean=pr_m[:, 3],
        flux_mean=pr_m[:, 4],
        active_speech=pa_m[:, 0],
        mean_pause_s=pa_m[:, 1],
        pause_rate=pa_m[:, 2],
        clip_dur_s=dur_m,
        av_mar_corr=av_mar,
        av_energy_corr=av_eng,
        av_token_cos=av_cos,
        slope_facial_mot=slope_facial,
        slope_vocal_dyn=slope_vocal,
        slope_av_sync=slope_av,
    )
    df = pd.DataFrame(feat_dict)
    for t in task_names:
        df[f"lbl_{t}"] = d["labels_mat"][:, task_idx[t]]
        df[f"spl_{t}"] = d["splits_mat"][:, task_idx[t]]

    # Join continuous scales from 0922采集数据.xlsx
    by_stem, by_numid = load_continuous_scales(XLSX_PATH)
    scale_cols = [
        "age", "is_female", "SCL_Total", "SCL_Depression", "SCL_Anxiety",
        "SCL_Somatization", "SCL_Obsessive", "SCL_Interpersonal", "SCL_Hostility",
        "DSM_Total", "DSM_Depression", "DSM_Anxiety", "DSM_Suicidal", "DSM_Sleep", "MINI_Score",
    ]
    matched = 0
    scale_rows = {c: np.full(n_sess, np.nan) for c in scale_cols}
    case_ids = []
    for i, sid in enumerate(df["session_id"]):
        rec = _match_scale(sid, by_stem, by_numid)
        if rec is not None:
            matched += 1
            case_ids.append(rec["case_id"])
            for c in scale_cols:
                scale_rows[c][i] = rec[c]
        else:
            case_ids.append(df["subject_key"].iloc[i])
    df["case_id"] = case_ids
    for c in scale_cols:
        df[c] = scale_rows[c]

    # Join FaVoR (VA) v2_p2_30k held-out test probabilities
    prob_tasks = ["RESULT-total", "RESULT-Depression", "RESULT-Anxiety", "DSMxSCL-Depression", "DSMxSCL-Anxiety", "DSM-SuicidalIdeation", "MINI", "SCL-Overall"]
    sess_keys = [f"{Path(s).parts[-3]}/{Path(s).stem}" if len(Path(s).parts) >= 3 else Path(s).stem for s in df["session_id"]]
    for t in prob_tasks:
        pmap = load_eval_probs(t)
        df[f"prob_{t}"] = [pmap.get(k, np.nan) for k in sess_keys]

    # Define canonical clinical groups (at session level & participant level)
    is_hc = df["source"].isin(["健康", "健康251024"]) | (df["lbl_RESULT-total"] == 0)
    df["is_control"] = is_hc

    # --- 3. Spatial Attention Maps (4 queries x 7x7) across groups ---
    sp_sess = masked_session_mean(d["v_spatial_attn"].astype(np.float32), clip_valid)  # [N, 4, 49]
    group_masks = {
        "Healthy Control": (df["lbl_RESULT-total"] == 0).to_numpy(),
        "Overall Disorder": (df["lbl_RESULT-total"] == 1).to_numpy(),
        "Depression": (df["lbl_DSMxSCL-Depression"] == 1).to_numpy(),
        "Anxiety": (df["lbl_DSMxSCL-Anxiety"] == 1).to_numpy(),
        "Suicidal Ideation": (df["lbl_DSM-SuicidalIdeation"] == 1).to_numpy(),
        "Sleep / Somatic": ((df["lbl_DSM-SleepProblems"] == 1) | (df["lbl_DSMxSCL-SomaticSymptoms"] == 1)).to_numpy(),
    }
    spatial_summary = {}
    for gname, gmask in group_masks.items():
        m4 = np.nanmean(sp_sess[gmask], axis=0).reshape(4, 7, 7)
        # Regional mass: upper (rows 0-2), mid (rows 2-4), lower (rows 4-6)
        reg = {}
        for q in range(4):
            qm = m4[q]
            reg[f"Q{q+1}"] = dict(
                upper=float(qm[:3, :].sum()),
                mid=float(qm[2:5, :].sum()),
                lower=float(qm[4:, :].sum()),
                center=float(qm[1:6, 1:6].sum()),
                border=float(1.0 - qm[1:6, 1:6].sum()),
            )
        spatial_summary[gname] = dict(
            n_sessions=int(gmask.sum()),
            maps_4x7x7=np.round(m4, 6).tolist(),
            regional_mass=reg,
        )

    # --- 4. Participant-Level Group Effect Sizes (strictly 1 row per participant!) ---
    feat_keys = [k for k, _, _ in FEATURE_META]
    # Aggregate per participant (mean across passages) so p-values have zero pseudo-replication!
    num_cols = feat_keys + scale_cols + [f"prob_{t}" for t in prob_tasks]
    df_subj = df.groupby("case_id", as_index=False).agg(
        {**{c: "mean" for c in num_cols}, **{f"lbl_{t}": "max" for t in task_names}, "source": "first"}
    )

    domains = [
        ("Overall Disorder", df_subj["lbl_RESULT-total"] == 1, df_subj["lbl_RESULT-total"] == 0),
        ("Depression", df_subj["lbl_DSMxSCL-Depression"] == 1, df_subj["lbl_DSMxSCL-Depression"] == 0),
        ("Clinician Depression", df_subj["lbl_RESULT-Depression"] == 1, df_subj["lbl_RESULT-Depression"] == 0),
        ("Anxiety", df_subj["lbl_DSMxSCL-Anxiety"] == 1, df_subj["lbl_DSMxSCL-Anxiety"] == 0),
        ("Clinician Anxiety", df_subj["lbl_RESULT-Anxiety"] == 1, df_subj["lbl_RESULT-Anxiety"] == 0),
        ("Suicidal Ideation", df_subj["lbl_DSM-SuicidalIdeation"] == 1, df_subj["lbl_DSM-SuicidalIdeation"] == 0),
        ("MINI High Risk", df_subj["lbl_MINI"] == 2, df_subj["lbl_MINI"] == 0),
        ("Sleep Problems", df_subj["lbl_DSM-SleepProblems"] == 1, df_subj["lbl_DSM-SleepProblems"] == 0),
        ("Somatic Symptoms", df_subj["lbl_DSMxSCL-SomaticSymptoms"] == 1, df_subj["lbl_DSMxSCL-SomaticSymptoms"] == 0),
    ]

    ge_rows = []
    split_half_stability = {}
    for dname, pos_m, neg_m in domains:
        pos_idx = np.flatnonzero(pos_m.to_numpy())
        neg_idx = np.flatnonzero(neg_m.to_numpy())
        pvals = []
        tmp = []
        for k, flabel, ch in FEATURE_META:
            x1 = df_subj.loc[pos_idx, k].to_numpy(dtype=float)
            x0 = df_subj.loc[neg_idx, k].to_numpy(dtype=float)
            cd, ci_lo, ci_hi, cliff, pv = cohen_d_and_ci(x1, x0, rng, n_boot=1000)
            pvals.append(pv)
            tmp.append(dict(
                domain=dname, feature=k, label=flabel, channel=ch,
                n_pos=int(np.isfinite(x1).sum()), n_neg=int(np.isfinite(x0).sum()),
                mean_pos=float(np.nanmean(x1)), sd_pos=float(np.nanstd(x1, ddof=1)),
                mean_neg=float(np.nanmean(x0)), sd_neg=float(np.nanstd(x0, ddof=1)),
                cohen_d=cd, ci_lo=ci_lo, ci_hi=ci_hi, cliffs_delta=cliff, p_mwu=pv,
            ))
        qs = bh_fdr(np.array(pvals))
        for r, q in zip(tmp, qs):
            r["q_fdr"] = float(q)
            ge_rows.append(r)

        # Split-half attribution stability (100 random 50/50 participant splits)
        rs = []
        for _ in range(100):
            p_perm = rng.permutation(pos_idx)
            n_perm = rng.permutation(neg_idx)
            p_a, p_b = p_perm[:len(p_perm) // 2], p_perm[len(p_perm) // 2:]
            n_a, n_b = n_perm[:len(n_perm) // 2], n_perm[len(n_perm) // 2:]
            da, db = [], []
            for k in feat_keys:
                xa1, xa0 = df_subj.loc[p_a, k].to_numpy(float), df_subj.loc[n_a, k].to_numpy(float)
                xb1, xb0 = df_subj.loc[p_b, k].to_numpy(float), df_subj.loc[n_b, k].to_numpy(float)
                va = math.sqrt(max(0.5 * (np.nanvar(xa1) + np.nanvar(xa0)), 1e-12))
                vb = math.sqrt(max(0.5 * (np.nanvar(xb1) + np.nanvar(xb0)), 1e-12))
                da.append((np.nanmean(xa1) - np.nanmean(xa0)) / va)
                db.append((np.nanmean(xb1) - np.nanmean(xb0)) / vb)
            rs.append(float(np.corrcoef(da, db)[0, 1]))
        split_half_stability[dname] = dict(mean_r=float(np.mean(rs)), sd_r=float(np.std(rs)))

    ge_df = pd.DataFrame(ge_rows)
    # Add within-site Z-standardized sensitivity check (adjusting for recording site/microphone)
    df_subj_site = df_subj.copy()
    for k in feat_keys:
        df_subj_site[k] = df_subj.groupby("source")[k].transform(
            lambda s: (s - s.mean()) / max(float(s.std(ddof=1)), 1e-8) if s.notna().sum() >= 5 else np.nan
        )

    site_adj_rows = []
    for dname, pos_m, neg_m in domains:
        pos_idx = np.flatnonzero(pos_m.to_numpy())
        neg_idx = np.flatnonzero(neg_m.to_numpy())
        pvals = []
        tmp = []
        for k, flabel, ch in FEATURE_META:
            x1 = df_subj_site.loc[pos_idx, k].to_numpy(dtype=float)
            x0 = df_subj_site.loc[neg_idx, k].to_numpy(dtype=float)
            cd, ci_lo, ci_hi, cliff, pv = cohen_d_and_ci(x1, x0, rng, n_boot=500)
            pvals.append(pv)
            tmp.append(dict(domain=dname, feature=k, label=flabel, channel=ch, site_adj_d=cd, site_adj_p=pv))
        qs = bh_fdr(np.array(pvals))
        for r, q in zip(tmp, qs):
            r["site_adj_q"] = float(q)
            site_adj_rows.append(r)
    site_adj_df = pd.DataFrame(site_adj_rows)
    ge_df = ge_df.merge(site_adj_df[["domain", "feature", "site_adj_d", "site_adj_q"]], on=["domain", "feature"], how="left")
    ge_df.to_csv(OUT_DIR / "group_effects.csv", index=False)

    # --- 5. Participant-Level Spearman Correlations vs Continuous Scales ---
    target_scales = ["SCL_Total", "SCL_Depression", "SCL_Anxiety", "SCL_Somatization", "DSM_Total", "MINI_Score"]
    corr_rows = []
    for k, flabel, ch in FEATURE_META:
        for sc in target_scales:
            x = df_subj[k].to_numpy(float)
            y = df_subj[sc].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            rho, pv = stats.spearmanr(x[ok], y[ok]) if ok.sum() >= 20 else (np.nan, np.nan)
            corr_rows.append(dict(kind="behavioral", feature=k, label=flabel, channel=ch, scale=sc, n=int(ok.sum()), rho=float(rho), p_val=float(pv)))
    for t in prob_tasks:
        for sc in target_scales:
            x = df_subj[f"prob_{t}"].to_numpy(float)
            y = df_subj[sc].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            rho, pv = stats.spearmanr(x[ok], y[ok]) if ok.sum() >= 20 else (np.nan, np.nan)
            corr_rows.append(dict(kind="model_prob", feature=f"prob_{t}", label=f"FaVoR-VA P({t})", channel="ModelProb", scale=sc, n=int(ok.sum()), rho=float(rho), p_val=float(pv)))

    corr_df = pd.DataFrame(corr_rows)
    for kind in ("behavioral", "model_prob"):
        m = corr_df["kind"] == kind
        corr_df.loc[m, "q_fdr"] = bh_fdr(corr_df.loc[m, "p_val"].to_numpy())
    corr_df.to_csv(OUT_DIR / "severity_correlations.csv", index=False)

    # --- 6. Paired Passage 1 (Neutral) vs Passage 2 (Autobiographical) ---
    p1 = df[df["passage"] == 1].drop_duplicates(subset=["subject_key"]).set_index("subject_key")
    p2 = df[df["passage"] == 2].drop_duplicates(subset=["subject_key"]).set_index("subject_key")
    common_subjs = p1.index.intersection(p2.index)
    p1c, p2c = p1.loc[common_subjs], p2.loc[common_subjs]

    passage_vars = [
        "av_mar_corr", "av_energy_corr", "av_token_cos",
        "rgb_mot_full", "mot_mouth", "mot_brow_eye", "mar_std", "ear_std", "corner_lift",
        "vocal_dyn_db", "log_rms_std", "active_speech", "mean_pause_s", "centroid_mean", "clip_dur_s",
    ]
    passage_groups = {
        "All Dual-Passage": np.ones(len(common_subjs), dtype=bool),
        "Healthy Control": (p1c["lbl_RESULT-total"] == 0).to_numpy(),
        "Overall Disorder": (p1c["lbl_RESULT-total"] == 1).to_numpy(),
        "Depression": (p1c["lbl_DSMxSCL-Depression"] == 1).to_numpy(),
        "Anxiety": (p1c["lbl_DSMxSCL-Anxiety"] == 1).to_numpy(),
        "Suicidal Ideation": (p1c["lbl_DSM-SuicidalIdeation"] == 1).to_numpy(),
    }
    passage_summary = dict(n_dual_passage=int(len(common_subjs)), reliability={}, by_group={})
    for v in passage_vars:
        x1 = p1c[v].to_numpy(float)
        x2 = p2c[v].to_numpy(float)
        ok = np.isfinite(x1) & np.isfinite(x2)
        rho, pv = stats.spearmanr(x1[ok], x2[ok])
        passage_summary["reliability"][v] = dict(
            n=int(ok.sum()), spearman_rho=float(rho), p_val=float(pv), icc=icc_2_1(x1, x2),
            p1_mean=float(np.nanmean(x1)), p2_mean=float(np.nanmean(x2)),
            delta_mean=float(np.nanmean(x2 - x1)),
            wilcoxon_p=float(stats.wilcoxon(x2[ok] - x1[ok]).pvalue),
        )
    for gname, gmask in passage_groups.items():
        passage_summary["by_group"][gname] = dict(n=int(gmask.sum()), metrics={})
        for v in passage_vars:
            x1 = p1c.loc[gmask, v].to_numpy(float)
            x2 = p2c.loc[gmask, v].to_numpy(float)
            ok = np.isfinite(x1) & np.isfinite(x2)
            diff = x2[ok] - x1[ok]
            wp = float(stats.wilcoxon(diff).pvalue) if len(diff) >= 10 else np.nan
            passage_summary["by_group"][gname]["metrics"][v] = dict(
                p1_mean=float(np.mean(x1[ok])), p1_sem=float(np.std(x1[ok], ddof=1) / math.sqrt(len(diff))),
                p2_mean=float(np.mean(x2[ok])), p2_sem=float(np.std(x2[ok], ddof=1) / math.sqrt(len(diff))),
                delta_mean=float(np.mean(diff)), delta_sem=float(np.std(diff, ddof=1) / math.sqrt(len(diff))),
                wilcoxon_p=wp,
            )
    # Cross-passage consistency of FaVoR-VA held-out risk probability on RESULT-total
    for t in ("RESULT-total", "DSMxSCL-Depression", "DSM-SuicidalIdeation"):
        x1 = p1c[f"prob_{t}"].to_numpy(float)
        x2 = p2c[f"prob_{t}"].to_numpy(float)
        ok = np.isfinite(x1) & np.isfinite(x2)
        if ok.sum() >= 15:
            rho, pv = stats.spearmanr(x1[ok], x2[ok])
            agree = float(np.mean((x1[ok] >= 0.5) == (x2[ok] >= 0.5)))
            passage_summary["reliability"][f"prob_{t}"] = dict(
                n=int(ok.sum()), spearman_rho=float(rho), p_val=float(pv), icc=icc_2_1(x1, x2),
                binary_agreement=agree,
            )

    # --- 7. Chronological 8-Clip Temporal Trajectories & OOF Clip-Level Risk/Salience ---
    clip_prob_tot, clip_sal_tot, sess_oof_tot, auc_oof_tot = compute_oof_clip_risk(
        d["pooled"], clip_valid, df["lbl_RESULT-total"].to_numpy(), df["case_id"].to_numpy()
    )
    clip_prob_dep, clip_sal_dep, _, auc_oof_dep = compute_oof_clip_risk(
        d["pooled"], clip_valid, df["lbl_DSMxSCL-Depression"].to_numpy(), df["case_id"].to_numpy()
    )
    clip_prob_anx, clip_sal_anx, _, auc_oof_anx = compute_oof_clip_risk(
        d["pooled"], clip_valid, df["lbl_DSMxSCL-Anxiety"].to_numpy(), df["case_id"].to_numpy()
    )
    clip_prob_sui, clip_sal_sui, _, auc_oof_sui = compute_oof_clip_risk(
        d["pooled"], clip_valid, df["lbl_DSM-SuicidalIdeation"].to_numpy(), df["case_id"].to_numpy()
    )

    traj_channels = {
        "rgb_mot_full": (d["face_pixel_motion"][..., 3], clip_valid),
        "mot_mouth": (d["lmk_geom_mean"][..., 14], both_lmk),
        "vocal_dyn_db": (d["pause_stats"][..., 3], clip_valid),
        "active_speech": (d["pause_stats"][..., 0], clip_valid),
        "mean_pause_s": (d["pause_stats"][..., 1], clip_valid),
        "av_mar_corr": (d["av_mar_corr"], both_lmk),
        "av_token_cos": (d["av_token_cos"], clip_valid),
        "clip_risk_total": (clip_prob_tot, clip_valid & np.isfinite(clip_prob_tot)),
        "clip_salience_total": (clip_sal_tot, clip_valid & np.isfinite(clip_sal_tot)),
    }
    temporal_summary = dict(
        oof_frozen_probe_auc=dict(
            RESULT_total=auc_oof_tot,
            DSMxSCL_Depression=auc_oof_dep,
            DSMxSCL_Anxiety=auc_oof_anx,
            DSM_SuicidalIdeation=auc_oof_sui,
        ),
        trajectories={},
    )
    for cname, (arr, msk) in traj_channels.items():
        temporal_summary["trajectories"][cname] = {}
        for gname, gmask in group_masks.items():
            sub_a = np.where(msk[gmask], arr[gmask], np.nan)
            means = np.nanmean(sub_a, axis=0)
            cnts = np.isfinite(sub_a).sum(axis=0)
            sems = np.nanstd(sub_a, axis=0, ddof=1) / np.sqrt(np.maximum(cnts, 1))
            # Early (0..2) vs Late (5..7) paired within session
            early = np.nanmean(sub_a[:, :3], axis=1)
            late = np.nanmean(sub_a[:, 5:], axis=1)
            ok = np.isfinite(early) & np.isfinite(late)
            delta = late[ok] - early[ok]
            wp = float(stats.wilcoxon(delta).pvalue) if len(delta) >= 10 else np.nan
            temporal_summary["trajectories"][cname][gname] = dict(
                n=int(ok.sum()),
                mean_8=np.round(means, 5).tolist(),
                sem_8=np.round(sems, 5).tolist(),
                late_minus_early=float(np.mean(delta)),
                late_minus_early_sem=float(np.std(delta, ddof=1) / math.sqrt(max(len(delta), 1))),
                wilcoxon_p=wp,
            )

    # --- 8. Exact Feature-Level & Modality-Level Shapley Attribution ---
    shap_summary = {}
    for tname, lbl_col in [
        ("Overall Disorder", "lbl_RESULT-total"),
        ("Depression", "lbl_DSMxSCL-Depression"),
        ("Anxiety", "lbl_DSMxSCL-Anxiety"),
        ("Suicidal Ideation", "lbl_DSM-SuicidalIdeation"),
    ]:
        shap_summary[tname] = exact_linear_shap_and_modality_coalitions(
            df_subj, feat_keys, df_subj[lbl_col].to_numpy(), df_subj["case_id"].to_numpy()
        )

    # --- 9. Select 4 Real De-Identified Held-Out Test Cases for Supp Fig. A.1 ---
    def pick_case(cond_mask, prob_col, cprob_mat, prefer_high=True):
        clip_m = np.nanmean(cprob_mat, axis=1)
        extra = (clip_m >= 0.70) if prefer_high else (clip_m <= 0.25)
        cand = np.flatnonzero(cond_mask & extra & (df["n_valid_clips"] == 8) & (df["n_lmk_clips"] == 8) & df[prob_col].notna())
        if len(cand) == 0:
            cand = np.flatnonzero(cond_mask & (df["n_valid_clips"] == 8) & (df["n_lmk_clips"] == 8) & df[prob_col].notna())
        if len(cand) == 0:
            return None
        scores = df.loc[cand, prob_col].fillna(0.5).to_numpy()
        order = np.argsort(scores)
        pos = int(0.85 * (len(order) - 1)) if prefer_high else int(0.15 * (len(order) - 1))
        return int(cand[order[pos]])

    case_specs = [
        ("a_depression", "Depression (Held-out Test)", "DSMxSCL-Depression",
         (df["spl_DSMxSCL-Depression"] == 1) & (df["lbl_DSMxSCL-Depression"] == 1) & (df["lbl_RESULT-Depression"] == 1),
         "prob_DSMxSCL-Depression", clip_prob_dep, clip_sal_dep, True),
        ("b_anxiety", "Anxiety (Held-out Test)", "DSMxSCL-Anxiety",
         (df["spl_DSMxSCL-Anxiety"] == 1) & (df["lbl_DSMxSCL-Anxiety"] == 1) & (df["lbl_RESULT-Anxiety"] == 1),
         "prob_DSMxSCL-Anxiety", clip_prob_anx, clip_sal_anx, True),
        ("c_suicidal", "High Suicidal Risk (Held-out Test)", "DSM-SuicidalIdeation",
         (df["spl_DSM-SuicidalIdeation"] == 1) & (df["lbl_DSM-SuicidalIdeation"] == 1) & (df["lbl_MINI"] == 2),
         "prob_DSM-SuicidalIdeation", clip_prob_sui, clip_sal_sui, True),
        ("d_control", "Healthy Control (Held-out Test)", "RESULT-total",
         (df["spl_RESULT-total"] == 1) & (df["lbl_RESULT-total"] == 0) & (df["source"].isin(["健康", "健康251024"])),
         "prob_RESULT-total", clip_prob_tot, clip_sal_tot, False),
    ]
    cases_out = {}
    for cid, title, task_ref, cmask, pcol, cprob, csal, pref_hi in case_specs:
        idx = pick_case(cmask, pcol, cprob, pref_hi)
        if idx is None:
            continue
        row = df.iloc[idx]
        cases_out[cid] = dict(
            anon_id=f"Case-{cid[0].upper()}{idx:04d}",
            title=title,
            task_ref=task_ref,
            passage=int(row["passage"]),
            n_total_clips=int(d["n_total_clips"][idx]),
            favor_va_prob=float(row[pcol]) if np.isfinite(row[pcol]) else float(np.nanmean(cprob[idx])),
            scl_total=float(row["SCL_Total"]) if np.isfinite(row["SCL_Total"]) else None,
            dsm_total=float(row["DSM_Total"]) if np.isfinite(row["DSM_Total"]) else None,
            mini_score=float(row["MINI_Score"]) if np.isfinite(row["MINI_Score"]) else None,
            spatial_attn_4x7x7=np.round(sp_sess[idx].reshape(4, 7, 7), 6).tolist(),
            clip_vocal_dyn_db=np.round(d["pause_stats"][idx, :, 3], 4).tolist(),
            clip_active_speech=np.round(d["pause_stats"][idx, :, 0], 4).tolist(),
            clip_mean_pause_s=np.round(d["pause_stats"][idx, :, 1], 4).tolist(),
            clip_log_rms=np.round(d["prosody_raw_mean"][idx, :, 0], 4).tolist(),
            clip_rgb_motion=np.round(d["face_pixel_motion"][idx, :, 3], 5).tolist(),
            clip_mouth_motion=np.round(d["lmk_geom_mean"][idx, :, 14], 5).tolist(),
            clip_av_mar_corr=np.round(d["av_mar_corr"][idx, :], 4).tolist(),
            clip_risk_prob=np.round(cprob[idx], 4).tolist(),
            clip_salience=np.round(csal[idx], 4).tolist(),
        )

    summary = dict(
        cohort_qc=dict(
            n_sessions=int(n_sess),
            n_unique_participants=int(df["case_id"].nunique()),
            n_valid_clips=int(clip_valid.sum()),
            n_lmk_valid_clips=int(both_lmk.sum()),
            n_matched_xlsx_sessions=int(matched),
            n_dual_passage_participants=int(len(common_subjs)),
            spatial_query_mean_offdiag_cos=ortho_cos,
            spatial_query_mean_offdiag_sq=ortho_sq,
            face_geom_pred_r_mean=float(np.mean(list(geom_pred_r_per_dim.values()))),
            face_geom_pred_r_per_dim=geom_pred_r_per_dim,
        ),
        spatial_attention=spatial_summary,
        split_half_stability=split_half_stability,
        passage_shift=passage_summary,
        temporal_trajectory=temporal_summary,
        shap_analysis=shap_summary,
        case_studies=cases_out,
    )
    out_json = OUT_DIR / "analysis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Print executive summary to stdout ---
    print("=== CLINICAL INTERPRETABILITY ANALYSIS COMPLETE ===")
    print(f"Sessions: {n_sess} | Unique participants: {df['case_id'].nunique()} | Matched xlsx: {matched}/{n_sess} | Dual-passage: {len(common_subjs)}")
    print(f"Valid clips: {int(clip_valid.sum())} | LMK valid: {int(both_lmk.sum())}")
    print(f"Spatial query off-diag cos={ortho_cos:.4f}, sq={ortho_sq:.4f} | Mean 16-dim FACS pred r={summary['cohort_qc']['face_geom_pred_r_mean']:.3f}")
    print("\n--- TOP GROUP EFFECT SIZES (Participant-level, FDR < 0.05) ---")
    for dom in ["Overall Disorder", "Depression", "Anxiety", "Suicidal Ideation", "Sleep Problems", "Somatic Symptoms"]:
        sub = ge_df[(ge_df["domain"] == dom) & (ge_df["q_fdr"] < 0.05)].copy()
        sub["abs_d"] = sub["cohen_d"].abs()
        sub = sub.sort_values("abs_d", ascending=False).head(6)
        st = split_half_stability[dom]
        print(f"\n[{dom}] (n_pos={ge_df[ge_df['domain']==dom]['n_pos'].iloc[0]}, n_neg={ge_df[ge_df['domain']==dom]['n_neg'].iloc[0]}, split-half r={st['mean_r']:.3f}+/-{st['sd_r']:.3f}, sig={len(ge_df[(ge_df['domain']==dom)&(ge_df['q_fdr']<0.05)])}/{len(FEATURE_META)})")
        for _, r in sub.iterrows():
            print(f"  {r['label']:26s} ({r['channel']:8s}) d={r['cohen_d']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] cliff={r['cliffs_delta']:+.3f} q={r['q_fdr']:.2e}")

    print("\n--- MODEL PREDICTED PROBABILITY vs CONTINUOUS SEVERITY (Held-out Test) ---")
    mp = corr_df[(corr_df["kind"] == "model_prob") & (corr_df["scale"].isin(["SCL_Total", "DSM_Total", "MINI_Score"]))]
    for _, r in mp.sort_values(["scale", "rho"], ascending=[True, False]).iterrows():
        print(f"  {r['label']:32s} vs {r['scale']:12s}: rho={r['rho']:+.3f} (n={r['n']}, q={r['q_fdr']:.2e})")

    print("\n--- TOP BEHAVIORAL MARKERS vs CONTINUOUS SEVERITY (Participant-level) ---")
    for sc in ["SCL_Total", "DSM_Total", "MINI_Score"]:
        sub = corr_df[(corr_df["kind"] == "behavioral") & (corr_df["scale"] == sc)].copy()
        sub["ar"] = sub["rho"].abs()
        print(f"  [{sc}]")
        for _, r in sub.sort_values("ar", ascending=False).head(5).iterrows():
            print(f"    {r['label']:26s}: rho={r['rho']:+.3f} (n={r['n']}, q={r['q_fdr']:.2e})")

    print("\n--- PASSAGE 1 (NEUTRAL) vs PASSAGE 2 (AUTOBIOGRAPHICAL) ---")
    for v in ["av_mar_corr", "av_token_cos", "rgb_mot_full", "mot_mouth", "vocal_dyn_db", "active_speech", "mean_pause_s"]:
        rel = passage_summary["reliability"][v]
        hc = passage_summary["by_group"]["Healthy Control"]["metrics"][v]
        ov = passage_summary["by_group"]["Overall Disorder"]["metrics"][v]
        dp = passage_summary["by_group"]["Depression"]["metrics"][v]
        print(f"  {v:16s} | P1<->P2 rho={rel['spearman_rho']:.3f} ICC={rel['icc']:.3f} | HC dP2-P1={hc['delta_mean']:+.4f} (p={hc['wilcoxon_p']:.2e}) | Pos dP2-P1={ov['delta_mean']:+.4f} (p={ov['wilcoxon_p']:.2e}) | Dep dP2-P1={dp['delta_mean']:+.4f}")

    print("\n--- MODALITY-LEVEL SHAPLEY AUROC GAIN (Exact 2^4 Coalitions) ---")
    for tname, sh in shap_summary.items():
        ms = sh["modality_shap_auc_gain"]
        print(f"  {tname:18s} | Beh-AUROC={sh['oof_auc_behavioral']:.3f} | Shapley: Facial={ms['Facial']:+.4f} Vocal={ms['Vocal']:+.4f} AV={ms['AV']:+.4f} Temporal={ms['Temporal']:+.4f}")
        top3 = sorted(sh["feature_shap"], key=lambda x: x["mean_abs_shap"], reverse=True)[:5]
        print("    Top5 SHAP:", ", ".join(f"{x['label']}({x['mean_abs_shap']:.3f}, {'+' if x['direction']>0 else '-'})" for x in top3))


if __name__ == "__main__":
    main()
