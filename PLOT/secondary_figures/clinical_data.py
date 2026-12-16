"""Single-source-of-truth clinical cohort loader and statistical analysis toolkit.

Shared by PLOT/secondary_figures/ and PLOT/secondary_tables/ to ensure 100% consistent
numbers across all supplementary figures and LaTeX tables.
"""
from __future__ import annotations

import csv
import datetime as dt
import functools
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PLOT.main_table.specs import MODEL_BY_KEY, TASK_BY_NAME, resolve_prediction

RAW_XLSX = ROOT / "OUTPUT/figs/参考/本地素材/采集表/0922采集数据.xlsx"
LABELED_CSV = ROOT / "OUTPUT/figs/参考/本地素材/采集表/0922采集数据_已打标签.csv"
INTERP_NPZ = ROOT / "OUTPUT/interpretability/clinical_explain_v2_30k.npz"

SOURCE_MAP = {
    "门诊": "Outpatient",
    "自杀": "Suicide-Risk",
    "筛查": "Screening",
    "强戒所": "Detoxification",
    "康复所": "Rehabilitation",
    "健康": "Healthy Control",
    "251024健康": "Healthy Control",
}

EDU_MAP = {
    "文盲": "Middle school or below",
    "小学": "Middle school or below",
    "初中": "Middle school or below",
    "高中": "High school / College",
    "中专": "High school / College",
    "大专": "High school / College",
    "本科": "Bachelor or above",
    "硕士": "Bachelor or above",
    "博士": "Bachelor or above",
}

MARRIAGE_MAP = {
    "未婚": "Single",
    "已婚或同居": "Married / Cohabiting",
    "离婚再婚": "Divorced / Other",
    "分居": "Divorced / Other",
    "丧偶": "Divorced / Other",
    "再婚": "Divorced / Other",
}

RESIDENCE_MAP = {
    "城市": "Urban",
    "城镇": "Town",
    "农村": "Rural",
}

CLINICAL_TASKS_13 = [
    ("RESULT-total", "Clinician overall disorder"),
    ("RESULT-Depression", "Clinician depression"),
    ("RESULT-Anxiety", "Clinician anxiety"),
    ("MINI", "MINI suicidality"),
    ("SCL-Overall", "SCL-90 global distress"),
    ("DSM-SuicidalIdeation", "DSM-5 suicidal ideation"),
    ("DSM-SleepProblems", "DSM-5 sleep problems"),
    ("DSMxSCL-Depression", "DSM-5 × SCL-90 depression"),
    ("DSMxSCL-Anxiety", "DSM-5 × SCL-90 anxiety"),
    ("DSMxSCL-SomaticSymptoms", "DSM-5 × SCL-90 somatic"),
    ("DSMxSCL-ObsessiveCompulsive", "DSM-5 × SCL-90 OCD"),
    ("DSMxSCL-AngerHostility", "DSM-5 × SCL-90 anger/hostility"),
    ("DSMxSCL-PersonalityInterpersonal", "DSM-5 × SCL-90 interpersonal"),
]

CLINICIAN_DOMAINS_15 = [
    ("result-1", "Depression"),
    ("result-2", "Anger"),
    ("result-3", "Irritability"),
    ("result-4", "Mania"),
    ("result-5", "Anxiety"),
    ("result-6", "Somatic"),
    ("result-7", "Attention"),
    ("result-8", "Suicidal ideation"),
    ("result-9", "Psychosis"),
    ("result-10", "Sleep problems"),
    ("result-11", "Memory"),
    ("result-12", "Repetitive"),
    ("result-13", "Dissociation"),
    ("result-14", "Personality"),
    ("result-15", "Substance use"),
]

# MINI Suicidality weights for SDS-1..SDS-6
MINI_WEIGHTS = [1.0, 2.0, 6.0, 10.0, 10.0, 4.0]

# Standard 9 SCL-90 clinical subscales (item indices from supp_clinical_battery.tex)
SCL90_SUBSCALES = [
    ("scl_f_somatization", "Somatization", [1, 4, 12, 27, 40, 42, 48, 49, 52, 53, 56, 58]),
    ("scl_f_ocd", "OCD", [3, 9, 10, 28, 38, 45, 46, 51, 55, 65]),
    ("scl_f_interpersonal", "Interpersonal", [6, 21, 34, 36, 37, 41, 61, 69, 73]),
    ("scl_f_depression", "Depression", [5, 14, 15, 20, 22, 26, 29, 30, 31, 32, 54, 71, 79]),
    ("scl_f_anxiety", "Anxiety", [2, 17, 23, 33, 39, 57, 72, 78, 80, 86]),
    ("scl_f_hostility", "Hostility", [11, 24, 63, 67, 74, 81]),
    ("scl_f_phobic", "Phobic anx.", [13, 25, 47, 50, 70, 75, 82]),
    ("scl_f_paranoid", "Paranoid", [8, 18, 43, 68, 76, 83]),
    ("scl_f_psychoticism", "Psychoticism", [7, 16, 35, 62, 77, 84, 85, 87, 88, 90]),
]


def _col_idx(ref: str) -> int:
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch) - ord("A") + 1)
        else:
            break
    return n - 1


def _to_float(val: Any) -> float:
    if val is None:
        return np.nan
    s = str(val).strip()
    if not s or s in {"未填写", "无", "nan", "None", "NULL", "-1"}:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _read_raw_xlsx() -> pd.DataFrame:
    """Parse 0922采集数据.xlsx directly via stdlib zipfile + XML (no openpyxl needed)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(RAW_XLSX) as zf:
        ss = [
            "".join(t.text or "" for t in si.findall(".//m:t", ns))
            for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", ns)
        ]
        xml_rows = ET.fromstring(zf.read("xl/worksheets/sheet1.xml")).findall(
            ".//m:sheetData/m:row", ns
        )

    def _parse(row_el) -> dict[int, str]:
        out: dict[int, str] = {}
        for cell in row_el.findall("m:c", ns):
            v = cell.find("m:v", ns)
            if v is not None and v.text is not None:
                val = ss[int(v.text)] if cell.attrib.get("t") == "s" else v.text
                out[_col_idx(cell.attrib["r"])] = val.strip()
        return out

    hdr = _parse(xml_rows[0])
    records = []
    for r in xml_rows[1:]:
        parsed = _parse(r)
        records.append({hdr[k]: v for k, v in parsed.items() if k in hdr})
    return pd.DataFrame(records)


def _parse_excel_date(raw: Any) -> pd.Timestamp:
    val = _to_float(raw)
    if np.isnan(val) or val < 45000:  # exclude single pre-study 2021 date typo
        return pd.NaT
    d = dt.date(1899, 12, 30) + dt.timedelta(days=int(val))
    return pd.Timestamp(d)


@functools.lru_cache(maxsize=1)
def load_clinical_cohort() -> pd.DataFrame:
    """Return a clean 1,208-row participant-level clinical DataFrame indexed by int case_id."""
    raw = _read_raw_xlsx()
    lbl = pd.read_csv(LABELED_CSV)

    raw["case_id"] = raw["Case_id"].astype(int)
    lbl["case_id"] = lbl["Case_id"].astype(int)

    df = pd.DataFrame({"case_id": raw["case_id"]})
    df["raw_source"] = raw["info-source"].astype(str).str.strip()
    df["source"] = df["raw_source"].map(SOURCE_MAP).fillna("Other")
    df["is_clinical_site"] = df["source"] != "Healthy Control"

    # Demographics
    df["sex"] = raw["info-gender"].map({"男": "Male", "女": "Female"})
    df["age"] = raw["info-age"].map(_to_float)
    df.loc[(df["age"] < 10) | (df["age"] > 95), "age"] = np.nan
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 17.5, 25.5, 40.5, 100],
        labels=["12–17 yr", "18–25 yr", "26–40 yr", ">40 yr"],
    )
    df["height_cm"] = raw["info-tall"].map(_to_float)
    df.loc[(df["height_cm"] < 120) | (df["height_cm"] > 220), "height_cm"] = np.nan
    df["weight_kg"] = raw["info-weight"].map(_to_float)
    df.loc[(df["weight_kg"] < 25) | (df["weight_kg"] > 180), "weight_kg"] = np.nan
    df["bmi"] = df["weight_kg"] / ((df["height_cm"] / 100.0) ** 2)

    df["education"] = raw["info-education"].map(EDU_MAP)
    df["marriage"] = raw["info-marriage"].map(MARRIAGE_MAP)
    df["residence"] = raw["info-live"].map(RESIDENCE_MAP)
    df["only_child"] = raw["info-child"].map({"是": "Yes", "否": "No"})
    df["handedness"] = raw["info-hand"].map({"右手": "Right", "左手": "Left"})
    soc_val = raw["result-social"].map(_to_float)
    df["social_func"] = soc_val.map({0.0: "Preserved", 1.0: "Partially impaired", 2.0: "Markedly impaired"})
    df["enroll_date"] = raw["info-date"].map(_parse_excel_date)

    # Passages
    df["has_p1"] = raw["video1"].fillna("").astype(str).str.strip().ne("")
    df["has_p2"] = raw["video2"].fillna("").astype(str).str.strip().ne("")
    df["n_sessions"] = df["has_p1"].astype(int) + df["has_p2"].astype(int)

    # Continuous scale scores (computed from raw items; all-missing stays NaN)
    dsm_cols = [f"DSM-{i}" for i in range(1, 24)]
    dsm_mat = raw[dsm_cols].map(_to_float)
    df["dsm23_total"] = np.where(dsm_mat.notna().any(axis=1), dsm_mat.fillna(0.0).sum(axis=1), np.nan)

    scl_cols = [f"SCL-{i}" for i in range(1, 91)]
    scl_mat = raw[scl_cols].map(_to_float)
    scl_valid = scl_mat.notna().any(axis=1)
    # Raw SCL-90 items are coded 0-4; add 90 to obtain standard 1-5 total (range 90-450, cutoff >=160)
    df["scl90_total"] = np.where(scl_valid, scl_mat.fillna(0.0).sum(axis=1) + 90.0, np.nan)
    df["scl90_pos_items"] = np.where(scl_valid, (scl_mat.fillna(0.0) >= 1.0).sum(axis=1), np.nan)
    # 9 standard SCL-90 clinical factor means (1-5 scale, cutoff >=2.0)
    for fcol, _, idxs in SCL90_SUBSCALES:
        sub_m = scl_mat[[f"SCL-{i}" for i in idxs]]
        df[fcol] = np.where(scl_valid, sub_m.fillna(0.0).mean(axis=1) + 1.0, np.nan)

    sds_cols = [f"SDS-{i}" for i in range(1, 7)]
    sds_mat = raw[sds_cols].map(_to_float)
    sds_valid = sds_mat.notna().any(axis=1)
    # SDS items coded 0/1 or 1/2 depending on sheet; check max
    sds_bin = np.where(sds_mat.fillna(0.0) >= 1.0, 1.0, 0.0)
    if np.nanmax(sds_mat.values) > 1.5:
        sds_bin = np.where(sds_mat.fillna(1.0) >= 2.0, 1.0, 0.0)
    df["mini_score"] = np.where(sds_valid, sds_bin @ np.asarray(MINI_WEIGHTS), np.nan)

    oas_cols = [f"OAS-{i}" for i in range(1, 5)]
    oas_mat = raw[oas_cols].map(_to_float)
    df["moas_total"] = np.where(oas_mat.notna().any(axis=1), oas_mat.fillna(0.0).sum(axis=1), np.nan)

    # 15 clinician-assessed binary symptom domains (0/1; -1 -> NaN)
    for col, _ in CLINICIAN_DOMAINS_15:
        vals = raw[col].map(_to_float)
        df[col] = np.where(vals.isin([0.0, 1.0]), vals, np.nan)
    res_mat = df[[c for c, _ in CLINICIAN_DOMAINS_15]]
    df["n_clinician_domains"] = np.where(
        res_mat.notna().any(axis=1), res_mat.fillna(0.0).sum(axis=1), np.nan
    )

    # Merge 38 labeled tasks & splits from 0922采集数据_已打标签.csv
    lbl_cols = [c for c in lbl.columns if c not in {"Case_id", "case_id", "video1", "video2"}]
    df = df.merge(lbl[["case_id"] + lbl_cols], on="case_id", how="left").copy()

    # Normalize split columns (0.0 -> "train", 1.0 -> "test") and binary labels (1.0/2.0 -> 0.0/1.0)
    for col in lbl_cols:
        if col.endswith("_split"):
            df[col] = df[col].map({0.0: "train", 1.0: "test", "train": "train", "test": "test"})
            continue
        if col in {"MINI", "PAYKEL", "MOAS"}:
            continue
        uniq = set(df[col].dropna().unique().tolist())
        if uniq.issubset({1.0, 2.0}):
            df[col] = df[col] - 1.0

    # Comorbidity summary (among participants with complete DSM-5 x SCL-90)
    dep = df["DSMxSCL-Depression"]
    anx = df["DSMxSCL-Anxiety"]
    comorb_cols = [
        "DSMxSCL-Depression", "DSMxSCL-Anxiety", "DSM-SleepProblems",
        "DSMxSCL-SomaticSymptoms", "DSMxSCL-ObsessiveCompulsive",
        "DSMxSCL-AngerHostility", "DSM-SuicidalIdeation",
    ]
    cmat = df[comorb_cols]
    df["n_core_syndromes"] = np.where(cmat.notna().all(axis=1), cmat.sum(axis=1), np.nan)
    df["comorbidity_group"] = np.where(
        cmat.isna().any(axis=1),
        None,
        np.where(
            df["n_core_syndromes"] == 0, "None (0)",
            np.where(df["n_core_syndromes"] == 1, "Single (1)",
                     np.where(df["n_core_syndromes"] <= 3, "2–3 syndromes", "≥4 syndromes")),
        ),
    )

    # Attach clip counts & estimated speaking duration per participant from clinical_explain_v2_30k.npz
    if INTERP_NPZ.is_file():
        npz = np.load(INTERP_NPZ, allow_pickle=True)
        sids = npz["session_ids"]
        pas = npz["passages"]
        nclips = npz["n_total_clips"]
        cdurs = npz["clip_durations"] if "clip_durations" in npz else None
        cvalid = npz["clip_valid"] if "clip_valid" in npz else None
        p1_map: dict[int, int] = {}
        p2_map: dict[int, int] = {}
        d1_map: dict[int, float] = {}
        d2_map: dict[int, float] = {}
        for idx_s, (sid, p, nc) in enumerate(zip(sids, pas, nclips)):
            mo = re.match(r"^(\d+)", Path(str(sid)).stem)
            if not mo:
                continue
            cid = int(mo.group(1))
            est_dur = np.nan
            if cdurs is not None and cvalid is not None:
                v_mask = cvalid[idx_s].astype(bool)
                if v_mask.any():
                    est_dur = float(cdurs[idx_s][v_mask].mean()) * int(nc)
            if int(p) == 1:
                p1_map[cid] = int(nc)
                if not np.isnan(est_dur):
                    d1_map[cid] = est_dur
            else:
                p2_map[cid] = int(nc)
                if not np.isnan(est_dur):
                    d2_map[cid] = est_dur
        df["n_clips_p1"] = df["case_id"].map(p1_map)
        df["n_clips_p2"] = df["case_id"].map(p2_map)
        df["n_clips_total"] = df["n_clips_p1"].fillna(0) + df["n_clips_p2"].fillna(0)
        df["dur_p1_s"] = df["case_id"].map(d1_map)
        df["dur_p2_s"] = df["case_id"].map(d2_map)
        df["dur_total_s"] = df["dur_p1_s"].fillna(0) + df["dur_p2_s"].fillna(0)

    return df.set_index("case_id", drop=False)


def load_task_predictions(task_name: str, model_key: str = "favor_va") -> pd.DataFrame:
    """Load test-set session predictions for a clinical task joined with participant metadata."""
    cohort = load_clinical_cohort()
    resolved = resolve_prediction(MODEL_BY_KEY[model_key], TASK_BY_NAME[task_name])
    if resolved is None:
        raise FileNotFoundError(f"Missing predictions for {model_key} / {task_name}")

    rows = []
    with resolved.csv_path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            st = Path(r["path"]).stem
            mo = re.match(r"^(\d+)", st)
            if not mo:
                continue
            cid = int(mo.group(1))
            passage = 1 if st.endswith("1") else 2
            y_true_raw = int(float(r["true_label"]))
            y_pred_raw = int(float(r["predicted_label"]))
            if task_name == "MINI":
                # 3-class ordered (0=no risk, 1=low, 2=high); binary any-risk prob = 1 - prob_0
                y_true = int(y_true_raw > 0)
                y_prob = 1.0 - float(r["prob_0"])
                y_pred = int(y_pred_raw > 0)
            else:
                y_true = y_true_raw
                y_prob = float(r["prob_1"])
                y_pred = y_pred_raw
            rows.append({
                "case_id": cid,
                "passage": passage,
                "session_stem": st,
                "y_true": y_true,
                "y_true_raw": y_true_raw,
                "y_prob": y_prob,
                "y_pred": y_pred,
                "prob_0": float(r["prob_0"]),
                "prob_1": float(r["prob_1"]),
                "prob_2": float(r["prob_2"]) if "prob_2" in r else np.nan,
            })

    pdf = pd.DataFrame(rows)
    meta_cols = [
        "source", "is_clinical_site", "sex", "age", "age_group", "bmi",
        "education", "marriage", "residence", "enroll_date",
        "scl90_total", "dsm23_total", "mini_score", "n_core_syndromes",
        "comorbidity_group", "n_clips_p1", "n_clips_p2", "n_clips_total",
    ]
    avail = [c for c in meta_cols if c in cohort.columns]
    merged = pdf.merge(cohort[avail], left_on="case_id", right_index=True, how="left")
    merged["session_clips"] = np.where(
        merged["passage"] == 1, merged["n_clips_p1"], merged["n_clips_p2"]
    )
    return merged


def participant_aggregate(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate session predictions to one row per participant (mean predicted probability)."""
    agg = (
        pred_df.groupby("case_id", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_true_raw=("y_true_raw", "first"),
            y_prob=("y_prob", "mean"),
            prob_0=("prob_0", "mean"),
            prob_1=("prob_1", "mean"),
            prob_2=("prob_2", "mean"),
            n_eval_sessions=("passage", "count"),
            source=("source", "first"),
            is_clinical_site=("is_clinical_site", "first"),
            sex=("sex", "first"),
            age=("age", "first"),
            age_group=("age_group", "first"),
            education=("education", "first"),
            marriage=("marriage", "first"),
            residence=("residence", "first"),
            enroll_date=("enroll_date", "first"),
            scl90_total=("scl90_total", "first"),
            dsm23_total=("dsm23_total", "first"),
            mini_score=("mini_score", "first"),
            n_core_syndromes=("n_core_syndromes", "first"),
            comorbidity_group=("comorbidity_group", "first"),
            n_clips_total=("n_clips_total", "first"),
        )
    )
    agg["y_pred"] = (agg["y_prob"] >= 0.5).astype(int)
    return agg


def _fast_auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Exact rank-based AUROC (equivalent to sklearn roc_auc_score, ~20x faster for bootstrap)."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    # Assign average ranks for ties
    n = len(ps)
    ranks = np.arange(1.0, n + 1.0)
    # Handle ties only when present
    if np.any(ps[1:] == ps[:-1]):
        _, inv, cnt = np.unique(ps, return_inverse=True, return_counts=True)
        csum = np.cumsum(cnt)
        avg_r = csum - 0.5 * (cnt - 1.0)
        ranks = avg_r[inv]
    pos_rank_sum = ranks[ys == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg))


def _fast_auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Exact step-wise average precision (equivalent to sklearn average_precision_score)."""
    n_pos = int(y.sum())
    if n_pos == 0:
        return np.nan
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    ps = p[order]
    tps = np.cumsum(ys)
    # Keep last index of each distinct score threshold
    distinct = np.where(np.diff(ps))[0]
    thr_idx = np.r_[distinct, len(ps) - 1]
    tps_d = tps[thr_idx]
    prec = tps_d / (thr_idx + 1.0)
    rec = tps_d / n_pos
    d_rec = np.diff(np.r_[0.0, rec])
    return float(np.sum(d_rec * prec))


def cluster_bootstrap_metrics(
    pred_df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
    participant_level: bool = False,
) -> dict[str, Any]:
    """Compute AUROC & AUPRC with participant-level cluster bootstrap 95% CIs."""
    df = participant_aggregate(pred_df) if participant_level else pred_df
    y = df["y_true"].to_numpy(dtype=int)
    p = df["y_prob"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return {"n_subj": df["case_id"].nunique(), "n_rows": len(df),
                "n_pos": int(y.sum()), "prevalence": float(y.mean()) if len(y) else np.nan,
                "auroc": np.nan, "auroc_lo": np.nan, "auroc_hi": np.nan,
                "auprc": np.nan, "auprc_lo": np.nan, "auprc_hi": np.nan}

    auroc = float(roc_auc_score(y, p))
    auprc = float(average_precision_score(y, p))

    # Group positional indices by unique participant case_id (fast numpy indexing)
    df_reset = df.reset_index(drop=True)
    y_arr = df_reset["y_true"].to_numpy(dtype=int)
    p_arr = df_reset["y_prob"].to_numpy(dtype=float)
    clusters = [grp.index.to_numpy() for _, grp in df_reset.groupby("case_id", sort=True)]
    n_cl = len(clusters)
    rng = np.random.default_rng(seed)
    aucs, prcs = [], []
    if participant_level or len(df_reset) == n_cl:
        # 1 row per participant: pure integer indexing
        for _ in range(n_boot):
            pick = rng.integers(0, n_cl, size=n_cl)
            yb, pb = y_arr[pick], p_arr[pick]
            if yb.min() == yb.max():
                continue
            aucs.append(_fast_auroc(yb, pb))
            prcs.append(_fast_auprc(yb, pb))
    else:
        for _ in range(n_boot):
            pick = rng.integers(0, n_cl, size=n_cl)
            idx = np.concatenate([clusters[i] for i in pick])
            yb, pb = y_arr[idx], p_arr[idx]
            if yb.min() == yb.max():
                continue
            aucs.append(_fast_auroc(yb, pb))
            prcs.append(_fast_auprc(yb, pb))

    return {
        "n_subj": n_cl,
        "n_rows": len(df),
        "n_pos": int(y.sum()),
        "prevalence": float(y.mean()),
        "auroc": auroc,
        "auroc_lo": float(np.percentile(aucs, 2.5)) if aucs else np.nan,
        "auroc_hi": float(np.percentile(aucs, 97.5)) if aucs else np.nan,
        "auprc": auprc,
        "auprc_lo": float(np.percentile(prcs, 2.5)) if prcs else np.nan,
        "auprc_hi": float(np.percentile(prcs, 97.5)) if prcs else np.nan,
    }


def operating_point_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, target_spec: float | None = None, target_sens: float | None = None
) -> dict[str, float]:
    """Evaluate sensitivity, specificity, PPV, NPV at a target specificity or sensitivity."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    if target_spec is not None:
        valid = np.where(spec >= target_spec)[0]
        idx = valid[np.argmax(tpr[valid])] if len(valid) else int(np.argmin(np.abs(spec - target_spec)))
    elif target_sens is not None:
        valid = np.where(tpr >= target_sens)[0]
        idx = valid[np.argmax(spec[valid])] if len(valid) else int(np.argmin(np.abs(tpr - target_sens)))
    else:
        idx = int(np.argmax(tpr + spec - 1.0))

    t = float(thr[idx])
    yhat = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()
    return {
        "threshold": t,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
    }


def calibration_summary(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8, strategy: str = "uniform"
) -> dict[str, Any]:
    """Compute Brier score, Expected Calibration Error (ECE), and binned calibration curve."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    brier = float(brier_score_loss(y_true, y_prob))
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos, counts = [], [], []
    ece = 0.0
    n = len(y_true)
    for idx_b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        is_last = idx_b == len(edges) - 2
        mask = (y_prob >= lo) & (y_prob <= hi if is_last else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(y_prob[mask].mean())
        fp = float(y_true[mask].mean())
        mean_pred.append(mp)
        frac_pos.append(fp)
        counts.append(cnt)
        ece += (cnt / n) * abs(fp - mp)
    return {
        "brier": brier,
        "ece": float(ece),
        "mean_pred": np.asarray(mean_pred),
        "frac_pos": np.asarray(frac_pos),
        "counts": np.asarray(counts),
    }


def decision_curve_net_benefit(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clinical Decision Curve Analysis net benefit for model and treat-all."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    prev = y_true.mean()
    nb_model = np.zeros_like(thresholds, dtype=float)
    nb_all = np.zeros_like(thresholds, dtype=float)
    for i, pt in enumerate(thresholds):
        w = pt / max(1.0 - pt, 1e-9)
        yhat = (y_prob >= pt).astype(int)
        tp = ((yhat == 1) & (y_true == 1)).sum()
        fp = ((yhat == 1) & (y_true == 0)).sum()
        nb_model[i] = (tp / n) - (fp / n) * w
        nb_all[i] = prev - (1.0 - prev) * w
    return nb_model, nb_all


def agreement_metrics(y_ref: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """Compute Cohen's kappa, sensitivity, specificity, PPV, NPV between two binary labels."""
    mask = (~np.isnan(y_ref)) & (~np.isnan(y_test))
    a = y_ref[mask].astype(int)
    b = y_test[mask].astype(int)
    tn, fp, fn, tp = confusion_matrix(a, b, labels=[0, 1]).ravel()
    return {
        "n": int(len(a)),
        "kappa": float(cohen_kappa_score(a, b)),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
        "agreement": (tp + tn) / max(len(a), 1),
    }


def smd_continuous(a: pd.Series, b: pd.Series) -> float:
    x = a.dropna().to_numpy(dtype=float)
    y = b.dropna().to_numpy(dtype=float)
    if len(x) < 2 or len(y) < 2:
        return np.nan
    sp = np.sqrt(0.5 * (x.var(ddof=1) + y.var(ddof=1)))
    return float(abs(x.mean() - y.mean()) / sp) if sp > 0 else 0.0


def smd_binary(p1: float, p2: float) -> float:
    denom = np.sqrt(0.5 * (p1 * (1.0 - p1) + p2 * (1.0 - p2)))
    return float(abs(p1 - p2) / denom) if denom > 0 else 0.0
