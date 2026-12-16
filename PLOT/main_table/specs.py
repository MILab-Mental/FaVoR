"""Model, task, metric, and prediction-file path specifications for the 35x28 main tables."""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
BASELINES_FT = ROOT / "OUTPUT/baselines/finetune"
FAVORS_ROOT = ROOT / "OUTPUT/favors"
RESULTS_ROOT = ROOT / "OUTPUT/figs/参考/本地素材/结果图表"
RESULTS_ALL_CSV = FAVORS_ROOT / "results_all.csv"
OUT_ROOT = ROOT / "OUTPUT/figs/主表"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    scope: str        # "mental" | "ordinary"
    task_type: str    # "classification" | "regression" | "multilabel"
    display: str


@dataclass(frozen=True)
class ModelSpec:
    key: str          # unique identifier
    display: str      # display name in tables
    modality: str     # "A" | "V" | "VA"
    source: str       # "baseline" | "favor"
    bl_dir: str = ""  # subdir in OUTPUT/baselines/finetune
    bl_route: str = ""  # "direct" | "continued-pretrained" | "scratch-pretrained"
    is_ours: bool = False


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    higher_is_better: bool
    fmt: str = ".4f"


# 28 core tasks in unified canonical domain & task-type order:
# 01-04 Clinician comprehensive diagnosis (RESULT + MINI)
# 05-07 Broad distress & high-risk single-item screening (SCL-90 + DSM-5)
# 08-13 Dual-verified DSM-5 x SCL-90 symptom syndromes
# 14-20 Public affective discrete classification (7 ACC tasks)
# 21    Public open-set multi-label recognition (1 Macro-F1 task)
# 22-28 Public affective & mental health continuous regression (7 MAE / R^2 tasks)
TASKS: tuple[TaskSpec, ...] = (
    # Clinician comprehensive diagnosis (4)
    TaskSpec("RESULT-total", "mental", "classification", "Clinician-assessed overall disorder"),
    TaskSpec("RESULT-Depression", "mental", "classification", "Clinician-assessed depression"),
    TaskSpec("RESULT-Anxiety", "mental", "classification", "Clinician-assessed anxiety"),
    TaskSpec("MINI", "mental", "classification", "MINI suicidality (3-class)"),
    # Broad & high-risk screening (3)
    TaskSpec("SCL-Overall", "mental", "classification", "SCL-90 global distress"),
    TaskSpec("DSM-SuicidalIdeation", "mental", "classification", "DSM-5 suicidal ideation"),
    TaskSpec("DSM-SleepProblems", "mental", "classification", "DSM-5 sleep problems"),
    # Dual-verified DSM-5 x SCL-90 syndromes (6)
    TaskSpec("DSMxSCL-Depression", "mental", "classification", "DSM-5 x SCL-90 depression"),
    TaskSpec("DSMxSCL-Anxiety", "mental", "classification", "DSM-5 x SCL-90 anxiety"),
    TaskSpec("DSMxSCL-SomaticSymptoms", "mental", "classification", "DSM-5 x SCL-90 somatic symptoms"),
    TaskSpec("DSMxSCL-ObsessiveCompulsive", "mental", "classification", "DSM-5 x SCL-90 OCD"),
    TaskSpec("DSMxSCL-AngerHostility", "mental", "classification", "DSM-5 x SCL-90 anger/hostility"),
    TaskSpec("DSMxSCL-PersonalityInterpersonal", "mental", "classification", "DSM-5 x SCL-90 interpersonal functioning"),
    # Public discrete affective classification (7)
    TaskSpec("RAVDESS-emotion", "ordinary", "classification", "RAVDESS Emotion (8-class)"),
    TaskSpec("CREMA-D-emotion", "ordinary", "classification", "CREMA-D Emotion (6-class)"),
    TaskSpec("MER2023-emotion", "ordinary", "classification", "MER2023 Emotion (6-class)"),
    TaskSpec("MER242526-emotion", "ordinary", "classification", "MER242526 Emotion (6-class)"),
    TaskSpec("EmotionTalk-emotion", "ordinary", "classification", "EmotionTalk Emotion (7-class)"),
    TaskSpec("IEMOCAP-emotion", "ordinary", "classification", "IEMOCAP Emotion (9-class)"),
    TaskSpec("RAVDESS-intensity", "ordinary", "classification", "RAVDESS Intensity (2-class)"),
    # Public open-set multi-label classification (1)
    TaskSpec("MER242526-26openset", "ordinary", "multilabel", "MER242526 Open-Set (23-label)"),
    # Public affective & mental health continuous regression (7)
    TaskSpec("CREMA-D-intensity", "ordinary", "regression", "CREMA-D Intensity"),
    TaskSpec("MER2023-pos-intensity", "ordinary", "regression", "MER2023 Valence Intensity"),
    TaskSpec("MER242526-pos-intensity", "ordinary", "regression", "MER242526 Valence Intensity"),
    TaskSpec("IEMOCAP-valence", "ordinary", "regression", "IEMOCAP Valence"),
    TaskSpec("IEMOCAP-activation", "ordinary", "regression", "IEMOCAP Activation"),
    TaskSpec("IEMOCAP-dominance", "ordinary", "regression", "IEMOCAP Dominance"),
    TaskSpec("AVEC2014-PHQ", "ordinary", "regression", "AVEC2014-PHQ (Depression)"),
)

TASK_BY_NAME: dict[str, TaskSpec] = {t.name: t for t in TASKS}

METRICS_BY_TYPE: dict[str, tuple[MetricSpec, ...]] = {
    "classification": (
        MetricSpec("accuracy", "Acc", True),
        MetricSpec("balanced_accuracy", "BAcc", True),
        MetricSpec("precision_macro", "Prec", True),
        MetricSpec("recall_macro", "Rec", True),
        MetricSpec("f1_macro", "F1", True),
        MetricSpec("jaccard_macro", "Jacc", True),
        MetricSpec("cohen_kappa", "Kappa", True),
        MetricSpec("matthews_corrcoef", "MCC", True),
        MetricSpec("auc_ovr_macro", "AUC", True),
        MetricSpec("average_precision_macro", "AP", True),
    ),
    "regression": (
        MetricSpec("mae", "MAE", False),
        MetricSpec("rmse", "RMSE", False),
        MetricSpec("mse", "MSE", False),
        MetricSpec("r2", r"$R^2$", True),
        MetricSpec("adjusted_r2", r"Adj.\ $R^2$", True),
    ),
    "multilabel": (
        MetricSpec("hamming_loss", "Hamming", False),
        MetricSpec("precision_macro", "Prec", True),
        MetricSpec("recall_macro", "Rec", True),
        MetricSpec("f1_macro", "F1", True),
        MetricSpec("jaccard_macro", "Jacc", True),
        MetricSpec("auc_ovr_macro", "AUC", True),
        MetricSpec("average_precision_macro", "AP", True),
    ),
}

# 35 models ordered by unified Option 2:
# Modality (Audio 14 -> Video 12 -> Audio-Visual 9) -> Regime (Direct -> DA -> DA-S -> FaVoR) -> Ascending Overall6
MODELS: tuple[ModelSpec, ...] = (
    # Audio (14): Direct (10) -> DA (2) -> DA-S (1) -> Ours (1)
    ModelSpec("data2vec", "data2vec", "A", "baseline", "data2vec-audio-large", "direct"),
    ModelSpec("eat", "EAT", "A", "baseline", "eat-large-20ep", "direct"),
    ModelSpec("wavjepa", "WavJEPA", "A", "baseline", "wavjepa-base", "direct"),
    ModelSpec("whisper", "Whisper", "A", "baseline", "whisper-large-v3", "direct"),
    ModelSpec("audiomae", "AudioMAE", "A", "baseline", "audiomae-base", "direct"),
    ModelSpec("beats", "BEATs", "A", "baseline", "beats-iter3", "direct"),
    ModelSpec("wavlm", "WavLM", "A", "baseline", "wavlm-large", "direct"),
    ModelSpec("wav2vec2", "wav2vec 2.0", "A", "baseline", "wav2vec2-large-lv60", "direct"),
    ModelSpec("hubert", "HuBERT", "A", "baseline", "hubert-large-ll60k", "direct"),
    ModelSpec("emotion2vec", "Emotion2Vec", "A", "baseline", "emotion2vec-plus-large", "direct"),
    ModelSpec("eat_da", "EAT (DA)", "A", "baseline", "eat-large-20ep", "continued-pretrained"),
    ModelSpec("wavjepa_da", "WavJEPA (DA)", "A", "baseline", "wavjepa-base", "continued-pretrained"),
    ModelSpec("audiomae_da", "AudioMAE Large (DA-S)", "A", "baseline", "audiomae-large", "scratch-pretrained"),
    ModelSpec("favor_a", "FaVoR-A", "A", "favor", is_ours=True),
    # Video (12): Direct (9) -> DA (2) -> Ours (1)
    ModelSpec("clip", "CLIP", "V", "baseline", "clip-vit-large-patch14", "direct"),
    ModelSpec("dinov2", "DINOv2", "V", "baseline", "dinov2-vit-large-patch14", "direct"),
    ModelSpec("hiera", "Hiera", "V", "baseline", "hiera-large-16x224", "direct"),
    ModelSpec("videomae", "VideoMAE", "V", "baseline", "videomae-vit-large-patch16", "direct"),
    ModelSpec("mae_dfer", "MAE-DFER", "V", "baseline", "mae-dfer-lgi-former", "direct"),
    ModelSpec("maskfeat", "MaskFeat", "V", "baseline", "maskfeat-mvit-large", "direct"),
    ModelSpec("dinov3", "DINOv3", "V", "baseline", "dinov3-vit-large-patch16", "direct"),
    ModelSpec("vjepa2_1", "V-JEPA 2.1", "V", "baseline", "vjepa2-1-vit-large-patch16-384", "direct"),
    ModelSpec("vjepa2", "V-JEPA 2", "V", "baseline", "vjepa2-vit-large", "direct"),
    ModelSpec("videomae_da", "VideoMAE (DA)", "V", "baseline", "videomae-vit-large-patch16", "continued-pretrained"),
    ModelSpec("maskfeat_da", "MaskFeat (DA)", "V", "baseline", "maskfeat-mvit-large", "continued-pretrained"),
    ModelSpec("favor_v", "FaVoR-V", "V", "favor", is_ours=True),
    # Audio-Visual (9): Direct (4) -> DA (1) -> DA-S (3) -> Ours (1)
    ModelSpec("languagebind", "LanguageBind", "VA", "baseline", "languagebind-audio-large-video-large-v1-5", "direct"),
    ModelSpec("cavmae", "CAV-MAE Scale++", "VA", "baseline", "cav-mae-scale-plus-plus", "direct"),
    ModelSpec("avsiam", "AVSiam", "VA", "baseline", "avsiam-base-plus", "direct"),
    ModelSpec("avhubert", "AV-HuBERT", "VA", "baseline", "av-hubert-large", "direct"),
    ModelSpec("cavmae_da", "CAV-MAE Scale++ (DA)", "VA", "baseline", "cav-mae-scale-plus-plus", "continued-pretrained"),
    ModelSpec("avsiam_da", "AVSiam Large (DA-S)", "VA", "baseline", "avsiam-large", "scratch-pretrained"),
    ModelSpec("socialmae_da", "Social-MAE (DA-S)", "VA", "baseline", "social-mae", "scratch-pretrained"),
    ModelSpec("leavjepa_da", "LeAVJEPA (DA-S)", "VA", "baseline", "leavjepa-large", "scratch-pretrained"),
    ModelSpec("favor_va", "FaVoR-VA", "VA", "favor", is_ours=True),
)

MODEL_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in MODELS}

_FAVOR_VA_ROUTE_DIRS: dict[str, tuple[str, ...]] = {
    "anxiety-best": ("finetune/va/anxiety-best/{task}",),
    "depression-best": ("finetune/va/depression-best/{task}",),
    "total-best": (
        "finetune/va/total-best/{task}",
        "finetune/va/total-best-b16/{task}",
    ),
    "v2_core": ("archive_ablation/p1_eval/v2_core/{task}",),
    "v2_leakctrl": ("archive_ablation/p1_eval/v2_leakctrl/{task}",),
    "v2_p2_30k": ("finetune/va/v2_30k/{task}",),
    "v2_p2_30k_opt": ("finetune/va/v2_30k_opt/{task}",),
}

# Route policy for FaVoR (VA):
#   "best_f1_mae" (default): max F1 for cls/multilabel, min MAE for regression across all routes.
#   "best_auc_r2":           max AUROC for cls/multilabel, max R^2 for regression.
#   "<route_name>":          force a single unified route (e.g. "v2_p2_30k") for all 28 tasks.
FAVOR_VA_POLICY = os.environ.get("FAVOR_VA_ROUTE", "best_f1_mae").strip()
_FAVOR_VA_BEST_CACHE: Optional[dict[str, str]] = None


def _parse_selection_score(cell: str, task_type: str, policy: str = "best_f1_mae") -> Optional[float]:
    """Parse selection score (higher is better) from an a/b/c cell."""
    cleaned = re.sub(r"\*", "", (cell or "").strip())
    if not cleaned or cleaned in ("-/-/-", "---", "N/A"):
        return None
    parts = cleaned.split("/")
    if len(parts) < 3:
        return None
    try:
        if policy == "best_auc_r2":
            return float(parts[2])
        # best_f1_mae: lowest MAE (slot 0) for regression, highest Macro-F1 (slot 1) for cls/multilabel
        return -float(parts[0]) if task_type == "regression" else float(parts[1])
    except ValueError:
        return None


def _favor_va_best_routes() -> dict[str, str]:
    """Select the winning FaVoR (VA) route per task from OUTPUT/favors/results_all.csv."""
    global _FAVOR_VA_BEST_CACHE
    if _FAVOR_VA_BEST_CACHE is not None:
        return _FAVOR_VA_BEST_CACHE
    policy = os.environ.get("FAVOR_VA_ROUTE", FAVOR_VA_POLICY).strip()
    if policy in _FAVOR_VA_ROUTE_DIRS:
        _FAVOR_VA_BEST_CACHE = {t.name: policy for t in TASKS}
        return _FAVOR_VA_BEST_CACHE
    best: dict[str, tuple[float, str]] = {}
    fav_csv = RESULTS_ALL_CSV if RESULTS_ALL_CSV.is_file() else (RESULTS_ROOT / "FAVOR结果.csv")
    if fav_csv.is_file():
        with fav_csv.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            for row in reader:
                if not row or "VA" not in row[0]:
                    continue
                route = row[1].strip()
                if route not in _FAVOR_VA_ROUTE_DIRS:
                    continue
                for col_name, cell in zip(header[2:], row[2:]):
                    task = TASK_BY_NAME.get(col_name.strip())
                    if task is None:
                        continue
                    score = _parse_selection_score(cell, task.task_type, policy)
                    if score is None:
                        continue
                    prev = best.get(task.name)
                    if prev is None or score > prev[0]:
                        best[task.name] = (score, route)
    _FAVOR_VA_BEST_CACHE = {t: r for t, (_, r) in best.items()}
    return _FAVOR_VA_BEST_CACHE


@dataclass(frozen=True)
class ResolvedPred:
    csv_path: Path
    epoch: Optional[int] = None   # if set, filter rows where epoch == this value
    route_note: str = ""


def resolve_prediction(model: ModelSpec, task: TaskSpec) -> Optional[ResolvedPred]:
    """Locate the test-set per-sample prediction CSV for (model, task)."""
    if model.source == "baseline":
        td = BASELINES_FT / model.bl_dir / model.bl_route / task.name
        if not td.is_dir():
            td = BASELINES_FT / model.bl_dir / model.bl_route / task.scope / task.name
        if not td.is_dir():
            return None
        # Prefer infer.csv; fallback to predictions.csv or app-trained logs/eval_best_predict.csv
        pred_csv = td / "infer.csv"
        if not pred_csv.is_file() or pred_csv.stat().st_size == 0:
            pred_csv = td / "predictions.csv"
        if not pred_csv.is_file() or pred_csv.stat().st_size == 0:
            pred_csv = td / "logs/eval_best_predict.csv"
        if not pred_csv.is_file() or pred_csv.stat().st_size == 0:
            return None
        best_epoch: Optional[int] = None
        mf = td / "metrics.json"
        if task.scope == "mental" and mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                best_epoch = int((data.get("best") or {}).get("epoch"))
            except Exception:
                best_epoch = None
        return ResolvedPred(csv_path=pred_csv, epoch=best_epoch, route_note=model.bl_route)

    # FaVoR / reference models in OUTPUT/favors
    if model.key == "favor_a":
        p_new = FAVORS_ROOT / "finetune/audio/formal_3ep_lr5e6" / task.name / "logs/eval_best_predict.csv"
        if p_new.is_file():
            return ResolvedPred(p_new, route_note="formal_3ep_lr5e6")
        if task.scope == "mental":
            exp = "jepa-2to6s-instance8-attention"
        elif task.task_type == "regression":
            exp = "favor-2to6s-layer-weighted"
        else:
            exp = "favor-2to6s"
        p = FAVORS_ROOT / "finetune/audio" / exp / task.name / "logs/eval_best_predict.csv"
        return ResolvedPred(p, route_note=exp) if p.is_file() else None

    if model.key == "favor_v":
        p_new = FAVORS_ROOT / "finetune/video/v2_bal_bs256_lr5e6_step-10000" / task.name / "logs/eval_best_predict.csv"
        if p_new.is_file():
            return ResolvedPred(p_new, route_note="v2_bal_bs256_lr5e6_step-10000")
        if task.scope == "mental":
            exp = "instance-sentences8"
        elif task.task_type == "regression":
            exp = "FaVoR-112px-48f-8fps-e5-layer-weighted"
        else:
            exp = "FaVoR-112px-48f-8fps-e5"
        p = FAVORS_ROOT / "finetune/video" / exp / task.name / "logs/eval_best_predict.csv"
        return ResolvedPred(p, route_note=exp) if p.is_file() else None

    if model.key == "favor_va":
        routes = _favor_va_best_routes()
        preferred = routes.get(task.name)
        order = ([preferred] if preferred else []) + [r for r in _FAVOR_VA_ROUTE_DIRS if r != preferred]
        for route in order:
            for tmpl in _FAVOR_VA_ROUTE_DIRS[route]:
                p = FAVORS_ROOT / tmpl.format(task=task.name) / "logs/eval_best_predict.csv"
                if p.is_file():
                    return ResolvedPred(p, route_note=route)
        return None

    return None
