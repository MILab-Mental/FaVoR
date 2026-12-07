"""Model, task, metric, and prediction-file path specifications for the 35x28 main tables."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
BASELINES_FT = ROOT / "OUTPUT/baselines/finetune"
FAVORS_ROOT = ROOT / "OUTPUT/favors"
RESULTS_ROOT = ROOT / "OUTPUT/figs/结果图表"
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


# 28 tasks ordered logically:
# 01-13 Private clinical mental health (RESULT first, ordered by clinical importance)
# 14    Public mental health (AVEC2014-PHQ)
# 15-22 Public affective classification (7 single-label + 1 multi-label)
# 23-28 Public affective regression (6 continuous tasks)
TASKS: tuple[TaskSpec, ...] = (
    # Private clinical mental health (13)
    TaskSpec("RESULT-total", "mental", "classification", "RESULT-total"),
    TaskSpec("RESULT-Depression", "mental", "classification", "RESULT-Depression"),
    TaskSpec("RESULT-Anxiety", "mental", "classification", "RESULT-Anxiety"),
    TaskSpec("MINI", "mental", "classification", "MINI"),
    TaskSpec("SCL-Overall", "mental", "classification", "SCL-Overall"),
    TaskSpec("DSM-SuicidalIdeation", "mental", "classification", "DSM-SuicidalIdeation"),
    TaskSpec("DSMxSCL-Depression", "mental", "classification", "DSMxSCL-Depression"),
    TaskSpec("DSMxSCL-Anxiety", "mental", "classification", "DSMxSCL-Anxiety"),
    TaskSpec("DSM-SleepProblems", "mental", "classification", "DSM-SleepProblems"),
    TaskSpec("DSMxSCL-SomaticSymptoms", "mental", "classification", "DSMxSCL-SomaticSymptoms"),
    TaskSpec("DSMxSCL-ObsessiveCompulsive", "mental", "classification", "DSMxSCL-ObsessiveCompulsive"),
    TaskSpec("DSMxSCL-AngerHostility", "mental", "classification", "DSMxSCL-AngerHostility"),
    TaskSpec("DSMxSCL-PersonalityInterpersonal", "mental", "classification", "DSMxSCL-PersonalityInterpersonal"),
    # Public mental health (1)
    TaskSpec("AVEC2014-PHQ", "ordinary", "regression", "AVEC2014-PHQ"),
    # Public affective classification (8)
    TaskSpec("CREMA-D-emotion", "ordinary", "classification", "CREMA-D-emotion"),
    TaskSpec("EmotionTalk-emotion", "ordinary", "classification", "EmotionTalk-emotion"),
    TaskSpec("IEMOCAP-emotion", "ordinary", "classification", "IEMOCAP-emotion"),
    TaskSpec("MER2023-emotion", "ordinary", "classification", "MER2023-emotion"),
    TaskSpec("MER242526-emotion", "ordinary", "classification", "MER242526-emotion"),
    TaskSpec("RAVDESS-emotion", "ordinary", "classification", "RAVDESS-emotion"),
    TaskSpec("RAVDESS-intensity", "ordinary", "classification", "RAVDESS-intensity"),
    TaskSpec("MER242526-26openset", "ordinary", "multilabel", "MER242526-26openset"),
    # Public affective regression (6)
    TaskSpec("CREMA-D-intensity", "ordinary", "regression", "CREMA-D-intensity"),
    TaskSpec("IEMOCAP-valence", "ordinary", "regression", "IEMOCAP-valence"),
    TaskSpec("IEMOCAP-activation", "ordinary", "regression", "IEMOCAP-activation"),
    TaskSpec("IEMOCAP-dominance", "ordinary", "regression", "IEMOCAP-dominance"),
    TaskSpec("MER2023-pos-intensity", "ordinary", "regression", "MER2023-pos-intensity"),
    TaskSpec("MER242526-pos-intensity", "ordinary", "regression", "MER242526-pos-intensity"),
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

# 35 models grouped cleanly by modality (Audio -> Video -> Audio-Visual)
MODELS: tuple[ModelSpec, ...] = (
    # Audio (14)
    ModelSpec("audiomae", "AudioMAE", "A", "baseline", "audiomae-base", "direct"),
    ModelSpec("audiomae_da", "AudioMAE Large (DA-Scratch)", "A", "baseline", "audiomae-large", "scratch-pretrained"),
    ModelSpec("wav2vec2", "wav2vec 2.0", "A", "baseline", "wav2vec2-large-lv60", "direct"),
    ModelSpec("wavlm", "WavLM", "A", "baseline", "wavlm-large", "direct"),
    ModelSpec("hubert", "HuBERT", "A", "baseline", "hubert-large-ll60k", "direct"),
    ModelSpec("wavjepa", "WavJEPA", "A", "baseline", "wavjepa-base", "direct"),
    ModelSpec("wavjepa_da", "WavJEPA (DA)", "A", "baseline", "wavjepa-base", "continued-pretrained"),
    ModelSpec("whisper", "Whisper", "A", "baseline", "whisper-large-v3", "direct"),
    ModelSpec("data2vec", "data2vec", "A", "baseline", "data2vec-audio-large", "direct"),
    ModelSpec("beats", "BEATs", "A", "baseline", "beats-iter3", "direct"),
    ModelSpec("eat", "EAT", "A", "baseline", "eat-large-20ep", "direct"),
    ModelSpec("eat_da", "EAT (DA)", "A", "baseline", "eat-large-20ep", "continued-pretrained"),
    ModelSpec("emotion2vec", "Emotion2Vec", "A", "baseline", "emotion2vec-plus-large", "direct"),
    ModelSpec("favor_a", "FaVoR (A)", "A", "favor", is_ours=True),
    # Video (12)
    ModelSpec("clip", "CLIP", "V", "baseline", "clip-vit-large-patch14", "direct"),
    ModelSpec("dinov2", "DINOv2", "V", "baseline", "dinov2-vit-large-patch14", "direct"),
    ModelSpec("dinov3", "DINOv3", "V", "baseline", "dinov3-vit-large-patch16", "direct"),
    ModelSpec("videomae", "VideoMAE", "V", "baseline", "videomae-vit-large-patch16", "direct"),
    ModelSpec("videomae_da", "VideoMAE (DA)", "V", "baseline", "videomae-vit-large-patch16", "continued-pretrained"),
    ModelSpec("hiera", "Hiera", "V", "baseline", "hiera-large-16x224", "direct"),
    ModelSpec("mae_dfer", "MAE-DFER", "V", "baseline", "mae-dfer-lgi-former", "direct"),
    ModelSpec("vjepa2_1", "V-JEPA 2.1", "V", "baseline", "vjepa2-1-vit-large-patch16-384", "direct"),
    ModelSpec("maskfeat", "MaskFeat", "V", "baseline", "maskfeat-mvit-large", "direct"),
    ModelSpec("maskfeat_da", "MaskFeat (DA)", "V", "baseline", "maskfeat-mvit-large", "continued-pretrained"),
    ModelSpec("vjepa2", "V-JEPA 2", "V", "baseline", "vjepa2-vit-large", "direct"),
    ModelSpec("favor_v", "FaVoR (V)", "V", "favor", is_ours=True),
    # Audio-Visual (9)
    ModelSpec("cavmae", "CAV-MAE Scale++", "VA", "baseline", "cav-mae-scale-plus-plus", "direct"),
    ModelSpec("cavmae_da", "CAV-MAE Scale++ (DA)", "VA", "baseline", "cav-mae-scale-plus-plus", "continued-pretrained"),
    ModelSpec("avsiam", "AVSiam", "VA", "baseline", "avsiam-base-plus", "direct"),
    ModelSpec("avsiam_da", "AVSiam Large (DA-Scratch)", "VA", "baseline", "avsiam-large", "scratch-pretrained"),
    ModelSpec("languagebind", "LanguageBind", "VA", "baseline", "languagebind-audio-large-video-large-v1-5", "direct"),
    ModelSpec("avhubert", "AV-HuBERT", "VA", "baseline", "av-hubert-large", "direct"),
    ModelSpec("socialmae_da", "Social-MAE (DA-Scratch)", "VA", "baseline", "social-mae", "scratch-pretrained"),
    ModelSpec("leavjepa_da", "LeAVJEPA (DA-Scratch)", "VA", "baseline", "leavjepa-large", "scratch-pretrained"),
    ModelSpec("favor_va", "FaVoR (VA)", "VA", "favor", is_ours=True),
)

MODEL_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in MODELS}

_FAVOR_VA_ROUTE_DIRS: dict[str, tuple[str, ...]] = {
    "anxiety-best": ("finetune_va/mental-transfer/{task}/anxiety-best",),
    "depression-best": ("finetune_va/mental-transfer/{task}/depression-best",),
    "total-best": (
        "finetune_va/mental-transfer/{task}/total-best",
        "finetune_va/ordinary/{task}/total-best-b16",
    ),
    "v2_core": ("p1_eval/v2_core/{task}",),
    "v2_leakctrl": ("p1_eval/v2_leakctrl/{task}",),
    "v2_p2_30k": ("p2_eval/v2_30k/{task}",),
}

_FAVOR_VA_BEST_CACHE: Optional[dict[str, str]] = None


def _parse_primary_score(cell: str, task_type: str) -> Optional[float]:
    """Parse primary selection score (AUROC for cls/ml, R2 for reg) from a/b/c cell."""
    cleaned = re.sub(r"\*", "", (cell or "").strip())
    if not cleaned or cleaned in ("-/-/-", "---", "N/A"):
        return None
    parts = cleaned.split("/")
    if len(parts) < 3:
        return None
    try:
        return float(parts[2])
    except ValueError:
        return None


def _favor_va_best_routes() -> dict[str, str]:
    """Select the exact winning FaVoR (VA) route per task from FAVOR结果.csv."""
    global _FAVOR_VA_BEST_CACHE
    if _FAVOR_VA_BEST_CACHE is not None:
        return _FAVOR_VA_BEST_CACHE
    best: dict[str, tuple[float, str]] = {}
    fav_csv = RESULTS_ROOT / "FAVOR结果.csv"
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
                    score = _parse_primary_score(cell, task.task_type)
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
        if task.scope == "mental":
            exp = "jepa-2to6s-instance8-attention"
        elif task.task_type == "regression":
            exp = "favor-2to6s-layer-weighted"
        else:
            exp = "favor-2to6s"
        p = FAVORS_ROOT / "finetune_a" / task.scope / task.name / exp / "logs/eval_best_predict.csv"
        return ResolvedPred(p, route_note=exp) if p.is_file() else None

    if model.key == "favor_v":
        if task.scope == "mental":
            exp = "instance-sentences8"
        elif task.task_type == "regression":
            exp = "FaVoR-112px-48f-8fps-e5-layer-weighted"
        else:
            exp = "FaVoR-112px-48f-8fps-e5"
        p = FAVORS_ROOT / "finetune_v" / task.scope / task.name / exp / "logs/eval_best_predict.csv"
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
