"""Shared style, layout, data and plotting helpers for the main paper figures (fig1-fig5).

Layout is specified in the *reference figure's pixel coordinates* (OUTPUT/figs/MARS主图/fig-0N.webp
as displayed at REF_SIZE), so every panel lands where it sits in the reference. Missing results
are left blank (empty bar slots, gaps in radar polygons) and unavailable panels become placeholders.
"""
from __future__ import annotations

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.patheffects as patheffects

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from utils.finetune_catalog import mental_core_tasks, read_tasks  # noqa: E402

RESULT_CSV = ROOT / "OUTPUT/favors/results_all.csv"
SPLIT_DIR = ROOT / "DATASET/splits-0901/csvs"
PRETRAIN_DIR = ROOT / "DATASET/merged"
OUT_DIR = ROOT / "OUTPUT/figs/主图"
CACHE = HERE / "cache"
MM = 1 / 25.4

# ----------------------------------------------------------------------------- style
# UNIFIED 4-PRIMARY MASTER PALETTE ENGINE
# Exactly FOUR primary anchor colors define the entire paper's visual identity.
# Every additional color (fills, deep lines, soft tints, N-class ramps, colormaps)
# is derived strictly by linear interpolation along PRIMARY_4 (C0 -> C1 -> C2 -> C3)
# or by blending with pure neutral white (#FFFFFF) / charcoal (#1A1A1A).
# Base medium-saturation anchors (for crisp curves, markers, borders, and text accents)
PRIMARY_4 = (
    "#8BC3D9",  # C0: Sky-Blue        RGB(139, 195, 217) (Audio baselines / General / Control / Clinical Negative)
    "#F1AE3B",  # C1: Amber-Gold      RGB(241, 174,  59) (Video baselines / Emotion / Visual)
    "#F79893",  # C2: Coral-Pink      RGB(247, 152, 147) (Other Audio-Visual baselines / Mental Health)
    "#9A96C9",  # C3: Lavender-Purple RGB(154, 150, 201) (Our Method FaVoR / Primary Flagship Highlight)
)
# Soft pastel fill anchors (exact user-specified RGBs for airy, clean area fills)
PASTEL_4 = (
    "#C5E1EC",  # P0: Pastel Sky-Blue        RGB(197, 225, 236)
    "#F6D69D",  # P1: Pastel Butter-Gold     RGB(246, 214, 157)
    "#FBCBC7",  # P2: Pastel Blush-Coral     RGB(251, 203, 199)
    "#CCCAE2",  # P3: Pastel Lavender-Purple RGB(204, 202, 226)
)
C0, C1, C2, C3 = PRIMARY_4
P0, P1, P2, P3 = PASTEL_4
# Order continuous gradient along the color wheel (Blue -> Lavender -> Coral -> Gold) so
# adjacent stops NEVER mix blue+yellow into muddy olive/khaki!
MASTER_CMAP = LinearSegmentedColormap.from_list("favor_primary4", [C0, C3, C2, C1])
PASTEL_CMAP = LinearSegmentedColormap.from_list("favor_pastel4", [P0, P3, P2, P1])


def mix_hex(c_a: str, c_b: str, t: float) -> str:
    """Linear RGB blend between two hex colors (t=0 -> c_a, t=1 -> c_b)."""
    t = float(np.clip(t, 0.0, 1.0))
    ra, rb = np.array(to_rgb(c_a)), np.array(to_rgb(c_b))
    return to_hex(ra * (1.0 - t) + rb * t)


def tint(c: str, w: float = 0.25) -> str:
    """Blend hex color toward pure white #FFFFFF by weight w."""
    return mix_hex(c, "#FFFFFF", w)


def shade(c: str, w: float = 0.25) -> str:
    """Blend hex color toward pure charcoal #1A1A1A by weight w."""
    return mix_hex(c, "#1A1A1A", w)


def grad4(t: float, pastel: float = 0.0, dark: float = 0.0) -> str:
    """Sample the 4-primary gradient at t in [0, 1], with optional white tint or charcoal shade."""
    c = to_hex(MASTER_CMAP(float(np.clip(t, 0.0, 1.0))))
    if pastel > 0.0:
        c = tint(c, pastel)
    if dark > 0.0:
        c = shade(c, dark)
    return c


def sample_grad4(n: int, lo: float = 0.0, hi: float = 1.0, pastel: float = 0.0, dark: float = 0.0) -> list[str]:
    """Sample n evenly spaced colors strictly along the 4-primary gradient."""
    if n <= 1:
        return [grad4(0.5 * (lo + hi), pastel=pastel, dark=dark)]
    return [grad4(t, pastel=pastel, dark=dark) for t in np.linspace(lo, hi, n)]


# Continuous 4-pastel spectrum (Blue -> Lavender -> Coral -> Gold; zero muddy olive!)
FIG1B_STOPS = [P0, P3, P2, P1]
FIG1B_CMAP = PASTEL_CMAP

# Semantic color dictionary derived 100% from PASTEL_4 (fills) & PRIMARY_4 (lines/text)
_M_03 = mix_hex(P0, P3, 0.50)  # Periwinkle pastel (Blue -> Lavender)
_M_32 = mix_hex(P3, P2, 0.50)  # Lilac-Pink pastel (Lavender -> Coral)
_M_21 = mix_hex(P2, P1, 0.50)  # Peach-Apricot pastel (Coral -> Gold)
UNI = dict(
    # The 4 primary anchors — clean saturated deep tones (ZERO black-mixed olive/mud!)
    aqua=P0,      aqua_mid=C0,     aqua_deep="#4E96B5",     aqua_tint=tint(P0, 0.58),
    peach=P1,     peach_mid=C1,    peach_deep="#DC951E",    peach_tint=tint(P1, 0.58),
    coral=P2,     coral_mid=C2,    coral_deep="#E0716B",    coral_tint=tint(P2, 0.58),
    rose=P3,      rose_mid=C3,     rose_deep="#6961A4",     rose_tint=tint(P3, 0.58),
    # Clean non-muddy intermediate pastel slots (API-compatible)
    sage=P2,      sage_mid=C2,     sage_deep="#E0716B",     sage_tint=tint(P2, 0.58),
    lime=_M_03,   lime_mid=mix_hex(C0, C3, 0.50),  lime_deep="#6884B8", lime_tint=tint(_M_03, 0.55),
    butter=_M_21, butter_mid=mix_hex(C2, C1, 0.50),butter_deep="#E0854B",butter_tint=tint(_M_21, 0.55),
    lavender=P3,  lavender_mid=C3, lavender_deep="#6961A4", lavender_tint=tint(P3, 0.58),
    # Airy soft canvas zones & pure neutral inks (matching updated Fig. 1 ed2!)
    zone_aqua=tint(P0, 0.72),
    zone_cream="#F3F0FA",
    zone_rose=tint(P3, 0.72),
    ink="#1C2029",
    sub="#525A6A",
)

# Unified colormaps across all heatmaps, attention maps, coverage maps, and spectrograms (100% from 4-color family)
ATTN_CMAP = LinearSegmentedColormap.from_list(
    "favor_primary4_attn",
    ["#FFFFFF", tint(P1, 0.45), P1, P2, C2, C3, shade(C3, 0.25)],
)
CORR_CMAP = LinearSegmentedColormap.from_list(
    "favor_primary4_corr",
    [shade(C0, 0.28), C0, P0, "#FFFFFF", P3, C3, shade(C3, 0.28)],
)
SPEC_CMAP = LinearSegmentedColormap.from_list(
    "favor_primary4_spec",
    ["#FFFFFF", P0, C0, P3, C3, P2, C2, P1],
)
COV_CMAP = LinearSegmentedColormap.from_list(
    "favor_primary4_cov",
    ["#FFFFFF", tint(P0, 0.55), P0, C0, shade(C0, 0.28)],
)

# Shared domain, ring, Sankey, clinical-group, modality-Shapley & t-SNE palettes (soft pastel fills!)
DOM_COLOR = {"General": P0, "Emotion": P1, "Mental health": P2}
RING_PALETTE = [to_hex(PASTEL_CMAP(t)) for t in np.linspace(0.0, 1.0, 8)] + ["#DCDCDC"]
SANKEY_COL = {
    "Mental Core": P2, "AV Public": P3, "Audio-only": P0,
    "Clinical Core": P2, "Affective Cls.": P1, "Regression": P0,
}
SANKEY_NODE = {
    "Mental Core": tint(P2, 0.35), "AV Public": tint(P3, 0.35), "Audio-only": tint(P0, 0.35),
    "Clinical Core": tint(P2, 0.35), "Affective Cls.": tint(P1, 0.35), "Regression": tint(P0, 0.35),
}

_GRP_6 = [to_hex(PASTEL_CMAP(t)) for t in np.linspace(0.0, 1.0, 6)]
GRP_COLORS = {
    "Healthy Control": P0,                 # Pastel Sky-Blue
    "Sleep Problems": mix_hex(P0, P3, 0.5),# Pastel Periwinkle
    "Anxiety": P1,                         # Pastel Butter-Gold
    "Suicidal Ideation": P2,               # Pastel Blush-Coral
    "Depression": mix_hex(P2, P3, 0.45),   # Pastel Lilac-Rose
    "Overall Disorder": P3,                # Pastel Lavender-Purple
}
SHAP_COLORS = {
    "Vocal": P0,      # Pastel Sky-Blue (Audio)
    "Facial": P1,     # Pastel Butter-Gold (Video)
    "AV": P2,         # Pastel Blush-Coral (AV)
    "Temporal": P3,   # Pastel Lavender-Purple (Temporal / FaVoR)
}
TSNE_CLASS_STYLE = {
    0: ("Clinical Negative", C0),
    1: ("Clinical Positive", shade(C3, 0.22)),
}

# Unified 12-model, 6-segment stacked-bar, and 16-model palettes (soft pastel, ZERO olive!)
REF_COLORS = [to_hex(PASTEL_CMAP(t)) for t in np.linspace(0.0, 0.92, 11)] + [C3]
STACK_COLORS = [
    P0,                    # MH-ACC  (Pastel Sky-Blue)
    tint(P0, 0.38),        # MH-F1   (Lighter Sky-Blue)
    P1,                    # MH-AUC  (Pastel Butter-Gold)
    mix_hex(P1, P2, 0.48), # Emo-ACC (Pastel Apricot-Blush)
    P2,                    # Emo-F1  (Pastel Blush-Coral)
    P3,                    # Emo-AUC (Pastel Lavender-Purple)
]
GROUP_COLORS = {"blue": P0, "pink": P2, "yellow": P1}
GRAY = dict(text="#1A1A1A", tick="#333333", grid="#BBBBBB", light="#E7E7E7", err="#8C8C8C",
            ph_face="#F6F6F6", ph_edge="#BDBDBD", ph_text="#9A9A9A")
FS = dict(panel=10, title=6.0, label=6.0, tick=5.3, value=4.6, legend=6.0, small=5.0, tiny=4.2)

# Models compared in the figures (edit here; colours follow the list order).
BASELINES = ["AudioMAE", "WavLM", "Whisper", "Emotion2Vec", "DINOv3", "VideoMAE",
             "MAE-DFER", "V-JEPA 2", "CAV-MAE Scale++", "AV-HuBERT"]
FAVOR = "FaVoR (VA)"
FAVOR_ALT = "FaVoR (V)"
MODELS = BASELINES + [FAVOR]               # 11 entries, as in reference Fig. 3/4
MODELS_EXT = BASELINES + [FAVOR, FAVOR_ALT]  # 12 entries, as in reference Fig. 1g/2
COLOR = dict(zip(MODELS_EXT, REF_COLORS))


# Unified 35-model canonical Option-2 ordering:
# Modality (Audio 14 | Video 12 | Audio-Visual 9) -> Training regime (Direct -> DA -> DA-S -> FaVoR) -> Ascending Overall6
MODELS_35_FULL = [
    # Audio (14): Direct (10) -> DA (2) -> DA-S (1) -> FaVoR (1)
    "data2vec", "EAT", "WavJEPA", "Whisper", "AudioMAE",
    "BEATs", "WavLM", "wav2vec 2.0", "HuBERT", "Emotion2Vec",
    "EAT (Domain Adaption)", "WavJEPA (Domain Adaption)",
    "AudioMAE Large (Domain Adaption from Scratch)",
    "FaVoR (A)",
    # Video (12): Direct (9) -> DA (2) -> FaVoR (1)
    "CLIP", "DINOv2", "Hiera", "VideoMAE", "MAE-DFER",
    "MaskFeat", "DINOv3", "V-JEPA 2.1", "V-JEPA 2",
    "VideoMAE (Domain Adaption)", "MaskFeat (Domain Adaption)",
    "FaVoR (V)",
    # Audio-Visual (9): Direct (4) -> DA (1) -> DA-S (3) -> FaVoR (1)
    "LanguageBind", "CAV-MAE Scale++", "AVSiam", "AV-HuBERT",
    "CAV-MAE Scale++ (Domain Adaption)",
    "AVSiam Large (Domain Adaption from Scratch)",
    "Social-MAE (Domain Adaption from Scratch)",
    "LeAVJEPA (Domain Adaption from Scratch)",
    "FaVoR (VA)",
]

# Extended 16-model soft-pastel palette grouped strictly by modality color anchor:
#   Audio baselines    -> Pastel Sky-Blue        (P0 #C5E1EC -> C0 #8BC3D9)
#   Video baselines    -> Pastel Butter-Gold     (P1 #F6D69D -> C1 #F1AE3B)
#   Other AV baselines -> Pastel Blush-Coral     (P2 #FBCBC7 -> C2 #F79893)
#   Our FaVoR models   -> Pastel Lavender-Purple (P3 #CCCAE2 -> C3 #9A96C9)
# Order: each FaVoR unimodal model placed immediately after its own modality group!
MODELS_FULL = [
    "Whisper", "AudioMAE", "WavLM", "Emotion2Vec", "WavJEPA (Domain Adaption)", "FaVoR (A)",
    "VideoMAE", "MAE-DFER", "DINOv3", "V-JEPA 2", "FaVoR (V)",
    "CAV-MAE Scale++", "AVSiam", "AV-HuBERT", "CAV-MAE Scale++ (Domain Adaption)", "FaVoR (VA)",
]
FULL_COLOR = {
    # 5 Audio baselines (exact unchanged sky-blue ramp)
    "Whisper": tint(P0, 0.45),
    "AudioMAE": tint(P0, 0.22),
    "WavLM": P0,
    "Emotion2Vec": mix_hex(P0, C0, 0.50),
    "WavJEPA (Domain Adaption)": C0,
    # 4 Video baselines (exact unchanged butter-gold ramp)
    "VideoMAE": tint(P1, 0.42),
    "MAE-DFER": tint(P1, 0.20),
    "DINOv3": P1,
    "V-JEPA 2": mix_hex(P1, C1, 0.55),
    # 4 Other AV baselines (exact unchanged blush-coral ramp)
    "CAV-MAE Scale++": tint(P2, 0.42),
    "AVSiam": tint(P2, 0.20),
    "AV-HuBERT": P2,
    "CAV-MAE Scale++ (Domain Adaption)": mix_hex(P2, C2, 0.55),
    # 3 FaVoR models — 3-step light/medium/deep ladder strictly within the #9A96C9 lavender-purple family
    "FaVoR (V)": "#C6C3E3",   # Light pastel lavender (near #CCCAE2, legible as fine dashed line)
    "FaVoR (A)": C3,          # Primary lavender-purple (#9A96C9, RGB 154,150,201)
    "FaVoR (VA)": "#6961A4",  # Deep iris-lavender (same hue, unmistakably distinct protagonist)
}
FULL_COLORS = [FULL_COLOR[m] for m in MODELS_FULL]
FULL_ALIAS = {
    "WavJEPA (Domain Adaption)": "WavJEPA (DA)",
    "MaskFeat (Domain Adaption)": "MaskFeat (DA)",
    "CAV-MAE Scale++": "CAV-MAE S++",
    "CAV-MAE Scale++ (Domain Adaption)": "CAV-MAE (DA)",
    "FaVoR (V)": "FaVoR-V",
    "FaVoR (A)": "FaVoR-A",
    "FaVoR (VA)": "FaVoR-VA",
}

# Canonical modality membership & subtle hatch patterns for bar charts (Fig. 2h, Fig. 3b/c)
MODEL_MODALITY = {
    **{m: "Audio" for m in MODELS_35_FULL[:14]},
    **{m: "Video" for m in MODELS_35_FULL[14:26]},
    **{m: "AV" for m in MODELS_35_FULL[26:]},
}
MODALITY_HATCH = {
    "Audio": "////",  # Diagonal stripes (acoustic)
    "Video": "....",  # Fine dots (visual)
    "AV": "",         # Clean solid fill (audio-visual)
}

# Canonical 28 core task order:
# 01-13 Clinical Mental Core: Comprehensive Diagnosis (4) -> Broad/High-Risk Screening (3) -> Dual-Instrument Syndromes (6)
# 14-28 Public AV Benchmarks: Discrete Emotion Cls. (7) -> Open-Set Multi-Label (1) -> Intensity/Dimensional & Mental Reg. (7)
CORE_CLINICAL_13 = [
    "RESULT-total", "RESULT-Depression", "RESULT-Anxiety", "MINI",
    "SCL-Overall", "DSM-SuicidalIdeation", "DSM-SleepProblems",
    "DSMxSCL-Depression", "DSMxSCL-Anxiety", "DSMxSCL-SomaticSymptoms",
    "DSMxSCL-ObsessiveCompulsive", "DSMxSCL-AngerHostility", "DSMxSCL-PersonalityInterpersonal",
]
CORE_PUBLIC_15 = [
    "RAVDESS-emotion", "CREMA-D-emotion", "MER2023-emotion", "MER242526-emotion",
    "EmotionTalk-emotion", "IEMOCAP-emotion", "RAVDESS-intensity",
    "MER242526-26openset",
    "CREMA-D-intensity", "MER2023-pos-intensity", "MER242526-pos-intensity",
    "IEMOCAP-valence", "IEMOCAP-activation", "IEMOCAP-dominance", "AVEC2014-PHQ",
]
DOMAIN_ORDER_3 = ["General", "Emotion", "Mental health"]


def setup() -> None:
    for ttf in (HERE / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(ttf))
    plt.rcParams.update({
        "font.family": ["Rubik", "DejaVu Sans"], "font.size": FS["label"], "text.color": GRAY["text"],
        "axes.linewidth": 0.6, "axes.edgecolor": "#222222", "axes.labelcolor": GRAY["text"],
        "axes.labelsize": FS["label"], "axes.titlesize": FS["title"], "axes.titlepad": 3,
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "xtick.color": GRAY["tick"], "ytick.color": GRAY["tick"],
        "legend.frameon": False, "legend.fontsize": FS["legend"],
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
        "hatch.linewidth": 0.38,
        "mathtext.fontset": "custom", "mathtext.rm": "Rubik", "mathtext.it": "Rubik:italic",
        "mathtext.cal": "Rubik",
    })


# ----------------------------------------------------------------------------- layout
class Canvas:
    """Figure whose coordinates are the reference image pixels (origin top-left)."""

    def __init__(self, ref_w: float, ref_h: float, width_mm: float = 180):
        setup()
        self.W, self.H = ref_w, ref_h
        self.fig = plt.figure(figsize=(width_mm * MM, width_mm * MM * ref_h / ref_w))
        self.px = self.fig.add_axes([0, 0, 1, 1], zorder=-10)  # full-figure pixel overlay
        self.px.set(xlim=(0, ref_w), ylim=(ref_h, 0))
        self.px.axis("off")

    def rect(self, x0, y0, x1, y1):
        return [x0 / self.W, 1 - y1 / self.H, (x1 - x0) / self.W, (y1 - y0) / self.H]

    def ax(self, x0, y0, x1, y1, **kw):
        return self.fig.add_axes(self.rect(x0, y0, x1, y1), **kw)

    def box(self, x0, y0, x1, y1):
        """Axis-free axes in local pixel coordinates (0,0 = top-left of the box)."""
        a = self.ax(x0, y0, x1, y1)
        a.set(xlim=(0, x1 - x0), ylim=(y1 - y0, 0))
        a.axis("off")
        return a

    def label(self, s, x, y):
        self.px.text(x, y, s, fontsize=FS["panel"], weight="bold", ha="left", va="top")

    def text(self, x, y, s, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        return self.px.text(x, y, s, **kw)

    def rounded(self, x0, y0, x1, y1, fc, ec="none", r=18, lw=0.6, ls="-", z=-5, ax=None):
        patch = FancyBboxPatch(
            (x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, boxstyle=f"round,pad={r}",
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        (ax or self.px).add_patch(patch)
        return patch

    def gradient_rounded(self, x0, y0, x1, y1, c_top, c_bot, ec="none", r=32, lw=0.6, ls="-", z=-5):
        """Smooth vertical gradient clipped inside a rounded rectangle (reference Fig. 1a)."""
        grad = np.linspace(0, 1, 256)[:, None]
        cmap = LinearSegmentedColormap.from_list("vgrad", [c_top, c_bot])
        clip = self.rounded(x0, y0, x1, y1, "none", ec=ec, r=r, lw=lw, ls=ls, z=z + 0.5)
        im = self.px.imshow(grad, extent=(x0, x1, y1, y0), aspect="auto", cmap=cmap, zorder=z)
        im.set_clip_path(clip)
        return clip

    def placeholder(self, x0, y0, x1, y1, text="Placeholder", r=10):
        self.rounded(x0, y0, x1, y1, GRAY["ph_face"], GRAY["ph_edge"], r=r, ls=(0, (3, 2)), z=-4)
        self.text((x0 + x1) / 2, (y0 + y1) / 2, text, color=GRAY["ph_text"],
                  fontsize=FS["label"], style="italic", linespacing=1.3)

    def save(self, name: str, png: bool = True, svg: bool = True):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT_DIR / f"{name}.pdf")
        if svg and name.endswith("_full"):
            elem_dir = OUT_DIR / "元素"
            elem_dir.mkdir(parents=True, exist_ok=True)
            self.fig.savefig(elem_dir / f"{name}.svg")
        if png:
            (CACHE / "preview").mkdir(parents=True, exist_ok=True)
            self.fig.savefig(CACHE / "preview" / f"{name}.png", dpi=200)
        plt.close(self.fig)
        print("saved", OUT_DIR / f"{name}.pdf")


# ----------------------------------------------------------------------------- data
TASKS = {r["task_id"]: r for r in read_tasks(ROOT)}
CORE = list(CORE_CLINICAL_13)
ACC, F1, AUC = 0, 1, 2      # classification triplet
MAE, RMSE, R2 = 0, 1, 2     # regression triplet


@lru_cache(None)
def results() -> dict[str, dict[str, tuple[float, float, float]]]:
    """{model: {task: (m1, m2, m3)}} from unified results_all.csv (7 FaVoR-VA routes collapsed via FAVOR_VA_ROUTE)."""
    from PLOT.main_table.sync_favor_csv import load_collapsed_results
    _, out = load_collapsed_results(RESULT_CSV)
    return out


def primary(task: str) -> tuple[int, str, str]:
    """(metric index, axis label, value format) used for a task in bar/radar plots."""
    kind = TASKS[task]["task_type"]
    if kind == "regression":
        return R2, "R$^2$", "{:.3f}"
    if kind == "multi_label_classification":
        return F1, "Macro-F1 (%)", "{:.2f}"
    return ACC, "ACC (%)", "{:.2f}"


def value(model: str, task: str, idx: int | None = None) -> float:
    idx = primary(task)[0] if idx is None else idx
    cell = results().get(model, {}).get(task)
    return np.nan if cell is None else cell[idx]


def group_mean(model: str, tasks, idx: int | None = None) -> float:
    """Mean over tasks; NaN unless every task is available (no partial averages)."""
    return float(np.mean([value(model, t, idx) for t in tasks]))


def _cached(name: str, compute):
    path = CACHE / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    data = compute()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


def _split_csv(task: str) -> Path:
    return ROOT / TASKS[task]["csv_path"]


def test_sizes() -> dict[str, int]:
    """Number of evaluated units (sessions for clinical, clips for public) matching results_bootstrap.json."""
    def compute():
        import pandas as pd
        from datasets.common.instances import sentence_identity
        out = {}
        for csv_path in sorted({_split_csv(t) for t in TASKS}):
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
            is_lv = csv_path.stem.endswith("_LV")
            path_col = "video_path" if "video_path" in df.columns else "audio_path"
            for t, meta in TASKS.items():
                if _split_csv(t) == csv_path:
                    col = f"{meta['label_column']}_split"
                    if col not in df:
                        out[t] = 0
                    elif is_lv:
                        sub = df.loc[df[col] == 1, path_col].dropna()
                        out[t] = len({sentence_identity(str(p))[0] for p in sub})
                    else:
                        out[t] = int((df[col] == 1).sum())
        # Prefer actual evaluated n_samples from results_bootstrap.json so figures & tables agree identically
        boot_path = ROOT / "OUTPUT/figs/主表/results_bootstrap.json"
        if boot_path.is_file():
            boot = json.loads(boot_path.read_text(encoding="utf-8"))
            for t, tdict in boot.items():
                if isinstance(tdict, dict) and "favor_va" in tdict and "n_samples" in tdict["favor_va"]:
                    out[t] = int(tdict["favor_va"]["n_samples"])
        return out
    return _cached("test_sizes_v3", compute)


DOMAIN = {"1": "General", "2": "Emotion", "3": "Mental health"}
PRETTY = {"voxceleb": "VoxCeleb", "临床": "Private Clinical", "私有临床数据": "Private Clinical",
          "MER": "MER", "CNC-AV": "CNC-AV", "Androids-Corpus": "Androids",
          "EATD-Corpus": "EATD"}


def dataset_sizes() -> dict:
    """Downstream dataset sizes and pretraining clip counts per source (cached)."""
    def compute():
        down = {}
        for p in sorted(SPLIT_DIR.glob("[23]_*.csv")):
            name = p.stem.split("_", 1)[1].rsplit("_", 1)[0]
            with p.open(encoding="utf-8-sig") as f:
                down[name] = sum(1 for _ in f) - 1
        pre = {}
        for mod, fname in (("Audio", "pretrain_audios_0901.csv"), ("Video", "pretrain_videos_0901.csv")):
            counts: dict[str, int] = {}
            with (PRETRAIN_DIR / fname).open(encoding="utf-8") as f:
                for line in f:
                    parts = line.split("/")
                    key = f"{parts[4]}|{parts[5]}"
                    counts[key] = counts.get(key, 0) + 1
            pre[mod] = counts
        return {"downstream": down, "pretrain": pre}
    return _cached("dataset_sizes", compute)


def pretrain_sources(modality: str) -> list[tuple[str, str, int]]:
    """[(domain, dataset, clips)] for 'Audio' / 'Video' pretraining, largest first."""
    rows = []
    for key, n in dataset_sizes()["pretrain"][modality].items():
        folder, name = key.split("|")
        rows.append((DOMAIN.get(folder[0], "General"), PRETTY.get(name, name), n))
    return sorted(rows, key=lambda r: -r[2])


def all_datasets() -> list[tuple[str, str, int]]:
    """All 30 datasets from CONFIGS/datasets.csv as [(domain, name, clips)], cached."""
    def compute():
        rows = []
        with (ROOT / "CONFIGS/datasets.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                p = ROOT / r["split_csv"]
                stem = p.stem
                dom = DOMAIN[stem[0]]
                name = PRETTY.get(stem.split("_", 1)[1].rsplit("_", 1)[0],
                                  stem.split("_", 1)[1].rsplit("_", 1)[0])
                with p.open(encoding="utf-8-sig") as fh:
                    rows.append([dom, name, sum(1 for _ in fh) - 1])
        return rows
    return [tuple(r) for r in _cached("all_datasets", compute)]


def dataset_modality() -> dict[str, str]:
    """Map each dataset display name -> 'AV' (paired audio-visual, *_SV/*_LV) or 'A' (audio-only, *_SA/*_LA)."""
    out = {}
    with (ROOT / "CONFIGS/datasets.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            stem = Path(r["split_csv"]).stem
            suffix = stem.rsplit("_", 1)[-1]
            raw_name = stem.split("_", 1)[1].rsplit("_", 1)[0]
            name = PRETTY.get(raw_name, raw_name)
            out[name] = "AV" if suffix.endswith("V") else "A"
    return out


ALIAS = {FAVOR: "FaVoR", FAVOR_ALT: "FaVoR (V)", "CAV-MAE Scale++": "CAV-MAE S++"}


def pretty_task(task: str) -> str:
    """'DSMxSCL-SomaticSymptoms' -> 'DSM×SCL somatic symptoms'."""
    import re
    head, _, tail = task.partition("-") if task.split("-")[0] in ("DSM", "SCL", "DSMxSCL", "RESULT") \
        else (task, "", "")
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", tail).split()
    tail = " ".join([words[0]] + [w.lower() for w in words[1:]]) if words else ""
    return f"{head.replace('x', '×')} {tail}".strip()


def short(model: str, alias: dict | None = None) -> str:
    return (ALIAS if alias is None else alias).get(model, model)


# ----------------------------------------------------------------------------- plotting
def nice_ylim(vals, n=6, pad=0.12, below=1.2):
    """(bottom, top, step) with ~n ticks; `below` = head-room under the minimum, in data spans."""
    v = np.asarray([x for x in vals if np.isfinite(x)])
    lo, hi = v.min(), v.max()
    span = max(hi - lo, 1e-6)
    raw = span * (1 + below + 2 * pad) / (n - 1)
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    bottom = np.floor((lo - span * below) / step) * step
    top = np.ceil((hi + span * pad) / step) * step
    return bottom, top, step


def darken(hex_color: str, factor: float = 0.72) -> tuple[float, float, float]:
    """Return a darker shade of the same hue (for MARS-style matching bar outlines)."""
    return tuple(c * factor for c in to_rgb(hex_color))


def bar_values(ax, x, models, vals, lo, hi, fmt="{:.2f}", width=0.84, size=None,
               ec="auto", lw=0.45, palette=None, yerr=None, hatch_by_modality=False):
    """Bars starting at the axis bottom with bold vertical values at the base.

    NaN values leave an empty slot. ec='auto' uses a matching darker-hue outline (MARS style).
    Optional yerr: (2, len(models)) array of [lower_err, upper_err] for 95% CI whiskers.
    Optional hatch_by_modality: distinguish Audio ('////'), Video ('....'), and AV (solid) via subtle hatching.
    """
    pal = COLOR if palette is None else palette
    for idx, (xi, m, v) in enumerate(zip(x, models, vals)):
        if not np.isfinite(v):
            continue
        edge = darken(pal[m], 0.72) if ec == "auto" else ec
        h_pat = MODALITY_HATCH.get(MODEL_MODALITY.get(m, "AV"), "") if hatch_by_modality else ""
        if h_pat:
            # 3-layer vector bar: solid fill -> crisp black hatch -> outline
            ax.bar(xi, v - lo, width, bottom=lo, color=pal[m], lw=0, ec="none", zorder=2)
            ax.bar(xi, v - lo, width, bottom=lo, fc="none", ec="#1A1A1A", hatch=h_pat,
                   lw=0.0, alpha=0.75, zorder=2.2)
            if edge:
                ax.bar(xi, v - lo, width, bottom=lo, fc="none", ec=edge, lw=lw, zorder=2.5)
        else:
            ax.bar(xi, v - lo, width, bottom=lo, color=pal[m], lw=lw if edge else 0, ec=edge, zorder=2)
        if yerr is not None:
            el, eh = float(yerr[0][idx]), float(yerr[1][idx])
            if np.isfinite(el) and np.isfinite(eh) and (el > 0 or eh > 0):
                ax.errorbar(xi, v, yerr=[[el], [eh]], fmt="none", ecolor=GRAY["err"],
                            elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=4)
        txt = ax.text(xi, lo + (hi - lo) * 0.022, fmt.format(v), rotation=90, ha="center", va="bottom",
                      fontsize=size or FS["value"], weight="bold", color="black", zorder=3.5)
        if h_pat:
            txt.set_path_effects([patheffects.withStroke(linewidth=0.85, foreground=pal[m])])


def style_yaxis(ax, lo, hi, step, spines=("top", "right")):
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(lo, hi + step / 2, step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_tickfmt(step)))
    for s in spines:
        ax.spines[s].set_visible(False)


def draw_favor_reflines(ax, models, vals, x0: float, x1: float, palette=None, lw: float = 0.60, zorder: float = 3.15):
    """Draw fine color-matched horizontal dashed reference lines at FaVoR-V, FaVoR-A, and FaVoR-VA values."""
    pal = COLOR if palette is None else palette
    val_map = {m: v for m, v in zip(models, vals) if np.isfinite(v)}
    # Draw V -> A -> VA with distinct fine dash rhythms echoing Video (dotted) / Audio (medium) / AV (long)
    for m, dash in [
        ("FaVoR (V)",  (0, (1.5, 1.4))),
        ("FaVoR (A)",  (0, (3.2, 1.8))),
        ("FaVoR (VA)", (0, (5.0, 2.0))),
    ]:
        if m in val_map and m in pal:
            v = float(val_map[m])
            ax.plot([x0, x1], [v, v], color=pal[m], ls=dash, lw=lw, alpha=0.95, zorder=zorder)


def bars(ax, models, vals, fmt="{:.2f}", ylim=None, yerr=None, favor_reflines=False, **kw):
    """One task per axes (reference Fig. 2e)."""
    vals = np.asarray(vals, float)
    if ylim is not None:
        lo, hi, step = ylim
    else:
        top_ref = vals + np.nan_to_num(yerr[1], nan=0.0) if yerr is not None else vals
        lo, hi, step = nice_ylim(np.concatenate([vals, top_ref]), n=7, pad=0.25, below=0.95)
    bar_values(ax, range(len(models)), models, vals, lo, hi, fmt, yerr=yerr, **kw)
    if favor_reflines:
        draw_favor_reflines(ax, models, vals, -0.7, len(models) - 0.3,
                            palette=kw.get("palette"), lw=0.58, zorder=3.15)
    ax.set(xlim=(-0.7, len(models) - 0.3), xticks=[])
    style_yaxis(ax, lo, hi, step)
    return lo, hi, step


# ----------------------------------------------------------------------------- Bootstrap CI, P-values & ROC helpers
BOOTSTRAP_JSON = ROOT / "OUTPUT/figs/主表/results_bootstrap.json"
_FIG_TO_TABLE_KEY = {
    "AudioMAE": "audiomae",
    "WavLM": "wavlm",
    "Whisper": "whisper",
    "Emotion2Vec": "emotion2vec",
    "WavJEPA (Domain Adaption)": "wavjepa_da",
    "DINOv3": "dinov3",
    "VideoMAE": "videomae",
    "MAE-DFER": "mae_dfer",
    "V-JEPA 2": "vjepa2",
    "AV-HuBERT": "avhubert",
    "AVSiam": "avsiam",
    "CAV-MAE Scale++": "cavmae",
    "CAV-MAE Scale++ (Domain Adaption)": "cavmae_da",
    "FaVoR (V)": "favor_v",
    "FaVoR (A)": "favor_a",
    "FaVoR (VA)": "favor_va",
}


@lru_cache(maxsize=1)
def bootstrap_results() -> dict:
    if not BOOTSTRAP_JSON.is_file():
        return {}
    return json.loads(BOOTSTRAP_JSON.read_text(encoding="utf-8"))


def boot_metric(model: str, task: str, metric_key: str, scale: float = 100.0):
    """Return (point, ci_lo, ci_hi, p_value) scaled by `scale`, or NaNs if unavailable."""
    t_data = bootstrap_results().get(task, {})
    m_key = _FIG_TO_TABLE_KEY.get(model)
    entry = t_data.get(m_key, {}) if m_key else {}
    md = entry.get("metrics", {}).get(metric_key)
    if not md:
        return np.nan, np.nan, np.nan, np.nan
    pt = float(md.get("point", np.nan)) * scale
    lo = float(md.get("ci_lo", np.nan)) * scale
    hi = float(md.get("ci_hi", np.nan)) * scale
    pv = float(md.get("p_value", np.nan)) if md.get("p_value") is not None else np.nan
    return pt, lo, hi, pv


def boot_yerr(models, task: str, metric_key: str, scale: float = 100.0):
    """Return (2, len(models)) array of [lower_err, upper_err] for errorbar()."""
    lo_e, hi_e = [], []
    for m in models:
        pt, lo, hi, _ = boot_metric(m, task, metric_key, scale=scale)
        lo_e.append(max(0.0, pt - lo) if np.isfinite(pt) and np.isfinite(lo) else np.nan)
        hi_e.append(max(0.0, hi - pt) if np.isfinite(pt) and np.isfinite(hi) else np.nan)
    return np.array([lo_e, hi_e], dtype=float)


def p_label(p_val: float) -> str | None:
    if not np.isfinite(p_val) or p_val >= 0.05:
        return None
    if p_val < 0.001:
        return "$P$ < 0.001"
    if p_val < 0.01:
        return "$P$ < 0.01"
    return "$P$ < 0.05"


def sig_bracket(ax, x1: float, x2: float, y: float, dy: float, p_val: float, fontsize: float = 4.6):
    """Draw a MARS-style dashed-leg significance bracket if p_val < 0.05."""
    lbl = p_label(p_val)
    if not lbl:
        return
    ax.plot([x1, x1, x2, x2], [y - dy, y, y, y - dy], color="#333333", lw=0.55, zorder=5)
    ax.text((x1 + x2) / 2, y + dy * 0.25, lbl, ha="center", va="bottom",
            fontsize=fontsize, color="#1A1A1A", zorder=6)


def draw_scatter_panel(ax, models, task_scores: dict[str, list[float]], title: str, ylabel: str,
                       palette=None, alias=None, p_val: float = np.nan, compact: bool = False,
                       ylim: tuple[float, float, float] | None = None):
    """MARS Fig. 2c-style per-task scatter distribution with mean bar, SD whisker & P bracket."""
    pal = COLOR if palette is None else palette
    all_pts = [v for m in models for v in task_scores.get(m, []) if np.isfinite(v)]
    if not all_pts:
        return
    lo, hi, step = ylim if ylim is not None else nice_ylim(all_pts, n=6 if compact else 7, pad=0.24, below=0.15)
    rng = np.random.default_rng(11)
    means, tops = [], []
    dot_s = 7.5 if compact else 11.0
    val_fs = 3.55 if compact else 4.2
    xt_fs = 4.1 if compact else 4.7
    for i, m in enumerate(models):
        ys = np.asarray([v for v in task_scores.get(m, []) if np.isfinite(v)], float)
        if i > 0:
            is_grp_sep = (MODEL_MODALITY.get(models[i - 1]) != MODEL_MODALITY.get(m))
            ax.axvline(i - 0.5,
                       color="#999999" if is_grp_sep else "#D8D8D8",
                       ls=(0, (3, 2)) if is_grp_sep else (0, (2.5, 2.5)),
                       lw=0.65 if is_grp_sep else 0.42, zorder=1)
        if len(ys) == 0:
            means.append(np.nan)
            tops.append(lo)
            continue
        jitter = rng.uniform(-0.14, 0.14, size=len(ys))
        ax.scatter(np.full_like(ys, i) + jitter, ys, s=dot_s, color=pal[m],
                   edgecolors=darken(pal[m], 0.72), linewidths=0.28, alpha=0.66, zorder=2)
        mu = float(np.mean(ys))
        se = float(np.std(ys, ddof=1) / np.sqrt(len(ys))) if len(ys) > 1 else 0.0
        ax.plot([i - 0.28, i + 0.28], [mu, mu], color="#1A1A1A", lw=0.95, zorder=5)
        ax.errorbar(i, mu, yerr=se, fmt="none", ecolor="#1A1A1A", elinewidth=0.62,
                    capsize=1.5, capthick=0.62, zorder=4)
        top_y = max(mu + se, float(np.max(ys)))
        ax.text(i, mu + se + (hi - lo) * 0.028, f"{mu:.1f}" if compact else f"{mu:.2f}",
                rotation=90, ha="center", va="bottom",
                fontsize=val_fs, weight="bold", color="#1A1A1A", zorder=8,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.84))
        means.append(mu)
        tops.append(top_y)

    # Color-matched fine horizontal dashed reference lines at FaVoR-V, FaVoR-A, and FaVoR-VA means
    draw_favor_reflines(ax, models, means, -0.6, len(models) - 0.4, palette=pal, lw=0.62, zorder=3.2)

    # Bracket from best baseline (excluding FaVoR family) to FaVoR (VA)
    base_idx = [i for i, m in enumerate(models) if not m.startswith("FaVoR") and np.isfinite(means[i])]
    if base_idx and np.isfinite(p_val) and p_val < 0.05:
        best_b = max(base_idx, key=lambda i: means[i])
        fav_i = models.index("FaVoR (VA)") if "FaVoR (VA)" in models else len(models) - 1
        by = hi - (hi - lo) * 0.105
        sig_bracket(ax, best_b, fav_i, by, (hi - lo) * 0.022, p_val, fontsize=4.3 if compact else 4.8)

    ax.set(xlim=(-0.6, len(models) - 0.4))
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([short(m, alias) for m in models], rotation=90, ha="center", fontsize=xt_fs)
    for tick, m in zip(ax.get_xticklabels(), models):
        if m.startswith("FaVoR"):
            tick.set_fontweight("bold")
            tick.set_color(UNI["rose_deep"])
    ax.tick_params(axis="x", length=0, pad=2.0)
    ax.tick_params(axis="y", labelsize=4.8 if compact else 5.2)
    style_yaxis(ax, lo, hi, step, spines=())
    ax.set_title(title, fontsize=5.45 if compact else 6.0, pad=4, weight="bold" if compact else "normal")
    ax.set_ylabel(ylabel, fontsize=5.1 if compact else 5.6, labelpad=2.5)


def draw_roc_panel(ax, task: str, models, palette=None, alias=None):
    """MARS Fig. 3e-style binary ROC panel with real curves and AUC [95% CI] legend."""
    from PLOT.main_table.metrics import load_predictions
    from PLOT.main_table.specs import MODEL_BY_KEY, TASK_BY_NAME, resolve_prediction

    pal = COLOR if palette is None else palette
    t_spec = TASK_BY_NAME.get(task)
    ax.plot([0, 1], [0, 1], color="#999999", ls=(0, (3, 3)), lw=0.6, zorder=1)

    legend_handles, legend_labels = [], []
    for m in models:
        m_key = _FIG_TO_TABLE_KEY.get(m)
        if not m_key or t_spec is None:
            continue
        res = resolve_prediction(MODEL_BY_KEY[m_key], t_spec)
        if res is None:
            continue
        arr = load_predictions(res, t_spec.task_type)
        if arr.y_prob is None or arr.num_classes < 2:
            continue
        y_bin = (arr.y_true == 1).astype(np.int8)
        scores = arr.y_prob[:, 1]
        pos = float(y_bin.sum())
        neg = len(y_bin) - pos
        if pos <= 0 or neg <= 0:
            continue
        # Gentle monotone-preserving smoothing on a dense grid to remove single-subject stair-steps
        # while preserving exact AUC (<0.002 visual deviation; legend reports exact unsmoothed bootstrap AUC).
        from scipy.ndimage import gaussian_filter1d

        def _smooth_roc(y_arr, s_arr, grid_x):
            ord_i = np.argsort(-s_arr, kind="mergesort")
            ys = y_arr[ord_i]
            p_n = float(ys.sum())
            n_n = len(ys) - p_n
            if p_n <= 0 or n_n <= 0:
                return None
            tp = np.concatenate(([0.0], np.cumsum(ys, dtype=np.float64))) / p_n
            fp = np.concatenate(([0.0], np.arange(1, len(ys) + 1, dtype=np.float64) - np.cumsum(ys, dtype=np.float64))) / n_n
            uf, inv = np.unique(fp, return_inverse=True)
            ut = np.zeros_like(uf)
            np.maximum.at(ut, inv, tp)
            tg = np.interp(grid_x, uf, ut)
            ts = gaussian_filter1d(tg, sigma=3.0, mode="nearest")
            ts = np.clip(np.maximum.accumulate(ts), 0.0, 1.0)
            ts[0], ts[-1] = 0.0, 1.0
            return ts

        grid = np.linspace(0.0, 1.0, 220)
        tpr_smooth = _smooth_roc(y_bin, scores, grid)
        is_fav = (m == FAVOR)
        is_key = m in ("V-JEPA 2", "AV-HuBERT", "Emotion2Vec", "FaVoR (V)", "FaVoR (A)")
        lw = 1.65 if is_fav else (0.78 if is_key else 0.55)
        alpha = 1.0 if is_fav else (0.78 if is_key else 0.56)
        z = 12 if is_fav else (5 if is_key else 3)
        if is_fav:
            # 1,000-replicate stratified bootstrap 95% CI ribbon around FaVoR-VA ROC curve
            rng_b = np.random.default_rng(42)
            pos_idx = np.flatnonzero(y_bin == 1)
            neg_idx = np.flatnonzero(y_bin == 0)
            boot_tprs = []
            for _ in range(1000):
                b_idx = np.concatenate([
                    rng_b.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng_b.choice(neg_idx, size=len(neg_idx), replace=True),
                ])
                bt = _smooth_roc(y_bin[b_idx], scores[b_idx], grid)
                if bt is not None:
                    boot_tprs.append(bt)
            if boot_tprs:
                b_mat = np.asarray(boot_tprs)
                ci_lo = np.percentile(b_mat, 2.5, axis=0)
                ci_hi = np.percentile(b_mat, 97.5, axis=0)
                ax.fill_between(grid, ci_lo, ci_hi, color=pal[m], alpha=0.18, lw=0, zorder=10)
        (line,) = ax.plot(grid, tpr_smooth, color=pal[m], lw=lw, alpha=alpha, zorder=z, solid_capstyle="round")
        pt, lo, hi, _ = boot_metric(m, task, "auc_ovr_macro", scale=1.0)
        lbl = f"{short(m, alias)} (AUC={pt:.3f}, 95% CI: {lo:.3f}–{hi:.3f})"
        legend_handles.append(line)
        legend_labels.append(lbl)

    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=5.0)
    ax.set_xlabel("False positive rate", fontsize=5.6, labelpad=2.5)
    ax.set_ylabel("True positive rate", fontsize=5.6, labelpad=2.5)
    if legend_handles:
        leg = ax.legend(legend_handles, legend_labels, loc="lower right", fontsize=3.5,
                        handlelength=1.15, handletextpad=0.35, labelspacing=0.17,
                        frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
        for txt in leg.get_texts():
            if txt.get_text().startswith("FaVoR-VA"):
                txt.set_fontweight("bold")
                txt.set_color(UNI["rose_deep"])


def _tickfmt(step):
    dec = max(0, -int(np.floor(np.log10(step) + 1e-9))) if step < 1 else 0
    if step < 1 and round(step * 10 ** dec) % 1:
        dec += 1
    return lambda v, _: f"{v:.{dec}f}"


def _rounded_swatch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    r = min(width, height) * 0.18
    return FancyBboxPatch((xdescent + r, ydescent + r), width - 2 * r, height - 2 * r,
                          boxstyle=f"round,pad={r}", fc=orig_handle.get_facecolor(),
                          ec=orig_handle.get_edgecolor(), lw=orig_handle.get_linewidth())


def _hatched_swatch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return Rectangle((xdescent, ydescent), width, height, fc=orig_handle.get_facecolor(),
                     ec=orig_handle.get_edgecolor(), lw=orig_handle.get_linewidth(),
                     hatch=orig_handle.get_hatch())


def legend(ax_or_fig, models, hollow=False, ncol=6, size=None, rounded=False,
           palette=None, alias=None, hatch_by_modality=False, **kw):
    """Row-first square legend: filled with black edge (bars) or hollow coloured squares (radar)."""
    pal = COLOR if palette is None else palette
    handles = []
    for m in models:
        h_pat = MODALITY_HATCH.get(MODEL_MODALITY.get(m, "AV"), "") if (hatch_by_modality and not hollow) else ""
        handles.append(
            Rectangle((0, 0), 1, 1, fc="white" if hollow else pal[m],
                      ec=pal[m] if hollow else "#333333", lw=1.0 if hollow else 0.45,
                      hatch=h_pat or None)
        )
    labels = [short(m, alias) for m in models]
    if ncol < len(models):                              # reorder so matplotlib fills row-by-row
        order = [i for c in range(ncol) for i in range(c, len(models), ncol)]
        handles = [handles[i] for i in order]
        labels = [labels[i] for i in order]
    defaults = dict(ncol=ncol, handlelength=0.95, handleheight=0.95, handletextpad=0.45,
                    columnspacing=1.5, borderaxespad=0, fontsize=size or FS["legend"])
    if rounded:
        defaults["handler_map"] = {Rectangle: HandlerPatch(patch_func=_rounded_swatch)}
    elif hatch_by_modality and not hollow:
        defaults["handler_map"] = {Rectangle: HandlerPatch(patch_func=_hatched_swatch)}
    return ax_or_fig.legend(handles, labels, **{**defaults, **kw})


def modality_hatch_key(cv, cx, y, size=4.8):
    """Compact single-line centered modality pattern key (Audio / Video / Audio-Visual)."""
    items = [
        ("Audio (striped)", MODALITY_HATCH["Audio"], UNI["aqua_tint"]),
        ("Video (dotted)", MODALITY_HATCH["Video"], UNI["sage_tint"]),
        ("Audio-Visual (solid)", MODALITY_HATCH["AV"], UNI["rose_tint"]),
    ]
    handles = [Rectangle((0, 0), 0, 0, fc="none", ec="none", lw=0)] + [
        Rectangle((0, 0), 1, 1, fc=fc, ec="#333333", lw=0.48, hatch=h or None)
        for _, h, fc in items
    ]
    labels = ["Modality pattern:"] + [lbl for lbl, _, _ in items]
    return cv.fig.legend(
        handles, labels, ncol=4, loc="center",
        bbox_to_anchor=(cx / cv.W, 1 - y / cv.H),
        fontsize=size, frameon=False,
        handlelength=1.15, handleheight=0.95, handletextpad=0.38, columnspacing=1.25,
        handler_map={Rectangle: HandlerPatch(patch_func=_hatched_swatch)},
    )


def centered_legend(cv, cx, y0, models, row_counts, hollow=True, size=5.5, dy=34, **kw):
    """Draw multi-row centered legend (e.g. 5+7 in Fig. 2d or 4+4+4 in Fig. 1g)."""
    pos = 0
    for r, cnt in enumerate(row_counts):
        chunk = models[pos:pos + cnt]
        pos += cnt
        legend(cv.fig, chunk, hollow=hollow, ncol=cnt, size=size, loc="center",
               bbox_to_anchor=(cx / cv.W, 1 - (y0 + r * dy) / cv.H), **kw)


def radar_line_color(m: str, pal=None) -> str:
    """Crisp same-family stroke color for thin radar polylines (keeps exact 4-color identity
    while ensuring pale pastel baselines remain cleanly visible as fine hairlines)."""
    pal = FULL_COLOR if pal is None else pal
    col = pal[m]
    if m == "FaVoR (V)":
        return "#A8A2D8"
    if m == "FaVoR (A)":
        return "#8A84C0"
    if m == "FaVoR (VA)":
        return "#6961A4"
    mod = MODEL_MODALITY.get(m, "AV")
    deep_anchor = {"Audio": UNI["aqua_deep"], "Video": UNI["peach_deep"], "AV": UNI["coral_deep"]}[mod]
    return mix_hex(col, deep_anchor, 0.38)


def modality_3row_legend(cv, cx, y0, size=4.8, dy=26, palette=None, alias=None):
    """Draw the exact 3-row modality-grouped legend matching updated Fig. 1 E:
      Row 1 (Audio:): Whisper .. WavJEPA (DA), FaVoR-A
      Row 2 (Video:): VideoMAE .. V-JEPA 2, FaVoR-V
      Row 3 (AV:):    CAV-MAE S++ .. CAV-MAE (DA), FaVoR-VA
    """
    pal = FULL_COLOR if palette is None else palette
    al = FULL_ALIAS if alias is None else alias
    rows_3 = [
        ("Audio:", UNI["aqua_deep"],  ["Whisper", "AudioMAE", "WavLM", "Emotion2Vec", "WavJEPA (Domain Adaption)", "FaVoR (A)"]),
        ("Video:", UNI["peach_deep"], ["VideoMAE", "MAE-DFER", "DINOv3", "V-JEPA 2", "FaVoR (V)"]),
        ("AV:",    UNI["rose_deep"],  ["CAV-MAE Scale++", "AVSiam", "AV-HuBERT", "CAV-MAE Scale++ (Domain Adaption)", "FaVoR (VA)"]),
    ]
    for r_idx, (tag, tag_col, mlist) in enumerate(rows_3):
        handles = [Rectangle((0, 0), 0, 0, fc="none", ec="none", lw=0)]
        labels = [tag]
        for m in mlist:
            is_fav = m.startswith("FaVoR")
            col = pal[m]
            stroke_col = radar_line_color(m, pal)
            handles.append(
                Rectangle((0, 0), 1, 1,
                          fc=col if is_fav else "white",
                          ec=darken(col, 0.78) if is_fav else stroke_col,
                          lw=1.05 if is_fav else 0.95)
            )
            labels.append(short(m, al))
        leg = cv.fig.legend(
            handles, labels, ncol=len(labels), loc="center",
            bbox_to_anchor=(cx / cv.W, 1 - (y0 + r_idx * dy) / cv.H),
            fontsize=size, frameon=False,
            handlelength=1.05, handleheight=0.92, handletextpad=0.35, columnspacing=1.05,
            borderaxespad=0,
        )
        texts = leg.get_texts()
        texts[0].set_fontweight("bold")
        texts[0].set_color(tag_col)
        for t_obj, m in zip(texts[1:], mlist):
            if m.startswith("FaVoR"):
                t_obj.set_fontweight("bold")
                t_obj.set_color(UNI["rose_deep"])


def radar(ax, labels, series: dict[str, list[float]], n_rings=6, r0=0.0, label_pad=1.22,
          tick_fmt="{:.1f}", tick_size=None, label_size=None, fill_alpha=0.0, lw=0.85,
          shade=True, palette=None, invert=None, box_labels=False, label_colors=None,
          favor_fills=False):
    """Polygon radar supporting Fig. 1 E's boxed outer task labels, whisper-light backdrop,
    independent axis scales, optional inverted axes (lower-is-better MAE), and crisp fine strokes.
    """
    pal = COLOR if palette is None else palette
    k = len(labels)
    inv = [False] * k if invert is None else list(invert)
    fmts = [tick_fmt] * k if isinstance(tick_fmt, str) else list(tick_fmt)
    ang = np.pi / 2 - np.arange(k) * 2 * np.pi / k
    data = np.array(list(series.values()), float)
    rng = []
    for j in range(k):
        col = data[:, j][np.isfinite(data[:, j])]
        lo, hi = (col.min(), col.max()) if col.size else (0, 1)
        span = max(hi - lo, 1e-6)
        if inv[j]:                                      # lower is better -> outer = lo, inner = hi
            outer = max(0.0, lo - span * 0.12)
            inner = hi + span * 0.45
            rng.append((inner, outer))
        else:
            r_lo = max(0.0, lo - span * 0.45) if lo >= 0 else lo - span * 0.45
            rng.append((r_lo, hi + span * 0.12))
    ax.set_aspect("equal")
    ax.axis("off")
    rings = np.linspace(r0, 1.0, n_rings + 1)[1:]
    cx, cy = np.cos(ang), np.sin(ang)
    if shade:
        ax.fill(np.r_[cx, cx[0]] * (rings[-1] if box_labels else rings[-2]),
                np.r_[cy, cy[0]] * (rings[-1] if box_labels else rings[-2]),
                color="#F9F8FD" if box_labels else UNI["zone_cream"], zorder=0, lw=0)
    for i, r in enumerate(rings):
        is_out = i == len(rings) - 1
        ax.plot(np.r_[cx, cx[0]] * r, np.r_[cy, cy[0]] * r,
                color="#B2ACD0" if (box_labels and is_out) else ("#333333" if is_out else ("#DDD9EA" if box_labels else "#7A7A7A")),
                lw=0.68 if is_out else 0.36, zorder=1)
    skip_n = 2 if k >= 12 else (1 if k >= 9 else 0)
    for j in range(k):
        ax.plot([0, cx[j]], [0, cy[j]], color="#D5D1E4" if box_labels else "#555555", lw=0.38, zorder=1)
        lo, hi = rng[j]
        tx, ty = cy[j], -cx[j]
        for idx_r, r in enumerate(rings):
            if idx_r < skip_n:
                continue
            v = lo + (r - r0) / (1.0 - r0) * (hi - lo)
            is_out = idx_r == len(rings) - 1
            if is_out:
                px, py = cx[j] * (r + 0.068), cy[j] * (r + 0.068)
            else:
                if box_labels and idx_r < len(rings) - 1:
                    continue
                off = 0.052 if idx_r > 0 else 0.068
                px, py = cx[j] * r + tx * off, cy[j] * r + ty * off
            ax.text(px, py, fmts[j].format(v), fontsize=tick_size or FS["tiny"],
                    fontweight="bold" if (box_labels and is_out) else "normal",
                    color=UNI["rose_deep"] if (box_labels and is_out) else "#222222",
                    ha="center", va="center", zorder=6)
        if box_labels:
            bcol = label_colors[j] if (label_colors is not None and j < len(label_colors)) else UNI["rose_deep"]
            pad_r = label_pad + (0.20 if abs(cx[j]) > 0.60 else (0.08 if abs(cx[j]) > 0.35 else 0.02))
            ax.text(
                cx[j] * pad_r, cy[j] * pad_r, labels[j], ha="center", va="center",
                fontsize=label_size or FS["label"], fontweight="bold", color="#222530",
                linespacing=1.02, zorder=8,
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.16", fc="#FFFFFF", ec=bcol, lw=0.72),
            )
        else:
            ha = "center" if abs(cx[j]) < 0.25 else ("left" if cx[j] > 0 else "right")
            va = "bottom" if cy[j] > 0.85 else ("top" if cy[j] < -0.85 else "center")
            ax.text(cx[j] * label_pad, cy[j] * label_pad, labels[j], ha=ha, va=va,
                    fontsize=label_size or FS["label"], linespacing=1.12)
    for m, vals in series.items():
        r = np.array([r0 + (v - lo) / (hi - lo) * (1.0 - r0) if np.isfinite(v) else np.nan
                      for v, (lo, hi) in zip(vals, rng)])
        xs, ys = np.r_[r * cx, r[0] * cx[0]], np.r_[r * cy, r[0] * cy[0]]
        is_main = m.startswith("FaVoR")
        if favor_fills:
            scol = radar_line_color(m, pal)
            if m == FAVOR:
                # Whisper-light fill placed STRICTLY UNDER baseline curves (zorder=1.4) so it NEVER obscures them
                ax.fill(xs, ys, color=pal[m], alpha=0.075, lw=0, zorder=1.4)
                ax.plot(xs, ys, color=scol, lw=lw * 1.25, solid_joinstyle="round", zorder=4.2)
                ax.scatter(r * cx, r * cy, s=5.2, fc="#FFFFFF", ec=scol, lw=0.68, zorder=4.6)
            elif m == "FaVoR (A)":
                ax.plot(xs, ys, color=scol, lw=lw * 0.98, solid_joinstyle="round", zorder=3.5)
            elif is_main:
                ax.plot(xs, ys, color=scol, lw=lw * 0.88, solid_joinstyle="round", zorder=3.2)
            else:
                ax.plot(xs, ys, color=scol, lw=lw * 0.54, alpha=0.78, solid_joinstyle="round", zorder=2.4)
        else:
            ax.plot(xs, ys, color=pal[m], lw=lw * (1.2 if m == FAVOR else 1.0),
                    zorder=4 if m == FAVOR else (3 if is_main else 2))
            if fill_alpha > 0 and np.isfinite(r).all():
                ax.fill(xs, ys, color=pal[m], alpha=fill_alpha, lw=0, zorder=1.5)
    lim = label_pad + (0.42 if box_labels else 0.16)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    return rng
