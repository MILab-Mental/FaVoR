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
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from utils.finetune_catalog import mental_core_tasks, read_tasks  # noqa: E402

RESULT_CSV = ROOT / "OUTPUT/figs/结果图表/对比模型结果.csv"
SPLIT_DIR = ROOT / "DATASET/splits-0901/csvs"
PRETRAIN_DIR = ROOT / "DATASET/merged"
OUT_DIR = ROOT / "OUTPUT/figs/主图"
CACHE = HERE / "cache"
MM = 1 / 25.4

# ----------------------------------------------------------------------------- style
# Colours sampled from the reference figures.
REF_COLORS = ["#FCD595", "#FBF148", "#E1F1A1", "#9BD969", "#32CC6C", "#46D5C1",
              "#4595AD", "#C4ABE9", "#F391C8", "#F1B7B9", "#DF5951", "#F58B50"]
STACK_COLORS = ["#528FAD", "#72BCD5", "#AADCE0", "#FFE6B7", "#FFD06F", "#EF8A47"]
GROUP_COLORS = {"blue": "#A5C5D4", "pink": "#F2AFAA", "yellow": "#FFE2A6"}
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


# Extended 16-model palette & lineup for the full mental-health figures (fig*_full.py).
FULL_COLORS = [
    "#FCD595", "#FBF148", "#E6F29B", "#B5E37C", "#78D66D",   # 5 Audio (peach -> green)
    "#32CC6C", "#46D5C1", "#45A7C4", "#5C8EC4",              # 4 Video (emerald -> steel blue)
    "#9E9CE6", "#C4ABE9", "#E59AE0", "#F391C8",              # 4 AV incl. DA (indigo -> orchid/pink)
    "#F58B50", "#F1A6B0", "#DF5951",                         # 3 FaVoR (V, A, VA - orange/rose/crimson)
]
MODELS_FULL = [
    "AudioMAE", "WavLM", "Whisper", "Emotion2Vec", "WavJEPA (Domain Adaption)",
    "DINOv3", "VideoMAE", "MAE-DFER", "V-JEPA 2",
    "AV-HuBERT", "AVSiam", "CAV-MAE Scale++", "CAV-MAE Scale++ (Domain Adaption)",
    "FaVoR (V)", "FaVoR (A)", "FaVoR (VA)",
]
FULL_COLOR = dict(zip(MODELS_FULL, FULL_COLORS))
FULL_ALIAS = {
    "WavJEPA (Domain Adaption)": "WavJEPA (DA)",
    "CAV-MAE Scale++": "CAV-MAE S++",
    "CAV-MAE Scale++ (Domain Adaption)": "CAV-MAE (DA)",
}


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

    def save(self, name: str, png: bool = True):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT_DIR / f"{name}.pdf")
        if png:
            (CACHE / "preview").mkdir(parents=True, exist_ok=True)
            self.fig.savefig(CACHE / "preview" / f"{name}.png", dpi=200)
        plt.close(self.fig)
        print("saved", OUT_DIR / f"{name}.pdf")


# ----------------------------------------------------------------------------- data
TASKS = {r["task_id"]: r for r in read_tasks(ROOT)}
CORE = mental_core_tasks(ROOT)
ACC, F1, AUC = 0, 1, 2      # classification triplet
MAE, RMSE, R2 = 0, 1, 2     # regression triplet


@lru_cache(None)
def results() -> dict[str, dict[str, tuple[float, float, float]]]:
    """{model: {task: (m1, m2, m3)}}; cells such as '-/-/-' are dropped (=> missing)."""
    out: dict[str, dict] = {}
    with RESULT_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            model = row.pop("model").strip()
            out[model] = {}
            for task, cell in row.items():
                try:
                    out[model][task] = tuple(float(v) for v in cell.strip().strip("*").split("/"))
                except (ValueError, AttributeError):
                    pass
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
    """Number of test samples (split == 1) per task, read from the split CSVs."""
    def compute():
        import pandas as pd
        out = {}
        for csv_path in sorted({_split_csv(t) for t in TASKS}):
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
            for t, meta in TASKS.items():
                if _split_csv(t) == csv_path:
                    col = f"{meta['label_column']}_split"
                    out[t] = int((df[col] == 1).sum()) if col in df else 0
        return out
    return _cached("test_sizes", compute)


DOMAIN = {"1": "General", "2": "Emotion", "3": "Mental health"}
PRETTY = {"voxceleb": "VoxCeleb", "临床": "Private Clinical", "私有临床数据": "Private Clinical",
          "MER": "MER", "CNC-AV": "CNS-AV", "Androids-Corpus": "Androids",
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
               ec="auto", lw=0.45, palette=None):
    """Bars starting at the axis bottom with bold vertical values at the base.

    NaN values leave an empty slot. ec='auto' uses a matching darker-hue outline (MARS style).
    """
    pal = COLOR if palette is None else palette
    for xi, m, v in zip(x, models, vals):
        if not np.isfinite(v):
            continue
        edge = darken(pal[m], 0.72) if ec == "auto" else ec
        ax.bar(xi, v - lo, width, bottom=lo, color=pal[m], lw=lw if edge else 0, ec=edge, zorder=2)
        ax.text(xi, lo + (hi - lo) * 0.022, fmt.format(v), rotation=90, ha="center", va="bottom",
                fontsize=size or FS["value"], weight="bold", color="black", zorder=3)


def style_yaxis(ax, lo, hi, step, spines=("top", "right")):
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(lo, hi + step / 2, step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_tickfmt(step)))
    for s in spines:
        ax.spines[s].set_visible(False)


def bars(ax, models, vals, fmt="{:.2f}", ylim=None, **kw):
    """One task per axes (reference Fig. 2e)."""
    vals = np.asarray(vals, float)
    lo, hi, step = ylim or nice_ylim(vals, n=7, pad=0.22, below=0.95)
    bar_values(ax, range(len(models)), models, vals, lo, hi, fmt, **kw)
    ax.set(xlim=(-0.7, len(models) - 0.3), xticks=[])
    style_yaxis(ax, lo, hi, step)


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


def legend(ax_or_fig, models, hollow=False, ncol=6, size=None, rounded=False,
           palette=None, alias=None, **kw):
    """Row-first square legend: filled with black edge (bars) or hollow coloured squares (radar)."""
    pal = COLOR if palette is None else palette
    handles = [Rectangle((0, 0), 1, 1, fc="white" if hollow else pal[m],
                         ec=pal[m] if hollow else "#333333", lw=1.0 if hollow else 0.45)
               for m in models]
    labels = [short(m, alias) for m in models]
    if ncol < len(models):                              # reorder so matplotlib fills row-by-row
        order = [i for c in range(ncol) for i in range(c, len(models), ncol)]
        handles = [handles[i] for i in order]
        labels = [labels[i] for i in order]
    defaults = dict(ncol=ncol, handlelength=0.95, handleheight=0.95, handletextpad=0.45,
                    columnspacing=1.5, borderaxespad=0, fontsize=size or FS["legend"])
    if rounded:
        defaults["handler_map"] = {Rectangle: HandlerPatch(patch_func=_rounded_swatch)}
    return ax_or_fig.legend(handles, labels, **{**defaults, **kw})


def centered_legend(cv, cx, y0, models, row_counts, hollow=True, size=5.5, dy=34, **kw):
    """Draw multi-row centered legend (e.g. 5+7 in Fig. 2d or 4+4+4 in Fig. 1g)."""
    pos = 0
    for r, cnt in enumerate(row_counts):
        chunk = models[pos:pos + cnt]
        pos += cnt
        legend(cv.fig, chunk, hollow=hollow, ncol=cnt, size=size, loc="center",
               bbox_to_anchor=(cx / cv.W, 1 - (y0 + r * dy) / cv.H), **kw)


def radar(ax, labels, series: dict[str, list[float]], n_rings=6, r0=0.0, label_pad=1.22,
          tick_fmt="{:.1f}", tick_size=None, label_size=None, fill_alpha=0.0, lw=0.85,
          shade=True, palette=None, invert=None):
    """Polygon radar matching MARS Fig. 1g & 2d: spokes meet at center, beige inner fill,
    independent axis scales, optional inverted axes (lower-is-better MAE) and offset spoke ticks.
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
        ax.fill(np.r_[cx, cx[0]] * rings[-2], np.r_[cy, cy[0]] * rings[-2], color="#EFECE2",
                zorder=0, lw=0)
    for i, r in enumerate(rings):
        is_out = i == len(rings) - 1
        ax.plot(np.r_[cx, cx[0]] * r, np.r_[cy, cy[0]] * r,
                color="#333333" if is_out else "#7A7A7A", lw=0.65 if is_out else 0.4, zorder=1)
    skip_n = 2 if k >= 12 else (1 if k >= 9 else 0)
    for j in range(k):
        ax.plot([0, cx[j]], [0, cy[j]], color="#555555", lw=0.45, zorder=1)
        lo, hi = rng[j]
        tx, ty = cy[j], -cx[j]
        for idx_r, r in enumerate(rings):
            if idx_r < skip_n:
                continue
            v = lo + (r - r0) / (1.0 - r0) * (hi - lo)
            is_out = idx_r == len(rings) - 1
            if is_out:
                px, py = cx[j] * (r + 0.055), cy[j] * (r + 0.055)
            else:
                off = 0.052 if idx_r > 0 else 0.068
                px, py = cx[j] * r + tx * off, cy[j] * r + ty * off
            ax.text(px, py, fmts[j].format(v), fontsize=tick_size or FS["tiny"],
                    color="#222222", ha="center", va="center", zorder=6)
        ha = "center" if abs(cx[j]) < 0.25 else ("left" if cx[j] > 0 else "right")
        va = "bottom" if cy[j] > 0.85 else ("top" if cy[j] < -0.85 else "center")
        ax.text(cx[j] * label_pad, cy[j] * label_pad, labels[j], ha=ha, va=va,
                fontsize=label_size or FS["label"], linespacing=1.12)
    for m, vals in series.items():
        r = np.array([r0 + (v - lo) / (hi - lo) * (1.0 - r0) if np.isfinite(v) else np.nan
                      for v, (lo, hi) in zip(vals, rng)])
        xs, ys = np.r_[r * cx, r[0] * cx[0]], np.r_[r * cy, r[0] * cy[0]]
        is_main = m.startswith("FaVoR")
        ax.plot(xs, ys, color=pal[m], lw=lw * (1.2 if m == FAVOR else 1.0),
                zorder=4 if m == FAVOR else (3 if is_main else 2))
        if fill_alpha > 0 and np.isfinite(r).all():
            ax.fill(xs, ys, color=pal[m], alpha=fill_alpha, lw=0, zorder=1.5)
    lim = label_pad + 0.16
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    return rng
