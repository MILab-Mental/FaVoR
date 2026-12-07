"""Shared print-native (180 mm) style, Fig. 1b unified palette, and export helpers.

Designed strictly at 1:1 Nature full-page print width (180 mm = 7.087 in) to match
PLOT/main_figs/common.py and supp_figs.py, while preserving a >= 5.1 pt font floor
so every exported PDF passes Nature production text audits without downscaling.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
MAIN_FIGS_DIR = ROOT / "PLOT/main_figs"
if str(MAIN_FIGS_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_FIGS_DIR))

import common as C  # noqa: E402

MM = 1.0 / 25.4
WIDTH_MM = 180.0
FONT_DIR = MAIN_FIGS_DIR / "fonts"
FIG_OUT_DIR = ROOT / "OUTPUT/figs/副图"
TABLE_OUT_DIR = ROOT / "OUTPUT/figs/副表"

# Direct re-export of master Fig. 1b unified palette & colormaps
UNI = C.UNI
CORR_CMAP = C.CORR_CMAP
ATTN_CMAP = C.ATTN_CMAP
COV_CMAP = LinearSegmentedColormap.from_list(
    "favor_fig1b_cov",
    ["#FAFDFD", "#E4F3F3", "#B9E1E2", "#88C8CB", "#5BA6AB", "#3E7F86"],
)

# Recruitment sources ordered from highest clinical acuity -> screening -> control,
# mapped directly onto the Fig. 1b pastel spectrum (rose -> lavender -> peach -> butter -> sage -> aqua)
SOURCE_ORDER = [
    "Outpatient",
    "Suicide-Risk",
    "Detoxification",
    "Rehabilitation",
    "Screening",
    "Healthy Control",
]

SOURCE_FULL_LABEL = {
    "Outpatient": "Psychiatric Outpatient Clinic",
    "Suicide-Risk": "Suicide-Risk Crisis Cohort",
    "Detoxification": "Drug Detoxification Center",
    "Rehabilitation": "Mental Health Rehab. Center",
    "Screening": "Occupational / Institutional Screening",
    "Healthy Control": "Healthy Controls",
}

SOURCE_SHORT = {
    "Outpatient": "Outp.",
    "Suicide-Risk": "Suic.",
    "Detoxification": "Detox.",
    "Rehabilitation": "Rehab.",
    "Screening": "Screen.",
    "Healthy Control": "HC",
}

SOURCE_COLORS = {
    "Outpatient": UNI["rose"],            # #E799A1
    "Suicide-Risk": UNI["lavender"],      # #DFCEE4
    "Detoxification": UNI["peach"],       # #FAE5C6
    "Rehabilitation": "#EFE59A",          # Soft Butter-Lime
    "Screening": UNI["sage"],             # #B6DCA6
    "Healthy Control": UNI["aqua"],       # #9CD7D8
}

SOURCE_DEEP = {
    "Outpatient": UNI["coral_deep"],      # #C85C58
    "Suicide-Risk": UNI["lavender_deep"], # #8A6B9E
    "Detoxification": UNI["peach_deep"],  # #BF834E
    "Rehabilitation": UNI["butter_deep"], # #AD9B42
    "Screening": UNI["sage_deep"],        # #588E56
    "Healthy Control": UNI["aqua_deep"],  # #4A939A
}

MODEL_COLORS = {
    "favor_va": UNI["coral_deep"],
    "favor_v": UNI["aqua_deep"],
    "favor_a": UNI["peach_deep"],
    "avhubert": UNI["lavender_deep"],
}

MODEL_FILLS = {
    "favor_va": UNI["rose"],
    "favor_v": UNI["aqua"],
    "favor_a": UNI["peach"],
    "avhubert": UNI["lavender"],
}

TASK_COLORS = [
    UNI["coral_deep"],     # Overall disorder
    UNI["aqua_deep"],      # SCL-90 global
    UNI["lavender_deep"],  # MINI / Suicidal
    UNI["peach_deep"],     # DSM-5 suicidal / Dual depr.
    UNI["sage_deep"],      # Dual depr. / Clin. depr.
    UNI["rose_mid"],       # Clin. depr. / Dual anx.
]

INK = UNI["ink"]            # #1A1A1A
MUTED = UNI["sub"]          # #555555
TICK_COL = "#333333"
EDGE_COL = "#333333"
GRID = "#D8D8D8"
SPINE = "#222222"
BAND_BG = UNI["zone_cream"] # #FCFBF6

# Print-native 180 mm typography: crisp, dense, strictly >= 5.1 pt (PASSES >= 5.0 pt Nature gate)
FS = {
    "panel": 9.5,
    "title": 6.4,
    "label": 5.8,
    "tick": 5.2,
    "legend": 5.2,
    "annot": 5.1,
}


def make_fig(height_mm: float, width_mm: float = WIDTH_MM) -> plt.Figure:
    """Create a 1:1 print-native figure in millimeters (default 180 mm full-page width)."""
    setup_style()
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def setup_style() -> None:
    """Configure matplotlib rcParams to match main_figs/common.py at 180 mm print scale."""
    if FONT_DIR.is_dir():
        for ttf in FONT_DIR.glob("*.ttf"):
            font_manager.fontManager.addfont(str(ttf))
    plt.rcParams.update({
        "font.family": ["Rubik", "DejaVu Sans"],
        "font.size": FS["label"],
        "axes.titlesize": FS["title"],
        "axes.labelsize": FS["label"],
        "axes.titlepad": 4.0,
        "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["legend"],
        "text.color": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.58,
        "axes.labelcolor": INK,
        "xtick.color": TICK_COL,
        "ytick.color": TICK_COL,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Rubik",
        "mathtext.it": "Rubik:italic",
        "mathtext.cal": "Rubik",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def clean_axes(ax, grid_axis: str = "y", boxed: bool = False) -> None:
    """Apply main-paper MARS/Fig.1-4 axes styling (0.58 pt dark spines, dashed gray grid)."""
    if boxed:
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.58)
            ax.spines[sp].set_color(SPINE)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.58)
            ax.spines[sp].set_color(SPINE)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.42, linestyle=(0, (3, 3)), zorder=0)
        ax.set_axisbelow(True)


def _rounded_swatch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    side = min(width, height) * 0.96
    x0 = xdescent + (width - side) * 0.5
    y0 = ydescent + (height - side) * 0.5
    pad = side * 0.14
    return FancyBboxPatch(
        (x0 + pad, y0 + pad),
        side - 2 * pad,
        side - 2 * pad,
        boxstyle=f"round,pad={pad}",
        facecolor=orig_handle.get_facecolor(),
        edgecolor=orig_handle.get_edgecolor(),
        linewidth=orig_handle.get_linewidth(),
    )


def swatch_legend(
    fig_or_ax,
    items: list[tuple[str, str]],
    ncol: int = 3,
    fontsize: float | None = None,
    edge_colors: list[str] | None = None,
    **kw,
):
    """Create a rounded-square pastel legend matching Fig. 1g / Fig. 2 / Fig. 4."""
    fs = fontsize or FS["legend"]
    ecs = edge_colors or [EDGE_COL] * len(items)
    handles = [
        Rectangle((0, 0), 1, 1, fc=clr, ec=ec, lw=0.42)
        for (_, clr), ec in zip(items, ecs)
    ]
    labels = [lbl for lbl, _ in items]
    kw.setdefault("frameon", False)
    kw.setdefault("handlelength", 0.95)
    kw.setdefault("handleheight", 0.95)
    kw.setdefault("handletextpad", 0.36)
    kw.setdefault("columnspacing", 0.85)
    return fig_or_ax.legend(
        handles,
        labels,
        ncol=ncol,
        fontsize=fs,
        handler_map={Rectangle: HandlerPatch(patch_func=_rounded_swatch)},
        **kw,
    )


def add_sig_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float | None = None) -> None:
    """Draw a clean Fig. 4d-style significance bracket between x1 and x2."""
    fs = fontsize or FS["annot"]
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=SPINE, linewidth=0.55, clip_on=False, zorder=5)
    ax.text((x1 + x2) * 0.5, y + h * 1.12, text, ha="center", va="bottom", fontsize=fs, color=INK, zorder=5)


def add_panel_label(ax, letter: str, dx: float = -0.14, dy: float = 1.07) -> None:
    """Place a lowercase bold panel letter outside the top-left corner."""
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        fontsize=FS["panel"],
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
    )


def save_figure(fig: plt.Figure, stem: str, out_dir: Path | None = None) -> Path:
    """Export vector PDF ONLY into OUTPUT/figs/副图/."""
    target = out_dir or FIG_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    pdf_path = target / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    print(f"[SAVED] {pdf_path}")
    return pdf_path
