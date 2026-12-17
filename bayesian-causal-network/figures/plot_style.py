"""Shared Matplotlib styling matching Journal of Software (《软件学报》) template Paper 1.

Visual specifications extracted directly from the reference paper's embedded SVG/EMF figures:
- White background, crisp black 4-sided frame (no gridlines), inward ticks.
- Times New Roman for English/numbers/math (STIX mathtext) + SimSun (宋体) for Chinese.
- Line plot palette & markers from reference SVGs:
    #FF800F (orange, 'd'), #1F77B4 (blue, 'o'), #E24A33 (red, 'P'),
    #988ED5 (purple, 's'), #834B11 (brown, 'x').
- Grouped bar chart palette from reference EMFs (ColorBrewer Set1 style):
    #E41A1C (red), #377EB8 (blue), #4DAF4A (green), #984EA3 (purple),
    #FF7F00 (orange), #834B11 (brown).
"""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

FIGURES_ROOT = Path(__file__).resolve().parent
RENDER_DIR = FIGURES_ROOT / "rendered"

# Exact SVG line palette from Template Paper 1 (图3, 图5, 图6)
LINE_COLORS = {
    "orange": "#FF800F",
    "blue": "#1F77B4",
    "red": "#E24A33",
    "purple": "#988ED5",
    "brown": "#834B11",
    "green": "#4DAF4A",
}

# Exact EMF bar palette from Template Paper 1 (图4, 图7)
BAR_COLORS = {
    "red": "#E41A1C",
    "blue": "#377EB8",
    "green": "#4DAF4A",
    "purple": "#984EA3",
    "orange": "#FF7F00",
    "brown": "#834B11",
    "teal": "#1B9E77",
}


def apply_jos_style() -> None:
    """Configure Matplotlib rcParams to match《软件学报》template Paper 1."""
    mpl.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "font.serif": ["Times New Roman", "SimSun"],
        "font.sans-serif": ["Times New Roman", "SimSun"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
        "axes.grid": False,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "legend.fontsize": 9.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def style_line_axis(ax: plt.Axes) -> None:
    """Apply Paper 1 line-chart tick/border conventions (inward ticks on all 4 sides)."""
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(1.0)


def style_bar_axis(ax: plt.Axes) -> None:
    """Apply Paper 1 bar-chart tick/border conventions (solid box, inward left ticks)."""
    ax.tick_params(axis="y", which="major", direction="in", left=True, right=False)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.tick_params(axis="x", which="major", direction="out", bottom=False, top=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(1.0)


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    """Save figure as 300 dpi PNG + vector PDF + vector SVG under figures/rendered/."""
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ext in ("png", "pdf", "svg"):
        out = RENDER_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.06, dpi=300)
        outputs.append(out)
    plt.close(fig)
    return outputs
