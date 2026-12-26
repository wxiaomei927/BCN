"""Render Figure 5: Execution time of the 4 ablation variants on each of the 3 datasets.

Visual style strictly reproduces:
    图/实验图-基站资源分配/实验图代码/第5章/Exp_3.3.py  &  image5.png
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics as st
from typing import List

import matplotlib
matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RESULTS = PROJECT_ROOT / "results"
OUT_DIR = HERE / "rendered" / "fig5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_SIMSUN = FontProperties(fname=r"C:\Windows\Fonts\simsun.ttc", size=12)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12.5,
    "mathtext.fontset": "stix",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

BAR_COLOR = "#E24A33"

VARIANTS = [
    ("BCN-nGR", "w/o All"),
    ("BCN-nRefine", "w/o Refine"),
    ("BCN-Gauss", "w/o GMM"),
    ("BCN", "BCN"),
]


def _mean_ablation_time(dlist: List[str], variant_dir: str) -> float:
    per_graph = []
    for ds in dlist:
        vals = []
        for s in range(5):
            p = RESULTS / "ablation" / ds / variant_dir / f"seed{s}.json"
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            vals.append(float(rec["runtime"]))
        per_graph.append(st.mean(vals))
    return st.mean(per_graph)


def draw_module_bar(
    ax: plt.Axes, names: List[str], vals: List[float], ylim: float, ystep: float
) -> None:
    x = np.arange(len(names))
    width = 0.44
    bars = ax.bar(x, vals, width, color=BAR_COLOR, edgecolor="w", linewidth=0.6, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + ylim * 0.02,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=11,
            color="black",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11.5)
    ax.set_ylim(0, ylim)
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.set_ylabel("执行时间/秒", fontproperties=FONT_SIMSUN, labelpad=4)

    # Exact image5.png L-shaped axes (left + bottom black spines, inward ticks)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False, which="both", length=4.0, width=1.0, labelsize=11.5)


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=600)


def main() -> None:
    names = [v[1] for v in VARIANTS]
    specs = [
        ("light_tunnel", "LightTunnel", ["light_tunnel"], 36.0, 12.0),
        ("ecoli70", "ECOLI70", ["ecoli70"], 75.0, 25.0),
        ("causcale", "CauScale", [f"causcale_nl_{k}" for k in range(1, 6)], 360.0, 120.0),
    ]

    all_rows = []
    for ds_key, ds_title, dlist, ylim, ystep in specs:
        vals = [_mean_ablation_time(dlist, v_dir) for v_dir, _ in VARIANTS]
        all_rows.append((ds_key, ds_title, vals, ylim, ystep))

        # Individual subplot (Exp_3.3.py compact ratio 4.2 x 2.65)
        fig, ax = plt.subplots(figsize=(4.2, 2.65))
        draw_module_bar(ax, names, vals, ylim, ystep)
        fig.tight_layout(pad=0.25)
        save_all(fig, f"fig5_{ds_key}")
        plt.close(fig)
        print(f"[OK] fig5_{ds_key}: " + ", ".join(f"{n}={v:.1f}s" for n, v in zip(names, vals)))

    # Combined 1x3 preview
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.05))
    for idx, (ds_key, ds_title, vals, ylim, ystep) in enumerate(all_rows):
        ax = axes[idx]
        draw_module_bar(ax, names, vals, ylim, ystep)
        letter = chr(ord("a") + idx)
        ax.set_xlabel(f"({letter}) {ds_title}", labelpad=6, fontsize=12.5)
    fig.tight_layout(pad=0.6, w_pad=1.2)
    save_all(fig, "fig5_modules_time_all")
    plt.close(fig)
    print(f"[OK] Saved combined fig5: {OUT_DIR / 'fig5_modules_time_all.png'}")


if __name__ == "__main__":
    main()
