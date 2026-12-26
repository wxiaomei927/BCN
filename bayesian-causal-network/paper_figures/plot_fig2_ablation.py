"""Render Figure 2: 4-group ablation study across 3 datasets x 4 metrics (F1, SHD, NLL, RMSE).

Visual style strictly reproduces:
    图/实验图-智能体决策-英文论文/plot_fig/Exp3-Ablation-Studies.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics as st
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RESULTS = PROJECT_ROOT / "results"
OUT_DIR = HERE / "rendered" / "fig2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_FAMILY = "Times New Roman"
FONT_SIZE = 14

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.size": FONT_SIZE,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": 11.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

COLORS = {
    "teal": "#62AFC6",
    "red": "#E6615C",
    "purple": "#A991D0",
    "blue": "#4F6EDB",
}

VARIANTS = [
    ("BCN-nGR", "w/o All", COLORS["teal"]),
    ("BCN-Gauss", "w/o GMM", COLORS["red"]),
    ("BCN-nRefine", "w/o Refine", COLORS["purple"]),
    ("BCN", "BCN", COLORS["blue"]),
]

DATASET_GROUPS = [
    ("light_tunnel", "LightTunnel", ["light_tunnel"]),
    ("ecoli70", "ECOLI70", ["ecoli70"]),
    ("causcale", "CauScale", [f"causcale_nl_{k}" for k in range(1, 6)]),
]

METRICS = [
    ("f1", "F1", "ablation", "f1"),
    ("shd", "SHD", "ablation", "shd"),
    ("nll", "NLL", "ablation_prob", "nll"),
    ("rmse", "RMSE", "ablation_prob", "test_rmse"),
]


def load_metric_stats(
    dlist: List[str], folder: str, variant_dir: str, field: str
) -> Optional[Tuple[float, float]]:
    per_graph = []
    single_vals = []
    for ds in dlist:
        vals = []
        for s in range(5):
            p = RESULTS / folder / ds / variant_dir / f"seed{s}.json"
            if not p.exists():
                continue
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            v = rec.get(field)
            if v is not None:
                vals.append(float(v))
        if len(vals) == 5:
            per_graph.append(st.mean(vals))
            single_vals = vals
    if len(dlist) == 1:
        if len(single_vals) < 5:
            return None
        return st.mean(single_vals), st.stdev(single_vals)
    if len(per_graph) < len(dlist):
        return None
    return st.mean(per_graph), st.stdev(per_graph)


def _compute_ylim(means: List[float], stds: List[float], metric_key: str) -> Tuple[float, float]:
    lo_val = min(m - s for m, s in zip(means, stds))
    hi_val = max(m + s for m, s in zip(means, stds))
    span = max(hi_val - lo_val, 1e-3)

    if metric_key == "f1":
        y_min = max(0.0, np.floor((lo_val - 0.35 * span) * 20.0) / 20.0)
        y_max = min(1.05, hi_val + max(0.55 * span, 0.08))
        return float(y_min), float(y_max)
    if metric_key == "rmse":
        y_min = max(0.0, np.floor((lo_val - 0.4 * span) * 20.0) / 20.0)
        y_max = hi_val + max(0.65 * span, 0.05)
        return float(y_min), float(y_max)
    # SHD / NLL
    if hi_val > 3.0 * max(lo_val, 1e-6):
        y_min = 0.0
    else:
        y_min = max(0.0, lo_val - 0.45 * span)
    y_max = hi_val + max(0.55 * (hi_val - y_min), 0.12 * hi_val)
    return float(y_min), float(y_max)


def draw_panel(
    ax: plt.Axes,
    labels: List[str],
    means: List[float],
    stds: List[float],
    colors: List[str],
    ylabel: str,
    metric_key: str,
    legend_loc: str = "upper left",
) -> None:
    x = np.arange(len(labels))
    ax.bar(
        x,
        means,
        width=0.62,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        yerr=stds,
        error_kw={"ecolor": "black", "elinewidth": 1.6, "capsize": 0},
        zorder=3,
    )
    ax.set_ylabel(ylabel)
    y_min, y_max = _compute_ylim(means, stds, metric_key)
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    ax.grid(axis="y", color="#BFBFBF", linewidth=0.65, alpha=0.9, zorder=0)
    ax.tick_params(direction="in", length=3.5, width=0.9, labelbottom=False)
    ax.set_xticks(x)

    handles = [
        Patch(facecolor=c, edgecolor="white", label=name)
        for name, c in zip(labels, colors)
    ]
    ax.legend(
        handles=handles,
        loc=legend_loc,
        ncol=2,
        frameon=True,
        fancybox=False,
        edgecolor="#BFBFBF",
        facecolor="white",
        borderpad=0.28,
        handlelength=1.1,
        handletextpad=0.32,
        columnspacing=0.75,
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=600)


def main() -> None:
    labels = [v[1] for v in VARIANTS]
    colors = [v[2] for v in VARIANTS]

    # Cache available panels
    panel_data: Dict[Tuple[str, str], Tuple[List[float], List[float]]] = {}
    for ds_key, ds_title, dlist in DATASET_GROUPS:
        for m_key, m_label, folder, field in METRICS:
            means, stds = [], []
            ok = True
            for v_dir, _v_lbl, _col in VARIANTS:
                res = load_metric_stats(dlist, folder, v_dir, field)
                if res is None:
                    ok = False
                    break
                means.append(res[0])
                stds.append(res[1])
            if not ok:
                print(f"[SKIP] fig2 {ds_key}_{m_key}: data not yet complete")
                continue
            panel_data[(ds_key, m_key)] = (means, stds)

            # Save individual subplot (exact Exp3-Ablation-Studies.py size 4.0 x 2.9)
            fig, ax = plt.subplots(figsize=(4.0, 2.9))
            loc = "upper right" if m_key in ("shd", "nll", "rmse") and means[0] > means[-1] else "upper left"
            draw_panel(ax, labels, means, stds, colors, m_label, m_key, legend_loc=loc)
            fig.tight_layout(pad=0.6)
            save_all(fig, f"fig2_{ds_key}_{m_key}")
            plt.close(fig)
            print(f"[OK] fig2_{ds_key}_{m_key}: " + ", ".join(f"{l}={m:.3f}" for l, m in zip(labels, means)))

    # Build combined overview grid for all available columns
    avail_metrics = [m for m in METRICS if all((ds[0], m[0]) in panel_data for ds in DATASET_GROUPS)]
    if avail_metrics:
        ncols = len(avail_metrics)
        nrows = len(DATASET_GROUPS)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.15 * nrows))
        if ncols == 1:
            axes = axes[:, None]
        sub_idx = 0
        for r, (ds_key, ds_title, _) in enumerate(DATASET_GROUPS):
            for c, (m_key, m_label, _, _) in enumerate(avail_metrics):
                ax = axes[r, c]
                means, stds = panel_data[(ds_key, m_key)]
                loc = "upper right" if m_key in ("shd", "nll", "rmse") and means[0] > means[-1] else "upper left"
                draw_panel(ax, labels, means, stds, colors, m_label, m_key, legend_loc=loc)
                letter = chr(ord("a") + sub_idx)
                ax.set_xlabel(f"({letter}) {ds_title} ({m_label})", labelpad=6, fontsize=12.5)
                sub_idx += 1
        fig.tight_layout(pad=0.9, w_pad=1.0, h_pad=1.1)
        tag = "fig2_ablation_all12" if ncols == 4 else f"fig2_ablation_preview_{nrows}x{ncols}"
        save_all(fig, tag)
        plt.close(fig)
        print(f"[OK] Saved combined grid: {OUT_DIR / (tag + '.png')}")


if __name__ == "__main__":
    main()
