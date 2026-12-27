"""Render Figure 3: Hyperparameter impact across 3 datasets x all 6 core hyperparameters (F1).

Visual style strictly combines:
    * Bar chart + error bars without legend (Exp3-Ablation-Studies.py)
    * X-axis tick values & italic parameter symbol (plot_experiment_results.py)
as specified in 图.docx.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics as st
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RESULTS = PROJECT_ROOT / "results"
OUT_DIR = HERE / "rendered" / "fig3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_FAMILY = "Times New Roman"
FONT_SIZE = 14

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.size": FONT_SIZE,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Exact 5-color palette from Exp3-Ablation-Studies.py
BAR_PALETTE = ["#62AFC6", "#E6615C", "#4F6EDB", "#A991D0", "#F3B51B"]

DATASET_GROUPS = [
    ("light_tunnel", "LightTunnel", ["light_tunnel"]),
    ("ecoli70", "ECOLI70", ["ecoli70"]),
    ("causcale", "CauScale", [f"causcale_nl_{k}" for k in range(1, 6)]),
]

SWEEPS: List[Tuple[str, str, List[Any], Any]] = [
    ("gamma", r"$\gamma$", [0.001, 0.003, 0.01, 0.03, 0.05], 0.003),
    ("n_components", r"$K$", [1, 2, 3, 4, 5], 3),
    ("t_prune", r"$t_{\mathrm{prune}}$", [0.0, 1.5, 2.0, 2.5, 3.0], 2.0),
]


def _val_tag(val: Any) -> str:
    if isinstance(val, int):
        return str(val)
    return f"{float(val):g}"


def _val_label(val: Any) -> str:
    if isinstance(val, int):
        return str(val)
    f = float(val)
    if f == 0.0:
        return "0"
    return f"{f:g}"


def load_param_curve(
    dlist: List[str], param: str, values: List[Any]
) -> Optional[Tuple[List[float], List[float]]]:
    means, stds = [], []
    for val in values:
        vtag = _val_tag(val)
        per_graph = []
        single_vals = []
        for ds in dlist:
            vals = []
            for s in range(5):
                p = RESULTS / "sensitivity" / ds / f"{param}_{vtag}" / f"seed{s}.json"
                if not p.exists():
                    continue
                with open(p, encoding="utf-8") as f:
                    rec = json.load(f)
                if "f1" in rec:
                    vals.append(float(rec["f1"]))
            if len(vals) == 5:
                per_graph.append(st.mean(vals))
                single_vals = vals
        if len(dlist) == 1:
            if len(single_vals) < 5:
                return None
            means.append(st.mean(single_vals))
            stds.append(st.stdev(single_vals))
        else:
            if len(per_graph) < len(dlist):
                return None
            means.append(st.mean(per_graph))
            stds.append(st.stdev(per_graph))
    return means, stds


def _colors_for_default(values: List[Any], default_val: Any) -> List[str]:
    """Place primary blue (#4F6EDB) on the default value bar while keeping 5-color harmony."""
    cols = list(BAR_PALETTE)
    def_idx = next(i for i, v in enumerate(values) if float(v) == float(default_val))
    blue_idx = cols.index("#4F6EDB")
    cols[def_idx], cols[blue_idx] = cols[blue_idx], cols[def_idx]
    return cols


def draw_panel(
    ax: plt.Axes,
    values: List[Any],
    default_val: Any,
    means: List[float],
    stds: List[float],
    xlabel: str,
) -> None:
    x = np.arange(len(values))
    colors = _colors_for_default(values, default_val)
    ax.bar(
        x,
        means,
        width=0.60,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        yerr=stds,
        error_kw={"ecolor": "black", "elinewidth": 1.6, "capsize": 0},
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([_val_label(v) for v in values], fontfamily=FONT_FAMILY)
    ax.set_xlabel(xlabel, fontfamily=FONT_FAMILY, labelpad=3)
    ax.set_ylabel("F1")

    lo = min(m - s for m, s in zip(means, stds))
    hi = max(m + s for m, s in zip(means, stds))
    span = max(hi - lo, 0.04)
    y_min = max(0.0, np.floor((lo - 0.35 * span) * 20.0) / 20.0)
    y_max = min(1.0, np.ceil((hi + 0.30 * span) * 20.0) / 20.0)
    if y_max - y_min < 0.12:
        y_min = max(0.0, round(y_min - 0.05, 2))
        y_max = min(1.0, round(y_max + 0.05, 2))
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    ax.grid(axis="y", color="#BFBFBF", linewidth=0.65, alpha=0.9, zorder=0)
    ax.tick_params(direction="in", length=3.5, width=0.9)


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=600)


def main() -> None:
    completed: Dict[Tuple[str, str], Tuple[List[float], List[float]]] = {}
    for ds_key, ds_title, dlist in DATASET_GROUPS:
        ds_ok = True
        for param, xlabel, values, def_val in SWEEPS:
            res = load_param_curve(dlist, param, values)
            if res is None:
                ds_ok = False
                print(f"[SKIP] fig3 {ds_key}_{param}: waiting for Phase 3 completion")
                continue
            means, stds = res
            completed[(ds_key, param)] = (means, stds)

            fig, ax = plt.subplots(figsize=(4.0, 2.9))
            draw_panel(ax, values, def_val, means, stds, xlabel)
            fig.tight_layout(pad=0.6)
            save_all(fig, f"fig3_{ds_key}_{param}")
            plt.close(fig)
            print(f"[OK] fig3_{ds_key}_{param}: " + ", ".join(f"{_val_label(v)}={m:.3f}" for v, m in zip(values, means)))

        if ds_ok:
            # 1x3 compact row overview per dataset (matching line_subplot_normal_wxr.py y=-0.35)
            fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25))
            for idx, (param, xlabel, values, def_val) in enumerate(SWEEPS):
                ax = axes[idx]
                means, stds = completed[(ds_key, param)]
                draw_panel(ax, values, def_val, means, stds, xlabel)
                letter = chr(ord("a") + idx)
                ax.set_title(f"({letter}) {ds_title}", fontsize=12.5, fontfamily=FONT_FAMILY, y=-0.35)
            fig.tight_layout(pad=0.6, w_pad=1.0)
            fig.subplots_adjust(bottom=0.26)
            save_all(fig, f"fig3_{ds_key}_1x3")
            plt.close(fig)
            print(f"[OK] Saved dataset row: fig3_{ds_key}_1x3.png")

    # Full 3x3 combined figure & per-parameter 1x3 strips if all 3 datasets are complete
    if len(completed) == len(DATASET_GROUPS) * len(SWEEPS):
        # 1) Combined 3x3 figure (matching line_subplot_normal_wxr.py y=-0.35, hspace=0.45)
        fig, axes = plt.subplots(3, 3, figsize=(12.2, 9.6))
        sub_idx = 0
        for r, (ds_key, ds_title, _) in enumerate(DATASET_GROUPS):
            for c, (param, xlabel, values, def_val) in enumerate(SWEEPS):
                ax = axes[r, c]
                means, stds = completed[(ds_key, param)]
                draw_panel(ax, values, def_val, means, stds, xlabel)
                letter = chr(ord("a") + sub_idx)
                ax.set_title(f"({letter}) {ds_title}", fontsize=12.5, fontfamily=FONT_FAMILY, y=-0.35)
                sub_idx += 1
        fig.tight_layout(pad=0.6, w_pad=1.0)
        fig.subplots_adjust(bottom=0.09, hspace=0.45)
        save_all(fig, "fig3_all_3x3")
        plt.close(fig)
        print("[OK] Saved full 3x3 figure: fig3_all_3x3.png")

        # 2) Per-parameter 1x3 strips (LightTunnel / ECOLI70 / CauScale side by side)
        for param, xlabel, values, def_val in SWEEPS:
            fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25))
            for idx, (ds_key, ds_title, _) in enumerate(DATASET_GROUPS):
                ax = axes[idx]
                means, stds = completed[(ds_key, param)]
                draw_panel(ax, values, def_val, means, stds, xlabel)
                letter = chr(ord("a") + idx)
                ax.set_title(f"({letter}) {ds_title}", fontsize=12.5, fontfamily=FONT_FAMILY, y=-0.35)
            fig.tight_layout(pad=0.6, w_pad=1.0)
            fig.subplots_adjust(bottom=0.26)
            save_all(fig, f"fig3_param_{param}_1x3")
            plt.close(fig)
            print(f"[OK] Saved parameter row: fig3_param_{param}_1x3.png")


if __name__ == "__main__":
    main()
