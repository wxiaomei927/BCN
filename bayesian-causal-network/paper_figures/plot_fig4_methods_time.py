"""Render Figure 4: Execution time of different methods on each of the 3 datasets.

Visual style strictly reproduces:
    图/实验图-基站资源分配/实验图代码/第5章/Exp_3.1.py  &  image3.png
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics as st
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RESULTS = PROJECT_ROOT / "results"
OUT_DIR = HERE / "rendered" / "fig4"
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


def _mean_runtime_baseline(dlist: List[str], method: str) -> Tuple[Optional[float], bool]:
    per_graph = []
    for ds in dlist:
        vals = []
        seeds = [0] if method in ("lges", "causcale") else list(range(5))
        for s in seeds:
            suf = "" if s == 0 else f"_seed{s}"
            p = RESULTS / "baselines" / ds / f"{method}{suf}.json"
            if not p.exists():
                continue
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            if rec.get("status") != "ok":
                return None, True
            rt = rec.get("runtime", rec.get("runtime_sec"))
            if rt is not None:
                vals.append(float(rt))
        if vals:
            per_graph.append(st.mean(vals))
    if not per_graph:
        return None, True
    return st.mean(per_graph), False


def _mean_runtime_bcn(dlist: List[str]) -> float:
    per_graph = []
    for ds in dlist:
        vals = []
        for s in range(5):
            p = RESULTS / "bcn" / ds / f"seed{s}.json"
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            vals.append(float(rec["runtime"]))
        per_graph.append(st.mean(vals))
    return st.mean(per_graph)


def draw_dataset_bar(
    ax: plt.Axes,
    names: List[str],
    vals: List[Optional[float]],
    timeouts: List[bool],
    ylim: float,
    ytick_step: float,
    cap_height: Optional[float] = None,
) -> None:
    x = np.arange(len(names))
    width = 0.50

    for i, (v, is_to) in enumerate(zip(vals, timeouts)):
        if is_to or v is None:
            h = cap_height if cap_height is not None else ylim * 0.88
            ax.bar(
                x[i], h, width,
                color="white", edgecolor=BAR_COLOR, hatch="///", linewidth=1.2, zorder=3,
            )
            # Subtle axis-break double slash indicator near top of capped bar
            ax.text(
                x[i], h + ylim * 0.02, ">3600",
                ha="center", va="bottom", fontsize=10.5, color="black",
            )
        else:
            ax.bar(x[i], v, width, color=BAR_COLOR, edgecolor="w", linewidth=0.6, zorder=3)
            ax.text(
                x[i], v + ylim * 0.018, f"{v:.1f}",
                ha="center", va="bottom", fontsize=10.5, color="black",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11.5)
    ax.set_ylim(0, ylim)
    ax.yaxis.set_major_locator(MultipleLocator(ytick_step))
    ax.set_ylabel("执行时间/秒", fontproperties=FONT_SIMSUN, labelpad=4)

    # Exact image3.png L-shaped axes (left + bottom black spines, inward ticks)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False, which="both", length=4.0, width=1.0, labelsize=11.5)


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=600)


def main() -> None:
    methods = [
        ("lges", "LGES"),
        ("causcale", "CauScale"),
        ("sdcd", "SDCD"),
        ("dicola", "DiCoLa"),
        ("hybrid", "Hybrid"),
        ("bcn", "BCN"),
    ]
    specs = [
        ("light_tunnel", "LightTunnel", ["light_tunnel"], 180.0, 60.0, None),
        ("ecoli70", "ECOLI70", ["ecoli70"], 200.0, 50.0, None),
        ("causcale", "CauScale", [f"causcale_nl_{k}" for k in range(1, 6)], 500.0, 100.0, 440.0),
    ]

    all_rows = []
    for ds_key, ds_title, dlist, ylim, ystep, cap_h in specs:
        names, vals, tos = [], [], []
        for m_key, m_lbl in methods:
            names.append(m_lbl)
            if m_key == "bcn":
                v, to = _mean_runtime_bcn(dlist), False
            else:
                v, to = _mean_runtime_baseline(dlist, m_key)
            vals.append(v)
            tos.append(to)
        all_rows.append((ds_key, ds_title, names, vals, tos, ylim, ystep, cap_h))

        # Individual figure (exact Exp_3.1.py aspect ratio 5.0 x 2.6)
        fig, ax = plt.subplots(figsize=(5.0, 2.65))
        draw_dataset_bar(ax, names, vals, tos, ylim, ystep, cap_height=cap_h)
        fig.tight_layout(pad=0.25)
        save_all(fig, f"fig4_{ds_key}")
        plt.close(fig)
        summary = ", ".join(f"{n}={'>3600' if t else f'{v:.1f}s'}" for n, v, t in zip(names, vals, tos))
        print(f"[OK] fig4_{ds_key}: {summary}")

    # Combined 1x3 preview
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 3.1))
    for idx, (ds_key, ds_title, names, vals, tos, ylim, ystep, cap_h) in enumerate(all_rows):
        ax = axes[idx]
        draw_dataset_bar(ax, names, vals, tos, ylim, ystep, cap_height=cap_h)
        letter = chr(ord("a") + idx)
        ax.set_xlabel(f"({letter}) {ds_title}", labelpad=6, fontsize=12.5)
    fig.tight_layout(pad=0.6, w_pad=1.2)
    save_all(fig, "fig4_methods_time_all")
    plt.close(fig)
    print(f"[OK] Saved combined fig4: {OUT_DIR / 'fig4_methods_time_all.png'}")


if __name__ == "__main__":
    main()
