"""Render Figure 4: Full 6-hyperparameter sensitivity analysis on independent ECOLI70 seed=2.

Data source: results/tuning/ecoli70_seed2_v2_sensitivity.json -> 表6 超参数敏感性.
Covers 100% of all 6 BCN v2 hyperparameters: lam_g, gamma, K, lam_s, lam_c, t_prune.
Visual template: Journal of Software Paper 1 Fig. 3 / Fig. 5 (2x3 multi-panel line plots).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_line_axis, save_figure, LINE_COLORS


SENS_JSON = Path(__file__).resolve().parent.parent / "results" / "tuning" / "ecoli70_seed2_v2_sensitivity.json"


def build_figure() -> plt.Figure:
    apply_jos_style()
    with open(SENS_JSON, encoding="utf-8") as f:
        sweeps = json.load(f)["sweeps"]

    specs = [
        ("lam_g", "(a) 组稀疏权重", r"$\lambda_g$"),
        ("gamma", "(b) 预筛选阈值", r"$\gamma$"),
        ("n_components", "(c) 混合分量数", r"$K$"),
        ("lam_s", "(d) 结构稀疏权重", r"$\lambda_s$"),
        ("lam_c", "(e) 局部独立权重", r"$\lambda_c$"),
        ("t_prune", "(f) 校准剪枝阈值", r"$t_{\mathrm{prune}}$"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.2))
    axes_flat = axes.ravel()

    for idx, (ax, (key, subcap, xlabel)) in enumerate(zip(axes_flat, specs)):
        rows = sweeps[key]
        xticks = [str(r["value"]) for r in rows]
        prec = [r["prec"] for r in rows]
        rec = [r["rec"] for r in rows]
        f1 = [r["f1"] for r in rows]
        x = np.arange(len(xticks))

        ax.plot(x, prec, label="精确率", color=LINE_COLORS["orange"], marker="d",
                linewidth=1.65, markersize=6.0)
        ax.plot(x, rec, label="召回率", color=LINE_COLORS["blue"], marker="o",
                linewidth=1.65, markersize=5.8)
        ax.plot(x, f1, label="F1分数", color=LINE_COLORS["brown"], marker="x",
                linewidth=1.75, markersize=6.6, markeredgewidth=1.45)

        ax.set_xticks(x)
        ax.set_xticklabels(xticks, fontsize=9.6)
        ax.set_ylim(0.52, 0.99)
        if idx % 3 == 0:
            ax.set_ylabel("指标值")
        ax.set_xlabel(xlabel, labelpad=2)
        ax.text(0.5, -0.25, subcap, transform=ax.transAxes,
                ha="center", va="top", fontsize=10.8)
        style_line_axis(ax)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 0.995), columnspacing=1.8, handletextpad=0.5,
        edgecolor="#000000", fontsize=10.2,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.935), h_pad=2.4, w_pad=1.6)
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig4_hyperparam_sensitivity")
    for p in outs:
        print("Saved:", p)
