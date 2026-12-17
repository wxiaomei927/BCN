"""Render Figure 4: Hyperparameter sensitivity (t_prune, lambda_s, kappa) on ECOLI70.

Data source: results/实验结果表.xlsx -> 表6 超参数敏感性.
Visual template: Journal of Software Paper 1 Fig. 3(a)-(c) / Fig. 5 (3-panel line plots).
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_line_axis, save_figure, LINE_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    panels = [
        (
            "(a) 剪枝阈值",
            r"$t_{\mathrm{prune}}$",
            ["0", "2.0", "2.5", "3.0", "3.5"],
            [0.7273, 0.8333, 0.9016, 0.9153, 0.9138],
            [0.8000, 0.7857, 0.7857, 0.7714, 0.7571],
            [0.7619, 0.8088, 0.8397, 0.8372, 0.8281],
        ),
        (
            "(b) 稀疏权重",
            r"$\lambda_s$",
            ["0.015", "0.020", "0.025"],
            [0.8871, 0.9016, 0.8852],
            [0.7857, 0.7857, 0.7714],
            [0.8333, 0.8397, 0.8244],
        ),
        (
            "(c) 边概率阈值",
            r"$\kappa$",
            ["0.3", "0.5", "0.7"],
            [0.7534, 0.7857, 0.7794],
            [0.7857, 0.7857, 0.7571],
            [0.7692, 0.7857, 0.7681],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.45))

    for idx, (ax, (subcap, xlabel, xticks, prec, rec, f1)) in enumerate(zip(axes, panels)):
        x = np.arange(len(xticks))
        ax.plot(x, prec, label="精确率", color=LINE_COLORS["orange"], marker="d",
                linewidth=1.7, markersize=6.5)
        ax.plot(x, rec, label="召回率", color=LINE_COLORS["blue"], marker="o",
                linewidth=1.7, markersize=6.2)
        ax.plot(x, f1, label="F1分数", color=LINE_COLORS["brown"], marker="x",
                linewidth=1.8, markersize=7.0, markeredgewidth=1.5)

        ax.set_xticks(x)
        ax.set_xticklabels(xticks)
        ax.set_ylim(0.66, 0.99)
        if idx == 0:
            ax.set_ylabel("指标值")
        ax.set_xlabel(xlabel, labelpad=3)
        ax.text(0.5, -0.24, subcap, transform=ax.transAxes,
                ha="center", va="top", fontsize=11.0)
        if idx == 0:
            ax.legend(loc="upper left", handletextpad=0.4, borderpad=0.35)
        elif idx == 1:
            ax.legend(loc="lower center", ncol=3, columnspacing=0.6,
                      handletextpad=0.25, borderpad=0.3, fontsize=8.8)
        else:
            ax.legend(loc="upper center", ncol=3, columnspacing=0.6,
                      handletextpad=0.25, borderpad=0.3, fontsize=8.8)
        style_line_axis(ax)

    fig.tight_layout(w_pad=1.8)
    fig.subplots_adjust(bottom=0.23)
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig4_hyperparam_sensitivity")
    for p in outs:
        print("Saved:", p)
