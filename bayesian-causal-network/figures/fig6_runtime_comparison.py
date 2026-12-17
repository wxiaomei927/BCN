"""Render Figure 6: Serial runtime comparison across all methods and datasets (log scale).

Data source: results/实验结果表.xlsx -> 表7 运行时间与三阶段分解.
Visual template: Journal of Software Paper 1 Fig. 3(f) (log-scale grouped bar chart).
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_bar_axis, save_figure, BAR_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    datasets = ["LightTunnel", "ECOLI70", "CauScale-NL"]
    methods = [
        ("LGES", [0.5, 148.6, 3600.0], [False, False, True], BAR_COLORS["blue"]),
        ("LoSAM", [252.8, 1639.6, 3600.0], [False, False, True], BAR_COLORS["teal"]),
        ("SDCD", [143.1, 68.2, 73.5], [False, False, False], BAR_COLORS["purple"]),
        ("DiCoLa", [1.6, 1.7, 8.6], [False, False, False], BAR_COLORS["orange"]),
        ("Hybrid Top-Down", [106.1, 98.3, 384.9], [False, False, False], BAR_COLORS["green"]),
        ("BCN", [341.7, 1002.4, 2778.6], [False, False, False], BAR_COLORS["red"]),
    ]

    x = np.arange(len(datasets))
    n = len(methods)
    width = 0.125

    fig, ax = plt.subplots(figsize=(7.6, 4.0))

    for i, (name, vals, timeouts, col) in enumerate(methods):
        offset = (i - (n - 1) / 2.0) * width
        for j, (v, is_to) in enumerate(zip(vals, timeouts)):
            ax.bar(
                x[j] + offset, v, width=width * 0.92,
                color="white" if is_to else col,
                edgecolor=col if is_to else "white",
                hatch="///" if is_to else None,
                linewidth=1.0 if is_to else 0.5,
                label=name if j == 0 else None,
            )
            if is_to:
                ax.text(
                    x[j] + offset, v * 1.18, "超时",
                    ha="center", va="bottom", fontsize=8.0, color=col,
                )

    ax.axhline(3600.0, color="#000000", linestyle="--", linewidth=1.0)
    ax.text(1.0, 3600.0 * 1.22, "3600 s 超时上限",
            fontsize=9.0, color="#000000", ha="center", va="bottom")

    ax.set_yscale("log")
    ax.set_ylim(0.2, 4.0e4)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("运行时间 (s)")
    ax.legend(loc="upper left", ncol=3, columnspacing=0.9,
              handletextpad=0.4, edgecolor="#000000")
    style_bar_axis(ax)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig6_runtime_comparison")
    for p in outs:
        print("Saved:", p)
