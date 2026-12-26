"""Render Figure 2: Per-graph F1 and SHD comparison on CauScale-NL (5 graphs).

Data source: results/实验结果表.xlsx -> 表2附2 CauScale-NL逐图.
Visual template: Journal of Software Paper 1 Fig. 5 (side-by-side line plots with markers).
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_line_axis, save_figure, LINE_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    graphs = ["图1", "图2", "图3", "图4", "图5"]
    x = np.arange(len(graphs))

    f1_data = {
        "SDCD": (
            [0.5978, 0.5963, 0.6238, 0.6045, 0.6251],
            [0.0074, 0.0082, 0.0063, 0.0068, 0.0125],
            LINE_COLORS["blue"], "o",
        ),
        "DiCoLa": (
            [0.5979, 0.5363, 0.5911, 0.5747, 0.5986],
            [0.0042, 0.0047, 0.0037, 0.0042, 0.0051],
            LINE_COLORS["purple"], "s",
        ),
        "Hybrid Top-Down": (
            [0.4458, 0.4417, 0.4432, 0.4487, 0.5068],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            LINE_COLORS["orange"], "d",
        ),
        "BCN": (
            [0.6450, 0.6505, 0.6681, 0.6268, 0.6120],
            [0.0040, 0.0084, 0.0127, 0.0143, 0.0100],
            LINE_COLORS["brown"], "x",
        ),
    }

    shd_data = {
        "SDCD": (
            [393.8, 370.0, 377.0, 417.8, 336.2],
            [5.8, 9.3, 6.7, 11.5, 16.0],
            LINE_COLORS["blue"], "o",
        ),
        "Hybrid Top-Down": (
            [814.0, 782.0, 802.0, 848.0, 624.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            LINE_COLORS["orange"], "d",
        ),
        "BCN": (
            [239.2, 237.8, 241.4, 284.6, 256.2],
            [7.1, 6.1, 12.1, 14.6, 9.4],
            LINE_COLORS["brown"], "x",
        ),
    }

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))

    # (a) F1 score
    ax = axes[0]
    for name, (means, stds, color, marker) in f1_data.items():
        ax.errorbar(
            x, means, yerr=stds, label=name, color=color, marker=marker,
            linewidth=1.7, markersize=6.8, capsize=2.8, elinewidth=1.0,
            markeredgewidth=1.4 if marker == "x" else 0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(graphs)
    ax.set_ylabel("F1分数")
    ax.set_ylim(0.38, 0.78)
    ax.set_xlabel("(a) F1分数", labelpad=8)
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0, handletextpad=0.4)
    style_line_axis(ax)

    # (b) SHD (DiCoLa outputs undirected skeleton only)
    ax = axes[1]
    for name, (means, stds, color, marker) in shd_data.items():
        ax.errorbar(
            x, means, yerr=stds, label=name, color=color, marker=marker,
            linewidth=1.7, markersize=6.8, capsize=2.8, elinewidth=1.0,
            markeredgewidth=1.4 if marker == "x" else 0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(graphs)
    ax.set_ylabel("SHD")
    ax.set_ylim(120, 1040)
    ax.set_xlabel("(b) SHD", labelpad=8)
    ax.legend(loc="upper center", ncol=3, columnspacing=0.9, handletextpad=0.35, fontsize=9.0)
    style_line_axis(ax)

    fig.tight_layout(w_pad=2.4)
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig2_causcale_per_graph")
    for p in outs:
        print("Saved:", p)
