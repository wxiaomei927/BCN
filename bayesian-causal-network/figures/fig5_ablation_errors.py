"""Render Figure 5: Structural error decomposition (Missing / Extra / Reversed) for 5-group ablation.

Data source: results/实验结果表.xlsx -> 表5 消融实验 (5 clean single-module groups).
Visual template: Journal of Software Paper 1 Fig. 4 (side-by-side grouped bar charts).
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_bar_axis, save_figure, BAR_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    variants = ["BCN", "w/o\nScreen", "w/o\nGMM", "w/o\nRefine", "w/o\nJoint"]

    ecoli = {
        "漏边": [13.8, 11.0, 16.8, 10.4, 15.6],
        "多边": [8.8, 14.4, 16.8, 43.8, 33.0],
        "反向边": [7.2, 11.6, 8.6, 13.0, 12.4],
    }

    lt = {
        "漏边": [19.2, 17.2, 19.0, 17.4, 20.6],
        "多边": [13.4, 16.2, 11.4, 16.4, 14.0],
        "反向边": [13.0, 16.4, 12.4, 16.4, 11.4],
    }

    colors = [BAR_COLORS["blue"], BAR_COLORS["red"], BAR_COLORS["green"]]
    labels = ["漏边", "多边", "反向边"]
    x = np.arange(len(variants))
    width = 0.275

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))

    for ax, data, subcap, ylim in [
        (axes[0], ecoli, "(a) ECOLI70", 52),
        (axes[1], lt, "(b) LightTunnel", 27),
    ]:
        for k, (lab, col) in enumerate(zip(labels, colors)):
            offset = (k - 1) * width
            bars = ax.bar(
                x + offset, data[lab], width=width * 0.86, label=lab,
                color=col, edgecolor="white", linewidth=0.5,
            )
            for bar, v in zip(bars, data[lab]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + ylim * 0.015,
                    f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.2, color="#000000",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(variants, fontsize=9.8)
        ax.set_ylabel("错误边数")
        ax.set_ylim(0, ylim)
        ax.set_xlabel(subcap, labelpad=6)
        ax.legend(loc="upper left", ncol=3, columnspacing=0.9,
                  handletextpad=0.35, edgecolor="#000000")
        style_bar_axis(ax)

    fig.tight_layout(w_pad=2.2)
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig5_ablation_errors")
    for p in outs:
        print("Saved:", p)
