"""Render Figure 5: Structural error decomposition (Missing / Extra / Reversed) for ablations.

Data source: results/实验结果表.xlsx -> 表5 消融实验.
Visual template: Journal of Software Paper 1 Fig. 4 (side-by-side grouped bar charts).
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_bar_axis, save_figure, BAR_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    variants = [
        "BCN", "BCN-ns", "BCN-nh", "BCN-nsnh", "BCN-np",
        "BCN-Gauss", "BCN-nRLOO", "BCN-2st", "BCN-nPrune",
    ]

    ecoli = {
        "漏边": [15.2, 8.2, 15.4, 7.6, 17.6, 13.8, 15.4, 28.4, 11.0],
        "多边": [12.2, 48.6, 12.6, 48.0, 46.2, 6.8, 12.8, 32.6, 26.0],
        "反向边": [7.6, 12.6, 5.8, 11.2, 10.4, 6.0, 9.2, 13.0, 11.4],
    }

    lt = {
        "漏边": [18.8, 16.4, 20.4, 16.2, 19.8, 20.0, 16.4, 24.6, 20.2],
        "多边": [7.6, 13.4, 9.6, 13.6, 15.0, 10.0, 4.8, 7.6, 12.0],
        "反向边": [3.4, 8.0, 6.0, 8.6, 5.0, 10.4, 2.8, 6.0, 6.8],
    }

    colors = [BAR_COLORS["blue"], BAR_COLORS["red"], BAR_COLORS["green"]]
    labels = ["漏边", "多边", "反向边"]
    x = np.arange(len(variants))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))

    for ax, data, subcap, ylim in [
        (axes[0], ecoli, "(a) ECOLI70", 56),
        (axes[1], lt, "(b) LightTunnel", 29),
    ]:
        for k, (lab, col) in enumerate(zip(labels, colors)):
            offset = (k - 1) * width
            ax.bar(
                x + offset, data[lab], width=width, label=lab,
                color=col, edgecolor="white", linewidth=0.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=32, ha="right", fontsize=9.2)
        ax.set_ylabel("错误边数")
        ax.set_ylim(0, ylim)
        ax.set_xlabel(subcap, labelpad=6)
        ax.legend(loc="upper left", ncol=3, columnspacing=0.9,
                  handletextpad=0.35, edgecolor="#000000")
        style_bar_axis(ax)

    fig.tight_layout(w_pad=2.0)
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig5_ablation_errors")
    for p in outs:
        print("Saved:", p)
