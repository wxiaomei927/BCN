"""Render Figure 3: Interventional distribution prediction error (ATE RMSE) on ECOLI70.

Data source: results/实验结果表.xlsx -> 表4 干预分布预测.
Visual template: Journal of Software Paper 1 Fig. 3(f) / Fig. 7 clean bar chart style.
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_bar_axis, save_figure, BAR_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    methods = ["LGES", "CauScale", "SDCD", "Hybrid\nTop-Down", "BCN", "BCN-post"]
    means = [0.3167, 0.3940, 0.3900, 0.4016, 0.4323, 0.4359]
    stds = [0.0, 0.0, 0.0159, 0.0, 0.0110, 0.0165]
    colors = [
        BAR_COLORS["blue"],
        BAR_COLORS["purple"],
        BAR_COLORS["orange"],
        BAR_COLORS["teal"],
        BAR_COLORS["red"],
        BAR_COLORS["green"],
    ]
    truth_ref = 0.0699

    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    bars = ax.bar(
        x, means, width=0.52, color=colors, edgecolor="white", linewidth=0.6,
    )
    for xi, mean, std in zip(x, means, stds):
        if std > 0:
            ax.errorbar(
                xi, mean, yerr=std, fmt="none", ecolor="#000000",
                elinewidth=1.0, capsize=3.2,
            )
    ax.axhline(
        truth_ref, color="#000000", linestyle="--", linewidth=1.2,
        label=f"真值图参照 ({truth_ref:.4f})",
    )

    for bar, mean, std in zip(bars, means, stds):
        y_text = mean + std + 0.010
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_text,
            f"{mean:.4f}",
            ha="center", va="bottom", fontsize=9.2, color="#000000",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("ATE RMSE")
    ax.set_ylim(0.0, 0.55)
    ax.legend(loc="upper left", edgecolor="#000000")
    style_bar_axis(ax)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig3_intervention_ate")
    for p in outs:
        print("Saved:", p)
