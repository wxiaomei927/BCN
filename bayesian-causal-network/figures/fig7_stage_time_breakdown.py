"""Render Figure 7: BCN three-stage runtime breakdown across dataset scales (log scale).

Data source: results/实验结果表.xlsx -> 表7 运行时间与三阶段分解.
Visual template: Journal of Software Paper 1 Fig. 4(a) (exact 4-bar log-scale breakdown).
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_jos_style, style_bar_axis, save_figure, BAR_COLORS


def build_figure() -> plt.Figure:
    apply_jos_style()

    datasets = ["LightTunnel", "ECOLI70", "CauScale-NL"]
    stages = [
        ("预筛选", [2.3, 2.4, 3.4], ["7.7%", "4.3%", "1.2%"], BAR_COLORS["red"]),
        ("联合优化", [5.2, 8.6, 15.7], ["17.9%", "15.2%", "5.8%"], BAR_COLORS["blue"]),
        ("校准精修", [21.8, 45.6, 251.6], ["74.4%", "80.6%", "93.0%"], BAR_COLORS["green"]),
        ("总时间", [29.3, 56.6, 270.6], ["", "", ""], BAR_COLORS["purple"]),
    ]

    x = np.arange(len(datasets))
    width = 0.18

    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    for k, (label, vals, pcts, col) in enumerate(stages):
        offset = (k - 1.5) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.90, label=label,
            color=col, edgecolor="white", linewidth=0.5,
        )
        for bar, v, pct in zip(bars, vals, pcts):
            txt = f"{v:.1f}\n({pct})" if pct else f"{v:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.13,
                txt,
                ha="center", va="bottom", fontsize=7.8, color="#000000",
            )

    ax.set_yscale("log")
    ax.set_ylim(1.0, 1.4e3)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("运行时间 (s)")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0,
              handletextpad=0.4, edgecolor="#000000")
    style_bar_axis(ax)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    outs = save_figure(build_figure(), "fig7_stage_time_breakdown")
    for p in outs:
        print("Saved:", p)
