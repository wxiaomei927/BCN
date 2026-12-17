# 第 5 章实验插图脚本与渲染结果

本目录存放对应 [实验章节正式稿_软件学报体例.md](../docs/实验章节正式稿_软件学报体例.md) 中全部 6 张实验图（`图2` 至 `图7`，衔接第 2 章的 `图1` 模型框架）的独立绘图脚本与已渲染成品。

## 风格规范（严格对齐《软件学报》范文 1）

所有图表由 `plot_style.py` 统一设定，视觉规范直接提取自参考论文《基于自编码器的贝叶斯网嵌入及概率推理》原稿内嵌 SVG/EMF 图形：

- **版面与坐标轴**：纯白背景、四边黑色实线外框、无背景网格线、内向刻度线。
- **字体**：英文与数字采用 Times New Roman、公式采用 STIX、中文采用宋体（SimSun）。
- **配色与标记**：折线图沿用范文 1 的 `#FF800F`（菱形）、`#1F77B4`（圆点）、`#988ED5`（方块）、`#834B11`（叉号）；柱状图沿用范文 1 的 ColorBrewer Set1 色板（红 `#E41A1C`、蓝 `#377EB8`、绿 `#4DAF4A`、紫 `#984EA3`、橙 `#FF7F00`、青 `#1B9E77`）。
- **输出格式**：每张图同时生成 300 dpi `PNG`（审阅与 Word 预览）及无损矢量 `PDF` / `SVG`（期刊终稿排版），位于 `rendered/` 目录。

## 图表清单

| 正文占位 | 脚本文件 | 渲染输出（`rendered/`） | 数据来源（`results/实验结果表.xlsx`） |
|---|---|---|---|
| 图2  CauScale-NL各独立图上的F1分数和SHD对比 | `fig2_causcale_per_graph.py` | `fig2_causcale_per_graph.{png,pdf,svg}` | `表2附2 CauScale-NL逐图` |
| 图3  不同方法在ECOLI70上的干预分布预测误差对比 | `fig3_intervention_ate.py` | `fig3_intervention_ate.{png,pdf,svg}` | `表4 干预分布预测` |
| 图4  剪枝阈值、稀疏权重和边概率阈值对结构恢复的影响 | `fig4_hyperparam_sensitivity.py` | `fig4_hyperparam_sensitivity.{png,pdf,svg}` | `表6 超参数敏感性` |
| 图5  不同消融变体在ECOLI70和LightTunnel上的结构误差分解 | `fig5_ablation_errors.py` | `fig5_ablation_errors.{png,pdf,svg}` | `表5 消融实验` |
| 图6  不同方法在各数据集上的运行时间对比 | `fig6_runtime_comparison.py` | `fig6_runtime_comparison.{png,pdf,svg}` | `表7 运行时间与三阶段分解` |
| 图7  不同规模数据集上BCN各阶段的运行时间分解 | `fig7_stage_time_breakdown.py` | `fig7_stage_time_breakdown.{png,pdf,svg}` | `表7 运行时间与三阶段分解` |

## 一键重新渲染

```powershell
python figures/run_all_figures.py
```

也可单独运行任意 `fig*.py` 脚本重绘单张图。
