# 论文第 5 章配图脚本与渲染结果（《软件学报》体例 · BCN v2 定稿）

所有图表严格复刻参考范文 1（《基于自编码器的贝叶斯网嵌入及概率推理》，《软件学报》）的视觉规范：白色背景、四周黑色细实线框、无网格线、朝内刻度、英文字体 Times New Roman（STIX 数学字体）+ 中文字体宋体（SimSun），调色板与线型/标记逐项对齐参考论文嵌入的 SVG/EMF 原图，并同步导出 `300 dpi PNG`、矢量 `PDF` 与矢量 `SVG`。

## 图表清单（对应正文占位符）

| 论文图号 | 脚本 | 渲染文件 | 数据来源（[results/实验结果表.xlsx](../results/实验结果表.xlsx)） |
|---|---|---|---|
| 图 2 | [fig2_causcale_per_graph.py](fig2_causcale_per_graph.py) | `rendered/fig2_causcale_per_graph.{png,pdf,svg}` | 表 2 附 2：CauScale-NL 5 张独立图逐图 F1 与 SHD |
| 图 3 | [fig3_intervention_ate.py](fig3_intervention_ate.py) | `rendered/fig3_intervention_ate.{png,pdf,svg}` | 表 4：ECOLI70 全部 22 个非叶节点 `do` 干预 ATE RMSE |
| 图 4 | [fig4_hyperparam_sensitivity.py](fig4_hyperparam_sensitivity.py) | `rendered/fig4_hyperparam_sensitivity.{png,pdf,svg}` | 表 6：独立验证集 `ECOLI70 seed=2` 上全部 6 个核心超参（$\lambda_g,\gamma,K,\lambda_s,\lambda_c,t_{\mathrm{prune}}$）敏感性（2×3 六子图） |
| 图 5 | [fig5_ablation_errors.py](fig5_ablation_errors.py) | `rendered/fig5_ablation_errors.{png,pdf,svg}` | 表 5：ECOLI70 与 LightTunnel 上 5 组单模块消融误差三分量（漏边 / 多边 / 反向边） |
| 图 6 | [fig6_runtime_comparison.py](fig6_runtime_comparison.py) | `rendered/fig6_runtime_comparison.{png,pdf,svg}` | 表 7a：6 种方法在三个数据集上的串行运行时间对比（对数纵轴） |
| 图 7 | [fig7_stage_time_breakdown.py](fig7_stage_time_breakdown.py) | `rendered/fig7_stage_time_breakdown.{png,pdf,svg}` | 表 7b：BCN 三阶段（预筛选 / 联合优化 / 校准精修）与总耗时分解（对数纵轴） |

## 一键重新渲染

```powershell
C:\PL\anaconda3\python.exe figures\run_all_figures.py
```
