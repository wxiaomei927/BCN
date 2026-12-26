# 第 5 章最终论文配图代码与渲染结果（严格对齐 `图.docx` 与参考源码）

本目录集中存放与 [图.docx](../../图.docx) 严格对应的 4 组论文配图脚本与高清渲染输出（同步导出 `600 dpi PNG`、矢量 `PDF` 与矢量 `SVG`，均含**单子图**与**拼合总图**，方便直接插入 Word 排版）：

| 论文图号 | 脚本 | 渲染目录 | 参考源码风格 |
|---|---|---|---|
| **图 2**（消融实验，3 库 × 4 指标） | [plot_fig2_ablation.py](plot_fig2_ablation.py) | `rendered/fig2/` | `图/实验图-智能体决策-英文论文/plot_fig/Exp3-Ablation-Studies.py` |
| **图 3**（参数影响，3 库 × 3 核心超参） | [plot_fig3_sensitivity.py](plot_fig3_sensitivity.py) | `rendered/fig3/` | `Exp3-Ablation-Studies.py`（柱状图+误差棒、无图例）+ `plot_experiment_results.py`（横坐标取值与斜体参数符号 $\gamma, K, t_{\mathrm{prune}}$） |
| **图 4**（方法执行时间，3 库各 1 子图） | [plot_fig4_methods_time.py](plot_fig4_methods_time.py) | `rendered/fig4/` | `图/实验图-基站资源分配/实验图代码/第5章/Exp_3.1.py` |
| **图 5**（消融模块执行时间，3 库各 1 子图） | [plot_fig5_modules_time.py](plot_fig5_modules_time.py) | `rendered/fig5/` | `图/实验图-基站资源分配/实验图代码/第5章/Exp_3.3.py` |

## 一键重新渲染

```powershell
C:\PL\anaconda3\python.exe paper_figures\run_all.py
```
