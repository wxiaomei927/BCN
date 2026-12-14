"""
_repro_paper.py —— 用论文的官方配置复现 Causal Chamber 论文的因果发现任务 a1

目的：核实我们对 light tunnel 数据集的处理是否与论文一致。

论文配置（来自 Nature Machine Intelligence 7(2):107-118, 2025 的 Methods
「Case study: causal discovery」与配套 notebook
case_studies/causal_discovery_iid.ipynb）：
  · 数据集 lt_interventions_standard_v1 的 uniform_reference 实验
  · 变量子集 20 个：red, green, blue, current, ir_1, ir_2, ir_3,
    vis_1, vis_2, vis_3, pol_1, pol_2, angle_1, angle_2,
    l_11, l_12, l_21, l_22, l_31, l_32
  · 全部 10000 行观测，**不做标准化**
  · 评分用 BIC 高斯似然：ges.fit_bic(X, phases=[forward, backward, turning])
  · 指标：对等价类里每个 DAG 算有向边的 P 与 R，报最好与最差
  · 论文报的 GES 数值：precision .55~.60，recall .56~.62

本脚本按上述配置跑一遍，与论文数值对照。

注意：本脚本只用于核实，不参与实验交付。本项目实验沿用论文的 20 变量子集，
但按固定随机种子抽取 3000 行并作零均值单位方差标准化，理由见 load_lt.py 的文档。
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPOS, 'mywork'))
sys.path.insert(0, HERE)

DATA = os.path.join(HERE, 'uniform_reference.csv')

# 论文 notebook 里的确切变量顺序
PAPER_VARS = [
    'red', 'green', 'blue', 'current',
    'ir_1', 'ir_2', 'ir_3',
    'vis_1', 'vis_2', 'vis_3',
    'pol_1', 'pol_2', 'angle_1', 'angle_2',
    'l_11', 'l_12', 'l_21', 'l_22', 'l_31', 'l_32',
]


def main():
    # 论文的 20 变量子图真值
    sys.path.insert(0, HERE)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        from ground_truth_lt import graph
        true_dag = graph('lt', 'standard').loc[PAPER_VARS, PAPER_VARS].values
    print(f'论文子图：{len(PAPER_VARS)} 变量，{int(true_dag.sum())} 条边')

    df = pd.read_csv(DATA)
    X = df[PAPER_VARS].to_numpy(dtype=float)
    print(f'数据：{X.shape[0]} 行 x {X.shape[1]} 列（未标准化，与论文一致）')

    # 论文用的 ges.fit_bic，不做标准化
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    from ges.ges.main import fit_bic
    cpdag, _ = fit_bic(X, phases=['forward', 'backward', 'turning'], debug=0)
    print('ges.fit_bic 完成')

    def precision(est, truth):
        return np.logical_and(est, truth).sum() / est.sum()

    def recall(est, truth):
        return np.logical_and(est, truth).sum() / truth.sum()

    # 枚举等价类里所有 DAG（与论文用 sempler.utils.all_dags 同一做法）
    sys.path.insert(0, os.path.join(REPOS, 'mywork'))
    try:
        import sempler.utils as su
        dags = su.all_dags(cpdag)
    except ImportError:
        # 没有 sempler 时退化为只算 CPDAG 本身
        dags = [cpdag]

    prec = [precision(d, true_dag) for d in dags]
    rec = [recall(d, true_dag) for d in dags]
    print()
    print('precision:', ' '.join('%.2f' % p for p in prec))
    print('recall:   ', ' '.join('%.2f' % r for r in rec))
    print()
    print(f'最好: P={max(prec):.2f} R={max(rec):.2f}   '
          f'最差: P={min(prec):.2f} R={min(rec):.2f}')
    print('论文报的 GES 值：precision .55~.60，recall .56~.62')
    print('=> %s' % ('一致' if 0.50 <= max(prec) <= 0.65 and 0.50 <= max(rec) <= 0.67
                     else '不一致，需排查'))


if __name__ == '__main__':
    main()
