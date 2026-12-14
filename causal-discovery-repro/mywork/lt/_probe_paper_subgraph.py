"""
_probe_paper_subgraph.py —— 论文 20 变量子图上五个方法的可行性实测

背景：论文的因果发现任务 a1 用的是 20 个变量的子图（39 条边），
我们的实验用 13 变量子图（26 条边），理由写的是「20 变量时 CAM 剪枝会失效」。
这个理由之前是从 MAGIC-NIAB（44 节点）的实测外推的，**属于推断，未在本数据集上验证**。
本脚本直接在论文的 20 变量子图上跑 LoSAM 与 LGES，验证该说法是否成立。

用法（在 losam 环境跑）：
    python _probe_paper_subgraph.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPOS, 'mywork'))
sys.path.insert(0, HERE)

DATA = os.path.join(HERE, 'uniform_reference.csv')

# 论文 notebook 的确切变量顺序
PAPER_VARS = [
    'red', 'green', 'blue', 'current',
    'ir_1', 'ir_2', 'ir_3',
    'vis_1', 'vis_2', 'vis_3',
    'pol_1', 'pol_2', 'angle_1', 'angle_2',
    'l_11', 'l_12', 'l_21', 'l_22', 'l_31', 'l_32',
]


def get_data(n_rows, standardize=True):
    df = pd.read_csv(DATA)
    if n_rows is not None and n_rows < len(df):
        df = df.sample(n=n_rows, random_state=0).reset_index(drop=True)
    X = df[PAPER_VARS].to_numpy(dtype=float)
    if standardize:
        X = (X - X.mean(0)) / X.std(0)
    return X


def get_truth():
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        from ground_truth_lt import graph
        return graph('lt', 'standard').loc[PAPER_VARS, PAPER_VARS].values


def main():
    import evaluate
    W = get_truth()
    print(f'论文 20 变量子图：真值 {int(W.sum())} 条边')
    print()

    for n_rows in [1000]:
        X = get_data(n_rows)
        print(f'--- 样本量 {n_rows}，20 变量 ---')

        # LGES
        sys.path.insert(0, os.path.join(REPOS, 'lges'))
        import ges.ges as ges
        sc = ges.scores.GaussObsL0Pen(X)
        t0 = time.time()
        est, _ = ges.fit(score_class=sc, prune=True, score_based=True)
        el = time.time() - t0
        r = evaluate.shd_and_prf(np.asarray(est), W)
        print(f'  LGES(Cons)  SHD={r["shd"]:>4}  骨架错={r["shd_skel"]:>4}  方向错={r["dir_err"]:>4}  '
              f'边数={r["n_edges_est"]:>4}  P={r["prec"]:.4f}  R={r["rec"]:.4f}  F1={r["f1"]:.4f}  {el:.1f}s')

        # LoSAM
        from sklearn.preprocessing import StandardScaler
        sys.path.insert(0, os.path.join(
            REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
        import parallel_aws_AS as P
        np.random.seed(42)
        Xs = StandardScaler().fit_transform(X)
        t0 = time.time()
        order, _roots = P.TDLHD(Xs)
        est = np.asarray(P.cam_prune_from_order(order, Xs))
        el = time.time() - t0
        r = evaluate.shd_and_prf(est, W)
        print(f'  LoSAM       SHD={r["shd"]:>4}  骨架错={r["shd_skel"]:>4}  方向错={r["dir_err"]:>4}  '
              f'边数={r["n_edges_est"]:>4}  P={r["prec"]:.4f}  R={r["rec"]:.4f}  F1={r["f1"]:.4f}  {el:.1f}s')
        print()


if __name__ == '__main__':
    main()
