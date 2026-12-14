"""
load_causcale.py —— CauScale 合成测试集的数据与真值加载。

数据由 CauScale 官方生成脚本按论文合成测试集的 linear 机制一组设定产出：
Erdős–Rényi 随机 DAG，100 个变量，期望度 4.0，每张图 1000 行纯观测连续数据，
共 5 张独立图。机制为 X_i = Σ w_ij·PA_i + N_i，权重取自 Uniform(0.25, 1) 并
随机取正负，根节点服从 Uniform(-1, 1)，噪声为 variable_gaussian，噪声系数 0.4。

每张图配三份文件：data{k}.npy 为观测数据，DAG{k}.npy 为 0/1 有向真值邻接矩阵，
mec{k}.npy 为该真值图的马尔可夫等价类代表。观测数据只能识别到等价类，
故评测统一以 W_mec 为真值，不直接使用 W_dag。

mec{k}.npy 须随包保留：备用重算路径的端点编码与本文件不同，重算结果不一致，
故本模块只读取随包文件。
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

N_GRAPHS = 5
N_NODES = 100
N_ROWS = 1000


def load_causcale(k=1, standardize=True):
    """返回第 k 张图的 (X, W_dag, W_mec)，评测时以 W_mec 作真值，不传 W_dag。

    standardize=True 时对每个变量作零均值单位方差标准化；逐变量仿射变换
    不改变依赖结构与真值图，与本项目其他数据集的口径一致。
    """
    assert 1 <= k <= N_GRAPHS, k
    X = np.load(os.path.join(HERE, f'data{k}.npy'))
    W_dag = np.load(os.path.join(HERE, f'DAG{k}.npy'))
    W_mec = np.load(os.path.join(HERE, f'mec{k}.npy'))

    assert X.shape == (N_ROWS, N_NODES), (k, X.shape)
    assert W_dag.shape == (N_NODES, N_NODES), (k, W_dag.shape)
    assert W_mec.shape == (N_NODES, N_NODES), (k, W_mec.shape)
    assert np.isfinite(X).all(), k
    assert np.trace(W_dag) == 0, k

    n_edges = int(np.count_nonzero(W_dag))
    skel = int(((W_mec != 0) | (W_mec.T != 0)).sum() // 2)
    assert skel == n_edges, f'图 {k}: MEC 骨架 {skel} 与 DAG 边数 {n_edges} 不一致'

    if standardize:
        X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, W_dag, W_mec


if __name__ == '__main__':
    for k in range(1, N_GRAPHS + 1):
        X, W_dag, W_mec = load_causcale(k)
        print(f'图 {k}: X {X.shape}, 真值 {int(np.count_nonzero(W_dag))} 条边, '
              f'标准化后均值 {X.mean():.2e}, 标准差 {X.std():.3f}')
    print('自检通过。')
