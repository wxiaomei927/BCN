"""CauScale 合成测试集加载：5 张独立图，每张返回数据与真值。

数据由 gen_obs.py 按 CauScale 论文合成测试集设定生成：
ER 随机 DAG、100 变量、期望度 4.0、每图 1000 行纯观测、linear 机制、
根节点 Uniform(-1,1)、噪声 variable_gaussian 系数 0.4。

评测真值用 dag_to_cpdag 转出的等价类代表（mec{k}.npy），
与 LightTunnel 实验口径一致；五个方法的输出统一交给 evaluate.py
或 evaluate_pag.py 评测。

用法：
    from load_causcale import load_causcale, N_GRAPHS
    for k in range(1, N_GRAPHS + 1):
        X, W_dag, W_mec = load_causcale(k)
        result = evaluate.shd_and_prf(est, W_mec)
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'data_p100_e400_n1000_linear_er_structural')

N_GRAPHS = 5
N_NODES = 100
N_ROWS = 1000


def load_causcale(k=1, standardize=True):
    """返回第 k 张图的 (X, W_dag, W_mec)。

    X 为 1000x100 连续观测数据；W_dag 为 100x100 的 0/1 有向真值；
    W_mec 为等价类代表，评测时传 W_mec、不传 W_dag。

    standardize=True 做逐变量零均值单位方差标准化。官方脚本的
    --rescale 开关无效（fit_transform 返回值未赋回），故在这里补做，
    与 LightTunnel 实验口径一致；逐变量仿射变换不改变依赖结构与真值图。
    """
    assert 1 <= k <= N_GRAPHS, k
    X = np.load(os.path.join(DATA, f'data{k}.npy'))
    W_dag = np.load(os.path.join(DATA, f'DAG{k}.npy'))
    W_mec = np.load(os.path.join(DATA, f'mec{k}.npy'))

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
        n_dir = n_undir = 0
        for i in range(N_NODES):
            for j in range(i + 1, N_NODES):
                a, b = abs(W_mec[i, j]), abs(W_mec[j, i])
                if a and b:
                    n_undir += 1
                elif a or b:
                    n_dir += 1
        print(f'图 {k}: X {X.shape} 均值 {X.mean():.2e} 标准差 {X.std():.3f} | '
              f'DAG {int(np.count_nonzero(W_dag))} 边 | '
              f'MEC 可定向 {n_dir} 无向 {n_undir}')
    print('加载层自检通过。')
