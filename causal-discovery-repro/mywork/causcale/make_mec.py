"""把 5 张真值 DAG 转成马尔可夫等价类代表并固化为缓存文件。

与 LightTunnel 实验同一口径：纯观测数据只能识别到马尔可夫等价类，
故评测真值用 CPDAG 而不是原 DAG。缓存成文件是为了让五个方法各自的
Python 环境都能直接读取，不必依赖只有 lges 环境才有的 ges 包。

必须用 lges 环境运行：
    D:/code/envs/lges/Scripts/python.exe make_mec.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'data_p100_e400_n1000_linear_er_structural')
REPOS = r'D:\code\causal-discovery-repro'

sys.path.insert(0, os.path.join(REPOS, 'lges'))
import ges.ges.utils as utils  # noqa: E402


def check_mec(M, n_edges):
    """编码来自 ges.utils.dag_to_cpdag：(1,0) 为 i->j，(1,1) 为无向边。"""
    skel = int(((M != 0) | (M.T != 0)).sum() // 2)
    assert skel == n_edges, f'MEC 骨架边数 {skel} 与 DAG 边数 {n_edges} 不一致'

    n_directed = n_undirected = 0
    n = M.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = abs(M[i, j]), abs(M[j, i])
            if a and b:
                n_undirected += 1
            elif a or b:
                n_directed += 1
    assert n_directed + n_undirected == n_edges
    return n_directed, n_undirected


def main():
    for k in range(1, 6):
        W = np.load(os.path.join(DATA, f'DAG{k}.npy'))
        n_edges = int(np.count_nonzero(W))
        M = utils.dag_to_cpdag(W.copy())
        n_dir, n_undir = check_mec(M, n_edges)
        np.save(os.path.join(DATA, f'mec{k}.npy'), M)
        print(f'图 {k}: DAG {n_edges} 边 -> MEC 可定向 {n_dir} 条、无向 {n_undir} 条')


if __name__ == '__main__':
    main()
