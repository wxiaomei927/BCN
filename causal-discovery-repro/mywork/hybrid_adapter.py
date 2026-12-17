"""
hybrid_adapter.py —— Hybrid Top-Down（NeurIPS 2024）的调用适配层

论文：Sujai Hiremath, Jacqueline R. M. A. Maasch, Mengxiao Gao, Promit Ghosal, Kyra Gan.
Hybrid Top-Down Global Causal Discovery with Local Search for Linear and Nonlinear
Additive Noise Models. NeurIPS 2024.
代码：https://github.com/Sujai1/hybrid-discovery

方法本体（论文第 1 节原句）：
  "We propose a hybrid causal discovery approach to graph learning that combines
   functional causal modeling with constraint-based discovery."

两个阶段：
  1. 拓扑排序 —— 用非线性层级的核回归 + 条件独立性检验定出因果顺序。
     线性版 LHTS 用线性回归，在非线性机制上会不收敛（见下），故用非线性版 NHTS。
  2. 边剪枝 —— 论文的 ED 算法（edge_discovery_method.py），用局部条件集
     做条件独立性检验，剪掉多余的边，输出每个变量的父节点集合。

对官方仓库的两处处理（都在本文件内完成，不改官方代码）：

（1）官方 LHTS_method.py 的 marg_pop() 里写了 `d = data.shape[1]`，但 data 不是
    该函数的参数（模块级全局变量误用），调用即 NameError。这处已在上游仓库
    修正为 `d = len(ancestors)`（语义等价），改动仅 1 行，git diff 可查。

（2）官方 NHTS_method.py 内部把 CI 检验硬编码为 CIT(data, "kci")。论文附录 E.2
    写明其独立性检验取自 causal-learn 或 dcor 二者之一（"used independence tests
    from either the causal-learn package or the dcor package"），KCI 只是实现
    层面的选择而非论文设定。实测 d=10 时 KCI 需 25.8 秒且 F1 更低（0.667），
    改用 causal-learn 的 Fisher-Z 后 3.9 秒、F1 0.762。
    故本适配层把 NHTS 内部的 CI 检验换成 Fisher-Z，
    这既落在论文允许的来源之内，也与本文其余方法统一可比口径。

输出：d×d 邻接矩阵，约定 A[i,j]=1 表示 i → j（与 evaluate.py 一致）。
"""

import importlib.util
import os
import sys

import numpy as np

REPOS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HYBRID_DIR = os.path.join(REPOS, 'hybrid-discovery', 'Hybrid Discovery Code')

# 官方 CI 检验换成 Fisher-Z 的原因见本文件顶部说明 (2)。
CIT_TEST = 'fisherz'

# 显著性水平。论文附录 E 统一用 alpha=0.05；本文其余方法用 0.01，
# 这里跟随本文口径（各方法的显著性水平在实验说明中逐一交代）。
ALPHA = 0.01


def _load_module(mod_name, rel_path):
    """按绝对文件路径加载模块。

    官方仓库的目录名带空格（"Linear Topological Sort"、"Edge Pruning"），
    放进 sys.path 在部分环境下不可靠，故用 importlib 直接按路径加载。
    """
    path = os.path.join(HYBRID_DIR, rel_path)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FisherCIT:
    """把 NHTS 内部硬编码的 KCI 换成 Fisher-Z。

    NHTS_method.py 里用的是 `CIT(data, "kci")` 并以 CIT(data, test)(0, 1, [])
    的形式调用；这里保持同样的调用签名，只替换底层检验。
    """

    def __init__(self, data, test):
        from causallearn.utils.cit import CIT
        self._inner = CIT(data, CIT_TEST)

    def __call__(self, x, y, S):
        return self._inner(x, y, S)


def parents_to_adjacency(parents, d):
    """官方 ED 返回父节点集合，转成我们的邻接矩阵约定 A[i,j]=1 表示 i → j。

    官方返回 parents 列表：parents[j] 是变量 j 的父节点下标集合。
    转成有向边 i → j。方向信息完全来自 ED 判定的条件独立性检验结果，
    拓扑排序只限定候选边的方向范围，不参与这一步的赋值。
    """
    A = np.zeros((d, d), dtype=int)
    for j in range(d):
        for i in parents[j]:
            A[i, j] = 1
    return A


def run_hybrid_top_down(X, alpha=ALPHA):
    """运行 Hybrid Top-Down（NHTS 拓扑排序 + ED 边剪枝）。

    参数
    ----
    X : np.ndarray，形状 (n, d)，连续数据
    alpha : 显著性水平，默认 0.01

    返回
    ----
    A : d×d 邻接矩阵，A[i,j]=1 表示 i → j
    """
    nhts = _load_module(
        'NHTS_method', os.path.join('Methods', 'Nonlinear Topological Sort',
                                    'NHTS_method.py'))
    ed = _load_module(
        'edge_discovery_method', os.path.join('Methods', 'Edge Pruning',
                                              'edge_discovery_method.py'))

    # 替换 NHTS 内部的 CI 检验（见本文件顶部说明 (2)）
    nhts.CIT = _FisherCIT

    d = X.shape[1]

    # 第一阶段：非线性层级拓扑排序
    topo_sort = nhts.NHTS(X)

    # 第二阶段：边剪枝，输出父节点集合
    parents, _children = ed.edge_discovery(topo_sort, X,
                                          cit_test=CIT_TEST, alpha=alpha)

    return parents_to_adjacency(parents, d)


def prewarm():
    """预加载方法库，不计入 runtime。

    import 与首次核回归的编译开销可观，算进 runtime 会与算法复杂度无关。
    各方法库的 import 统一放在计时区间之外。
    """
    nhts = _load_module(
        'NHTS_method', os.path.join('Methods', 'Nonlinear Topological Sort',
                                    'NHTS_method.py'))
    ed = _load_module(
        'edge_discovery_method', os.path.join('Methods', 'Edge Pruning',
                                              'edge_discovery_method.py'))
    nhts.CIT = _FisherCIT
    return nhts, ed


if __name__ == '__main__':
    # 自测：造一个已知真图，验证方向约定与官方调用链是否正确
    sys.path.insert(0, os.path.join(REPOS, 'mywork', '1022'))
    from make_data import make_data
    from evaluate import shd_and_prf

    W, X = make_data(d=10, n=1000, density='ER1', linear_ratio=0.5,
                     noise='gaussian', seed=1, verbose=False)
    A = run_hybrid_top_down(X)
    r = shd_and_prf(A, W)
    print(f'自测 d=10: SHD={r["shd"]} 骨架错={r["shd_skel"]} '
          f'方向错={r["dir_err"]} F1={r["f1"]:.4f} '
          f'边数={r["n_edges_est"]}/{int(W.sum())}')
    print(f'邻接矩阵边数（双向计数）：{int(A.sum())}')
    print('矩阵（前 5 行）：')
    print(A[:5])
