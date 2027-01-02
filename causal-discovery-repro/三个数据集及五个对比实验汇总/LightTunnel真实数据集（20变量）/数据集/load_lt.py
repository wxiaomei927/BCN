"""
load_lt.py —— Causal Chamber light tunnel 数据加载与真值图构造

数据集：Causal Chamber 的 light tunnel（standard 配置）参考实验 uniform_reference.csv
    论文：Juan L. Gamella, Jonas Peters, Peter Bühlmann.
         Causal chambers as a real-world physical testbed for AI methodology.
         Nature Machine Intelligence, 7:107-118 (2025). doi:10.1038/s42256-024-00964-x
    下载：https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_interventions_standard_v1.zip
         md5 476664d024f88e8b7640998bb5e9ee33（与官方 README 一致，已校验）
    许可：数据 CC BY 4.0，软件 MIT
    Python 包：pip install causalchamber

取官方 38 变量全图中的 20 个变量子图，与官方因果发现案例（任务 a1）所用变量集
一致，对应 39 条真值边。观测数据只能识别到马尔可夫等价类，故评测真值取等价类
代表，其中 37 条边可定向、2 条保持无向。
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
DATA_FILE = os.path.join(HERE, 'uniform_reference.csv')

# 子图的 20 个变量，与官方论文配套 notebook case_studies/causal_discovery_iid.ipynb
# 第 14 单元的变量列表一致，该 notebook 的任务 a1 即论文 Fig.5a 的因果发现案例。
SUBGRAPH_VARS = [
    'red', 'green', 'blue', 'current',
    'ir_1', 'ir_2', 'ir_3', 'vis_1', 'vis_2', 'vis_3',
    'pol_1', 'pol_2', 'angle_1', 'angle_2',
    'l_11', 'l_12', 'l_21', 'l_22', 'l_31', 'l_32',
]

N_NODES = 20
N_EDGES = 39

# 观测数据的行数。官方参考实验有 10000 行，全量用会让 CauScale 不可行：
# 其排序阶段的核回归每次要建 n×n 核矩阵，10000 行时单个 763 MB，
# 实测 20 变量 10000 行时排序阶段 590 秒仍未跑完。取 3000 行是折中，
# 与官方论文用全量的做法不同，写论文时需说明该选择。
N_ROWS = 3000


def load_data(n_rows=None, seed=0, standardize=True):
    """读入观测数据，返回 (X, 变量名列表)。

    n_rows 不为 None 时按行随机抽样（固定 seed）。原始数据 10000 行，
    是 light tunnel 参考实验的全量观测。

    standardize=True 时做零均值单位方差标准化。各变量量纲差异极大，
    ir_1 是 0~26974 的实测量而 red/green/blue 是 0~85 的整数档位，
    SDCD 官方实现在未标准化数据上直接发散，标准化后正常输出，
    故此处标准化是为与既有实验口径一致，不是对算法的改动。
    """
    df = pd.read_csv(DATA_FILE)
    if n_rows is not None and n_rows < len(df):
        df = df.sample(n=n_rows, random_state=seed).reset_index(drop=True)
    X = df[SUBGRAPH_VARS].to_numpy(dtype=float)
    assert X.shape[1] == N_NODES
    if standardize:
        X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, list(SUBGRAPH_VARS)


def true_dag():
    """子图的真值 DAG，编码同 causal-learn：1 表示 i -> j。

    真值边表不手写，从 ground_truth_lt.py 取：它是 causalchamber 包的
    ground_truth/main.py 副本，graph('lt', 'standard') 返回 38 变量 57 边的
    邻接矩阵，取 [SUBGRAPH_VARS, SUBGRAPH_VARS] 即得本子图的 39 边真值。
    """
    from ground_truth_lt import graph
    full = graph('lt', 'standard')
    W = full.loc[SUBGRAPH_VARS, SUBGRAPH_VARS].to_numpy(dtype=int)
    assert W.shape == (N_NODES, N_NODES), f'真值矩阵维度异常：{W.shape}'
    assert W.sum() == N_EDGES, f'真值边数应为 {N_EDGES}，实得 {W.sum()}'
    return W


def dag_to_mec(W):
    """DAG -> 马尔可夫等价类代表（CPDAG）。

    与 Sachs 实验用同一套口径：输出等价类代表的方法不该被拿 DAG 直接扣方向分。
    真值图固定成一份数据文件随数据集分发，不依赖哪个方法的环境先跑。
    """
    cache = os.path.join(HERE, 'lt_mec.npy')
    if os.path.exists(cache):
        return np.load(cache)

    # 下面两条重算路径都需要 causal-learn 或本机的 lges 仓库，
    # 随包分发时走不到（lt_mec.npy 已存在）。
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    try:
        import ges.ges.utils as utils
    except ImportError:
        from causallearn.graph.GeneralGraph import GeneralGraph
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.utils.DAG2CPDAG import dag2cpdag

        g = GeneralGraph([GraphNode(str(i)) for i in range(W.shape[0])])
        nodes = g.nodes
        for i in range(W.shape[0]):
            for j in range(W.shape[0]):
                if W[i, j] != 0:
                    g.add_directed_edge(nodes[i], nodes[j])
        return dag2cpdag(g).graph
    return utils.dag_to_cpdag(W.copy())


def check_mec(M):
    """断言 MEC 的关键性质：骨架边数不变，且可定向边占绝大多数。

    编码约定（本缓存文件由 LGES 环境的 dag_to_cpdag 生成）：
        (1, 0) 表示 i -> j，(0, 1) 表示 j -> i，(1, 1) 表示无向边，(0, 0) 表示无边。
    故两位置绝对值都非零即无向边，只有一个位置非零即该方向已定向。
    判断时一律取绝对值，不依赖具体数值。
    """
    skel = ((M != 0) | (M.T != 0)).sum() // 2
    assert skel == N_EDGES, f'MEC 骨架边数应为 {N_EDGES}，实得 {skel}'

    n_directed = 0
    n_undirected = 0
    for i in range(N_NODES):
        for j in range(i + 1, N_NODES):
            a, b = abs(M[i, j]), abs(M[j, i])
            if a != 0 and b != 0:
                n_undirected += 1
            elif a != 0 or b != 0:
                n_directed += 1
    assert n_directed + n_undirected == N_EDGES, \
        f'MEC 边数应为 {N_EDGES}，实得 {n_directed + n_undirected}'
    assert n_directed >= N_EDGES - 2, \
        f'可定向边应至少 {N_EDGES - 2} 条，实得 {n_directed}'
    print(f'MEC 检查：骨架 {N_EDGES} 条边，其中可定向 {n_directed} 条、'
          f'无向 {n_undirected} 条')
    return n_directed, n_undirected


def load_lt(n_rows=None, seed=0, standardize=True):
    """返回 (X, W_dag, W_mec)。评测时用 W_mec 作真值。"""
    X, _ = load_data(n_rows=n_rows, seed=seed, standardize=standardize)
    W_dag = true_dag()
    W_mec = dag_to_mec(W_dag)
    check_mec(W_mec)
    return X, W_dag, W_mec


if __name__ == '__main__':
    X, W_dag, W_mec = load_lt()
    print('=' * 60)
    print(f'数据：{X.shape[0]} 行 x {X.shape[1]} 列，纯观测连续')
    print(f'变量：{", ".join(SUBGRAPH_VARS)}')
    print(f'真值 DAG：{N_EDGES} 条边')

    print()
    print('各变量唯一值个数（确认无常量列）：')
    for j, v in enumerate(SUBGRAPH_VARS):
        u = len(np.unique(X[:, j]))
        print(f'  {v:<8} {u:>6}   min={X[:, j].min():.2f} max={X[:, j].max():.2f}')
        assert u > 1, f'变量 {v} 是常量，必须排除'

    print()
    print('自检通过。')
