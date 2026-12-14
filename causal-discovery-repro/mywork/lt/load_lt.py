"""
load_lt.py —— Causal Chamber light tunnel 数据加载与真值图构造

数据集：Causal Chamber™ 的 light tunnel（standard 配置）参考实验 uniform_reference.csv
    论文：Juan L. Gamella, Jonas Peters, Peter Bühlmann.
         *Causal chambers as a real-world physical testbed for AI methodology.*
         Nature Machine Intelligence, 7:107–118 (2025). doi:10.1038/s42256-024-00964-x
    下载：https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_interventions_standard_v1.zip
         md5 476664d024f88e8b7640998bb5e9ee33（与官方 README 一致，已校验）
    许可：数据 CC BY 4.0，软件 MIT
    Python 包：pip install causalchamber

选它的理由（相对我们已有的 Sachs）：
    1. **年份新**。Sachs 是 2005 年的数据，本数据集论文是 2025 年 Nature Machine Intelligence，
       且数据集在 2025-11 有 Zenodo 更新版；已被 2026 年的 CausalArena 基准
       列为「真实世界外部验证轨道」之一（与 Sachs 并列）。
    2. **真值是机器可读的 DAG**，且经过物理实验验证（不是从数据反推的共识网络）。
       真值边表来自 causalchamber 包的 causalchamber/ground_truth/main.py，
       light tunnel standard 配置定义为 38 变量 57 边。
    3. **真实物理测量**，含传感器噪声与非线性（Malus 定律：cos²(θ1−θ2)），
       补上了我们前三个数据集（线性高斯 / 线性-非线性混合 / 蛋白网络）缺少的
       「真实非线性 + 真实噪声」这一类场景。

为什么只用 20 个变量的子图（而不是官方 38 变量全图）：
    官方全图 38 节点 57 边，候选边 703 条，比已实测会失败的 MAGIC-NIAB（44 节点 66 边）
    更稠密，LoSAM 的 CAM 剪枝必然失效。
    故取论文因果发现案例（任务 a1）所用的那 20 个变量——与官方 notebook
    case_studies/causal_discovery_iid.ipynb 第 14 单元的变量列表完全一致，
    也与 TSCD、DAG-FM、I-FLOP、FoundCause 四篇使用该数据集的论文口径一致。

    这 20 个变量里包含 current 与 angle_1/angle_2。官方 variables.csv 揭示了
    后两者的身份：pol_1/pol_2 的 LaTeX 名是 θ₁/θ₂（偏振片角度，执行量），
    而 angle_1/angle_2 是 θ̃₁/θ̃₂（带波浪号 = 传感器读数，不可操纵），
    即偏振片角度的电压编码。保留它们是为了与论文官方变量集一致。

真值图口径：与 Sachs 实验一致，取真值 DAG 的马尔可夫等价类代表（CPDAG）作评测真值。
    这 20 节点子图含 v-结构，MEC 中 37 条边可定向、2 条无向，
    故方向类指标有判别意义但不完全——这与 Sachs「MEC 全无向、方向错恒为 0」不同，
    但也不同于早期 13 节点子图「26 条边全部可定向」。
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
DATA_FILE = os.path.join(HERE, 'uniform_reference.csv')

# 选定的子图：20 节点 / 39 边
# 变量列表与官方论文配套 notebook case_studies/causal_discovery_iid.ipynb
# 第 14 单元完全一致（该 notebook 的任务 a1 即论文 Fig.5a 的因果发现案例）。
SUBGRAPH_VARS = [
    'red', 'green', 'blue', 'current',
    'ir_1', 'ir_2', 'ir_3', 'vis_1', 'vis_2', 'vis_3',
    'pol_1', 'pol_2', 'angle_1', 'angle_2',
    'l_11', 'l_12', 'l_21', 'l_22', 'l_31', 'l_32',
]

N_NODES = 20
N_EDGES = 39

# 观测数据的行数。官方参考实验有 10000 行，全量用会让 LoSAM 不可行：
# 其 TDLHD 排序里的 HSIC/KCI 检验每次要建 n×n 核矩阵（n=10000 时单个 763 MB），
# 耗时约 O(n^1.7)，实测 20 变量 10000 行时排序阶段 590 秒仍未跑完。
# 取 3000 行是使五个方法都能在可接受时间内跑完的折中，
# 与官方论文、DAG-FM、I-FLOP、FoundCause 使用全量 10000 行的做法不同，
# 故在论文中需明确说明该选择及其理由。
N_ROWS = 3000


def load_data(n_rows=None, seed=0, standardize=True):
    """读入观测数据，返回 (X, 变量名列表)。

    n_rows 不为 None 时按行随机抽样（固定 seed）。
    原始数据 10000 行，是 light tunnel 参考实验的全量观测。

    standardize=True 时做零均值单位方差标准化，理由：
        本数据集各变量量纲差异极大——red/green/blue 是 0~85 的整数档位，
        l_11/l_12 是 0~170 的整数档位，而 ir_1 是 0~26974 的实测量。
        实测 SDCD 官方实现在未标准化数据上直接发散（输出 0 条边、
        训练 loss 停在 1e6 量级），标准化后正常输出 21 条边。
        原因是 SDCD 的 SDCD() 构造函数里 standard_scale 参数默认 False
        （sdcd/models/_sdcd.py 第 72 行），官方实现不自动缩放；
        我们在合成实验里能用是因为 make_data 第 180 行已经 standardize 过。
        故此处的标准化是让本数据集与既有实验口径一致，不是对算法的改动。

        标准化不改变变量间的依赖结构（仿射变换对每个变量独立进行），
        故真值图不受影响，评测指标可比。
        LoSAM 内部本来就会做 StandardScaler，LGES 用的是 GaussObsL0Pen
        评分（其内部自带标准化），两者不受影响。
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

    真值边表不手写，而是从官方真值定义文件自动取子图：
    ground_truth_lt.py 是 causalchamber 包的 ground_truth/main.py 副本，
    其 graph('lt', 'standard') 返回 light tunnel standard 配置的
    38 变量 57 边邻接矩阵（DataFrame，行列标签为变量名）。
    取 [SUBGRAPH_VARS, SUBGRAPH_VARS] 即得本子图的 39 边真值。
    手抄 39 条边容易出错，且官方文件更新后不会自动跟随，故改为程序化取。
    """
    from ground_truth_lt import graph
    full = graph('lt', 'standard')
    W = full.loc[SUBGRAPH_VARS, SUBGRAPH_VARS].to_numpy(dtype=int)
    assert W.shape == (N_NODES, N_NODES), f'真值矩阵维度异常：{W.shape}'
    assert W.sum() == N_EDGES, f'真值边数应为 {N_EDGES}，实得 {W.sum()}'
    return W


def dag_to_mec(W):
    """DAG -> 马尔可夫等价类代表（CPDAG）。

    与 Sachs 实验用同一套口径（见 load_sachs.py 的说明）：
    输出等价类代表的方法（LGES、LoSAM 的 CAM 剪枝）不该被拿 DAG 直接扣方向分。
    真值图是数据集的属性，故固定成一份数据文件随数据集分发，
    不依赖哪个方法的环境先跑。
    """
    cache = os.path.join(HERE, 'lt_mec.npy')
    if os.path.exists(cache):
        return np.load(cache)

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
    故「两位置绝对值都非零」= 无向边；只有一个位置非零 = 该方向已定向。
    注意 causal-learn 的 dag2cpdag 用 -1/1 表示有向边，数值不同但语义一致，
    故判断时一律取绝对值，不依赖具体数值。

    本子图含 v-结构，故 MEC 中大部分边可定向（实测 20 节点子图为 37 可定向 + 2 无向），
    方向类指标有判别意义但不完全——既不同于 Sachs（MEC 全无向、方向错恒为 0），
    也不同于早期试过的 13 节点子图（26 条边全部可定向）。
    若下面的断言失败，说明真值构造出了问题。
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
    """返回 (X, W_dag, W_mec)。评测时用 W_mec 作真值。

    standardize=True（默认）做零均值单位方差标准化，理由见 load_data 的文档。
    """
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

    # 每个变量的唯一值个数，确认没有常量列
    print()
    print('各变量唯一值个数（确认无常量列）：')
    for j, v in enumerate(SUBGRAPH_VARS):
        u = len(np.unique(X[:, j]))
        print(f'  {v:<8} {u:>6}   min={X[:, j].min():.2f} max={X[:, j].max():.2f}')
        assert u > 1, f'变量 {v} 是常量，必须排除'

    print()
    print('自检通过。')
