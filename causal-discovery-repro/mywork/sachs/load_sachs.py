"""
load_sachs.py —— 真实数据加载与真值图构造

数据来源：bnlearn 官方 Sachs 蛋白信号网络
    https://www.bnlearn.com/book-crc/code/sachs.data.txt.gz
    sha256: f780c7cb4bb92fc5fa478307f2df88ac5661787931cf4b9196a34ea059a01132
    853 行 x 11 列纯观测连续数据，制表符分隔。

只取观测部分，不用 9 个干预实验合并的 7466 行版本，
因为本文比较的三个方法都只接受观测数据。

真值图用bnlearn 官方共识网络的 17 条边 DAG，节点顺序与LGES 官方
src/experiments/sachs.py 的 define_sachs_graph() 保持一致。

评测口径为 MEC/CPDAG，而非原 DAG，原因：
    LGES 的 ges.fit() 输出的是 CPDAG（见 ges/ges/main.py 中 fit 的返回值说明），
    参考基准方法 走的 CAM 剪枝同样工作在等价类框架下。而 CPDAG 里的无向边表示
    "该方向在观测数据下不可确定"，不是"方向错误"。若拿 DAG 直接作真值，
    等于对不可确定的方向扣分，会系统性惩罚输出等价类的方法。
    因此真值也取等价类代表（对 17 边 DAG 做 dag_to_cpdag）。

已知性质：该 17 边 DAG 不含 v-结构（任一节点的两个父节点之间均另有边相连），
    故其 MEC 中 17 条边全部为无向边。LGES 的 dag_to_cpdag 与 causal-learn 的
    dag2cpdag 两个独立实现给出相同结果，已交叉验证。
    这意味着在观测数据下本数据集的方向不可识别，方向类指标不具判别意义，
    评测区分度落在骨架项。load_sachs() 会断言这一性质，被改动时立即报错。
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# mywork/sachs -> mywork -> 仓库根目录
REPOS = os.path.dirname(os.path.dirname(HERE))
DATA_FILE = os.path.join(HERE, 'sachs.data.txt')

# bnlearn 官方共识网络的 17 条边，节点顺序照抄 LGES 官方脚本
NODE_NAMES = ['Raf', 'Mek', 'Plcg', 'PIP2', 'PIP3',
              'Erk', 'Akt', 'PKA', 'PKC', 'P38', 'Jnk']

SACHS_EDGES = [
    ('Erk', 'Akt'), ('PKA', 'Akt'), ('PKA', 'Erk'), ('PKA', 'Jnk'),
    ('PKA', 'Mek'), ('PKA', 'P38'), ('PKA', 'Raf'), ('Mek', 'Erk'),
    ('PKC', 'Jnk'), ('PKC', 'Mek'), ('PKC', 'P38'), ('PKC', 'PKA'),
    ('PKC', 'Raf'), ('Raf', 'Mek'), ('PIP3', 'PIP2'), ('Plcg', 'PIP2'),
    ('Plcg', 'PIP3'),
]

N_NODES = 11
N_EDGES = 17
N_SAMPLES = 853


def load_data():
    """读入 853x11 连续观测数据。"""
    df = pd.read_csv(DATA_FILE, delimiter='\t')
    assert list(df.columns) == NODE_NAMES, f'列名与预期不符：{list(df.columns)}'
    X = df.to_numpy(dtype=float)
    assert X.shape == (N_SAMPLES, N_NODES), f'数据形状异常：{X.shape}'
    return X


def true_dag():
    """17 条边的真值 DAG，编码同causal-learn：1 表示 i->j。"""
    idx = {name: i for i, name in enumerate(NODE_NAMES)}
    W = np.zeros((N_NODES, N_NODES), dtype=int)
    for src, dst in SACHS_EDGES:
        W[idx[src], idx[dst]] = 1
    return W


def dag_to_mec(W):
    """把 DAG 转成其马尔可夫等价类代表（CPDAG）。

    真值是数据集的属性，不是某个方法的产物，所以固定成一份数据文件
    sachs_mec.npy（与 sachs.data.txt 一样随数据集一起分发）。
    这样做有两个原因：
      1. 各方法的虚拟环境依赖不同，LGES 自带的 utils.dag_to_cpdag 与
         causal-learn 的 dag2cpdag 对本数据给出的是同一张图、但数值编码不同
         （前者用 1/1 表示无向边，后者用 -1/-1）。若各环境各算各的，
         真值数组就取决于哪个环境先跑，不利于复现。
      2. LGES 那条路径要 import ges.ges.utils，而 ges 间接依赖 torch；
         DiCoLa 的环境不需要 torch，缺了它就整条链跑不通。

    缓存文件由 LGES 环境生成（与已完成的三套 Sachs 实验所用真值完全一致，
    已逐元素核对）。文件不在时回退到实时计算，两条计算路径的结果已验证
    同图（check_mec 对两种编码都通过，评测结果不受编码影响）。
    """
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'sachs_mec.npy')
    if os.path.exists(cache):
        return np.load(cache)

    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    try:
        import ges.ges.utils as utils
    except ImportError:
        # 只在 ges 本身不可用时才回退；回退路径里的错误照常抛出，避免掩盖真实问题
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
    """断言 MEC 的两条关键性质，不满足立即报错，防止后续改动静默破坏口径。

    不依赖具体编码：LGES 用 1/1 表示无向边，causal-learn 用 -1/-1，
    这里只按"两位置是否都非零"判断。
    """
    skel = ((M != 0) | (M.T != 0)).sum() // 2
    assert skel == N_EDGES, f'MEC 骨架边数应为 {N_EDGES}，实得 {skel}'

    n_directed = 0
    n_undirected = 0
    for i in range(N_NODES):
        for j in range(i + 1, N_NODES):
            a, b = M[i, j], M[j, i]
            if a != 0 and b == 0:
                n_directed += 1
            elif b != 0 and a == 0:
                n_directed += 1
            elif a != 0 and b != 0:
                n_undirected += 1
    assert n_directed == 0, f'该网络不应存在可定向边，实得 {n_directed} 条'
    assert n_undirected == N_EDGES, f'无向边数应为 {N_EDGES}，实得 {n_undirected}'
    return n_directed, n_undirected


def load_sachs():
    """返回 (X, W_dag, W_mec)。评测时用 W_mec 作真值。"""
    X = load_data()
    W_dag = true_dag()
    W_mec = dag_to_mec(W_dag)
    check_mec(W_mec)
    return X, W_dag, W_mec


if __name__ == '__main__':
    X, W_dag, W_mec = load_sachs()

    print('=' * 60)
    print(f'数据：{X.shape[0]} 行 x {X.shape[1]} 列，纯观测连续')
    print(f'变量：{", ".join(NODE_NAMES)}')

    n_d, n_u = check_mec(W_mec)
    print(f'真值 DAG：{N_EDGES} 条边')
    print(f'真值 MEC：{N_EDGES} 条边，其中可定向 {n_d} 条，无向 {n_u} 条')
    print()
    print('注意：该网络无 v-结构，纯观测数据下方向不可识别，')
    print('      故评测的区分度落在骨架项，方向类指标仅作记录。')
    print()
    print('自检通过。')