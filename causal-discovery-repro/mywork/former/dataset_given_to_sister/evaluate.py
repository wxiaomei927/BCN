"""
evaluate.py —— 统一评测模块

三个方法输出图的表示方式不同，需要归一化后才能横向比较：
  · LGES / SDCD  输出 d×d 邻接矩阵，元素用 -1/0/1/-2 编码边的类型
  · CauScale、SDCD、Hybrid Top-Down 输出 d×d 邻接矩阵

核心概念：
  骨架(skeleton) —— 忽略方向，只看哪些节点对之间有边
  方向(orientation) —— 骨架上有的边，方向是否正确

  SHD = 骨架错边数 + 方向错边数
  Precision / Recall / F1 只在骨架上计算
"""

import numpy as np


def to_skeleton(A):
    """
    任意邻接矩阵 -> 0/1 无向骨架矩阵（对称）。

    注意 causal-learn 系库的编码约定：1 箭头边，-1 无向边，-2 圆头箭头。
    非零即视为有边，对称填入，这样 -1/-2 的边不会被漏掉。
    """
    A = np.asarray(A)
    n = A.shape[0]
    S = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] != 0 or A[j, i] != 0:
                S[i, j] = S[j, i] = 1
    return S


def to_directed_edges(A):
    """
    取出方向确定的边集合，返回 set of (i, j)，i -> j。

    只收 A[i, j] > 0 的边。-1（无向）在 CPDAG 里两个方向等价，
    无法判定方向，计入骨架但不计入方向评价。
    """
    A = np.asarray(A)
    n = A.shape[0]
    edges = set()
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] > 0 and A[j, i] <= 0:
                edges.add((i, j))
            elif A[j, i] > 0 and A[i, j] <= 0:
                edges.add((j, i))
    return edges


def shd_and_prf(est_graph, true_graph):
    """
    核心评测函数。输入输出都是 d×d 矩阵。

    SHD 方向错的部分统一记 1（部分文献记 2，报告里需说明约定）。
    """
    se, st = to_skeleton(est_graph), to_skeleton(true_graph)

    shd_skel = int((se != st).sum() // 2)

    true_edges = to_directed_edges(true_graph)
    est_edges = to_directed_edges(est_graph)
    dir_err = len(true_edges - est_edges)

    tp = int((se * st).sum() // 2)
    n_est = int(se.sum() // 2)
    n_true = int(st.sum() // 2)

    prec = tp / n_est if n_est else 0.0
    rec = tp / n_true if n_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    return {
        'shd': shd_skel + dir_err,
        'shd_skel': shd_skel,
        'dir_err': dir_err,
        'n_edges_est': n_est,
        'n_edges_true': n_true,
        'prec': round(prec, 4),
        'rec': round(rec, 4),
        'f1': round(f1, 4),
    }


def order_to_dense_adjacency(order, n_nodes):
    """
    拓扑序 -> 稠密有向图（CAM 剪枝的输入）。

    按拓扑序，位置靠前的指向位置靠后的，得到一个全连通 DAG。
    这只是候选图，随后还要剪枝去掉不合理的边。
    """
    order = list(order)
    A = np.zeros((n_nodes, n_nodes), dtype=int)
    for i in range(n_nodes - 1):
        for j in range(i + 1, n_nodes):
            A[order[i], order[j]] = 1
    return A


if __name__ == '__main__':
    import make_data

    print('=' * 60)
    print('真值图评自己：SHD 必须 0，F1 必须 1.0')
    W, _ = make_data.make_data(d=10, n=1000, density='ER1',
                               linear_ratio=0.5, noise='gaussian', seed=1,
                               verbose=False)
    r = shd_and_prf(W, W)
    print(f'  SHD={r["shd"]}  F1={r["f1"]}')
    assert r['shd'] == 0 and abs(r['f1'] - 1.0) < 1e-9

    print()
    print('SHD 三个组成部分（真值图：0->1, 2->3，共 2 条边）')
    d = 4
    true = np.zeros((d, d), dtype=int)
    true[0, 1] = true[2, 3] = 1

    empty = np.zeros((d, d), dtype=int)
    print(f'  漏 2 条边:SHD={shd_and_prf(empty, true)["shd"]}')

    extra = true.copy()
    extra[0, 3] = 1
    print(f'  多 1 条边:        SHD={shd_and_prf(extra, true)["shd"]}')

    flip = true.copy()
    flip[0, 1], flip[1, 0] = 0, 1
    print(f'  反 1 条方向:      SHD={shd_and_prf(flip, true)["shd"]}  '
          f'F1={shd_and_prf(flip, true)["f1"]}（骨架对，F1仍为1）')

    und = true.copy()
    und[0, 1] = -1
    print(f'  0->1 改成无向:    SHD={shd_and_prf(und, true)["shd"]}  '
          f'（骨架算存在，方向记 1 错）')

    print()
    print('CPDAG 编码处理：0->1, 1--2, 3o->2')
    cpdag = np.zeros((4, d), dtype=int)
    cpdag[0, 1] = 1
    cpdag[1, 2] = -1
    cpdag[3, 2] = -2
    S = to_skeleton(cpdag)
    E = to_directed_edges(cpdag)
    print(f'  骨架边数={S.sum() // 2}（应为 3）')
    print(f'  确定有向边={sorted(E)}（应只有 (0,1)）')
    assert S.sum() // 2 == 3 and E == {(0, 1)}

    print()
    print('拓扑序 -> 稠密图')
    dense = order_to_dense_adjacency([2, 0, 3, 1], 4)
    print(f'  顺序 [2,0,3,1] -> 边数 {int(dense.sum())}（全连通 DAG 应为 6）')
    assert int(dense.sum()) == 6
    print()
    print('全部通过')