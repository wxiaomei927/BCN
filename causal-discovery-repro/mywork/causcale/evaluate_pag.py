"""
evaluate_pag.py —— PAG 类输出（DiCoLa）的评测模块

为什么要单独一个文件
--------------------
现有 evaluate.py 面向的是「有向无环图 / CPDAG」这一类输出，编码约定为：

    A[i,j] = 1    i -> j
    A[i,j] = -1   无向边（两个方向等价）
    A[i,j] = -2   圆头箭头

在这个约定下 SHD = 骨架错 + 方向错 是有意义的。

DiCoLa 输出的是 PAG（部分祖先图），端点编码完全不同，多出第三种端点「圆头」，
表示这条边的方向不可判定，可能存在未观测到的隐变量。PAG 的圆头与 CPDAG 的
无向边不是同一个东西：前者是「不知道」，后者是「两个方向等价」。

更要紧的是，DiCoLa 官方实现只输出骨架、不做定向 —— 源码
DiCoLa/Recursive_PAG.py 的 pag_learner 最后直接 return skel，
叶子学习器给出的方向信息在合并时被丢弃。若把它的输出按 evaluate.py 的
SHD 口径去算，方向错会恒等于真值有向边总数，这个数字是假的。

所以本模块独立实现，并且从接口上就不提供 SHD 与方向错误，
从源头杜绝「把方向弃权当成方向做错」这种误算。

用法：
    import evaluate_pag
    A = evaluate_pag.pag_to_matrix(res['PAG.DataFrame'])
    r = evaluate_pag.skeleton_prf(A, W_true)
"""

import numpy as np

# PAG 的端点编码（pcalg 风格）
PAG_NULL = 0
PAG_CIRCLE = 1
PAG_ARROW = 2
PAG_TAIL = 3


def pag_to_matrix(pag_df):
    """
    PAG 的 DataFrame（pcalg 风格端点）-> 我们的 d×d 邻接矩阵编码。

    编码约定（已对 dicola/compare_algs/fci_alg.py 的 causal_learn_to_pcalg
    以及 FCI 的实际输出核实，不是推断）：

        0 = 无边
        1 = 圆头 o
        2 = 箭头 >
        3 = 尾  -

    且 df[i, j] 记的是「边 i—j 在 j 那一端」的标记，于是

        df[i,j]=2 且 df[j,i]=3   ⟺  i -> j
        df[i,j]=2 且 df[j,i]=1   ⟺  i o-> j   （半定向）
        df[i,j]=1 且 df[j,i]=1   ⟺  i o-o j   （完全无定向）
        df[i,j]=2 且 df[j,i]=2   ⟺  i <-> j   （双向）

    转换到我们的约定（A[i,j]=1 表 i->j，-1 表无向）：

        尾在 i 端          ⟹  i 是 j 的祖先，方向 i->j 确定，记 A[i,j] = 1
        尾在 j 端          ⟹  j 是 i 的祖先，记 A[j,i] = 1
        箭头在 j 端、圆头在 i 端 ⟹ i o-> j，方向可能是 i->j，记 A[i,j] = 1
        箭头在 i 端、圆头在 j 端 ⟹ j o-> i，记 A[j,i] = 1
        其余（o-o、<->、尾尾）⟹ 方向不可判定，记 A[i,j] = A[j,i] = -1

    「半定向按方向计」这一条对应 PAG 的语义：尾端断言该点是祖先，
    箭头端断言该点有父节点，箭头落在 j 端说明 j 是后代。
    """
    M = pag_df.values if hasattr(pag_df, 'values') else np.asarray(pag_df)
    M = np.asarray(M)
    n = M.shape[0]
    A = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(i + 1, n):
            a = int(M[i, j])   # j 那一端的标记
            b = int(M[j, i])   # i 那一端的标记
            if a == PAG_NULL and b == PAG_NULL:
                continue
            if b == PAG_TAIL and a == PAG_TAIL:
                A[i, j] = A[j, i] = -1          # 尾尾，方向不可判定
            elif b == PAG_TAIL:
                A[i, j] = 1                    # i 是祖先
            elif a == PAG_TAIL:
                A[j, i] = 1                    # j 是祖先
            elif b == PAG_ARROW and a == PAG_ARROW:
                A[i, j] = A[j, i] = -1          # 双向，方向不可判定
            elif b == PAG_ARROW:
                A[j, i] = 1                    # j o-> i
            elif a == PAG_ARROW:
                A[i, j] = 1                    # i o-> j
            else:
                A[i, j] = A[j, i] = -1          # o-o

    return A


def to_skeleton(A):
    """任意邻接矩阵 -> 0/1 无向骨架矩阵（对称）。非零即视为有边。"""
    A = np.asarray(A)
    n = A.shape[0]
    S = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] != 0 or A[j, i] != 0:
                S[i, j] = S[j, i] = 1
    return S


def skeleton_prf(est_graph, true_graph):
    """
    只算骨架类指标：骨架SHD、精确率、召回率、F1、边数。

    **不返回 SHD 与方向错误**。PAG 的方向端点语义与 CPDAG 不同，
    且 DiCoLa 官方实现不做定向，SHD 在此没有定义。

    精确率、召回率、F1 都只在骨架上计算，与 evaluate.py 的同名指标
    口径完全一致，因此 DiCoLa 与其余三个方法的这些数字可以直接比较。
    """
    se, st = to_skeleton(est_graph), to_skeleton(true_graph)

    shd_skel = int((se != st).sum() // 2)
    tp = int((se * st).sum() // 2)
    n_est = int(se.sum() // 2)
    n_true = int(st.sum() // 2)

    prec = tp / n_est if n_est else 0.0
    rec = tp / n_true if n_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    return {
        'shd_skel': shd_skel,
        'prec': round(prec, 4),
        'rec': round(rec, 4),
        'f1': round(f1, 4),
        'n_edges_est': n_est,
        'n_edges_true': n_true,
    }


if __name__ == '__main__':
    import importlib.util
    import os

    print('=' * 64)
    print('PAG 端点编码转换自测')

    def make_pag(n, pairs):
        """构造一个 PAG 的 DataFrame，pairs 里每一项是 (i, j, i端标记, j端标记)。"""
        import pandas as pd
        M = np.zeros((n, n), dtype=int)
        for i, j, mi, mj in pairs:
            M[i, j] = mj   # df[i,j] 记 j 端
            M[j, i] = mi   # df[j,i] 记 i 端
        idx = [f'X{i}' for i in range(n)]
        return pd.DataFrame(M, index=idx, columns=idx)

    # i->j：j 端箭头、 i 端尾
    A = pag_to_matrix(make_pag(2, [(0, 1, PAG_TAIL, PAG_ARROW)]))
    assert A[0, 1] == 1 and A[1, 0] == 0, A
    print('  i -> j        转换正确')

    # j->i：i 端箭头、j 端尾
    A = pag_to_matrix(make_pag(2, [(0, 1, PAG_ARROW, PAG_TAIL)]))
    assert A[1, 0] == 1 and A[0, 1] == 0, A
    print('  j -> i        转换正确')

    # i o-> j：j 端箭头、i 端圆头
    A = pag_to_matrix(make_pag(2, [(0, 1, PAG_CIRCLE, PAG_ARROW)]))
    assert A[0, 1] == 1 and A[1, 0] == 0, A
    print('  i o-> j       转换正确')

    # o-o：两端都是圆头
    A = pag_to_matrix(make_pag(2, [(0, 1, PAG_CIRCLE, PAG_CIRCLE)]))
    assert A[0, 1] == -1 and A[1, 0] == -1, A
    print('  i o-o j       转换正确')

    # <->：两端都是箭头
    A = pag_to_matrix(make_pag(2, [(0, 1, PAG_ARROW, PAG_ARROW)]))
    assert A[0, 1] == -1 and A[1, 0] == -1, A
    print('  i <-> j       转换正确')

    print()
    print('=' * 64)
    print('骨架指标自测')
    # 真值：0->1, 2->3，共 2 条边
    true = np.zeros((4, 4), dtype=int)
    true[0, 1] = true[2, 3] = 1
    # 估计：0->1 正确，2->3 漏掉，多出一条 0->3
    est = np.zeros((4, 4), dtype=int)
    est[0, 1] = 1
    est[0, 3] = 1
    r = skeleton_prf(est, true)
    assert r['shd_skel'] == 2, r
    assert r['prec'] == 0.5 and r['rec'] == 0.5 and r['f1'] == 0.5, r
    print(f'  骨架SHD={r["shd_skel"]}  P={r["prec"]}  R={r["rec"]}  F1={r["f1"]}')

    # 结果里不应出现 SHD 与方向错误
    assert 'shd' not in r and 'dir_err' not in r
    print('  结果中不含 shd / dir_err，符合设计')

    print()
    print('=' * 64)
    print('与 evaluate.py 的骨架口径一致性核对')
    spec = importlib.util.spec_from_file_location(
        'eval_ref', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '1022', 'evaluate.py'))
    eval_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_ref)
    rng = np.random.default_rng(7)
    for _ in range(20):
        n = rng.integers(4, 9)
        M = rng.integers(-2, 2, size=(n, n))
        M = np.triu(M, 1)
        A = M + M.T
        assert np.array_equal(to_skeleton(A), eval_ref.to_skeleton(A))
    print('  随机 20 组矩阵，to_skeleton 输出与 evaluate.py 完全一致')
    print()
    print('全部通过')
