"""
make_data.py —— 合成因果发现实验数据生成器

按 LoSAM 论文（UAI 2025）的设定实现，并与作者源码 parallel_aws_AS.py
的 generate_quadratic_data 对齐。

用法：
    true_graph, data = make_data(d=10, n=1000, density='ER1',
                                 linear_ratio=0.5, noise='gaussian', seed=42)
"""

import numpy as np

# ER1/ER2/ER3 -> num_er = 1/2/3，期望边数为 num_er * d
DENSITY_TO_NUM_ER = {'ER1': 1, 'ER2': 2, 'ER3': 3}


def make_graph(d=10, density='ER1', rng=None):
    # 只对 i<j 的节点对连边，保证无环；每对独立以概率 p 连边
    rng = rng or np.random.default_rng()
    num_er = DENSITY_TO_NUM_ER[density]
    p = num_er * 2 / (d - 1)

    W = np.zeros((d, d), dtype=int)
    for i in range(d):
        for j in range(i + 1, d):
            if rng.random() < p:
                W[i, j] = 1
    return W


def topological_order(W):
    # Kahn 拓扑排序，W[i, j] == 1 表示 i -> j，入度按列求和
    d = W.shape[0]
    in_degree = W.sum(axis=0)
    ready = [i for i in range(d) if in_degree[i] == 0]
    order = []
    while ready:
        node = ready.pop()
        order.append(node)
        for j in range(d):
            if W[node, j] == 1:
                in_degree[j] -= 1
                if in_degree[j] == 0:
                    ready.append(j)
    if len(order) != d:
        raise ValueError('图中存在环，这不是 DAG')
    return order


def nonlinear_transform(parent_data, rng, num_hidden=10):
    # 单隐层 tanh 网络，权重取 U(-5,5)
    n, k = parent_data.shape
    w_in = rng.uniform(-5, 5, (k, num_hidden))
    b_hidden = rng.uniform(-5, 5, num_hidden)
    w_out = rng.uniform(-5, 5, num_hidden)

    hidden = np.tanh(parent_data @ w_in + b_hidden)
    return hidden @ w_out


def linear_transform(parent_data, rng):
    # 系数以 1/2 概率取 U(-1.5,-0.5)，另 1/2 概率取 U(0.5,1.5)
    k = parent_data.shape[1]
    lower = rng.uniform(-1.5, -0.5, k)
    upper = rng.uniform(0.5, 1.5, k)
    coef = np.where(rng.random(k) < 0.5, lower, upper)
    return (parent_data * coef).sum(axis=1)


def sample_noise(n, kind, rng):
    # 混合方差：一半样本用小方差，一半用大方差
    half = rng.random(n) < 0.5
    if kind == 'uniform':
        var = np.where(half, 1.0, np.sqrt(3.0))
        return rng.uniform(0, var, n)
    if kind == 'laplace':
        var = np.where(half, np.sqrt(1 / 24), np.sqrt(9 / 24))
        return rng.laplace(0, var, n)
    if kind == 'gaussian':
        var = np.where(half, np.sqrt(1 / 12), np.sqrt(1 / 4))
        return rng.normal(0, var, n)
    raise ValueError(f'未知噪声类型: {kind}')


def generate_once(d, n, W, linear_ratio, noise, rng):
    # 按拓扑序逐节点采样，处理某节点时其父节点值已确定
    order = topological_order(W)
    X = np.zeros((n, d))

    for node in order:
        parents = np.where(W[:, node] == 1)[0]

        if len(parents) == 0:
            X[:, node] = sample_noise(n, noise, rng)
            continue

        parent_data = X[:, parents]
        if rng.random() < linear_ratio:
            signal = linear_transform(parent_data, rng)
        else:
            signal = nonlinear_transform(parent_data, rng)

        X[:, node] = signal + sample_noise(n, noise, rng)

    return X, order


def standardize(X):
    # 按列标准化到均值 0、方差 1
    return (X - X.mean(axis=0)) / X.std(axis=0)


def r2coeff(X):
    # 偏相关 R²，来源 CausalDisco.analytics.r2coeff，X 形状为 d x n
    try:
        return 1 - 1 / np.diag(np.linalg.inv(np.corrcoef(X)))
    except np.linalg.LinAlgError:
        # 相关矩阵奇异时退化为用其余变量做最小二乘回归算 R²
        d = X.shape[0]
        Xt = X.T
        r2s = np.zeros(d)
        for k in range(d):
            others = np.arange(d) != k
            A = np.column_stack([Xt[:, others], np.ones(Xt.shape[0])])
            coef, *_ = np.linalg.lstsq(A, Xt[:, k], rcond=None)
            pred = A @ coef
            ss_res = np.sum((Xt[:, k] - pred) ** 2)
            ss_tot = np.sum((Xt[:, k] - Xt[:, k].mean()) ** 2)
            r2s[k] = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return r2s


def order_alignment_paths(W, scores, tol=0.0):
    # 顺序对齐度，来源 CausalDisco.analytics.order_alignment_paths
    E = W != 0
    Ek = E.copy()
    n_paths = 0
    n_correct = 0

    scores = scores.reshape(1, -1)
    differences = scores - scores.T

    for _ in range(len(E) - 1):
        n_paths += Ek.sum()
        n_correct += (Ek * (differences >= 0 - tol)).sum() / 2
        n_correct += (Ek * (differences > 0 + tol)).sum() / 2
        Ek = Ek.dot(E)
    return n_correct / n_paths


def r2_sortability(X, W):
    # 数据里留下的因果顺序线索的强弱，越高说明算法越容易猜对因果顺序
    return float(order_alignment_paths(W, r2coeff(X.T)))


def permute_data(X, W, rng=None):
    # 随机置换变量列，X 的列与 W 的行列同步置换
    rng = rng or np.random.default_rng()
    d = W.shape[0]
    perm = rng.permutation(d)
    return X[:, perm], W[perm, :][:, perm]


def make_data(d=10, n=1000, density='ER1', linear_ratio=0.5,
              noise='gaussian', seed=42,
              max_r2=0.7, max_attempts=1000, verbose=True):
    # 生成一份实验数据，返回 (true_graph, data)
    # R2-sortability 超过 max_r2 就重采样，最多试 max_attempts 次，每次图与数据一起重生成
    rng = np.random.default_rng(seed)
    num_er = DENSITY_TO_NUM_ER[density]
    expected_edges = num_er * d

    W = None
    X = None
    r2 = None
    for attempt in range(1, max_attempts + 1):
        W = make_graph(d, density, rng)
        X, _ = generate_once(d, n, W, linear_ratio, noise, rng)
        X = standardize(X)

        r2 = r2_sortability(X, W)
        if r2 <= max_r2:
            if verbose:
                print(f'[make_data] 第 {attempt} 次采样通过，'
                      f'R2-sortability={r2:.3f} <= {max_r2}，'
                      f'边数={int(W.sum())}（期望 {expected_edges}）')
            break

        if verbose and attempt <= 3:
            print(f'[make_data] 第 {attempt} 次采样 R2-sortability='
                  f'{r2:.3f} > {max_r2}，重新采样')

    if r2 is not None and r2 > max_r2:
        print(f'[make_data] 警告：{max_attempts} 次采样后 R2-sortability 仍偏高'
              f'（{r2:.3f}），该配置下可能不存在满足条件的数据')

    X, W = permute_data(X, W, rng)

    return W, X


if __name__ == '__main__':
    print('=' * 60)
    print('ER1 稀疏图，线性机制 100%')
    W, X = make_data(d=10, n=1000, density='ER1',
                     linear_ratio=1.0, noise='gaussian', seed=42)
    print('真值图边数：', int(W.sum()), '（期望 10）')
    print('数据形状：', X.shape)
    print('各变量均值：', np.round(X.mean(axis=0), 6))
    print('各变量标准差：', np.round(X.std(axis=0), 6))
    print('真值图：')
    print(W)

    print()
    print('=' * 60)
    print('ER2 稠密图，线性机制 50%')
    W2, _ = make_data(d=10, n=1000, density='ER2',
                      linear_ratio=0.5, noise='laplace', seed=7,
                      verbose=False)
    print('ER2 真值图边数：', int(W2.sum()), '（期望 20）')

    print()
    print('=' * 60)
    print('三种噪声')
    for kind in ['uniform', 'laplace', 'gaussian']:
        _, Xk = make_data(d=10, n=1000, density='ER1',
                          linear_ratio=0.5, noise=kind, seed=1,
                          verbose=False)
        print(f'  {kind:9s} 数据形状 {Xk.shape}')
