"""
make_data.py —— 合成因果发现实验数据生成器

按 LoSAM 论文（UAI 2025）附录 G 的设置生成：
  节点数 d = 10，样本数 n = 1000
  图结构   Erdős–Rényi 随机 DAG，ER1 稀疏 / ER2 稠密
  因果机制 线性与非线性按比例混合，非线性为单隐层 tanh 网络
  噪声     Uniform / Laplace / Gaussian，混合方差（一半小一半大）
  后处理   各变量标准化；R2-sortability 过高则重采样

用法：
    true_graph, data = make_data(d=10, n=1000, density='ER1',
                                 linear_ratio=0.5, noise='gaussian', seed=42)
"""

import numpy as np


def make_graph(d=10, density='ER1', rng=None):
    """随机 DAG。ER1 取一半节点对连边，ER2 全连，两者必然无环（只连 i<j）。"""
    rng = rng or np.random.default_rng()

    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    target = len(pairs) // 2 if density == 'ER1' else len(pairs)
    chosen = rng.choice(len(pairs), size=target, replace=False)

    W = np.zeros((d, d), dtype=int)
    for k in chosen:
        i, j = pairs[k]
        W[i, j] = 1
    return W


def topological_order(W):
    """Kahn 拓扑排序。W[i, j] == 1 表示 i -> j，故入度按列求和。"""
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
    """单隐层 tanh 网络。权重取 U(-5,5)，让非线性强度足以和线性机制拉开差距。"""
    n, k = parent_data.shape
    w_in = rng.uniform(-5, 5, (k, num_hidden))
    b_hidden = rng.uniform(-5, 5, num_hidden)
    w_out = rng.uniform(-5, 5, num_hidden)

    hidden = np.tanh(parent_data @ w_in + b_hidden)
    return hidden @ w_out


def linear_transform(parent_data, rng):
    """Y = sum(w_i * X_i)，权重绝对值 0.5~1.5，符号随机以避免方差塌缩。"""
    k = parent_data.shape[1]
    magnitude = rng.uniform(0.5, 1.5, k)
    sign = np.where(rng.random(k) < 0.5, -1.0, 1.0)
    return (parent_data * magnitude * sign).sum(axis=1)


def sample_noise(n, kind, rng):
    """
    混合方差噪声（LoSAM 原文做法，非固定方差）：一半样本用小方差，一半用大方差。
    三种噪声的小/大方差见 LoSAM 源码 generate_quadratic_data。
    """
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
    """按拓扑序逐节点采样。处理某节点时其父节点值已确定，可直接算出该节点。"""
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
    """按列标准化到均值 0、方差 1。"""
    return (X - X.mean(axis=0)) / X.std(axis=0)


def r2_sortability(X, W):
    """
    R2-sortability：逐个变量用它所有父节点做线性回归，看能解释多少方差，取均值。
    值越高说明数据里留下的因果顺序线索越多，算法越容易猜对。
    """
    r2_list = []
    for node in range(X.shape[1]):
        parents = np.where(W[:, node] == 1)[0]
        if len(parents) == 0:
            continue
        A = np.column_stack([X[:, parents], np.ones(X.shape[0])])
        coef, *_ = np.linalg.lstsq(A, X[:, node], rcond=None)
        pred = A @ coef
        ss_res = np.sum((X[:, node] - pred) ** 2)
        ss_tot = np.sum((X[:, node] - X[:, node].mean()) ** 2)
        r2_list.append(1 - ss_res / ss_tot if ss_tot > 0 else 0.0)
    return float(np.mean(r2_list)) if r2_list else 0.0


def make_data(d=10, n=1000, density='ER1', linear_ratio=0.5,
              noise='gaussian', seed=42,
              max_r2=0.75, max_attempts=100, verbose=True):
    """
    生成一份实验数据，返回 (true_graph, data)。

    R2-sortability 超过 max_r2 就重新采样，最多试 max_attempts 次。
    LoSAM 原文提到"线性机制 + 稠密图"这一组合可能始终达不到阈值。
    """
    rng = np.random.default_rng(seed)
    W = make_graph(d, density, rng)

    r2 = None
    for attempt in range(1, max_attempts + 1):
        X, _ = generate_once(d, n, W, linear_ratio, noise, rng)
        X = standardize(X)

        r2 = r2_sortability(X, W)
        if r2 <= max_r2:
            if verbose:
                print(f'[make_data] 第 {attempt} 次采样通过，'
                      f'R2-sortability={r2:.3f} <= {max_r2}')
            return W, X

        if verbose and attempt <= 3:
            print(f'[make_data] 第 {attempt} 次采样 R2-sortability='
                  f'{r2:.3f} > {max_r2}，重新采样')

    print(f'[make_data] 警告：{max_attempts} 次采样后 R2-sortability 仍偏高'
          f'（{r2:.3f}），该配置下可能不存在满足条件的数据')
    return W, X


if __name__ == '__main__':
    print('=' * 60)
    print('ER1 稀疏图，线性机制 100%')
    W, X = make_data(d=10, n=1000, density='ER1',
                     linear_ratio=1.0, noise='gaussian', seed=42)
    print('真值图边数：', int(np.sum(np.triu(W, 1))))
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
    print('ER2 真值图边数：', int(np.sum(np.triu(W2, 1))))

    print()
    print('=' * 60)
    print('三种噪声')
    for kind in ['uniform', 'laplace', 'gaussian']:
        _, Xk = make_data(d=10, n=1000, density='ER1',
                          linear_ratio=0.5, noise=kind, seed=1,
                          verbose=False)
        print(f'  {kind:9s} 数据形状 {Xk.shape}')