"""统计校验：新 make_data.py 在各配置下的边数分布与门槛通过率。

对标论文：ER1 期望 d 条边，ER2 期望 2d 条，ER3 期望 3d 条。
"""
import sys
import numpy as np

sys.path.insert(0, r'D:\code\causal-discovery-repro\mywork')
import make_data

d, n = 10, 1000

for density, num_er in [('ER1', 1), ('ER2', 2), ('ER3', 3)]:
    edges, r2s, attempts = [], [], []
    for seed in range(1, 31):
        rng = np.random.default_rng(seed)
        W = make_data.make_graph(d, density, rng)
        X, _ = make_data.generate_once(d, n, W, 0.5, 'gaussian', rng)
        X = make_data.standardize(X)
        edges.append(int(W.sum()))
        r2s.append(make_data.r2_sortability(X, W))

    edges = np.array(edges)
    r2s = np.array(r2s)
    print(f'{density}  论文期望边数={num_er * d}   '
          f'实测均值={edges.mean():.2f} 标准差={edges.std():.2f} '
          f'范围[{edges.min()},{edges.max()}]')
    print(f'      R2sort 均值={r2s.mean():.4f}  '
          f'通过率(<0.7)={(r2s <= 0.7).mean():.3f}  '
          f'通过率(<0.75)={(r2s <= 0.75).mean():.3f}')
    print()
