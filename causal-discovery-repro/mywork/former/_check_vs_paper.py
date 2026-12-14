"""对照验证：新 make_data.py vs LoSAM 作者源码 generate_quadratic_data。
在 losam 环境里跑（作者源码依赖 CausalDisco、dodiscover 等）。
"""
import os
import sys
import numpy as np

REPOS = r'D:\code\causal-discovery-repro'
sys.path.insert(0, os.path.join(REPOS, 'mywork'))
sys.path.insert(0, os.path.join(REPOS, 'losam',
                                'UAI2025SupplementalMaterial', 'Experimental Code'))

import make_data

import parallel_aws_AS as P

d, n = 10, 1000
num_er = 1
avg_edge = num_er * (2 / (d - 1))

print('=' * 78)
print('对照：作者源码 generate_quadratic_data  vs  新 make_data.py')
print('=' * 78)

rows = []
for seed in range(1, 11):
    np.random.seed(seed)
    X_a, W_a, order_a, _ = P.generate_quadratic_data(n, d, avg_edge, 0.5, 'gaussian')
    r2_a = P.r2_sortability(X_a, W_a) if hasattr(P, 'r2_sortability') else None

    W_b, X_b = make_data.make_data(d=d, n=n, density='ER1', linear_ratio=0.5,
                                   noise='gaussian', seed=seed, verbose=False)
    r2_b = make_data.r2_sortability(X_b, W_b)

    e_a = int(W_a.sum())
    e_b = int(W_b.sum())
    rows.append((seed, e_a, e_b, r2_a, r2_b))
    print(f'seed={seed:2d}  作者源码: 边数={e_a:2d} R2sort={r2_a if r2_a is None else round(r2_a,4)}'
          f'   |  新实现: 边数={e_b:2d} R2sort={r2_b:.4f}')

e_a_list = [r[1] for r in rows]
e_b_list = [r[2] for r in rows]
r2_a_list = [r[3] for r in rows if r[3] is not None]
r2_b_list = [r[4] for r in rows]

print()
print(f'边数    作者源码 均值={np.mean(e_a_list):.2f} 范围[{min(e_a_list)},{max(e_a_list)}]'
      f'   新实现 均值={np.mean(e_b_list):.2f} 范围[{min(e_b_list)},{max(e_b_list)}]')
if r2_a_list:
    print(f'R2sort  作者源码 均值={np.mean(r2_a_list):.4f} 范围[{min(r2_a_list):.4f},{max(r2_a_list):.4f}]'
          f'   新实现 均值={np.mean(r2_b_list):.4f} 范围[{min(r2_b_list):.4f},{max(r2_b_list):.4f}]')
print(f'论文期望边数 = num_er * d = {num_er} * {d} = {num_er * d}')
