"""逐位对照：1022/make_data.py 的三个 CausalDisco 函数 vs 官方 CausalDisco/analytics.py。

不重写算法，只验证我们复刻的 r2coeff / order_alignment_paths / r2_sortability
与作者官方实现输出完全一致（浮点误差在 1e-12 内）。

在 losam 环境跑（作者源码依赖 CausalDisco）。
"""

import os
import sys
import numpy as np

REPOS = r'D:\code\causal-discovery-repro'
sys.path.insert(0, os.path.join(REPOS, 'mywork', '1022'))
sys.path.insert(0, os.path.join(REPOS, 'causaldisco_pkg'))

import make_data

from CausalDisco.analytics import r2coeff as official_r2coeff
from CausalDisco.analytics import order_alignment_paths as official_oap
from CausalDisco.analytics import r2_sortability as official_r2s

print('=' * 70)
print('对照官方 CausalDisco/analytics.py')
print('=' * 70)

ok = True
for seed in range(1, 6):
    rng = np.random.default_rng(seed)
    d, n = 10, 1000
    W, X = make_data.make_data(d=d, n=n, density='ER1', linear_ratio=0.5,
                              noise='gaussian', seed=seed, verbose=False)
    Xt = X.T  # 官方要求 d x n

    a = make_data.r2coeff(Xt)
    b = official_r2coeff(Xt)
    d1 = float(np.max(np.abs(a - b)))

    a = make_data.order_alignment_paths(W, make_data.r2coeff(Xt))
    b = official_oap(W, official_r2coeff(Xt))
    d2 = float(abs(a - b))

    a = make_data.r2_sortability(X, W)
    b = official_r2s(X, W)
    d3 = float(abs(a - b))

    good = max(d1, d2, d3) < 1e-12
    ok = ok and good
    print(f'seed={seed}  r2coeff差={d1:.2e}  order_alignment差={d2:.2e}  '
          f'r2_sortability差={d3:.2e}  {"一致" if good else "不一致!"}')

print()
print('结论：', '三个函数与官方实现完全一致' if ok else '存在差异，需排查')
sys.exit(0 if ok else 1)
