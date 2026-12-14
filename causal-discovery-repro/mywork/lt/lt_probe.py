"""
lt_probe.py —— 候选子图的可行性实测

目的：在正式接入管线前，先用最快的两个方法（LGES 秒级、LoSAM 中等）验证
候选子图是否「可用」，即：
  1. 方法能跑通不报错；
  2. 骨架恢复精度有区分度（不是全对也不是全错）；
  3. 耗时在可接受范围（LoSAM 单次不超过 1~2 分钟）。

不在此阶段跑 SDCD（单次数十秒到数分钟），等子图定下来再跑完整五方法。

用法（在 losam 环境下跑，因为要用 LGES 的 ges 与 LoSAM 的官方实现）：
    python lt_probe.py <候选名>
"""

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPOS, 'mywork'))
sys.path.insert(0, HERE)

import evaluate
import lt_candidates as C
from ground_truth_lt import edges as gt_edges

DATA_FILE = os.path.join(HERE, 'uniform_reference.csv')


def load_raw():
    df = pd.read_csv(DATA_FILE)
    return df


def build(name, n_rows=None, seed=0):
    """构造 (X, W_dag)；变量顺序取候选定义里的顺序。"""
    nodes = C.CANDIDATES[name]
    df = load_raw()
    if n_rows is not None and n_rows < len(df):
        df = df.sample(n=n_rows, random_state=seed).reset_index(drop=True)
    X = df[nodes].to_numpy(dtype=float)

    E = gt_edges('lt', 'standard')
    idx = {v: i for i, v in enumerate(nodes)}
    W = np.zeros((len(nodes), len(nodes)), dtype=int)
    for a, b in E:
        if a in idx and b in idx:
            W[idx[a], idx[b]] = 1
    return X, W, nodes


def run_lges(X, variant='cons'):
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    import ges.ges as ges
    sc = ges.scores.GaussObsL0Pen(X)
    est, _ = ges.fit(score_class=sc, prune=(variant == 'cons'), score_based=True)
    return np.asarray(est)


def run_losam(X, seed=42):
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, os.path.join(
        REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
    import parallel_aws_AS as P
    np.random.seed(seed)
    Xs = StandardScaler().fit_transform(X)
    order, _roots = P.TDLHD(Xs)
    return np.asarray(P.cam_prune_from_order(order, Xs))


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'ltB_full_sensor'
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    X, W, nodes = build(name, n_rows=n_rows)
    print(f'候选 {name}：{X.shape[0]} 行 x {X.shape[1]} 列，真值边数 {int(W.sum())}')
    print('变量:', ', '.join(nodes))
    print()

    # 真值图自身检查
    r = evaluate.shd_and_prf(W, W)
    assert r['shd'] == 0 and abs(r['f1'] - 1.0) < 1e-9
    print('真值图自检通过（SHD=0, F1=1.0）')

    # LGES
    t0 = time.time()
    est = run_lges(X)
    el = time.time() - t0
    r = evaluate.shd_and_prf(est, W)
    print(f'LGES(Cons)  SHD={r["shd"]}  骨架错={r["shd_skel"]}  方向错={r["dir_err"]}  '
          f'预测边数={r["n_edges_est"]}  P={r["prec"]}  R={r["rec"]}  F1={r["f1"]}  '
          f'耗时={el:.1f}s')

    # LoSAM
    t0 = time.time()
    est = run_losam(X)
    el = time.time() - t0
    r = evaluate.shd_and_prf(est, W)
    print(f'LoSAM       SHD={r["shd"]}  骨架错={r["shd_skel"]}  方向错={r["dir_err"]}  '
          f'预测边数={r["n_edges_est"]}  P={r["prec"]}  R={r["rec"]}  F1={r["f1"]}  '
          f'耗时={el:.1f}s')


if __name__ == '__main__':
    main()
