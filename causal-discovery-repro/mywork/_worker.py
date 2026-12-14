"""
_worker.py —— 单次实验执行器（在对应方法的环境里运行）

由 run_batch.py 调用，不单独使用。
每个方法只需要实现一个 run(X) 函数，返回 d×d 邻接矩阵。

用法（在方法自己的环境里跑）：
    python _worker.py <方法名> <种子> <输出json> [数据集名]

数据集名见 DATASETS，缺省为 d10。

当前的三组配置只改节点维度 d，其余参数固定不动（高斯噪声 / ER1 / 线性50% / n=1000）。
这样一次只变一个因素，符合软件学报实证论文"固定基线、单轴扫描"的做法。
"""

import sys
import json
import time
import os
import numpy as np
import pandas as pd

REPOS = r'D:\code\causal-discovery-repro'
sys.path.insert(0, os.path.join(REPOS, 'mywork'))

import make_data
import evaluate


# 一个数据集 = 一组生成参数。本轮只扫节点维度 d，其余全部固定。
# 密度写ER1：LoSAM 论文附录 G.1 定义 ER1 为"期望 d 条边"，是随 d 变化的比例，
# 不是固定边数，所以 d=15 时 ER1 自动变成期望 15 条边。
DATASETS = {
    'd10': dict(density='ER1', noise='gaussian', linear_ratio=0.5, d=10, n=1000),
    'd15': dict(density='ER1', noise='gaussian', linear_ratio=0.5, d=15, n=1000),
    'd20': dict(density='ER1', noise='gaussian', linear_ratio=0.5, d=20, n=1000),
}


def run_lges(X):
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    import ges.ges as ges
    sc = ges.scores.GaussObsL0Pen(X)
    est, _ = ges.fit(score_class=sc, iterate=False)
    return np.asarray(est)


def run_losam(X):
    sys.path.insert(0, os.path.join(
        REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
    import parallel_aws_AS as P
    order, _roots = P.TDLHD(X)
    return np.asarray(P.cam_prune_from_order(order, X))


def run_sdcd(X):
    sys.path.insert(0, os.path.join(REPOS, 'sdcd'))
    from sdcd.models import SDCD
    from sdcd.utils import create_intervention_dataset
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(X.shape[1])])
    df['perturbation_label'] = 'obs'
    ds = create_intervention_dataset(df, perturbation_colname='perturbation_label')
    model = SDCD()
    model.train(ds, finetune=True, verbose=False)
    return np.asarray(model.get_adjacency_matrix())


RUNNERS = {'lges': run_lges, 'losam': run_losam, 'sdcd': run_sdcd}


def main():
    method = sys.argv[1]
    seed = int(sys.argv[2])
    out_path = sys.argv[3]
    dataset = sys.argv[4] if len(sys.argv) > 4 else 'd10'
    cfg = DATASETS[dataset]

    W, X = make_data.make_data(d=cfg['d'], n=cfg['n'], density=cfg['density'],
                               linear_ratio=cfg['linear_ratio'], noise=cfg['noise'],
                               seed=seed, verbose=False)

    t0 = time.time()
    est = RUNNERS[method](X)
    runtime = time.time() - t0

    res = evaluate.shd_and_prf(est, W)
    res['runtime'] = runtime
    res['seed'] = seed
    res['dataset'] = dataset
    res['n_edges_true'] = int(W.sum())

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
