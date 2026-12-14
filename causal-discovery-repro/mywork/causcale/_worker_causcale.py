"""_worker_causcale.py —— CauScale 5 张图上单次执行的执行器。

五个方法的调用方式与 lt/_worker_lt.py 逐行一致，差别只在数据源：
这里按图编号 k 读 load_causcale.load_causcale(k)，评测真值用该图的 MEC。

用法（在方法自己的环境里跑，由 run_causcale.py 调度）：
    python _worker_causcale.py <方法名> <输出json> <图编号1-5> [算法种子]
"""

import os
import sys
import time
import json
import random as _random

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPOS, 'mywork', '1022'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPOS, 'mywork'))

import evaluate
import evaluate_pag
import load_causcale
import hybrid_adapter


def run_lges(X, variant='cons'):
    """LGES 官方实现，cons/safe 两个插入策略变体。"""
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    import ges.ges as ges
    sc = ges.scores.GaussObsL0Pen(X)
    prune = (variant == 'cons')
    est, _ = ges.fit(score_class=sc, prune=prune, score_based=True)
    return np.asarray(est)


def run_losam(X, seed=42):
    """LoSAM 官方实现：先求拓扑序，再经 CAM 剪枝转成邻接矩阵。"""
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, os.path.join(
        REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
    import parallel_aws_AS as P

    np.random.seed(seed)
    Xs = StandardScaler().fit_transform(X)
    order, _roots = P.TDLHD(Xs)
    return np.asarray(P.cam_prune_from_order(order, Xs))


def run_sdcd(X, seed=42):
    """SDCD 官方实现，纯观测数据 perturbation_label 统一置为 obs。"""
    sys.path.insert(0, os.path.join(REPOS, 'sdcd'))
    from sdcd.models import SDCD
    from sdcd.utils import create_intervention_dataset
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(X.shape[1])])
    df['perturbation_label'] = 'obs'
    ds = create_intervention_dataset(df, perturbation_colname='perturbation_label')
    model = SDCD()
    model.train(ds, finetune=True, verbose=False, seed=seed)
    return np.asarray(model.get_adjacency_matrix())


def run_hybrid(X):
    """Hybrid Top-Down 官方实现，经 mywork/hybrid_adapter.py 转接。"""
    return hybrid_adapter.run_hybrid_top_down(X)


def run_dicola(X):
    """DiCoLa 官方实现，输出 PAG 骨架，alpha=0.01、Fisher_Z。"""
    sys.path.insert(0, os.path.join(REPOS, 'dicola'))
    from DiCoLa.Recursive_PAG import DiCola_learner
    from compare_algs.fci_alg import my_fci
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(X.shape[1])])
    res = DiCola_learner(observed_data=df, leaf_node_learner=my_fci,
                         alpha=0.01, ci_type='Fisher_Z')
    return evaluate_pag.pag_to_matrix(res['PAG.DataFrame'])


RUNNERS = {'losam': run_losam, 'sdcd': run_sdcd, 'hybrid': run_hybrid}
LGES_VARIANT = {'lges': 'cons', 'lges_safe': 'safe'}
PAG_METHODS = {'dicola'}


def main():
    method = sys.argv[1]
    out_path = sys.argv[2]
    k = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else k

    _random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    X, W_dag, W_mec = load_causcale.load_causcale(k)

    t0 = time.time()
    if method in LGES_VARIANT:
        est = run_lges(X, variant=LGES_VARIANT[method])
    elif method in PAG_METHODS:
        est = run_dicola(X)
    elif method == 'hybrid':
        est = run_hybrid(X)
    else:
        est = RUNNERS[method](X, seed=seed)
    runtime = time.time() - t0

    if method in PAG_METHODS:
        res = evaluate_pag.skeleton_prf(est, W_mec)
    else:
        res = evaluate.shd_and_prf(est, W_mec)
    res['runtime'] = runtime
    res['method'] = method
    res['graph'] = k
    res['seed'] = seed
    res['dataset'] = 'causcale'
    res['n_samples'] = int(X.shape[0])
    res['n_nodes'] = int(X.shape[1])
    res['n_edges_true'] = int(np.count_nonzero(W_dag))
    res['pythonhashseed'] = os.environ.get('PYTHONHASHSEED', '')

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)

    # 估计图存盘：评测口径若要调整，可直接拿这些文件重算，不必重跑方法。
    est_path = os.path.splitext(out_path)[0] + '_est.npy'
    np.save(est_path, np.asarray(est))
    res['est_path'] = os.path.basename(est_path)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)

    print(f'{method} 图{k}  F1={res["f1"]}  '
          f'骨架错={res["shd_skel"]}  预测边数={res["n_edges_est"]}  '
          f'耗时={runtime:.1f}s', flush=True)


if __name__ == '__main__':
    main()
