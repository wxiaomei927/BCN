"""
_worker_mech.py —— 「线性机制比例」扫描实验的执行器。

由 run_mech.py 调用，在对应方法自己的 Python 环境里运行。
每个方法实现一个 run(X) 函数，返回 d×d 邻接矩阵。

实验设计
--------
固定 d=10、n=1000、ER1 图、高斯噪声，**只改线性机制比例**这一个参数：

    nl0    线性机制比例 0%   —— 全部非线性
    mix50  线性机制比例 50%  —— 一半线性一半非线性（与 mywork/1022 的 d10 同配置）
    lin100 线性机制比例 100% —— 全部线性

选这条轴的依据：实测（3 种子，d=10）显示噪声类型影响很小
（LGES F1 0.782→0.776、LoSAM 0.742→0.698），而线性机制比例影响明显
（LGES F1 0.675→1.000、LoSAM 0.543→0.734），因此做后者。
这条轴也是 LoSAM 论文 Figure 3 的横轴本身。

与 mywork/1022 的关系
---------------------
三个方法的 run_* 实现与 mywork/1022/_worker.py 保持一致（同一份方法库、
同一组调用参数），差别只有两点：
  1. 数据配置由 DATASETS 决定，比例轴固定 d=10；
  2. 调用方法前固定 numpy 全局随机源。LoSAM 内部有未固定种子的
     np.random.choice 调用（见其 parallel_aws_AS.py 的非线性排序分支），
     不固定则同一配置重复运行结果不一致，本实验要求可复现。

用法（在方法自己的环境里跑）：
    python _worker_mech.py <方法名> <种子> <输出json> [配置名]
"""

import sys
import json
import time
import os

import numpy as np
import pandas as pd

REPOS = r'D:\code\causal-discovery-repro'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPOS, 'mywork'))

import make_data
import evaluate
import evaluate_pag
import hybrid_adapter


# 一个配置 = 一组生成参数。三档只改 linear_ratio，其余全部固定。
DATASETS = {
    'nl0': dict(d=10, n=1000, density='ER1', linear_ratio=0.0,
                 noise='gaussian'),
    'mix50': dict(d=10, n=1000, density='ER1', linear_ratio=0.5,
                  noise='gaussian'),
    'lin100': dict(d=10, n=1000, density='ER1', linear_ratio=1.0,
                   noise='gaussian'),
}


def run_lges(X, variant='cons'):
    """LGES 官方实现。

    variant:
      'cons' —— LGES (ConservativeInsert)：score_based=True, prune=True
      'safe' —— LGES (SafeInsert)：score_based=True, prune=False

    这两个参数是 LGES 相对标准 GES 的核心改动，缺一不可：
    score_based=True 才会启用 forward_step 里的 get_priority_inserts 优先级列表
    （即论文 Sec 3.2 的 less-greedy 插入）；prune=True 则是 ConservativeInsert
    对应的保守剪枝。

    调用方式对齐官方仓库 src/experiments/obs/obs_init.py：
    ges.fit(score_class, prune=prune, score_based=score_based)
    """
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    import ges.ges as ges
    sc = ges.scores.GaussObsL0Pen(X)
    prune = (variant == 'cons')
    est, _ = ges.fit(score_class=sc, prune=prune, score_based=True)
    return np.asarray(est)


def run_losam(X):
    """LoSAM 官方实现：先求拓扑序，再经 CAM 剪枝转成邻接矩阵。

    与 mywork/1022/_worker.py 的同名函数一致。
    """
    sys.path.insert(0, os.path.join(
        REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
    import parallel_aws_AS as P
    order, _roots = P.TDLHD(X)
    return np.asarray(P.cam_prune_from_order(order, X))


def run_sdcd(X):
    """SDCD 官方实现。

    本实验为纯观测数据，perturbation_label 统一置为 'obs' 表示无干预。
    标准化由 SDCD.train 内部的 TorchStandardScaler 完成，此处不做额外处理。

    种子说明：SDCD 官方 train() 函数体开头硬编码 set_random_seed_all(0)，
    外部传入的种子会被覆盖，因此这里不传 seed、走官方默认行为——
    与 mywork/1022 的处理一致。本实验的重复性来自数据层面：
    每个种子生成的数据不同。
    """
    sys.path.insert(0, os.path.join(REPOS, 'sdcd'))
    from sdcd.models import SDCD
    from sdcd.utils import create_intervention_dataset
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(X.shape[1])])
    df['perturbation_label'] = 'obs'
    ds = create_intervention_dataset(df, perturbation_colname='perturbation_label')
    model = SDCD()
    model.train(ds, finetune=True, verbose=False)
    return np.asarray(model.get_adjacency_matrix())


def run_dicola(X):
    """DiCoLa 官方实现（ICML 2026 oral，Zheng Li 等）。

    论文：A Recursive Decomposition Framework for Causal Structure Learning
    in the Presence of Latent Variables，ICML 2026，PMLR 306:71476-71507。

    做法：先用 Total Conditioning 学出各变量的马尔可夫毯，构造刻画变量间
    独立关系的无向图；在图上找分隔集把变量集切成三块，使其中两块在第三块
    给定的条件下相互独立；再递归调用基础约束式方法（仓库自带的 FCI）
    学各子问题的局部骨架，最后合并成全局骨架。

    参数：显著性水平 alpha=0.01，与论文实验设置一致；CI 检验用 Fisher_Z。

    返回：PAG 的 DataFrame（pcalg 风格端点编码）转成我们的邻接矩阵。
    该实现只输出骨架、不做定向，评测时只能算骨架类指标。
    """
    sys.path.insert(0, os.path.join(REPOS, 'dicola'))
    from DiCoLa.Recursive_PAG import DiCola_learner
    from compare_algs.fci_alg import my_fci
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(X.shape[1])])
    res = DiCola_learner(observed_data=df, leaf_node_learner=my_fci,
                         alpha=0.01, ci_type='Fisher_Z')
    return evaluate_pag.pag_to_matrix(res['PAG.DataFrame'])


def run_hybrid(X):
    """Hybrid Top-Down 官方实现（NeurIPS 2024，Hiremath 等）。

    论文：Hybrid Top-Down Global Causal Discovery with Local Search for
    Linear and Nonlinear Additive Noise Models，NeurIPS 2024。

    与 mywork/1022/_worker.py 的同名函数一致，调用细节见
    mywork/hybrid_adapter.py 的注释（官方代码的两处处理）。

    返回：d×d 邻接矩阵，A[i,j]=1 表示 i → j。
    """
    return hybrid_adapter.run_hybrid_top_down(X)


RUNNERS = {'losam': run_losam, 'sdcd': run_sdcd,
           'hybrid': run_hybrid}

# 输出 PAG 的方法。评测口径与上面几个不同：只算骨架类指标。
PAG_METHODS = {'dicola'}

# 方法名 -> LGES 变体。lges 默认 ConservativeInsert，lges_safe 是 SafeInsert。
# 这两个走 run_lges 的参数分支，不经过 RUNNERS。
LGES_VARIANT = {'lges': 'cons', 'lges_safe': 'safe'}


def main():
    method = sys.argv[1]
    seed = int(sys.argv[2])
    out_path = sys.argv[3]
    cfg_name = sys.argv[4] if len(sys.argv) > 4 else 'nl0'
    cfg = DATASETS[cfg_name]

    # 先把方法库加载完再开始计时。各方法库的 import 本身耗时可观
    # （实测 import ges.ges 约 3.2 秒），算进 runtime 会与算法复杂度无关，
    # 且与 mywork/1022、mywork/sachs 的口径不一致。
    # 学界报告运行时间时同样只计算法本体，如 LoSAM 官方脚本的
    # start_time 就在方法调用之前、import 全在文件顶部完成。
    if method in LGES_VARIANT:
        sys.path.insert(0, os.path.join(REPOS, 'lges'))
        import ges.ges  # noqa: F401 预加载，不计入 runtime
    elif method == 'losam':
        sys.path.insert(0, os.path.join(
            REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
        import parallel_aws_AS  # noqa: F401
    elif method == 'sdcd':
        sys.path.insert(0, os.path.join(REPOS, 'sdcd'))
        from sdcd.models import SDCD  # noqa: F401
        from sdcd.utils import create_intervention_dataset  # noqa: F401
    elif method == 'dicola':
        sys.path.insert(0, os.path.join(REPOS, 'dicola'))
        from DiCoLa.Recursive_PAG import DiCola_learner  # noqa: F401
        from compare_algs.fci_alg import my_fci  # noqa: F401
    elif method == 'hybrid':
        hybrid_adapter.prewarm()  # 预加载，不计入 runtime

    # 固定 numpy 全局随机源。LoSAM 内部的 np.random.choice 未带种子，
    # 这里固定后同一配置重复运行结果一致。
    np.random.seed(seed)

    W, X = make_data.make_data(d=cfg['d'], n=cfg['n'], density=cfg['density'],
                               linear_ratio=cfg['linear_ratio'],
                               noise=cfg['noise'], seed=seed, verbose=False)

    t0 = time.time()
    if method in LGES_VARIANT:
        est = run_lges(X, variant=LGES_VARIANT[method])
    elif method in PAG_METHODS:
        est = run_dicola(X)
    else:
        est = RUNNERS[method](X)
    runtime = time.time() - t0

    if method in PAG_METHODS:
        # PAG 端点语义与 CPDAG 不同，且 DiCoLa 不做定向，
        # SHD 与方向错误对它没有定义，只算骨架类指标。
        res = evaluate_pag.skeleton_prf(est, W)
    else:
        res = evaluate.shd_and_prf(est, W)
    res['runtime'] = runtime
    res['method'] = method
    res['config'] = cfg_name
    res['seed'] = seed
    res['d'] = cfg['d']
    res['n'] = cfg['n']
    res['linear_ratio'] = cfg['linear_ratio']
    res['n_edges_true'] = int(W.sum())

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
