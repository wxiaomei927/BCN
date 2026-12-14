"""
_worker_sachs.py —— 真实数据实验的单次执行器

由 run_sachs.py 调用，不单独使用。
四个方法的调用方式与合成实验（mywork/1022/_worker.py）基本一致，
差别有两处：
  1. 数据不是 make_data 造的，而是从 load_sachs 读的；
  2. DiCoLa 输出 PAG、只算骨架类指标，与其余三个方法的评测口径不同。

用法（在方法自己的环境里跑）：
    python _worker_sachs.py <方法名> <输出json>

真实数据只有固定的一份，没有"重新生成"这个动作，因此只跑一次，
不存在重复次数与随机种子的问题。
"""

import os
import sys
import time
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPOS, 'mywork', '1022'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPOS, 'mywork'))

import evaluate
import evaluate_pag
import load_sachs
import hybrid_adapter


def run_lges(X, variant='cons'):
    """LGES 官方实现。

    variant:
      'cons' —— LGES (ConservativeInsert)：prune=True
      'safe' —— LGES (SafeInsert)：prune=False

    score_based=True 才会启用论文 Sec 3.2 的 less-greedy 插入逻辑，
    这两个参数缺一不可，否则跑的就是标准 GES 而不是 LGES。
    连续数据用 GaussObsL0Pen 评分，对齐官方 sachs.py 的连续数据分支。
    """
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    import ges.ges as ges
    sc = ges.scores.GaussObsL0Pen(X)
    prune = (variant == 'cons')
    est, _ = ges.fit(score_class=sc, prune=prune, score_based=True)
    return np.asarray(est)


def run_losam(X, seed=42):
    """LoSAM 官方实现：先求拓扑序，再经 CAM 剪枝转成邻接矩阵。

    官方 sachs_data_run.py 在此之前会对数据做StandardScaler 标准化，
    这里的做法与之保持一致（CAM 基于回归，量纲会影响结果）。
    官方脚本还会从中随机抽取 300 行子样本，本文取全部 853 行观测数据。
    """
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, os.path.join(
        REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
    import parallel_aws_AS as P

    # TDLHD 内部在部分环节用 np.random 做无种子调用（见 parallel_aws_AS.py
    # 中 np.random.choice / np.random.permutation），实测同一份数据连续 5 次调用
    # 得到 5 个不同的拓扑序，故结果不可复现。这里固定随机种子，使同一种子下
    # 结果可重复，便于与合成实验（固定 10 个 seed 取均值±标准差）的做法对齐。
    np.random.seed(seed)

    Xs = StandardScaler().fit_transform(X)
    order, _roots = P.TDLHD(Xs)
    return np.asarray(P.cam_prune_from_order(order, Xs))


def run_sdcd(X, seed=42):
    """SDCD 官方实现。

    本数据集为纯观测数据，perturbation_label 统一置为 'obs' 表示无干预，
    与合成实验的处理方式一致。标准化由 SDCD.train 内部的
    TorchStandardScaler 完成，此处不做额外处理。

    关于 seed 参数：SDCD 官方的 train() 原本在函数体开头硬编码
    `set_random_seed_all(0)`，会覆盖调用方设置的任何种子，导致多次运行
    结果完全相同（实测十次运行标准差恒为 0）。这里给 train() 增加了
    可选的 seed 参数（默认仍为 0，官方原行为不变），以便按种子重复运行。
    该改动仅涉及 sdcd/models/_sdcd.py 的函数签名与一行赋值。
    """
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
    """Hybrid Top-Down 官方实现（NeurIPS 2024，Hiremath 等）。

    论文：Hybrid Top-Down Global Causal Discovery with Local Search for
    Linear and Nonlinear Additive Noise Models，NeurIPS 2024。

    与 mywork/1022/_worker.py 的同名函数一致，调用细节见
    mywork/hybrid_adapter.py 的注释（官方代码的两处处理）。

    本数据集为纯观测连续数据，直接输入，不需额外预处理
    （方法内部的核回归与标准化由作者代码自行处理）。

    返回：d×d 邻接矩阵，A[i,j]=1 表示 i → j。
    """
    return hybrid_adapter.run_hybrid_top_down(X)


RUNNERS = {'losam': run_losam, 'sdcd': run_sdcd,
           'hybrid': run_hybrid}
LGES_VARIANT = {'lges': 'cons', 'lges_safe': 'safe'}

# 输出 PAG 的方法。评测口径与上面几个不同：只算骨架类指标。
PAG_METHODS = {'dicola'}


def run_dicola(X):
    """DiCoLa 官方实现（ICML 2026 oral，Zheng Li 等）。

    论文：A Recursive Decomposition Framework for Causal Structure Learning
    in the Presence of Latent Variables，ICML 2026，PMLR 306:71476-71507。

    做法：先用 Total Conditioning 学出各变量的马尔可夫毯，构造刻画变量间
    独立关系的无向图；在图上找分隔集把变量集切成三块，使其中两块在第三块
    给定的条件下相互独立；再递归调用基础约束式方法（仓库自带的 FCI）
    学各子问题的局部骨架，最后合并成全局骨架。

    参数：显著性水平 alpha=0.01，与论文实验设置一致；CI 检验用 Fisher_Z。

    本数据集是纯观测连续数据，直接作为 DataFrame 传入，不需额外预处理。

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


def main():
    method = sys.argv[1]
    out_path = sys.argv[2]
    # 种子仅用于本身含随机性的方法（LoSAM 的 TDLHD、SDCD 的网络初始化）。
    # LGES 给定评分函数后是确定性的，不接受种子。
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42

    # 先把方法库加载完再开始计时：各方法库的 import 本身耗时可观
    # （实测 import ges.ges 约 3.2 秒），算进 runtime 会让方法之间的
    # 运行时间不可比。本实验的 runtime 只反映算法本身的耗时。
    # 注意：合成实验（mywork/1022）的 runtime 把首次 import 算进去了，
    # 故 LGES 那里记的是约 3.5 秒。此处口径已修正，两者不应直接对比。
    if method in LGES_VARIANT:
        sys.path.insert(0, os.path.join(REPOS, 'lges'))
        import ges.ges  # noqa: F401 预加载，确保不计入 runtime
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

    # PyTorch 的随机初始化同样要固定，否则 SDCD 每次结果不同
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    X, W_dag, W_mec = load_sachs.load_sachs()

    t0 = time.time()
    if method in LGES_VARIANT:
        est = run_lges(X, variant=LGES_VARIANT[method])
    elif method in PAG_METHODS:
        est = run_dicola(X)
    elif method == 'hybrid':
        # Hybrid Top-Down 是确定性方法（其 np.random.choice 只在异常分支触发，
        # 正常路径不走），与 LGES 同规格，不接受种子。
        est = run_hybrid(X)
    else:
        est = RUNNERS[method](X, seed=seed)
    runtime = time.time() - t0

    # 真值用 MEC（CPDAG）：LGES 与 LoSAM 输出的都是等价类代表，
    # 而本数据集的 MEC 中 17 条边全部无向，故 dir_err 恒为 0，
    # 评测区分度落在骨架项。这一点在论文中如实说明。
    if method in PAG_METHODS:
        # PAG 端点语义与 CPDAG 不同，且 DiCoLa 不做定向，
        # SHD 与方向错误对它没有定义，只算骨架类指标。
        res = evaluate_pag.skeleton_prf(est, W_mec)
    else:
        res = evaluate.shd_and_prf(est, W_mec)
    res['runtime'] = runtime
    res['method'] = method
    res['seed'] = seed
    res['dataset'] = 'sachs'
    res['n_samples'] = int(X.shape[0])
    res['n_nodes'] = int(X.shape[1])
    res['pythonhashseed'] = os.environ.get('PYTHONHASHSEED', '')

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)

    if method in PAG_METHODS:
        print(f'{method}  骨架错={res["shd_skel"]}  预测边数={res["n_edges_est"]}  '
              f'P={res["prec"]}  R={res["rec"]}  F1={res["f1"]}  耗时={runtime:.1f}s')
    else:
        print(f'{method}  SHD={res["shd"]}  骨架错={res["shd_skel"]}  方向错={res["dir_err"]}  '
              f'预测边数={res["n_edges_est"]}  P={res["prec"]}  R={res["rec"]}  F1={res["f1"]}  '
              f'耗时={runtime:.1f}s')


if __name__ == '__main__':
    main()