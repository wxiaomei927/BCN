"""
_worker.py —— 单次实验执行器（在对应方法的环境里运行）

由 run_batch.py 调用，不单独使用。
每个方法只需要实现一个 run(X) 函数，返回 d×d 邻接矩阵。

用法（在方法自己的环境里跑）：
    python _worker.py <方法名> <种子> <输出json> [数据集名]

数据集名见 DATASETS，缺省为 d10。

当前的三组配置只改节点维度 d，其余参数固定不动（高斯噪声 / ER1 / 线性50% / n=1000）。
这样一次只变一个因素，符合软件学报实证论文"固定基线、单轴扫描"的做法。

方法分两类，评测口径不同：
  · lges / losam / sdcd / hybrid 输出 DAG 或 CPDAG，
    用 evaluate.shd_and_prf 评测，结果含 SHD 与方向错误。
  · dicola 输出 PAG（端点含圆头），官方实现只输出骨架不做定向，
    SHD 与方向错误对它没有定义，改用 evaluate_pag.skeleton_prf，
    只算骨架类指标。两者不可混进同一张 SHD 表。

除 LGES 外的方法都含随机成分，seed 由调用方传入，
同一个 seed 的结果可以复现。
"""

import sys
import json
import time
import os
import numpy as np
import pandas as pd

REPOS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPOS, 'mywork', '1022'))
sys.path.insert(0, os.path.join(REPOS, 'mywork'))

import make_data
import evaluate
import evaluate_pag
import hybrid_adapter


# 一个数据集 = 一组生成参数。本轮只扫节点维度 d，其余全部固定。
# 密度写ER1：LoSAM 论文附录 G.1 定义 ER1 为"期望 d 条边"，是随 d 变化的比例，
# 不是固定边数，所以 d=30 时 ER1 自动变成期望 30 条边。
DATASETS = {
    'd10': dict(density='ER1', noise='gaussian', linear_ratio=0.5, d=10, n=1000),
    'd20': dict(density='ER1', noise='gaussian', linear_ratio=0.5, d=20, n=1000),
    'd30': dict(density='ER1', noise='gaussian', linear_ratio=0.5, d=30, n=1000),
}


def run_lges(X, seed=0):
    """LGES 官方实现。

    用的是论文的 ConservativeInsert 策略（score_based=True, prune=True），
    即论文自己报告结果时所用的那一组参数。

    这两个参数是 LGES 相对标准 GES 的核心改动，缺一不可：
    score_based=True 才会启用 forward_step 里的 get_priority_inserts 优先级列表
    （即论文 Sec 3.2 的 less-greedy 插入）；prune=True 则是 ConservativeInsert
    对应的保守剪枝。

    调用方式对齐官方仓库 src/experiments/obs/obs_init.py：
    ges.fit(score_class, prune=prune, score_based=score_based)

    搜索过程不抽随机数，seed 对结果没有影响。
    """
    sys.path.insert(0, os.path.join(REPOS, 'lges'))
    import ges.ges as ges
    sc = ges.scores.GaussObsL0Pen(X)
    est, _ = ges.fit(score_class=sc, prune=True, score_based=True)
    return np.asarray(est)


def run_losam(X, seed=0):
    """LoSAM 官方实现（UAI 2025）。

    搜索里会随机挑操作符、还会训随机森林，所以每次运行的结果不一样，
    seed 通过全局随机数发生器传进去。
    """
    np.random.seed(seed)
    import random as _random
    _random.seed(seed)
    sys.path.insert(0, os.path.join(
        REPOS, 'losam', 'UAI2025SupplementalMaterial', 'Experimental Code'))
    import parallel_aws_AS as P
    order, _roots = P.TDLHD(X)
    return np.asarray(P.cam_prune_from_order(order, X))


def run_sdcd(X, seed=0):
    """SDCD 官方实现（ICML 2024）。

    模型在 train 里接受 seed 参数并据此设好随机数发生器，
    所以 seed 直接传给它。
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


def run_dicola(X, seed=0):
    """DiCoLa 官方实现（ICML 2026 oral，Zheng Li 等）。

    论文：A Recursive Decomposition Framework for Causal Structure Learning
    in the Presence of Latent Variables，ICML 2026，PMLR 306:71476-71507。

    做法：先用 Total Conditioning 学出各变量的马尔可夫毯，构造刻画变量间
    独立关系的无向图；在图上找分隔集把变量集切成三块，使其中两块在第三块
    给定的条件下相互独立；再递归调用基础约束式方法（这里用仓库自带的 FCI）
    学各子问题的局部骨架，最后合并成全局骨架。

    参数：显著性水平 alpha=0.01，与论文实验设置一致
    （原文 "a significance level of α = 0.01 across all methods"）；
    条件独立性检验用 Fisher_Z。

    返回：PAG 的 DataFrame（pcalg 风格端点编码）。
    注意该实现只输出骨架、不做定向，评测时只能算骨架类指标。

    底层的 FCI 在搜索时要打乱邻接顺序，所以每次运行结果不同，
    seed 通过全局随机数发生器传进去。
    """
    np.random.seed(seed)
    sys.path.insert(0, os.path.join(REPOS, 'dicola'))
    from DiCoLa.Recursive_PAG import DiCola_learner
    from compare_algs.fci_alg import my_fci
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(X.shape[1])])
    res = DiCola_learner(observed_data=df, leaf_node_learner=my_fci,
                         alpha=0.01, ci_type='Fisher_Z')
    return evaluate_pag.pag_to_matrix(res['PAG.DataFrame'])


def run_hybrid(X, seed=0):
    """Hybrid Top-Down 官方实现（NeurIPS 2024，Hiremath 等）。

    论文：Hybrid Top-Down Global Causal Discovery with Local Search for
    Linear and Nonlinear Additive Noise Models，NeurIPS 2024。

    方法本体（论文第 1 节）：先用核回归 + 条件独立性检验定出因果拓扑序，
    再用局部条件集做约束式边剪枝，输出每个变量的父节点集合。
    论文原文明确定位为 "hybrid causal discovery approach ... combines
    functional causal modeling with constraint-based discovery"。

    调用细节与官方代码的两处处理见 mywork/hybrid_adapter.py 的注释：
      (1) 官方 LHTS 的一处 NameError 已在仓库内修正（1 行，语义等价）；
      (2) NHTS 内部的 CI 检验用 Fisher-Z 而非官方硬编码的 KCI
          （依据论文附录 E：其独立性检验取自 causal-learn 或 dcor）。

    返回：d×d 邻接矩阵，A[i,j]=1 表示 i → j。

    拓扑排序的核回归与边剪枝阶段都含随机成分，
    seed 通过全局随机数发生器传进去。
    """
    np.random.seed(seed)
    return hybrid_adapter.run_hybrid_top_down(X)


RUNNERS = {'losam': run_losam, 'sdcd': run_sdcd,
           'hybrid': run_hybrid}

# 输出 PAG 的方法。它们的评测口径与上面几个不同：只算骨架类指标。
PAG_METHODS = {'dicola'}

# 方法名 -> 是否为 LGES。LGES 走 run_lges，不经过 RUNNERS。
IS_LGES = {'lges'}


def main():
    method = sys.argv[1]
    seed = int(sys.argv[2])
    out_path = sys.argv[3]
    dataset = sys.argv[4] if len(sys.argv) > 4 else 'd10'
    cfg = DATASETS[dataset]

    # 先把方法库加载完再开始计时。各方法库的 import 本身耗时可观
    # （实测 import ges.ges 约 3.2 秒），算进 runtime 会与算法复杂度无关，
    # 且与真实数据实验（mywork/sachs，已改为只计算法本体）口径不一致。
    # 学界报告运行时间时同样只计算法本体，如 LoSAM 官方脚本的
    # start_time 就在方法调用之前、import 全在文件顶部完成。
    if method in IS_LGES:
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

    W, X = make_data.make_data(d=cfg['d'], n=cfg['n'], density=cfg['density'],
                               linear_ratio=cfg['linear_ratio'], noise=cfg['noise'],
                               seed=seed, verbose=False)

    t0 = time.time()
    if method in IS_LGES:
        est = run_lges(X)
    elif method in PAG_METHODS:
        est = run_dicola(X, seed=seed)
    else:
        est = RUNNERS[method](X, seed=seed)
    runtime = time.time() - t0

    if method in PAG_METHODS:
        # PAG 端点语义与 CPDAG 不同，且 DiCoLa 不做定向，
        # SHD 与方向错误对它没有定义，只算骨架类指标。
        res = evaluate_pag.skeleton_prf(est, W)
    else:
        res = evaluate.shd_and_prf(est, W)
    res['runtime'] = runtime
    res['seed'] = seed
    res['dataset'] = dataset
    res['n_edges_true'] = int(W.sum())

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
