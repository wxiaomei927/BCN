"""
_worker_lt.py —— Causal Chamber light tunnel 真实数据实验的单次执行器

由 run_lt.py 调用，不单独使用。
五个方法的调用方式与 Sachs 实验（mywork/sachs/_worker_sachs.py）完全一致，
差别只有一处：数据不是从 load_sachs 读，而是从 load_lt 读。
之所以照抄而不是抽象成公共模块，是因为 Sachs 那套已经跑过三套实验并通过校验，
改动它风险大于收益；本文件与它逐行对应，差异只在数据源与元信息字段。

数据集：Causal Chamber™ 的 light tunnel（standard 配置）参考实验，
10000 行观测数据，按 N_ROWS 抽样到 3000 行，20 变量 39 边。
详见 load_lt.py 的模块文档。

用法（在方法自己的环境里跑）：
    python _worker_lt.py <方法名> <输出json> [种子]

真实数据只有固定的一份，没有"重新生成"这个动作；
但含随机成分的方法（LoSAM 的 TDLHD、SDCD 的网络初始化）仍需按种子重复运行。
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
import load_lt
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

    样本量：本数据集参考实验有 10000 行观测数据，全量用会让 LoSAM 不可行
    （其 HSIC/KCI 检验每次要建 n×n 核矩阵，耗时约 O(n^1.7)）。
    这里按 N_ROWS 抽样到 3000 行，理由见 load_lt.py 的 N_ROWS 定义。
    抽样在 load_lt 里完成，用固定 seed（各次运行用同一份数据，
    变的只是 LoSAM 内部的随机成分）。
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

# 观测数据的行数。官方参考实验有 10000 行，全量用会让 LoSAM 不可行：
# 其 TDLHD 排序里的 HSIC/KCI 检验每次要建 n×n 核矩阵（n=10000 时单个 763 MB，
# 一次检验峰值内存约 3.8 GB），耗时约 O(n^1.7)。
# 实测 20 变量 10000 行时排序阶段跑满 590 秒仍未结束。
# 取 3000 行是使五个方法都能在可接受时间内跑完的折中，
# 该选择与官方论文及使用本数据集的其他论文（全量 10000 行）不同，
# 故在论文中需明确说明理由。常量定义在 load_lt.py 的 N_ROWS。
N_ROWS = load_lt.N_ROWS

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

    # 抽样到 N_ROWS 行：参考实验有 10000 行，全量用会让 CAM 剪枝（LoSAM）
    # 显著变慢。抽样用固定 seed，与本项目其他数据集的样本量对齐。
    X, W_dag, W_mec = load_lt.load_lt(n_rows=N_ROWS, seed=0)

    t0 = time.time()
    if method in LGES_VARIANT:
        est = run_lges(X, variant=LGES_VARIANT[method])
    elif method in PAG_METHODS:
        est = run_dicola(X)
    elif method == 'hybrid':
        # Hybrid Top-Down 是确定性方法（其 np.random.choice 只在异常分支触发，
        # 正常路径不走），与 LGES / DiCoLa 同规格，不接受种子。
        est = run_hybrid(X)
    else:
        est = RUNNERS[method](X, seed=seed)
    runtime = time.time() - t0

    # 真值用 MEC（CPDAG），与 Sachs 实验同一口径：
    # LGES 与 LoSAM 输出的都是等价类代表，拿 DAG 直接扣方向分会系统性惩罚它们。
    # 与 Sachs 不同的是，本数据集的 MEC 里 39 条边有 37 条可定向（子图含 v-结构），
    # 另 2 条无向，故方向类指标有判别意义但不完全。
    if method in PAG_METHODS:
        # PAG 端点语义与 CPDAG 不同，且 DiCoLa 不做定向，
        # SHD 与方向错误对它没有定义，只算骨架类指标。
        res = evaluate_pag.skeleton_prf(est, W_mec)
    else:
        res = evaluate.shd_and_prf(est, W_mec)
    res['runtime'] = runtime
    res['method'] = method
    res['seed'] = seed
    res['dataset'] = 'lt'
    res['n_samples'] = int(X.shape[0])
    res['n_nodes'] = int(X.shape[1])
    # DiCoLa 的运行间差异来自 Python 哈希随机化（内部 set 的迭代顺序），
    # 该值由调度脚本在进程启动时通过环境变量传入，记录下来便于追溯。
    res['pythonhashseed'] = os.environ.get('PYTHONHASHSEED', '')

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f)

    # 估计图存盘：评测口径若要调整，可直接拿这些文件重算，不必重跑方法。
    # 路径由结果 json 的路径派生，放在同目录下。
    est_path = os.path.splitext(out_path)[0] + '_est.npy'
    np.save(est_path, np.asarray(est))
    res['est_path'] = os.path.basename(est_path)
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