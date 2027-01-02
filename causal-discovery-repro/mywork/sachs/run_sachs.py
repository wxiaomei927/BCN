"""
run_sachs.py —— 真实数据实验的批量调度

重复次数的设定依据：
  · LGES 给定观测数据后的搜索过程是确定性的，不含随机成分，
    官方 src/experiments/sachs.py 也是只调用一次 ges.fit，
    故 LGES（含其两个变体）只运行一次。
  · 随机局部搜索方法 在 measures 全为 inf 的分支里调用 np.random.choice，
    且未固定种子；实测同一份数据连续 5 次得到 5 个不同的拓扑序，
    输出边数在 16~18 之间、召回率在 0.53~0.71 之间波动。
  · SDCD 训练含随机初始化，同样每次结果不同。
  · DiCoLa 无显式随机调用，但内部用 set() 存变量集合，其迭代顺序依赖
    Python 哈希种子（CPython 每进程随机化）。实测同进程内三次完全一致、
    跨进程三次各不相同，固定 PYTHONHASHSEED 后跨进程完全一致；
    在 light tunnel 数据上八个不同哈希种子下 F1 在 0.3729~0.4407 之间波动，
    故同样按 10 次统计。本数据集上十次结果恰好完全一致（见结果文档），
    但方法本身并不可判定为确定性，口径与 lt/run_lt.py 保持一致。
    每个种子配一个不同的 PYTHONHASHSEED，使重复覆盖不同的遍历顺序。
  · 综上，CauScale、SDCD 与 DiCoLa 各运行 N_SEEDS 次，报均值与标准差；
    LGES 与 Hybrid Top-Down 只运行一次。

用法（在任意目录）：
    python run_sachs.py <方法名>
    python run_sachs.py <方法名> <重复次数>
    python run_sachs.py                # 全部方法

方法名：
    lges / lges_safe / causcale / sdcd / dicola / hybrid

每个方法要在各自的虚拟环境里跑，本脚本负责按方法选择对应解释器，
并在跑之前删除旧结果文件，避免旧结果冒充本次结果（沿用 1022 的做法）。

预计耗时（单次实测值）：
    lges / lges_safe   0.05 秒
    causcale              约 10 秒
    sdcd               约 96 秒
    dicola             约 0.02 秒
    hybrid             约 3 秒
"""

import os
import sys
import json
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
WORKER = os.path.join(HERE, '_worker_sachs.py')

ENVS = r'D:\code\envs'

# 方法名 -> 解释器。LGES 两个变体共用 lges 环境。
PYTHON = {
    'lges': os.path.join(ENVS, 'lges', 'Scripts', 'python.exe'),
    'lges_safe': os.path.join(ENVS, 'lges', 'Scripts', 'python.exe'),
    'causcale': os.path.join(ENVS, 'causcale', 'Scripts', 'python.exe'),
    'sdcd': os.path.join(ENVS, 'sdcd', 'Scripts', 'python.exe'),
    'dicola': os.path.join(ENVS, 'dicola', 'Scripts', 'python.exe'),
    'hybrid': os.path.join(ENVS, 'hybrid', 'Scripts', 'python.exe'),
}

ALL_METHODS = ['lges', 'lges_safe', 'causcale', 'sdcd', 'dicola', 'hybrid']

# 含随机成分、需要多次运行的方法
STOCHASTIC = {'causcale', 'sdcd', 'dicola'}

# 确定性方法：只跑一次，重复没有信息量
# LGES：ges 包内无随机调用；Hybrid Top-Down：正常路径不触发随机分支。
# 注意 DiCoLa 不在此列——它虽无显式随机调用，但内部用 set() 存变量集合，
# set 的迭代顺序依赖 Python 哈希种子，故跨进程运行结果不同。
# 此处口径与 lt/run_lt.py 保持一致。
DETERMINISTIC = {'lges', 'lges_safe', 'hybrid'}

# 重复次数。与合成实验（mywork/1022）保持一致。
N_SEEDS = 10

TIMEOUT = 7200


def result_path(method, seed=None):
    if seed is None:
        return os.path.join(RESULTS, f'sachs_{method}.json')
    return os.path.join(RESULTS, f'sachs_{method}_seed{seed}.json')


def clean(method, seeds):
    """删除该方法的全部旧结果文件，避免旧结果冒充本次结果。"""
    for p in [result_path(method)] + [result_path(method, s) for s in seeds]:
        if os.path.exists(p):
            os.remove(p)


def run_once(method, seed, out_path):
    py = PYTHON[method]
    cmd = [py, WORKER, method, out_path, str(seed)]
    env = dict(os.environ)
    # DiCoLa 的运行间差异来自 Python 哈希随机化（set 迭代顺序），
    # 只能在进程启动时用 PYTHONHASHSEED 固定，故在子进程环境里传入。
    # 确定性方法由 run() 统一传 42，此处同样得到合法整数值。
    env['PYTHONHASHSEED'] = str(seed)
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True,
                          text=True, encoding='utf-8', errors='replace',
                          timeout=TIMEOUT, env=env)
    if proc.returncode != 0:
        print(proc.stdout.rstrip())
        print(proc.stderr.rstrip())
        raise RuntimeError(f'{method} (seed={seed}) 运行失败，返回码 {proc.returncode}')
    with open(out_path, encoding='utf-8') as f:
        return json.load(f)


def run(method):
    if method in DETERMINISTIC:
        seeds = [None]
    else:
        seeds = list(range(1, N_SEEDS + 1))

    clean(method, seeds)
    os.makedirs(RESULTS, exist_ok=True)

    print(f'[{time.strftime("%H:%M:%S")}] 开始 {method}'
          f'（{len(seeds)} 次）')

    results = []
    for s in seeds:
        out_path = result_path(method, s)
        res = run_once(method, s if s is not None else 42, out_path)
        results.append(res)
        label = f'seed={s}' if s is not None else '单次'
        if res.get('shd') is None:
            # DiCoLa 输出 PAG 且不做定向，没有 SHD 与方向错两项
            print(f'  {label:>8}  骨架错={res["shd_skel"]:>3}  '
                  f'预测边数={res["n_edges_est"]:>3}  精确率={res["prec"]:.4f}  '
                  f'召回率={res["rec"]:.4f}  F1={res["f1"]:.4f}  '
                  f'耗时={res["runtime"]:.2f}s', flush=True)
        else:
            print(f'  {label:>8}  SHD={res["shd"]:>3}  骨架错={res["shd_skel"]:>3}  '
                  f'预测边数={res["n_edges_est"]:>3}  精确率={res["prec"]:.4f}  '
                  f'召回率={res["rec"]:.4f}  F1={res["f1"]:.4f}  '
                  f'耗时={res["runtime"]:.2f}s', flush=True)

    # 合并成一份汇总 json，供 _analyze_sachs.py 读取
    merged = dict(results[0])
    merged['n_runs'] = len(results)
    # DiCoLa 的结果里没有 shd / dir_err（对 PAG 输出不适用），按实际存在的键处理
    keys = [k for k in ['shd', 'shd_skel', 'dir_err', 'prec', 'rec', 'f1',
                        'n_edges_est', 'runtime'] if k in results[0]]
    if len(results) > 1:
        import statistics as st
        for k in keys:
            vals = [r[k] for r in results]
            merged[k] = round(st.mean(vals), 4)
            merged[k + '_std'] = round(st.stdev(vals), 4) if len(vals) > 1 else 0.0
        merged['runs'] = [{k: r[k] for k in keys + ['seed']} for r in results]
    else:
        for k in keys:
            merged[k + '_std'] = 0.0

    with open(result_path(method), 'w', encoding='utf-8') as f:
        json.dump(merged, f, ensure_ascii=False)

    if len(results) > 1:
        parts = []
        # DiCoLa 输出 PAG 且不做定向，没有 SHD 与方向错两项，打印时相应跳过
        if 'shd' in merged:
            parts.append(f'SHD={merged["shd"]}±{merged["shd_std"]}')
        parts.append(f'骨架错={merged["shd_skel"]}±{merged["shd_skel_std"]}')
        if 'dir_err' in merged:
            parts.append(f'方向错={merged["dir_err"]}±{merged["dir_err_std"]}')
        parts.append(f'精确率={merged["prec"]}±{merged["prec_std"]}')
        parts.append(f'召回率={merged["rec"]}±{merged["rec_std"]}')
        parts.append(f'F1={merged["f1"]}±{merged["f1_std"]}')
        parts.append(f'预测边数={merged["n_edges_est"]}±{merged["n_edges_est_std"]}')
        print('  -> 均值 ' + '  '.join(parts))
    return merged


def main():
    args = sys.argv[1:]
    if args and args[0].isdigit():
        # 允许 python run_sachs.py 10
        pass
    methods = [a for a in args if not a.isdigit()] or ALL_METHODS
    for m in methods:
        if m not in PYTHON:
            raise ValueError(f'未知方法：{m}，可选 {ALL_METHODS}')
    os.makedirs(RESULTS, exist_ok=True)

    t0 = time.time()
    for m in methods:
        run(m)
    print()
    print(f'全部完成，总耗时 {time.time() - t0:.1f}s')
    print(f'汇总：python _analyze_sachs.py')


if __name__ == '__main__':
    main()