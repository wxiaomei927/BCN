"""
run_mech.py —— 「线性机制比例」扫描实验的批量执行器。

在对应方法的环境里跑（依赖不同，见 README），
本脚本负责逐个调用 _worker_mech.py、收集结果、汇总成 CSV。

实验设计
--------
固定 d=10、n=1000、ER1 图、高斯噪声，只改线性机制比例：
    nl0    0%   全部非线性
    mix50  50%  一半线性一半非线性
    lin100 100% 全部线性

重复次数统一 10 次。依据与 mywork/1022 一致：
配对 Wilcoxon 符号秩检验在 n=5 时最小可能 p 值为 0.0625，达不到 0.05；
n=6 起才勉强过线，取 10 次留余量。

用法：
    python run_mech.py <方法名> [种子数]

    方法名：lges | lges_safe | causcale | sdcd | dicola | hybrid
            lges      = LGES (ConservativeInsert)，论文主推变体
            lges_safe = LGES (SafeInsert)，论文另一个变体
            hybrid    = Hybrid Top-Down（NeurIPS 2024）。输出 DAG，
                        可与 lges / causcale / sdcd 同表比较。
            dicola    = DiCoLa（ICML 2026）。输出 PAG 且只输出骨架，
                        SHD 与方向错误对它不适用，CSV 里这两列留空。
    种子数：缺省 10
    种子从 1 开始编号。

例：
    python run_mech.py lges
    python run_mech.py causcale
    python run_mech.py dicola
    python run_mech.py hybrid
"""

import sys
import csv
import time
import json
import os
import subprocess

REPOS = r'D:\code\causal-discovery-repro'
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')

ENVS = {
    'lges':     r'D:\code\envs\lges\Scripts\python.exe',
    'lges_safe': r'D:\code\envs\lges\Scripts\python.exe',
    'causcale':    r'D:\code\envs\causcale\Scripts\python.exe',
    'sdcd':     r'D:\code\envs\sdcd\Scripts\python.exe',
    'dicola':   r'D:\code\envs\dicola\Scripts\python.exe',
    'hybrid':   r'D:\code\envs\hybrid\Scripts\python.exe',
}

WORKER = os.path.join(HERE, '_worker_mech.py')

# 三个配置的固定顺序，输出与汇总都按这个顺序
CONFIGS = ['nl0', 'mix50', 'lin100']

# 各配置的中文名，用于汇总输出
CONFIG_NAMES = {
    'nl0': '全部非线性 (0%)',
    'mix50': '混合机制 (50%)',
    'lin100': '全部线性 (100%)',
}


def run_one(method, seed, config):
    """调用对应环境的 Python 跑一个种子，返回评测指标 dict。"""
    out_json = os.path.join(RESULTS, f'{method}_{config}_seed{seed}.json')

    # 先删掉上一次的残留，否则本次失败时会把旧结果当成本次结果，不报错
    if os.path.exists(out_json):
        os.remove(out_json)

    cmd = [ENVS[method], WORKER, method, str(seed), out_json, config]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if not os.path.exists(out_json):
        raise RuntimeError(
            f'{method} config={config} seed={seed} 失败:\n'
            f'{r.stdout[-500:]}\n{r.stderr[-500:]}')
    with open(out_json, encoding='utf-8') as f:
        return json.load(f)


def main():
    if len(sys.argv) < 2:
        print('用法: python run_mech.py <方法名> [种子数]')
        print('方法名: lges | lges_safe | causcale | sdcd | dicola | hybrid')
        print('种子数: 缺省 10')
        return
    method = sys.argv[1]
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    os.makedirs(RESULTS, exist_ok=True)
    all_rows = []

    for config in CONFIGS:
        print(f'\n===== {method} [{config}] {CONFIG_NAMES[config]} =====', flush=True)
        rows = []
        for seed in range(1, n_seeds + 1):
            t0 = time.time()
            res = run_one(method, seed, config)
            rows.append({
                'method': method,
                'config': config,
                'seed': seed,
                # DiCoLa 输出 PAG 且不做定向，SHD 与方向错误对它不适用，
                # 这两列留空而不是填一个假的数字。
                'shd': res.get('shd', ''),
                'shd_skel': res['shd_skel'],
                'dir_err': res.get('dir_err', ''),
                'prec': res['prec'],
                'rec': res['rec'],
                'f1': res['f1'],
                'n_edges_est': res['n_edges_est'],
                'n_edges_true': res['n_edges_true'],
                'runtime_sec': round(res['runtime'], 4),
            })
            if res.get('shd') is None:
                print(f'  seed={seed} 骨架错={res["shd_skel"]:>3} '
                      f'F1={res["f1"]:.3f} {time.time() - t0:.0f}s', flush=True)
            else:
                print(f'  seed={seed} SHD={res["shd"]:>3} '
                      f'F1={res["f1"]:.3f} {time.time() - t0:.0f}s', flush=True)

        csv_path = os.path.join(RESULTS, f'{method}_{config}.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f'  已写入 {csv_path}', flush=True)

        all_rows.extend(rows)
        print_summary(f'{method} [{config}]', rows)

    # 三个配置合并成一份，便于统一分析
    merged = os.path.join(RESULTS, f'{method}_all.csv')
    with open(merged, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f'\n三个配置合并写入 {merged}')


def print_summary(title, rows):
    import statistics as st
    print(f'\n----- {title} 汇总（{len(rows)} 个种子）-----')
    for key in ['shd', 'f1', 'prec', 'rec', 'runtime_sec']:
        # DiCoLa 的 SHD 列为空（不适用），跳过
        vals = [r[key] for r in rows if r[key] != '']
        if not vals:
            print(f'  {key:12s} 不适用（PAG 输出，SHD 无定义）')
            continue
        m = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        print(f'  {key:12s} {m:>7.2f} ± {sd:.2f}')


if __name__ == '__main__':
    main()
