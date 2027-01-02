"""
run_batch.py —— 三个对比方法批量跑

每个方法在各自的 Python 环境里跑（依赖不同，见 README），
本脚本负责逐个调用、收集结果、汇总成 CSV。

耗时说明：SDCD 在本机CPU 环境下单次约 11 分钟，30 个种子约 5.5 小时，建议挂后台整夜跑。
本脚本只负责调度，不会自动跳过任何种子。

本轮三个数据集只改节点维度 d（d10 / d15 / d20），其余参数固定。
重复次数不必相同：d10 是基线跑 30 次，d15 / d20 跑 5 次即可看趋势
（参照 SDCD 论文附录 Figure 6，它自己就是 d<50 跑 5 次、d≥50 跑 3 次）。

用法：
    python run_batch.py <方法名> <种子数> [数据集名]

    方法名：lges | causcale | sdcd
    数据集名：d10 | d15 | d20   （默认 d10）
    种子从 1 开始编号。

例：
    python run_batch.py lges 30
    python run_batch.py causcale 30
    python run_batch.py causcale 5 d15
    python run_batch.py sdcd 5 d20
"""

import sys
import csv
import time
import json
import os
import subprocess

REPOS = r'D:\code\causal-discovery-repro'
MYWORK = os.path.join(REPOS, 'mywork')
RESULTS = os.path.join(MYWORK, 'results')

ENVS = {
    'lges':  r'D:\code\envs\lges\Scripts\python.exe',
    'causcale': r'D:\code\envs\causcale\Scripts\python.exe',
    'sdcd':  r'D:\code\envs\sdcd\Scripts\python.exe',
}

WORKER = os.path.join(MYWORK, '_worker.py')


def run_one(method, seed, dataset):
    """调用对应环境的 Python 跑一个种子，返回评测指标 dict。"""
    out_json = os.path.join(RESULTS, f'{method}_{dataset}_seed{seed}.json')
    cmd = [ENVS[method], WORKER, method, str(seed), out_json, dataset]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if not os.path.exists(out_json):
        raise RuntimeError(
            f'{method} dataset={dataset} seed={seed} 失败:\n'
            f'{r.stdout[-500:]}\n{r.stderr[-500:]}')
    with open(out_json, encoding='utf-8') as f:
        return json.load(f)


def main():
    if len(sys.argv) < 3:
        print('用法: python run_batch.py <方法名> <种子数> [数据集名]')
        print('方法名: lges | causcale | sdcd')
        print('数据集名: d10 | d15 | d20')
        return
    method, n_seeds = sys.argv[1], int(sys.argv[2])
    dataset = sys.argv[3] if len(sys.argv) > 3 else 'gauss'

    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for seed in range(1, n_seeds + 1):
        t0 = time.time()
        res = run_one(method, seed, dataset)
        rows.append({
            'method': method,
            'dataset': dataset,
            'seed': seed,
            'shd': res['shd'],
            'shd_skel': res['shd_skel'],
            'dir_err': res['dir_err'],
            'prec': res['prec'],
            'rec': res['rec'],
            'f1': res['f1'],
            'runtime_sec': round(res['runtime'], 1),
        })
        print(f'{method} [{dataset}] seed={seed} SHD={res["shd"]:>3} '
              f'F1={res["f1"]:.3f} {time.time() - t0:.0f}s', flush=True)

    csv_path = os.path.join(RESULTS, f'{method}_{dataset}.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f'\n已写入 {csv_path}')
    print_summary(f'{method} [{dataset}]', rows)


def print_summary(title, rows):
    import statistics as st
    print(f'\n===== {title} 汇总（{len(rows)} 个种子）=====')
    for key in ['shd', 'f1', 'prec', 'rec', 'runtime_sec']:
        vals = [r[key] for r in rows]
        m = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        print(f'  {key:12s} {m:>7.2f} ± {sd:.2f}')


if __name__ == '__main__':
    main()
