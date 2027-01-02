"""
run_batch.py —— 三个对比方法批量跑

每个方法在各自的 Python 环境里跑（依赖不同，见 README），
本脚本负责逐个调用、收集结果、汇总成 CSV。

耗时说明（本机 CPU 环境实测均值）：
    LGES 单次约 5 秒，CauScale 单次约 37 秒，SDCD 单次约 73~96 秒（随 d 增长）。
    SDCD 一度估成单次 11 分钟，那是因为旧版把 ER1 画成了 22 条边（实际是 ER2 密度）；
    修正为官方定义的期望 d 条边后，d=10 单次降到约 73 秒。
    需要一次跑完三个数据集的 SDCD 时，用同目录的 run_all_sdcd.py，它会挂后台并写日志。

本脚本只负责调度，不会自动跳过任何种子。

本轮三个数据集只改节点维度 d（d10 / d20 / d30），其余参数固定
（ER1 / 高斯噪声 / 线性 50% / n=1000），符合单轴扫描原则。

重复次数统一 10 次，不再按数据集分档。依据：配对 Wilcoxon 符号秩检验在 n=5 时
最小可能 p 值为 0.0625，达不到 0.05，无论数据多好都得不到显著性；n=6 起才
勉强过线，取 10 次留余量。

用法：
    python run_batch.py <方法名> <种子数> [数据集名]

    方法名：lges | lges_safe | causcale | sdcd | dicola | hybrid
            lges      = LGES (ConservativeInsert)，论文主推变体
            lges_safe = LGES (SafeInsert)，论文另一个变体
            dicola    = DiCoLa（ICML 2026）。输出 PAG 且只输出骨架，
                        SHD 与方向错误对它不适用，CSV 里这两列留空。
            hybrid    = Hybrid Top-Down（NeurIPS 2024）。输出 DAG，
                        可与 lges / causcale / sdcd 同表比较。
    数据集名：d10 | d20 | d30   （默认 d10）
    种子从 1 开始编号。

例：
    python run_batch.py lges 10 d10
    python run_batch.py lges_safe 10 d20
    python run_batch.py causcale 10 d20
    python run_batch.py dicola 10 d10
    python run_batch.py hybrid 10 d10
"""

import sys
import csv
import time
import json
import os
import subprocess

REPOS = r'D:\code\causal-discovery-repro'
MYWORK = os.path.join(REPOS, 'mywork', '1022')
RESULTS = os.path.join(MYWORK, 'results')

ENVS = {
    'lges':     r'D:\code\envs\lges\Scripts\python.exe',
    'lges_safe': r'D:\code\envs\lges\Scripts\python.exe',
    'causcale':    r'D:\code\envs\causcale\Scripts\python.exe',
    'sdcd':     r'D:\code\envs\sdcd\Scripts\python.exe',
    'dicola':   r'D:\code\envs\dicola\Scripts\python.exe',
    'hybrid':   r'D:\code\envs\hybrid\Scripts\python.exe',
}

WORKER = os.path.join(MYWORK, '_worker.py')


def run_one(method, seed, dataset):
    """调用对应环境的 Python 跑一个种子，返回评测指标 dict。"""
    out_json = os.path.join(RESULTS, f'{method}_{dataset}_seed{seed}.json')

    # 先删掉上一次的残留，否则本次失败时会把旧结果当成本次结果，不报错
    if os.path.exists(out_json):
        os.remove(out_json)

    cmd = [ENVS[method], WORKER, method, str(seed), out_json, dataset]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if not os.path.exists(out_json):
        raise RuntimeError(
            f'{method} dataset={dataset} seed={seed} 失败:\n'
            f'{r.stdout[-500:]}\n{r.stderr[-500:]}')
    with open(out_json, encoding='utf-8') as f:
        return json.load(f)


def main():
    if len(sys.argv) < 3:
        print('用法: python run_batch.py <方法名> <种子数> [数据集名]')
        print('方法名: lges | lges_safe | causcale | sdcd | dicola | hybrid')
        print('数据集名: d10 | d20 | d30')
        return
    method, n_seeds = sys.argv[1], int(sys.argv[2])
    dataset = sys.argv[3] if len(sys.argv) > 3 else 'd10'

    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for seed in range(1, n_seeds + 1):
        t0 = time.time()
        res = run_one(method, seed, dataset)
        rows.append({
            'method': method,
            'dataset': dataset,
            'seed': seed,
            # DiCoLa 输出 PAG 且不做定向，SHD 与方向错误对它不适用，
            # 这两列留空而不是填一个假的数字。
            'shd': res.get('shd', ''),
            'shd_skel': res['shd_skel'],
            'dir_err': res.get('dir_err', ''),
            'prec': res['prec'],
            'rec': res['rec'],
            'f1': res['f1'],
            'runtime_sec': round(res['runtime'], 4),
        })
        if res.get('shd') is None:
            print(f'{method} [{dataset}] seed={seed} 骨架错={res["shd_skel"]:>3} '
                  f'F1={res["f1"]:.3f} {time.time() - t0:.0f}s', flush=True)
        else:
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
