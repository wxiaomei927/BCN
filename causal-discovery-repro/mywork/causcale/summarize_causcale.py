"""summarize_causcale.py —— 汇总 5 张图上的运行结果。

读取 results/{method}_g{k}.json，输出三份 CSV：
  causcale_runs.csv     逐次结果，每行一个「方法 x 图」
  causcale_summary.csv  按方法汇总，格式为「均值±标准差」
  causcale_missing.csv  没有数字的「方法 x 图」及其原因

失败与跳过的格子来自 run_causcale.py 写的 results/failed.json，
用于区分「跑了但失败或超时」与「同方法失败过多而未运行」。

DiCoLa 输出 PAG，官方实现不做定向，故 SHD 与方向错误两项没有定义，
汇总时留空而不是填 0，与 LightTunnel 实验的口径一致。

用法：
    python summarize_causcale.py
"""

import os
import csv
import glob
import json
import math

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')

METHODS = ['lges', 'lges_safe', 'causcale', 'sdcd', 'dicola', 'hybrid']
METRICS = ['shd', 'shd_skel', 'dir_err', 'n_edges_est', 'n_edges_true',
           'prec', 'rec', 'f1', 'runtime']
N_GRAPHS = 5


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '', ''
    if len(vals) == 1:
        return f'{vals[0]:.4f}'.rstrip('0').rstrip('.'), '0'
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return f'{mean:.4f}', f'{math.sqrt(var):.4f}'


def main():
    rows = []
    for m in METHODS:
        for k in range(1, N_GRAPHS + 1):
            p = os.path.join(RESULTS, f'{m}_g{k}.json')
            if not os.path.exists(p):
                continue
            with open(p, encoding='utf-8') as f:
                d = json.load(f)
            rows.append({'method': m, 'graph': k,
                         **{x: d.get(x, '') for x in METRICS}})

    expected = [(m, k) for m in METHODS for k in range(1, N_GRAPHS + 1)]
    got = {(r['method'], r['graph']) for r in rows}
    missing = [p for p in expected if p not in got]

    fail_pairs, skip_pairs = set(), set()
    fpath = os.path.join(RESULTS, 'failed.json')
    if os.path.exists(fpath):
        with open(fpath, encoding='utf-8') as f:
            fj = json.load(f)
        fail_pairs = {tuple(x) for x in fj.get('failed', [])}
        skip_pairs = {tuple(x) for x in fj.get('skipped', [])}

    def status(p):
        if p in fail_pairs:
            return '失败或超时'
        if p in skip_pairs:
            return '同方法失败过多，未运行'
        return '未运行'

    with open(os.path.join(RESULTS, 'causcale_missing.csv'), 'w',
              newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['method', 'graph', 'status'])
        for m, k in missing:
            w.writerow([m, k, status((m, k))])

    if not rows:
        print('results/ 里还没有结果文件，先跑 run_causcale.py')
        print(f'缺数格子 {len(missing)}/{len(expected)}，'
              f'已写入 results/causcale_missing.csv')
        return

    with open(os.path.join(RESULTS, 'causcale_runs.csv'), 'w',
              newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['method', 'graph'] + METRICS)
        w.writeheader()
        w.writerows(rows)

    summary = []
    for m in METHODS:
        sub = [r for r in rows if r['method'] == m]
        if not sub:
            continue
        out = {'method': m, 'n_graphs': len(sub)}
        for x in METRICS:
            vals = [r[x] for r in sub if r[x] != '']
            mean, std = fmt(vals)
            out[x] = f'{mean}±{std}' if mean else ''
            out[x + '_mean'] = mean
            out[x + '_std'] = std
        summary.append(out)

    fields = (['method', 'n_graphs'] + METRICS
              + [x + s for x in METRICS for s in ('_mean', '_std')])
    with open(os.path.join(RESULTS, 'causcale_summary.csv'), 'w',
              newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)

    print(f'共 {len(rows)} 次运行，{len(summary)} 个方法配置')
    print(f'{"方法":<12}{"图数":<6}{"SHD":<18}{"骨架SHD":<18}{"F1":<18}{"耗时(s)":<18}')
    for s in summary:
        print(f'{s["method"]:<12}{s["n_graphs"]:<6}'
              f'{s["shd"]:<18}{s["shd_skel"]:<18}{s["f1"]:<18}{s["runtime"]:<18}')
    print('\n已写入 results/causcale_runs.csv、causcale_summary.csv 与 causcale_missing.csv')
    print(f'\n缺数格子 {len(missing)}/{len(expected)}：')
    if not missing:
        print('  无，30 个格子全部有数字')
    else:
        groups = {}
        for m, k in missing:
            groups.setdefault(status((m, k)), []).append(f'{m}_g{k}')
        for s, names in groups.items():
            print(f'  {s}：{", ".join(names)}')


if __name__ == '__main__':
    main()
