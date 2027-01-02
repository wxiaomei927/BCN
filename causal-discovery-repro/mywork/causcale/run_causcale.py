"""run_causcale.py —— 在 5 张独立图上调度五个方法（6 个配置）。

与 lt/run_lt.py 不同，这里每张图是一份不同的数据，所以没有「同一份数据
重复 10 次」这一层：每个方法在每张图上各跑一次，最终报 5 图的均值±标准差。
DiCoLa 的 set 遍历顺序受 Python 哈希随机化影响，每个图编号配一个
不同的 PYTHONHASHSEED，并在 worker 里记录，便于追溯。

用法：
    python run_causcale.py                    全部 5 图 x 6 配置
    python run_causcale.py lges 1            试跑：单方法单图
    python run_causcale.py sdcd              指定方法跑全部 5 图
    python run_causcale.py --timeout 900    单次超时改为 15 分钟（默认 30 分钟）
    python run_causcale.py --timeout 0      不限时
    python run_causcale.py --max-fails 0    同方法反复失败也继续跑完剩余图

单次超时默认 1800 秒；超时会终止该次运行、记为失败并继续下一项，
避免某个方法卡住导致整批停摆。同一方法累计失败达到 max_fails 次
默认 2 次后，跳过该方法剩余的图，避免在明显跑不动的方法上重复等待。

结果写入 results/{method}_g{k}.json，已存在的结果会跳过，不会覆盖。
失败与跳过的格子写入 results/failed.json，供汇总脚本区分「没跑」与「跑了没出数」。
"""

import os
import sys
import time
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
WORKER = os.path.join(HERE, '_worker_causcale.py')
ENVS = r'D:\code\envs'

# 执行顺序：把实测已确认超时的 LGES 两个变体放到最后。LGES 在 100 变量
# linear 上实测 540 秒未完成，若排在最前会先白占掉两小时的超时额度，
# 后面的方法就轮不上了。顺序只影响谁先跑，汇总输出的方法顺序在
# summarize_causcale.py 里，与本列表无关。
METHODS = ['causcale', 'sdcd', 'dicola', 'hybrid', 'lges', 'lges_safe']
ENV_NAME = {
    'lges': 'lges', 'lges_safe': 'lges',
    'causcale': 'causcale', 'sdcd': 'sdcd',
    'dicola': 'dicola', 'hybrid': 'hybrid',
}
N_GRAPHS = 5


def result_path(method, k):
    return os.path.join(RESULTS, f'{method}_g{k}.json')


def run_one(method, k, timeout=1800):
    out = result_path(method, k)
    if os.path.exists(out):
        print(f'  跳过 {method} 图{k}（结果已存在）', flush=True)
        return True

    py = os.path.join(ENVS, ENV_NAME[method], 'Scripts', 'python.exe')
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(k)
    cmd = [py, WORKER, method, out, str(k), str(k)]
    t0 = time.time()
    print(f'  开始 {method} 图{k} ...', flush=True)
    try:
        proc = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True,
                              timeout=timeout if timeout > 0 else None)
    except subprocess.TimeoutExpired:
        print(f'  超时 {method} 图{k}（>{timeout}s），记为失败并继续下一项', flush=True)
        return False
    dt = time.time() - t0
    if proc.returncode != 0 or not os.path.exists(out):
        print(f'  失败 {method} 图{k} 退出码 {proc.returncode} 耗时 {dt:.0f}s',
              flush=True)
        print('  stdout:', proc.stdout[-800:], flush=True)
        print('  stderr:', proc.stderr[-800:], flush=True)
        return False
    print(f'  完成 {method} 图{k} 耗时 {dt:.0f}s | {proc.stdout.strip()}',
          flush=True)
    return True


def main():
    os.makedirs(RESULTS, exist_ok=True)
    raw = [a for a in sys.argv[1:] if a != '--dry']
    dry = '--dry' in sys.argv[1:]
    timeout = 1800
    max_fails = 2
    for flag, key in (('--timeout', 'timeout'), ('--max-fails', 'max_fails')):
        if flag in raw:
            i = raw.index(flag)
            val = int(raw[i + 1])
            if key == 'timeout':
                timeout = val
            else:
                max_fails = val
            raw = raw[:i] + raw[i + 2:]
    method_arg = raw[0] if raw else None
    graph_arg = int(raw[1]) if len(raw) > 1 else None

    methods = [method_arg] if method_arg else METHODS
    graphs = [graph_arg] if graph_arg else list(range(1, N_GRAPHS + 1))
    for m in methods:
        assert m in METHODS, f'未知方法 {m}，可选 {METHODS}'
    for k in graphs:
        assert 1 <= k <= N_GRAPHS, k

    print(f'计划：{len(methods)} 个配置 x {len(graphs)} 张图 = '
          f'{len(methods) * len(graphs)} 次运行', flush=True)
    if dry:
        print('dry-run：仅列出计划，未执行任何方法', flush=True)
        return
    t0 = time.time()
    failed = []
    skipped = []
    for m in methods:
        fail_count = 0
        for k in graphs:
            if max_fails > 0 and fail_count >= max_fails:
                skipped.append([m, k])
                print(f'  跳过 {m} 图{k}（该方法已累计失败 {fail_count} 次）',
                      flush=True)
                continue
            if not run_one(m, k, timeout):
                failed.append([m, k])
                fail_count += 1
    with open(os.path.join(RESULTS, 'failed.json'), 'w', encoding='utf-8') as f:
        json.dump({'failed': failed, 'skipped': skipped}, f, ensure_ascii=False)
    print(f'\n全部结束，总耗时 {(time.time() - t0) / 60:.1f} 分钟', flush=True)
    if failed:
        print('失败的运行:', failed, flush=True)
    if skipped:
        print('跳过的运行:', skipped, flush=True)
    if failed or skipped:
        print('以上已写入 results/failed.json，跑 summarize_causcale.py 可列出缺数格子',
              flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
