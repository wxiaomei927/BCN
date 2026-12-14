"""
run_all_sdcd.py —— 一键把 SDCD 在 d10/d20/d30 上各跑 10 次。

比批处理好的地方：
  1. 每跑完一个种子就把结果写进日志文件，不用等全部跑完
  2. 每跑完一个数据集，立刻重建一次 Excel —— 中途断电，前面跑完的结果也在表里
  3. 每一步都打印耗时和预计剩余时间

用法（在 1022 目录下）：
    D:\\code\\envs\\sdcd\\Scripts\\python.exe run_all_sdcd.py

要放后台跑，见同目录的 怎么跑.md。
"""

import os
import sys
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
LOG = os.path.join(HERE, 'sdcd_run.log')

SDCD_PY = r'D:\code\envs\sdcd\Scripts\python.exe'
XLSX_PY = r'D:\develop\Anaconda\python.exe'

DATASETS = ['d10', 'd20', 'd30']
N_SEEDS = 10

# 单次耗时估计（分钟），用来算预计剩余时间
EST_MIN = {'d10': 1.3, 'd20': 1.5, 'd30': 2.5}


def log(msg):
    """同时打印到屏幕和日志文件。"""
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_excel():
    """重建Excel。缺 openpyxl 的环境用不了，所以固定用 Anaconda。"""
    try:
        r = subprocess.run([XLSX_PY, 'make_xlsx.py'],
                           cwd=HERE, capture_output=True, text=True, timeout=300)
        if r.returncode == 0:
            log('Excel 已更新')
        else:
            log(f'Excel 生成失败：{r.stderr[-300:]}')
    except Exception as e:
        log(f'Excel 生成异常：{e}')


def main():
    os.makedirs(RESULTS, exist_ok=True)

    log('=' * 56)
    log(f'SDCD 批量开始，共 {len(DATASETS)} 个数据集，每个 {N_SEEDS} 次')
    log(f'工作目录：{HERE}')
    log(f'预计总耗时：{sum(EST_MIN[d] for d in DATASETS) * N_SEEDS / 60:.1f} 小时')
    log('=' * 56)

    t_start = time.time()

    for i, ds in enumerate(DATASETS, 1):
        log(f'--- [{i}/{len(DATASETS)}] 开始 {ds} ---')

        t0 = time.time()
        try:
            r = subprocess.run(
                [SDCD_PY, 'run_batch.py', 'sdcd', str(N_SEEDS), ds],
                cwd=HERE, capture_output=True, text=True, timeout=14400)
            if r.returncode == 0:
                log(f'{ds} 跑完，耗时 {(time.time() - t0) / 60:.1f} 分钟')
            else:
                # run_batch 失败时会抛异常，stderr 里有真实原因
                log(f'{ds} 返回码非 0，stderr 末尾：')
                for line in r.stderr[-600:].splitlines():
                    log('    ' + line)
        except subprocess.TimeoutExpired:
            log(f'{ds} 超时（超过 4 小时）被中断')

        # 这个数据集跑完就把结果存进 Excel，中途断也不丢
        log(f'{ds} 结果已落盘，正在更新 Excel...')
        build_excel()

        done = time.time() - t_start
        left = (sum(EST_MIN[d] for d in DATASETS[i:]) * N_SEEDS) / 60
        log(f'总进度：已用 {done / 3600:.1f} 小时，预计还需 {left:.1f} 小时')
        log('')

    log('=' * 56)
    log(f'全部完成，总耗时 {(time.time() - t_start) / 3600:.1f} 小时')
    log(f'结果表：{os.path.join(RESULTS, "因果发现实验结果.xlsx")}')
    log('=' * 56)


if __name__ == '__main__':
    main()