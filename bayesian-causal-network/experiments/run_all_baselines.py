"""Run every baseline method on every data set, strictly one after another.

The scheduler is serial on purpose. The reported run times are part of the
efficiency section, so all methods have to be measured under the same
conditions: one process at a time on an otherwise idle machine. Running two
methods in parallel would split the processor between them and inflate the
timings of both.

Usage:
    python run_all_baselines.py
    python run_all_baselines.py --datasets ecoli70 --methods lges,sdcd
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

from baselines.runners import ENVIRONMENTS
from experiments.run_baselines import DEFAULT_METHODS, is_reusable, run_one

ALL_DATASETS = ["light_tunnel", "ecoli70",
                "causcale_nl_1", "causcale_nl_2", "causcale_nl_3",
                "causcale_nl_4", "causcale_nl_5"]

# LGES (discrete BIC search) and CauScale (official pretrained zero-shot
# inference with fixed prior sampling seed=42) are deterministic: running them
# with different seeds returns the same graph every time, so they are run once
# while stochastic methods carry the repetitions.
DETERMINISTIC_METHODS = {"lges", "causcale"}

# The data sets are ordered from the cheapest to the most expensive one, so
# that a complete table is available early even if the batch is interrupted.
# The measured cost of one run is about 0.6 s for LGES on the light tunnel,
# 18 s for DiCoLa on ECOLI70 and 678 s for LGES on ECOLI70.


def seeds_of(method: str, repeats: int) -> int:
    """How many seeds one method is run with."""
    return 1 if method in DETERMINISTIC_METHODS else repeats


def plan(datasets: List[str], methods: List[str], repeats: int,
         force: bool) -> None:
    """Show what will be computed and what is reused before anything starts."""
    print("=" * 74)
    print("执行计划")
    print("=" * 74)
    todo = 0
    skip = 0
    for data in datasets:
        data_dir = os.path.join(ROOT, "data", data)
        if not os.path.isdir(data_dir):
            print(f"  {data:<18} 目录不存在，跳过")
            continue
        out_dir = os.path.join(ROOT, "results", "baselines", data)
        marks = []
        for method in methods:
            n = seeds_of(method, repeats)
            done = all(
                is_reusable(os.path.join(out_dir, f"{method}.json" if s == 0
                                        else f"{method}_seed{s}.json"))
                for s in range(n))
            if done and not force:
                marks.append(f"{method}×{n}:跳过")
                skip += n
            else:
                marks.append(f"{method}×{n}:要跑")
                todo += n
        print(f"  {data:<18} {'  '.join(marks)}")
    print()
    print(f"  需要运行 {todo} 次，复用已有结果 {skip} 次")
    print("=" * 74)
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=",".join(ALL_DATASETS))
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--repeats", type=int, default=1,
                        help="number of repetitions per method and data set")
    parser.add_argument("--force", action="store_true",
                        help="recompute the methods whose result is already on disk")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    print("串行执行，每个方法单独一个进程，计时期间请不要同时运行其他重任务。")
    print(f"数据集: {datasets}")
    print(f"方法  : {methods}")
    print(f"重复  : 含随机性的方法 {args.repeats} 个种子，"
          f"确定性方法（{'、'.join(sorted(DETERMINISTIC_METHODS))}）1 次\n")

    plan(datasets, methods, args.repeats, args.force)

    summary = []
    total_start = time.time()
    for data in datasets:
        data_dir = os.path.join(ROOT, "data", data)
        if not os.path.isdir(data_dir):
            print(f"[跳过] {data}: 目录不存在")
            continue
        out_dir = os.path.join(ROOT, "results", "baselines", data)
        for method in methods:
            for seed in range(seeds_of(method, args.repeats)):
                tag = "" if seed == 0 else f" (seed {seed})"
                print(f"--- {data} / {method}{tag} " + "-" * 36, flush=True)
                record = run_one(method, data_dir, out_dir, args.timeout,
                                 args.force, seed=seed)
                summary.append({"dataset": data, "seed": seed, **record})
                print()

    print("=" * 78)
    print(f"{'数据集':<18}{'方法':<12}{'状态':<12}{'耗时(s)':>12}{'F1':>9}")
    for r in summary:
        print(f"{r['dataset']:<18}{r['method']:<12}{r.get('status', ''):<12}"
              f"{r.get('runtime', 0):>12.1f}{r.get('f1', float('nan')):>9.4f}")
    print(f"\n总计 {(time.time() - total_start) / 60:.1f} 分钟")

    out = os.path.join(ROOT, "results", "baselines", "all_summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"汇总写入 {out}")


if __name__ == "__main__":
    main()
