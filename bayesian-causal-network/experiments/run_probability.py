"""Fit the CPD parameters and evaluate the intervention distribution for every
estimated graph of the comparison experiments.

The baselines are run with several seeds, so each method has one estimated
graph per seed. The probability metrics and the intervention metrics are
computed for every one of them, with the same fitter for every method, so that
the numbers differ only in the structure that is being fitted.

Usage:
    python run_probability.py --datasets light_tunnel,ecoli70
    python run_probability.py --datasets light_tunnel --methods sdcd
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT, env_python

ROOT = PROJECT_ROOT
RESULTS = os.path.join(ROOT, "results")
PROB_DIR = os.path.join(RESULTS, "probability")

HERE = os.path.dirname(os.path.abspath(__file__))
CPD = os.path.join(ROOT, "bcn", "cpd.py")
INTERVENE = os.path.join(ROOT, "bcn", "intervene.py")

ALL_DATASETS = ["light_tunnel", "ecoli70",
                "causcale_nl_1", "causcale_nl_2", "causcale_nl_3",
                "causcale_nl_4", "causcale_nl_5"]
ALL_METHODS = ["lges", "losam", "sdcd", "dicola", "hybrid"]

# The intervention distribution is only evaluated on ECOLI70: it needs the
# true mechanism of the data set to sample the reference distribution, and
# ECOLI70 is the only data set whose mechanism is known. Every method with an
# estimated graph takes part, using its seed-0 graph.
INTERVENTION_DATASET = "ecoli70"
INTERVENTION_SOURCES = ALL_METHODS
BCN_EXTRA = os.path.join(HERE, "run_probability_bcn.py")


def graph_files(dataset: str, method: str) -> list:
    """The estimated graphs of one method, one per seed."""
    folder = os.path.join(RESULTS, "baselines", dataset)
    found = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith("_graph.npy"):
            continue
        base = name[: -len("_graph.npy")]
        if base == method or base.startswith(method + "_seed"):
            found.append(os.path.join(folder, name))
    return found


def run(cmd: list, out_path: str) -> bool:
    """Run one call and report whether it produced its output file."""
    print(f"  {' '.join(cmd[1:])}", flush=True)
    start = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if not os.path.exists(out_path):
        print(f"    失败（{time.time() - start:.0f}s）\n{proc.stderr[-600:]}",
              flush=True)
        return False
    print(f"    完成（{time.time() - start:.0f}s）", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=",".join(ALL_DATASETS))
    parser.add_argument("--methods", default=",".join(ALL_METHODS))
    parser.add_argument("--steps", type=int, default=600,
                        help="steps of the shared CPD fitter")
    parser.add_argument("--bcn-steps", type=int, default=None,
                        help="training steps of the BCN joint model; "
                             "defaults to the value in configs/tuned.json")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    python = env_python("lges")
    os.makedirs(PROB_DIR, exist_ok=True)

    for dataset in datasets:
        print(f"=== {dataset}", flush=True)
        for method in methods:
            graphs = graph_files(dataset, method)
            if not graphs:
                print(f"  {method}: 没有估计图，跳过", flush=True)
                continue
            for graph in graphs:
                # The seed is part of the graph file name, so it also goes into
                # the name of the result file.
                tag = os.path.basename(graph)[: -len("_graph.npy")]
                suffix = "" if tag == method else f"_{tag[len(method) + 1:]}"
                out = os.path.join(PROB_DIR, f"{dataset}_{method}{suffix}.json")
                if os.path.exists(out):
                    print(f"  {method}{suffix}: 已有结果，跳过", flush=True)
                    continue
                cmd = [python, CPD, "--data", os.path.join(ROOT, "data", dataset),
                       "--graph", graph, "--out", out,
                       "--steps", str(args.steps)]
                run(cmd, out)

            if method in INTERVENTION_SOURCES and dataset == INTERVENTION_DATASET:
                graph = graphs[0]
                out = os.path.join(PROB_DIR, f"intervene_{dataset}_{method}.json")
                if os.path.exists(out):
                    print(f"  干预 {method}: 已有结果，跳过", flush=True)
                    continue
                cmd = [python, INTERVENE, "--dataset", dataset,
                       "--graph", graph, "--out", out]
                run(cmd, out)

    print(f"\n生成 BCN 联合参数、同图事后拟合、真值图参照与相应干预结果")
    cmd = [python, BCN_EXTRA]
    if args.bcn_steps is not None:
        cmd.append(f"steps={args.bcn_steps}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        print(proc.stdout[-2000:], flush=True)
        if proc.returncode != 0:
            print(f"BCN 概率与干预结果生成失败：\n{proc.stderr[-800:]}", flush=True)
    except subprocess.TimeoutExpired:
        print("BCN 概率与干预结果生成超时（7200 秒），相关表格项将记为未完成。",
              flush=True)

    print(f"\n结果写入 {PROB_DIR}")


if __name__ == "__main__":
    main()
