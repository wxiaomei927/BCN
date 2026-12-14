"""Batch runner for BCN on the comparison data sets.

One seed per process, following the schedule of the baseline experiments: the
interpreter of the BCN environment runs the worker, the worker writes a json
file per seed and the scheduler collects them into a csv. The seed numbering
starts at zero, so that BCN and the baselines are indexed the same way, and
the data of every run come from the same files the baselines read, so that the
seed only changes the randomness inside the algorithm.

Usage:
    python run_bcn.py <datasets> <n_seeds> [--timeout SEC] [key=value ...]

    datasets: light_tunnel | ecoli70 | causcale_nl_1 ... causcale_nl_5,
              several of them separated by commas
    key=value: overrides for the configuration fields, for example lam_s=0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT, env_python


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = PROJECT_ROOT
RESULTS = os.path.join(ROOT, "results")

PYTHON = env_python("lges")
WORKER = os.path.join(HERE, "_worker_bcn.py")

ALL_DATASETS = ["light_tunnel", "ecoli70",
                "causcale_nl_1", "causcale_nl_2", "causcale_nl_3",
                "causcale_nl_4", "causcale_nl_5"]

FIELDS = [
    "dataset", "seed", "status", "shd", "shd_skel", "dir_err", "prec", "rec",
    "f1", "n_edges_est", "n_edges_true", "runtime_sec",
]


def run_one(dataset: str, seed: int, overrides: list, timeout: int) -> dict:
    """Run one seed in its own process and return the record.

    A run that exceeds the limit is recorded as unfinished, the same way the
    baseline scheduler treats a time out. The record goes to disk so that a
    later table can report it instead of silently dropping the data set.
    """
    out_dir = os.path.join(RESULTS, "bcn", dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"seed{seed}.json")
    if os.path.exists(out_json):
        os.remove(out_json)

    cmd = [PYTHON, WORKER, dataset, str(seed), out_json] + list(overrides)
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        record = {"dataset": dataset, "seed": seed, "status": "unfinished",
                  "runtime": time.time() - start, "timeout_sec": timeout}
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        print(f"BCN [{dataset}] seed={seed} unfinished after {timeout}s", flush=True)
        return record

    if proc.returncode != 0 or not os.path.exists(out_json):
        message = (f"BCN dataset={dataset} seed={seed} failed:\n"
                   f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
        record = {"dataset": dataset, "seed": seed, "status": "failed",
                  "runtime": time.time() - start, "error": message[-800:]}
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        raise RuntimeError(message)
    with open(out_json, encoding="utf-8") as f:
        record = json.load(f)
    record["status"] = "ok"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return record


def run_dataset(dataset: str, n_seeds: int, overrides: list,
                timeout: int) -> list:
    """Run every seed of one data set and collect the metrics."""
    rows = []
    for seed in range(n_seeds):
        start = time.time()
        res = run_one(dataset, seed, overrides, timeout)
        row = {"dataset": dataset, "seed": seed, "status": res["status"],
               "runtime_sec": round(res["runtime"], 4)}
        for key in ("shd", "shd_skel", "dir_err", "prec", "rec", "f1",
                    "n_edges_est", "n_edges_true"):
            row[key] = res.get(key, "")
        rows.append(row)
        if res["status"] == "ok":
            print(f"BCN [{dataset}] seed={seed} SHD={res['shd']:.0f} "
                  f"F1={res['f1']:.4f} {time.time() - start:.0f}s", flush=True)
    return rows


def write_csv(dataset: str, rows: list, overrides: list) -> str:
    """Write the summary of one data set."""
    tag = "_".join(overrides).replace("=", "").replace(".", "p")
    csv_dir = os.path.join(RESULTS, "bcn", dataset)
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, f"summary{'_' + tag if tag else ''}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", help="data sets, separated by commas")
    parser.add_argument("n_seeds", type=int, help="number of seeds per data set")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="time limit of one run, in seconds")
    parser.add_argument("overrides", nargs="*",
                        help="configuration overrides, for example lam_s=0.05")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    overrides = args.overrides

    import statistics as st

    for dataset in datasets:
        print(f"=== {dataset}", flush=True)
        rows = run_dataset(dataset, args.n_seeds, overrides, args.timeout)
        csv_path = write_csv(dataset, rows, overrides)
        print(f"wrote {csv_path}")
        done = [r for r in rows if r["status"] == "ok"]
        if not done:
            print("  全部运行未完成（超时），没有可汇总的指标")
            print()
            continue
        for key in ("shd", "shd_skel", "dir_err", "prec", "rec", "f1",
                    "runtime_sec"):
            vals = [r[key] for r in done]
            mean = st.mean(vals)
            sd = st.stdev(vals) if len(vals) > 1 else 0.0
            print(f"  {key:12s} {mean:>8.4f} +/- {sd:.4f}")
        print()


if __name__ == "__main__":
    main()
