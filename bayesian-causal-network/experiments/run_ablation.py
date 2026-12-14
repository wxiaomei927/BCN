"""Batch runner for the ablation variants of BCN.

The variants are the ones the method section defines:
  BCN          the full model
  BCN-ns       without the sparse penalty, lambda_s = 0
  BCN-nh       without the local independence constraint, lambda_c = 0
  BCN-nsnh     without both
  BCN-np       without the screening mask, C is all ones
  BCN-Gauss    the GMM likelihood replaced by a Gaussian maximum likelihood proxy
  BCN-nRLOO    the leave-one-out baseline replaced by the batch mean
  BCN-2st      the joint learning replaced by learning the graph first

Usage:
    python run_ablation.py <dataset> <n_seeds> [key=value ...]
"""

from __future__ import annotations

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

# Each variant is expressed by the configuration overrides it needs.
VARIANTS = {
    "BCN": [],
    "BCN-ns": ["lam_s=0"],
    "BCN-nh": ["lam_c=0"],
    "BCN-nsnh": ["lam_s=0", "lam_c=0"],
    "BCN-np": ["use_screening=0"],
    "BCN-Gauss": ["use_gmm=0"],
    "BCN-nRLOO": ["use_rloo=0"],
    "BCN-2st": ["two_stage=1"],
}

FIELDS = [
    "variant", "dataset", "seed", "status", "shd", "shd_skel", "dir_err",
    "prec", "rec", "f1", "missing", "extra", "reversed", "n_edges_est",
    "n_edges_true", "runtime_sec",
]


def run_one(variant: str, dataset: str, seed: int, base: list,
            timeout: int = 7200) -> dict:
    out_dir = os.path.join(RESULTS, "ablation", dataset, variant)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"seed{seed}.json")
    if os.path.exists(out_json):
        os.remove(out_json)

    cmd = [PYTHON, WORKER, dataset, str(seed), out_json] + VARIANTS[variant] + base
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        record = {"variant": variant, "dataset": dataset, "seed": seed,
                  "status": "unfinished", "runtime": time.time() - start,
                  "timeout_sec": timeout}
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return record
    if proc.returncode != 0 or not os.path.exists(out_json):
        raise RuntimeError(
            f"{variant} dataset={dataset} seed={seed} failed:\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    with open(out_json, encoding="utf-8") as f:
        record = json.load(f)
    record["status"] = "ok"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return record


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python run_ablation.py <dataset> <n_seeds> [key=value ...]")
        return
    dataset = sys.argv[1]
    n_seeds = int(sys.argv[2])
    base = sys.argv[3:]

    rows = []
    for variant, overrides in VARIANTS.items():
        for seed in range(n_seeds):
            start = time.time()
            res = run_one(variant, dataset, seed, base)
            row = {"variant": variant, "dataset": dataset, "seed": seed,
                   "status": res["status"],
                   "runtime_sec": round(res["runtime"], 4)}
            for key in ("shd", "shd_skel", "dir_err", "prec", "rec", "f1",
                        "missing", "extra", "reversed", "n_edges_est",
                        "n_edges_true"):
                row[key] = res.get(key, "")
            rows.append(row)
            if res["status"] == "ok":
                print(f"{variant:12s} [{dataset}] seed={seed} "
                      f"SHD={res['shd']:.0f} F1={res['f1']:.4f} "
                      f"漏={res.get('missing', '?')} 多={res.get('extra', '?')} "
                      f"反={res.get('reversed', '?')} "
                      f"{time.time() - start:.0f}s", flush=True)
            else:
                print(f"{variant:12s} [{dataset}] seed={seed} 未完成（超时）",
                      flush=True)

    csv_dir = os.path.join(RESULTS, "ablation", dataset)
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
