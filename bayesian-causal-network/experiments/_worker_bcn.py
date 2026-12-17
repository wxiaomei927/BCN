"""Run BCN on one data set and one seed, and write the metrics to a json file.

The file is invoked by the batch scheduler with the interpreter of the BCN
environment. One seed per process keeps the run reproducible and lets the
scheduler restart after an interruption.

Usage:
    python _worker_bcn.py <dataset> <seed> <out_json> [config overrides]
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.train import BCNConfig, train
from datasets import evaluate, load_causcale_nl, load_ecoli70, load_light_tunnel


TUNED_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "configs", "tuned.json")


def load_dataset(name: str):
    """Return the observations and the truth of a data set.

    The data are read from the data directory, exactly as the baselines read
    them, so that every method works on the same observations. The seed only
    controls the randomness inside the algorithm: for ECOLI70 the seed selects
    the sample, so the data of the data set on disk (seed 1) is used here
    instead of generating a new one.
    """
    if name == "light_tunnel":
        x, w_dag, w_mec = load_light_tunnel()
        return x, w_mec
    if name == "ecoli70":
        x, w_dag, w_mec, _ = load_ecoli70(seed=1)
        return x, w_mec
    if name.startswith("causcale_nl"):
        # The graph number is the last token: causcale_nl_1 -> 1.
        k = int(name.rsplit("_", 1)[-1])
        x, w_dag, w_mec = load_causcale_nl(k)
        return x, w_mec
    raise ValueError(f"unknown dataset: {name}")


def load_overrides(items) -> dict:
    """Merge the tuning result with the settings passed on the command line.

    Values from configs/tuned.json are the defaults of the formal runs. A
    command line setting wins when the same field is given twice, so an
    ablation can still turn one component off without editing the file.
    """
    values = {}
    if os.path.exists(TUNED_FILE):
        with open(TUNED_FILE, encoding="utf-8") as f:
            values.update(json.load(f))
    for item in items:
        key, value = item.split("=", 1)
        values[key] = value
    return values


def main() -> None:
    dataset = sys.argv[1]
    seed = int(sys.argv[2])
    out_path = sys.argv[3]

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    overrides = load_overrides(sys.argv[4:])

    x, truth = load_dataset(dataset)

    cfg = BCNConfig(seed=seed)
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown config field: {key}")
        original = getattr(cfg, key)
        if isinstance(original, bool):
            setattr(cfg, key, bool(float(value)))
        else:
            setattr(cfg, key, type(original)(value))

    start = time.time()
    model = train(x, cfg)
    runtime = time.time() - start

    metrics = evaluate(model.graph, truth)
    from utils.metrics import error_breakdown
    breakdown = error_breakdown(model.graph, truth)
    result = {
        "dataset": dataset,
        "seed": seed,
        "runtime": runtime,
        "n_edges_est": metrics["n_edges_est"],
        "n_edges_true": metrics["n_edges_true"],
        "shd": metrics["shd"],
        "shd_skel": metrics["shd_skel"],
        "dir_err": metrics["dir_err"],
        "prec": metrics["prec"],
        "rec": metrics["rec"],
        "f1": metrics["f1"],
        **breakdown,
        "stage_times": dict(model.stage_times),
        "config": {k: v for k, v in vars(cfg).items()},
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"BCN [{dataset}] seed={seed} SHD={metrics['shd']:.0f} "
          f"F1={metrics['f1']:.4f} {runtime:.1f}s")


if __name__ == "__main__":
    main()
