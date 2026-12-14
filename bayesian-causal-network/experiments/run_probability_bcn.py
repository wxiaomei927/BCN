"""Generate the BCN-specific rows of the probability and intervention tables.

The shared fitter handles the five baselines in run_probability.py. Three rows
need parameters that the shared fitter cannot produce on its own: the BCN
parameters learned jointly with the structure, the same structure fitted
afterwards for the two-stage comparison, and the ground-truth graph fitted as
a reference. This script writes those three results, plus the intervention
results of the ground-truth graph and of the BCN graph.

The BCN model is trained on the first 80 percent of ECOLI70 and evaluated on
the remaining 20 percent, the same split the shared fitter uses, so that the
negative log likelihood is measured on held-out samples for every method.

Usage:
    python run_probability_bcn.py [key=value ...]

    key=value: overrides for the BCN training config, for example steps=800.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bcn.cpd import evaluate_probability
from bcn.intervene import evaluate_intervention
from bcn.train import BCNConfig, train
from datasets.ecoli70 import load_ecoli70
from experiments._worker_bcn import load_overrides

OUT_DIR = os.path.join(ROOT, "results", "probability")
DATASET = "ecoli70"


def write(name: str, record: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"  wrote {name}", flush=True)


def build_config(items) -> BCNConfig:
    overrides = load_overrides(items)
    cfg = BCNConfig(seed=1)
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown config field: {key}")
        original = getattr(cfg, key)
        if isinstance(original, bool):
            setattr(cfg, key, bool(float(value)))
        else:
            setattr(cfg, key, type(original)(value))
    return cfg


def main() -> None:
    x, w_dag, w_mec, true_model = load_ecoli70(seed=1)
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]
    cfg = build_config(sys.argv[1:])
    print(f"BCN config: steps={cfg.steps} seed={cfg.seed}", flush=True)

    torch.set_num_threads(1)
    model = train(x_fit, cfg)
    graph = model.graph
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "bcn_graph.npy"), graph.astype(np.int8))

    print("BCN joint parameters", flush=True)
    joint = evaluate_probability(x_fit, graph, x_test, anm=model.anm,
                                 torch_threads=1)
    write(f"{DATASET}_bcn_joint.json", joint)

    print("BCN structure fitted afterwards", flush=True)
    post = evaluate_probability(x_fit, graph, x_test, steps=600, seed=1,
                                torch_threads=1)
    write(f"{DATASET}_bcn_postfit.json", post)

    print("ground-truth graph fitted afterwards", flush=True)
    truth = evaluate_probability(x_fit, w_mec, x_test, steps=600, seed=1,
                                 torch_threads=1)
    write(f"{DATASET}_truth_graph.json", truth)

    print("intervention: ground-truth graph", flush=True)
    rec = evaluate_intervention(x, w_mec, true_model, fit_kwargs={
        "steps": 600, "seed": 1, "torch_threads": 1})
    write(f"intervene_{DATASET}_truth.json", rec)

    print("intervention: BCN graph", flush=True)
    rec = evaluate_intervention(x, graph, true_model, fit_kwargs={
        "steps": 600, "seed": 1, "torch_threads": 1})
    write(f"intervene_{DATASET}_bcn.json", rec)


if __name__ == "__main__":
    main()
