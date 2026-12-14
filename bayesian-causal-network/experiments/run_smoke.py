"""Minimal closed loop of BCN, used to check the implementation.

The run trains BCN on ECOLI70, extracts the graph by Eq.20 and scores it
against the truth with the same evaluation code the baselines were scored with.
The reference numbers printed next to the result are the ones the comparison
experiments obtained on the same data, so the run can be judged at a glance.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70

# Reference results of the baseline methods on the same data set.
BASELINES_ECOLI70 = {
    "DiCoLa": 0.8244,
    "SDCD": 0.7972,
    "LGES(Cons)": 0.6667,
    "LGES(Safe)": 0.6667,
    "HybridTopDown": 0.5246,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BCN closed loop on ECOLI70")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--no-screening", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    x, w_dag, w_true, _ = load_ecoli70(seed=args.seed)

    cfg = BCNConfig(steps=args.steps, seed=args.seed)
    if args.no_screening:
        cfg.use_screening = False

    start = time.time()
    model = train(x, cfg, verbose=args.verbose)
    elapsed = time.time() - start

    m = evaluate(model.graph, w_true)
    print(f"seed {args.seed}: F1={m['f1']:.3f}  SHD={m['shd']:.0f}  "
          f"skelSHD={m['shd_skel']:.0f}  dirErr={m['dir_err']:.0f}  "
          f"prec={m['prec']:.3f} rec={m['rec']:.3f}  "
          f"edges={int(m['n_edges_est'])}/{int(m['n_edges_true'])}  "
          f"{elapsed:.1f}s")

    print()
    print("Baseline reference on the same setting (F1):")
    for name, value in BASELINES_ECOLI70.items():
        print(f"  {name:16s} {value:.3f}")


if __name__ == "__main__":
    main()
