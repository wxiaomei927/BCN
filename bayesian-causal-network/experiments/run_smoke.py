"""Minimal closed loop of BCN v2, used to check the implementation.

Trains BCN v2 on ECOLI70 (default seed=2, the independent validation sample) and
scores it against the ground-truth Markov equivalence class.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BCN v2 closed loop on ECOLI70")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--no-screening", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    x, _w_dag, w_true, _ = load_ecoli70(seed=args.seed)

    cfg = BCNConfig(seed=0)
    if args.no_screening:
        cfg.use_screening = False

    start = time.time()
    model = train(x, cfg, verbose=args.verbose)
    elapsed = time.time() - start

    m = evaluate(model.graph, w_true)
    b = error_breakdown(model.graph, w_true)
    print(
        f"ECOLI70(data_seed={args.seed}): F1={m['f1']:.4f}  SHD={m['shd']:.0f}  "
        f"skelSHD={m['shd_skel']:.0f}  dirErr={m['dir_err']:.0f}  "
        f"prec={m['prec']:.4f} rec={m['rec']:.4f}  "
        f"(miss={b['missing']} ex={b['extra']} rev={b['reversed']})  "
        f"edges={int(m['n_edges_est'])}/{int(m['n_edges_true'])}  "
        f"{elapsed:.1f}s  stages={model.stage_times}"
    )


if __name__ == "__main__":
    main()
