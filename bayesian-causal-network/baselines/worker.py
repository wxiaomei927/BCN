"""Run one baseline method on one data set and write the metrics to a json file.

The file is invoked by the batch scheduler with the interpreter of the method's
own environment, because the five methods need different packages. The data set
is read from disk as a plain NumPy archive, so this file only needs NumPy plus
the packages of the method it runs.

Usage:
    python worker.py <data_dir> <method> <out_json> [seed]

The seed selects the run. It is set on the global random generators before the
method starts, so a method that draws from them picks it up. A method that
takes a seed argument of its own gets it passed explicitly. Methods that draw
no random numbers return the same graph on every run; those are run once.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.evaluate import shd_and_prf
from utils.evaluate_pag import skeleton_prf


def set_seed(seed: int) -> None:
    """Seed the global random generators."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def main() -> None:
    data_dir, method, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    x = np.load(os.path.join(data_dir, "X.npy"))
    truth = np.load(os.path.join(data_dir, "W_truth.npy"))

    from baselines.runners import RUNNERS

    set_seed(seed)

    start = time.time()
    est = RUNNERS[method](x, seed=seed)
    runtime = time.time() - start

    est = np.asarray(est)
    # The estimated graph is kept so that the probability metrics of the
    # probability section can be computed later, with the same CPD fitter for
    # every method.
    graph_file = os.path.splitext(out_path)[0] + "_graph.npy"
    np.save(graph_file, est.astype(np.int8))
    if not os.path.exists(graph_file):
        raise RuntimeError(f"the estimated graph was not written to {graph_file}")

    if method == "dicola":
        metrics = skeleton_prf(est, truth)
    else:
        metrics = shd_and_prf(est, truth)
        from utils.metrics import error_breakdown
        metrics.update(error_breakdown(est, truth))

    result = {
        "data_dir": data_dir,
        "method": method,
        "seed": seed,
        "runtime": runtime,
        "n_nodes": int(x.shape[1]),
        "n_rows": int(x.shape[0]),
        **{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
           for k, v in metrics.items()},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"{method} [{os.path.basename(data_dir)}] seed={seed} {runtime:.1f}s "
          f"shd={metrics.get('shd', float('nan'))} f1={metrics['f1']}")


if __name__ == "__main__":
    main()
