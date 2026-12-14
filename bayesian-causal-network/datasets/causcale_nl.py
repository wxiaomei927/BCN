"""CauScale data sets generated with the non-linear mechanism.

The official generator writes one archive per graph into a folder named after
the settings. This module loads those archives, standardises the observations
and derives the Markov equivalence class that serves as the ground truth.

The linear group produced by the official script is loaded through the
delivered data set package, this module covers the non-linear group.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT, REPOS_ROOT

ROOT = PROJECT_ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets.ecoli70 import dag_to_mec



DEFAULT_DIR = os.path.join(REPOS_ROOT, "mywork", "causcale", "data_pnl")


def find_folder(root: str = DEFAULT_DIR) -> str:
    """Locate the output folder of the non-linear group."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"{root} does not exist; run scripts/gen_causcale_pnl.py first")
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and any(f.startswith("DAG") for f in os.listdir(path)):
            return path
    raise FileNotFoundError(f"no graph archive found under {root}")


def load_causcale_nl(graph: int = 1, root: str = DEFAULT_DIR,
                     standardize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, W_dag, W_mec) for one graph of the non-linear group."""
    folder = find_folder(root)
    dag = np.load(os.path.join(folder, f"DAG{graph}.npy"))
    data = np.load(os.path.join(folder, f"data{graph}.npy"))

    dag = np.asarray(dag, dtype=int)
    data = np.asarray(data, dtype=np.float64)

    if standardize:
        data = (data - data.mean(axis=0)) / data.std(axis=0)

    mec = dag_to_mec(dag)
    return data, dag, mec


if __name__ == "__main__":
    x, w, m = load_causcale_nl(1)
    print(f"X {x.shape}, DAG edges {int(w.sum())}")
    und = 0
    direc = 0
    for i in range(w.shape[0]):
        for j in range(i + 1, w.shape[0]):
            a, b = abs(m[i, j]), abs(m[j, i])
            if a and b:
                und += 1
            elif a or b:
                direc += 1
    print(f"MEC skeleton {direc + und}, directed {direc}, undirected {und}")
    print(f"value range {x.min():.3f} .. {x.max():.3f}")
