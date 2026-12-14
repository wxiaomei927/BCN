"""Load the three data sets of the comparison experiments.

The evaluation functions live in ``utils/evaluate.py`` and ``utils/evaluate_pag.py``.
They are the same code the baseline methods were scored with in the earlier
delivery, so BCN and the baselines are compared by exactly the same yardstick.

The data sets themselves are read from the ``data/`` directory, which already
holds the generated observations and the ground truth of every data set.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.evaluate import shd_and_prf  # noqa: E402
from utils.evaluate_pag import skeleton_prf  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data")


def _load_set(name: str):
    """Read one data set directory: observations, true DAG and true equivalence class."""
    folder = os.path.join(DATA_ROOT, name)
    x = np.load(os.path.join(folder, "X.npy"))
    w_dag = np.load(os.path.join(folder, "W_dag.npy"))
    w_mec = np.load(os.path.join(folder, "W_truth.npy"))
    return x, w_dag, w_mec


def load_light_tunnel(n_rows: int = 3000, seed: int = 0):
    """Load the Light Tunnel observations together with the true equivalence class.

    The observations were sampled from the reference experiment of the causal
    chamber and standardised when the data set was generated, so the file in
    ``data/`` is read as it is.
    """
    x, w_dag, w_mec = _load_set("light_tunnel")
    if n_rows and x.shape[0] > n_rows:
        x = x[:n_rows]
    return x, w_dag, w_mec


def load_causcale(graph: int = 1):
    """Load one CauScale data set together with its true graph and equivalence class."""
    x, w_dag, w_mec = _load_set(f"causcale_{graph}")
    return x, w_dag, w_mec


def load_causcale_nl(graph: int = 1):
    """Load one CauScale data set of the non-linear group."""
    x, w_dag, w_mec = _load_set(f"causcale_nl_{graph}")
    return x, w_dag, w_mec


def load_ecoli70(n_rows: int = 1000, seed: int = 1, noise: str = "uniform"):
    """Load the ECOLI70 data set with non-linear non-Gaussian mechanisms."""
    from datasets.ecoli70 import load_ecoli70 as _load
    return _load(n_rows=n_rows, seed=seed, noise=noise)


def evaluate(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Score an estimated adjacency against the truth."""
    return shd_and_prf(est, truth)


def evaluate_pag(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Score an estimated partial ancestral graph, skeleton metrics only."""
    return skeleton_prf(est, truth)
