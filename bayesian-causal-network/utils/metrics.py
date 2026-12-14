"""Evaluation metrics for the causal discovery experiments.

The definitions follow the common practice of the causal discovery literature:
the structural Hamming distance counts the edge insertions, deletions and
reversals needed to turn the estimate into the truth, and the precision, recall
and F1 score are computed on the skeleton.

The direction error counts the edges whose orientation disagrees with the truth.
Edges that are undirected in the truth are not counted, because the observational
data cannot decide their orientation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def to_skeleton(a: np.ndarray) -> np.ndarray:
    """Skeleton of an adjacency matrix, ignoring orientations."""
    s = (np.asarray(a) != 0).astype(int)
    return ((s + s.T) > 0).astype(int)


def directed_edges(a: np.ndarray) -> set:
    """Set of directed edges of an adjacency matrix, one-sided entries only."""
    a = np.asarray(a)
    out = set()
    for i in range(a.shape[0]):
        for j in range(i + 1, a.shape[1]):
            if a[i, j] > 0 and a[j, i] <= 0:
                out.add((i, j))
            elif a[j, i] > 0 and a[i, j] <= 0:
                out.add((j, i))
    return out


def undirected_edges(a: np.ndarray) -> set:
    """Set of edges that are undirected, that is present on both sides."""
    a = np.asarray(a)
    out = set()
    for i in range(a.shape[0]):
        for j in range(i + 1, a.shape[1]):
            if a[i, j] > 0 and a[j, i] > 0:
                out.add((i, j))
    return out


def shd_and_prf(est: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Structural Hamming distance and the skeleton level precision, recall and F1.

    Args:
        est: estimated adjacency matrix.
        truth: true adjacency matrix.

    Returns:
        dict with shd, shd_skel, dir_err, prec, rec, f1, n_edges_est and n_edges_true.
    """
    est = np.asarray(est)
    truth = np.asarray(truth)

    se = to_skeleton(est)
    st = to_skeleton(truth)
    shd_skel = int((se != st).sum() // 2)

    true_dir = directed_edges(truth)
    est_dir = directed_edges(est)
    dir_err = len(true_dir - est_dir)

    tp = int((se & st).sum() // 2)
    n_est = int(se.sum() // 2)
    n_true = int(st.sum() // 2)

    prec = tp / n_est if n_est else 0.0
    rec = tp / n_true if n_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        "shd": shd_skel + dir_err,
        "shd_skel": float(shd_skel),
        "dir_err": float(dir_err),
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "n_edges_est": float(n_est),
        "n_edges_true": float(n_true),
    }


def _side(a: np.ndarray, i: int, j: int):
    """Direction of the pair (i, j) in the matrix a, or None when undirected."""
    if a[i, j] > 0 and a[j, i] <= 0:
        return (i, j)
    if a[j, i] > 0 and a[i, j] <= 0:
        return (j, i)
    return None


def error_breakdown(est: np.ndarray, truth: np.ndarray) -> Dict[str, int]:
    """Split the structural error into missing edges, extra edges and reversals.

    This is the granularity the loss analysis of Eq.14 talks about: the
    likelihood term guards against missing edges, the sparsity term against extra
    edges and the local independence term against reversed edges.

    A reversal is only counted on an edge that both matrices contain and that
    the truth orients, since the observational data cannot decide the
    orientation of an edge the equivalence class leaves undirected.

    Args:
        est: estimated adjacency matrix.
        truth: true adjacency matrix, a DAG or an equivalence class.

    Returns:
        dict with the number of missing edges, extra edges, reversed edges and
        the true directed edges the estimate does not reproduce.
    """
    est = np.asarray(est)
    truth = np.asarray(truth)
    n = est.shape[0]

    se = to_skeleton(est)
    st = to_skeleton(truth)

    missing = int(((st > 0) & (se == 0)).sum() // 2)
    extra = int(((se > 0) & (st == 0)).sum() // 2)

    reversed_edges = 0
    lost_directed = 0
    for i in range(n):
        for j in range(i + 1, n):
            if not (se[i, j] and st[i, j]):
                continue
            true_dir = _side(truth, i, j)
            if true_dir is None:
                continue
            est_dir = _side(est, i, j)
            if est_dir is None:
                lost_directed += 1
            elif est_dir != true_dir:
                reversed_edges += 1

    return {"missing": missing, "extra": extra,
            "reversed": reversed_edges, "lost_directed": lost_directed}


def summarize(values: List[float]) -> Tuple[float, float]:
    """Mean and standard deviation of a list of values."""
    if not values:
        return float("nan"), float("nan")
    arr = np.asarray(values, dtype=float)
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))
