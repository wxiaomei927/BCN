r"""Continuous M-matrix log-det acyclicity and strict DAG extraction for BCN v2: Eq.(4)-(6).

Replaces discrete Plackett-Luce Monte-Carlo sampling with a smooth, exact
M-matrix log-determinant acyclicity barrier (Bello et al., NeurIPS 2022)
restricted to the Stage-1 sparse candidate support C:

    h_s(W) = -log det(s I - W o W) + d log s,    W in W_s = {W >= 0 : rho(W o W) < s}

Properties (Theorem 1):
  1. h_s(W) >= 0 on W_s, and h_s(W) = 0 if and only if W represents a DAG.
  2. Smooth closed-form gradient: grad_W h_s(W) = 2 W o (s I - W o W)^{-T}.
  3. Greedy descending-weight extraction with reachability check guarantees
     a strictly acyclic binary DAG G_0 for every threshold thr > 0.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch


def dagma_logdet_h(w_adj: torch.Tensor, s: float = 1.0) -> Tuple[torch.Tensor, bool]:
    """Evaluate h_s(W) = -log det(s I - W o W) + d log s and M-matrix domain flag.

    Args:
        w_adj: non-negative weighted adjacency matrix of shape (d, d).
        s: spectral radius upper bound (s > 0).

    Returns:
        (h_val, in_domain): scalar tensor h_s(W) and boolean indicating whether
        s I - W o W has strictly positive determinant (remains in M-matrix domain).
    """
    d = w_adj.shape[0]
    eye = torch.eye(d, dtype=w_adj.dtype, device=w_adj.device)
    m_mat = s * eye - (w_adj * w_adj)
    sign, logabsdet = torch.linalg.slogdet(m_mat)
    if float(sign.item()) <= 0.0:
        return torch.tensor(float("nan"), dtype=w_adj.dtype, device=w_adj.device), False
    return -logabsdet + d * math.log(s), True


def dagma_logdet_grad_analytic(w_adj: torch.Tensor, s: float = 1.0) -> torch.Tensor:
    """Closed-form gradient grad_W h_s(W) = 2 W o (s I - W o W)^{-T}."""
    d = w_adj.shape[0]
    eye = torch.eye(d, dtype=w_adj.dtype, device=w_adj.device)
    m_mat = s * eye - (w_adj * w_adj)
    inv_t = torch.linalg.inv(m_mat).t()
    return 2.0 * w_adj * inv_t


def has_directed_path(g: np.ndarray, src: int, dst: int) -> bool:
    """Return True iff there exists a directed path src -> ... -> dst in g."""
    seen = {src}
    stack = [src]
    while stack:
        cur = stack.pop()
        for nxt in np.nonzero(g[cur] > 0)[0]:
            nxt_i = int(nxt)
            if nxt_i == dst:
                return True
            if nxt_i not in seen:
                seen.add(nxt_i)
                stack.append(nxt_i)
    return False


def is_acyclic(g: np.ndarray) -> bool:
    """Verify strict acyclicity via Kahn's topological sort."""
    arr = (np.asarray(g) > 0).astype(int)
    d = arr.shape[0]
    if np.any(np.diag(arr) > 0):
        return False
    in_deg = arr.sum(axis=0).astype(int)
    ready = [i for i in range(d) if in_deg[i] == 0]
    visited = 0
    while ready:
        u = ready.pop()
        visited += 1
        for v in np.nonzero(arr[u] > 0)[0]:
            vi = int(v)
            in_deg[vi] -= 1
            if in_deg[vi] == 0:
                ready.append(vi)
    return visited == d


def extract_strict_dag(w_mat: np.ndarray, thr: float = 0.07) -> np.ndarray:
    """Extract a strictly acyclic binary DAG G_0 from continuous weights W.

    Candidate edges (i, j) with W[i, j] > thr are inserted in descending order
    of W[i, j], skipping any edge that would close a directed cycle. By
    induction every returned matrix is guaranteed strictly acyclic (Theorem 1).
    """
    w_np = np.asarray(w_mat, dtype=np.float64)
    d = w_np.shape[0]
    g = np.zeros((d, d), dtype=np.float64)
    pairs = [
        (float(w_np[i, j]), i, j)
        for i in range(d)
        for j in range(d)
        if i != j and w_np[i, j] > thr
    ]
    pairs.sort(reverse=True)
    for _, i, j in pairs:
        if not has_directed_path(g, j, i):
            g[i, j] = 1.0
    return g
