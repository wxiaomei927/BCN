r"""Local mechanism independence constraint for BCN v2: Eq.(12)-(13).

Provides both:
  1. `exact_pairwise_gated_hsic`: vectorized single-BLAS Song et al. (2012)
     unbiased Gaussian-kernel HSIC_u across all (X_i, eps_j) pairs gated by
     tanh(W_{ij}^2) for Stage 2 continuous joint learning:

         L_local(W; theta) = (1/d) sum_{j=1}^d sum_{i != j} tanh(W_{ij}^2) HSIC_u(eps_j, X_i)

     Unlike unweighted joint-parent HSIC, W_{ij}^2 never cancels for single-parent
     nodes and provides a direct, strictly positive per-edge gradient pushing
     reversed edges W_{Y->X} -> 0 while E[HSIC_u] = 0 on true ANM edges.
  2. `unbiased_hsic_1d_vec`: fast single-node Song et al. (2012) unbiased
     HSIC_u(eps_j, X_{Pa(j)}) used during Stage 3 two-endpoint orientation swaps.
  3. Reference biased/unbiased per-node helpers retained for unit tests.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def median_bandwidth(x: torch.Tensor) -> torch.Tensor:
    """Median heuristic squared bandwidth for a Gaussian kernel."""
    sq = torch.cdist(x, x) ** 2
    n = x.shape[0]
    if n < 2:
        return torch.ones((), dtype=x.dtype, device=x.device)
    iu = torch.triu_indices(n, n, offset=1, device=x.device)
    vals = sq[iu[0], iu[1]]
    med = vals.median()
    if float(med) <= 1e-12:
        med = vals.mean()
    return med.clamp_min(1e-12)


def gaussian_kernel(x: torch.Tensor, bandwidth_sq: torch.Tensor) -> torch.Tensor:
    """Gaussian kernel matrix with the given squared bandwidth."""
    sq = torch.cdist(x, x) ** 2
    return torch.exp(-sq / (2.0 * bandwidth_sq))


def hsic_statistic(
    resid: torch.Tensor,
    parents: torch.Tensor,
    bandwidth: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Biased HSIC reference statistic tr(K H L H) / (m-1)^2."""
    m = resid.shape[0]
    if m < 2 or parents.shape[1] == 0:
        return torch.zeros((), dtype=resid.dtype, device=resid.device)
    if bandwidth is None:
        joint = torch.cat([resid.unsqueeze(1), parents], dim=1)
        bandwidth = median_bandwidth(joint)
    k = gaussian_kernel(resid.unsqueeze(1), bandwidth)
    l = gaussian_kernel(parents, bandwidth)
    kl = (k * l).sum()
    u = k.sum(dim=1)
    s = l.sum(dim=1)
    trace = kl - 2.0 * (u * s).sum() / m + u.sum() * s.sum() / (m * m)
    return trace / (m - 1) ** 2


def local_independence(
    x: torch.Tensor,
    graph: torch.Tensor,
    residuals: torch.Tensor,
    bandwidth: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mean over nodes of local HSIC between residual and parents."""
    d = x.shape[1]
    if bandwidth is None:
        bandwidth = median_bandwidth(x)
    total = torch.zeros((), dtype=x.dtype, device=x.device)
    for j in range(d):
        parents = torch.nonzero(graph[:, j] > 0, as_tuple=False).flatten()
        if parents.numel() == 0:
            continue
        total = total + hsic_statistic(residuals[:, j], x[:, parents], bandwidth)
    return total / d


def pairwise_sq_1d(x: torch.Tensor) -> torch.Tensor:
    """Precompute 1D pairwise squared distances for every variable, shape (d, m, m)."""
    xt = x.t()
    diff = xt.unsqueeze(2) - xt.unsqueeze(1)
    return diff * diff


def exact_pairwise_hsic_matrix(
    x: torch.Tensor,
    residuals: torch.Tensor,
    m_hsic: int = 128,
) -> torch.Tensor:
    """Exact Song et al. (2012) unbiased pairwise HSIC_u matrix H[i, j] = HSIC_u(X_i, eps_j).

    Computed for all d x d pairs simultaneously in one BLAS matrix multiplication
    with O(m) variance-scaled bandwidths:
      - bw_x[i] = 2 * Var(X_i)
      - bw_r[j] = 2 * Var(eps_j) (detached)
    """
    m_full, d = x.shape
    if m_full > m_hsic:
        x_s = x[:m_hsic]
        r_s = residuals[:m_hsic]
        m = m_hsic
    else:
        x_s = x
        r_s = residuals
        m = m_full
    if m < 4:
        return torch.zeros((d, d), dtype=x.dtype, device=x.device)

    eye = torch.eye(m, dtype=x.dtype, device=x.device).unsqueeze(0)

    with torch.no_grad():
        xt = x_s.t()
        sq_x = (xt.unsqueeze(2) - xt.unsqueeze(1)) ** 2
        bw_x = (2.0 * xt.var(dim=1, unbiased=False)).clamp_min(1e-6).view(d, 1, 1)
        lt = torch.exp(-sq_x / (2.0 * bw_x)) - eye
        lt_flat = lt.reshape(d, m * m)
        s_row = lt.sum(dim=2)
        s_tot = s_row.sum(dim=1)

    rt = r_s.t()
    sq_r = (rt.unsqueeze(2) - rt.unsqueeze(1)) ** 2
    bw_r = (2.0 * rt.detach().var(dim=1, unbiased=False)).clamp_min(1e-6).view(d, 1, 1)
    kt = torch.exp(-sq_r / (2.0 * bw_r)) - eye
    kt_flat = kt.reshape(d, m * m)
    u_row = kt.sum(dim=2)
    u_tot = u_row.sum(dim=1)

    kl_mat = lt_flat @ kt_flat.t()
    us_mat = s_row @ u_row.t()
    tot_mat = s_tot.unsqueeze(1) * u_tot.unsqueeze(0)
    return (
        kl_mat
        + tot_mat / float((m - 1) * (m - 2))
        - 2.0 * us_mat / float(m - 2)
    ) / float(m * (m - 3))


def exact_pairwise_gated_hsic(
    x: torch.Tensor,
    w_adj: torch.Tensor,
    residuals: torch.Tensor,
    m_hsic: int = 128,
) -> torch.Tensor:
    """Eq.(12)-(13) edge-gated unbiased local mechanism independence penalty.

        L_local(W; theta) = (1/d) sum_{i,j} tanh(W_{ij}^2) * HSIC_u(X_i, eps_j)

    Smoothly differentiable in both W and residuals, bounded gate in [0, 1),
    zero extra hyperparameters, E[L_local] = 0 under the true ANM DAG.
    """
    d = x.shape[1]
    h_mat = exact_pairwise_hsic_matrix(x, residuals, m_hsic=m_hsic)
    gate = torch.tanh(w_adj * w_adj)
    return (gate * h_mat).sum() / float(d)


def unbiased_hsic_1d_vec(resid: np.ndarray, parents_x: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC_u(eps_j, X_{Pa(j)}) with O(m) variance bandwidths."""
    m = resid.shape[0]
    if m < 4 or parents_x.shape[1] == 0:
        return 0.0
    r = torch.as_tensor(resid, dtype=torch.float32)
    p = torch.as_tensor(parents_x, dtype=torch.float32)
    sq_r = (r.unsqueeze(1) - r.unsqueeze(0)) ** 2
    bw_r = (2.0 * r.var(unbiased=False)).clamp_min(1e-6)
    sq_p = torch.cdist(p, p) ** 2
    bw_p = (2.0 * p.var(dim=0, unbiased=False).sum()).clamp_min(1e-6)
    eye = torch.eye(m, dtype=torch.float32)
    kt = torch.exp(-sq_r / (2.0 * bw_r)) - eye
    lt = torch.exp(-sq_p / (2.0 * bw_p)) - eye
    kl = (kt * lt).sum()
    u = kt.sum(dim=1)
    s = lt.sum(dim=1)
    val = (
        kl
        + (u.sum() * s.sum()) / float((m - 1) * (m - 2))
        - 2.0 * (u * s).sum() / float(m - 2)
    ) / float(m * (m - 3))
    return float(val.item())
