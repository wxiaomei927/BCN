"""Local mechanism independence constraint for BCN: Eq.12 penalty, Eq.13 HSIC statistic.

For every node the residual of that node is tested against the parent variables
only, so the penalty measures whether the residual still carries information about
its own parents. A wrong orientation makes the residual depend on the parent, and
the penalty then pushes that orientation away.

The Gaussian kernel uses the median heuristic bandwidth. The statistic is the
biased HSIC normalisation tr(K H L H) / (m-1)^2 with H the centring matrix, and
the cost is O(d m^2) because only d local kernels are formed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def median_bandwidth(x: torch.Tensor) -> torch.Tensor:
    """Median heuristic bandwidth for the Gaussian kernel.

    Uses the median of the pairwise distances, which is the standard choice when
    the data scale is unknown.
    """
    sq = torch.cdist(x, x) ** 2
    n = x.shape[0]
    if n < 2:
        return torch.ones((), dtype=x.dtype, device=x.device)
    iu = torch.triu_indices(n, n, offset=1)
    vals = sq[iu[0], iu[1]]
    med = vals.median()
    # Fall back to the mean when many pairs coincide (e.g. duplicated rows).
    if float(med) <= 1e-12:
        med = vals.mean()
    return med.clamp_min(1e-12)


def gaussian_kernel(x: torch.Tensor, bandwidth_sq: torch.Tensor) -> torch.Tensor:
    """Gaussian kernel matrix with the given squared bandwidth."""
    sq = torch.cdist(x, x) ** 2
    return torch.exp(-sq / (2.0 * bandwidth_sq))


def hsic_statistic(resid: torch.Tensor, parents: torch.Tensor,
                   bandwidth: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq.13: HSIC(E_j, D_Pa(j)) = tr(K H L H) / (m-1)^2.

    The trace is expanded analytically instead of forming the four m x m
    products. With H = I - 11^T/m and symmetric K and L,

        tr(K H L H) = <K, L> - 2 u^T s / m + (sum u)(sum s) / m^2,

    where u = K 1 and s = L 1. The expansion is exact, and it turns the cost
    from O(m^3) into O(m^2), which matters because the penalty is evaluated for
    every node of every sampled graph in every training round.

    Args:
        resid: residual vector of shape (m,).
        parents: parent observations of shape (m, p).
        bandwidth: optional shared squared bandwidth, computed from the
            concatenated variables when omitted.

    Returns:
        scalar HSIC value.
    """
    m = resid.shape[0]
    if m < 2:
        return torch.zeros((), dtype=resid.dtype, device=resid.device)

    if parents.shape[1] == 0:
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
    """Eq.12: mean over nodes of the local HSIC between residual and parents.

    Args:
        x: observations of shape (m, d).
        graph: adjacency of shape (d, d) with graph[i, j] = 1 meaning i -> j.
        residuals: residuals of Eq.8 with shape (m, d).
        bandwidth: shared squared bandwidth for the kernels; the median heuristic
            is applied once per call so that the bandwidth stays fixed during a
            training round.

    Returns:
        scalar penalty.
    """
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
    # x: (m, d) -> xt: (d, m)
    xt = x.t()
    diff = xt.unsqueeze(2) - xt.unsqueeze(1)
    return diff * diff


def _median_from_sq(sq: torch.Tensor) -> torch.Tensor:
    """Detached median heuristic squared bandwidth from a pairwise squared-distance matrix."""
    m = sq.shape[0]
    if m < 2:
        return torch.ones((), dtype=sq.dtype, device=sq.device)
    iu = torch.triu_indices(m, m, offset=1, device=sq.device)
    vals = sq.detach()[iu[0], iu[1]]
    med = vals.median()
    if float(med) <= 1e-12:
        med = vals.mean()
    return med.clamp_min(1e-12)


def local_independence_per_node(
    x: torch.Tensor,
    graph: torch.Tensor,
    residuals: torch.Tensor,
    sq_x: Optional[torch.Tensor] = None,
    unbiased: bool = True,
) -> torch.Tensor:
    """Per-node local HSIC with per-space variance-scaled bandwidths, shape (d,).

    Uses a 1D bandwidth 2*Var(eps_j) for each node's residual and a |Pa(j)|-D
    bandwidth sum_{i in Pa(j)} 2*Var(X_i) for its parents, which equals the
    expected squared pairwise distance in O(m) without O(m^2 log m) sorting and
    never collapses as global dimension d grows.

    When unbiased=True, uses the Song et al. (2012) unbiased HSIC estimator so
    that E[HSIC_u(eps_j, X_Pa(j))] = 0 under independence and true parents incur
    zero finite-sample bias penalty.
    """
    m, d = x.shape
    out = torch.zeros(d, dtype=x.dtype, device=x.device)
    if m < 4:
        return out
    if sq_x is None:
        sq_x = pairwise_sq_1d(x)

    var_x = (2.0 * x.detach().var(dim=0, unbiased=False)).clamp_min(1e-6)
    eye = torch.eye(m, dtype=x.dtype, device=x.device) if unbiased else None
    denom_biased = float((m - 1) ** 2)
    denom_u = float(m * (m - 3))
    c_u1 = 1.0 / float((m - 1) * (m - 2))
    c_u2 = 2.0 / float(m - 2)

    for j in range(d):
        parents = torch.nonzero(graph[:, j] > 0, as_tuple=False).flatten()
        if parents.numel() == 0:
            continue
        rj = residuals[:, j]
        sq_r = (rj.unsqueeze(1) - rj.unsqueeze(0)) ** 2
        bw_r = (2.0 * rj.detach().var(unbiased=False)).clamp_min(1e-6)
        sq_p = sq_x[parents].sum(dim=0)
        bw_p = var_x[parents].sum().clamp_min(1e-6)

        k = torch.exp(-sq_r / (2.0 * bw_r))
        l = torch.exp(-sq_p / (2.0 * bw_p))
        if unbiased:
            kt = k - eye
            lt = l - eye
            kl = (kt * lt).sum()
            u = kt.sum(dim=1)
            s = lt.sum(dim=1)
            out[j] = (kl + c_u1 * u.sum() * s.sum() - c_u2 * (u * s).sum()) / denom_u
        else:
            kl = (k * l).sum()
            u = k.sum(dim=1)
            s = l.sum(dim=1)
            trace = kl - 2.0 * (u * s).sum() / m + u.sum() * s.sum() / (m * m)
            out[j] = trace / denom_biased
    return out
