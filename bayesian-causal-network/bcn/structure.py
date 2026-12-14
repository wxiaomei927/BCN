"""Continuous acyclic graph parameterisation for BCN: Eq.4-6 Plackett-Luce ordering, Eq.18 edge gradient.

The node topological order pi is drawn from a Plackett-Luce distribution over the
learnable score vector rho, and each candidate edge in the mask C is independently
drawn as Bernoulli(p_ij) with p_ij = sigmoid(beta_ij). The realised adjacency is

    G_ij = C_ij * B_ij * M_ij(pi),   M_ij(pi) = 1[pi_i < pi_j]

so an edge can only point from an earlier rank to a later one. Every sampled graph
is therefore strictly acyclic by construction, with no soft acyclicity penalty.

log q_rho(pi) is evaluated exactly in O(d) by reverse cumulative LogSumExp, which
keeps it differentiable without materialising the permutation matrix.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch


def sample_order(rho: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Draw a permutation from the Plackett-Luce distribution over scores rho.

    Uses Gumbel-Max: perturbing the scores with Gumbel noise and taking the
    argsort yields a sample from the same ordering distribution.

    Returns:
        perm: int64 tensor of shape (d,), perm[k] is the node at position k.
    """
    u = torch.rand(rho.shape, generator=generator, dtype=rho.dtype, device=rho.device)
    # Gumbel(0,1) = -log(-log(U)); -log(U) is positive for U in (0,1).
    gumbel = -torch.log(-torch.log(u.clamp_min(1e-20)))
    return torch.argsort(rho + gumbel, descending=True)


def order_positions(perm: torch.Tensor) -> torch.Tensor:
    """Convert an ordering into a position vector with pi(node) = rank of that node.

    The input may be a tensor or a NumPy array, so that the analysis scripts can
    call it with the arrays that come out of the trained model.
    """
    if not isinstance(perm, torch.Tensor):
        perm = torch.as_tensor(perm)
    pos = torch.empty_like(perm)
    pos[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
    return pos


def direction_mask(perm: torch.Tensor, d: int) -> torch.Tensor:
    """Build M_ij(pi) = 1[pi_i < pi_j], allowing edges only from earlier to later ranks."""
    pos = order_positions(perm)
    return (pos.unsqueeze(1) < pos.unsqueeze(0)).to(torch.float64)


def log_q_rho(rho: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Exact log probability of a permutation under the Plackett-Luce model.

    Eq.4: q_rho(pi) = prod_k exp(rho_vk) / sum_{l>=k} exp(rho_vl).
    Evaluated by reverse cumulative LogSumExp in O(d).
    """
    d = perm.numel()
    scores = rho[perm]
    # The k = d-1 term contributes exp(s) / exp(s) = 1, so it is dropped.
    tail = scores[-1]
    total = torch.zeros((), dtype=rho.dtype, device=rho.device)
    for k in range(d - 2, -1, -1):
        tail = torch.logaddexp(tail, scores[k])
        total = total + scores[k] - tail
    return total


def sample_edges(
    logits: torch.Tensor,
    edges: List[Tuple[int, int]],
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample Bernoulli edge indicators B for the candidate edges.

    Args:
        logits: edge logits beta_ij of shape (n_edges,).
        edges: candidate edge list.
        generator: optional torch generator for reproducibility.

    Returns:
        b: float64 tensor of shape (n_edges,) holding 0/1 samples.
    """
    p = torch.sigmoid(logits)
    u = torch.rand(p.shape, generator=generator, dtype=p.dtype, device=p.device)
    return (u < p).to(p.dtype)


def build_graph(c: np.ndarray, b: torch.Tensor, edges: List[Tuple[int, int]],
                perm: Optional[torch.Tensor] = None) -> np.ndarray:
    """Assemble the sampled adjacency G = C * B * M(pi).

    The direction mask is applied so that an edge can only point from an earlier
    rank to a later one, which is what makes every sampled graph acyclic.
    """
    d = c.shape[0]
    g = np.zeros((d, d), dtype=np.float64)

    if perm is None:
        for k, (i, j) in enumerate(edges):
            if b[k] > 0:
                g[i, j] = 1.0
        return g

    pos = order_positions(perm)
    for k, (i, j) in enumerate(edges):
        if b[k] > 0 and int(pos[i]) < int(pos[j]):
            g[i, j] = 1.0
    return g


def edge_log_prob(logits: torch.Tensor, b: torch.Tensor, edges: List[Tuple[int, int]]) -> torch.Tensor:
    """Log probability of the sampled edge configuration.

    Eq.18: log q(pi, B | C) = log q_rho(pi) + sum_{(i,j) in E_C} [B log p + (1-B) log(1-p)].
    """
    p = torch.sigmoid(logits)
    b_term = b * torch.log(p.clamp_min(1e-12))
    one_minus = (1.0 - b) * torch.log((1.0 - p).clamp_min(1e-12))
    return (b_term + one_minus).sum()


def grad_beta_analytic(b: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Analytic gradient of log q with respect to beta, as stated in Eq.18.

    d log q / d beta_ij = B_ij - p_ij.
    """
    return b - torch.sigmoid(logits)
