"""Model container and interventional inference for BCN: Eq.20 graph extraction, Eq.21 do-intervention.

The learned model is the pair M* = (G*, Theta*). The graph G* is extracted from the
converged structure parameters, and the CPD parameters are calibrated on that
fixed graph. Interventional inference truncates the incoming edges of the
intervened node and propagates the remaining nodes forward in topological order.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def topological_order(graph: np.ndarray) -> List[int]:
    """Kahn topological order of an adjacency matrix with graph[i, j] = 1 meaning i -> j."""
    d = graph.shape[0]
    in_degree = graph.sum(axis=0).astype(int)
    ready = [i for i in range(d) if in_degree[i] == 0]
    order: List[int] = []
    while ready:
        node = ready.pop()
        order.append(node)
        for j in range(d):
            if graph[node, j] == 1:
                in_degree[j] -= 1
                if in_degree[j] == 0:
                    ready.append(j)
    if len(order) != d:
        raise ValueError("the graph contains a cycle")
    return order


def sample_intervention(
    model,
    targets: Dict[int, float],
    n_samples: int,
    seed: int = 0,
) -> np.ndarray:
    """Sample from the interventional distribution of Eq.21.

    The incoming edges of every intervened node are cut and its value is pinned;
    the remaining nodes are drawn from their calibrated conditional distributions
    in topological order.

    Args:
        model: a BCNModel with a graph and calibrated CPD parameters.
        targets: mapping from node index to the intervened value.
        n_samples: number of samples to draw.
        seed: seed for the noise sampling.

    Returns:
        samples of shape (n_samples, d).
    """
    anm = model.anm
    d = model.graph.shape[0]
    gen = torch.Generator().manual_seed(seed)

    truncated = model.graph.copy()
    for node in targets:
        truncated[:, node] = 0.0

    order = topological_order(truncated)
    x = torch.zeros(n_samples, d, dtype=torch.float64)
    graph_t = torch.as_tensor(truncated, dtype=torch.float64)
    rng = np.random.default_rng(seed)

    for node in order:
        if node in targets:
            x[:, node] = float(targets[node])
            continue
        mean = anm.mlp.forward_node(x, graph_t, node)
        resid = torch.randn(n_samples, dtype=torch.float64, generator=gen)
        x[:, node] = mean + _gmm_sample(anm.gmm, node, resid, rng=rng)

    return x.numpy()


def _gmm_sample(gmm, node: int, unit: torch.Tensor,
                rng: Optional[np.random.Generator] = None) -> torch.Tensor:
    """Draw one noise sample per row from the GMM of a node.

    A component is chosen from the mixture weights and the value is perturbed by
    a standard normal scaled by that component's standard deviation.
    """
    w = gmm.weights()[node]
    sigma = gmm.scales()[node]
    mu = gmm.means()[node]

    probs = w.detach().numpy()
    probs = probs / probs.sum()
    if rng is None:
        pick = np.random.choice(len(probs), size=unit.shape[0], p=probs)
    else:
        pick = rng.choice(len(probs), size=unit.shape[0], p=probs)
    comp = torch.as_tensor(pick, dtype=torch.long)
    return mu[comp] + sigma[comp] * unit


def interventional_moments(
    model,
    targets: Dict[int, float],
    n_samples: int = 20000,
    seed: int = 0,
    nodes: Optional[List[int]] = None,
) -> Dict[int, Tuple[float, float]]:
    """Mean and standard deviation of each node under the intervention."""
    samples = sample_intervention(model, targets, n_samples, seed)
    if nodes is None:
        nodes = list(range(model.graph.shape[0]))
    out = {}
    for node in nodes:
        out[node] = (float(samples[:, node].mean()), float(samples[:, node].std()))
    return out


def nll_on_data(model, x: np.ndarray, batch_size: int = 1024) -> float:
    """Mean per-node negative log likelihood of the model on a data set."""
    anm = model.anm
    graph = torch.as_tensor(model.graph, dtype=torch.float64)
    total = 0.0
    count = 0
    for start in range(0, x.shape[0], batch_size):
        batch = torch.as_tensor(x[start:start + batch_size], dtype=torch.float64)
        total += float(anm.nll(batch, graph).sum().item())
        count += batch.shape[0]
    return total / count


def residual_total_correlation(model, x: np.ndarray, max_samples: int = 2000) -> float:
    """Estimate the total correlation of the residuals, the middle term of Eq.11.

    The term is D_KL(p_eps || prod_j p_eps_j), the mutual information between the
    node residuals. It is estimated from the pairwise dependence of the residuals,
    which is what the local penalty acts on.
    """
    anm = model.anm
    graph = torch.as_tensor(model.graph, dtype=torch.float64)
    x_t = torch.as_tensor(x[:max_samples], dtype=torch.float64)
    resid = anm.residuals(x_t, graph).numpy()

    d = resid.shape[1]
    total = 0.0
    for j in range(d):
        for k in range(j + 1, d):
            total += _mutual_information(resid[:, j], resid[:, k])
    return total


def _mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 8) -> float:
    """Miller-Madow bias-corrected mutual information using equal-frequency bins.

    Equal-frequency (quantile) edges include every observation without clipping
    outliers, and computing marginals directly from the joint histogram enforces
    non-negativity. Miller-Madow correction removes the O((B-1)^2 / (2n))
    finite-sample upward bias of naive plug-in histograms.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = a.shape[0]
    if n < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0

    qs = np.linspace(0.0, 1.0, bins + 1)
    edges_a = np.unique(np.quantile(a, qs))
    edges_b = np.unique(np.quantile(b, qs))
    if edges_a.size < 2 or edges_b.size < 2:
        return 0.0
    # Slightly widen endpoints so min/max samples always fall inside the bins.
    edges_a[0] -= 1e-12
    edges_a[-1] += 1e-12
    edges_b[0] -= 1e-12
    edges_b[-1] += 1e-12

    joint, _, _ = np.histogram2d(a, b, bins=[edges_a, edges_b])
    total = float(joint.sum())
    if total <= 0.0:
        return 0.0

    pij = joint / total
    pa = pij.sum(axis=1)
    pb = pij.sum(axis=0)

    nz = pij > 0
    expected = np.outer(pa, pb)
    mi_plugin = float(np.sum(pij[nz] * np.log(pij[nz] / expected[nz])))

    # Miller-Madow bias correction: (K_joint - K_a - K_b + 1) / (2 * N).
    k_joint = int(np.count_nonzero(joint > 0))
    k_a = int(np.count_nonzero(pa > 0))
    k_b = int(np.count_nonzero(pb > 0))
    bias = max(0, k_joint - k_a - k_b + 1) / (2.0 * total)
    return float(max(0.0, mi_plugin - bias))
