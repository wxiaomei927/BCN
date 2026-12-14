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

    for node in order:
        if node in targets:
            x[:, node] = float(targets[node])
            continue
        mean = anm.mlp.forward_node(x, graph_t, node)
        resid = torch.randn(n_samples, dtype=torch.float64, generator=gen)
        x[:, node] = mean + _gmm_sample(anm.gmm, node, resid)

    return x.numpy()


def _gmm_sample(gmm, node: int, unit: torch.Tensor) -> torch.Tensor:
    """Draw one noise sample per row from the GMM of a node.

    A component is chosen from the mixture weights and the value is perturbed by
    a standard normal scaled by that component's standard deviation.
    """
    w = gmm.weights()[node]
    sigma = gmm.scales()[node]
    mu = gmm.means()[node]

    probs = w.detach().numpy()
    probs = probs / probs.sum()
    pick = np.random.choice(len(probs), size=unit.shape[0], p=probs)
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


def _mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 20) -> float:
    """Mutual information between two continuous variables from a histogram estimate."""
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    edges_a = np.linspace(-3.0, 3.0, bins + 1)
    edges_b = np.linspace(-3.0, 3.0, bins + 1)
    ha, _ = np.histogram(a, bins=edges_a)
    hb, _ = np.histogram(b, bins=edges_b)
    ha = ha.astype(float)
    hb = hb.astype(float)
    joint, _, _ = np.histogram2d(a, b, bins=[edges_a, edges_b])

    n = a.shape[0]
    pa = ha / n
    pb = hb / n
    pij = joint / n

    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            if pij[i, j] > 0 and pa[i] > 0 and pb[j] > 0:
                mi += pij[i, j] * np.log(pij[i, j] / (pa[i] * pb[j]))
    return float(mi)
