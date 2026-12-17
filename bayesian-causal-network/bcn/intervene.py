"""Evaluate how well an estimated structure predicts interventional effects.

The ground truth of an intervention is the distribution of the descendants of
the intervened node under the true mechanism. The estimate uses the same
structure the method reported, with the shared CPD fitter, so the comparison
measures the value of the structure rather than of the parameter estimator.

For every intervened node the average treatment effect on each of its
descendants is compared with the ground truth, and the root mean square error
of those effects is reported.

Usage:
    python intervene.py --dataset ecoli70 --graph results/.../lges_graph.npy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT
import torch

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

from bcn.cpd import cpdag_to_dag, fit_cpd
from utils.metrics import to_skeleton



def true_intervention(true_model, targets: Dict[int, float], n_rows: int,
                      seed: int) -> np.ndarray:
    """Sample the true interventional distribution of the ground truth.

    The data sets differ in how they expose their mechanism, so the caller is
    expected to pass a model whose simulation function is reachable. The
    ECOLI70 data set provides a module level function for that.
    """
    from datasets.ecoli70 import simulate_intervention
    return simulate_intervention(true_model, targets, n_rows=n_rows, seed=seed)


def descendants(graph: np.ndarray, node: int) -> List[int]:
    """Nodes reachable from the given node in the given adjacency."""
    seen = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        for nxt in np.nonzero(graph[cur] > 0)[0]:
            nxt = int(nxt)
            if nxt not in seen and nxt != node:
                seen.add(nxt)
                stack.append(nxt)
    return sorted(seen)


def _sample_estimated_intervention(
    anm,
    graph: np.ndarray,
    targets: Dict[int, float],
    n_rows: int,
    seed: int,
) -> np.ndarray:
    """Sample the interventional distribution of an estimated structure."""
    gen = torch.Generator().manual_seed(seed)
    d = graph.shape[0]
    g_t = torch.as_tensor(graph, dtype=torch.float64)

    order = _topological_order(graph)
    if len(order) != d:
        raise ValueError("estimated graph contains a cycle; cannot simulate do-intervention")
    rng = np.random.default_rng(seed)
    x = torch.zeros(n_rows, d, dtype=torch.float64)
    with torch.no_grad():
        for node in order:
            if node in targets:
                x[:, node] = float(targets[node])
                continue
            mean = anm.mlp.forward_node(x, g_t, node)
            noise = torch.randn(n_rows, dtype=torch.float64, generator=gen)
            x[:, node] = mean + _gmm_sample(anm.gmm, node, noise, rng=rng)
    return x.detach().numpy()


def _gmm_sample(
    gmm,
    node: int,
    noise: torch.Tensor,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """Draw a noise value from the mixture of one node."""
    w = gmm.weights()[node]
    mu = gmm.means()[node]
    sigma = gmm.scales()[node]
    probs = (w / w.sum()).detach().numpy()
    if rng is None:
        comp = np.random.choice(len(probs), size=noise.shape[0], p=probs)
    else:
        comp = rng.choice(len(probs), size=noise.shape[0], p=probs)
    chosen_mu = mu.detach().numpy()[comp]
    chosen_sd = sigma.detach().numpy()[comp]
    return torch.as_tensor(
        chosen_mu + chosen_sd * noise.numpy(), dtype=torch.float64)


def _topological_order(graph: np.ndarray) -> List[int]:
    """Topological order of an adjacency, or an empty list if it has a cycle."""
    d = graph.shape[0]
    indeg = graph.sum(axis=0).astype(int)
    remaining = set(range(d))
    order: List[int] = []
    while remaining:
        ready = [v for v in remaining if indeg[v] == 0]
        if not ready:
            return []
        pick = min(ready)
        order.append(pick)
        remaining.discard(pick)
        indeg[graph[pick] > 0] -= 1
    return order


def evaluate_intervention(
    x: np.ndarray,
    graph: np.ndarray,
    true_model,
    n_rows: int = 4000,
    n_targets: int = 0,
    values: Tuple[float, ...] = (-1.0, 1.0),
    seed: int = 0,
    fit_kwargs: Optional[dict] = None,
    anm=None,
) -> Dict[str, object]:
    """Compare the estimated and the true interventional effects.

    Args:
        x: observations used for fitting the parameters.
        graph: the estimated structure (DAG or CPDAG).
        true_model: the ground truth model, which provides the true mechanism.
        n_rows: number of samples drawn per intervention.
        n_targets: number of intervened nodes to try; <= 0 evaluates every node
            in the true DAG that has at least one descendant.
        values: intervention values in the standardised space.
        seed: seed of the noise draw.
        fit_kwargs: options of the shared fitter.
        anm: optional pre-trained NeuralANM (e.g. jointly learned BCN model).

    Returns:
        dictionary with status, graph_type, ATE RMSE, intervened node count,
        and total evaluated (target, value, descendant) effect count.
    """
    dag, graph_type = cpdag_to_dag(graph)
    if dag is None:
        note = ("无向骨架无因果定向，不定义 do 干预"
                if graph_type == "undirected_skeleton"
                else "估计图含环，不定义 do 干预")
        return {
            "status": "not_applicable",
            "graph_type": graph_type,
            "ate_rmse": None,
            "n_targets": 0,
            "n_effects": 0,
            "note": note,
        }

    if anm is None:
        anm = fit_cpd(x, dag, **(fit_kwargs or {}))

    true_graph = true_model.graph
    candidates = [j for j in range(true_graph.shape[0])
                  if descendants(true_graph, j)]
    rng = np.random.default_rng(seed)
    if n_targets > 0 and len(candidates) > n_targets:
        candidates = sorted(int(v) for v in rng.choice(candidates, size=n_targets, replace=False))

    errors: List[float] = []
    n_desc = 0
    for node in candidates:
        for value in values:
            targets = {int(node): float(value)}
            truth = true_intervention(true_model, targets, n_rows=n_rows, seed=seed)
            estimate = _sample_estimated_intervention(anm, dag, targets, n_rows, seed)
            for child in descendants(true_graph, int(node)):
                true_effect = float(truth[:, child].mean() - x[:, child].mean())
                est_effect = float(estimate[:, child].mean() - x[:, child].mean())
                errors.append((est_effect - true_effect) ** 2)
                n_desc += 1

    rmse = float(np.sqrt(np.mean(errors))) if errors else float("nan")
    note = ("经 Dor-Tarsi 一致 DAG 扩展（同马尔可夫等价类）"
            if graph_type == "cpdag_extended"
            else ("经 PDAG 汇点消去扩展为 DAG" if graph_type == "pdag_fallback" else ""))
    return {
        "status": "ok",
        "graph_type": graph_type,
        "ate_rmse": rmse,
        "n_targets": len(candidates),
        "n_effects": n_desc,
        "note": note,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ecoli70")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--targets", type=int, default=0)
    parser.add_argument("--fit-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if args.dataset == "ecoli70":
        from datasets.ecoli70 import load_ecoli70
        x, w, mec, model = load_ecoli70(seed=1)
    else:
        raise SystemExit(f"unknown data set: {args.dataset}")

    split = int(args.fit_frac * x.shape[0]) if 0.0 < args.fit_frac < 1.0 else x.shape[0]
    x_fit = x[:split]

    graph = np.load(args.graph)
    result = evaluate_intervention(
        x_fit, graph, model, n_targets=args.targets,
        fit_kwargs={"steps": args.steps, "hidden": args.hidden,
                    "lr": args.lr, "seed": args.seed, "use_skip": True},
    )
    result["graph"] = os.path.basename(args.graph)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
