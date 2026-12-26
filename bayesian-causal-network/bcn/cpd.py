"""Fit the conditional probability parameters of a given structure.

Every method in the comparison is given the same fitter: the estimated graph
decides which variables are parents of which, and a neural additive noise model
with a Gaussian mixture noise term is fitted to those parent sets. The fitted
parameters then give the likelihood and the interventional distribution.

The point of using one fitter for everybody is that the comparison measures the
value of the parameters that a method produced, not the value of the fitter. A
method that learns its structure and its parameters together is compared against
a method whose structure is fitted afterwards, both with the same procedure.

Usage:
    python fit_cpd.py --data data/ecoli70 --graph results/.../lges_graph.npy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

from bcn.anm import NeuralANM
from bcn.model import _mutual_information
from utils.metrics import to_skeleton



def _topo_order(graph: np.ndarray) -> List[int]:
    """Kahn topological order of a binary adjacency, or [] if it contains a cycle."""
    g = (np.abs(graph) > 0).astype(int)
    np.fill_diagonal(g, 0)
    d = g.shape[0]
    indeg = g.sum(axis=0).astype(int)
    remaining = set(range(d))
    order: List[int] = []
    while remaining:
        ready = [v for v in remaining if indeg[v] == 0]
        if not ready:
            return []
        pick = min(ready)
        order.append(pick)
        remaining.discard(pick)
        indeg[g[pick] > 0] -= 1
    return order


def cpdag_to_dag(graph: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """Extend a CPDAG/PDAG into a Markov-equivalent DAG via Dor-Tarsi (1992).

    Returns ``(dag, kind)`` where ``kind`` is one of:
      * ``"dag"``: input is already a strictly acyclic DAG;
      * ``"cpdag_extended"``: valid Dor-Tarsi consistent DAG extension with no
        new v-structures and no cycles (exact same Markov equivalence class);
      * ``"pdag_fallback"``: directed part is acyclic, undirected edges oriented
        via sink-elimination fallback;
      * ``"undirected_skeleton"``: input has only undirected edges (no causal
        orientation, e.g. DiCoLa PAG skeleton) — returns ``(None, kind)``;
      * ``"cyclic"``: directed edges themselves form a cycle — returns
        ``(None, kind)``.
    """
    g = (np.abs(np.asarray(graph, dtype=np.float64)) > 0).astype(int)
    np.fill_diagonal(g, 0)
    d = g.shape[0]

    directed = ((g > 0) & (g.T == 0)).astype(int)
    undirected = ((g > 0) & (g.T > 0)).astype(int)

    if undirected.sum() == 0:
        if len(_topo_order(directed)) == d:
            return directed.astype(np.float64), "dag"
        return None, "cyclic"

    if directed.sum() == 0:
        return None, "undirected_skeleton"

    if len(_topo_order(directed)) != d:
        return None, "cyclic"

    # Dor-Tarsi (1992) / Chickering (2002) consistent PDAG-to-DAG extension:
    # repeatedly pick a vertex x in remaining R that has (1) no outgoing
    # directed edges in R, and (2) every undirected neighbour u of x in R is
    # adjacent (directed or undirected) to every other neighbour of x in R.
    adj_all = ((directed + directed.T + undirected) > 0).astype(int)
    dag = directed.copy()
    remaining = set(range(d))
    used_fallback = False

    while remaining:
        chosen = None
        for x in sorted(remaining):
            # Condition 1: x is a directed sink in R.
            if any(directed[x, y] == 1 for y in remaining):
                continue
            u_nbrs = [u for u in remaining if undirected[x, u] == 1]
            pa_nbrs = [p for p in remaining if directed[p, x] == 1]
            all_nbrs = u_nbrs + pa_nbrs
            # Condition 2: every u in u_nbrs is adjacent to every other node in all_nbrs.
            ok = True
            for u in u_nbrs:
                for v in all_nbrs:
                    if u != v and adj_all[u, v] == 0:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                chosen = x
                break

        if chosen is None:
            # Fallback for non-chordal heuristic PDAGs: pick a directed sink
            # with minimum undirected degree; guaranteed acyclic.
            used_fallback = True
            sinks = [x for x in sorted(remaining)
                     if not any(directed[x, y] == 1 for y in remaining)]
            if not sinks:
                return None, "cyclic"
            chosen = min(sinks, key=lambda x: sum(undirected[x, u] for u in remaining))

        for u in remaining:
            if undirected[u, chosen] == 1:
                dag[u, chosen] = 1
        remaining.discard(chosen)

    if len(_topo_order(dag)) != d:
        return None, "cyclic"
    return dag.astype(np.float64), ("pdag_fallback" if used_fallback else "cpdag_extended")


def fit_cpd(
    x: np.ndarray,
    graph: np.ndarray,
    hidden: int = 32,
    n_components: int = 3,
    steps: int = 600,
    lr: float = 0.01,
    seed: int = 1,
    torch_threads: int = 0,
    use_skip: bool = True,
) -> NeuralANM:
    """Fit the CPD parameters of one structure with the shared fitter.

    Uses the exact Neural ANM + GMM model class of Eq.(8)-(10) so that
    jointly learned BCN parameters and post-hoc fitted baselines/BCN share an
    identical network architecture without capacity confounding.

    Args:
        x: observations of shape (n, d).
        graph: acyclic DAG adjacency of shape (d, d) with graph[i, j] = 1 meaning i -> j.
        hidden: hidden width of the per-node regressor.
        n_components: number of components of the mixture noise.
        steps: optimisation steps.
        lr: learning rate.
        seed: random seed.
        torch_threads: thread limit for the tensor library.
        use_skip: include parent-masked linear skip connection.

    Returns:
        the fitted model, whose residuals and likelihood can be evaluated.
    """
    if torch_threads:
        torch.set_num_threads(torch_threads)
    torch.manual_seed(seed)

    x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
    d = x_t.shape[1]
    g_t = torch.as_tensor(np.asarray(graph, dtype=np.float64), dtype=torch.float64)

    model = NeuralANM(d=d, hidden=hidden, n_components=n_components, seed=seed,
                      use_skip=use_skip)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model.total_nll(x_t, g_t)
        loss.backward()
        opt.step()
    return model


def residual_total_correlation(
    anm: NeuralANM,
    x: np.ndarray,
    graph: np.ndarray,
    max_samples: int = 2000,
) -> float:
    """The total correlation of the residuals, the middle term of Eq.11.

    The term is D_KL(p_eps || prod_j p_eps_j), the mutual information between
    the node residuals. It is estimated from the pairwise dependence of the
    residuals, which is what the local penalty of Eq.12 acts on.
    """
    x_t = torch.as_tensor(np.asarray(x[:max_samples], dtype=np.float64),
                          dtype=torch.float64)
    g_t = torch.as_tensor(np.asarray(graph, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        resid = anm.residuals(x_t, g_t).numpy()

    d = resid.shape[1]
    total = 0.0
    for j in range(d):
        for k in range(j + 1, d):
            total += _mutual_information(resid[:, j], resid[:, k])
    return float(total)


def gaussian_heldout_nll(
    anm: NeuralANM,
    x_fit: np.ndarray,
    x_test: np.ndarray,
    dag: np.ndarray,
) -> float:
    """Exact closed-form per-node Gaussian MLE held-out NLL (used when use_gmm=False)."""
    g_t = torch.as_tensor(np.asarray(dag, dtype=np.float64), dtype=torch.float64)
    xf_t = torch.as_tensor(np.asarray(x_fit, dtype=np.float64), dtype=torch.float64)
    xt_t = torch.as_tensor(np.asarray(x_test, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        r_fit = anm.residuals(xf_t, g_t)
        r_test = anm.residuals(xt_t, g_t)
        mu = r_fit.mean(dim=0, keepdim=True)
        var = ((r_fit - mu) ** 2).mean(dim=0, keepdim=True).clamp_min(1e-6)
        nll_per_node = 0.5 * (
            np.log(2.0 * np.pi) + torch.log(var) + ((r_test - mu) ** 2) / var
        )
        return float(nll_per_node.sum(dim=1).mean().item())


def heldout_rmse(
    anm: NeuralANM,
    x_fit: np.ndarray,
    x_test: np.ndarray,
    dag: np.ndarray,
    use_gmm: bool = True,
) -> float:
    """Held-out conditional-mean predictive RMSE across all nodes and test samples.

    For GMM noise (zero-mean by Eq. 9), E[X_j | Pa(j)] = f_j(X_Pa(j)), so the
    predictive error is directly the test residual. For single-Gaussian ablation
    (use_gmm=False), the training residual mean shifts the conditional expectation.
    """
    g_t = torch.as_tensor(np.asarray(dag, dtype=np.float64), dtype=torch.float64)
    xt_t = torch.as_tensor(np.asarray(x_test, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        r_test = anm.residuals(xt_t, g_t)
        if not use_gmm:
            xf_t = torch.as_tensor(np.asarray(x_fit, dtype=np.float64), dtype=torch.float64)
            mu = anm.residuals(xf_t, g_t).mean(dim=0, keepdim=True)
            r_test = r_test - mu
        return float(torch.sqrt((r_test ** 2).mean()).item())


def evaluate_probability(
    x: np.ndarray,
    graph: np.ndarray,
    test: np.ndarray,
    anm: Optional[NeuralANM] = None,
    use_gmm: bool = True,
    **kwargs,
) -> Dict[str, object]:
    """Compute the likelihood, predictive RMSE, and residual independence of one structure.

    The negative log likelihood and predictive RMSE are measured on held-out
    samples, and the residual total correlation on the fitting samples. Non-DAG
    graphs with bidirectional edges (e.g. CPDAGs) are converted via Dor-Tarsi
    consistent DAG extension; pure undirected skeletons (e.g. DiCoLa) or cyclic
    directed graphs do not define a valid DAG joint likelihood and return
    ``status="not_applicable"``.

    Args:
        x: observations used for fitting.
        graph: the structure whose parameters are fitted.
        test: held-out observations for the likelihood and RMSE.
        anm: an already fitted model, fitted on x when omitted.
        use_gmm: when True (default), evaluate NLL using the fitted GMM head;
            when False (Gaussian ablation), evaluate exact Gaussian MLE NLL
            fitted on ``x`` residuals.

    Returns:
        dictionary with status, graph_type, held-out negative log likelihood,
        held-out predictive RMSE, residual total correlation and edge count.
    """
    n_edges = int(np.count_nonzero(to_skeleton(graph) > 0))
    dag, graph_type = cpdag_to_dag(graph)
    if dag is None:
        return {
            "status": "not_applicable",
            "graph_type": graph_type,
            "nll": None,
            "test_rmse": None,
            "residual_tc": None,
            "n_edges_est": n_edges,
        }

    if anm is None:
        anm = fit_cpd(x, dag, **kwargs)

    if use_gmm:
        x_t = torch.as_tensor(np.asarray(test, dtype=np.float64), dtype=torch.float64)
        g_t = torch.as_tensor(np.asarray(dag, dtype=np.float64), dtype=torch.float64)
        with torch.no_grad():
            nll = anm.total_nll(x_t, g_t).item()
    else:
        nll = gaussian_heldout_nll(anm, x, test, dag)

    rmse = heldout_rmse(anm, x, test, dag, use_gmm=use_gmm)
    tc = residual_total_correlation(anm, x, dag)
    return {
        "status": "ok",
        "graph_type": graph_type,
        "nll": nll,
        "test_rmse": rmse,
        "residual_tc": tc,
        "n_edges_est": n_edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="data set directory")
    parser.add_argument("--graph", required=True,
                        help="estimated graph of the method, .npy file")
    parser.add_argument("--out", default=None, help="output json file")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    x = np.load(os.path.join(args.data, "X.npy"))
    graph = np.load(args.graph)

    split = int(0.8 * x.shape[0])
    result = evaluate_probability(x[:split], graph, x[split:],
                                  steps=args.steps, hidden=args.hidden,
                                  n_components=args.n_components, lr=args.lr,
                                  use_skip=not args.no_skip, seed=args.seed,
                                  torch_threads=args.threads)
    result["graph"] = os.path.basename(args.graph)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
