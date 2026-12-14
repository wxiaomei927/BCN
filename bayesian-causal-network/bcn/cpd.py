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
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

from bcn.anm import NeuralANM
from bcn.model import _mutual_information
from utils.metrics import to_skeleton



def fit_cpd(
    x: np.ndarray,
    graph: np.ndarray,
    hidden: int = 64,
    n_components: int = 3,
    steps: int = 600,
    lr: float = 0.01,
    seed: int = 1,
    torch_threads: int = 0,
) -> NeuralANM:
    """Fit the CPD parameters of one structure with the shared fitter.

    Args:
        x: observations of shape (n, d).
        graph: adjacency of shape (d, d) with graph[i, j] = 1 meaning i -> j.
        hidden: hidden width of the per-node regressor.
        n_components: number of components of the mixture noise.
        steps: optimisation steps.
        lr: learning rate.
        seed: random seed.
        torch_threads: thread limit for the tensor library.

    Returns:
        the fitted model, whose residuals and likelihood can be evaluated.
    """
    if torch_threads:
        torch.set_num_threads(torch_threads)
    torch.manual_seed(seed)

    x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
    d = x_t.shape[1]
    g_t = torch.as_tensor(np.asarray(graph, dtype=np.float64), dtype=torch.float64)

    model = NeuralANM(d=d, hidden=hidden, n_components=n_components, seed=seed)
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


def evaluate_probability(
    x: np.ndarray,
    graph: np.ndarray,
    test: np.ndarray,
    anm: Optional[NeuralANM] = None,
    **kwargs,
) -> Dict[str, float]:
    """Compute the likelihood and residual independence of one structure.

    The negative log likelihood is measured on held-out samples, and the residual
    total correlation on the fitting samples.

    Args:
        x: observations used for fitting.
        graph: the structure whose parameters are fitted.
        test: held-out observations for the likelihood.
        anm: an already fitted model, fitted on x when omitted.

    Returns:
        dictionary with the held-out negative log likelihood, the residual total
        correlation and the number of edges.
    """
    if anm is None:
        anm = fit_cpd(x, graph, **kwargs)

    x_t = torch.as_tensor(np.asarray(test, dtype=np.float64), dtype=torch.float64)
    g_t = torch.as_tensor(np.asarray(graph, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        nll = anm.total_nll(x_t, g_t).item()

    tc = residual_total_correlation(anm, x, graph)
    return {
        "nll": nll,
        "residual_tc": tc,
        "n_edges_est": int(np.count_nonzero(to_skeleton(graph) > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="data set directory")
    parser.add_argument("--graph", required=True,
                        help="estimated graph of the method, .npy file")
    parser.add_argument("--out", default=None, help="output json file")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    x = np.load(os.path.join(args.data, "X.npy"))
    graph = np.load(args.graph)

    split = int(0.8 * x.shape[0])
    result = evaluate_probability(x[:split], graph, x[split:],
                                  steps=args.steps, hidden=args.hidden,
                                  n_components=args.n_components, seed=args.seed,
                                  torch_threads=args.threads)
    result["graph"] = os.path.basename(args.graph)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
