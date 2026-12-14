"""ECOLI70 with non-linear non-Gaussian mechanisms.

The graph and the regression coefficients come from the official bnlearn
repository (ECOLI70: 46 genes, 70 arcs, linear Gaussian). The structural
equations are replaced by a post-non-linear model

    X_j = g_j( h_j( sum_k coef_jk X_pa(k) + intercept_j ) + eps_j )

with h_j and g_j monotone non-linear maps and eps_j a non-Gaussian additive
noise term. The ground truth graph is therefore still the official one, while
the data satisfies the non-linear non-Gaussian setting the method assumes.

Only the h_j and g_j parameters and the noise scale are new; the official
coefficients are kept so that the graph density and the parent structure match
the published network.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPOS_ROOT


HERE = os.path.dirname(os.path.abspath(__file__))
STRUCTURE_FILE = os.path.join(HERE, "ecoli70_structure.npz")

N_NODES = 46
N_EDGES = 70

# The seed that draws the non-linear parameters of the mechanisms. It is kept
# apart from the seed of the sample so that every repetition shares the same
# structural equations.
MODEL_SEED = 1


class Ecolimodel:
    """Ground truth of the ECOLI70 data set.

    Attributes:
        nodes: node names in the official order.
        graph: adjacency matrix, 1 means i -> j.
        parents: parent indices of every node.
        intercept: regression intercept of every node.
        coef: regression coefficients aligned with parents.
        sd: residual standard deviation of every node.
        noise_scale: half width of the uniform noise of every node.
        h_a, h_b: parameters of the inner map h_j(u) = u + a * tanh(b * u).
        g_a, g_b: parameters of the outer map g_j(z) = z + a * tanh(b * z).
        mean, std: column mean and standard deviation of the observations.
    """

    def __init__(self, nodes: List[str], graph: np.ndarray, parents: np.ndarray,
                 intercept: np.ndarray, coef: np.ndarray, sd: np.ndarray,
                 noise_scale: np.ndarray, h_a: np.ndarray, h_b: np.ndarray,
                 g_a: np.ndarray, g_b: np.ndarray) -> None:
        self.nodes = nodes
        self.graph = graph
        self.parents = parents
        self.intercept = intercept
        self.coef = coef
        self.sd = sd
        self.noise_scale = noise_scale
        self.h_a = h_a
        self.h_b = h_b
        self.g_a = g_a
        self.g_b = g_b
        self.mean = np.zeros(N_NODES)
        self.std = np.ones(N_NODES)

    def order(self) -> np.ndarray:
        """Topological order of the graph."""
        indeg = self.graph.sum(axis=0).astype(int)
        children = np.nonzero(self.graph > 0)
        child_list: List[List[int]] = [[] for _ in range(self.graph.shape[0])]
        for p, c in zip(children[0], children[1]):
            child_list[int(p)].append(int(c))
        remaining = set(range(self.graph.shape[0]))
        out: List[int] = []
        while remaining:
            ready = [v for v in remaining if indeg[v] == 0]
            if not ready:
                raise ValueError("the ground truth graph contains a cycle")
            pick = min(ready)
            out.append(pick)
            remaining.discard(pick)
            for c in child_list[pick]:
                indeg[c] -= 1
        return np.array(out, dtype=int)


def load_structure() -> Dict[str, np.ndarray]:
    """Read the exported official network."""
    if not os.path.exists(STRUCTURE_FILE):
        raise FileNotFoundError(
            f"{STRUCTURE_FILE} is missing; run scripts/export_ecoli70_structure.py first")
    with np.load(STRUCTURE_FILE, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _topological_from_parents(parents: np.ndarray) -> np.ndarray:
    """Topological order derived from the parent table."""
    d = parents.shape[0]
    child_list: List[List[int]] = [[] for _ in range(d)]
    for j in range(d):
        for k in range(parents.shape[1]):
            p = parents[j, k]
            if p >= 0:
                child_list[int(p)].append(j)

    indeg = (parents >= 0).sum(axis=1).astype(int)
    remaining = set(range(d))
    out: List[int] = []
    while remaining:
        ready = [v for v in remaining if indeg[v] == 0]
        if not ready:
            raise ValueError("the parent table contains a cycle")
        pick = min(ready)
        out.append(pick)
        remaining.discard(pick)
        for c in child_list[pick]:
            indeg[c] -= 1
    return np.array(out, dtype=int)


def build_model(seed: int = 1, noise: str = "uniform") -> Ecolimodel:
    """Build the ground truth model with sampled non-linear parameters."""
    st = load_structure()
    nodes = [str(x) for x in st["nodes"]]
    parents = st["parents"]
    intercept = st["intercept"]
    coef = st["coef"]
    sd = st["sd"]

    d = len(nodes)
    graph = np.zeros((d, d), dtype=np.int64)
    for j in range(d):
        for k in range(parents.shape[1]):
            p = parents[j, k]
            if p >= 0:
                graph[p, j] = 1

    rng = np.random.default_rng(seed)

    # Uniform noise with the same variance as the official Gaussian residual:
    # Var(U(-a, a)) = a^2 / 3.
    noise_scale = sd * np.sqrt(3.0)

    h_a = rng.uniform(0.5, 1.5, size=d)
    h_b = rng.uniform(0.5, 1.5, size=d)
    g_a = rng.uniform(0.5, 1.5, size=d)
    g_b = rng.uniform(0.5, 1.5, size=d)

    return Ecolimodel(nodes, graph, parents, intercept, coef, sd, noise_scale,
                      h_a, h_b, g_a, g_b)


def _sample_noise(model: Ecolimodel, n: int, rng: np.random.Generator,
                  kind: str = "uniform") -> np.ndarray:
    """Draw the additive noise of every node."""
    if kind == "uniform":
        draws = rng.uniform(-1.0, 1.0, size=(n, model.graph.shape[0]))
    elif kind == "laplace":
        draws = rng.laplace(0.0, 1.0, size=(n, model.graph.shape[0]))
    else:
        draws = rng.standard_normal(size=(n, model.graph.shape[0]))
    return draws * model.noise_scale


def simulate(model: Ecolimodel, n_rows: int = 1000, seed: int = 1,
             noise: str = "uniform") -> np.ndarray:
    """Sample observational data in the original (unstandardised) space."""
    rng = np.random.default_rng(seed)
    d = model.graph.shape[0]
    x = np.zeros((n_rows, d), dtype=np.float64)
    eps = _sample_noise(model, n_rows, rng, noise)

    for j in _topological_from_parents(model.parents):
        acc = np.full(n_rows, model.intercept[j], dtype=np.float64)
        for k in range(model.parents.shape[1]):
            p = model.parents[j, k]
            if p >= 0:
                acc += model.coef[j, k] * x[:, p]
        inner = acc + model.h_a[j] * np.tanh(model.h_b[j] * acc)
        z = inner + eps[:, j]
        x[:, j] = z + model.g_a[j] * np.tanh(model.g_b[j] * z)

    return x


def simulate_intervention(model: Ecolimodel, targets: Dict[int, float],
                          n_rows: int = 5000, seed: int = 0,
                          noise: str = "uniform") -> np.ndarray:
    """Sample the interventional distribution in the original space.

    The incoming edges of an intervened node are cut and its value is pinned.
    The pinned values are given in the standardised space and are mapped back
    with the mean and standard deviation of the observations.

    Args:
        model: the ground truth model.
        targets: mapping from node index to the intervened value.
        n_rows: number of samples to draw.
        seed: seed of the noise draw.

    Returns:
        samples of shape (n_rows, d) in the standardised space.
    """
    rng = np.random.default_rng(seed)
    d = model.graph.shape[0]
    eps = _sample_noise(model, n_rows, rng, noise)
    x = np.zeros((n_rows, d), dtype=np.float64)

    pinned = {int(k): float(v) * model.std[k] + model.mean[k] for k, v in targets.items()}

    for j in _topological_from_parents(model.parents):
        if j in pinned:
            x[:, j] = pinned[j]
            continue
        acc = np.full(n_rows, model.intercept[j], dtype=np.float64)
        for k in range(model.parents.shape[1]):
            p = model.parents[j, k]
            if p >= 0:
                acc += model.coef[j, k] * x[:, p]
        inner = acc + model.h_a[j] * np.tanh(model.h_b[j] * acc)
        z = inner + eps[:, j]
        x[:, j] = z + model.g_a[j] * np.tanh(model.g_b[j] * z)

    return (x - model.mean) / model.std


def dag_to_mec(w: np.ndarray) -> np.ndarray:
    """Convert a DAG into a Markov equivalence class representative.

    The encoding follows the convention of the delivered data set package:
    (1, 0) means i -> j, (0, 1) means j -> i, (1, 1) an undirected edge and
    (0, 0) the absence of an edge.
    """
    repo = os.path.join(REPOS_ROOT, "lges")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        import ges.ges.utils as utils
        return np.asarray(utils.dag_to_cpdag(w.copy()))
    except ImportError:
        from causallearn.graph.GeneralGraph import GeneralGraph
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.utils.DAG2CPDAG import dag2cpdag

        g = GeneralGraph([GraphNode(str(i)) for i in range(w.shape[0])])
        nodes = g.nodes
        for i in range(w.shape[0]):
            for j in range(w.shape[0]):
                if w[i, j] != 0:
                    g.add_directed_edge(nodes[i], nodes[j])
        return np.asarray(dag2cpdag(g).graph)


def load_ecoli70(n_rows: int = 1000, seed: int = 1, noise: str = "uniform",
                 standardize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                                  Ecolimodel]:
    """Return (X, W_dag, W_mec, model) for the ECOLI70 data set.

    The seed selects the sample, not the mechanism. The non-linear parameters
    are drawn once and held fixed, so that repetitions with different seeds are
    samples of the same distribution rather than samples from different
    distributions.
    """
    model = build_model(seed=MODEL_SEED, noise=noise)
    raw = simulate(model, n_rows=n_rows, seed=seed, noise=noise)

    if standardize:
        model.mean = raw.mean(axis=0)
        model.std = raw.std(axis=0)
        x = (raw - model.mean) / model.std
    else:
        model.mean = np.zeros(model.graph.shape[0])
        model.std = np.ones(model.graph.shape[0])
        x = raw

    mec = dag_to_mec(model.graph)
    return x, model.graph, mec, model


def save_dataset(out_dir: str, n_rows: int = 1000, seed: int = 1,
                 noise: str = "uniform") -> str:
    """Write the data set to a directory and return the path."""
    os.makedirs(out_dir, exist_ok=True)
    x, w, mec, model = load_ecoli70(n_rows=n_rows, seed=seed, noise=noise)
    np.save(os.path.join(out_dir, "X.npy"), x)
    np.save(os.path.join(out_dir, "W_dag.npy"), w)
    np.save(os.path.join(out_dir, "W_mec.npy"), mec)

    meta = {
        "nodes": model.nodes,
        "n_rows": int(x.shape[0]),
        "n_nodes": int(x.shape[1]),
        "n_edges": int(w.sum()),
        "noise": noise,
        "seed": seed,
        "mean": model.mean.tolist(),
        "std": model.std.tolist(),
        "mechanisms": [
            {
                "node": model.nodes[j],
                "parents": [model.nodes[int(p)] for p in model.parents[j]
                            if p >= 0],
                "intercept": float(model.intercept[j]),
                "coef": [float(model.coef[j, k]) for k in range(model.parents.shape[1])
                         if model.parents[j, k] >= 0],
                "sd": float(model.sd[j]),
                "noise_scale": float(model.noise_scale[j]),
                "h_a": float(model.h_a[j]), "h_b": float(model.h_b[j]),
                "g_a": float(model.g_a[j]), "g_b": float(model.g_b[j]),
            }
            for j in range(len(model.nodes))
        ],
    }
    with open(os.path.join(out_dir, "mechanisms.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    return out_dir


if __name__ == "__main__":
    x, w, mec, m = load_ecoli70()
    print(f"X {x.shape}, DAG edges {int(w.sum())}")
    und = 0
    direc = 0
    for i in range(w.shape[0]):
        for j in range(i + 1, w.shape[0]):
            a, b = abs(mec[i, j]), abs(mec[j, i])
            if a and b:
                und += 1
            elif a or b:
                direc += 1
    print(f"MEC skeleton {direc + und}, directed {direc}, undirected {und}")
    for j in range(6):
        print(f"  {m.nodes[j]:>6}  std {x[:, j].std():.3f}  unique {len(np.unique(x[:, j]))}")
