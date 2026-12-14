"""Prepare the data sets used by the comparison experiments.

Every data set is written to data/<name>/ as plain NumPy archives:

    X.npy        (n_rows, n_nodes)  standardised observations
    W_dag.npy    (n_nodes, n_nodes) ground truth DAG
    W_truth.npy  (n_nodes, n_nodes) ground truth used for scoring, the Markov
                 equivalence class for data sets whose truth is only observable
                 up to the equivalence class

The archives are read by the baseline workers, which run in the environments of
the individual methods and therefore must not depend on the project packages.

Usage:
    python prepare_datasets.py [name ...]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

DATA_ROOT = os.path.join(ROOT, "data")


def _write(name: str, x: np.ndarray, w_dag: np.ndarray, w_truth: np.ndarray,
           meta: dict) -> str:
    out = os.path.join(DATA_ROOT, name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "X.npy"), x)
    np.save(os.path.join(out, "W_dag.npy"), w_dag)
    np.save(os.path.join(out, "W_truth.npy"), w_truth)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{name}: X {x.shape}, DAG edges {int(w_dag.sum())}, "
          f"truth edges {int(w_truth.sum())}")
    return out


def prepare_ecoli70(n_rows: int = 1000, seed: int = 1, noise: str = "uniform") -> str:
    """ECOLI70 graph with non-linear non-Gaussian mechanisms."""
    from datasets.ecoli70 import load_ecoli70
    x, w_dag, w_mec, model = load_ecoli70(n_rows=n_rows, seed=seed, noise=noise)
    meta = {
        "name": "ecoli70",
        "source": "bnlearn ECOLI70 graph, non-linear non-Gaussian mechanisms",
        "n_rows": int(x.shape[0]),
        "n_nodes": int(x.shape[1]),
        "n_edges_dag": int(w_dag.sum()),
        "noise": noise,
        "seed": seed,
        "nodes": model.nodes,
    }
    return _write("ecoli70", x, w_dag, w_mec, meta)


def prepare_light_tunnel(n_rows: int = 3000) -> str:
    """Light Tunnel observations with the official reference experiment."""
    from datasets import load_light_tunnel
    x, w_dag, w_mec = load_light_tunnel(n_rows=n_rows)
    meta = {
        "name": "light_tunnel",
        "source": "Causal Chamber light tunnel, standard configuration",
        "n_rows": int(x.shape[0]),
        "n_nodes": int(x.shape[1]),
        "n_edges_dag": int(w_dag.sum()),
    }
    return _write("light_tunnel", x, w_dag, w_mec, meta)


def prepare_causcale_linear(graph: int = 1) -> str:
    """CauScale with the linear mechanism, one of the five official graphs."""
    from datasets import load_causcale
    x, w_dag, w_mec = load_causcale(graph)
    meta = {
        "name": f"causcale_linear_{graph}",
        "source": "CauScale official generator, linear mechanism",
        "n_rows": int(x.shape[0]),
        "n_nodes": int(x.shape[1]),
        "n_edges_dag": int(w_dag.sum()),
        "graph": graph,
    }
    return _write(f"causcale_linear_{graph}", x, w_dag, w_mec, meta)


def prepare_causcale_nl(graph: int = 1) -> str:
    """CauScale with the non-linear mechanism, one of the five official graphs."""
    from datasets.causcale_nl import load_causcale_nl
    x, w_dag, w_mec = load_causcale_nl(graph)
    meta = {
        "name": f"causcale_nl_{graph}",
        "source": "CauScale official generator, sigmoid_add mechanism",
        "n_rows": int(x.shape[0]),
        "n_nodes": int(x.shape[1]),
        "n_edges_dag": int(w_dag.sum()),
        "graph": graph,
    }
    return _write(f"causcale_nl_{graph}", x, w_dag, w_mec, meta)


BUILDERS = {
    "ecoli70": prepare_ecoli70,
    "light_tunnel": prepare_light_tunnel,
}


def main() -> None:
    names = sys.argv[1:] or ["ecoli70"]
    for name in names:
        if name in BUILDERS:
            BUILDERS[name]()
        elif name.startswith("causcale_linear"):
            graph = int(name.split("_")[-1])
            prepare_causcale_linear(graph)
        elif name.startswith("causcale_nl"):
            graph = int(name.split("_")[-1])
            prepare_causcale_nl(graph)
        else:
            raise SystemExit(f"unknown data set: {name}")


if __name__ == "__main__":
    main()
