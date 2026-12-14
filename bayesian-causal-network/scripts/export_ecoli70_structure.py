"""Export the official bnlearn ECOLI70 network into a NumPy archive.

The network is distributed by bnlearn as an RData file. This script converts it
once into a plain .npz archive so that the rest of the project only depends on
NumPy. Run it with the rdata environment:

    D:/code/envs/rda_env/Scripts/python.exe scripts/export_ecoli70_structure.py

Output:
    datasets/ecoli70_structure.npz
        nodes      (46,)    node names in the official order
        parents    (46, 4) parent indices, padded with -1
        intercept  (46,)   regression intercept of every node
        coef       (46, 4) regression coefficients of the parents
        sd         (46,)   residual standard deviation of every node
"""

from __future__ import annotations

import os
import sys

import numpy as np
import rdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = PROJECT_ROOT
OUT = os.path.join(ROOT, "datasets", "ecoli70_structure.npz")

RDA_URL = "http://www.bnlearn.com/bnrepository/ecoli70/ecoli70.rda"
RDA_CACHE = os.path.join(HERE, "ecoli70.rda")


def fetch_rda() -> str:
    """Download the official RData file once and return its path."""
    if os.path.exists(RDA_CACHE) and os.path.getsize(RDA_CACHE) > 1000:
        return RDA_CACHE
    import urllib.request

    urllib.request.urlretrieve(RDA_URL, RDA_CACHE)
    return RDA_CACHE


def export() -> str:
    path = fetch_rda()
    parsed = rdata.parser.parse_file(path)
    converted = rdata.conversion.convert(parsed)

    nodes = [str(k) for k in converted.keys()]
    index = {name: i for i, name in enumerate(nodes)}
    d = len(nodes)

    max_parents = 0
    for name in nodes:
        ps = converted[name]["parents"]
        ps = [] if ps is None or (isinstance(ps, float) and np.isnan(ps)) \
            else [str(p) for p in np.atleast_1d(ps)]
        max_parents = max(max_parents, len(ps))

    parents = np.full((d, max_parents), -1, dtype=np.int64)
    intercept = np.zeros(d, dtype=np.float64)
    coef = np.zeros((d, max_parents), dtype=np.float64)
    sd = np.zeros(d, dtype=np.float64)

    for j, name in enumerate(nodes):
        obj = converted[name]
        ps = obj["parents"]
        ps = [] if ps is None or (isinstance(ps, float) and np.isnan(ps)) \
            else [str(p) for p in np.atleast_1d(ps)]
        coefs = np.asarray(obj["coefficients"]).ravel()
        sds = np.asarray(obj["sd"]).ravel()

        intercept[j] = coefs[0]
        for k, p in enumerate(ps):
            parents[j, k] = index[p]
            coef[j, k] = coefs[k + 1]
        sd[j] = sds[0]

    np.savez(OUT, nodes=np.array(nodes), parents=parents, intercept=intercept,
             coef=coef, sd=sd)

    n_edges = int((parents >= 0).sum())
    print(f"exported {OUT}")
    print(f"  nodes {d}, edges {n_edges}, max parents {max_parents}")
    return OUT


if __name__ == "__main__":
    export()
