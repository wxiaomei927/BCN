"""Generate the CauScale data sets and keep the true mechanisms for intervention.

The official generator holds the mechanism object of every node, so the
interventional distribution of the ground truth can be sampled from the same
objects that produced the observations. This script regenerates the data sets
and stores the mechanisms, the graph and the topological order next to them.

Usage:
    D:/code/envs/sdcd/Scripts/python.exe scripts/gen_causcale_nl_mechanisms.py
"""

from __future__ import annotations

import os
import pickle
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT, REPOS_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = PROJECT_ROOT
OFFICIAL = os.path.join(REPOS_ROOT, "mywork", "causcale", "official")
sys.path.insert(0, OFFICIAL)

import generate_data_continuous as gdc


SEED = 20261109
MECHANISM = "sigmoid_add"
NODES = 100
POINTS = 1000
EXPECTED_DEGREE = 4.0
OUT_DIR = os.path.join(ROOT, "data", "causcale_nl_mechanisms")


def build_generator(out_dir: str):
    """Create the official generator with the non-linear mechanism."""
    return gdc.dataset_generator(
        MECHANISM,
        "uniform",            # initial cause
        "structural",         # intervention type, unused for observations
        "uniform",            # struct_interv_distr, unused
        "laplace",            # noise, the same non-Gaussian noise as the batch
                             # that the comparison methods were run on
        0.4,                  # noise_coeff
        NODES,
        EXPECTED_DEGREE,
        POINTS,
        "",                   # suffix
        False,                # rescale, the official flag is broken
        True,                 # obs_data
        10, 1, 1, 1,          # nb_interventions, nb_observations, min/max target
        False, False,         # conservative, cover
        False,                # verbose
        "",                   # output_folder
        "er",                 # dag_type
        out_dir,
    )


def main() -> None:
    np.random.seed(SEED)
    random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
    except ImportError:
        pass

    os.makedirs(OUT_DIR, exist_ok=True)
    generator = build_generator(OUT_DIR)
    os.makedirs(generator.folder, exist_ok=True)

    for k in range(5):
        gdc.i = k
        generator.i_dataset = k
        # Clearing the generator makes the official class build a fresh graph
        # for this index. The new generator holds the mechanisms that produced
        # the observations, and they are collected right after the call.
        generator.generator = None
        generator.generate(False)

        dag_path = os.path.join(generator.folder, f"DAG{k + 1}.npy")
        data_path = os.path.join(generator.folder, f"data{k + 1}.npy")
        dag = np.load(dag_path)
        data = np.load(data_path)

        # The mechanism of every node is kept, together with the adjacency and
        # the topological order, so that an interventional distribution can be
        # sampled from the same objects that produced the observations.
        dag_gen = generator.generator
        mechanisms = dag_gen.original_cfunctions
        order = list(__import__("networkx").topological_sort(dag_gen.g))
        with open(os.path.join(OUT_DIR, f"mechanisms_{k + 1}.pkl"), "wb") as f:
            pickle.dump({
                "mechanisms": mechanisms,
                "adjacency": dag_gen.adjacency_matrix,
                "order": order,
                "nodes": NODES,
            }, f)

        np.save(os.path.join(OUT_DIR, f"W_dag_{k + 1}.npy"), dag)
        np.save(os.path.join(OUT_DIR, f"X_{k + 1}.npy"), data)
        print(f"图{k + 1}: DAG 边 {int(np.count_nonzero(dag))}, 数据 {data.shape}, "
              f"机制数 {len(mechanisms)}", flush=True)

    print(f"\n输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
